#include "common/assert.h"
#include "common/common.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <bit>
#include <cstring>
namespace Libs::Graphics {

CommandBuffer::CommandBuffer(CommandScheduler& scheduler)
    : m_context(scheduler.Context()), m_graphics(scheduler.Graphics()) {}

void CommandBuffer::Begin() {
	EXIT_IF(m_rendering || IsInvalid());
	auto buffer = Handle();

	vk::CommandBufferBeginInfo begin_info {};
	begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;

	auto result = buffer.begin(&begin_info);

	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
}

bool ComputeAccess::Conflicts(const ComputeAccess& other) const {
	const auto ranges = [](const RangeSet& writes, const RangeSet& accesses) {
		bool found = false;
		writes.ForEach([&](uint64_t begin, uint64_t end) {
			found = found || accesses.Intersects(begin, end - begin);
		});
		return found;
	};
	const auto images = [](const std::vector<ImageId>& writes, const std::vector<ImageId>& accesses) {
		return std::ranges::find_first_of(writes, accesses) != writes.end();
	};
	return ranges(writes, other.writes) || ranges(writes, other.reads) ||
	       ranges(other.writes, reads) || images(images_written, other.images_written) ||
	       images(images_written, other.images_read) || images(other.images_written, images_read) ||
	       (any_image && !other.images_written.empty()) ||
	       (other.any_image && !images_written.empty());
}

void ComputeAccess::Merge(const ComputeAccess& other) {
	other.reads.ForEach([&](uint64_t begin, uint64_t end) { reads.Add(begin, end - begin); });
	other.writes.ForEach([&](uint64_t begin, uint64_t end) { writes.Add(begin, end - begin); });
	images_read.insert(images_read.end(), other.images_read.begin(), other.images_read.end());
	images_written.insert(images_written.end(), other.images_written.begin(),
	                      other.images_written.end());
	any_image |= other.any_image;
}

void CommandBuffer::FlushCompute(PerfDiag::ComputeBarrier cause) const {
	ShaderAccessBarrier(m_buffer, vk::PipelineStageFlagBits::eComputeShader, m_compute_writes);
	m_compute_pending = false;
	m_compute_writes  = false;
	m_compute_access  = {};
	PerfDiag::GetStats().compute_barriers[static_cast<size_t>(cause)].fetch_add(
	    1, std::memory_order_relaxed);
}

void CommandBuffer::BeginCompute(const ComputeAccess* access, bool storage_writes) const {
	// The deferred barrier orders only dispatches. m_synced tells whether anything else still
	// needs the full barrier a writer takes.
	PerfDiag::GetStats().compute_dispatches.fetch_add(1, std::memory_order_relaxed);
	if (m_compute_pending) {
		if (access == nullptr) {
			FlushCompute(PerfDiag::ComputeBarrier::Alone);
		} else if (storage_writes && !m_synced) {
			FlushCompute(PerfDiag::ComputeBarrier::Writer);
		} else if (m_compute_access.Conflicts(*access)) {
			FlushCompute(PerfDiag::ComputeBarrier::Access);
		} else {
			PerfDiag::GetStats().compute_overlaps.fetch_add(1, std::memory_order_relaxed);
			return;
		}
	}
	if (storage_writes && !m_synced) {
		// Preserves read-before-write ordering against draws, copies and indirect arguments.
		ShaderWriteHazardBarrier(m_buffer, vk::PipelineStageFlagBits::eComputeShader);
		m_synced = true;
	}
}

void CommandBuffer::EndCompute(const ComputeAccess* access, bool writes_memory,
                               bool indirect) const {
	m_compute_pending = true;
	m_compute_writes |= writes_memory;
	// The deferred barrier's source is the compute stage, not the argument read.
	m_synced &= !indirect;
	if (access == nullptr) {
		FlushCompute(PerfDiag::ComputeBarrier::Alone);
	} else {
		m_compute_access.Merge(*access);
	}
}

void CommandBuffer::End() const {
	EndRendering();
	auto buffer = Handle(PerfDiag::ComputeBarrier::Submit);

	auto result = buffer.end();

	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
}

void CommandBuffer::BeginRendering(const RenderState& state) const {
	if (m_rendering && m_render_state == state) {
		return;
	}
	EndRendering();

	std::array<vk::RenderingAttachmentInfo, RENDER_COLOR_ATTACHMENTS_MAX> colors {};
	for (uint32_t i = 0; i < state.num_color_attachments; i++) {
		const auto& attachment = state.color_attachments[i];
		colors[i].imageView    = attachment.image_view;
		colors[i].imageLayout  = attachment.image_layout;
		colors[i].loadOp       = vk::AttachmentLoadOp::eLoad;
		colors[i].storeOp      = vk::AttachmentStoreOp::eStore;
	}

	const auto&                 depth_stencil = state.depth_stencil_attachment;
	vk::RenderingAttachmentInfo depth {};
	depth.imageView   = depth_stencil.image_view;
	depth.imageLayout = depth_stencil.image_layout;
	depth.loadOp =
	    depth_stencil.depth_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
	depth.storeOp                       = vk::AttachmentStoreOp::eStore;
	depth.clearValue.depthStencil.depth = std::bit_cast<float>(depth_stencil.clear_value[0]);

	vk::RenderingAttachmentInfo stencil {};
	stencil.imageView   = depth_stencil.image_view;
	stencil.imageLayout = depth_stencil.image_layout;
	stencil.loadOp =
	    depth_stencil.stencil_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
	stencil.storeOp                         = vk::AttachmentStoreOp::eStore;
	stencil.clearValue.depthStencil.stencil = depth_stencil.clear_value[1];

	vk::RenderingInfo rendering {};
	rendering.renderArea.extent    = {state.width, state.height};
	rendering.layerCount           = state.num_layers;
	rendering.colorAttachmentCount = state.num_color_attachments;
	rendering.pColorAttachments    = colors.data();
	rendering.pDepthAttachment     = depth_stencil.has_depth ? &depth : nullptr;
	rendering.pStencilAttachment   = depth_stencil.has_stencil ? &stencil : nullptr;
	Handle().beginRendering(rendering);
	m_render_state = state;
	// The open pass holds the cleared contents, so a later clear begins a new pass.
	m_render_state.depth_stencil_attachment.depth_clear   = false;
	m_render_state.depth_stencil_attachment.stencil_clear = false;
	m_rendering                                           = true;
}

void CommandBuffer::EndRendering() const {
	if (!m_rendering) {
		return;
	}
	Handle().endRendering();
	m_rendering = false;
}

} // namespace Libs::Graphics
