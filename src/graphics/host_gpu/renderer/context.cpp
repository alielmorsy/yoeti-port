#include "common/assert.h"
#include "common/common.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/dispatchFast.h"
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
#include <format>
#include <atomic>
#include <bit>
#include <cstdlib>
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

int ComputeOverlapLevel() {
	static const int level = [] {
		const auto* value = std::getenv("KYTY_COMPUTE_OVERLAP");
		return value == nullptr ? 2 : std::clamp(std::atoi(value), 0, 2);
	}();
	return level;
}

template <typename Ranges>
std::optional<PerfDiag::ComputeBarrier>
ComputeAccesses<Ranges>::Conflict(const ComputeAccesses<RangeList>& other) const {
	const auto ranges = [](const Ranges& earlier, const RangeList& later) {
		bool found = false;
		if (!earlier.Empty()) {
			later.ForEach([&](uint64_t begin, uint64_t end) {
				found = found || earlier.Intersects(begin, end - begin);
			});
		}
		return found;
	};
	const auto images = [](const std::vector<ImageId>& writes, const std::vector<ImageId>& accesses) {
		return std::ranges::find_first_of(writes, accesses) != writes.end();
	};
	if (ranges(writes, other.writes) || ranges(writes, other.reads) || ranges(reads, other.writes) ||
	    images(images_written, other.images_written) || images(images_written, other.images_read) ||
	    images(other.images_written, images_read) || (any_image && !other.images_written.empty()) ||
	    (other.any_image && !images_written.empty())) {
		return PerfDiag::ComputeBarrier::Access;
	}
	if ((!address_readers.empty() && !other.writes.Empty()) ||
	    (!other.address_readers.empty() && !writes.Empty())) {
		return PerfDiag::ComputeBarrier::Address;
	}
	if (gds && other.gds) {
		return PerfDiag::ComputeBarrier::Gds;
	}
	return std::nullopt;
}

template <typename Ranges>
void ComputeAccesses<Ranges>::Merge(const ComputeAccesses<RangeList>& other) {
	other.reads.ForEach([&](uint64_t begin, uint64_t end) { reads.Add(begin, end - begin); });
	other.writes.ForEach([&](uint64_t begin, uint64_t end) { writes.Add(begin, end - begin); });
	images_read.insert(images_read.end(), other.images_read.begin(), other.images_read.end());
	images_written.insert(images_written.end(), other.images_written.begin(),
	                      other.images_written.end());
	address_readers.insert(address_readers.end(), other.address_readers.begin(),
	                       other.address_readers.end());
	any_image |= other.any_image;
	gds |= other.gds;
}

template struct ComputeAccesses<RangeList>;
template struct ComputeAccesses<RangeSet>;

void CommandBuffer::FlushCompute(PerfDiag::ComputeBarrier cause) const {
	ShaderAccessBarrier(m_buffer, vk::PipelineStageFlagBits::eComputeShader, m_compute_writes);
	EndComputeGroup(cause);
}

vk::CommandBuffer CommandBuffer::SyncAll(PerfDiag::ComputeBarrier cause) const {
	EXIT_IF(m_rendering);
	const vk::MemoryBarrier barrier {
	    .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
	    .dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite};
	m_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                         vk::PipelineStageFlagBits::eAllCommands, vk::DependencyFlags {}, 1,
	                         &barrier, 0, nullptr, 0, nullptr);
	if (m_compute_pending) {
		EndComputeGroup(cause);
		PerfDiag::GetStats().compute_joint_barriers.fetch_add(1, std::memory_order_relaxed);
	}
	m_synced       = true;
	m_bda_followed = true;
	m_touched      = true;
	return m_buffer;
}

void CommandBuffer::EndComputeGroup(PerfDiag::ComputeBarrier cause) const {
	GpuTimer::NoteBarrier(cause);
	if (PerfDiag::g_enabled) {
		for (const auto* readers: {&m_compute_group.Earlier().address_readers,
		                           &m_compute_group.Current().address_readers}) {
			for (const auto shader: *readers) {
				PerfDiag::GetWriteHistory().address_readers[shader].barriers[static_cast<size_t>(cause)]++;
			}
		}
	}
	m_compute_pending = false;
	m_compute_writes  = false;
	m_compute_group.Clear();
	PerfDiag::GetStats().compute_barriers[static_cast<size_t>(cause)].fetch_add(
	    1, std::memory_order_relaxed);
}

std::optional<PerfDiag::ComputeBarrier>
CommandBuffer::ComputeBarrierCause(const ComputeAccess* access, bool storage_writes) const {
	if (access == nullptr) {
		return PerfDiag::ComputeBarrier::Alone;
	}
	// The deferred barrier orders only dispatches. m_synced tells whether anything else still
	// needs the full barrier a writer takes.
	if (storage_writes && !m_synced) {
		return PerfDiag::ComputeBarrier::Writer;
	}
	return m_compute_group.Conflict(*access, m_context.GetBufferCache().DrawWindow());
}

// For the list of groups: what an earlier dispatch wrote or read of the bytes and images of this one.
static void DescribeConflict(const ComputeAccesses<RangeSet>& earlier, const ComputeAccess& access) {
	const auto ranges = [](const char* name, const RangeSet& before, const RangeList& now) {
		now.ForEach([&](uint64_t begin, uint64_t end) {
			before.ForEachInRange(begin, end - begin, [&](uint64_t first, uint64_t last) {
				GpuTimer::Describe(std::format(" {}:{:x}+{:x}", name, first, last - first));
			});
		});
	};
	ranges("ww", earlier.writes, access.writes);
	ranges("wr", earlier.writes, access.reads);
	ranges("rw", earlier.reads, access.writes);
	const auto images = [](const char* name, const std::vector<ImageId>& before,
	                       const std::vector<ImageId>& now) {
		for (const auto id: now) {
			if (std::ranges::find(before, id) != before.end()) {
				GpuTimer::Describe(std::format(" {}:i{}", name, id.index));
			}
		}
	};
	images("ww", earlier.images_written, access.images_written);
	images("wr", earlier.images_written, access.images_read);
	images("rw", earlier.images_read, access.images_written);
	if ((earlier.any_image && !access.images_written.empty()) ||
	    (access.any_image && !earlier.images_written.empty())) {
		GpuTimer::Describe(" heap");
	}
}

void CommandBuffer::BeginCompute(const ComputeAccess* access, bool storage_writes,
                                 bool joins) const {
	const auto count = [](PerfDiag::Counter& counter) {
		counter.fetch_add(1, std::memory_order_relaxed);
	};
	auto& stats = PerfDiag::GetStats();
	count(stats.compute_dispatches);
	if (m_compute_group.Window() == m_context.GetBufferCache().DrawWindow()) {
		count(stats.compute_unordered);
	}
	const bool overlapped = m_compute_pending && joins;
	if (PerfDiag::g_enabled && access != nullptr) {
		for (const auto shader: access->address_readers) {
			auto& reader = PerfDiag::GetWriteHistory().address_readers[shader];
			reader.count++;
			reader.overlapped += overlapped ? 1 : 0;
		}
	}
	if (overlapped) [[likely]] {
		count(stats.compute_overlaps);
		// shortcut: one in 128 counts for all, as the number is only printed; count all to tell
		// single dispatches apart.
		static uint32_t overlaps = 0; // GPU thread.
		if (PerfDiag::g_enabled && ++overlaps % 128u == 0 && m_compute_group.Current().Conflict(*access)) [[unlikely]] {
			stats.compute_guest_overlaps.fetch_add(128, std::memory_order_relaxed);
		}
		return;
	}
	if (m_compute_pending) {
		if (GpuTimer::TimesGroups() && access != nullptr) [[unlikely]] {
			DescribeConflict(m_compute_group.Earlier(), *access);
		}
		FlushCompute(*ComputeBarrierCause(access, storage_writes));
	}
	if (storage_writes && !m_synced) {
		// Preserves read-before-write ordering against draws, copies and indirect arguments.
		ShaderWriteHazardBarrier(m_buffer, vk::PipelineStageFlagBits::eComputeShader);
		count(stats.compute_write_barriers);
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
		m_compute_group.Add(*access, m_context.GetBufferCache().DrawWindow());
	}
}

void CommandBuffer::PrepareComputeBda() const {
	auto&      cache  = m_context.GetBufferCache();
	auto&      stats  = PerfDiag::GetStats();
	const auto window = cache.DrawWindow();
	const auto tick   = m_context.GetCommandScheduler().DrawTick();
	if (m_bda_window == window && m_bda_tick == tick && m_bda_table == cache.PageTableChanges()) [[likely]] {
		if (!m_bda_followed || g_keep_bda_window == 1) [[likely]] {
			stats.compute_bda_reused.fetch_add(1, std::memory_order_relaxed);
			stats.compute_bda_kept.fetch_add(m_bda_followed ? 1 : 0, std::memory_order_relaxed);
			return;
		}
		if (g_keep_bda_window == 2) [[unlikely]] {
			stats.compute_bda_kept.fetch_add(1, std::memory_order_relaxed);
			stats.compute_bda_late.fetch_add(cache.HasQueuedBdaSync() ? 1 : 0, std::memory_order_relaxed);
		}
	}
	m_context.PrepareBda();
	m_bda_window   = window;
	m_bda_tick     = m_context.GetCommandScheduler().DrawTick();
	m_bda_table    = cache.PageTableChanges();
	m_bda_followed = false;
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
	m_pass                                                = ++s_passes;
}

void CommandBuffer::EndRendering() const {
	if (!m_rendering) {
		return;
	}
	Handle().endRendering();
	m_rendering = false;
}

} // namespace Libs::Graphics
