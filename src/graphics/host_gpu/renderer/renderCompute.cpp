#include "common/assert.h"
#include "common/common.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "gpu_blit_shaders/gpu_thread_counts_spv.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/drawRuns.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/upscaler/frameGeneration.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/eventQueue.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {
static bool FillSourcesDisjoint(std::span<const ShaderRecompiler::IR::DescriptorValue> sources,
                                 GuestRange destination, uint32_t output_buffer = UINT32_MAX) {
	for (uint32_t i = 0; i < sources.size(); ++i) {
		if (i == output_buffer) continue;
		const auto source = DecodeNativeDescriptor<ShaderBufferResource>(sources[i]);
		const auto bytes  = source.GetSize();
		if (source.Base48() < destination.End() && destination.address < source.Base48() + bytes)
			return false;
	}
	return true;
}

bool RenderExecutor::TryConsumeComputeMetaClear(const ShaderComputeInputInfo& input,
                                                const CommandBuffer&          buffer) {
	const auto& program   = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	if (resources.buffers.size() != program.info.buffers.size()) {
		EXIT("compute runtime buffer count does not match shader metadata\n");
	}
	// A whole-surface clear needs no XOR-swizzled tile addresses, and image and address writes
	// reach memory other than metadata.
	if (program.info.has_bitwise_xor || program.has_address_writes ||
	    std::ranges::any_of(program.info.images, [](const auto& image) { return image.written; })) {
		return false;
	}
	const auto& fill = resources.uniform_fill;
	if (fill.kind == ShaderRecompiler::IR::UniformFillKind::Buffer && !IsHtileClear(fill.value)) {
		return false;
	}
	auto& cache = buffer.GetContext().GetTextureCache();
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto& resource   = program.info.buffers[i];
		const auto  descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
		// A null entry of an indirect table, such as the ones that pad it, writes nothing.
		if (descriptor.Base48() == 0u && resource.indirect_root != i &&
		    resource.indirect_root != ShaderRecompiler::IR::BufferResource::NoIndirectBuffer) {
			continue;
		}
		const bool  meta       = cache.IsMeta(descriptor.Base48());
		// Only write-only metadata becomes a clear: metadata that is also read is not proven to be
		// fully overwritten, and writes to other memory must still happen.
		if (resource.written != meta || (meta && resource.read)) {
			return false;
		}
	}

	// Memory past the known HTile, or a slice only partly filled, still needs the write.
	bool clears   = false;
	bool replaced = true;
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
		if (program.info.buffers[i].written && descriptor.Base48() != 0) {
			clears = true;
			replaced &= cache.NoteMetaFill(descriptor.Base48(), descriptor.GetSize(),
			                               fill.kind == ShaderRecompiler::IR::UniformFillKind::Buffer
			                                   ? fill.value
			                                   : 0u,
			                               false) &&
			            cache.IsWholeMeta(descriptor.Base48(), descriptor.GetSize());
		}
	}
	return clears && replaced;
}

// Ghost of Yotei clears the HTile of its shadow maps with this shader before each pass. It sets every
// word to (word & s[8..11]) | s[4..7] in the buffer of s[0..3], so it reads what it writes and cannot
// be replaced. But with zeros for ZMask, bits 3:0, in mask and value, every tile ends up cleared
// whatever it was before. Returns nothing if the words decide what becomes of the tiles.
static std::optional<HtileFill> ResolveMaskedHtileFill(const ShaderComputeInputInfo& input,
                                                       uint32_t              groups,
                                                       ShaderBufferResource& htile) {
	const auto& resources = *input.stage.resources;
	if (input.stage.module->info.shader_hash != 0xd3ade27be29ef68eull ||
	    resources.user_data.size() < 12 || resources.buffers.size() != 1) {
		return {};
	}
	htile = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[0]);
	if (htile.Base48() == 0 ||
	    uint64_t {groups} * input.threads_num[0] < htile.NumRecords()) {
		return {};
	}
	uint32_t bits    = 0;
	bool     expands = true;
	for (uint32_t i = 4; i < 8; i++) {
		bits |= resources.user_data[i] | resources.user_data[i + 4];
		expands &= !IsHtileClear(resources.user_data[i]);
	}
	if (expands) {
		return HtileFill::Expand;
	}
	if (!IsHtileClear(bits)) {
		return {};
	}
	return (bits & 0x300u) != 0 ? HtileFill::ClearDepth : HtileFill::Clear;
}

bool ResolveComputeBufferFill(const ShaderComputeInputInfo& input, uint32_t group_x,
                              uint32_t group_y, uint32_t group_z, uint32_t mode,
                              ShaderBufferResource& resolved_descriptor, uint32_t& resolved_clear,
                              uint64_t& resolved_size) {
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	if (fill.kind != ShaderRecompiler::IR::UniformFillKind::Buffer) {
		return false;
	}
	const auto element_size = fill.words * sizeof(uint32_t);
	const auto descriptor =
	    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[fill.resource]);
	constexpr std::array formats {
	    Prospero::BufferFormat::k32UInt, Prospero::BufferFormat::k32_32UInt,
	    Prospero::BufferFormat::k32_32_32UInt, Prospero::BufferFormat::k32_32_32_32UInt};
	// Offset-or-swizzle bounds do not describe the element range proved by the shader.
	if (descriptor.Stride() != element_size || descriptor.Format() != formats[fill.words - 1] ||
	    descriptor.SwizzleEnabled() || descriptor.IndexStride() != 0 || descriptor.AddTid() ||
	    descriptor.OutOfBounds() == 3 || descriptor.Base48() == 0) {
		return false;
	}
	if (input.threads_num[0] == 0 || input.threads_num[0] != fill.group_stride[0] ||
	    input.threads_num[1] != 1 || input.threads_num[2] != 1 || group_x == 0 || group_y != 1 ||
	    group_z != 1 || mode != (input.dispatch_thread_dimensions ? 0x61u : 0x41u)) {
		return false;
	}
	const uint64_t invocations = input.dispatch_thread_dimensions
	                                 ? group_x
	                                 : static_cast<uint64_t>(group_x) * input.threads_num[0];
	const auto     size        = descriptor.GetSize();
	const auto elements = descriptor.NumRecords();
	const bool covered = fill.bounded_elements != 0
	                         ? fill.bounded_elements == elements && invocations >= elements
	                         : invocations == elements;
	if (!covered || invocations > uint64_t {UINT32_MAX} + 1 || size == 0 || size > UINT32_MAX ||
	    (input.dispatch_thread_dimensions &&
	     (group_x % input.threads_num[0] != 0 || input.dispatch_threads_num[0] != group_x ||
	      input.dispatch_threads_num[1] != 1 || input.dispatch_threads_num[2] != 1))) {
		return false;
	}
	if (!FillSourcesDisjoint(resources.buffers, {descriptor.Base48(), size}, fill.resource))
		return false;
	resolved_descriptor = descriptor;
	resolved_clear      = fill.value;
	resolved_size       = size;
	return true;
}

bool RenderExecutor::TryConsumeComputeFill(const ShaderComputeInputInfo& input,
                                          CommandBuffer& command, uint32_t group_x,
                                          uint32_t group_y, uint32_t group_z, uint32_t mode) {
	const auto& program   = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	auto&       cache     = command.GetContext().GetTextureCache();
	if (fill.kind == ShaderRecompiler::IR::UniformFillKind::Image) {
		if (mode != 0x41u || input.dispatch_thread_dimensions || fill.value > 255 ||
		    input.threads_num[2] != 1)
			return false;
		const auto  descriptor = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[0]);
		const auto& resource   = program.info.images[0];
		if (descriptor.IsNull() || descriptor.Format() != Prospero::BufferFormat::k8UInt ||
		    descriptor.Type() != Prospero::ImageType::kColor2DArray || descriptor.MetaCompress() ||
		    descriptor.WriteCompress() || descriptor.BaseLevel() > descriptor.LastLevel() ||
		    descriptor.BaseLevel() > descriptor.MaxMip() ||
		    descriptor.BaseArray5() > descriptor.Depth() || descriptor.DstSelX() != 4)
			return false;
		const std::array extents {
		    std::max(1u, (descriptor.Width5() + 1u) >> descriptor.BaseLevel()),
		    std::max(1u, (descriptor.Height5() + 1u) >> descriptor.BaseLevel()),
		    descriptor.Depth() - descriptor.BaseArray5() + 1u};
		const std::array groups {group_x, group_y, group_z};
		for (uint32_t axis = 0; axis < 3; ++axis) {
			const uint64_t threads = input.threads_num[axis];
			// Guest image writes outside the descriptor dimensions are discarded. Only the
			// final workgroup may extend beyond the selected image view.
			if (threads == 0 || threads != fill.group_stride[axis] ||
			    groups[axis] != (extents[axis] + threads - 1) / threads ||
			    groups[axis] * threads > UINT32_MAX) return false;
		}
		const auto binding = ResolveTexture(resource, resources.images[0], true);
		if (!binding.image_id) return false;
		const auto& destination = binding.desc.info.data;
		if (!FillSourcesDisjoint(resources.buffers, destination)) return false;
		std::scoped_lock lock {cache.m_lock};
		const auto&      image = cache.GetImage(binding.image_id);
		const auto&      view  = binding.desc.view_info;
		if (image.backing.format != vk::Format::eD32SfloatS8Uint || image.info.samples != 1 ||
		    image.info.stencil != destination || view.base_level >= image.backing.mip_levels ||
		    view.base_layer >= image.backing.layers || view.layer_count != extents[2] ||
		    view.layer_count > image.backing.layers - view.base_layer ||
		    std::max(1u, image.info.extent.width >> view.base_level) != extents[0] ||
		    std::max(1u, image.info.extent.height >> view.base_level) != extents[1]) return false;
		const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eStencil, view.base_level,
		                                       1, view.base_layer, view.layer_count};
		vk::ClearValue clear {};
		clear.depthStencil = vk::ClearDepthStencilValue {0.0f, fill.value};
		cache.ClearImage(command, binding.image_id, image.backing.format, range, clear);
		return true;
	}
	ShaderBufferResource descriptor;
	uint32_t             packed_clear = 0;
	uint64_t             size         = 0;
	if (!ResolveComputeBufferFill(input, group_x, group_y, group_z, mode, descriptor, packed_clear,
	                              size)) {
		return false;
	}
	const bool image_clear =
	    cache.ClearImageFromBuffer(command, descriptor.Base48(), size, packed_clear);
	if (image_clear) {
		PerfDiag::GetStats().image_fills_consumed.fetch_add(1, std::memory_order_relaxed);
	}
	if (!image_clear) {
		// CPU fills invalidate overlapping cached images. Preserve the native dispatch for
		// partial or ambiguous image backings, including pooled metadata aliases.
		if ((descriptor.Base48() & 3u) != 0 ||
		    !m_context.IsMapped(descriptor.Base48(), size) ||
		    cache.IsRegionRegistered(descriptor.Base48(), size)) {
			return false;
		}
		// Metadata need not have an image backing yet. Keep proven fills in guest memory
		// when CPU-owned, so color-clear discovery can read them without a GPU download.
		m_context.GetBufferCache().FillBuffer(descriptor.Base48(), size, packed_clear, false);
	}
	static std::atomic<uint32_t> logged_clears {0};
	if (logged_clears.fetch_add(1, std::memory_order_relaxed) < 32) {
		LOGF("GraphicsRenderDispatchDirect: compute %s shader=0x%016" PRIx64
		     " addr=0x%016" PRIx64 " size=0x%016" PRIx64 " value=0x%08" PRIx32 "\n",
		     image_clear ? "image clear" : "buffer fill", input.stage.module->info.shader_hash,
		     descriptor.Base48(), size, packed_clear);
	}
	return true;
}

uint64_t g_fill_shader = 0x444dcb1ad39517daull;

namespace {

struct ImageFill {
	uint64_t address    = 0;
	uint64_t size       = 0;
	uint64_t value      = 0;
	uint32_t head_bytes = 0;
};

} // namespace

// What a dispatch of Ghost of Yotei's clear shader leaves in memory: thread i stores s[4..7] as element i
// of the buffer in s[0..3]. The elements follow each other or begin the 256-byte blocks of a DCC surface.
static std::optional<ImageFill> ResolveImageFill(const ShaderComputeInputInfo& input,
                                                 const uint32_t (&groups)[3], uint32_t mode) {
	const auto& resources = *input.stage.resources;
	if (input.stage.module->info.shader_hash != g_fill_shader || g_image_fills == 0 ||
	    resources.buffers.size() != 1u || resources.user_data.size() < 8u) [[likely]] {
		return {};
	}
	const auto  descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[0]);
	const auto* v          = &resources.user_data[4];
	uint32_t    words      = 0;
	uint64_t    value      = v[0] | (uint64_t {v[1]} << 32u);
	switch (descriptor.Format()) {
		case Prospero::BufferFormat::k32UInt:
			words = 1;
			value = v[0] | (uint64_t {v[0]} << 32u);
			break;
		case Prospero::BufferFormat::k32_32UInt: words = 2; break;
		case Prospero::BufferFormat::k32_32_32_32UInt:
			words = 4;
			if (v[0] != v[2] || v[1] != v[3]) return {};
			break;
		default: return {};
	}
	const auto     stored  = (1u << (3u * words)) - 1u; // The selectors of the stored components.
	const bool     heads   = descriptor.Stride() == 256u && words != 4u;
	const uint64_t threads = input.dispatch_thread_dimensions
	                             ? groups[0]
	                             : uint64_t {groups[0]} * input.threads_num[0];
	if ((!heads && descriptor.Stride() != words * sizeof(uint32_t)) || descriptor.Type() != 0 ||
	    (descriptor.DstSelXYZW() & stored) != (0xfacu & stored) || descriptor.SwizzleEnabled() ||
	    descriptor.IndexStride() != 0 || descriptor.AddTid() || descriptor.OutOfBounds() == 3 ||
	    descriptor.Base48() == 0 || input.threads_num[1] != 1 || input.threads_num[2] != 1 ||
	    groups[1] != 1 || groups[2] != 1 || threads < descriptor.NumRecords() ||
	    mode != (input.dispatch_thread_dimensions ? 0x61u : 0x41u)) {
		return {};
	}
	return ImageFill {descriptor.Base48(), descriptor.GetSize(), value, heads ? words * 4u : 0u};
}

// The clear shader of Ghost of Yotei ran as a dispatch although an image begins at its address, which is
// then detiled and uploaded again at its next use. Tells once per address what kept it from a clear.
static void ReportMissedImageClear(TextureCache& cache, const ShaderComputeInputInfo& input,
                                   const uint32_t (&groups)[3], uint32_t mode) {
	const auto& resources = *input.stage.resources;
	static std::vector<uint64_t> reported; // GPU thread.
	if (input.stage.module->info.shader_hash != g_fill_shader || resources.buffers.size() != 1u ||
	    resources.user_data.size() < 8u) [[likely]] {
		return;
	}
	const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[0]);
	if (descriptor.Base48() != 0 && descriptor.GetSize() != 0 &&
	    cache.IsRegionRegistered(descriptor.Base48(), descriptor.GetSize())) {
		PerfDiag::GetStats().image_fills_other.fetch_add(1, std::memory_order_relaxed);
	}
	if (reported.size() >= 24u || descriptor.Base48() == 0 || descriptor.GetSize() == 0 ||
	    std::ranges::find(reported, descriptor.Base48()) != reported.end()) {
		return;
	}
	const auto images = cache.DescribeImagesAt(descriptor.Base48(), descriptor.GetSize());
	if (images.empty()) return;
	reported.push_back(descriptor.Base48());
	const auto& words = resources.buffers[0].dwords;
	const auto& user  = resources.user_data;
	std::fprintf(stderr,
	             "IMAGE_CLEAR_MISSED: 0x%llx size 0x%llx V# %08x,%08x,%08x,%08x value %08x,%08x,%08x,%08x "
	             "groups %ux%ux%u mode 0x%x uniform %d | images:%s\n",
	             static_cast<unsigned long long>(descriptor.Base48()),
	             static_cast<unsigned long long>(descriptor.GetSize()), words[0], words[1], words[2], words[3],
	             user[4], user[5], user[6], user[7], groups[0], groups[1], groups[2], mode,
	             static_cast<int>(resources.uniform_fill.kind), images.c_str());
}

// Global loads read pages without a buffer as zero. Cache the 32 KiB after each base the shader
// takes from user data or scalar loads before the dispatch reads it.
static void CacheDmaBases(RenderContext& context, const ShaderStageRuntime& stage) {
	const auto back = [&context](uint32_t low, uint32_t high) {
		const auto base = low | uint64_t {high} << 32u;
		for (uint64_t index = 0; index <= 2; ++index) {
			const auto page = base + index * BufferCache::CACHING_PAGESIZE;
			if (context.IsMapped(page, 1)) context.GetBufferCache().KeepForAddressReads(page, 1);
		}
	};
	const auto& info = stage.module->info.info;
	const auto& flat = stage.resources->flattened_srt;
	const auto& user = stage.resources->user_data;
	for (const auto [low, high]: info.address_bases) back(flat[low], flat[high]);
	for (const auto [low, high]: info.user_address_bases) back(user[low], user[high]);
}

// Recognized traversals trace the mirror of the TLAS whose header address the shader loads from
// scalar data.
static void PrepareRayQuery(RenderContext& context, const ShaderStageRuntime& stage,
                            PreparedBindings& bindings) {
	const auto& program = stage.module->info;
	const auto  dword   = program.bindings.ray_query_dword;
	if (dword == ShaderRecompiler::IR::PushData::NoStart) return;
	const auto& flat       = stage.resources->flattened_srt;
	const auto [low, high] = program.info.ray_query_tlas;
	const auto address = context.GetRayTracing()->Prepare(flat[low] | uint64_t {flat[high]} << 32u);
	bindings.shader_data[dword]     = static_cast<uint32_t>(address);
	bindings.shader_data[dword + 1] = static_cast<uint32_t>(address >> 32u);
}

static void BindSharedMemory(RenderContext& context, ShaderComputeInputInfo& input,
                             PreparedBindings& bindings, uint64_t indirect_args = 0) {
	if (input.stage.module->info.bindings.descriptor_counts[
	        static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::SharedMemory)] == 0) {
		return;
	}
	auto& cache = context.GetBufferCache();
	if (indirect_args != 0) {
		PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::ReadbackLdsIndirect);
		cache.ReadMemory(indirect_args, sizeof(vk::DispatchIndirectCommand));
		std::memcpy(input.workgroup_counts, reinterpret_cast<const void*>(indirect_args),
		            sizeof(input.workgroup_counts));
	}
	// LDS has no contents to preserve between dispatches. The existing shader hazard
	// barriers also order other users of this GPU-only utility buffer.
	constexpr uint64_t MaxStorage = 128ull << 20u;
	const auto limit = std::min<uint64_t>(MaxStorage,
	    context.GetGraphics().GetPhysicalDeviceProperties().limits.maxStorageBufferRange);
	uint64_t size = sizeof(uint32_t);
	if (std::ranges::find(input.workgroup_counts, 0u) == std::end(input.workgroup_counts)) {
		size = uint64_t {input.lds_size_dwords} * sizeof(uint32_t);
		EXIT_IF(size == 0 || size > limit);
		for (const auto count: input.workgroup_counts) {
			EXIT_IF(size > limit / count);
			size *= count;
		}
	}
	PerfDiag::RecordPeak(PerfDiag::GetStats().lds_peak, size);
	auto& storage = cache.GetDeviceBuffer(size);
	bindings.shared_memory = {storage.Handle(), 0, size};
}

uint64_t g_full_writer       = 0x1392aec03918cff7ull;
uint64_t g_extra_full_writer = 0x79fc81df74070d1bull;

// Marks the images g_full_writer's or g_extra_full_writer's dispatch covers.
static void FindOverwrittenImages(TextureCache& cache, const ShaderComputeInputInfo& input,
                                  PreparedBindings& bindings) {
	const auto& program  = input.stage.module->info;
	const bool  is_extra = program.shader_hash == g_extra_full_writer;
	if (program.shader_hash != g_full_writer && !(is_extra && g_full_writers != 0)) [[likely]] {
		return;
	}
	const auto threads = [&](uint32_t axis) {
		return input.dispatch_thread_dimensions
		           ? input.dispatch_threads_num[axis]
		           : input.workgroup_counts[axis] * input.threads_num[axis];
	};
	for (uint32_t i = 0; i < program.info.images.size(); ++i) {
		auto&       binding = bindings.images[i];
		const auto& res     = program.info.images[i];
		if (!res.written || !binding.image_id) continue;
		const auto& info = cache.GetImage(binding.image_id).info;
		if (is_extra) {
			const bool safe_res = !res.read && !res.atomic;
			const bool covered  = safe_res && info.resources == ImageSubresources {1, 1} &&
			                      !info.IsVolume() && !info.HasMetadata() && !info.IsDepth() &&
			                      info.samples == 1 && info.extent == binding.desc.info.extent &&
			                      threads(0) >= info.extent.width &&
			                      threads(1) >= info.extent.height;
			if (g_full_writers == 2) {
				static std::atomic<uint32_t> warned {0};
				if (!covered && warned.fetch_add(1, std::memory_order_relaxed) < 8) {
					std::fprintf(stderr,
					             "KYTY_FULL_WRITERS: shader 0x%016" PRIx64
					             " did not cover image 0x%" PRIx64 " (%ux%u, threads %ux%u, "
					             "read=%d atomic=%d meta=%d depth=%d vol=%d samples=%u)\n",
					             program.shader_hash, info.data.address, info.extent.width,
					             info.extent.height, threads(0), threads(1), res.read, res.atomic,
					             info.HasMetadata(), info.IsDepth(), info.IsVolume(), info.samples);
				}
				continue;
			}
			binding.desc.overwritten = covered;
			continue;
		}
		binding.desc.overwritten = info.resources == ImageSubresources {1, 1} && !info.IsVolume() &&
		                           !info.HasMetadata() && !info.IsDepth() &&
		                           info.extent == binding.desc.info.extent &&
		                           threads(0) >= info.extent.width && threads(1) >= info.extent.height;
	}
}

static bool HasStorageWrites(const ShaderComputeInputInfo& input_info,
                             const PreparedBindings&       bindings) {
	const auto& images = input_info.stage.module->info.info.images;
	return bindings.shared_memory.buffer != nullptr || HasShaderBufferWrites(input_info.stage) ||
	       std::ranges::any_of(images, [](const auto& image) {
		       return image.written &&
			          image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Storage;
	       });
}

constexpr uint32_t DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE = 1u << 3u;

// The dispatch's accesses, or none when it must run alone: LDS in memory is one buffer all
// dispatches share, ordered append follows the launch order of waves across dispatches, and ray
// queries read structures the emulator builds. The list lasts until the next call, and its memory
// serves that one too; the context's mutex guards it.
static ComputeAccess* DescribeAccess(const ShaderComputeInputInfo& input_info,
                                     const PreparedBindings& bindings, uint32_t mode) {
	const auto& program = input_info.stage.module->info;
	const auto& info    = program.info;
	const auto  level   = ComputeOverlapLevel();
	if (level == 0 || GpuTimer::ProfileEnabled() ||
	    (level == 1 && (info.uses_dma || info.uses_gds)) ||
	    (info.uses_gds && (mode & DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE) != 0) ||
	    program.has_address_writes || bindings.shared_memory.buffer != nullptr ||
	    program.bindings.ray_query_dword != ShaderRecompiler::IR::PushData::NoStart) [[unlikely]] {
		return nullptr;
	}
	static ComputeAccess access;
	access.Clear();
	access.any_image = info.uses_image_heap;
	access.gds       = info.uses_gds;
	if (info.uses_dma) {
		access.address_readers.push_back(program.shader_hash);
	}
	for (const auto& resource: info.buffers) {
		if (resource.descriptor_index == UINT32_MAX) {
			continue;
		}
		const auto& source = bindings.buffer_sources[resource.descriptor_index];
		if (source.address != 0 && source.size != 0) {
			auto& ranges = resource.written || resource.atomic ? access.writes : access.reads;
			ranges.Add(source.address, source.size);
		}
	}
	for (uint32_t i = 0; i < info.images.size(); ++i) {
		if (const auto id = bindings.images[i].image_id; id) {
			const bool written = info.images[i].written || info.images[i].atomic;
			(written ? access.images_written : access.images_read).push_back(id);
		}
	}
	return &access;
}

// Whether the dispatch goes to the card's compute queue, where work of the graphics queue runs beside it.
// What orders the two (see CommandScheduler) covers only shaders that work on buffers, as those listed do.
// Others in the guest's async compute queues stay on the graphics queue.
static bool RunsOnComputeQueue(RenderContext& context, const ShaderComputeInputInfo& input,
                               uint32_t mode) {
	using Kind = ShaderRecompiler::IR::DescriptorBindingKind;
	if (!context.GetGraphics().async_compute || !input.async_compute) [[likely]] {
		return false;
	}
	const auto& program = input.stage.module->info;
	const auto& info    = program.info;
	return std::ranges::find(g_async_compute_shaders, program.shader_hash) !=
	           g_async_compute_shaders.end() &&
	       context.GetCommandScheduler().TakesCompute() && ComputeOverlapLevel() == 2 &&
	       !GpuTimer::ProfileEnabled() && info.images.empty() && !info.uses_image_heap &&
	       !info.uses_gds && (mode & DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE) == 0 &&
	       !program.has_address_writes &&
	       program.bindings.descriptor_counts[static_cast<size_t>(Kind::SharedMemory)] == 0 &&
	       program.bindings.ray_query_dword == ShaderRecompiler::IR::PushData::NoStart;
}

void SetDispatchCounts(ShaderComputeInputInfo& input, const HW::ComputeShaderInfo& regs,
                       const uint32_t (&counts)[3], uint32_t mode) {
	const bool threads = (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
	const uint32_t group_sizes[] = {regs.cs_regs.num_thread_x, regs.cs_regs.num_thread_y,
	                                regs.cs_regs.num_thread_z};
	input.dispatch_thread_dimensions = threads;
	for (uint32_t axis = 0; axis < 3u; ++axis) {
		const auto size = threads ? std::max(group_sizes[axis], 1u) : 1u;
		input.workgroup_counts[axis] = counts[axis] / size + (counts[axis] % size != 0u);
	}
}

void RenderExecutor::DispatchDirect(CommandBuffer& buffer, uint32_t thread_group_x,
                                    uint32_t thread_group_y, uint32_t thread_group_z, uint32_t mode,
                                    bool async_compute,
                                    std::vector<std::pair<uint64_t, uint64_t>>* missing,
                                    NotedDraw* noted) {
	m_context.GetCommandScheduler().PopPendingOperations();
	auto& sh_ctx = buffer.GetShaders();

	if (thread_group_x == 0 || thread_group_y == 0 || thread_group_z == 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: skipping zero-sized dispatch groups=%ux%ux%u "
			     "mode=0x%08" PRIx32 " shader=0x%016" PRIx64 "\n",
			     thread_group_x, thread_group_y, thread_group_z, mode,
			     sh_ctx.GetCs().cs_regs.data_addr);
		}
		return;
	}

	Common::LockGuard lock(m_context.GetMutex());
	if (sh_ctx.GetCs().cs_regs.data_addr == 0) {
		LOGF("GraphicsRenderDispatchDirect: temporary: ignoring dispatch with null CS shader, "
		     "groups=%ux%ux%u mode=%u\n",
		     thread_group_x, thread_group_y, thread_group_z, mode);
		return;
	}

	constexpr uint32_t DISPATCH_INITIATOR_BASE_BITS     = 0x41u;
	constexpr uint32_t DISPATCH_INITIATOR_MODIFIER_BITS = 0xa038u;
	constexpr uint32_t DISPATCH_INITIATOR_KNOWN_MASK =
	    DISPATCH_INITIATOR_BASE_BITS | DISPATCH_INITIATOR_MODIFIER_BITS;

	const uint32_t unknown_mode_bits = mode & ~DISPATCH_INITIATOR_KNOWN_MASK;
	if (unknown_mode_bits != 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: unknown dispatch initiator bits "
			     "mode=0x%08" PRIx32 " unknown=0x%08" PRIx32 " shader=0x%016" PRIx64
			     " groups=%ux%ux%u\n",
			     mode, unknown_mode_bits, sh_ctx.GetCs().cs_regs.data_addr, thread_group_x,
			     thread_group_y, thread_group_z);
		}
	}

	const auto& cs_regs = sh_ctx.GetCs();

	ShaderComputeInputInfo input_info {};
	input_info.async_compute = async_compute;
	const bool use_thread_dimensions =
	    (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
	SetDispatchCounts(input_info, cs_regs, {thread_group_x, thread_group_y, thread_group_z}, mode);
	m_context.GetImageHeap().BeginDraw();
	if (noted != nullptr && noted->ready &&
	    m_context.GetPipelineCache().FinishComputeProgram(cs_regs, noted->tables, noted->compute))
	    [[likely]] {
		PerfDiag::GetStats().dispatches_prepared.fetch_add(1, std::memory_order_relaxed);
		input_info = noted->compute;
	} else if (!m_context.GetPipelineCache().GetComputeProgram(cs_regs, input_info, missing)) {
		return;
	}
	if (use_thread_dimensions) {
		input_info.dispatch_threads_num[0]    = thread_group_x;
		input_info.dispatch_threads_num[1]    = thread_group_y;
		input_info.dispatch_threads_num[2]    = thread_group_z;
	}

	// The shaders of PlacesMeshParticles mask EXEC at entry with
	// (flattened_srt[1] + global_id < flattened_srt[0]) && (global_id < flattened_srt[2]).
	// For a single 64-thread workgroup whose CPU-known count leaves lanes 32..63 empty,
	// re-select the 32-thread single-half module (exact for any input; >32 or GPU-written
	// counts stay on the 64-thread 2-lane module).
	const auto is_high_half_empty = [&](uint32_t threads) {
		if (!ShaderRecompiler::Spirv::PlacesMeshParticles(input_info.stage.module->info.shader_hash)) {
			return false;
		}
		if (input_info.wave_size != 64u || input_info.host_subgroup_size != 32u ||
		    input_info.threads_num[0] != threads || input_info.threads_num[1] != 1u ||
		    input_info.threads_num[2] != 1u || input_info.workgroup_counts[0] != 1u ||
		    input_info.workgroup_counts[1] != 1u || input_info.workgroup_counts[2] != 1u) {
			return false;
		}
		const auto& res = *input_info.stage.resources;
		if (res.flattened_srt.size() < 3u) return false;
		const auto is_gpu_word = [&](uint32_t word) {
			return std::ranges::any_of(res.gpu_srt_words,
			                           [&](const auto& entry) { return entry.first == word; });
		};
		if (!is_gpu_word(2u) && res.flattened_srt[2] <= 32u) return true;
		if (!is_gpu_word(0u) && !is_gpu_word(1u) && res.flattened_srt[0] <= 32u &&
		    res.flattened_srt[1] <= res.flattened_srt[0]) {
			return true;
		}
		return false;
	};
	if (is_high_half_empty(64u)) {
		auto low_half_regs = cs_regs;
		low_half_regs.cs_regs.num_thread_x = 32u;
		if (!m_context.GetPipelineCache().GetComputeProgram(low_half_regs, input_info, missing)) {
			return;
		}
		// The call read the guest's words again: they may have changed.
		if (!is_high_half_empty(32u) &&
		    !m_context.GetPipelineCache().GetComputeProgram(cs_regs, input_info, missing)) {
			return;
		}
	}

	const auto& program   = input_info.stage.module->info;
	const auto& resources = *input_info.stage.resources;
	ShaderBufferResource fill {};
	uint32_t             fill_value = 0;
	uint64_t             fill_size  = 0;
	std::optional<ImageFill> image_fill;
	const uint32_t           groups[] {thread_group_x, thread_group_y, thread_group_z};
	auto&      scheduler = m_context.GetCommandScheduler();
	const bool async     = RunsOnComputeQueue(m_context, input_info, mode);
	if (!async) [[likely]] {
		(void)scheduler.Current(); // Waits if dispatches of this guest queue run on the compute queue.
	}
	std::optional<CommandScheduler::HoistScope> prepares;
	if (async) [[unlikely]] {
		prepares.emplace(scheduler, true);
		(void)scheduler.OpenCompute();
	}
	// A count only the GPU knows may be zero, and then the shader writes nothing.
	if (!async && resources.specialization_reads.empty() &&
	    !ShaderRecompiler::IR::LastWalkAssumedNonzero()) {
		if (TryConsumeComputeMetaClear(input_info, buffer) ||
		    TryConsumeComputeFill(input_info, buffer, thread_group_x, thread_group_y,
		                          thread_group_z, mode)) {
			ResetBindings();
			return;
		}
		image_fill = ResolveImageFill(input_info, groups, mode);
		// Left to the GPU, such as over an image; noted below, as its own binding is a write too.
		(void)ResolveComputeBufferFill(input_info, thread_group_x, thread_group_y, thread_group_z,
		                               mode, fill, fill_value, fill_size);
	}

	if ((Config::Fsr3ToDlssEnabled() || FrameGeneration::Enabled()) &&
	    ReplaceFsr3(input_info, buffer)) {
		ResetBindings();
		return;
	}

	if (use_thread_dimensions) {
		thread_group_x = input_info.workgroup_counts[0];
		thread_group_y = input_info.workgroup_counts[1];
		thread_group_z = input_info.workgroup_counts[2];
	}

	buffer.EndRendering();
	auto& pipeline = m_context.GetPipelineCache().GetComputePipeline(input_info);
	auto& bindings = BindingsOf(input_info.stage, m_compute_bindings);
	PrepareBindings(input_info.stage, bindings);
	if (program.bindings.dispatch_thread_dword != ShaderRecompiler::IR::PushData::NoStart) {
		std::copy(std::begin(input_info.dispatch_threads_num), std::end(input_info.dispatch_threads_num),
		          bindings.shader_data.begin() + program.bindings.dispatch_thread_dword);
	}
	PreparedBindings* descriptor_stage = &bindings;
	CacheDmaBases(m_context, input_info.stage);
	FindBuffers(std::span {&descriptor_stage, 1u});
	if (program.info.uses_dma) {
		(async ? scheduler.ComputeState() : buffer).PrepareComputeBda();
	}
	PrepareRayQuery(m_context, input_info.stage, bindings);
	if (program.info.uses_image_heap) {
		m_context.GetImageHeap().Rebind(*this);
	}
	FindOverwrittenImages(m_context.GetTextureCache(), input_info, bindings);
	RebindImages(bindings);
	BindSharedMemory(m_context, input_info, bindings);
	RebindBuffers(bindings);

	// The preparation can submit, for a new buffer for example.
	auto&       target    = async ? scheduler.OpenCompute() : buffer;
	const auto  vk_buffer = target.Native();
	const auto* access    = DescribeAccess(input_info, bindings, mode);
	// An overlapping dispatch gets no GDS barrier, so GDS use needs the full barrier like a write.
	const bool storage_writes =
	    HasStorageWrites(input_info, bindings) || (access && access->gds);
	const bool joins     = target.JoinsCompute(access, storage_writes);
	bindings.gds_ordered = !joins;
	CommitBindings(target, vk::PipelineBindPoint::eCompute, pipeline,
	               std::span {&descriptor_stage, 1u});
	target.BeginCompute(access, storage_writes, joins);
	const auto span = async ? 0u : scheduler.GetGpuTimer().BeginSpan(
	    program.shader_hash, true, uint64_t {thread_group_x} * thread_group_y * thread_group_z, joins);
	if (Config::GraphicsDebugDumpEnabled()) {
		const auto sampled_images = std::count_if(
		    program.info.images.begin(), program.info.images.end(), [](const auto& image) {
			    return image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled;
		    });
		const uint32_t frame_num = static_cast<uint32_t>(m_context.GetGpu().GetFrameNum());
		LOGF("GraphicsRenderDispatchDirect: frame=%u shader=0x%016" PRIx64
		     " hash=0x%016" PRIx64 " tick=%" PRIu64 " completed_tick=%" PRIu64
		     " groups=%ux%ux%u mode=0x%08" PRIx32 " local=%ux%ux%u "
		     "buffers=%zu textures=%zu sampled=%zu storage=%zu samplers=%zu push=%u\n",
		     frame_num, sh_ctx.GetCs().cs_regs.data_addr, program.shader_hash,
		     m_context.GetCommandScheduler().CurrentTick(),
		     m_context.GetCommandScheduler().GetMasterSemaphore().KnownGpuTick(),
		     thread_group_x, thread_group_y, thread_group_z, mode,
		     input_info.threads_num[0], input_info.threads_num[1],
		     input_info.threads_num[2], program.info.buffers.size(), program.info.images.size(),
		     sampled_images, program.info.images.size() - sampled_images,
		     program.info.samplers.size(),
		     program.bindings.UsesPushData()
		         ? static_cast<uint32_t>(sizeof(ShaderRecompiler::IR::PushData))
		         : 0u);
		for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
			const auto& buffer = program.info.buffers[i];
			const auto  r      = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
			LOGF("  CS buffer[%u]: source=%u usage=%s addr=0x%012" PRIx64
			     " stride=%u records=%u format=%u\n",
			     i, buffer.source, buffer.written ? "read-write" : "read-only", r.Base48(),
			     r.Stride(), r.NumRecords(), r.RawFormat());
		}
		for (uint32_t i = 0; i < program.info.images.size(); i++) {
			const auto& image = program.info.images[i];
			const auto  r     = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[i]);
			const auto  max_mip = image.r128 ? r.LastLevel() : r.MaxMip();
			LOGF("  CS texture[%u]: source=%u usage=%s sampled=%s addr=0x%010" PRIx64
			     " type=%u fmt=%u extent=%ux%u depth=%u levels=%u tile=%u\n",
			     i, image.source, image.written ? "read-write" : "read-only",
			     image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled
			         ? "true"
			         : "false",
			     r.Base40(), static_cast<uint32_t>(r.Type()), static_cast<uint32_t>(r.Format()),
			     static_cast<uint32_t>(r.Width5()) + 1u, static_cast<uint32_t>(r.Height5()) + 1u,
			     static_cast<uint32_t>(r.Depth()) + 1u,
			     r.Type() == Prospero::ImageType::kColor2DMsaa ||
			             r.Type() == Prospero::ImageType::kColor2DMsaaArray
			         ? 1u
			         : static_cast<uint32_t>(max_mip) + 1u,
			     static_cast<uint32_t>(r.TileMode()));
		}
		for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
			const auto r = DecodeNativeDescriptor<ShaderSamplerResource>(
			    resources.samplers[program.info.samplers[i].snapshot_index]);
			LOGF("  CS sampler[%u]: source=%u clamp=%u/%u/%u filter=%u/%u/%u mip=%u "
			     "lod=%u-%u bias=%d\n",
			     i, program.info.samplers[i].source, static_cast<uint32_t>(r.ClampX()),
			     static_cast<uint32_t>(r.ClampY()), static_cast<uint32_t>(r.ClampZ()),
			     static_cast<uint32_t>(r.XyMagFilter()), static_cast<uint32_t>(r.XyMinFilter()),
			     static_cast<uint32_t>(r.ZFilter()), static_cast<uint32_t>(r.MipFilter()),
			     static_cast<uint32_t>(r.MinLod()), static_cast<uint32_t>(r.MaxLod()),
			     static_cast<int32_t>(r.LodBias()));
		}
	}

	pipeline.Bind(vk_buffer, vk::PipelineBindPoint::eCompute);
	const uint64_t     group_threads = uint64_t {std::max(input_info.threads_num[0], 1u)} *
	                                   std::max(input_info.threads_num[1], 1u) *
	                                   std::max(input_info.threads_num[2], 1u);
	if ((mode & DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE) != 0 && program.info.uses_gds &&
	    group_threads <= input_info.wave_size && !input_info.lds_storage) {
		PerfDiag::RecordOrderedAppend(uint64_t {thread_group_x} * thread_group_y * thread_group_z);
		// A single guest wave per group can run in launch order without a device-wide
		// spinlock. Keep the guest workgroup IDs when splitting the dispatch.
		for (uint32_t z = 0; z < thread_group_z; ++z) {
			for (uint32_t y = 0; y < thread_group_y; ++y) {
				for (uint32_t x = 0; x < thread_group_x; ++x) {
					if ((x | y | z) != 0u) {
						ShaderAccessBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
					}
					vk_buffer.dispatchBase(x, y, z, 1, 1, 1);
				}
			}
		}
	} else {
		vk_buffer.dispatch(thread_group_x, thread_group_y, thread_group_z);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);

	// The removed host fence also ordered read-only dispatches before later writers. A read-only
	// dispatch needs the ordering only, so skip the memory-visibility operation then.
	const bool writes_memory =
	    HasStorageWrites(input_info, bindings) || program.info.uses_dma || program.info.uses_gds ||
	    std::ranges::any_of(program.info.buffers,
	                        [](const auto& r) { return r.written || r.atomic; }) ||
	    std::ranges::any_of(program.info.images,
	                        [](const auto& r) { return r.written || r.atomic; });
	if (!async) [[likely]] {
		scheduler.GetGpuTimer().EndSpan(span);
	} else {
		PerfDiag::GetStats().async_dispatches.fetch_add(1, std::memory_order_relaxed);
	}
	target.EndCompute(access, writes_memory, false);
	FinishDepthWrites();
	ShaderBufferResource htile {};
	if (const auto masked = ResolveMaskedHtileFill(input_info, thread_group_x, htile)) {
		const bool keeps_stencil = *masked == HtileFill::ClearDepth;
		m_context.GetTextureCache().NoteMetaFill(
		    htile.Base48(), htile.GetSize(),
		    *masked == HtileFill::Expand ? 0xfu : (keeps_stencil ? 0x300u : 0u), false, keeps_stencil);
	} else if (fill_size != 0) {
		m_context.GetTextureCache().NoteMetaFill(fill.Base48(), fill_size, fill_value, false);
	}
	// After the binding, which had the images take this for any write.
	if (!image_fill || !m_context.GetTextureCache().NoteImageFill(image_fill->address, image_fill->size,
	                                                              image_fill->value,
	                                                              image_fill->head_bytes)) [[likely]] {
		ReportMissedImageClear(m_context.GetTextureCache(), input_info, groups, mode);
	}
	ResetBindings();
}

namespace {

constexpr uint32_t ThreadCountsSize = 6 * sizeof(uint32_t); // Group counts, then thread counts.

struct ThreadCountParams {
	uint64_t args;
	uint64_t counts;
	uint32_t group_size[3];
};

} // namespace

void RenderExecutor::CreateThreadCounts() {
	auto&                        graphics = m_context.GetGraphics();
	const vk::PushConstantRange  push {vk::ShaderStageFlagBits::eCompute, 0,
	                                   sizeof(ThreadCountParams)};
	vk::PipelineLayoutCreateInfo layout {};
	layout.pushConstantRangeCount = 1;
	layout.pPushConstantRanges    = &push;
	RequireVulkanSuccess(
	    graphics.device.createPipelineLayout(&layout, nullptr, &m_thread_counts_layout),
	    "create thread count pipeline layout");
	m_thread_counts_pipeline =
	    CreateComputePipeline(graphics.device, GPU_THREAD_COUNTS_SPV, m_thread_counts_layout,
	                          "create thread count pipeline");
	m_thread_counts = std::make_unique<Buffer>(
	    graphics, m_context.GetCommandScheduler(), MemoryUsage::DeviceLocal, 0,
	    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, 2 * ThreadCountsSize);
}

void RenderExecutor::ConvertThreadCounts(CommandBuffer& buffer, vk::DeviceAddress args,
                                         uint64_t args_addr, const ShaderComputeInputInfo& input) {
	ThreadCountParams params {args, m_thread_counts->BufferDeviceAddress() + m_thread_counts_offset, {}};
	for (uint32_t axis = 0; axis < 3u; ++axis) {
		params.group_size[axis] = std::max<uint32_t>(input.threads_num[axis], 1u);
	}
	// Handle orders this after the dispatch that wrote the arguments and the last one that read the
	// counts: the compute stage of its barrier includes the argument read before it. With two places the
	// barrier at the end of the last conversion has done that for the reads of this one, two dispatches ago.
	const bool joins   = g_thread_count_slots && !buffer.ComputeWrites(args_addr, 3 * sizeof(uint32_t));
	const auto command = joins ? buffer.Native() : buffer.Handle();
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_thread_counts_pipeline);
	command.pushConstants(m_thread_counts_layout, vk::ShaderStageFlagBits::eCompute, 0,
	                      sizeof(params), &params);
	command.dispatch(1, 1, 1);
	if (g_thread_count_slots) [[likely]] {
		(void)buffer.SyncAll(PerfDiag::ComputeBarrier::Command);
	} else {
		ShaderAccessBarrier(command, vk::PipelineStageFlagBits::eComputeShader);
	}
}

// Whether DispatchDirect may do something with known counts that an indirect dispatch cannot.
static bool NeedsKnownCounts(RenderContext& context, const ShaderComputeInputInfo& input) {
	using Kind            = ShaderRecompiler::IR::DescriptorBindingKind;
	const auto& program   = input.stage.module->info;
	const auto& info      = program.info;
	const auto& resources = *input.stage.resources;
	if (!info.images.empty() || info.uses_image_heap || info.uses_gds ||
	    program.bindings.descriptor_counts[static_cast<size_t>(Kind::SharedMemory)] != 0 ||
	    resources.uniform_fill.kind != ShaderRecompiler::IR::UniformFillKind::None) {
		return true;
	}
	for (uint32_t i = 0; i < info.buffers.size(); ++i) {
		if (info.buffers[i].written &&
		    context.GetTextureCache().IsMeta(
		        DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]).Base48())) {
			return true;
		}
	}
	return false;
}

bool RenderExecutor::DispatchIndirect(CommandBuffer& buffer, uint64_t args_addr, uint32_t mode,
                                      bool async_compute,
                                      std::vector<std::pair<uint64_t, uint64_t>>* missing) {
	EXIT_IF(args_addr == 0 || (args_addr & 3u) != 0);
	const bool counts_threads =
	    (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
	m_context.GetCommandScheduler().PopPendingOperations();
	Common::LockGuard lock(m_context.GetMutex());
	vk::DispatchIndirectCommand args {};
	if (!m_context.GetBufferCache().HasGpuDirtyBytes(args_addr, sizeof(args)) &&
	    LibKernel::Memory::TryReadBacking(args_addr, &args, sizeof(args)) &&
	    (args.x == 0 || args.y == 0 || args.z == 0)) {
		return true;
	}
	const auto& cs_regs = buffer.GetShaders().GetCs();
	if (cs_regs.cs_regs.data_addr == 0) {
		return true;
	}
	ShaderComputeInputInfo input_info {};
	input_info.async_compute = async_compute;
	input_info.indirect_args_address = args_addr;
	if (counts_threads) {
		input_info.dispatch_thread_dimensions = ThreadCountsByAddress;
	}
	m_context.GetImageHeap().BeginDraw();
	if (!m_context.GetPipelineCache().GetComputeProgram(cs_regs, input_info, missing)) return true;
	if (counts_threads && NeedsKnownCounts(m_context, input_info)) [[unlikely]] {
		m_cpu_thread_counts.insert(cs_regs.cs_regs.data_addr);
		ResetBindings();
		return false;
	}
	buffer.EndRendering();
	auto& pipeline = m_context.GetPipelineCache().GetComputePipeline(input_info);
	auto& bindings = m_compute_bindings;
	PrepareBindings(input_info.stage, bindings);
	PreparedBindings* descriptor_stage = &bindings;
	CacheDmaBases(m_context, input_info.stage);
	FindBuffers(std::span {&descriptor_stage, 1u});
	const auto& program = input_info.stage.module->info;
	if (program.info.uses_dma) {
		buffer.PrepareComputeBda();
	}
	PrepareRayQuery(m_context, input_info.stage, bindings);
	BindSharedMemory(m_context, input_info, bindings, args_addr);
	if (program.info.uses_image_heap) {
		m_context.GetImageHeap().Rebind(*this);
	}
	RebindImages(bindings);
	// Acquiring arguments can merge cache buffers; finalize shader bindings afterward.
	const auto [args_buffer, args_offset] = m_context.GetBufferCache().ObtainBuffer(
	    args_addr, sizeof(vk::DispatchIndirectCommand), false);
	EXIT_IF((args_offset & 3u) != 0);
	if (counts_threads) {
		if (m_thread_counts == nullptr) [[unlikely]] {
			CreateThreadCounts();
		}
		m_thread_counts_offset = g_thread_count_slots ? m_thread_counts_offset ^ ThreadCountsSize : 0u;
		if (const auto dword = program.bindings.dispatch_thread_dword;
		    dword != ShaderRecompiler::IR::PushData::NoStart) {
			const auto threads =
			    m_thread_counts->BufferDeviceAddress() + m_thread_counts_offset + 3 * sizeof(uint32_t);
			bindings.shader_data[dword]     = static_cast<uint32_t>(threads);
			bindings.shader_data[dword + 1] = static_cast<uint32_t>(threads >> 32u);
		}
	}
	RebindBuffers(bindings);
	if (counts_threads) {
		ConvertThreadCounts(buffer, args_buffer->BufferDeviceAddress() + args_offset, args_addr,
		                    input_info);
	}
	auto* access = DescribeAccess(input_info, bindings, mode);
	if (access) {
		access->reads.Add(args_addr, sizeof(vk::DispatchIndirectCommand));
	}
	const bool storage_writes =
	    HasStorageWrites(input_info, bindings) || (access && access->gds);
	const bool joins     = buffer.JoinsCompute(access, storage_writes);
	// Only counts: would the dispatch join without what it writes?
	if (auto* rows = joins || access == nullptr ? nullptr : ShaderRecompiler::IR::FullRows(program.shader_hash))
	    [[unlikely]] {
		auto writes = std::exchange(access->writes, {});
		if (buffer.JoinsCompute(access, storage_writes)) rows->barriers.fetch_add(1, std::memory_order_relaxed);
		access->writes = std::move(writes);
	}
	bindings.gds_ordered = !joins;
	CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
	               std::span {&descriptor_stage, 1u});
	const auto vk_buffer = buffer.Native();
	buffer.BeginCompute(access, storage_writes, joins);
	const auto span =
	    m_context.GetCommandScheduler().GetGpuTimer().BeginSpan(program.shader_hash, true, 0, joins);
	pipeline.Bind(vk_buffer, vk::PipelineBindPoint::eCompute);
	vk_buffer.dispatchIndirect(counts_threads ? m_thread_counts->Handle() : args_buffer->Handle(),
	                           counts_threads ? m_thread_counts_offset : args_offset);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
	m_context.GetCommandScheduler().GetGpuTimer().EndSpan(span);
	buffer.EndCompute(access, true, true);
	FinishDepthWrites();
	ResetBindings();
	return true;
}

} // namespace Libs::Graphics
