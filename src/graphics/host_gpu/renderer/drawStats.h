#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWSTATS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWSTATS_H_

#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/dynamicState.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::DrawStats {

[[nodiscard]] inline bool Enabled() noexcept {
	static const bool enabled = [] {
		const char* env = std::getenv("KYTY_DRAW_STATS");
		return PerfDiag::g_enabled && env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
	}();
	return enabled;
}

inline void HashCombine(uint64_t& h, uint64_t v) noexcept {
	v ^= v >> 33u;
	v *= 0xff51afd7ed558ccdULL;
	v ^= v >> 33u;
	v *= 0xc4ceb9fe1a85ec53ULL;
	v ^= v >> 33u;
	h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u);
}

inline void HashFloat(uint64_t& h, float f) noexcept {
	HashCombine(h, std::bit_cast<uint32_t>(f));
}

inline void HashBufferInfo(uint64_t& h, const vk::DescriptorBufferInfo& info) noexcept {
	HashCombine(h, reinterpret_cast<uintptr_t>(static_cast<VkBuffer>(info.buffer)));
	HashCombine(h, static_cast<uint64_t>(info.offset));
	HashCombine(h, static_cast<uint64_t>(info.range));
}

[[nodiscard]] inline uint64_t HashRenderState(const RenderState& state) noexcept {
	uint64_t h = 0x1001ULL;
	HashCombine(h, state.width);
	HashCombine(h, state.height);
	HashCombine(h, state.num_layers);
	HashCombine(h, state.num_color_attachments);
	for (uint32_t i = 0; i < state.num_color_attachments; ++i) {
		const auto& a = state.color_attachments[i];
		HashCombine(h, reinterpret_cast<uintptr_t>(static_cast<VkImageView>(a.image_view)));
		HashCombine(h, static_cast<uint64_t>(a.image_layout));
	}
	const auto& d = state.depth_stencil_attachment;
	HashCombine(h, reinterpret_cast<uintptr_t>(static_cast<VkImageView>(d.image_view)));
	HashCombine(h, static_cast<uint64_t>(d.image_layout));
	HashCombine(h, (static_cast<uint64_t>(d.has_depth) << 0u) |
	                   (static_cast<uint64_t>(d.depth_clear) << 1u) |
	                   (static_cast<uint64_t>(d.has_stencil) << 2u) |
	                   (static_cast<uint64_t>(d.stencil_clear) << 3u));
	return h;
}

[[nodiscard]] inline uint64_t HashDynamicState(const DynamicState& ds) noexcept {
	uint64_t h = 0x2002ULL;
	HashCombine(h, ds.num_viewports);
	for (uint32_t i = 0; i < ds.num_viewports; ++i) {
		const auto& v = ds.viewports[i];
		HashFloat(h, v.x);
		HashFloat(h, v.y);
		HashFloat(h, v.width);
		HashFloat(h, v.height);
		HashFloat(h, v.minDepth);
		HashFloat(h, v.maxDepth);
	}
	HashCombine(h, ds.num_scissors);
	for (uint32_t i = 0; i < ds.num_scissors; ++i) {
		const auto& s = ds.scissors[i];
		HashCombine(h, static_cast<uint32_t>(s.offset.x));
		HashCombine(h, static_cast<uint32_t>(s.offset.y));
		HashCombine(h, s.extent.width);
		HashCombine(h, s.extent.height);
	}
	HashCombine(h, (static_cast<uint64_t>(ds.depth_test_enabled) << 0u) |
	                   (static_cast<uint64_t>(ds.depth_write_enabled) << 1u) |
	                   (static_cast<uint64_t>(ds.depth_bounds_test_enabled) << 2u) |
	                   (static_cast<uint64_t>(ds.depth_bias_enabled) << 3u) |
	                   (static_cast<uint64_t>(ds.stencil_test_enabled) << 4u));
	HashCombine(h, static_cast<uint64_t>(ds.depth_compare_op));
	if (ds.depth_bounds_test_enabled) {
		HashFloat(h, ds.depth_bounds_min);
		HashFloat(h, ds.depth_bounds_max);
	}
	if (ds.depth_bias_enabled) {
		HashFloat(h, ds.depth_bias_constant);
		HashFloat(h, ds.depth_bias_clamp);
		HashFloat(h, ds.depth_bias_slope);
	}
	if (ds.stencil_test_enabled) {
		const auto hash_ops = [&](const StencilOps& ops) {
			HashCombine(h, (static_cast<uint64_t>(ops.fail_op) << 0u) |
			                   (static_cast<uint64_t>(ops.pass_op) << 8u) |
			                   (static_cast<uint64_t>(ops.depth_fail_op) << 16u) |
			                   (static_cast<uint64_t>(ops.compare_op) << 24u));
		};
		hash_ops(ds.stencil_front_ops);
		HashCombine(h, ds.stencil_front_reference);
		HashCombine(h, ds.stencil_front_write_mask);
		HashCombine(h, ds.stencil_front_compare_mask);
		hash_ops(ds.stencil_back_ops);
		HashCombine(h, ds.stencil_back_reference);
		HashCombine(h, ds.stencil_back_write_mask);
		HashCombine(h, ds.stencil_back_compare_mask);
	}
	HashCombine(h, static_cast<uint32_t>(ds.cull_mode));
	HashCombine(h, static_cast<uint64_t>(ds.front_face));
	for (float c: ds.blend_constants) {
		HashFloat(h, c);
	}
	HashFloat(h, ds.line_width);
	HashCombine(h, static_cast<uint32_t>(ds.feedback_loop_aspects));
	return h;
}

enum class DrawKind : uint8_t {
	Direct = 0,
	MeshDirect,
	Indirect,
	IndirectCount,
	InstanceAddrIndirect,
	MeshTask,
	Count
};

struct DrawRecord {
	uint64_t pass_id          = 0;
	uint64_t pipeline_id      = 0;
	uint64_t vs_hash          = 0;
	uint64_t ps_hash          = 0;
	uint64_t targets_hash     = 0;
	uint64_t dynamic_hash     = 0;
	uint64_t bindings_hash    = 0;
	uint64_t images_hash      = 0;
	uint64_t samplers_hash    = 0;
	uint64_t buffers_hash     = 0;
	uint64_t srt_hash         = 0;
	uint64_t vbib_hash        = 0;
	uint64_t push_hash        = 0;
	uint64_t draw_params_hash = 0;
	DrawKind kind             = DrawKind::Direct;
	bool     shader_writes    = false;
};

struct PipelineStat {
	uint64_t vs_hash        = 0;
	uint64_t ps_hash        = 0;
	uint64_t draws          = 0;
	uint64_t runs           = 0;
	uint64_t same_run_pairs = 0;
	uint64_t diff_none      = 0;
	uint64_t diff_b_only    = 0;
	uint64_t diff_p_only    = 0;
	uint64_t diff_bp_only   = 0;
	uint64_t diff_has_v     = 0;
};

struct Collector {
	// Per-interval draw counts.
	uint64_t                                                  total_draws = 0;
	std::array<uint64_t, static_cast<size_t>(DrawKind::Count)> draws_by_kind {};

	// Run tracking (same pass/targets + pipeline + dynamic state, no shader write hazard).
	bool       has_prev        = false;
	DrawRecord prev {};
	uint32_t   current_run_len = 0;
	std::vector<uint32_t>      run_lengths;
	// Histogram buckets: [0]=1, [1]=2-3, [2]=4-7, [3]=8-15, [4]=16-31, [5]=32-63, [6]=64+.
	std::array<uint64_t, 7>    bucket_runs {};
	std::array<uint64_t, 7>    bucket_draws {};
	uint64_t                   total_runs         = 0;
	uint64_t                   total_run_draws    = 0;
	uint64_t                   draws_in_run_ge2   = 0;
	uint64_t                   draws_in_run_ge4   = 0;
	uint64_t                   draws_in_run_ge8   = 0;
	uint64_t                   max_run_len        = 0;
	// Why runs broke (within a frame).
	uint64_t                   break_pass         = 0;
	uint64_t                   break_pipeline     = 0;
	uint64_t                   break_dynamic      = 0;
	uint64_t                   break_shader_write = 0;

	// Consecutive pair diffs within the same run: bit0=B (bindings), bit1=V (vb/ib), bit2=P (push).
	std::array<uint64_t, 8> diff_counts {};
	uint64_t                b_diff_images   = 0;
	uint64_t                b_diff_samplers = 0;
	uint64_t                b_diff_buffers  = 0;
	uint64_t                b_diff_srt      = 0;

	// Per-pipeline stats for top hot pipelines.
	std::unordered_map<uint64_t, PipelineStat> pipeline_stats;

	// Indirect draw 0-instance inspection (wait-free).
	static constexpr uint32_t IndirectRingSlots   = 65536u;
	static constexpr uint32_t IndirectCopyCap     = 256u;
	static constexpr uint32_t IndirectCountRecCap = 64u;
	struct IndirectSlot {
		uint64_t tick      = 0;
		uint32_t rec_index = 0;
		uint8_t  kind      = 0; // 1=gpu_args_inst, 2=gpu_count, 3=gpu_count_rec, 4=gpu_inst_addr
	};
	std::unique_ptr<Buffer>                      indirect_ring_buf;
	std::array<IndirectSlot, IndirectRingSlots>  indirect_ring {};
	uint64_t                                     ring_head      = 0;
	uint64_t                                     ring_tail      = 0;
	uint32_t                                     last_gpu_count = 0;

	uint64_t indirect_gpu_args_calls          = 0;
	uint64_t indirect_gpu_args_records        = 0;
	uint64_t indirect_gpu_count_calls         = 0;
	uint64_t indirect_gpu_count_max_records   = 0;
	uint64_t indirect_gpu_inst_addr_calls     = 0;
	uint64_t indirect_gpu_eval_zero_inst      = 0;
	uint64_t indirect_gpu_eval_nonzero_inst   = 0;
	uint64_t indirect_gpu_eval_inst_addr_zero = 0;
	uint64_t indirect_gpu_eval_inst_addr_nz   = 0;
	uint64_t indirect_gpu_eval_count_zero     = 0;
	uint64_t indirect_gpu_eval_count_nonzero  = 0;
	uint64_t indirect_gpu_eval_count_draws    = 0;
	uint64_t indirect_gpu_overflow_records    = 0;
	uint64_t indirect_cpu_visible_calls       = 0;
	uint64_t indirect_cpu_visible_records     = 0;
	uint64_t indirect_cpu_zero_inst_calls     = 0;
	uint64_t indirect_cpu_zero_inst_records   = 0;
	uint64_t indirect_cpu_zero_count_records  = 0;
	uint64_t indirect_cpu_unreadable_records  = 0;
	uint64_t indirect_cpu_fallback_zero_inst  = 0;

	// Logical pass tracking so stats-only EndRendering() doesn't split runs.
	uint64_t last_open_pass    = 0;
	uint64_t last_logical_pass = 0;

	// Frame-to-frame draw list repetition.
	std::vector<uint64_t> curr_draw_state;
	std::vector<uint64_t> curr_draw_full;
	std::vector<uint64_t> curr_pass_sigs;
	uint64_t              curr_pass_id  = 0;
	uint64_t              curr_pass_sig = 0;

	std::vector<uint64_t> prev_draw_state;
	std::vector<uint64_t> prev_draw_state_sorted;
	std::vector<uint64_t> prev_draw_full;
	std::vector<uint64_t> prev_draw_full_sorted;
	std::vector<uint64_t> prev_pass_sigs_sorted;

	uint64_t rep_frames       = 0;
	uint64_t rep_exact_frames = 0;
	uint64_t rep_draws_total  = 0;
	uint64_t rep_pos_state    = 0;
	uint64_t rep_pos_full     = 0;
	uint64_t rep_bag_state    = 0;
	uint64_t rep_bag_full     = 0;
	uint64_t rep_passes_total = 0;
	uint64_t rep_passes_match = 0;

	static size_t BucketIndex(uint32_t len) noexcept {
		if (len <= 1) return 0;
		if (len <= 3) return 1;
		if (len <= 7) return 2;
		if (len <= 15) return 3;
		if (len <= 31) return 4;
		if (len <= 63) return 5;
		return 6;
	}

	void FlushRun() {
		if (current_run_len == 0) return;
		const uint32_t len = current_run_len;
		current_run_len    = 0;
		total_runs++;
		total_run_draws += len;
		if (len > max_run_len) max_run_len = len;
		const size_t b = BucketIndex(len);
		bucket_runs[b]++;
		bucket_draws[b] += len;
		if (len >= 2) draws_in_run_ge2 += len;
		if (len >= 4) draws_in_run_ge4 += len;
		if (len >= 8) draws_in_run_ge8 += len;
		if (run_lengths.size() < 262144u) {
			run_lengths.push_back(len);
		}
	}

	void FlushPass() {
		if (curr_pass_id != 0) {
			curr_pass_sigs.push_back(curr_pass_sig);
			curr_pass_id  = 0;
			curr_pass_sig = 0;
		}
	}

	void RecordDraw(const DrawRecord& rec) {
		total_draws++;
		draws_by_kind[static_cast<size_t>(rec.kind)]++;

		auto& pstat   = pipeline_stats[rec.pipeline_id];
		pstat.vs_hash = rec.vs_hash;
		pstat.ps_hash = rec.ps_hash;
		pstat.draws++;

		const bool same_pass     = has_prev && rec.pass_id == prev.pass_id &&
		                           rec.targets_hash == prev.targets_hash;
		const bool same_pipeline = same_pass && rec.pipeline_id == prev.pipeline_id;
		const bool same_dynamic  = same_pipeline && rec.dynamic_hash == prev.dynamic_hash;
		const bool can_continue  = same_dynamic && !prev.shader_writes && !rec.shader_writes;

		if (can_continue) {
			current_run_len++;
			pstat.same_run_pairs++;
			const uint32_t b_diff = rec.bindings_hash != prev.bindings_hash ? 1u : 0u;
			const uint32_t v_diff = rec.vbib_hash != prev.vbib_hash ? 2u : 0u;
			const uint32_t p_diff = rec.push_hash != prev.push_hash ? 4u : 0u;
			const uint32_t mask   = b_diff | v_diff | p_diff;
			diff_counts[mask]++;
			if (b_diff != 0) {
				if (rec.images_hash != prev.images_hash) b_diff_images++;
				if (rec.samplers_hash != prev.samplers_hash) b_diff_samplers++;
				if (rec.buffers_hash != prev.buffers_hash) b_diff_buffers++;
				if (rec.srt_hash != prev.srt_hash) b_diff_srt++;
			}
			if (mask == 0) pstat.diff_none++;
			else if (mask == 1) pstat.diff_b_only++;
			else if (mask == 4) pstat.diff_p_only++;
			else if (mask == 5) pstat.diff_bp_only++;
			else pstat.diff_has_v++;
		} else {
			if (has_prev) {
				if (!same_pass) break_pass++;
				else if (!same_pipeline) break_pipeline++;
				else if (!same_dynamic) break_dynamic++;
				else break_shader_write++;
			}
			FlushRun();
			current_run_len = 1;
			pstat.runs++;
		}
		prev     = rec;
		has_prev = true;

		// Frame-to-frame signatures.
		uint64_t sig_state = 0x3003ULL;
		HashCombine(sig_state, rec.pipeline_id);
		HashCombine(sig_state, rec.targets_hash);
		HashCombine(sig_state, rec.dynamic_hash);
		HashCombine(sig_state, rec.draw_params_hash);
		uint64_t sig_full = sig_state;
		HashCombine(sig_full, rec.bindings_hash);
		HashCombine(sig_full, rec.vbib_hash);
		HashCombine(sig_full, rec.push_hash);

		curr_draw_state.push_back(sig_state);
		curr_draw_full.push_back(sig_full);
		if (rec.pass_id != curr_pass_id) {
			FlushPass();
			curr_pass_id  = rec.pass_id;
			curr_pass_sig = 0x4004ULL;
		}
		HashCombine(curr_pass_sig, sig_state);
	}

	void RecordIndirect(BufferCache& cache, uint64_t args_addr, uint32_t count, uint32_t stride,
	                    uint64_t count_addr, uint64_t instance_count_addr, bool indexed) {
		if (instance_count_addr != 0) {
			indirect_gpu_inst_addr_calls++;
			return;
		}
		if (args_addr == 0) {
			return;
		}
		if (count_addr != 0) {
			if (cache.HasGpuDirtyBytes(count_addr, sizeof(uint32_t))) {
				indirect_gpu_count_calls++;
				indirect_gpu_count_max_records += count;
				return;
			}
			uint32_t cpu_count = 0;
			if (!LibKernel::Memory::TryReadBacking(count_addr, &cpu_count, sizeof(cpu_count))) {
				indirect_gpu_count_calls++;
				indirect_gpu_count_max_records += count;
				return;
			}
			count = std::min(count, cpu_count);
			if (count == 0) {
				indirect_cpu_visible_calls++;
				indirect_cpu_zero_inst_calls++;
				return;
			}
		}
		if (count == 0) {
			indirect_cpu_visible_calls++;
			indirect_cpu_zero_inst_calls++;
			return;
		}
		const uint64_t rec_size = indexed ? sizeof(vk::DrawIndexedIndirectCommand)
		                                  : sizeof(vk::DrawIndirectCommand);
		const uint64_t total_size = static_cast<uint64_t>(count - 1u) * stride + rec_size;
		if (cache.HasGpuDirtyBytes(args_addr, total_size)) {
			indirect_gpu_args_calls++;
			indirect_gpu_args_records += count;
			return;
		}
		indirect_cpu_visible_calls++;
		indirect_cpu_visible_records += count;
		const uint32_t limit = std::min<uint32_t>(count, 4096u);
		uint32_t       zero_inst = 0;
		for (uint32_t i = 0; i < limit; ++i) {
			const uint64_t addr = args_addr + static_cast<uint64_t>(i) * stride;
			uint32_t       words[2] {};
			if (!LibKernel::Memory::TryReadBacking(addr, words, sizeof(words))) {
				indirect_cpu_unreadable_records++;
				continue;
			}
			if (words[1] == 0) {
				zero_inst++;
				indirect_cpu_zero_inst_records++;
			}
			if (words[0] == 0) {
				indirect_cpu_zero_count_records++;
			}
		}
		if (limit > 0 && zero_inst == limit) {
			indirect_cpu_zero_inst_calls++;
		}
	}

	static uint64_t SortedIntersectionSize(const std::vector<uint64_t>& a,
	                                       const std::vector<uint64_t>& b) noexcept {
		size_t   i = 0, j = 0;
		uint64_t matches = 0;
		while (i < a.size() && j < b.size()) {
			if (a[i] == b[j]) {
				matches++;
				i++;
				j++;
			} else if (a[i] < b[j]) {
				i++;
			} else {
				j++;
			}
		}
		return matches;
	}

	void EnsureRingBuffer(GraphicContext& graphics, CommandScheduler& scheduler) {
		if (!indirect_ring_buf) {
			indirect_ring_buf = std::make_unique<Buffer>(
			    graphics, scheduler, MemoryUsage::Download, 0,
			    vk::BufferUsageFlagBits::eTransferDst,
			    static_cast<uint64_t>(IndirectRingSlots) * sizeof(uint32_t));
		}
	}

	void PollIndirectReadbacks(CommandScheduler& scheduler) {
		if (!indirect_ring_buf || ring_head == ring_tail) {
			return;
		}
		bool     invalidated = false;
		const auto mapped    = indirect_ring_buf->Mapped();
		while (ring_head < ring_tail) {
			const uint32_t idx  = static_cast<uint32_t>(ring_head % IndirectRingSlots);
			const auto&    slot = indirect_ring[idx];
			if (!scheduler.IsFree(slot.tick)) {
				break;
			}
			if (!invalidated) {
				indirect_ring_buf->Invalidate(0, indirect_ring_buf->Size());
				invalidated = true;
			}
			uint32_t val = 0;
			std::memcpy(&val, mapped.data() + static_cast<size_t>(idx) * sizeof(uint32_t),
			            sizeof(uint32_t));
			switch (slot.kind) {
				case 1:
					if (val == 0) indirect_gpu_eval_zero_inst++;
					else indirect_gpu_eval_nonzero_inst++;
					break;
				case 2:
					last_gpu_count = val;
					if (val == 0) {
						indirect_gpu_eval_count_zero++;
					} else {
						indirect_gpu_eval_count_nonzero++;
						indirect_gpu_eval_count_draws += val;
					}
					break;
				case 3:
					if (slot.rec_index < last_gpu_count) {
						if (val == 0) indirect_gpu_eval_zero_inst++;
						else indirect_gpu_eval_nonzero_inst++;
					}
					break;
				case 4:
					if (val == 0) indirect_gpu_eval_inst_addr_zero++;
					else indirect_gpu_eval_inst_addr_nz++;
					break;
				default: break;
			}
			ring_head++;
		}
	}

	// Records wait-free vkCmdCopyBuffer of GPU-written indirect instanceCount / drawCount dwords
	// into the host-visible readback ring. Must be called BEFORE BeginRendering (calls EndRendering
	// if a pass is currently open). Returns true if it ended an open pass.
	bool QueueGpuIndirectCopy(CommandBuffer& buffer, BufferCache& cache,
	                          GraphicContext& graphics, CommandScheduler& scheduler,
	                          uint64_t args_addr, uint32_t count, uint32_t stride,
	                          uint64_t count_addr, uint64_t instance_count_addr, bool indexed,
	                          std::pair<Buffer*, uint64_t> args_buffer,
	                          std::pair<Buffer*, uint64_t> count_buffer) {
		if (instance_count_addr == 0 && args_addr == 0) {
			return false;
		}
		bool need_inst_addr = instance_count_addr != 0 && args_buffer.first != nullptr;
		bool need_count     = false;
		bool need_args      = false;
		uint32_t rec_to_copy = 0;
		if (!need_inst_addr && args_addr != 0 && args_buffer.first != nullptr) {
			if (count_addr != 0 && count_buffer.first != nullptr &&
			    cache.HasGpuDirtyBytes(count_addr, sizeof(uint32_t))) {
				need_count  = true;
				rec_to_copy = std::min<uint32_t>(count, IndirectCountRecCap);
			} else {
				uint32_t eff_count = count;
				if (count_addr != 0) {
					uint32_t cpu_count = 0;
					if (LibKernel::Memory::TryReadBacking(count_addr, &cpu_count, sizeof(cpu_count))) {
						eff_count = std::min(eff_count, cpu_count);
					}
				}
				if (eff_count > 0) {
					const uint64_t rec_size = indexed ? sizeof(vk::DrawIndexedIndirectCommand)
					                                  : sizeof(vk::DrawIndirectCommand);
					const uint64_t total_size =
					    static_cast<uint64_t>(eff_count - 1u) * stride + rec_size;
					if (cache.HasGpuDirtyBytes(args_addr, total_size)) {
						need_args   = true;
						rec_to_copy = std::min<uint32_t>(eff_count, IndirectCopyCap);
						count       = eff_count;
					}
				}
			}
		}
		if (!need_inst_addr && !need_count && !need_args) {
			return false;
		}

		EnsureRingBuffer(graphics, scheduler);
		const uint32_t needed = (need_inst_addr ? 1u : 0u) + (need_count ? 1u + rec_to_copy : 0u) +
		                        (need_args ? rec_to_copy : 0u);
		if (ring_tail - ring_head + needed > IndirectRingSlots) {
			PollIndirectReadbacks(scheduler);
		}
		if (ring_tail - ring_head + needed > IndirectRingSlots) {
			indirect_gpu_overflow_records += needed;
			return false;
		}
		if (need_args && count > IndirectCopyCap) {
			indirect_gpu_overflow_records += (count - IndirectCopyCap);
		} else if (need_count && count > IndirectCountRecCap) {
			indirect_gpu_overflow_records += (count - IndirectCountRecCap);
		}

		const bool was_open = buffer.OpenPass() != 0;
		if (was_open) {
			buffer.EndRendering();
		}
		auto vk_buf = buffer.Handle();
		const vk::MemoryBarrier barrier {
		    .srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite,
		    .dstAccessMask = vk::AccessFlagBits::eTransferRead};
		vk_buf.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
		                       vk::PipelineStageFlagBits::eTransfer, {}, 1, &barrier, 0, nullptr,
		                       0, nullptr);

		const uint64_t tick = scheduler.CurrentTick();
		const auto     dst  = indirect_ring_buf->Handle();

		const auto emit_host_barrier = [&]() {
			const vk::MemoryBarrier host_barrier {
			    .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
			    .dstAccessMask = vk::AccessFlagBits::eHostRead};
			vk_buf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
			                       vk::PipelineStageFlagBits::eHost, {}, 1, &host_barrier, 0,
			                       nullptr, 0, nullptr);
		};

		if (need_inst_addr) {
			const uint32_t idx = static_cast<uint32_t>(ring_tail % IndirectRingSlots);
			indirect_ring[idx] = {tick, 0, 4};
			ring_tail++;
			const vk::BufferCopy region {
			    args_buffer.second + offsetof(vk::DrawIndirectCommand, instanceCount),
			    static_cast<vk::DeviceSize>(idx) * sizeof(uint32_t), sizeof(uint32_t)};
			vk_buf.copyBuffer(args_buffer.first->Handle(), dst, 1, &region);
			emit_host_barrier();
			return was_open;
		}

		if (need_count) {
			const uint32_t cidx = static_cast<uint32_t>(ring_tail % IndirectRingSlots);
			indirect_ring[cidx] = {tick, 0, 2};
			ring_tail++;
			const vk::BufferCopy cregion {count_buffer.second,
			                              static_cast<vk::DeviceSize>(cidx) * sizeof(uint32_t),
			                              sizeof(uint32_t)};
			vk_buf.copyBuffer(count_buffer.first->Handle(), dst, 1, &cregion);
		}

		if (rec_to_copy > 0) {
			std::array<vk::BufferCopy, IndirectCopyCap> regions {};
			const uint8_t kind = need_count ? 3 : 1;
			for (uint32_t i = 0; i < rec_to_copy; ++i) {
				const uint32_t idx = static_cast<uint32_t>(ring_tail % IndirectRingSlots);
				indirect_ring[idx] = {tick, i, kind};
				ring_tail++;
				regions[i] = {args_buffer.second + static_cast<uint64_t>(i) * stride +
				                  offsetof(vk::DrawIndirectCommand, instanceCount),
				              static_cast<vk::DeviceSize>(idx) * sizeof(uint32_t),
				              sizeof(uint32_t)};
			}
			vk_buf.copyBuffer(args_buffer.first->Handle(), dst, rec_to_copy, regions.data());
		}
		emit_host_barrier();
		return was_open;
	}

	void OnFrameEnd(CommandScheduler& scheduler) {
		PollIndirectReadbacks(scheduler);
		FlushRun();
		has_prev          = false;
		last_open_pass    = 0;
		last_logical_pass = 0;
		FlushPass();

		auto curr_state_sorted = curr_draw_state;
		std::ranges::sort(curr_state_sorted);
		auto curr_full_sorted = curr_draw_full;
		std::ranges::sort(curr_full_sorted);
		auto curr_pass_sorted = curr_pass_sigs;
		std::ranges::sort(curr_pass_sorted);

		if (!prev_draw_state.empty() && !curr_draw_state.empty()) {
			rep_frames++;
			rep_draws_total += curr_draw_state.size();
			if (curr_draw_state == prev_draw_state) {
				rep_exact_frames++;
			}
			const size_t n = std::min(curr_draw_state.size(), prev_draw_state.size());
			for (size_t i = 0; i < n; ++i) {
				if (curr_draw_state[i] == prev_draw_state[i]) rep_pos_state++;
				if (curr_draw_full[i] == prev_draw_full[i]) rep_pos_full++;
			}
			rep_bag_state += SortedIntersectionSize(curr_state_sorted, prev_draw_state_sorted);
			rep_bag_full += SortedIntersectionSize(curr_full_sorted, prev_draw_full_sorted);
			rep_passes_total += curr_pass_sorted.size();
			rep_passes_match += SortedIntersectionSize(curr_pass_sorted, prev_pass_sigs_sorted);
		}

		prev_draw_state        = std::move(curr_draw_state);
		prev_draw_state_sorted = std::move(curr_state_sorted);
		prev_draw_full         = std::move(curr_draw_full);
		prev_draw_full_sorted  = std::move(curr_full_sorted);
		prev_pass_sigs_sorted  = std::move(curr_pass_sorted);
		curr_draw_state.clear();
		curr_draw_full.clear();
		curr_pass_sigs.clear();
	}

	void Print(FILE* out, double seconds, uint64_t frames_in_interval) {
		const double frames = static_cast<double>(std::max<uint64_t>(frames_in_interval, 1));
		const auto   pct    = [](uint64_t num, uint64_t den) -> double {
			return den > 0 ? 100.0 * static_cast<double>(num) / static_cast<double>(den) : 0.0;
		};

		std::fprintf(out,
		             "  DRAW_STATS (%.2fs, %.0f frames): total=%.1f/f (direct=%.1f mesh=%.1f "
		             "indirect=%.1f indirect_cnt=%.1f inst_addr=%.1f mesh_task=%.1f)\n",
		             seconds, frames, total_draws / frames,
		             draws_by_kind[static_cast<size_t>(DrawKind::Direct)] / frames,
		             draws_by_kind[static_cast<size_t>(DrawKind::MeshDirect)] / frames,
		             draws_by_kind[static_cast<size_t>(DrawKind::Indirect)] / frames,
		             draws_by_kind[static_cast<size_t>(DrawKind::IndirectCount)] / frames,
		             draws_by_kind[static_cast<size_t>(DrawKind::InstanceAddrIndirect)] / frames,
		             draws_by_kind[static_cast<size_t>(DrawKind::MeshTask)] / frames);

		// Run length stats.
		double   mean_run = total_runs > 0
		                        ? static_cast<double>(total_run_draws) / static_cast<double>(total_runs)
		                        : 0.0;
		uint32_t med_run = 0, p90_run = 0;
		if (!run_lengths.empty()) {
			std::ranges::sort(run_lengths);
			med_run = run_lengths[run_lengths.size() / 2u];
			p90_run = run_lengths[(run_lengths.size() * 9u) / 10u];
		}
		std::fprintf(out,
		             "    RUNS (same pipeline+targets+dyn): runs=%.1f/f mean=%.2f med=%u p90=%u "
		             "max=%llu | draws in >=2: %.1f%% >=4: %.1f%% >=8: %.1f%%\n",
		             total_runs / frames, mean_run, med_run, p90_run,
		             static_cast<unsigned long long>(max_run_len),
		             pct(draws_in_run_ge2, total_run_draws),
		             pct(draws_in_run_ge4, total_run_draws),
		             pct(draws_in_run_ge8, total_run_draws));
		std::fprintf(out,
		             "    RUN_HIST (runs/draws%%): [1]=%llu/%.1f%% [2-3]=%llu/%.1f%% "
		             "[4-7]=%llu/%.1f%% [8-15]=%llu/%.1f%% [16-31]=%llu/%.1f%% "
		             "[32-63]=%llu/%.1f%% [64+]=%llu/%.1f%% | breaks: pass=%llu pipe=%llu "
		             "dyn=%llu shwr=%llu\n",
		             static_cast<unsigned long long>(bucket_runs[0]), pct(bucket_draws[0], total_run_draws),
		             static_cast<unsigned long long>(bucket_runs[1]), pct(bucket_draws[1], total_run_draws),
		             static_cast<unsigned long long>(bucket_runs[2]), pct(bucket_draws[2], total_run_draws),
		             static_cast<unsigned long long>(bucket_runs[3]), pct(bucket_draws[3], total_run_draws),
		             static_cast<unsigned long long>(bucket_runs[4]), pct(bucket_draws[4], total_run_draws),
		             static_cast<unsigned long long>(bucket_runs[5]), pct(bucket_draws[5], total_run_draws),
		             static_cast<unsigned long long>(bucket_runs[6]), pct(bucket_draws[6], total_run_draws),
		             static_cast<unsigned long long>(break_pass),
		             static_cast<unsigned long long>(break_pipeline),
		             static_cast<unsigned long long>(break_dynamic),
		             static_cast<unsigned long long>(break_shader_write));

		// Consecutive diff breakdown within runs.
		uint64_t total_pairs = 0;
		for (uint64_t c: diff_counts) total_pairs += c;
		std::fprintf(out,
		             "    IN_RUN_DIFFS (%llu pairs = %.1f%% of draws): none=%.1f%% B_only=%.1f%% "
		             "V_only=%.1f%% P_only=%.1f%% B+V=%.1f%% B+P=%.1f%% V+P=%.1f%% B+V+P=%.1f%% | "
		             "B_sub: img=%llu smp=%llu buf=%llu srt=%llu\n",
		             static_cast<unsigned long long>(total_pairs), pct(total_pairs, total_draws),
		             pct(diff_counts[0], total_pairs), pct(diff_counts[1], total_pairs),
		             pct(diff_counts[2], total_pairs), pct(diff_counts[4], total_pairs),
		             pct(diff_counts[3], total_pairs), pct(diff_counts[5], total_pairs),
		             pct(diff_counts[6], total_pairs), pct(diff_counts[7], total_pairs),
		             static_cast<unsigned long long>(b_diff_images),
		             static_cast<unsigned long long>(b_diff_samplers),
		             static_cast<unsigned long long>(b_diff_buffers),
		             static_cast<unsigned long long>(b_diff_srt));

		// Frame-to-frame repetition.
		std::fprintf(out,
		             "    FRAME_REPEAT (%llu pairs, exact=%llu): pos_state=%.1f%% pos_full=%.1f%% "
		             "bag_state=%.1f%% bag_full=%.1f%% | pass_repeat=%.1f%% (%llu/%llu)\n",
		             static_cast<unsigned long long>(rep_frames),
		             static_cast<unsigned long long>(rep_exact_frames),
		             pct(rep_pos_state, rep_draws_total), pct(rep_pos_full, rep_draws_total),
		             pct(rep_bag_state, rep_draws_total), pct(rep_bag_full, rep_draws_total),
		             pct(rep_passes_match, rep_passes_total),
		             static_cast<unsigned long long>(rep_passes_match),
		             static_cast<unsigned long long>(rep_passes_total));

		// Indirect 0-instance stats.
		const uint64_t gpu_eval_total = indirect_gpu_eval_zero_inst + indirect_gpu_eval_nonzero_inst;
		const uint64_t inst_addr_total =
		    indirect_gpu_eval_inst_addr_zero + indirect_gpu_eval_inst_addr_nz;
		std::fprintf(out,
		             "    INDIRECT_ZERO_INST: cpu_vis=%llu calls (%llu recs) -> zero_inst=%llu "
		             "calls (%llu recs, %.1f%%), zero_cnt=%llu recs, unread=%llu | "
		             "cpu_fallback_zero=%llu\n",
		             static_cast<unsigned long long>(indirect_cpu_visible_calls),
		             static_cast<unsigned long long>(indirect_cpu_visible_records),
		             static_cast<unsigned long long>(indirect_cpu_zero_inst_calls),
		             static_cast<unsigned long long>(indirect_cpu_zero_inst_records),
		             pct(indirect_cpu_zero_inst_records, indirect_cpu_visible_records),
		             static_cast<unsigned long long>(indirect_cpu_zero_count_records),
		             static_cast<unsigned long long>(indirect_cpu_unreadable_records),
		             static_cast<unsigned long long>(indirect_cpu_fallback_zero_inst));
		std::fprintf(out,
		             "    INDIRECT_GPU_READBACK (wait-free): queued args=%llu (%llu recs) "
		             "count=%llu (max %llu recs) inst_addr=%llu | evaluated recs: zero=%llu "
		             "nonzero=%llu (%.1f%% zero) | inst_addr: zero=%llu nonzero=%llu (%.1f%% zero) "
		             "| count_draws: zero_cnt=%llu nonzero_cnt=%llu (sum %llu draws) | "
		             "pending=%llu overflow=%llu\n",
		             static_cast<unsigned long long>(indirect_gpu_args_calls),
		             static_cast<unsigned long long>(indirect_gpu_args_records),
		             static_cast<unsigned long long>(indirect_gpu_count_calls),
		             static_cast<unsigned long long>(indirect_gpu_count_max_records),
		             static_cast<unsigned long long>(indirect_gpu_inst_addr_calls),
		             static_cast<unsigned long long>(indirect_gpu_eval_zero_inst),
		             static_cast<unsigned long long>(indirect_gpu_eval_nonzero_inst),
		             pct(indirect_gpu_eval_zero_inst, gpu_eval_total),
		             static_cast<unsigned long long>(indirect_gpu_eval_inst_addr_zero),
		             static_cast<unsigned long long>(indirect_gpu_eval_inst_addr_nz),
		             pct(indirect_gpu_eval_inst_addr_zero, inst_addr_total),
		             static_cast<unsigned long long>(indirect_gpu_eval_count_zero),
		             static_cast<unsigned long long>(indirect_gpu_eval_count_nonzero),
		             static_cast<unsigned long long>(indirect_gpu_eval_count_draws),
		             static_cast<unsigned long long>(ring_tail - ring_head),
		             static_cast<unsigned long long>(indirect_gpu_overflow_records));

		// Top 5 hottest pipelines.
		std::vector<std::pair<uint64_t, PipelineStat>> top;
		top.reserve(pipeline_stats.size());
		for (const auto& [id, st]: pipeline_stats) {
			top.emplace_back(st.draws, st);
		}
		std::ranges::sort(top, [](const auto& a, const auto& b) { return a.first > b.first; });
		const size_t show = std::min<size_t>(top.size(), 5u);
		for (size_t i = 0; i < show; ++i) {
			const auto& st = top[i].second;
			const double avg_r = st.runs > 0 ? static_cast<double>(st.draws) / static_cast<double>(st.runs) : 0.0;
			std::fprintf(out,
			             "    HOT_PIPE[%zu] vs=%016llx ps=%016llx: %.1f/f (%.1f%%) runs=%.1f/f "
			             "mean=%.2f | in_run: none=%.1f%% B=%.1f%% P=%.1f%% B+P=%.1f%% hasV=%.1f%%\n",
			             i, static_cast<unsigned long long>(st.vs_hash),
			             static_cast<unsigned long long>(st.ps_hash), st.draws / frames,
			             pct(st.draws, total_draws), st.runs / frames, avg_r,
			             pct(st.diff_none, st.same_run_pairs),
			             pct(st.diff_b_only, st.same_run_pairs),
			             pct(st.diff_p_only, st.same_run_pairs),
			             pct(st.diff_bp_only, st.same_run_pairs),
			             pct(st.diff_has_v, st.same_run_pairs));
		}

		ResetInterval();
	}

	void ResetInterval() {
		total_draws = 0;
		draws_by_kind.fill(0);
		run_lengths.clear();
		bucket_runs.fill(0);
		bucket_draws.fill(0);
		total_runs         = 0;
		total_run_draws    = 0;
		draws_in_run_ge2   = 0;
		draws_in_run_ge4   = 0;
		draws_in_run_ge8   = 0;
		max_run_len        = 0;
		break_pass         = 0;
		break_pipeline     = 0;
		break_dynamic      = 0;
		break_shader_write = 0;
		diff_counts.fill(0);
		b_diff_images   = 0;
		b_diff_samplers = 0;
		b_diff_buffers  = 0;
		b_diff_srt      = 0;
		pipeline_stats.clear();
		indirect_gpu_args_calls          = 0;
		indirect_gpu_args_records        = 0;
		indirect_gpu_count_calls         = 0;
		indirect_gpu_count_max_records   = 0;
		indirect_gpu_inst_addr_calls     = 0;
		indirect_gpu_eval_zero_inst      = 0;
		indirect_gpu_eval_nonzero_inst   = 0;
		indirect_gpu_eval_inst_addr_zero = 0;
		indirect_gpu_eval_inst_addr_nz   = 0;
		indirect_gpu_eval_count_zero     = 0;
		indirect_gpu_eval_count_nonzero  = 0;
		indirect_gpu_eval_count_draws    = 0;
		indirect_gpu_overflow_records    = 0;
		indirect_cpu_visible_calls       = 0;
		indirect_cpu_visible_records    = 0;
		indirect_cpu_zero_inst_calls    = 0;
		indirect_cpu_zero_inst_records  = 0;
		indirect_cpu_zero_count_records = 0;
		indirect_cpu_unreadable_records = 0;
		indirect_cpu_fallback_zero_inst = 0;
		rep_frames       = 0;
		rep_exact_frames = 0;
		rep_draws_total  = 0;
		rep_pos_state    = 0;
		rep_pos_full     = 0;
		rep_bag_state    = 0;
		rep_bag_full     = 0;
		rep_passes_total = 0;
		rep_passes_match = 0;
	}
};

inline Collector& Get() {
	static Collector c;
	return c;
}

inline void OnFrameEnd(CommandScheduler& scheduler) {
	Get().OnFrameEnd(scheduler);
}

inline void Print(FILE* out, double seconds, uint64_t frames_in_interval) {
	Get().Print(out, seconds, frames_in_interval);
}

inline void Shutdown() {
	auto& c = Get();
	c.indirect_ring_buf.reset();
	c.ring_head = 0;
	c.ring_tail = 0;
}

inline void RecordIndirectCpuFallbackZero() {
	Get().indirect_cpu_fallback_zero_inst++;
}

} // namespace Libs::Graphics::DrawStats

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWSTATS_H_
