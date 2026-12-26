#include "graphics/host_gpu/renderer/renderContext.h"

#include "graphics/host_gpu/dispatchFast.h"

#include "common/assert.h"
#include "common/emitterCount.h"
#include "common/logging/log.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/drawRuns.h"
#include "graphics/host_gpu/renderer/drawStats.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>

namespace Libs::Graphics {

RenderContext::RenderContext(GraphicContext& graphics, const std::filesystem::path& shader_store,
                             bool run_warmup, const std::filesystem::path& shader_list)
    : m_graphics(graphics), m_render_executor(*this), m_command_scheduler(*this, graphics),
      m_descriptor_heap(graphics, m_command_scheduler.GetMasterSemaphore()), m_sampler_cache(graphics),
      m_buffer_cache(graphics, m_command_scheduler, m_page_manager, m_texture_cache),
      m_resolve_cache(*this), m_texture_cache(graphics, m_command_scheduler, m_page_manager,
	                                          m_buffer_cache, m_resolve_cache),
      m_image_heap(*this, m_page_manager),
      m_pipeline_cache(graphics, &m_image_heap, shader_store, run_warmup, shader_list),
      m_occlusion_queries(graphics, m_command_scheduler) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	if (graphics.ray_query_enabled) {
		m_ray_tracing = std::make_unique<RayTracing>(*this);
	}
}

void RenderContext::WarmUpShaders(std::stop_token stop) {
	const auto log_heap = [this](const char* when) {
		std::array<GraphicContext::HeapUsage, VK_MAX_MEMORY_HEAPS> heaps {};
		(void)m_graphics.GetHeapUsage(heaps);
		std::fprintf(stderr, "[PERF_DIAG] heap 0 %s shader warm-up: %.1f MB, %.1f MB in blocks\n",
		             when, heaps[0].usage / (1024.0 * 1024.0), heaps[0].blocks / (1024.0 * 1024.0));
	};
	log_heap("before");
	m_pipeline_cache.RunWarmUp(stop);
	log_heap("after");
}

// Threads that prepare draws beside the GPU thread. The game keeps the other cores busy.
// Temporary, for measuring: KYTY_DRAW_THREADS=<n>, 0 for none.
static uint32_t DrawThreads() {
	const char* env = std::getenv("KYTY_DRAW_THREADS");
	return env != nullptr ? static_cast<uint32_t>(std::clamp(std::atoi(env), 0, 6)) : 3u;
}

RenderContext::~RenderContext() {
	ShutdownGpu();
	if (DrawStats::Enabled()) [[unlikely]] {
		DrawStats::Shutdown();
	}
	m_command_scheduler.Shutdown();
}

void RenderContext::InitializeGpu(VideoOut::VideoOutDriver* video_out) {
	EXIT_IF(m_gpu != nullptr);
	m_video_out = video_out;
	if (const auto threads = DrawThreads(); threads != 0 && m_pipeline_cache.GetReadAhead() != nullptr &&
	                                        !m_command_scheduler.ParallelCpEnabled()) {
		m_draw_runs = std::make_unique<DrawRuns>(*this, threads);
	}
	if (!m_command_scheduler.ParallelCpEnabled()) {
		m_page_manager.StartLateCloses();
	}
	m_gpu = std::make_unique<GuestGpu>(*this);
}

void RenderContext::ShutdownGpu() {
	if (m_gpu != nullptr) {
		m_gpu->Shutdown();
		m_command_scheduler.StopAfterCompute();
		m_gpu.reset();
		m_draw_runs.reset();
	}
	if (m_video_out != nullptr) {
		if (m_command_scheduler.Active()) {
			m_command_scheduler.Finish();
		}
		m_command_scheduler.DrainPriorityOperations();
		m_video_out = nullptr;
	}
}

void RenderContext::SendToGpu(Common::UniqueFunction<void>&& command) {
	if (m_gpu != nullptr) {
		m_gpu->SendSignal(std::move(command));
	} else {
		command();
	}
}

GuestGpu& RenderContext::GetGpu() const {
	EXIT_IF(m_gpu == nullptr);
	return *m_gpu;
}

VideoOut::VideoOutDriver& RenderContext::GetVideoOut() const {
	EXIT_IF(m_video_out == nullptr);
	return *m_video_out;
}

bool RenderContext::HandleFault(PageFaultAccess access, uint64_t fault_vaddr) noexcept {
	// The host reports the faulting byte, not the instruction's access width. Both caches
	// resolve its page; guessing a width can cross the end of a valid guest mapping.
	constexpr uint64_t fault_size = 1;
	if (!IsMapped(fault_vaddr, fault_size)) {
		return false;
	}
	// The access retries once the image write-backs over its page land.
	if (WaitWriteBacks(fault_vaddr, fault_size, access == PageFaultAccess::Write)) {
		return true;
	}
	if (access == PageFaultAccess::Write) {
		m_buffer_cache.HandleWriteFault(fault_vaddr);
		m_texture_cache.InvalidateMemory(fault_vaddr, fault_size);
		m_image_heap.InvalidateMemory(fault_vaddr, fault_size);
	} else {
		const bool gpu_thread = GuestGpu::IsGpuThread();
		if (gpu_thread) {
			PerfDiag::RecordCpRead(fault_vaddr);
		}
		ShaderRecompiler::IR::NoteFullRowFault(Common::AlignDown(fault_vaddr, TRACKER_PAGE_SIZE),
		                                       TRACKER_PAGE_SIZE);
		PerfDiag::ScopedWaitReasonIfUnknown scope(gpu_thread
		                                              ? PerfDiag::WaitReason::CommandProcessorRead
		                                              : PerfDiag::WaitReason::ReadbackGuestFault);
		m_buffer_cache.ReadMemory(fault_vaddr, fault_size);
	}
	return true;
}

static bool StoresInPlace() noexcept {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_STORE_IN_PLACE");
		return value == nullptr || value[0] != '0';
	}();
	return enabled;
}

// Stores to pages with GPU-written bytes, as in KytyPS5 25ff9635 by Jetsku and KytyPS5-GT7
// 21246d78a by usa-ratt (GPL-2.0), but without a round trip to the GPU thread.
bool RenderContext::CanStoreInPlace(uint64_t pc, uint64_t fault_vaddr) noexcept {
	if (!StoresInPlace() || m_gpu == nullptr || CommandScheduler::InDeferredOperation() ||
	    !IsMapped(fault_vaddr, 1)) {
		return false;
	}
	if (!m_buffer_cache.IsRegionGpuModified(fault_vaddr, 1)) {
		thread_local RepeatedFaults::Thread faults;
		return FindsRepeatedFaults() && !GuestGpu::IsGpuThread() &&
		       RepeatedFaults::StorePast(faults, pc, fault_vaddr, RepeatedFaults::Clock::now());
	}
	static StoreLimit               limit;
	thread_local StoreLimit::Thread thread;
	auto&                           stats = PerfDiag::GetStats();
	stats.host_store_faults.fetch_add(1, std::memory_order_relaxed);
	ShaderRecompiler::IR::NoteFullRowFault(Common::AlignDown(fault_vaddr, TRACKER_PAGE_SIZE),
	                                       TRACKER_PAGE_SIZE);
	switch (limit.Choose(thread, pc, StoreLimit::Clock::now(),
	                     [&] { return m_buffer_cache.GpuWritesFinished(fault_vaddr); })) {
		case StoreLimit::Way::InPlace: return true;
		case StoreLimit::Way::KeptInPlace:
			stats.host_store_kept.fetch_add(1, std::memory_order_relaxed);
			return true;
		case StoreLimit::Way::ReadFinished:
			stats.host_store_finished.fetch_add(1, std::memory_order_relaxed);
			return false;
		case StoreLimit::Way::Wait:
			stats.host_store_waits.fetch_add(1, std::memory_order_relaxed);
			return false;
	}
	return false;
}

LibKernel::Memory::LoopStore RenderContext::PrepareLoopStore(uint64_t  vaddr,
                                                             uint64_t& end) noexcept {
	using enum LibKernel::Memory::LoopStore;
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_COPY_LOOPS");
		return value == nullptr || value[0] != '0';
	}();
	if (!enabled || m_gpu == nullptr || CommandScheduler::InDeferredOperation() ||
	    GuestGpu::IsGpuThread() || !IsMapped(vaddr, 1)) {
		return None;
	}
	// A draw may upload the open pages before the loop gets to them, so not too many of them.
	constexpr uint64_t MaxOpen    = 64 * 1024;
	constexpr uint64_t MaxInPlace = 1024 * 1024;
	const auto         page       = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const bool         written    = m_buffer_cache.IsRegionGpuModified(vaddr, 1);
	auto               last       = std::min(end, page + (written ? MaxInPlace : MaxOpen));
	for (auto next = page + TRACKER_PAGE_SIZE; next < last; next += TRACKER_PAGE_SIZE) {
		if (m_buffer_cache.IsRegionGpuModified(next, 1) != written) {
			last = next;
		}
	}
	if (last <= vaddr || !IsMapped(vaddr, last - vaddr) ||
	    m_texture_cache.WriteBackTick(vaddr, last - vaddr) != 0) {
		return None;
	}
	// Draws can close open pages again before the loop goes on, as RepeatedFaults describes.
	thread_local uint64_t                      last_vaddr = 0;
	thread_local RepeatedFaults::Clock::time_point last_time;
	const auto now      = RepeatedFaults::Clock::now();
	const bool repeated = last_vaddr == vaddr && now - last_time <= RepeatedFaults::Repeat;
	last_vaddr          = vaddr;
	last_time           = now;
	auto& stats         = PerfDiag::GetStats();
	if (written || repeated) {
		if (!StoresInPlace()) {
			return None;
		}
		stats.loops_in_place.fetch_add(1, std::memory_order_relaxed);
		end = last;
		return InPlace;
	}
	if (last <= page + TRACKER_PAGE_SIZE) {
		return None;
	}
	stats.loops_opened.fetch_add(1, std::memory_order_relaxed);
	m_buffer_cache.HandleWriteFault(vaddr, last - vaddr);
	m_texture_cache.InvalidateMemory(vaddr, last - vaddr);
	m_image_heap.InvalidateMemory(vaddr, last - vaddr);
	return Opened;
}

bool RenderContext::FindsRepeatedFaults() noexcept {
	static const bool finds = [] {
		const char* value = std::getenv("KYTY_REPEATED_FAULTS");
		return value == nullptr || value[0] != '0';
	}();
	return finds;
}

bool RenderContext::StoreInPlace(uint64_t vaddr, const void* data, uint64_t size) noexcept {
	using enum MemoryTracker::StorePastResult;
	// Not on a page with GPU-written bytes: see CanStoreInPlace.
	if (FindsRepeatedFaults() && !m_buffer_cache.IsRegionGpuModified(vaddr, size) &&
	    m_texture_cache.WriteBackTick(vaddr, size) == 0 && IsMapped(vaddr, size)) {
		if (m_before_store_hook != nullptr) [[unlikely]] {
			m_before_store_hook(vaddr);
		}
		const auto result = m_buffer_cache.StorePast(vaddr, size, [&] {
			if (!LibKernel::Memory::TryWriteBacking(vaddr, data, size)) {
				return false;
			}
			if (m_after_backing_write_hook != nullptr) [[unlikely]] {
				m_after_backing_write_hook(vaddr);
			}
			return true;
		});
		if (result == MarkedDirty || result == AlreadyDirty) [[likely]] {
			m_texture_cache.InvalidateMemory(vaddr, size);
			m_image_heap.InvalidateMemory(vaddr, size);
			PerfDiag::GetStats().stores_past.fetch_add(1, std::memory_order_relaxed);
			// If one lands on it, the store is made again after that.
			return !m_texture_cache.LandsOnStore(vaddr, size);
		}
	}
	if (m_texture_cache.WriteBackTick(vaddr, size) != 0 ||
	    !m_buffer_cache.StoreInPlace(vaddr, data, size)) {
		return false;
	}
	PerfDiag::GetStats().host_stores.fetch_add(1, std::memory_order_relaxed);
	return true;
}

size_t RenderContext::TryDirectGuestWrite(uint64_t vaddr, const void* data, uint8_t fill_byte,
                                          bool is_fill, uint64_t size,
                                          LibKernel::Memory::GuestWriteSource source) noexcept {
	const int mode = LibKernel::Memory::FastWritesMode();
	if (mode == 0 || m_gpu == nullptr || CommandScheduler::InDeferredOperation() ||
	    GuestGpu::IsGpuThread() || size == 0) [[unlikely]] {
		return 0;
	}
	auto& stats = PerfDiag::GetStats();
	const auto lands = [this](uint64_t address, uint64_t bytes) {
		return m_texture_cache.WriteBackTick(address, bytes) != 0 ||
		       m_texture_cache.HasPendingImageDownload(address, bytes);
	};
	if (lands(vaddr, size)) [[unlikely]] {
		(void)WaitWriteBacks(vaddr, size, true);
	}
	if (!IsMapped(vaddr, size) || !LibKernel::Memory::IsGuestBacked(vaddr, size) ||
	    lands(vaddr, size)) [[unlikely]] {
		stats.fast_writes_fallback.fetch_add(1, std::memory_order_relaxed);
		return 0;
	}
	const auto*             src_bytes     = static_cast<const uint8_t*>(data);
	const auto              end           = vaddr + size;
	uint64_t                cur           = vaddr;
	const uint64_t          upload_seq0   = (mode == 2) ? m_buffer_cache.UploadSeq() : 0u;
	const uint64_t          tex_epoch0    = (mode == 2) ? m_texture_cache.TrackEpoch() : 0u;
	const uint64_t          heap_epoch0   = (mode == 2) ? m_image_heap.WatchEpoch() : 0u;
	bool                    any_gpu_dirty = false;
	std::array<uint8_t, 64> head_expected {};
	std::array<uint8_t, 64> tail_expected {};
	const auto              head_n = std::min<uint64_t>(size, head_expected.size());
	const auto              tail_n =
	    size > head_n ? std::min<uint64_t>(size - head_n, tail_expected.size()) : 0u;
	const auto              tail_a = end - tail_n;
	alignas(16) uint8_t     stage[TRACKER_PAGE_SIZE];
	struct HotPageCount {
		uint64_t page  = 0;
		uint32_t count = 0;
	};
	constexpr size_t                            HotSlots      = 8;
	constexpr uint32_t                          OpenThreshold = 16;
	thread_local std::array<HotPageCount, HotSlots> hot_pages {};
	const auto finish_chunk_fallback = [&](uint64_t dst_addr, uint64_t bytes, uint64_t chunk_end) {
		stats.fast_writes_fallback.fetch_add(1, std::memory_order_relaxed);
		(void)WaitWriteBacks(dst_addr, bytes, true);
		if (is_fill) {
			std::memset(reinterpret_cast<void*>(dst_addr), fill_byte, bytes);
		} else {
			std::memcpy(reinterpret_cast<void*>(dst_addr), stage, bytes);
		}
		return chunk_end - vaddr;
	};
	while (cur < end) {
		const auto page     = Common::AlignDown(cur, TRACKER_PAGE_SIZE);
		const auto page_end = page + TRACKER_PAGE_SIZE;
		const auto run_end  = std::min(end, page_end);
		const auto run_size = run_end - cur;
		const auto offset   = cur - vaddr;
		const void* payload = nullptr;
		if (!is_fill) {
			// Copy source bytes with no lock held so a GPU-dirty source page can fault and wait
			// for the command thread without deadlocking against m_host_stores or memory state.
			std::memcpy(stage, src_bytes + offset, run_size);
			payload = stage;
			if (mode == 2) [[unlikely]] {
				if (offset < head_n) {
					const auto take = std::min<uint64_t>(head_n - offset, run_size);
					std::memcpy(head_expected.data() + offset, stage, take);
				}
				if (tail_n > 0 && run_end > tail_a) {
					const auto src_start = cur < tail_a ? (tail_a - cur) : 0u;
					const auto dst_start = cur < tail_a ? 0u : (cur - tail_a);
					const auto take =
					    std::min<uint64_t>(run_size - src_start, tail_n - dst_start);
					std::memcpy(tail_expected.data() + dst_start, stage + src_start, take);
				}
			}
		}
		// Staging a source read may have waited on the GPU thread, so recheck per chunk.
		if (lands(cur, run_size)) [[unlikely]] {
			return finish_chunk_fallback(cur, run_size, run_end);
		}
		const bool gpu_dirty = m_buffer_cache.IsRegionGpuModified(cur, 1);
		if (!gpu_dirty) {
			if (m_before_store_hook != nullptr) [[unlikely]] {
				m_before_store_hook(cur);
			}
			const auto note = m_buffer_cache.StorePast(cur, run_size, [&] {
				const bool written =
				    is_fill ? LibKernel::Memory::TryFillBacking(cur, fill_byte, run_size)
				            : LibKernel::Memory::TryWriteBacking(cur, payload, run_size);
				if (m_after_backing_write_hook != nullptr) [[unlikely]] {
					m_after_backing_write_hook(cur);
				}
				return written;
			});
			if (note == MemoryTracker::StorePastResult::NotStored) [[unlikely]] {
				return finish_chunk_fallback(cur, run_size, run_end);
			}
			if (note == MemoryTracker::StorePastResult::BlockedByGpu) [[unlikely]] {
				const bool stored =
				    is_fill ? m_buffer_cache.FillInPlace(cur, fill_byte, run_size)
				            : m_buffer_cache.StoreInPlace(cur, payload, run_size);
				if (!stored) [[unlikely]] {
					return finish_chunk_fallback(cur, run_size, run_end);
				}
				any_gpu_dirty = true;
				stats.fast_writes_gpu.fetch_add(1, std::memory_order_relaxed);
			} else {
				if (note == MemoryTracker::StorePastResult::MarkedDirty ||
				    m_page_manager.MaxWriteWatchers(cur, run_size) > 1 ||
				    m_texture_cache.MayOverlapMetaFills(cur, run_size)) {
					m_texture_cache.InvalidateMemory(cur, run_size);
					m_image_heap.InvalidateMemory(cur, run_size);
					stats.fast_writes_invalidated.fetch_add(1, std::memory_order_relaxed);
				}
				auto& slot = hot_pages[(page >> 12u) & (HotSlots - 1u)];
				if (slot.page != page) {
					slot = {page, 1u};
				} else if (++slot.count >= OpenThreshold) {
					slot.count = 0u;
					if (m_buffer_cache.HasTrackerRegion(page) &&
					    m_buffer_cache.TryOpenPageForWrites(page)) {
						m_texture_cache.InvalidateMemory(cur, run_size);
						m_image_heap.InvalidateMemory(cur, run_size);
						stats.fast_writes_invalidated.fetch_add(1, std::memory_order_relaxed);
						stats.fast_writes_opened.fetch_add(1, std::memory_order_relaxed);
					}
				}
				stats.fast_writes_ro.fetch_add(1, std::memory_order_relaxed);
				if (m_texture_cache.LandsOnStore(cur, run_size)) [[unlikely]] {
					return finish_chunk_fallback(cur, run_size, run_end);
				}
			}
		} else {
			const bool stored =
			    is_fill ? m_buffer_cache.FillInPlace(cur, fill_byte, run_size)
			            : m_buffer_cache.StoreInPlace(cur, payload, run_size);
			if (!stored) [[unlikely]] {
				return finish_chunk_fallback(cur, run_size, run_end);
			}
			any_gpu_dirty = true;
			stats.fast_writes_gpu.fetch_add(1, std::memory_order_relaxed);
		}
		cur = run_end;
	}
	if (mode == 2) [[unlikely]] {
		std::array<uint8_t, 64> sample {};
		bool                    ok      = true;
		uint32_t                reasons = 0;
		const bool              read_guest_va =
		    !any_gpu_dirty && !m_buffer_cache.IsRegionGpuModified(vaddr, size) &&
		    !m_texture_cache.HasPendingImageDownloads() && IsMapped(vaddr, size);
		const auto read_sample = [&](uint64_t addr, uint64_t n) {
			if (read_guest_va) {
				std::memcpy(sample.data(), reinterpret_cast<const void*>(addr), n);
				return true;
			}
			return LibKernel::Memory::TryReadBacking(addr, sample.data(), n);
		};
		const auto bytes_match = [&](const std::array<uint8_t, 64>& expected, uint64_t n) {
			if (is_fill) {
				return std::all_of(sample.begin(), sample.begin() + static_cast<ptrdiff_t>(n),
				                   [fill_byte](uint8_t b) { return b == fill_byte; });
			}
			return std::memcmp(sample.data(), expected.data(), n) == 0;
		};
		if (!read_sample(vaddr, head_n) || !bytes_match(head_expected, head_n)) {
			ok = false;
			reasons |= 1u;
		}
		if (tail_n > 0 && (!read_sample(tail_a, tail_n) || !bytes_match(tail_expected, tail_n))) {
			ok = false;
			reasons |= 1u;
		}
		if ((upload_seq0 & 1u) == 0) {
			bool sync_bad = false;
			for (auto p = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE); p < end;
			     p += TRACKER_PAGE_SIZE) {
				if (!m_buffer_cache.HasTrackerRegion(p)) {
					continue;
				}
				const bool gpu_ok = m_buffer_cache.IsRegionGpuModified(p, 1);
				const bool cpu_ok = m_buffer_cache.IsRegionCpuModified(p, 1) &&
				                    m_buffer_cache.IsQueuedForBdaSync(p, 1);
				if (!gpu_ok && !cpu_ok) {
					sync_bad = true;
					break;
				}
			}
			std::atomic_thread_fence(std::memory_order_acquire);
			if (sync_bad && m_buffer_cache.UploadSeq() == upload_seq0) {
				ok = false;
				reasons |= 2u;
			}
		}
		if (m_texture_cache.TrackEpoch() == tex_epoch0 &&
		    m_texture_cache.HasCleanTrackedImage(vaddr, size)) {
			ok = false;
			reasons |= 4u;
		}
		if (m_image_heap.WatchEpoch() == heap_epoch0 &&
		    m_image_heap.HasCleanWatchedTable(vaddr, size)) {
			ok = false;
			reasons |= 8u;
		}
		stats.fast_writes_checked.fetch_add(1, std::memory_order_relaxed);
		if (!ok && stats.fast_writes_wrong.fetch_add(1, std::memory_order_relaxed) < 16)
		    [[unlikely]] {
			std::fprintf(stderr,
			             "[FAST_WRITES] mismatch addr=0x%llx size=%llu fill=%d source=%u "
			             "reasons=0x%x (bytes=1 sync=2 tex=4 heap=8)\n",
			             static_cast<unsigned long long>(vaddr),
			             static_cast<unsigned long long>(size), is_fill ? 1 : 0,
			             static_cast<unsigned>(source), reasons);
		}
	}
	if (source == LibKernel::Memory::GuestWriteSource::Libc) {
		stats.fast_writes_libc_calls.fetch_add(1, std::memory_order_relaxed);
		stats.fast_writes_libc_bytes.fetch_add(size, std::memory_order_relaxed);
	} else {
		stats.fast_writes_agc_calls.fetch_add(1, std::memory_order_relaxed);
		stats.fast_writes_agc_bytes.fetch_add(size, std::memory_order_relaxed);
	}
	return size;
}

size_t RenderContext::TryStoreGuest(uint64_t vaddr, const void* data, uint64_t size,
                                    LibKernel::Memory::GuestWriteSource source) noexcept {
	return TryDirectGuestWrite(vaddr, data, 0, false, size, source);
}

size_t RenderContext::TryFillGuest(uint64_t vaddr, uint8_t value, uint64_t size,
                                   LibKernel::Memory::GuestWriteSource source) noexcept {
	return TryDirectGuestWrite(vaddr, nullptr, value, true, size, source);
}

static int LoadInPlaceMode() noexcept {
	static const int mode = [] {
		const char* value = std::getenv("KYTY_LOAD_IN_PLACE");
		return value == nullptr ? 0 : std::atoi(value);
	}();
	return mode;
}

namespace {
struct LoadSite {
	std::atomic<uint64_t> pc {0};
	std::atomic<int64_t>  until_ns {0};
};
struct LoadBudget {
	std::chrono::steady_clock::time_point start {};
	uint32_t                              used = 0;
};
std::array<LoadSite, 256> g_load_sites;
thread_local LoadBudget   t_load_budget;
thread_local uint64_t     t_last_load_pc = 0;
} // namespace

bool RenderContext::CanLoadInPlace(uint64_t pc, uint64_t fault_vaddr) noexcept {
	if (LoadInPlaceMode() == 0 || m_gpu == nullptr || CommandScheduler::InDeferredOperation() ||
	    GuestGpu::IsGpuThread() || !IsMapped(fault_vaddr, 1) ||
	    !m_buffer_cache.IsRegionGpuModified(fault_vaddr, 1)) {
		return false;
	}
	const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
	                        std::chrono::steady_clock::now().time_since_epoch())
	                        .count();
	auto& site = g_load_sites[(pc ^ (pc >> 8u)) % g_load_sites.size()];
	if (site.pc.load(std::memory_order_relaxed) == pc &&
	    now_ns < site.until_ns.load(std::memory_order_relaxed)) {
		return false;
	}
	PerfDiag::GetStats().host_load_faults.fetch_add(1, std::memory_order_relaxed);
	t_last_load_pc = pc;
	return true;
}

bool RenderContext::LoadInPlace(uint64_t vaddr, void* data, uint64_t size) noexcept {
	const int mode = LoadInPlaceMode();
	if (mode == 0 || size == 0 || size > 16 || !m_buffer_cache.LoadInPlace(vaddr, data, size)) {
		return false;
	}
	auto& stats = PerfDiag::GetStats();
	if (mode == 2) [[unlikely]] {
		std::array<uint8_t, 16> before {};
		std::array<uint8_t, 16> after {};
		std::memcpy(before.data(), data, size);
		if (!HandleFault(PageFaultAccess::Read, vaddr) ||
		    (Common::AlignDown(vaddr + size - 1, TRACKER_PAGE_SIZE) !=
		         Common::AlignDown(vaddr, TRACKER_PAGE_SIZE) &&
		     !HandleFault(PageFaultAccess::Read, vaddr + size - 1)) ||
		    !LibKernel::Memory::TryReadBacking(vaddr, after.data(), size)) {
			return false;
		}
		stats.host_load_checks.fetch_add(1, std::memory_order_relaxed);
		if (std::memcmp(before.data(), after.data(), size) != 0 &&
		    stats.host_load_wrong.fetch_add(1, std::memory_order_relaxed) < 20) [[unlikely]] {
			uint64_t writer = 0;
			m_gpu->SendReadbackSync([&](bool) {
				writer = PerfDiag::LatestGpuWrite(vaddr, size).hash;
				return true;
			});
			std::fprintf(stderr,
			             "[LOAD_IN_PLACE] mismatch pc=0x%llx addr=0x%llx size=%llu "
			             "writer=0x%016llx\n",
			             static_cast<unsigned long long>(t_last_load_pc),
			             static_cast<unsigned long long>(vaddr),
			             static_cast<unsigned long long>(size),
			             static_cast<unsigned long long>(writer));
		}
		std::memcpy(data, after.data(), size);
	}
	stats.host_loads.fetch_add(1, std::memory_order_relaxed);
	constexpr uint32_t                  MaxLoads = 512;
	constexpr std::chrono::milliseconds Window {16};
	constexpr std::chrono::seconds      Rest {2};
	const auto now = std::chrono::steady_clock::now();
	if (now - t_load_budget.start > Window) {
		t_load_budget = {now, 0};
	}
	if (++t_load_budget.used > MaxLoads) {
		const auto pc   = t_last_load_pc;
		auto&      site = g_load_sites[(pc ^ (pc >> 8u)) % g_load_sites.size()];
		const auto until_ns =
		    std::chrono::duration_cast<std::chrono::nanoseconds>((now + Rest).time_since_epoch())
		        .count();
		site.pc.store(pc, std::memory_order_relaxed);
		site.until_ns.store(until_ns, std::memory_order_relaxed);
		t_load_budget.used = 0;
		stats.host_load_bulk.fetch_add(1, std::memory_order_relaxed);
	}
	return true;
}

bool RenderContext::WaitWriteBacks(uint64_t vaddr, uint64_t size, bool store) {
	auto tick = m_texture_cache.WriteBackTick(vaddr, size);
	if (store && !GuestGpu::IsGpuThread() && !CommandScheduler::InDeferredOperation()) {
		// Of the whole pages, as the store may open them, and those behind it do not fault then.
		const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
		tick             = std::max(tick, m_texture_cache.ImageDownloadTick(begin, end - begin));
	}
	if (tick == 0) {
		return false;
	}
	// The GPU thread can fault inside a draw, so it submits without running deferred operations.
	PerfDiag::ScopedWaitReasonIfUnknown scope(PerfDiag::WaitReason::WriteBackWait);
	if (GuestGpu::IsGpuThread()) {
		m_command_scheduler.WaitFinished(tick);
	} else if (tick == m_command_scheduler.CurrentTick()) {
		GetGpu().SendCommandSync([this, tick] { m_command_scheduler.WaitFinished(tick); });
	}
	m_command_scheduler.WaitPriorityOperations(tick);
	return true;
}

bool RenderContext::InvalidateMemory(uint64_t vaddr, uint64_t size) {
	// Host I/O into the range, even one running past its mapping, would fail on its inaccessible
	// pages, and a later write-back would overwrite it.
	(void)WaitWriteBacks(vaddr, size, true);
	if (!IsMapped(vaddr, size)) {
		return false;
	}
	m_buffer_cache.InvalidateMemory(vaddr, size);
	m_texture_cache.InvalidateMemory(vaddr, size);
	m_image_heap.InvalidateMemory(vaddr, size);
	return true;
}

bool RenderContext::ClosesPagesAhead() {
	const char* env = std::getenv("KYTY_CLOSE_PAGES");
	return env == nullptr || std::strcmp(env, "0") != 0;
}

void RenderContext::StoreOwn(uint64_t vaddr, const void* data, uint64_t size) {
	// The labels of an earlier submission come at any time. Its closes were made before it.
	if (!CommandScheduler::InDeferredOperation()) {
		m_page_manager.NoteSignal();
	}
	// An odd stamp: stores to the page trap, and none of its bytes are GPU-written.
	const bool closed = ((m_page_manager.Stamp(vaddr) | m_page_manager.Stamp(vaddr + size - 1u)) & 1u) != 0;
	if (!closes_pages_ahead || !closed || !IsMapped(vaddr, size) || m_buffer_cache.IsRegionGpuModified(vaddr, size) ||
	    m_texture_cache.WriteBackTick(vaddr, size) != 0 ||
	    !LibKernel::Memory::TryWriteBacking(vaddr, data, size)) {
		LibKernel::Memory::StoreOnce(reinterpret_cast<void*>(vaddr), data, size);
		return;
	}
	// As for a write fault.
	m_buffer_cache.NoteOwnStore(vaddr, size);
	m_texture_cache.InvalidateMemory(vaddr, size);
	m_image_heap.InvalidateMemory(vaddr, size);
}

void RenderContext::CloseWrittenPages() {
	const auto pages = m_buffer_cache.TakeFaultedPages();
	if (!closes_pages_ahead) {
		return;
	}
	pages.ForEach([this](uint64_t begin, uint64_t end) {
		// Locked for one run at a time, so that mapping memory waits only briefly.
		std::shared_lock lock(m_mapped_ranges_mutex);
		m_mapped_ranges.ForEachInRange(begin, end - begin, [this](uint64_t first, uint64_t last) {
			m_buffer_cache.CloseAhead(first, last - first);
		});
	});
}

bool RenderContext::IsMapped(uint64_t vaddr, uint64_t size) const noexcept {
	if (!GuestRange {vaddr, size}.Valid()) {
		return false;
	}
	std::shared_lock lock(m_mapped_ranges_mutex);
	return m_mapped_ranges.Contains(vaddr, size);
}

void RenderContext::MapMemory(uint64_t vaddr, uint64_t size) {
	{
		std::lock_guard lock(m_mapped_ranges_mutex);
		m_mapped_ranges.Add(vaddr, size);
		m_buffer_cache.QueueBdaSync(vaddr, size);
	}
	// The idea is that of 9094e7ec7a by TheBlenDed (AnyPS5).
	if (m_texture_cache.IsRegionRegistered(vaddr, size)) {
		const auto map = [this, vaddr, size] { m_texture_cache.MapMemory(vaddr, size); };
		if (m_gpu == nullptr || m_gpu->IsStopping()) {
			map();
		} else {
			m_gpu->SendCommandSync(map);
		}
	}
}

void RenderContext::UnmapMemory(uint64_t vaddr, uint64_t size) {
	if (CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported memory unmap from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	const auto unmap = [this, vaddr, size] {
		// Check cache ownership on the GPU thread. Guest-memory callbacks can still
		// access a range with no cached data, so they must finish before it is unmapped.
		// KYTY_UNMAP_FAST=1 waits only for the image downloads into the range. Buffers wait for their
		// own readbacks below, freed objects live until the GPU is done with them, and interrupts and
		// flips touch no guest range; query results do. A game that streams unmaps in bursts, and
		// the full wait stops this thread for 2 to 66 ms each time. Off until it is reviewed: tests
		// demand the full wait.
		static const bool fast = [] {
			const char* value = std::getenv("KYTY_UNMAP_FAST");
			return value != nullptr && value[0] == '1';
		}();
		if (m_command_scheduler.Active()) {
			if (fast && !m_occlusion_queries.Enabled()) {
				m_texture_cache.WaitImageDownloads(vaddr, size);
			} else if (m_buffer_cache.IsRegionRegistered(vaddr, size) ||
			           m_texture_cache.IsRegionRegistered(vaddr, size) ||
			           m_command_scheduler.HasPendingPriorityOperations()) {
				const auto tick = m_command_scheduler.CurrentTick();
				m_command_scheduler.Finish();
				m_command_scheduler.WaitPriorityOperations(tick);
			}
		}
		m_buffer_cache.InvalidateMemory(vaddr, size);
		m_buffer_cache.ForgetAddressReads(vaddr, size);
		m_texture_cache.UnmapMemory(vaddr, size);
		m_image_heap.UnmapMemory(vaddr, size);
		{
			std::lock_guard lock(m_mapped_ranges_mutex);
			m_mapped_ranges.Subtract(vaddr, size);
		}
		// The read-ahead helper can close a page as long as it counts as mapped.
		m_buffer_cache.ForgetClosedPages(vaddr, size);
		m_buffer_cache.DropHostStores(vaddr, size);
	};
	// Shutdown still owns the GPU while queued rendering drains, but its command lane no
	// longer accepts external work. Use the guest GPU's state for the teardown route.
	if (m_gpu == nullptr || m_gpu->IsStopping()) {
		unmap();
		return;
	}
	m_gpu->SendCommandSync(unmap);
}

void RenderContext::PrepareBda() {
	[[maybe_unused]] static const bool logged = [] {
		Log::WriteToConsoleAndLog("GPU: using buffer device address (BDA) shader memory access.\n");
		return true;
	}();
	std::shared_lock lock(m_mapped_ranges_mutex);
	m_buffer_cache.SynchronizeBda(m_mapped_ranges);
	m_fault_process_pending = true;
}

void RenderContext::RunGarbageCollector() {
	PerfDiag::GetStats().gc_calls.fetch_add(1, std::memory_order_relaxed);
	m_render_executor.EndFrame();
	m_command_scheduler.EndTrialFrame();
	// A dispatch on the compute queue could report a page while the reports are read and cleared, so that
	// waits for a frame without one, but not for long.
	constexpr uint32_t MaxFaultDelays = 8;
	if (m_fault_process_pending && m_command_scheduler.ComputeRuns() && m_fault_delays < MaxFaultDelays)
	    [[unlikely]] {
		m_fault_delays++;
	} else if (m_fault_process_pending) {
		m_fault_process_pending = false;
		m_fault_delays          = 0;
		m_buffer_cache.ProcessFaultBuffer();
	}
	m_image_heap.RunGarbageCollector();
	m_texture_cache.ProcessDownloadImages();
	m_texture_cache.RunGarbageCollector();
	m_buffer_cache.RunGarbageCollector();
	if (m_ray_tracing) {
		m_ray_tracing->RunGarbageCollector();
	}
	if (DrawStats::Enabled()) [[unlikely]] {
		DrawStats::OnFrameEnd(m_command_scheduler);
	}
	double diag_sec = 0.0;
	if (EmitterCount::Enabled()) [[unlikely]] {
		EmitterCount::EndFrame();
	}
	if (PerfDiag::TakePrintInterval(diag_sec)) {
		FILE* const out = PerfDiag::PrintTarget();
		m_page_manager.PrintLateCloses(out, PerfDiag::GetStats().gc_calls.load());
		if (EmitterCount::Enabled()) [[unlikely]] {
			EmitterCount::Print(out);
		}
		if (m_draw_runs) m_draw_runs->CollectCounts();
		const auto diag_frames = PerfDiag::GetStats().gc_calls.load(std::memory_order_relaxed);
		m_command_scheduler.GetGpuTimer().Print(out, diag_sec, diag_frames);
		if (g_submit_in_pass == 3) [[unlikely]] {
			m_command_scheduler.GetTrial().Print(out);
		}
		CommandRecorder::Print(out, diag_sec, diag_frames);
		PerfDiag::PrintWaitAndDownloadStats(out, diag_sec);
		if (Common::GuestPause::Automatic()) {
			LeaveOut::Print(out, m_render_executor.GetLeaveOutStats());
		}
		ShaderRecompiler::IR::PrintFullSelectors(out, diag_frames);
		if (DrawStats::Enabled()) [[unlikely]] {
			DrawStats::Print(out, diag_sec, diag_frames);
		}
		std::array<GraphicContext::HeapUsage, VK_MAX_MEMORY_HEAPS> heaps {};
		const uint32_t heap_count = m_graphics.GetHeapUsage(heaps);
		for (uint32_t i = 0; i < heap_count; ++i) {
			std::fprintf(out,
			             "  VULKAN_HEAP[%u]%s: %.1f / %.1f MB (%u allocs, %.1f MB in %.1f MB of "
			             "blocks)\n",
			             i, heaps[i].device_local ? " (device)" : " (host)  ",
			             heaps[i].usage / (1024.0 * 1024.0), heaps[i].budget / (1024.0 * 1024.0),
			             heaps[i].allocations, heaps[i].allocated / (1024.0 * 1024.0),
			             heaps[i].blocks / (1024.0 * 1024.0));
		}
		// Textures in host memory the CPU cannot map still count, and mostly live, in heap 0.
		const auto   hidden = m_graphics.GetHiddenHostBlocks();
		const double driver = static_cast<double>(heaps[0].usage) -
		                      static_cast<double>(heaps[0].blocks) - static_cast<double>(hidden);
		std::fprintf(out,
		             "  HEAP0 split: device blocks %.1f MB + host-placed images %.1f MB + driver "
		             "and swapchain %.1f MB\n",
		             heaps[0].blocks / (1024.0 * 1024.0), hidden / (1024.0 * 1024.0),
		             driver / (1024.0 * 1024.0));
		m_texture_cache.DumpDiagStats(out, diag_sec);
		m_buffer_cache.DumpDiagStats(out);
		m_image_heap.DumpDiagStats(out);
		if (auto* ahead = m_pipeline_cache.GetReadAhead()) ahead->DumpDiagStats(out, diag_sec);
		std::fflush(out);
	}
}

void RenderContext::AddInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);

	auto it = std::find_if(
	    m_interrupt_eqs.begin(), m_interrupt_eqs.end(),
	    [eq, event_id](const auto& entry) { return entry.eq == eq && entry.event_id == event_id; });
	if (it != m_interrupt_eqs.end()) {
		return;
	}

	m_interrupt_eqs.push_back({eq, event_id});
}

void RenderContext::DeleteInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);

	auto it = std::find_if(
	    m_interrupt_eqs.begin(), m_interrupt_eqs.end(),
	    [eq, event_id](const auto& entry) { return entry.eq == eq && entry.event_id == event_id; });
	if (it == m_interrupt_eqs.end()) {
		return;
	}

	m_interrupt_eqs.erase(it);
}

void RenderContext::TriggerInterrupt(int event_id, uint32_t context_id) {
	if (!CommandScheduler::InDeferredOperation()) {
		m_page_manager.NoteSignal();
	}
	std::vector<InterruptEqRegistration> registrations;
	{
		Common::LockGuard lock(m_interrupt_mutex);
		for (const auto& registration: m_interrupt_eqs) {
			if (registration.event_id == event_id) {
				registrations.push_back(registration);
			}
		}
	}

	const auto ident = static_cast<uintptr_t>(event_id);
	auto*      data  = reinterpret_cast<void*>((static_cast<uintptr_t>(context_id) << 16u) | ident);
	for (const auto& registration: registrations) {
		const auto result = LibKernel::EventQueue::KernelTriggerEvent(
		    registration.eq, ident, LibKernel::EventQueue::KERNEL_EVFILT_GRAPHICS, data);
		if (result == LibKernel::KERNEL_ERROR_EBADF || result == LibKernel::KERNEL_ERROR_ENOENT) {
			DeleteInterruptEq(registration.eq, registration.event_id);
			continue;
		}
		EXIT_NOT_IMPLEMENTED(result != OK);
	}
}

} // namespace Libs::Graphics
