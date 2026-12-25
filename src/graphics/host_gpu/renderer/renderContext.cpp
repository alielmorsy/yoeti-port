#include "graphics/host_gpu/renderer/renderContext.h"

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
	if (WaitWriteBacks(fault_vaddr, fault_size)) {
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
	// Not on a page with GPU-written bytes: see CanStoreInPlace. The bytes first, then the note, as
	// a draw between the two would else upload the old ones and take the page for unchanged.
	if (FindsRepeatedFaults() && !m_buffer_cache.IsRegionGpuModified(vaddr, size) &&
	    m_texture_cache.WriteBackTick(vaddr, size) == 0 && IsMapped(vaddr, size) &&
	    LibKernel::Memory::TryWriteBacking(vaddr, data, size) &&
	    m_buffer_cache.NoteStorePast(vaddr, size)) {
		m_texture_cache.InvalidateMemory(vaddr, size);
		m_image_heap.InvalidateMemory(vaddr, size);
		PerfDiag::GetStats().stores_past.fetch_add(1, std::memory_order_relaxed);
		return true;
	}
	if (m_texture_cache.WriteBackTick(vaddr, size) != 0 ||
	    !m_buffer_cache.StoreInPlace(vaddr, data, size)) {
		return false;
	}
	PerfDiag::GetStats().host_stores.fetch_add(1, std::memory_order_relaxed);
	return true;
}

bool RenderContext::WaitWriteBacks(uint64_t vaddr, uint64_t size) {
	const auto tick = m_texture_cache.WriteBackTick(vaddr, size);
	if (tick == 0) {
		return false;
	}
	// The GPU thread can fault inside a draw, so it submits without running deferred operations.
	PerfDiag::ScopedWaitReasonIfUnknown scope(PerfDiag::WaitReason::WriteBackWait);
	if (GuestGpu::IsGpuThread()) {
		m_command_scheduler.Wait(tick);
	} else if (tick == m_command_scheduler.CurrentTick()) {
		GetGpu().SendCommandSync([this, tick] { m_command_scheduler.Wait(tick); });
	}
	m_command_scheduler.WaitPriorityOperations(tick);
	return true;
}

bool RenderContext::InvalidateMemory(uint64_t vaddr, uint64_t size) {
	// Host I/O into the range, even one running past its mapping, would fail on its inaccessible
	// pages, and a later write-back would overwrite it.
	(void)WaitWriteBacks(vaddr, size);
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
	if (m_fault_process_pending) {
		m_fault_process_pending = false;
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
		m_page_manager.PrintLateCloses(stderr, PerfDiag::GetStats().gc_calls.load());
		if (EmitterCount::Enabled()) [[unlikely]] {
			EmitterCount::Print(stderr);
		}
		if (m_draw_runs) m_draw_runs->CollectCounts();
		const auto diag_frames = PerfDiag::GetStats().gc_calls.load(std::memory_order_relaxed);
		m_command_scheduler.GetGpuTimer().Print(stderr, diag_sec, diag_frames);
		CommandRecorder::Print(stderr, diag_sec, diag_frames);
		PerfDiag::PrintWaitAndDownloadStats(stderr, diag_sec);
		if (Common::GuestPause::Automatic()) {
			LeaveOut::Print(stderr, m_render_executor.GetLeaveOutStats());
		}
		ShaderRecompiler::IR::PrintFullSelectors(stderr, diag_frames);
		if (DrawStats::Enabled()) [[unlikely]] {
			DrawStats::Print(stderr, diag_sec, diag_frames);
		}
		std::array<GraphicContext::HeapUsage, VK_MAX_MEMORY_HEAPS> heaps {};
		const uint32_t heap_count = m_graphics.GetHeapUsage(heaps);
		for (uint32_t i = 0; i < heap_count; ++i) {
			std::fprintf(stderr,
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
		std::fprintf(stderr,
		             "  HEAP0 split: device blocks %.1f MB + host-placed images %.1f MB + driver "
		             "and swapchain %.1f MB\n",
		             heaps[0].blocks / (1024.0 * 1024.0), hidden / (1024.0 * 1024.0),
		             driver / (1024.0 * 1024.0));
		m_texture_cache.DumpDiagStats(stderr, diag_sec);
		m_buffer_cache.DumpDiagStats(stderr);
		m_image_heap.DumpDiagStats(stderr);
		if (auto* ahead = m_pipeline_cache.GetReadAhead()) ahead->DumpDiagStats(stderr, diag_sec);
		std::fflush(stderr);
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
