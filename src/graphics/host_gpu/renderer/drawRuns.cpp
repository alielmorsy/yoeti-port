#include "graphics/host_gpu/renderer/drawRuns.h"

#include "common/assert.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/renderDraw.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

namespace {

// Neighbours mostly share their pixel stage, which a thread then prepares once.
constexpr uint64_t DrawsAtOnce = 4;
// Waking a thread takes about as long as recording two draws.
constexpr uint64_t WorthWaking = 8;
// A thread that sleeps between two runs is late for the next one: the GPU thread has done the short ones
// by itself before it wakes. So the threads stay awake while the GPU thread is at a frame.
// KYTY_DRAW_SPIN=<us>, 0 for the 30 us of before.
constexpr long     DefaultSpin = 1000;
constexpr auto     ShortWait   = std::chrono::microseconds(30);

std::chrono::microseconds SpinTime() {
	const char* env  = std::getenv("KYTY_DRAW_SPIN");
	const auto  time = env != nullptr ? std::clamp(std::atol(env), 0l, 100000l) : DefaultSpin;
	return time != 0 ? std::chrono::microseconds(time) : ShortWait;
}

void Pause() {
#if defined(__x86_64__) || defined(_M_X64)
	_mm_pause();
#else
	std::this_thread::yield();
#endif
}

} // namespace

DrawRuns::DrawRuns(RenderContext& context, uint32_t threads)
    : m_context(context), m_slots(std::make_unique<Slot[]>(MaxDraws)), m_spin_time(SpinTime()) {
	if (const char* env = std::getenv("KYTY_DRAW_RANGES"); env != nullptr) {
		m_describes = std::strcmp(env, "0") != 0;
	}
	m_finders.reserve(threads);
	m_threads.reserve(threads);
	for (uint32_t i = 0; i < threads; ++i) {
		m_finders.push_back(context.GetPipelineCache().NewFinder());
	}
	for (const auto& finder: m_finders) {
		m_threads.emplace_back(
		    [this, &own = *finder](const std::stop_token& stop) { Work(stop, own); });
	}
}

DrawRuns::~DrawRuns() {
	for (auto& thread: m_threads) {
		thread.request_stop();
	}
	m_wake.fetch_add(1);
	m_wake.notify_all();
	m_threads.clear();
}

void DrawRuns::Add(const NotedArgs& args, const TableReadAhead::Place& place, uint32_t opcode,
                   const DrawRegisters& registers, bool context_changed) {
	EXIT_IF(Full());
	auto& slot = At(m_added);
	auto& draw = slot.draw;
	slot.progress.store(Progress::Waiting, std::memory_order_relaxed);
	if (Empty()) {
		m_waking     = false;
		m_dispatches = std::holds_alternative<DispatchArgs>(args);
	}
	draw.ready       = false;
	draw.tables.pixel.module = nullptr;
	draw.args        = args;
	draw.place       = place;
	draw.opcode      = opcode;
	draw.window      = m_context.GetBufferCache().DrawWindow();
	draw.user_config = registers.user_config;
	draw.shaders     = registers.shaders;
	if (context_changed || Empty()) {
		draw.own_context = registers.context;
		draw.context     = &draw.own_context;
	} else {
		draw.context = At(m_added - 1u).draw.context;
	}
	m_added++;
	// Sequentially consistent, as are the sleeper's accesses: either it sees the draw or this sees it.
	m_published.store(m_added);
	if (!m_waking && m_sleeping.load() != 0 && m_added - m_claimed.load(std::memory_order_relaxed) >= WorthWaking)
	    [[unlikely]] {
		m_waking = true;
		m_wake.fetch_add(1);
		m_wake.notify_all();
	}
}

NotedDraw& DrawRuns::Next() {
	EXIT_IF(Empty());
	auto& slot  = At(m_recorded);
	auto  first = m_recorded;
	m_at.store(first, std::memory_order_relaxed);
	if (m_claimed.load(std::memory_order_relaxed) == first &&
	    m_claimed.compare_exchange_strong(first, first + 1u, std::memory_order_acquire)) {
		return slot.draw;
	}
	if (slot.progress.load(std::memory_order_acquire) == Progress::Waiting) [[unlikely]] {
		const auto start = std::chrono::steady_clock::now();
		while (slot.progress.load(std::memory_order_acquire) == Progress::Waiting) Pause();
		const auto waited = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		                                              std::chrono::steady_clock::now() - start)
		                                              .count());
		auto& stats = PerfDiag::GetStats();
		stats.run_waits.fetch_add(1, std::memory_order_relaxed);
		stats.run_wait_ns.fetch_add(waited, std::memory_order_relaxed);
		PerfDiag::RecordPeak(stats.run_wait_peak, waited);
	}
	return slot.draw;
}

void DrawRuns::CollectCounts() {
	EXIT_IF(!Empty());
	const std::scoped_lock lock {m_context.GetPipelineCache().Readers()};
	for (auto& finder: m_finders) {
		m_context.GetPipelineCache().AddCounts(*finder);
	}
}

void DrawRuns::CloseForReaders(uint64_t window) {
	// As often as the GPU thread uploads for them. More often would only make the guest's stores fault
	// again.
	auto before = m_closed_before.load(std::memory_order_relaxed);
	do {
		if (window < before) {
			return; // Also for a thread that comes late with an earlier window.
		}
	} while (!m_closed_before.compare_exchange_weak(before, window + 1u, std::memory_order_relaxed));
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// Off its core this thread would keep the others waiting for its locks.
	if (Common::Thread::SetCurrentPriorityHighest()) [[likely]] {
		m_context.CloseWrittenPages();
		Common::Thread::SetCurrentPriorityNormal();
	}
#else
	m_context.CloseWrittenPages();
#endif
}

void DrawRuns::LookUp(ShaderStageRuntime& stage, uint64_t window, PreparedBindings& bindings) const {
	m_context.GetRenderExecutor().LookUpAhead(stage, window, bindings);
	stage.ahead = &bindings;
}

bool DrawRuns::Prepare(uint64_t number, PipelineCache::Finder& finder) const {
	auto& slot               = At(number);
	auto& draw               = slot.draw;
	// Not while the GPU thread waits for this very draw.
	const auto looks_up      = [&] { return g_look_ahead != 0 && m_at.load(std::memory_order_relaxed) < number; };
	draw.state.vertex_ranges = nullptr;
	bool       by_address    = false;
	const auto reads         = [](const ShaderStageRuntime& stage) { return stage.module->info.info.uses_dma; };
	try {
		if (const auto* dispatch = std::get_if<DispatchArgs>(&draw.args)) {
			const auto& regs           = draw.shaders.GetCs();
			draw.compute               = {};
			draw.compute.async_compute = dispatch->async_compute;
			SetDispatchCounts(draw.compute, regs, dispatch->groups, dispatch->mode);
			draw.ready = m_context.GetPipelineCache().FindComputeProgram(regs, draw.place, finder,
			                                                             draw.tables, draw.compute);
			by_address = draw.ready && reads(draw.compute.stage);
			if (m_plants_difference && draw.ready) [[unlikely]] {
				draw.tables.vertex.resources.specialization_reads.emplace_back(0u, 0u); // Of no bytes.
			}
			if (draw.ready && m_describes) {
				auto&                     stage = draw.compute.stage;
				const ShaderStageRuntime* only  = &stage;
				DescribeBuffers(m_context.GetGraphics(), {&only, 1u}, stage, draw.vertex_stage_buffers);
				stage.buffer_ranges = &draw.vertex_stage_buffers;
			}
			if (draw.ready && looks_up()) LookUp(draw.compute.stage, draw.window, draw.vertex_bindings);
		} else {
			const bool found = m_context.GetPipelineCache().FindGraphicsPrograms(
			    {*draw.context, draw.user_config, draw.shaders}, draw.place, finder, draw.tables,
			    draw.state);
			by_address = found && (reads(draw.state.vertex_info[0].stage) ||
			                       (draw.state.ps_active && reads(draw.state.ps_input_info.stage)));
			if (found && m_describes) Describe(draw);
			if (found && looks_up()) {
				auto& pixel = draw.state.ps_input_info.stage;
				LookUp(draw.state.vertex_info[0].stage, draw.window, draw.vertex_bindings);
				if (draw.state.ps_active) LookUp(pixel, draw.window, draw.pixel_bindings);
			}
			draw.ready = found;
		}
	} catch (const Common::CheckFailed&) {
		draw.ready = false; // The GPU thread comes to the same check.
	}
	// From here on the GPU thread may give the slot to another draw.
	slot.progress.store(Progress::Done, std::memory_order_release);
	return by_address;
}

// The sizes depend on the memory map, whose changes FinishGraphicsPrograms notices.
void DrawRuns::Describe(NotedDraw& draw) const {
	auto&       state    = draw.state;
	auto&       vertex   = state.vertex_info[0].stage;
	auto&       pixel    = state.ps_input_info.stage;
	const auto& graphics = m_context.GetGraphics();
	const std::array<const ShaderStageRuntime*, 2> both {&vertex, &pixel};
	const auto stages = std::span {both}.first(state.ps_active ? 2u : 1u);
	DescribeBuffers(graphics, stages, vertex, draw.vertex_stage_buffers);
	if (state.ps_active) {
		DescribeBuffers(graphics, stages, pixel, draw.pixel_stage_buffers);
		pixel.buffer_ranges = &draw.pixel_stage_buffers;
	}
	vertex.buffer_ranges = &draw.vertex_stage_buffers;
	if (vertex.module->info.stage != ShaderType::Mesh) {
		DescribeVertexBuffers(state.vertex_info[0], draw.vertex_buffers);
		state.vertex_ranges = &draw.vertex_buffers;
	}
}

void DrawRuns::Work(const std::stop_token& stop, PipelineCache::Finder& finder) {
	KYTY_PROFILER_THREAD("Thread_DrawRuns");
	Common::t_checks_throw                  = true;
	LibKernel::Memory::t_reads_backing_only = true;
	auto& readers = m_context.GetPipelineCache().Readers();
	auto  idle    = std::chrono::steady_clock::now();
	while (!stop.stop_requested()) {
		auto       first = m_claimed.load(std::memory_order_relaxed);
		const auto end   = m_published.load(std::memory_order_acquire);
		if (first < end) {
			const auto last = std::min(end, first + DrawsAtOnce);
			if (m_claimed.compare_exchange_weak(first, last, std::memory_order_acquire)) {
				std::optional<uint64_t> window; // Of a draw that reads by address.
				{
					const std::shared_lock lock {readers};
					for (auto draw = first; draw < last; ++draw) {
						const auto now = At(draw).draw.window;
						if (Prepare(draw, finder)) window = now;
					}
				}
				if (window && g_close_for_readers) CloseForReaders(*window);
				idle = std::chrono::steady_clock::now();
			}
			continue;
		}
		if (const auto waited = std::chrono::steady_clock::now() - idle; waited < m_spin_time) {
			if (waited < ShortWait) {
				for (int i = 0; i < 16; ++i) Pause();
			} else {
				std::this_thread::yield(); // The game's threads come first.
			}
			continue;
		}
		const auto wake = m_wake.load();
		m_sleeping.fetch_add(1);
		if (m_claimed.load() >= m_published.load() && !stop.stop_requested()) {
			m_wake.wait(wake);
		}
		m_sleeping.fetch_sub(1);
		idle = std::chrono::steady_clock::now();
	}
}

} // namespace Libs::Graphics
