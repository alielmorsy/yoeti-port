#include "graphics/host_gpu/renderer/drawRuns.h"

#include "common/assert.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "kernel/memory.h"

#include <algorithm>
#include <chrono>
#include <mutex>
#include <shared_mutex>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

namespace {

// Neighbours mostly share their pixel stage, which a thread then prepares once.
constexpr uint64_t DrawsAtOnce = 4;
// Waking a thread takes about as long as recording two draws.
constexpr uint64_t WorthWaking = 8;
constexpr auto     SpinTime    = std::chrono::microseconds(30);

void Pause() {
#if defined(__x86_64__) || defined(_M_X64)
	_mm_pause();
#else
	std::this_thread::yield();
#endif
}

} // namespace

DrawRuns::DrawRuns(RenderContext& context, uint32_t threads)
    : m_context(context), m_slots(std::make_unique<Slot[]>(MaxDraws)) {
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

void DrawRuns::Add(const std::variant<DrawIndexArgs, DrawAutoArgs>& args,
                   const TableReadAhead::Place& place, uint32_t opcode,
                   const DrawRegisters& registers, bool context_changed) {
	EXIT_IF(Full());
	auto& slot = At(m_added);
	auto& draw = slot.draw;
	slot.progress.store(Progress::Waiting, std::memory_order_relaxed);
	if (Empty()) m_waking = false;
	draw.ready       = false;
	draw.tables.pixel.module = nullptr;
	draw.args        = args;
	draw.place       = place;
	draw.opcode      = opcode;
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
	if (m_claimed.load(std::memory_order_relaxed) == first &&
	    m_claimed.compare_exchange_strong(first, first + 1u, std::memory_order_acquire)) {
		return slot.draw;
	}
	auto progress = slot.progress.load(std::memory_order_acquire);
	while (progress == Progress::Waiting) [[unlikely]] {
		Pause();
		progress = slot.progress.load(std::memory_order_acquire);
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

void DrawRuns::Prepare(Slot& slot, PipelineCache::Finder& finder) const {
	auto& draw = slot.draw;
	try {
		draw.ready = m_context.GetPipelineCache().FindGraphicsPrograms(
		    {*draw.context, draw.user_config, draw.shaders}, draw.place, finder, draw.tables,
		    draw.state);
	} catch (const Common::CheckFailed&) {
		// The GPU thread comes to the same check.
	}
	slot.progress.store(Progress::Done, std::memory_order_release);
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
				const std::shared_lock lock {readers};
				for (auto draw = first; draw < last; ++draw) {
					Prepare(At(draw), finder);
				}
				idle = std::chrono::steady_clock::now();
			}
			continue;
		}
		if (std::chrono::steady_clock::now() - idle < SpinTime) {
			for (int i = 0; i < 16; ++i) Pause();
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
