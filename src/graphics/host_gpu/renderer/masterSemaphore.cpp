#include "graphics/host_gpu/renderer/masterSemaphore.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/perfDiag.h"

#include <algorithm>
#include <array>
#include <chrono>

namespace Libs::Graphics {

static vk::Semaphore CreateTimeline(vk::Device device) {
	vk::SemaphoreTypeCreateInfo type_info {};
	type_info.semaphoreType = vk::SemaphoreType::eTimeline;
	type_info.initialValue  = 0;

	vk::SemaphoreCreateInfo create_info {};
	create_info.pNext = &type_info;

	vk::Semaphore semaphore = nullptr;
	const auto    result    = device.createSemaphore(&create_info, nullptr, &semaphore);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || semaphore == nullptr);
	return semaphore;
}

static uint64_t CounterValue(vk::Device device, vk::Semaphore semaphore) {
	uint64_t   counter = 0;
	const auto result  = device.getSemaphoreCounterValue(semaphore, &counter);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
	return counter;
}

static void Raise(std::atomic<uint64_t>& value, uint64_t to) {
	auto known = value.load(std::memory_order_acquire);
	while (known < to && !value.compare_exchange_weak(known, to, std::memory_order_release,
	                                                  std::memory_order_relaxed)) {
	}
}

MasterSemaphore::MasterSemaphore(GraphicContext& graphics)
    : m_graphics(graphics), m_semaphore(CreateTimeline(graphics.device)) {}

MasterSemaphore::~MasterSemaphore() {
	m_graphics.device.destroySemaphore(m_semaphore, nullptr);
	m_graphics.device.destroySemaphore(m_compute_semaphore, nullptr);
}

void MasterSemaphore::NoteCompute(uint64_t tick) {
	std::lock_guard lock(m_compute_mutex);
	if (m_compute_semaphore == nullptr) {
		m_compute_semaphore = CreateTimeline(m_graphics.device);
	}
	EXIT_IF(!m_compute_ticks.empty() && m_compute_ticks.back() >= tick);
	m_compute_ticks.push_back(tick);
	m_first_compute.store(m_compute_ticks.front(), std::memory_order_seq_cst);
}

bool MasterSemaphore::RunsCompute(uint64_t tick) const {
	const auto first = m_first_compute.load(std::memory_order_seq_cst);
	if (first == 0 || tick < first) [[likely]] {
		return false;
	}
	std::lock_guard lock(m_compute_mutex);
	return std::ranges::binary_search(m_compute_ticks, tick);
}

// Each queue has reached its value. The one of the graphics queue was read first: a tick it has reached
// was noted before, if it has a part on the compute queue.
void MasterSemaphore::Update(uint64_t graphics, uint64_t compute) {
	auto done = graphics;
	if (m_first_compute.load(std::memory_order_seq_cst) != 0) [[unlikely]] {
		std::lock_guard lock(m_compute_mutex);
		while (!m_compute_ticks.empty() && m_compute_ticks.front() <= compute) {
			Raise(m_compute_done, m_compute_ticks.front());
			m_compute_ticks.pop_front();
		}
		const auto first = m_compute_ticks.empty() ? 0 : m_compute_ticks.front();
		m_first_compute.store(first, std::memory_order_seq_cst);
		done = first == 0 ? done : std::min(done, first - 1);
	}
	Raise(m_gpu_tick, done);
	Raise(m_graphics_tick, graphics);
}

void MasterSemaphore::Refresh() {
	const auto graphics = CounterValue(m_graphics.device, m_semaphore);
	const auto compute  = m_first_compute.load(std::memory_order_seq_cst) != 0
	                          ? CounterValue(m_graphics.device, m_compute_semaphore)
	                          : 0;
	Update(graphics, compute);
}

void MasterSemaphore::Wait(uint64_t tick) {
	if (IsFree(tick)) {
		return;
	}
	Refresh();
	// The part on the compute queue of a tick that is not submitted yet is unknown at first.
	while (!IsFree(tick)) {
		uint64_t compute = 0;
		{
			std::lock_guard lock(m_compute_mutex);
			const auto      later = std::ranges::upper_bound(m_compute_ticks, tick);
			compute               = later == m_compute_ticks.begin() ? 0 : *std::prev(later);
		}
		WaitFor(tick, compute);
	}
}

void MasterSemaphore::WaitFinished(uint64_t tick) {
	if (IsFinished(tick)) {
		return;
	}
	Refresh();
	while (!IsFinished(tick)) {
		WaitFor(tick, RunsCompute(tick) ? tick : 0);
	}
}

void MasterSemaphore::WaitFor(uint64_t tick, uint64_t compute) {
	const std::array      semaphores {m_semaphore, m_compute_semaphore};
	const std::array      values {tick, compute};
	vk::SemaphoreWaitInfo wait_info {};
	wait_info.semaphoreCount = compute != 0 ? 2 : 1;
	wait_info.pSemaphores    = semaphores.data();
	wait_info.pValues        = values.data();

	Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GpuWaits,
	                                         Common::DebugCounters::Counter::GpuWaitNs);
	const auto t0     = std::chrono::steady_clock::now();
	const auto result = m_graphics.device.waitSemaphores(&wait_info, UINT64_MAX);
	const auto dt_ns  = static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0)
	        .count());
	PerfDiag::RecordWait(PerfDiag::CurrentWaitReason(), dt_ns);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
	Refresh();
}

} // namespace Libs::Graphics
