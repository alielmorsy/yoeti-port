#include "graphics/host_gpu/renderer/cache/transferSubmits.h"

#include "common/assert.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/perfDiag.h"

#include <chrono>
#include <cstdlib>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

namespace {

// Copies come in groups, and a guest thread waits for most of them.
constexpr auto SpinTime = std::chrono::microseconds(30);

void Pause() {
#if defined(__x86_64__) || defined(_M_X64)
	_mm_pause();
#else
	std::this_thread::yield();
#endif
}

int Mode() {
	static const int mode = [] {
		const char* value = std::getenv("KYTY_TRANSFER_THREAD");
		return value == nullptr ? 1 : std::atoi(value);
	}();
	return mode;
}

} // namespace

std::unique_ptr<TransferSubmits> TransferSubmits::Create(GraphicContext& graphics) {
	return Mode() != 0 && graphics.transfer_queue != nullptr
	           ? std::make_unique<TransferSubmits>(graphics)
	           : nullptr;
}

bool TransferSubmits::Checks() {
	return Mode() == 2;
}

TransferSubmits::TransferSubmits(GraphicContext& graphics)
    : m_graphics(graphics), m_thread([this](const std::stop_token& stop) { Work(stop); }) {}

TransferSubmits::~TransferSubmits() {
	const auto added = m_added.load(std::memory_order_relaxed);
	Wait(added);
	m_thread.request_stop();
	m_added.store(added + 1u);
	m_added.notify_one();
}

void TransferSubmits::Submit(GraphicContext& graphics, const TransferSubmit& submit) {
	if (submit.submits != 0) {
		CommandRecorder::SyncQueue(submit.submits);
	}
	// The semaphore wait also makes the finished writes of the other queues visible to the copy.
	const std::array semaphores {submit.master, submit.compute};
	const std::array ticks {submit.tick, submit.compute_tick};
	const std::array<vk::PipelineStageFlags, 2> stages {vk::PipelineStageFlagBits::eTransfer,
	                                                    vk::PipelineStageFlagBits::eTransfer};
	const uint32_t                        waits = submit.compute ? 2 : 1;
	const vk::TimelineSemaphoreSubmitInfo timeline {.waitSemaphoreValueCount = waits,
	                                                .pWaitSemaphoreValues    = ticks.data()};
	const vk::SubmitInfo info {.pNext              = &timeline,
	                           .waitSemaphoreCount = waits,
	                           .pWaitSemaphores    = semaphores.data(),
	                           .pWaitDstStageMask  = stages.data(),
	                           .commandBufferCount = 1,
	                           .pCommandBuffers    = &submit.command};
	RequireVulkanSuccess(graphics.device.resetFences(1, &submit.fence), "reset readback fence");
	auto& queue_mutex = graphics.ready_transfer_queue != nullptr &&
	                            submit.queue == graphics.ready_transfer_queue
	                        ? graphics.ready_transfer_queue_mutex
	                        : graphics.transfer_queue_mutex;
	Common::LockGuard lock(queue_mutex);
	RequireVulkanSuccess(submit.queue.submit(1, &info, submit.fence), "submit readback");
}

uint64_t TransferSubmits::Add(const TransferSubmit& submit) {
	const auto number = m_added.load(std::memory_order_relaxed) + 1u;
	EXIT_IF(number - m_made.load(std::memory_order_acquire) > Slots);
	m_submits[number % Slots] = submit;
	m_added.store(number, std::memory_order_release);
	m_added.notify_one();
	return number;
}

void TransferSubmits::Wait(uint64_t number) const noexcept {
	for (int i = 0; i < 256 && !IsMade(number); ++i) {
		Pause();
	}
	for (auto made = m_made.load(std::memory_order_acquire); made < number;
	     made      = m_made.load(std::memory_order_acquire)) {
		m_made.wait(made, std::memory_order_acquire);
	}
}

void TransferSubmits::Work(const std::stop_token& stop) {
	KYTY_PROFILER_THREAD("Thread_Transfers");
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// Guest threads wait for the copies, and others spin meanwhile.
	(void)Common::Thread::SetCurrentPriorityHighest();
#endif
	using Clock = std::chrono::steady_clock;
	uint64_t made  = 0;
	auto     since = Clock::now();
	for (;;) {
		const auto added = m_added.load(std::memory_order_acquire);
		if (stop.stop_requested()) {
			return;
		}
		if (added == made) {
			if (Clock::now() - since < SpinTime) {
				for (int i = 0; i < 16; ++i) Pause();
			} else {
				m_added.wait(made, std::memory_order_acquire);
				since = Clock::now();
			}
			continue;
		}
		if (const auto delay = s_delay_us.load(std::memory_order_relaxed); delay != 0) [[unlikely]] {
			std::this_thread::sleep_for(std::chrono::microseconds(delay));
		}
		const auto start = Clock::now();
		Submit(m_graphics, m_submits[++made % Slots]);
		m_made.store(made, std::memory_order_release);
		m_made.notify_all();
		since       = Clock::now();
		auto& stats = PerfDiag::GetStats();
		stats.transfer_thread_submits.fetch_add(1, std::memory_order_relaxed);
		stats.transfer_thread_ns.fetch_add(
		    static_cast<uint64_t>(
		        std::chrono::duration_cast<std::chrono::nanoseconds>(since - start).count()),
		    std::memory_order_relaxed);
	}
}

} // namespace Libs::Graphics
