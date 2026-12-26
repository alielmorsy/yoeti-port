#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MASTERSEMAPHORE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MASTERSEMAPHORE_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <atomic>
#include <deque>
#include <mutex>

namespace Libs::Graphics {

struct GraphicContext;

// A timeline semaphore at 0.
[[nodiscard]] vk::Semaphore CreateTimeline(vk::Device device);

// Counts submissions. A tick may have a second part on the compute queue, which signals a semaphore of
// its own and which later ticks do not wait for. "Free" means that every tick up to this one is done with
// both parts: nothing uses its resources any more. "Finished" means that this tick is done, while an
// earlier one may still run on the compute queue: what it wrote can be read. Without parts on the compute
// queue the two are the same.
class MasterSemaphore {
public:
	explicit MasterSemaphore(GraphicContext& graphics);
	~MasterSemaphore();
	KYTY_CLASS_NO_COPY(MasterSemaphore);

	[[nodiscard]] uint64_t CurrentTick() const noexcept {
		return m_current_tick.load(std::memory_order_acquire);
	}
	[[nodiscard]] uint64_t KnownGpuTick() const noexcept {
		return m_gpu_tick.load(std::memory_order_acquire);
	}
	// Of the graphics queue alone.
	[[nodiscard]] uint64_t KnownGraphicsTick() const noexcept {
		return m_graphics_tick.load(std::memory_order_acquire);
	}
	// The latest tick whose part on the compute queue is known to be done, or 0.
	[[nodiscard]] uint64_t KnownComputeTick() const noexcept {
		return m_compute_done.load(std::memory_order_acquire);
	}
	[[nodiscard]] bool     IsFree(uint64_t tick) const noexcept { return KnownGpuTick() >= tick; }
	[[nodiscard]] bool     IsFinished(uint64_t tick) const {
		return IsFree(tick) || (KnownGraphicsTick() >= tick && !RunsCompute(tick));
	}
	[[nodiscard]] uint64_t NextTick() noexcept {
		return m_current_tick.fetch_add(1, std::memory_order_release);
	}
	[[nodiscard]] vk::Semaphore Handle() const noexcept { return m_semaphore; }
	// Signaled with their ticks by the parts on the compute queue. Null before the first.
	[[nodiscard]] vk::Semaphore ComputeHandle() const noexcept { return m_compute_semaphore; }

	// Before the tick is submitted: it gets a part on the compute queue.
	void               NoteCompute(uint64_t tick);
	// Whether the tick has a part on the compute queue that is not known to be done.
	[[nodiscard]] bool RunsCompute(uint64_t tick) const;

	void Refresh();
	void Wait(uint64_t tick);
	void WaitFinished(uint64_t tick);

private:
	void Update(uint64_t graphics, uint64_t compute);
	void WaitFor(uint64_t tick, uint64_t compute);

	GraphicContext&       m_graphics;
	vk::Semaphore         m_semaphore         = nullptr;
	vk::Semaphore         m_compute_semaphore = nullptr;
	std::atomic<uint64_t> m_gpu_tick {0};
	std::atomic<uint64_t> m_graphics_tick {0};
	std::atomic<uint64_t> m_current_tick {1};
	// The ticks with an unfinished part on the compute queue, in order, and the first of them or 0.
	mutable std::mutex    m_compute_mutex;
	std::deque<uint64_t>  m_compute_ticks;
	std::atomic<uint64_t> m_first_compute {0};
	std::atomic<uint64_t> m_compute_done {0};
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MASTERSEMAPHORE_H_
