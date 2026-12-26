#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TRANSFERSUBMITS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TRANSFERSUBMITS_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>

namespace Libs::Graphics {

struct GraphicContext;

// A copy for a readback, whose commands are recorded.
struct TransferSubmit {
	vk::Queue         queue;
	vk::CommandBuffer command;
	vk::Fence         fence; // Reset right before the submission.
	vk::Semaphore     master;
	uint64_t          tick = 0; // The copy waits for it.
	// Also for this one, if not null: the timeline of the compute queue.
	vk::Semaphore     compute;
	uint64_t          compute_tick = 0;
	// CommandRecorder::Submits() if the tick may not be submitted yet, or 0. A queue that waits for a
	// tick not submitted yet is valid, but froze RTX 50 cards elsewhere.
	uint64_t          submits = 0;
};

// Makes the submissions of readback copies on a thread of its own, as the driver takes long for each.
// A fence means nothing before its submission is made: it still has the state of its last use.
class TransferSubmits {
public:
	explicit TransferSubmits(GraphicContext& graphics);
	// Makes what was added first.
	~TransferSubmits();
	KYTY_CLASS_NO_COPY(TransferSubmits);

	// Null with KYTY_TRANSFER_THREAD=0: submissions are made where they are asked for. With 2, checks
	// whether copies had finished when they were used.
	[[nodiscard]] static std::unique_ptr<TransferSubmits> Create(GraphicContext& graphics);
	[[nodiscard]] static bool                             Checks();

	// Any thread, one at a time per fence and command buffer.
	static void Submit(GraphicContext& graphics, const TransferSubmit& submit);

	// GPU thread. Returns the number of the submission, which starts at 1.
	[[nodiscard]] uint64_t Add(const TransferSubmit& submit);

	// Any thread.
	[[nodiscard]] bool IsMade(uint64_t number) const noexcept {
		return m_made.load(std::memory_order_acquire) >= number;
	}
	void Wait(uint64_t number) const noexcept;

	// Tests: how long the thread waits before each submission.
	static inline std::atomic<uint32_t> s_delay_us {0};

private:
	static constexpr uint64_t Slots = 64; // More than there are copies at a time.

	void Work(const std::stop_token& stop);

	GraphicContext&                   m_graphics;
	std::array<TransferSubmit, Slots> m_submits;
	alignas(64) std::atomic<uint64_t> m_added {0};
	alignas(64) std::atomic<uint64_t> m_made {0};
	alignas(64) std::jthread m_thread;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TRANSFERSUBMITS_H_
