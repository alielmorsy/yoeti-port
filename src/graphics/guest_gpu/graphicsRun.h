#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/threads.h"
#include "common/uniqueFunction.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/host_gpu/renderer/pipeline/tableReadAhead.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <semaphore>
#include <span>
#include <thread>
#include <vector>

namespace Libs::Graphics {

class RenderContext;

class GuestGpu final {
public:
	explicit GuestGpu(RenderContext& renderer);
	~GuestGpu();
	KYTY_CLASS_NO_COPY(GuestGpu);

	void               Shutdown();
	[[nodiscard]] bool IsStopping();
	void               SendCommand(Common::UniqueFunction<void>&& command);
	// The same for a signal that lists may wait for, also while the GPU shuts down.
	void               SendSignal(Common::UniqueFunction<void>&& command);
	void               SendCommandSync(Common::UniqueFunction<void>&& command);
	// Runs a readback request on the GPU thread and waits for it. A request can also run while the
	// GPU thread waits for a copy inside a packet; it then gets true, may use nothing the packet
	// can be in the middle of, and returns false to run again between packets.
	void               SendReadbackSync(std::function<bool(bool)>&& request);
	// GPU thread, inside a packet: runs the waiting readback requests that can run there.
	void               ProcessReadbacks();
	// Returns once a copy a queue is suspended for lands, a queue's label has its value or other work
	// arrives, at most after 1 ms.
	void               SpinForQueues();

	// Submitted command memory is borrowed and must remain valid until GPU execution completes.
	void Submit(std::span<const uint32_t> commands);
	void SubmitCompute(uint32_t queue, std::span<const uint32_t> commands);
	void SubmitFlipPreparation(uint64_t request_id);
	// Insert an ordered graphics drain; only a previous suspend point can block the caller.
	void SuspendPoint();
	// Wait for guest command processing, including all compute queues and the signals held back for them
	// (not native GPU completion).
	void              WaitForIdle();
	[[nodiscard]] int GetFrameNum() const;

	struct ParallelStats {
		uint64_t threads_used       = 0;
		uint64_t batches_dispatched = 0;
		uint64_t slices_parallel    = 0;
	};
	[[nodiscard]] ParallelStats GetParallelStats() const noexcept {
		return {
		    .threads_used       = m_parallel_threads_used,
		    .batches_dispatched = m_parallel_batches_total.load(std::memory_order_relaxed),
		    .slices_parallel    = m_parallel_slices_total.load(std::memory_order_relaxed),
		};
	}

	[[nodiscard]] static bool IsGpuThread() noexcept;

private:
	static constexpr uint32_t ComputePipeCount     = 7;
	static constexpr uint32_t QueuesPerComputePipe = 8;
	static constexpr uint32_t ComputeQueueCount    = ComputePipeCount * QueuesPerComputePipe;
	static constexpr uint32_t ComputeQueueBase     = 0x20;
	static constexpr uint32_t QueueCount           = 1 + ComputeQueueCount;

	enum class SubmissionType { Commands, FlipPreparation, SuspendPoint };

	struct Submission {
		SubmissionType            type     = SubmissionType::Commands;
		uint32_t                  queue_id = 0;
		std::span<const uint32_t> commands;
		Pm4Execution              execution;
		bool                      blocked         = false;
		uint64_t                  flip_request_id = 0;
		std::shared_ptr<TableReadAhead::List> read_ahead; // Null when nothing reads it ahead.
	};

	struct ReadbackRequest {
		std::function<bool(bool)> run;
		bool                      done = false; // GPU thread only.
		std::binary_semaphore     finished {0};
	};
	static void       RunReadback(ReadbackRequest& request, bool inside_packet);

	void              WatchQueues() { // Under m_queue_mutex.
		m_watch_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
	}
	void              PushCommand(Common::UniqueFunction<void>&& command); // Under m_queue_mutex.
	void              Enqueue(Submission submission);
	void              ProcessCommands();
	bool              Process(Submission& submission);
	void              StartParallelWorkers();
	void              StopParallelWorkers();
	void              DispatchParallelBatch(std::vector<Submission>& batch);
	static void       ThreadRun(void* data);
	CommandProcessor& GetProcessor(uint32_t queue_id);

	RenderContext&                                 m_renderer;
	Common::Mutex                                  m_queue_mutex;
	std::mutex                                     m_shutdown_mutex;
	Common::CondVar                                m_work_available;
	Common::CondVar                                m_idle;
	std::array<std::deque<Submission>, QueueCount> m_queues;
	std::deque<Common::UniqueFunction<void>>       m_commands;
	std::atomic_uint32_t                           m_pending_commands {0};
	std::vector<std::shared_ptr<ReadbackRequest>>  m_readbacks; // Not yet done; also in m_commands.
	uint32_t                                       m_next_queue        = 0;
	uint32_t                                       m_submission_count  = 0;
	// Until when a stop of all queues is watched instead of slept through: a while after the last
	// progress or new list.
	std::chrono::steady_clock::time_point          m_watch_until;
	bool                                           m_processing          = false;
	bool                                           m_accepting           = true;
	bool                                           m_stopping            = false;
	bool                                           m_shutdown_complete   = false;
	bool                                           m_pending_flush       = false;
	uint32_t                                       m_pending_flush_queue = 0;
	uint64_t                                       m_pending_flush_tick  = 0;
	std::binary_semaphore                          m_suspend_point_ready {1};

	std::unique_ptr<CommandProcessor>                                m_gfx_cp;
	std::array<std::unique_ptr<CommandProcessor>, ComputeQueueCount> m_compute_cp;

	std::atomic_int m_done_num = 0;
	std::jthread    m_thread;

	// KYTY_PARALLEL_CP=1 worker pool and A/B telemetry (empty / 0 threads when disabled).
	bool                                m_parallel_cp       = false;
	bool                                m_parallel_unlocked = false;
	uint32_t                            m_parallel_threads_used = 0;
	std::mutex                          m_parallel_mutex;
	std::condition_variable             m_parallel_cv;
	std::condition_variable             m_parallel_done_cv;
	std::deque<std::function<void()>>   m_parallel_tasks;
	size_t                              m_parallel_inflight = 0;
	bool                                m_parallel_stopping = false;
	std::mutex                          m_parallel_record_mutex;
	std::vector<std::jthread>           m_parallel_workers;
	std::atomic<uint64_t>               m_parallel_batches_total {0};
	std::atomic<uint64_t>               m_parallel_slices_total {0};

	friend class CommandProcessor;
};
} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_ */
