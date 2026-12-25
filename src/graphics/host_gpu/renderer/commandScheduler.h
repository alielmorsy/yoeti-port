#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_

#include "common/common.h"
#include "common/uniqueFunction.h"
#include "graphics/host_gpu/renderer/dynamicState.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/render.h"

#include <array>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <queue>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

// Times submissions on the GPU and, with KYTY_GPU_PROFILE=1, each draw and dispatch by shader and
// the work between them. A span runs from the end of everything before it to its own end, so the
// parts add up to the busy time.
class GpuTimer {
public:
	// Work recorded between spans; without any, the time went to barriers and waiting.
	enum Work : uint32_t {
		BufferCopy    = 1,
		ImageUpload   = 2, // Detiling included.
		ImageReadback = 4,
		ImageCopy     = 8,
		Clear         = 16,
		RayTracing    = 32,
	};
	static void Note(Work work) { s_between |= work; }

	explicit GpuTimer(CommandScheduler& scheduler): m_scheduler(scheduler) {}
	~GpuTimer();
	KYTY_CLASS_NO_COPY(GpuTimer);

	[[nodiscard]] static bool ProfileEnabled();
	void                      BeginBuffer();
	void                      EndBuffer();
	// Returns the span for EndSpan, or 0 when it is not timed.
	[[nodiscard]] uint32_t    BeginSpan(uint64_t shader, bool compute);
	void                      EndSpan(uint32_t span);
	// Prints what finished since the last call.
	void                      Print(FILE* out, double seconds, uint64_t frames);

private:
	static constexpr uint32_t Blocks      = 512;
	static constexpr uint32_t SpansPerRun = 1024; // Including the submission's own span.

	struct Span {
		uint64_t shader  = 0;
		uint32_t between = 0; // Work since the span before; of the submission: after its last span.
		bool     compute = false;
	};
	struct Block {
		uint64_t          tick = 0; // 0 while its queries are unused.
		std::vector<Span> spans;
	};
	inline static thread_local uint32_t s_between = 0;

	void Collect();

	CommandScheduler&         m_scheduler;
	vk::QueryPool             m_pool       = nullptr;
	uint32_t                  m_spans      = 0; // Per block; 0 before the first use.
	std::array<Block, Blocks> m_blocks;
	uint32_t                  m_next       = 0;
	uint32_t                  m_oldest     = 0;
	bool                      m_open       = false;
	uint64_t                  m_last_end   = 0;
	uint64_t                  m_busy       = 0; // Device ticks.
	uint64_t                  m_buffers    = 0;
	uint64_t                  m_skipped    = 0;
	uint64_t                  m_untimed    = 0; // Draws and dispatches past SpansPerRun.
	std::array<std::pair<uint64_t, uint32_t>, 2>                m_stages {}; // Draws, dispatches.
	std::unordered_map<uint32_t, uint64_t>                      m_between;   // Ticks by Work.
	std::unordered_map<uint64_t, std::pair<uint64_t, uint32_t>> m_shaders; // Ticks, spans.
};

class CommandScheduler {
public:
	CommandScheduler(RenderContext& context, GraphicContext& graphics);
	~CommandScheduler();
	KYTY_CLASS_NO_COPY(CommandScheduler);

	void           Begin(HW::Context& registers, HW::UserConfig& user_config, HW::Shader& shaders);
	// Changes which registers the current buffer refers to, until the next Begin.
	void           BindRegisters(HW::Context& registers, HW::UserConfig& user_config,
	                             HW::Shader& shaders) {
		CheckActive();
		m_command.Bind(registers, user_config, shaders);
	}
	void           EndRendering() { m_command.EndRendering(); }
	void           Flush();
	void           Flush(SubmitInfo& submit);
	void           FlushFrame();
	void           QueueBuffer();
	// Before a draw or dispatch: submits the recorded work once enough of it waits on an idle GPU,
	// so that a later readback does not find all of it still ahead.
	void           CountWork();
	// Between packets: submits the recorded work if it holds enough draws or dispatches.
	void           SubmitRecorded();
	void           Finish();
	CommandBuffer& BeginCommand();
	uint64_t       Submit(SubmitInfo submit = {});
	[[nodiscard]] bool CoalesceSubmitEnabled() const noexcept { return m_coalesce_submit; }
	[[nodiscard]] bool PoolReuseEnabled() const noexcept { return m_pool_reuse; }
	[[nodiscard]] bool ParallelCpEnabled() const noexcept { return m_parallel_cp; }
	[[nodiscard]] bool HasPendingSubmit() const noexcept { return !m_pending_buffers.empty(); }
	// Caller-thread only: workers must never mutate command pools.
	[[nodiscard]] vk::CommandBuffer AcquireThreadCommandBuffer(uint32_t thread_index);
	void                            EnqueueRecordedBuffers(std::span<const vk::CommandBuffer> buffers);
	// Deferred callbacks can observe an externally owned drain, but cannot initiate shutdown:
	// the priority runner cannot join itself.
	void                      Shutdown();
	void                      Wait(uint64_t tick);
	void                      PopPendingOperations();
	void                      DrainPriorityOperations();
	void                      WaitPriorityOperations(uint64_t tick);
	// Guest-memory completions use the priority queue; normal callbacks maintain GPU resources.
	void                      DeferOperation(Common::UniqueFunction<void>&& operation);
	void                      DeferPriorityOperation(Common::UniqueFunction<void>&& operation);
	[[nodiscard]] bool        HasPendingPriorityOperations();
	[[nodiscard]] static bool InDeferredOperation() noexcept;

	// The first barrier of a new image, which no command can have used yet, ahead of everything
	// recorded since the last submission. On NVIDIA any barrier parts the dispatches around it.
	void BarrierFirst(const vk::ImageMemoryBarrier2& barrier) { m_first_barriers.push_back(barrier); }

	[[nodiscard]] bool Active() const noexcept { return m_command.m_registers != nullptr; }
	void                           CheckActive() const;
	CommandBuffer&                 Current();
	[[nodiscard]] uint64_t         CurrentTick() const noexcept { return m_master.CurrentTick(); }
	[[nodiscard]] bool             IsFree(uint64_t tick);
	[[nodiscard]] GpuTimer&        GetGpuTimer() noexcept { return m_gpu_timer; }
	[[nodiscard]] MasterSemaphore& GetMasterSemaphore() noexcept { return m_master; }
	[[nodiscard]] DynamicState&    GetDynamicState() noexcept { return m_dynamic_state; }
	[[nodiscard]] RenderContext&   Context() const noexcept { return m_context; }
	[[nodiscard]] GraphicContext&  Graphics() const noexcept { return m_graphics; }

private:
	class CommandPool {
	public:
		CommandPool(GraphicContext& graphics, MasterSemaphore& master, bool use_slots,
		            bool recorded);
		~CommandPool();
		KYTY_CLASS_NO_COPY(CommandPool);

		vk::CommandBuffer Commit();
		// Caller-thread only: acquires from active slot's per-thread eTransient pool.
		vk::CommandBuffer AcquireThreadBuffer(uint32_t thread_index);
		void              AdvanceFrameSlot(uint64_t submitted_tick);
		void              MaybeAdvanceSlot(uint64_t submitted_tick);

	private:
		static constexpr size_t GrowStep           = 4;
		static constexpr size_t InitialSlotBuffers = 64;
		static constexpr size_t InitialSlots       = 4;
		static constexpr size_t MaxSlots           = 8;
		static constexpr size_t MaxBuffersPerSlot  = 1024;

		struct ThreadPool {
			vk::CommandPool                pool = nullptr;
			std::vector<vk::CommandBuffer> buffers;
			size_t                         next = 0;
		};

		struct PoolSlot {
			vk::CommandPool                pool = nullptr;
			std::vector<vk::CommandBuffer> buffers;
			size_t                         next      = 0;
			uint64_t                       last_tick = 0;
			std::vector<ThreadPool>        thread_pools;
		};

		size_t   Grow();
		PoolSlot CreateSlot(vk::CommandPoolCreateFlags flags);
		void     GrowSlot(PoolSlot& slot);
		void     GrowThreadPool(ThreadPool& tp);

		GraphicContext&                m_graphics;
		MasterSemaphore&               m_master;
		bool                           m_use_slots = false;
		bool                           m_recorded  = false;
		vk::CommandPool                m_pool      = nullptr;
		std::vector<vk::CommandBuffer> m_buffers;
		std::vector<uint64_t>          m_ticks;
		size_t                         m_hint = 0;
		std::vector<PoolSlot>          m_slots;
		size_t                         m_active_slot = 0;
	};

	enum class OperationState { Open, Draining, Closed };

	struct PendingOperation {
		Common::UniqueFunction<void> callback;
		uint64_t                     tick = 0;
	};

	struct SubmitScratch {
		std::vector<vk::CommandBufferSubmitInfo> cmd_infos;
		std::vector<vk::SemaphoreSubmitInfo>     wait_infos;
		std::vector<vk::SemaphoreSubmitInfo>     signal_infos;
	};

	void     BeginNext();
	// The command buffer for BarrierFirst, or null without any.
	[[nodiscard]] vk::CommandBuffer RecordFirst();
	static void QueueSubmit2(const void* data, const vk::CommandBuffer* buffers, uint32_t count);
	void     PriorityOperationsThread(std::stop_token stop);
	void     QueueOperation(Common::UniqueFunction<void>&& operation, bool priority);
	void     RunOperation(Common::UniqueFunction<void>&& operation);

	MasterSemaphore                      m_master;
	RenderContext&                       m_context;
	GraphicContext&                      m_graphics;
	bool                                 m_coalesce_submit = false;
	bool                                 m_pool_reuse      = false;
	bool                                 m_parallel_cp     = false;
	bool                                 m_early_submit    = false;
	bool                                 m_recorded        = false; // By the CommandRecorder.
	std::vector<vk::ImageMemoryBarrier2> m_first_barriers;
	uint64_t                             m_work_tick       = 0; // Tick m_work counts for.
	uint32_t                             m_work            = 0; // Draws and dispatches.
	CommandPool                          m_command_pool;
	CommandBuffer                        m_command;
	GpuTimer                             m_gpu_timer;
	DynamicState                         m_dynamic_state;
	std::vector<vk::CommandBuffer>       m_pending_buffers;
	SubmitScratch                        m_submit_scratch;
	std::queue<PendingOperation>         m_pending_operations;
	std::queue<PendingOperation>         m_priority_operations;
	std::vector<PendingOperation>        m_retire_scratch;
	std::mutex                           m_retire_mutex;
	std::mutex                           m_operation_mutex;
	std::condition_variable              m_operation_available;
	std::jthread                         m_priority_thread;
	uint64_t                             m_priority_active_tick = 0; // 0 while none runs
	OperationState                       m_operation_state      = OperationState::Open;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_
