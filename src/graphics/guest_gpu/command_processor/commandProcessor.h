#ifndef GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_COMMAND_PROCESSOR_H
#define GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_COMMAND_PROCESSOR_H

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pssr.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include <chrono>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <variant>
#include <vector>

namespace Libs::Graphics {

bool TestWaitRegMemValue(uint64_t value, uint64_t ref, uint64_t mask, uint32_t func);

enum class Pm4ProcessResult { Complete, Blocked };

enum class ContextStateOperation : uint32_t {
	Clear     = 0,
	Push      = 1,
	Pop       = 2,
	PushClear = 3,
};

struct IndirectDrawRegisters {
	uint32_t vertex_offset;
	uint32_t instance_offset;
	uint32_t index_offset;
	uint32_t draw_index;
};

class Pm4Execution {
public:
	[[nodiscard]] bool MadeProgress() const noexcept { return m_made_progress; }
	[[nodiscard]] bool IsAwaitingReadback() const noexcept {
		return m_awaiting_since != std::chrono::steady_clock::time_point {};
	}

private:
	friend class CommandProcessor;
	friend class GuestGpu;

	struct BufferCursor {
		std::span<const uint32_t> commands;
		uint32_t                  offset_dw = 0;
	};

	std::vector<BufferCursor> m_buffer_stack;
	std::span<const uint32_t> m_next_buffer;
	bool                      m_chain         = false;
	bool                      m_suspended     = false;
	bool                      m_made_progress = false;
	// For a packet suspended until the host can read GPU-written words: since when, and the shader
	// inputs it found missing.
	std::chrono::steady_clock::time_point      m_awaiting_since;
	// The WAIT_REG_MEM it is suspended at, if any.
	struct Wait {
		uint64_t address = 0;
		uint64_t ref     = 0;
		uint64_t mask    = 0;
		uint32_t func    = 0;
		uint32_t size    = 0;
	};
	Wait m_wait;
	std::vector<std::pair<uint64_t, uint64_t>> m_missing_inputs;
	// Diagnostics: when these were found missing, by which shader, and the one that came last.
	std::chrono::steady_clock::time_point m_missing_since;
	uint64_t                              m_missing_reader     = 0;
	size_t                                m_missing_last       = 0;
	bool                                  m_missing_unfinished = false;
	uint32_t                              m_missing_uses       = 0;
};

class CommandProcessor {
public:
	CommandProcessor(RenderContext& renderer, int interrupt_event_id)
	    : m_renderer(renderer), m_interrupt_event_id(interrupt_event_id) {}
	~CommandProcessor() = default;

	KYTY_CLASS_NO_COPY(CommandProcessor);

	void Reset();
	void ResetQueue(uint32_t op);
	void ApplyContextStateOperation(ContextStateOperation operation);

	void            BufferInit();
	void            BufferFlush();
	void            BufferFlushFrame();
	void            BufferWait();
	[[nodiscard]] bool NeedsFlush() const noexcept { return m_needs_flush; }
	void               ClearNeedsFlush() noexcept { m_needs_flush = false; }
	HW::Context&    GetCtx() { return m_ctx; }
	HW::UserConfig& GetUcfg() { return m_ucfg; }
	HW::Shader&     GetShCtx() { return m_sh_ctx; }

	void SetIndexType(uint32_t index_type_and_size);
	void SetIndexBaseAddress(uint64_t index_base_addr);
	void SetIndexBufferSize(uint32_t index_buffer_size);
	void SetDrawIndirectArgsBaseAddress(uint64_t draw_indirect_args_base_addr);
	void SetDispatchIndirectArgsBaseAddress(uint64_t dispatch_indirect_args_base_addr);
	[[nodiscard]] uint64_t GetDispatchIndirectArgsBaseAddress() const {
		return m_dispatch_indirect_args_base_addr;
	}
	void SetNumInstances(uint32_t num_instances);
	void DrawIndex(DrawIndexArgs args);
	void DrawIndexOffset(uint32_t index_offset, uint32_t index_count);
	void DrawIndexAuto(DrawAutoArgs args);
	void DrawIndirectMulti(uint32_t data_offset, uint32_t max_count_or_count,
	                       const volatile uint32_t* count_addr, uint32_t stride_in_bytes,
	                       IndirectDrawRegisters registers, uint32_t draw_initiator, bool indexed);
	void ReleaseMem(uint32_t data_sel, uint32_t interrupt_selector, void* address, uint64_t data,
	                uint32_t interrupt_context_id, bool gl2_writeback);
	void StoreEndOfPipe(uint32_t data_sel, void* address, uint64_t data);
	void WriteBackImages();
	void Flip(int handle, int index, int flip_mode, int64_t flip_arg);
	void PrepareCpuFlip(uint64_t request_id);
	void DispatchDirect(uint32_t thread_group_x, uint32_t thread_group_y, uint32_t thread_group_z,
	                    uint32_t mode);
	void DispatchIndirect(uint64_t args_addr, uint32_t mode);
	void WaitFlipDone(const uint64_t* label);
	void ProcessPssr(const Pssr::Request& request);
	void TriggerEvent(uint32_t event_type, uint32_t event_index, uint64_t event_address = 0);

	void WaitForRewind(bool valid);

	template <typename T>
	void WaitRegMem(uint32_t func, const T* addr, T ref, T mask, uint32_t wait_op);
	void MemSemaphore(uint64_t* counter, bool signal, bool write);
	void WriteData(uint64_t dst, const uint32_t* src, uint32_t dw_num, uint32_t write_control);
	void WriteReferenceClock(uint64_t dst_address, uint32_t num_bytes);
	void GetLodStats(volatile uint32_t* dst, uint32_t size, bool reset);
	void DmaData(uint8_t dst_sel, uint64_t dst_address_or_offset, uint8_t src_sel,
	             uint64_t src_address_or_offset_or_immediate, uint32_t num_bytes);
	void SetPredication(uint32_t condition, uint32_t op, uint32_t wait_op,
	                    const volatile void* address);
	[[nodiscard]] bool ShouldSkipPredicatedPackets() const { return m_predicate_skip; }
	// Reads a DWORD on the host. It waits for the GPU only if the GPU wrote these very bytes.
	[[nodiscard]] static uint32_t ReadDword(uint64_t address);

	// Whether the host can read the bytes without waiting for the GPU. If not, the queue suspends
	// and runs the current packet again once other queues had their turn.
	[[nodiscard]] bool AwaitReadback(uint64_t address, uint64_t size);

	Pm4ProcessResult Process(Pm4Execution& execution, std::span<const uint32_t> commands);
	void             ProcessIndirectBuffer(std::span<const uint32_t> commands, bool chain);

	[[nodiscard]] bool IsAsyncComputeQueue() const { return m_interrupt_event_id >= 0x20; }

private:
	void ProcessPm4(Pm4Execution& execution);
	// Whether an async compute queue can go on. Queues that wait for a label another one has written
	// meanwhile are released for it.
	[[nodiscard]] static bool FindsReadyCompute();
	// What the GPU thread does between two packets, or two draws of a run.
	void ProcessBetweenPackets();
	void FinishCloses(const uint32_t* packet, uint32_t opcode);
	// Notes the draw for other threads to prepare, or returns false: then it has to be done now, with
	// no draw left noted.
	bool NoteDraw(const std::variant<DrawIndexArgs, DrawAutoArgs>& args);
	// The same for a direct dispatch with the registers it has now.
	bool NoteDispatch(uint32_t x, uint32_t y, uint32_t z, uint32_t mode);
	// Records the noted draws or dispatches. Anything but register packets has to call it first.
	void RecordNotedDraws();
	void ResumeReadAhead(const Pm4Execution& execution);
	void SuspendPm4();
	// Runs a dispatch, or suspends the queue while shader inputs it needs are still on the GPU.
	template <typename Dispatch>
	void DispatchWithInputs(Dispatch&& dispatch);
	void                CountDraw();
	uint32_t            NumInstances();
	const void*         IndexAddress(uint32_t first_index) const;
	CommandScheduler&   GetScheduler() const { return m_renderer.GetCommandScheduler(); }
	CommandBuffer&      CurrentBuffer() { return GetScheduler().Current(); }

	RenderContext& m_renderer;
	HW::Context    m_ctx;
	std::optional<HW::Context> m_saved_ctx;
	HW::UserConfig m_ucfg;
	HW::Shader     m_sh_ctx;
	uint32_t       m_index_type_and_size              = 0;
	uint32_t       m_index_buffer_size                = 0;
	uint64_t       m_index_base_addr                  = 0;
	uint64_t       m_draw_indirect_args_base_addr     = 0;
	uint64_t       m_dispatch_indirect_args_base_addr = 0;
	// Persistent draw state. Indirect draws leave the address of their last instance count,
	// read only when a later draw inherits it.
	uint32_t m_num_instances      = 1;
	uint64_t m_num_instances_addr = 0;
	// Later draws whose count only the GPU knows. The last one with a nonzero count sets the
	// instance count instead.
	struct CountedDraws {
		uint64_t records;
		uint64_t count_addr;
		uint32_t max_count;
		uint32_t stride;
	};
	std::vector<CountedDraws> m_counted_draws;

	const int      m_interrupt_event_id;
	const uint32_t m_flush_draws                 = Config::GetFlushDraws();
	uint32_t       m_draws                       = 0; // Since the buffer start or CountDraw's flush
	uint64_t       m_synthetic_occlusion_counter = 0;
	bool           m_predicate_skip              = false;
	bool           m_needs_flush                 = false;
	bool           m_stops_for_compute           = false; // After a CS_PARTIAL_FLUSH, see ProcessPm4.
	bool           m_resumes_after_compute       = false; // Its list is stopped and will be tried again.
	bool           m_context_changed             = true; // Since the last noted draw.
};

} // namespace Libs::Graphics

#endif // GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_COMMAND_PROCESSOR_H
