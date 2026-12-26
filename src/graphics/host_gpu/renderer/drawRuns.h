#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWRUNS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWRUNS_H_

#include "common/common.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/tableReadAhead.h"
#include "graphics/host_gpu/renderer/render.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <stop_token>
#include <thread>
#include <variant>
#include <vector>

namespace Libs::Graphics {

class RenderContext;

struct DispatchArgs {
	uint32_t groups[3] {};
	uint32_t mode          = 0;
	bool     async_compute = false;
};
using NotedArgs = std::variant<DrawIndexArgs, DrawAutoArgs, DispatchArgs>;

// A draw or direct dispatch whose packet was read, but that is not recorded yet.
struct NotedDraw {
	NotedArgs                                 args;
	TableReadAhead::Place                     place;
	uint32_t                                  opcode  = 0;
	uint64_t                                  window  = 0; // BufferCache::DrawWindow() of its packet.
	// Registers of the draw. The context is that of an earlier draw while it does not change.
	HW::Context*                              context = nullptr;
	HW::UserConfig                            user_config;
	HW::Shader                                shaders;
	HW::Context                               own_context;
	// What other threads found. The state is only filled if it is ready.
	bool                                      ready = false;
	DrawRenderState                           state;
	ShaderComputeInputInfo                    compute; // Of a dispatch, instead of the state.
	PipelineCache::DrawTables                 tables;
	// Where the buffers of a ready state lie, which points to these.
	std::vector<ShaderBufferRange>            vertex_stage_buffers;
	std::vector<ShaderBufferRange>            pixel_stage_buffers;
	VertexRanges                              vertex_buffers;
	// What RenderExecutor::LookUpAhead found; the stages point to them. That of a dispatch is the first.
	PreparedBindings                          vertex_bindings;
	PreparedBindings                          pixel_bindings;
};

// Draws that follow each other with nothing but register packets between them. The GPU thread notes
// them while it reads the packets, and other threads find their shaders and tables meanwhile. At the
// first other packet the GPU thread records them in their order. A draw that no other thread has
// begun, or that would change something shared, it does as if there were no run.
// Dispatches make runs of their own: a draw would not notice what a dispatch noted before it writes
// to its vertex tables.
class DrawRuns {
public:
	static constexpr uint32_t MaxDraws = 128;

	DrawRuns(RenderContext& context, uint32_t threads);
	~DrawRuns();
	KYTY_CLASS_NO_COPY(DrawRuns);

	// GPU thread, as everything below.
	[[nodiscard]] bool Empty() const noexcept { return m_added == m_recorded; }
	[[nodiscard]] bool Full() const noexcept { return m_added - m_recorded == MaxDraws; }
	// Notes a draw with the registers it has now. context_changed: since the last draw added.
	void               Add(const NotedArgs& args, const TableReadAhead::Place& place, uint32_t opcode,
	                       const DrawRegisters& registers, bool context_changed);
	// Whether the run is one of dispatches. Only while it is not empty.
	[[nodiscard]] bool HoldsDispatches() const noexcept { return m_dispatches; }
	// The next draw to record. It stays valid until Done.
	[[nodiscard]] NotedDraw& Next();
	void                Done() noexcept { m_recorded++; }
	// The draw after that of Next, if another thread is through with it; else null.
	[[nodiscard]] const NotedDraw* Following() const noexcept {
		if (m_added - m_recorded < 2u) return nullptr;
		const auto& slot = At(m_recorded + 1u);
		return slot.progress.load(std::memory_order_acquire) == Progress::Done && slot.draw.ready ? &slot.draw
		                                                                                        : nullptr;
	}
	// Hands what the threads counted to the read-ahead. Only while the run is empty.
	void                CollectCounts();

private:
	friend struct DrawRunsTestAccess;

	enum class Progress : uint32_t { Waiting, Done };
	struct alignas(64) Slot {
		std::atomic<Progress> progress {Progress::Waiting};
		NotedDraw             draw;
	};

	void               Work(const std::stop_token& stop, PipelineCache::Finder& finder);
	// Whether the draw reads by address.
	[[nodiscard]] bool Prepare(uint64_t number, PipelineCache::Finder& finder) const;
	void               Describe(NotedDraw& draw) const;
	void               LookUp(ShaderStageRuntime& stage, uint64_t window, PreparedBindings& bindings) const;
	// Closes the pages the guest wrote, for the first call of each draw window. It takes locks that the
	// GPU thread and the guest's faults spin for, so the caller holds none.
	void               CloseForReaders(uint64_t window);
	[[nodiscard]] Slot& At(uint64_t draw) const { return m_slots[draw % MaxDraws]; }

	RenderContext&                                      m_context;
	std::unique_ptr<Slot[]>                             m_slots;
	std::vector<std::unique_ptr<PipelineCache::Finder>> m_finders; // One per thread.
	// Draws are counted from the start. Those before m_claimed belong to one thread each.
	uint64_t                                            m_added    = 0;
	uint64_t                                            m_recorded = 0;
	bool                                                m_waking   = false; // In this run.
	bool                                                m_dispatches = false;
	// Whether the threads also work out where buffers lie. Temporary: not with KYTY_DRAW_RANGES=0.
	bool                                                m_describes = true;
	bool                                                m_plants_difference = false; // Tests, for the check mode.
	// How long a thread without work looks for some before it sleeps.
	std::chrono::microseconds                           m_spin_time;
	alignas(64) std::atomic<uint64_t> m_published {0};
	alignas(64) std::atomic<uint64_t> m_claimed {0};
	alignas(64) std::atomic<uint32_t> m_wake {0};
	std::atomic<uint32_t>             m_sleeping {0};
	std::atomic<uint64_t>             m_closed_before {0}; // Windows from here on have to be closed for.
	alignas(64) std::atomic<uint64_t> m_at {0}; // The draw the GPU thread is at.
	alignas(64) std::vector<std::jthread> m_threads;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWRUNS_H_
