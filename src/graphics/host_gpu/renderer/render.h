#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRENDER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRENDER_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/leaveOut.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/renderer/upscaler/upscaler.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace HW {
class Context;
class UserConfig;
class Shader;
} // namespace HW

struct GraphicContext;
struct DrawCallInfo;
struct DrawEmitInfo;
struct DrawIndexBufferSource;
struct NotedDraw;
class RenderContext;
class CommandScheduler;
struct RenderExecutorTestAccess;

enum class DrawOffsetSource : uint8_t {
	DrawState,
	IndirectArgs,
};

// Nonzero address: the GPU reads count Vulkan indirect draw records, stride bytes apart.
struct DrawIndirectArgs {
	uint64_t              address = 0;
	uint32_t              count   = 0;
	uint32_t              stride  = 0;
	ShaderIndirectOffsets offsets;
	uint64_t              count_address = 0; // If nonzero, the GPU reads the count, up to count.
};

struct DrawIndexArgs {
	uint32_t         index_count         = 0;
	const void*      index_addr          = nullptr;
	uint32_t         instance_count      = 0;
	uint32_t         index_type_and_size = 0;
	int32_t          base_vertex         = 0;
	uint32_t         first_instance      = 0;
	DrawOffsetSource offset_source       = DrawOffsetSource::DrawState;
	// With indirect records, index_count is INDEX_BUFFER_SIZE.
	DrawIndirectArgs indirect;
};

struct DrawAutoArgs {
	uint32_t         vertex_count   = 0;
	uint32_t         instance_count = 0;
	uint32_t         first_vertex   = 0;
	uint32_t         first_instance = 0;
	DrawOffsetSource offset_source  = DrawOffsetSource::DrawState;
	uint64_t         instance_count_address = 0; // If nonzero, the GPU reads instance_count.
	DrawIndirectArgs indirect;
};

struct SubmitInfo {
	static constexpr uint32_t MaxSemaphores = 4;

	std::array<vk::Semaphore, MaxSemaphores>          wait_semaphores {};
	std::array<uint64_t, MaxSemaphores>               wait_ticks {};
	std::array<vk::PipelineStageFlags, MaxSemaphores> wait_stages {};
	std::array<vk::Semaphore, MaxSemaphores>          signal_semaphores {};
	std::array<uint64_t, MaxSemaphores>               signal_ticks {};
	uint32_t                                          num_wait_semaphores   = 0;
	uint32_t                                          num_signal_semaphores = 0;
	// Whether this work uses what the recording thread submits.
	bool                                              after_recorded        = true;

	void AddWait(vk::Semaphore semaphore, uint64_t tick = 1,
	             vk::PipelineStageFlags stage = vk::PipelineStageFlagBits::eAllCommands) {
		EXIT_IF(semaphore == nullptr || num_wait_semaphores >= MaxSemaphores);
		wait_semaphores[num_wait_semaphores] = semaphore;
		wait_ticks[num_wait_semaphores]      = tick;
		wait_stages[num_wait_semaphores++]   = stage;
	}

	void AddSignal(vk::Semaphore semaphore, uint64_t tick = 1) {
		EXIT_IF(semaphore == nullptr || num_signal_semaphores >= MaxSemaphores);
		signal_semaphores[num_signal_semaphores] = semaphore;
		signal_ticks[num_signal_semaphores++]    = tick;
	}
};

// KYTY_COMPUTE_OVERLAP: 0 puts a barrier after every dispatch, 1 leaves it out between dispatches
// whose descriptors do not conflict, 2 (default) also where the guest does not order them.
[[nodiscard]] int ComputeOverlapLevel();

// Ranges as they come. For a dispatch's few, and for those of many that are mostly dropped unread.
class RangeList {
public:
	void Add(uint64_t address, uint64_t size) {
		EXIT_IF(size == 0 || size > UINT64_MAX - address);
		m_ranges.emplace_back(address, address + size);
	}
	void               Clear() { m_ranges.clear(); }
	[[nodiscard]] bool Empty() const { return m_ranges.empty(); }
	[[nodiscard]] bool Intersects(uint64_t address, uint64_t size) const {
		return std::ranges::any_of(m_ranges, [end = address + size, address](const auto& range) {
			return range.first < end && address < range.second;
		});
	}
	template <typename Func>
	void ForEach(Func&& func) const {
		for (const auto& [begin, end]: m_ranges) func(begin, end);
	}

private:
	std::vector<std::pair<uint64_t, uint64_t>> m_ranges;
};

// What dispatches access: guest buffer ranges and images of their descriptors, and more.
template <typename Ranges>
struct ComputeAccesses {
	Ranges               reads;
	Ranges               writes;
	std::vector<ImageId> images_read;
	std::vector<ImageId> images_written;
	// Hashes of shaders that read guest memory by address: any of it. They write by descriptor only.
	std::vector<uint64_t> address_readers;
	bool                  any_image = false; // Reads a resident image heap.
	bool                  gds       = false;

	// Goes through all ranges of other, and searches these for each.
	[[nodiscard]] std::optional<PerfDiag::ComputeBarrier>
	     Conflict(const ComputeAccesses<RangeList>& other) const;
	void Merge(const ComputeAccesses<RangeList>& other);
	// Keeps the memory: every dispatch and every barrier starts a new list.
	void Clear() {
		reads.Clear();
		writes.Clear();
		images_read.clear();
		images_written.clear();
		address_readers.clear();
		any_image = gds = false;
	}
};
using ComputeAccess = ComputeAccesses<RangeList>;

// The dispatches recorded since the last barrier. The guest orders dispatches with waits, flushes
// and labels, and each ends its draw window (BufferCache::EndDrawWindow). Dispatches of one window
// may overlap on the console whatever they access, so only those of earlier windows can conflict.
class ComputeGroup {
public:
	[[nodiscard]] std::optional<PerfDiag::ComputeBarrier> Conflict(const ComputeAccess& access,
	                                                               uint64_t             window) {
		Enter(window);
		return m_earlier.Conflict(access);
	}
	void Add(const ComputeAccess& access, uint64_t window) {
		Enter(window);
		m_current.Merge(access);
	}
	void Clear() {
		m_earlier.Clear();
		m_current.Clear();
	}
	[[nodiscard]] uint64_t                         Window() const noexcept { return m_window; }
	[[nodiscard]] const ComputeAccesses<RangeSet>& Earlier() const noexcept { return m_earlier; }
	[[nodiscard]] const ComputeAccess&             Current() const noexcept { return m_current; }

private:
	void Enter(uint64_t window) {
		if (m_window != window) {
			m_window = window;
			m_earlier.Merge(m_current);
			m_current.Clear();
		}
	}

	ComputeAccesses<RangeSet> m_earlier;
	// Of the dispatches in m_window, which no other one of it is compared with. Most groups end
	// before their window does.
	ComputeAccess m_current;
	uint64_t      m_window = 0;
};

class CommandBuffer {
public:
	~CommandBuffer() = default;

	KYTY_CLASS_NO_COPY(CommandBuffer);

	[[nodiscard]] bool IsInvalid() const noexcept { return m_buffer == nullptr; }

	void BeginRendering(const RenderState& state) const;
	void EndRendering() const;
	// The number of the pass being recorded, which no other pass has, or 0.
	[[nodiscard]] uint64_t OpenPass() const noexcept { return m_rendering ? m_pass : 0; }

	// For recording any command: first orders it after the dispatches whose barrier is deferred.
	[[nodiscard]] vk::CommandBuffer
	Handle(PerfDiag::ComputeBarrier cause = PerfDiag::ComputeBarrier::Command) const {
		if (m_compute_pending) {
			FlushCompute(cause);
		}
		m_synced       = false;
		m_bda_followed = true;
		m_touched      = true;
		return m_buffer;
	}
	// Handle for copies outside a pass, after one barrier that makes everything before it visible to
	// everything after it, in place of that of the pending dispatches. The caller ends its copies with a
	// barrier that makes them visible to everything too, so the next writer needs none.
	[[nodiscard]] vk::CommandBuffer SyncAll(PerfDiag::ComputeBarrier cause) const;
	// For state and image barriers of the draw or dispatch being recorded, which need no order
	// against earlier dispatches or bring their own.
	[[nodiscard]] vk::CommandBuffer Native() const noexcept {
		m_touched = true;
		return m_buffer;
	}
	// Around the dispatch commands. Consecutive dispatches that need no order share one barrier; a
	// null access conflicts with everything. storage_writes asks for the order after earlier reads
	// that a writer needs. joins is JoinsCompute's answer for this dispatch: it holds until a
	// command ends the pending dispatches.
	void BeginCompute(const ComputeAccess* access, bool storage_writes, bool joins) const;
	void EndCompute(const ComputeAccess* access, bool writes_memory, bool indirect) const;
	[[nodiscard]] bool ComputePending() const noexcept { return m_compute_pending; }
	[[nodiscard]] bool IsSynced() const noexcept { return m_synced; }
	// Whether a dispatch recorded since the last barrier writes any of the bytes by descriptor. Those that
	// write by address do not stay pending.
	[[nodiscard]] bool ComputeWrites(uint64_t address, uint64_t size) const {
		return m_compute_pending && (m_compute_group.Earlier().writes.Intersects(address, size) ||
		                             m_compute_group.Current().writes.Intersects(address, size));
	}
	// Whether BeginCompute will put no barrier between the pending dispatches and this one.
	[[nodiscard]] bool JoinsCompute(const ComputeAccess* access, bool storage_writes) const {
		return m_compute_pending && !ComputeBarrierCause(access, storage_writes);
	}
	// Uploads CPU-written memory for a dispatch that reads by address, once per draw window: the
	// guest wrote what its dispatches read before the window began. A new buffer brings pages that were
	// not uploaded, so a change of the page table makes the next dispatch look again.
	void PrepareComputeBda() const;
	[[nodiscard]] GraphicContext&   GetGraphics() const noexcept { return m_graphics; }
	[[nodiscard]] RenderContext&    GetContext() const noexcept { return m_context; }
	[[nodiscard]] HW::Context&      GetRegisters() const noexcept { return *m_registers; }
	[[nodiscard]] HW::UserConfig&   GetUserConfig() const noexcept { return *m_user_config; }
	[[nodiscard]] HW::Shader&       GetShaders() const noexcept { return *m_shaders; }

private:
	explicit CommandBuffer(CommandScheduler& scheduler);
	void Bind(HW::Context& registers, HW::UserConfig& user_config, HW::Shader& shaders) noexcept {
		m_registers   = &registers;
		m_user_config = &user_config;
		m_shaders     = &shaders;
	}

	void Begin();
	void End() const;
	void FlushCompute(PerfDiag::ComputeBarrier cause) const;
	void EndComputeGroup(PerfDiag::ComputeBarrier cause) const;
	[[nodiscard]] std::optional<PerfDiag::ComputeBarrier>
	ComputeBarrierCause(const ComputeAccess* access, bool storage_writes) const;

	RenderContext&      m_context;
	GraphicContext&     m_graphics;
	vk::CommandBuffer   m_buffer = nullptr;
	mutable RenderState m_render_state;
	mutable bool        m_rendering   = false;
	mutable uint64_t    m_pass        = 0;
	static inline uint64_t s_passes   = 0; // GPU thread.
	// Dispatches recorded since the last barrier.
	mutable ComputeGroup  m_compute_group;
	mutable bool          m_compute_pending = false;
	mutable bool          m_compute_writes  = false;
	// Nothing but barriers and dispatches waiting for one follows a full barrier.
	mutable bool          m_synced          = false;
	// Whether anything was recorded since the scheduler began the buffer.
	mutable bool          m_touched         = false;
	static constexpr uint64_t NoWindow      = UINT64_MAX;
	// The draw window, submission and state of the page table PrepareComputeBda last uploaded for.
	mutable uint64_t          m_bda_window   = NoWindow;
	mutable uint64_t          m_bda_tick     = 0;
	mutable uint64_t          m_bda_table    = 0;
	mutable bool              m_bda_followed = false; // By any other command.
	HW::Context*        m_registers   = nullptr;
	HW::UserConfig*     m_user_config = nullptr;
	HW::Shader*         m_shaders     = nullptr;

	friend class CommandScheduler;
};

namespace Pssr {
struct Request;
}

class RenderExecutor {
public:
	explicit RenderExecutor(RenderContext& context): m_context(context) {}
	~RenderExecutor();
	KYTY_CLASS_NO_COPY(RenderExecutor);

	// With missing, a dispatch that has to wait for GPU-written shader inputs may list them there
	// and do nothing. The caller tries again once the host can read them.
	void DispatchDirect(CommandBuffer& buffer, uint32_t thread_group_x, uint32_t thread_group_y,
	                    uint32_t thread_group_z, uint32_t mode, bool async_compute,
	                    std::vector<std::pair<uint64_t, uint64_t>>* missing = nullptr,
	                    NotedDraw* noted = nullptr);
	// False without a dispatch: it counts threads and needs the counts on the CPU.
	bool DispatchIndirect(CommandBuffer& buffer, uint64_t args_addr, uint32_t mode,
	                      bool async_compute,
	                      std::vector<std::pair<uint64_t, uint64_t>>* missing = nullptr);
	[[nodiscard]] bool NeedsCpuThreadCounts(uint64_t shader) const {
		return m_cpu_thread_counts.contains(shader);
	}
	// At the end of a guest frame.
	void EndFrame() { m_frame++; }
	[[nodiscard]] LeaveOut::Stats& GetLeaveOutStats() { return m_leave_out_stats; }
	void ProcessPssr(CommandBuffer& buffer, const Pssr::Request& request);

	// Fetches what recording a prepared draw or dispatch of a run will look up. Changes nothing.
	void FetchAhead(const NotedDraw& draw) const;
	// Any thread, while the GPU thread records: fills what PrepareBindings and FindBuffers would find for a
	// stage of a draw or dispatch noted in the draw window, as far as it is known already. Both check that
	// nothing changed since, and do the rest. Touches no image, buffer or guest memory.
	void LookUpAhead(const ShaderStageRuntime& runtime, uint64_t window, PreparedBindings& prepared) const;
	// The bindings to prepare for a stage: those of LookUpAhead if their images still hold, else own, which
	// keeps the images of a whole stage from one draw to the next.
	[[nodiscard]] PreparedBindings& BindingsOf(const ShaderStageRuntime& stage, PreparedBindings& own) const;
	void PrepareBindings(const ShaderStageRuntime& runtime, PreparedBindings& prepared);
	void                           FindBuffers(std::span<PreparedBindings* const> stages);
	void                           RebindBuffers(PreparedBindings& bindings);
	void                           RebindImages(PreparedBindings& bindings);
	// For g_depth_writer: the view its writes to a depth image go to, or null to bind as usual.
	// FinishDepthWrites, after the dispatch, stores them into the depth image.
	[[nodiscard]] vk::ImageView BindDepthWrites(const ShaderStageRuntime& runtime, uint32_t written);
	void                        FinishDepthWrites();
	void CommitBindings(CommandBuffer& buffer, vk::PipelineBindPoint pipeline_bind_point,
	                    const PipelineCache::Pipeline&     pipeline,
	                    std::span<PreparedBindings* const> bindings);
	// Why a descriptor was bound as null.
	struct Refusal {
		Common::CheckFailed check;
		// It describes a texture, but not one that can be made or used here.
		bool unsupported = false;
	};
	// A descriptor that cannot be bound binds null and leaves the reason in RefusedBy. The description
	// stays in the result if another image at the address may change that.
	[[nodiscard]] TextureBinding ResolveTexture(const ShaderRecompiler::IR::ImageResource&   resource,
	                                            const ShaderRecompiler::IR::DescriptorValue& value,
	                                            bool stencil_clear = false);
	[[nodiscard]] const std::optional<Refusal>& RefusedBy() const { return m_refused; }

private:
	// False, with nothing drawn, when the draw's indirect records or instance count need the CPU.
	// noted is what other threads may have prepared of the draw.
	bool DrawIndex(CommandBuffer& buffer, const DrawIndexArgs& args, NotedDraw* noted = nullptr);
	bool DrawAuto(CommandBuffer& buffer, const DrawAutoArgs& args, NotedDraw* noted = nullptr);

	struct GraphicsBindings {
		std::array<PreparedBindings, 3> vertex;
		PreparedBindings                pixel;
	};

	void PrepareGraphicsBindings(std::span<PreparedBindings* const> stages, DrawTargets& targets);
	// KYTY_LOOK_AHEAD=2: looks up again what LookUpAhead found and the draw or dispatch is about to use.
	void CheckAhead(const ShaderStageRuntime& runtime, const PreparedBindings& prepared);
	void ResolveRenderColorTarget(CommandBuffer& buffer, RenderColorInfo& target,
	                              uint32_t render_target_slot, bool ignore_target_mask = false,
	                              bool exact_format = false);
	void ResolveRenderDepthTarget(CommandBuffer& buffer, RenderDepthInfo& target);
	[[nodiscard]] bool DepthStencilCopy(CommandBuffer& buffer);
	[[nodiscard]] bool CopyDepthToColor(CommandBuffer& buffer, const DrawCallInfo& draw,
	                                    const DrawEmitInfo& emit, const DrawRenderState& state);
	[[nodiscard]] bool PrepareDrawRenderState(CommandBuffer& buffer, const DrawCallInfo& draw,
	                                          DrawRenderState& state, NotedDraw* noted);
	void               ExecutePreparedDraw(CommandBuffer& buffer, const DrawCallInfo& draw,
	                                       const DrawRenderState& state, const DrawEmitInfo& emit,
	                                       const DrawIndexBufferSource& index_source);
	[[nodiscard]] RenderState AcquireRenderTargets(CommandBuffer& buffer, RenderColorInfo* colors,
	                                               uint32_t color_count, RenderDepthInfo& depth,
	                                               vk::ImageAspectFlags& feedback_aspects,
	                                               std::span<PreparedBindings* const> stages = {});
	[[nodiscard]] bool        ResolveColorTargets(CommandBuffer& buffer);
	[[nodiscard]] bool        ConsumeMetadataColorOperation(CommandBuffer& buffer);
	void                      BindImage(ImageId id, bool storage);
	void                      BindRenderTarget(ImageId id);
	// Whether m_targets, found for the last draw, are the targets of this one; binds them if so.
	[[nodiscard]] bool        KeepTargets(const HW::Context& hw, uint32_t mrt_mask);
	void                      RememberTargets(const HW::Context& hw, uint32_t mrt_mask);
	// Whether an indirect draw can be left out: the host can read its records, none has vertices and
	// instances, and all that recording it would do besides was done for the last draw.
	[[nodiscard]] bool        DrawsNothing(const CommandBuffer& buffer, const DrawIndirectArgs& records,
	                                       bool indexed);
	// Whether the last draw's pass goes on, so that AcquireRenderTargets would change nothing and
	// give m_pass.rendering again; accesses the images as it does if so.
	[[nodiscard]] bool        ContinuesPass(const CommandBuffer& buffer);
	void                      ResetBindings();
	// Whether to leave out the draw that is recorded but for its draw command, as its pipeline is not
	// ready. If not, the pipeline is built before those of draws that are.
	[[nodiscard]] bool        LeavesOut(const CommandBuffer& buffer, const DrawCallInfo& draw,
	                                    const DrawRenderState& state, const DrawEmitInfo& emit,
	                                    PipelineCache::Pipeline& pipeline, bool writes_buffers);
	[[nodiscard]] bool        TryConsumeComputeMetaClear(const ShaderComputeInputInfo& input,
	                                                     const CommandBuffer&          buffer);
	[[nodiscard]] bool TryConsumeComputeFill(const ShaderComputeInputInfo& input,
	                                        CommandBuffer& command, uint32_t group_x,
	                                        uint32_t group_y, uint32_t group_z, uint32_t mode);
	[[nodiscard]] bool        Upscale(vk::CommandBuffer command, const Pssr::Request& request,
	                                  Dlss::Inputs& inputs);
	// Upscales with DLSS or FSR; PSSR falls back to linear scaling. False if nothing was written.
	bool RecordUpscale(CommandBuffer& buffer, const Pssr::Request& request, bool pssr);
	// Gives frame generation what the game's FSR3 is given for this frame.
	void PrepareFrameGeneration(CommandBuffer& buffer, const Pssr::Request& request,
	                            const float (&device_to_view_depth)[4], float meters);
	// With --fsr3-to-dlss, true when DLSS takes the place of this dispatch of the game's FSR3.
	[[nodiscard]] bool        ReplaceFsr3(const ShaderComputeInputInfo& input, CommandBuffer& buffer);

	// A null feature is one the upscaler refused or failed.
	struct UpscalerContext {
		uint64_t                           context;
		Dlss::Creation                     creation;
		std::unique_ptr<Upscaler::Feature> feature;
	};

	// GET_LOD_STATS counters since their last reset. With --lod-stats a bound T# with counting
	// enabled counts as sampled at its BASE_LEVEL, clamped when its MIN_LOD lies above that level.
	struct MipStatsCounter {
		uint8_t finest_level = 15; // no samples
		bool    clamped      = false;
		bool    unclamped    = false;
	};

	RenderContext&                        m_context;
	bool                                  m_lod_stats = Config::LodStatsEnabled();
	GraphicsBindings                     m_graphics_bindings;
	// What the targets of a draw are resolved from. The colors are those in mrt_mask.
	struct TargetRegisters {
		bool                                                       known       = false;
		uint32_t                                                   mrt_mask    = 0;
		uint32_t                                                   target_mask = 0;
		std::array<HW::RenderTarget, RENDER_COLOR_ATTACHMENTS_MAX> colors;
		HW::DepthRenderTarget                                      depth;
		HW::RenderControl                                          render_control;
		HW::DepthControl                                           depth_control;
		HW::StencilControl                                         stencil_control;
		HW::StencilMask                                            stencil_mask;
		float                                                      depth_clear_value   = 0.0f;
		uint8_t                                                    stencil_clear_value = 0;
	};
	// The pass of the last draw. No number if a shader samples one of its targets.
	struct TargetPass {
		uint64_t    number = 0;
		uint64_t    epoch  = 0; // ResolveCache::Epoch
		bool        plain  = false;
		RenderState rendering;
	};

	void CreateThreadCounts();
	// Records the conversion of the thread counts at args, guest address args_addr, into m_thread_counts.
	void ConvertThreadCounts(CommandBuffer& buffer, vk::DeviceAddress args, uint64_t args_addr,
	                         const ShaderComputeInputInfo& input);

	// The current draw's targets; PrepareDrawRenderState resolves them if they changed.
	DrawTargets                           m_targets;
	TargetRegisters                       m_target_registers;
	TargetPass                            m_pass;
	uint64_t                              m_frame      = 0;
	LeaveOut::Stats                       m_leave_out_stats;
	PreparedBindings                     m_compute_bindings;
	std::vector<ImageId>                  m_bound_images;
	ImageId                               m_depth_writes; // The depth image BindDepthWrites is for.
	std::optional<Refusal>                m_refused;      // Of the last ResolveTexture.
	// Descriptors that describe no texture, by their hash. The words alone decide that, so they stay so.
	struct KnownRefusal {
		ShaderRecompiler::IR::ImageResource   resource;
		ShaderRecompiler::IR::DescriptorValue value;
		Common::CheckFailed                   check;
	};
	std::unordered_map<uint64_t, KnownRefusal> m_known_refusals;
	std::vector<vk::DescriptorImageInfo>  m_descriptor_images;
	std::vector<vk::WriteDescriptorSet>   m_descriptor_writes;
	vk::DescriptorSetLayout               m_pssr_descriptor_layout = nullptr;
	vk::PipelineLayout                    m_pssr_pipeline_layout   = nullptr;
	vk::Pipeline                          m_pssr_pipeline          = nullptr;
	vk::PipelineLayout                    m_thread_counts_layout   = nullptr;
	vk::Pipeline                          m_thread_counts_pipeline = nullptr;
	// Group and thread counts of the indirect dispatch being recorded (gpu_thread_counts.comp).
	std::unique_ptr<Buffer>               m_thread_counts;
	uint32_t                              m_thread_counts_offset = 0; // Of the last conversion.
	// Shaders by address whose thread counts have to be read by the CPU.
	std::unordered_set<uint64_t>          m_cpu_thread_counts;
	std::vector<UpscalerContext>          m_upscaler_contexts;
	// Of the FSR3 frame being recorded; its images are what the game passed in.
	std::optional<Pssr::Request>          m_fsr3_request;
	float                                 m_fsr3_pre_exposure = 1.0f;
	bool                                  m_fsr3_replaced     = false; // in the last FSR3 frame
	std::array<MipStatsCounter, 256>      m_mip_stats {};

	friend class CommandProcessor;
	friend struct RenderExecutorTestAccess;
};

// The group counts of a direct dispatch, which may count threads.
void SetDispatchCounts(ShaderComputeInputInfo& input, const HW::ComputeShaderInfo& regs,
                       const uint32_t (&counts)[3], uint32_t mode);

[[nodiscard]] bool ResolveComputeBufferFill(const ShaderComputeInputInfo& input, uint32_t group_x,
                                            uint32_t group_y, uint32_t group_z, uint32_t mode,
                                            ShaderBufferResource& descriptor,
                                            uint32_t& packed_clear, uint64_t& size);

} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRENDER_H_ */
