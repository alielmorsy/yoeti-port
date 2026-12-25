#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/file.h"
#include "common/uniqueFunction.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/renderer/pipeline/tableReadAhead.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/rectListShader.h"
#include "graphics/shader/shader.h"
#include "graphics/shader/shaderCompiler.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <set>
#include <shared_mutex>
#include <span>
#include <stop_token>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
class CommandBuffer;
class ShaderCompilePool;

namespace ShaderRecompiler {
struct CompileOptions;
struct ShaderSource;
struct TranslateResult;
} // namespace ShaderRecompiler

namespace ShaderRecompiler::IR {
class ImageHeapSource;
} // namespace ShaderRecompiler::IR

namespace ShaderRecompiler::Spirv {
struct Profile;
} // namespace ShaderRecompiler::Spirv

#pragma pack(push, 1)

struct PipelineStaticParameters {
	bool                       negative_one_to_one      = false;
	bool                       depth_clip_enable        = true;
	vk::PrimitiveTopology      topology                 = vk::PrimitiveTopology::ePointList;
	// 0 without tessellation, 3 for a rectangle list, else the input control points.
	uint32_t                   patch_control_points     = 0;
	bool                       primitive_restart_enable = false;
	uint32_t                   samples                  = 1;
	bool                       sample_shading_enable    = false;
	bool                       alpha_to_coverage_enable = false;
	uint32_t                   color_mask[RENDER_COLOR_ATTACHMENTS_MAX]           = {};
	bool                       provoking_vtx_last                                 = false;
	vk::PolygonMode            polygon_mode                                       = vk::PolygonMode::eFill;
	uint8_t                    color_srcblend[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    color_comb_fcn[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    color_destblend[RENDER_COLOR_ATTACHMENTS_MAX]      = {};
	uint8_t                    alpha_srcblend[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    alpha_comb_fcn[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    alpha_destblend[RENDER_COLOR_ATTACHMENTS_MAX]      = {};
	bool                       separate_alpha_blend[RENDER_COLOR_ATTACHMENTS_MAX] = {};
	bool                       blend_enable[RENDER_COLOR_ATTACHMENTS_MAX]         = {};
};

struct PipelineRenderingState {
	std::array<vk::Format, RENDER_COLOR_ATTACHMENTS_MAX> color_formats {};
	vk::Format                                           depth_format   = vk::Format::eUndefined;
	vk::Format                                           stencil_format = vk::Format::eUndefined;
	uint32_t                                             color_count    = 0;
};

struct PipelineVertexInputState {
	struct Binding {
		uint32_t stride   = 0;
		uint8_t  instance = 0;
	};
	struct Attribute {
		uint32_t offset  = 0;
		uint8_t  binding = 0;
		uint8_t  format  = 0; // Guest buffer format.
	};

	std::array<Binding, ShaderVertexInputInfo::RES_MAX>   bindings {};
	std::array<Attribute, ShaderVertexInputInfo::RES_MAX> attributes {};
	uint8_t                                               binding_count   = 0;
	uint8_t                                               attribute_count = 0;
};

// Everything a graphics pipeline is made of besides the stage modules its ids name. Aligned so
// that rendering.color_formats can be passed to Vulkan.
struct alignas(4) GraphicsPipelineKey {
	// VS, LS or mesh; HS; TES; PS. 0 marks an absent stage.
	std::array<uint64_t, 4>  stage_ids {};
	PipelineRenderingState   rendering;
	PipelineVertexInputState vertex_input;
	PipelineStaticParameters static_params;

	bool operator==(const GraphicsPipelineKey& other) const;

	// Ghost of Yotei draws the same materials with and without target 5 of its G-buffer. Names the
	// target in either case, so that one pipeline does both; a target that is not bound takes no
	// writes. Needs GraphicContext::unused_attachments_enabled.
	void NameMotionTarget();
};

#pragma pack(pop)

// Keys are compared and hashed as bytes.
static_assert(std::has_unique_object_representations_v<GraphicsPipelineKey>);

// A compiled stage with what pipeline creation needs from it besides the key.
struct ShaderModule {
	uint64_t                                     id     = 0;
	// Null once a compute module's only pipeline exists.
	mutable vk::ShaderModule                     module = nullptr;
	ShaderRecompiler::IR::CompiledShaderInfo     info;
	ShaderRecompiler::IR::ResourceSpecialization specialization;
	uint64_t                                     specialization_hash = 0; // HashSpecialization
	std::vector<uint32_t>                        function_code;
	uint64_t                                     spirv_words = 0;
	// Rectangle-list PS: the parameters it reads.
	std::vector<RectListParameter>               rect_parameters;
	// Indirect mesh draw: a task shader reads the records and launches the groups.
	bool                                         mesh_task = false;
	// Checked for the shader list this session, so later lookups skip it.
	mutable bool                                 listed = false;
};

// A draw's depth target and its first color_count color targets.
struct DrawTargets {
	RenderDepthInfo depth;
	RenderColorInfo colors[RENDER_COLOR_ATTACHMENTS_MAX];
	uint32_t        color_count = 0;
};

// The guest memory of a draw's vertex buffers, where overlapping and touching ones are one range.
struct VertexRanges {
	struct Range {
		uint64_t begin;
		uint64_t end;
	};

	// Filled only up to the draw's buffers and to count.
	std::array<uint64_t, ShaderVertexInputInfo::RES_MAX> sizes;
	std::array<Range, ShaderVertexInputInfo::RES_MAX>    ranges;
	uint32_t                                             count = 0;
};

// A draw's topology and shader stages (from PipelineCache::GetGraphicsPrograms).
struct DrawRenderState {
	// Color targets the pixel program writes.
	uint32_t                             mrt_mask = 0;
	vk::PrimitiveTopology                topology = vk::PrimitiveTopology::ePointList;
	bool                                 primitive_restart_enable = false;
	bool                                 ps_active                = false;
	std::array<ShaderVertexInputInfo, 3> vertex_info;
	ShaderPixelInputInfo                 ps_input_info;
	// Input: the user-data slots a GPU-read indirect draw patches.
	ShaderIndirectOffsets                indirect_offsets;
	bool                                 indirect_draw = false;
	// What DescribeVertexBuffers gives, if another thread has called it already.
	const VertexRanges*                  vertex_ranges = nullptr;

	[[nodiscard]] std::span<const ShaderVertexInputInfo> VertexStages() const {
		return {vertex_info.data(), vertex_info[1].stage ? 3u : 1u};
	}
};

// Writes the shader store on its own thread, running jobs in the order they were posted.
class ShaderStoreWriter {
public:
	ShaderStoreWriter();
	// Keeps the first `kept` bytes of the store at `path`, or starts it over with `header`.
	void Open(const std::filesystem::path& path, std::span<const uint8_t> header, uint64_t kept);
	// Whether the store is open.
	explicit operator bool() const { return !m_file.IsInvalid(); }
	// Compresses `record` and appends it on the store thread, in call order.
	void Append(std::vector<uint8_t>&& record);
	void Post(Common::UniqueFunction<void>&& job);
	// Runs the queued jobs and stops the thread; jobs posted later never run. Safe to call again.
	void Finish() { m_thread = {}; }

private:
	friend struct PipelineCacheTestAccess;

	Common::File                             m_file;
	std::mutex                               m_mutex;
	std::condition_variable_any              m_ready;
	std::queue<Common::UniqueFunction<void>> m_jobs;
	// Declared last, so it drains the queue and joins before the rest is destroyed.
	std::jthread m_thread;
};

// The registers a draw uses.
struct DrawRegisters {
	HW::Context&    context;
	HW::UserConfig& user_config;
	HW::Shader&     shaders;
};

// The owning renderer serializes access, including saves while the GPU is running. Only
// FindGraphicsPrograms runs beside it.
class PipelineCache {
	struct Program;
	struct ProgramKey;
	// An entry of m_program_cache; it stays where it is.
	using ProgramEntry = std::pair<const ProgramKey, Program>;

public:
	// Without a shader store or shader list path nothing is kept across runs.
	PipelineCache(GraphicContext& graphics, ShaderRecompiler::IR::ImageHeapSource* image_heap,
	              const std::filesystem::path& shader_store = {}, bool run_warmup = true,
	              const std::filesystem::path& shader_list = {});
	~PipelineCache();
	KYTY_CLASS_NO_COPY(PipelineCache);
	// Loads cached shaders from the configured shader store, rebuilds those only the shader list
	// has and compiles the pipelines of both.
	void RunWarmUp(std::stop_token stop = {});
	// Finishes the pipelines being built and the queued writes and stops the store thread, then
	// writes the driver cache if it changed.
	void Save();

	// After the warm-up a worker builds the pipeline itself, while the rest is there at once. So
	// commands can be recorded with it, and only what executes them waits, see Bind.
	struct Pipeline {
		vk::PipelineLayout      pipeline_layout       = nullptr;
		vk::Pipeline            pipeline              = nullptr; // Ready or Wait while it can be built.
		vk::DescriptorSetLayout descriptor_set_layout = nullptr;
		// The push constant range's stages, which every update names.
		vk::ShaderStageFlags    push_stages;
		bool                    uses_push_descriptors = false;
		bool                    uses_image_heap       = false;
		// Of a live build, for PipelineCache::Await and to decide whether its draws may be left out.
		bool                    awaited               = false;
		bool                    left_out              = false;
		uint64_t                left_out_since        = 0; // The frame of the first such draw.
		uint64_t                compile               = 0; // GuestPause::BeginCompile
		uint64_t                words                 = 0; // Of all stages; 0 if unknown.

		// Null while it is built.
		[[nodiscard]] vk::Pipeline Ready() const noexcept {
			return vk::Pipeline {Handle().load(std::memory_order_acquire)};
		}
		vk::Pipeline Wait() const noexcept {
			Handle().wait(nullptr, std::memory_order_acquire);
			return Ready();
		}
		void Publish(vk::Pipeline built) noexcept {
			Handle().store(static_cast<VkPipeline>(built), std::memory_order_release);
			Handle().notify_all();
		}
		// The pipeline must stay in the cache until the command is executed.
		void Bind(vk::CommandBuffer buffer, vk::PipelineBindPoint point) const {
			if (const auto ready = Ready(); ready != nullptr) [[likely]] {
				buffer.bindPipeline(point, ready);
			} else {
				CommandRecorder::BindWhenReady(
				    buffer, point,
				    [](const void* pipeline) {
					    return static_cast<VkPipeline>(static_cast<const Pipeline*>(pipeline)->Wait());
				    },
				    this);
			}
		}

	private:
		[[nodiscard]] std::atomic_ref<VkPipeline> Handle() const noexcept {
			static_assert(sizeof(vk::Pipeline) == sizeof(VkPipeline));
			return std::atomic_ref<VkPipeline> {
			    reinterpret_cast<VkPipeline&>(const_cast<vk::Pipeline&>(pipeline))};
		}
	};

	// What the stages of a draw read, for a state that FindGraphicsPrograms filled.
	struct DrawTables {
		struct Stage {
			ShaderRecompiler::IR::ResourceSnapshot       resources;
			ShaderRecompiler::IR::ResourceSpecialization specialization;
			TableReadAhead::Origin                       read;
			const ShaderModule*                          module = nullptr; // Null without the rest.
			const ShaderRecompiler::IR::ResourcePlan*    plan   = nullptr;
			DescriptorReader                             reader = DescriptorReader::Helper;
		};
		Stage    vertex, pixel;
		uint64_t shader_map = 0; // ShaderMapVersion() before the shaders were looked up.
	};

	// Reads the shaders and registers bound in `command` into the state's shader stages.
	// Uses the pixel stage of the tables, if there are any and it still holds.
	void GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state,
	                         DrawTables* tables = nullptr);

	// What a thread keeps between its calls of FindGraphicsPrograms.
	class Finder;
	[[nodiscard]] std::unique_ptr<Finder> NewFinder() const;
	// As GetGraphicsPrograms for the draw at the place, but on any thread and without changing
	// anything shared. False if only GetGraphicsPrograms can do it, for which the tables may hold the
	// pixel stage all the same. The caller holds Readers shared.
	// The state must be new or filled by this function before.
	[[nodiscard]] bool FindGraphicsPrograms(const DrawRegisters&         registers,
	                                        const TableReadAhead::Place& place, Finder& finder,
	                                        DrawTables& tables, DrawRenderState& state);
	// GPU thread, before the draw is recorded: does what FindGraphicsPrograms had to leave out. False
	// if TableReadAhead::Holds sees that the guest wrote to the tables since. The words that describe
	// vertex attributes and buffers are not looked at again: nothing between the draws of a run tells
	// the guest that it may rewrite what they read.
	[[nodiscard]] bool FinishGraphicsPrograms(const CommandBuffer& command, DrawTables& tables,
	                                          const DrawRenderState& state);
	// The same for one stage.
	[[nodiscard]] bool FinishStage(const DrawTables& tables, DrawTables::Stage& stage) const;
	[[nodiscard]] std::shared_mutex& Readers() const { return m_readers; }
	// GPU thread, while the finder is not in use.
	void AddCounts(Finder& finder);
	// GPU thread, for reports: what the tables of a stage hold now. False if that takes a wait for the
	// GPU or an image heap.
	[[nodiscard]] static bool ReadAgain(const ShaderStageRuntime&               stage,
	                                    ShaderRecompiler::IR::ResourceSnapshot& resources);
	// Null skips the dispatch.
	// With missing, a program known to need GPU-written words may return null and list them there,
	// having changed nothing. The caller tries again once the host can read them.
	const ShaderModule* GetComputeProgram(const HW::ComputeShaderInfo& regs,
	                                      ShaderComputeInputInfo&      input_info,
	                                      std::vector<std::pair<uint64_t, uint64_t>>* missing = nullptr);

	// The same for a direct dispatch as FindGraphicsPrograms and FinishGraphicsPrograms are for a draw,
	// with the vertex stage of the tables. The group counts are in input_info already.
	[[nodiscard]] bool FindComputeProgram(const HW::ComputeShaderInfo& regs,
	                                      const TableReadAhead::Place& place, Finder& finder,
	                                      DrawTables& tables, ShaderComputeInputInfo& input_info);
	[[nodiscard]] bool FinishComputeProgram(const HW::ComputeShaderInfo& regs, DrawTables& tables,
	                                        const ShaderComputeInputInfo& input_info);
	// Whether the dispatch's program was used lately and never waited for GPU-written words.
	[[nodiscard]] bool CanNoteDispatch(const HW::ComputeShaderInfo& regs, bool thread_dimensions) const;

	// Null unless KYTY_READ_AHEAD is set.
	[[nodiscard]] TableReadAhead* GetReadAhead() const { return m_read_ahead.get(); }

	Pipeline& GetGraphicsPipeline(const CommandBuffer& command, const DrawRenderState& state,
	                              const DrawTargets& targets);
	Pipeline& GetComputePipeline(const ShaderComputeInputInfo& input_info);
	// GPU thread, for a graphics pipeline that is not ready and whose draw is recorded all the same: its
	// build goes before those of draws that are left out, and it can pause the game.
	void Await(Pipeline& pipeline);
	// A compute module has one pipeline, so it is not needed after that pipeline exists.
	void ReleaseComputeModule(const ShaderModule& module);

private:
	friend struct PipelineCacheTestAccess;

	struct Program {
		std::unique_ptr<ShaderRecompiler::ShaderSource> call_source;
		ShaderRecompiler::IR::ResourcePlan           resource_plan;
		ShaderRecompiler::IR::ResourceSnapshot       resources;
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		std::deque<ShaderModule>                     modules; // They stay where they are.
		bool                                         skip_dispatch = false;
		bool                                         needs_readbacks = false; // Seen to wait for them.
		// A search for a module that serves another variant, everything it depended on, and the module
		// it found. No module had the variant itself.
		struct Served {
			uint64_t                                     wanted = 0; // HashSpecialization
			std::vector<uint32_t>                        inputs; // ServingInputs
			ShaderRecompiler::IR::PushData::Window       push_data;
			size_t                                       modules = 0; // As many as there were.
			size_t                                       module  = 0;
		};
		static constexpr size_t                      MaxServed = 8;
		std::vector<Served>                          served;
		size_t                                       next_served = 0;
		std::vector<uint32_t>                        serving_inputs; // Scratch.
		size_t                                       last_module = 0; // Found last by its own variant.
		// Any thread: the module for a specialization and its hash if that is known, with the snapshot
		// made to fit it. inputs is scratch.
		template <bool HasCalls>
		const ShaderModule*
		FindKnownModule(ShaderRecompiler::IR::PushData::Window                push_data,
		                const ShaderRecompiler::IR::ResourceSpecialization&   wanted, uint64_t hash,
		                ShaderRecompiler::IR::ResourceSnapshot& snapshot, size_t& last,
		                std::vector<uint32_t>& inputs) const;

		[[nodiscard]] std::span<const uint32_t> FunctionCode() const;
		bool RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime);
		template <bool HasCalls>
		// With a hash, resources and specialization are current already, and it is that of the latter.
		const ShaderModule* FindModule(const ShaderRecompiler::IR::SrtRuntime& runtime,
		                               ShaderRecompiler::IR::PushData::Window  push_data,
		                               std::shared_mutex&                      readers,
		                               std::optional<uint64_t>                 known_hash = {});
		// Whether a module may serve other variants than its own.
		[[nodiscard]] bool SharesModules() const;
		// Makes a new variant's module serve later variants too.
		void GeneralizeSpecialization(bool stand_ins);
	};

	struct ProgramKey {
		ShaderType            stage           = ShaderType::Unknown;
		uint64_t              hash            = 0;
		uint32_t              user_data_count = 0;
		std::vector<uint32_t> static_state;

		bool operator==(const ProgramKey&) const = default;
	};

	// The pixel stage of the last draw that had one: the registers its input info follows from,
	// compared and copied as bytes, and what they gave. Draws in a row mostly differ in user data.
	struct LastPixel {
		uint64_t                    shader_map     = 0; // ShaderMapVersion(); 0 if there was none.
		uint32_t                    target_mask    = 0;
		ShaderPixelParameterMode    parameter_mode = ShaderPixelParameterMode::FirstVertex;
		HW::PsStageRegisters        stage;
		HW::ShaderRegisters         shader;
		// Of slot 0 and the slots in the target mask.
		struct Target {
			HW::ColorInfo    info;
			HW::BlendControl blend;
			bool             bound = false;
		};
		std::array<Target, RENDER_COLOR_ATTACHMENTS_MAX> targets;

		ShaderParams         params;
		ShaderPixelInputInfo info; // Without its stage.
		ProgramEntry*        program = nullptr; // Null until it is looked up.

		[[nodiscard]] bool Matches(uint64_t version, const HW::Context& context,
		                           const HW::PixelShaderInfo& regs,
		                           ShaderPixelParameterMode   mode) const;
		void Remember(uint64_t version, const HW::Context& context, const HW::PixelShaderInfo& regs,
		              ShaderPixelParameterMode mode);
	};

public:
	class Finder {
		friend class PipelineCache;

		ProgramKey             key;
		LastPixel              last_pixel;
		std::vector<uint32_t>  serving_inputs;
		TableReadAhead::Taker  taker;
		// The module of a program found last by its own variant, in a slot picked by the program.
		struct Last {
			const Program* program = nullptr;
			size_t         module  = 0;
		};
		std::array<Last, 1024> last;
	};

private:
	// Variants of one source share a bucket; ProgramKey equality compares the state.
	struct ProgramKeyHash {
		std::size_t operator()(const ProgramKey& key) const { return key.hash; }
	};

	struct GraphicsPipelineKeyHash {
		std::size_t operator()(const GraphicsPipelineKey& key) const;
	};

	using ModuleMap = std::unordered_map<uint64_t, const ShaderModule*>;

	// What a module is compiled from, as the shader list keeps it. The static state, wave size and
	// user data base follow from the input info, of which only the stage's own is kept.
	struct ModuleInputs {
		uint64_t              id              = 0; // Of the module, to check a rebuild against.
		ShaderType            stage           = ShaderType::Unknown;
		uint64_t              hash            = 0;
		uint32_t              user_data_count = 0;
		std::vector<uint32_t> code;
		std::vector<uint32_t> back_code;
		// The plan's buffers, images and samplers, which the specialization's entries index.
		std::array<uint32_t, 3>                      resource_counts {};
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		ShaderRecompiler::IR::PushData::Window       push_data;
		ShaderVertexInputInfo                        vertex {};
		ShaderPixelInputInfo                         pixel;
		ShaderComputeInputInfo                       compute;
	};

	struct ListedSource {
		ProgramKey   key;
		ModuleInputs inputs; // Of any variant.
	};

	struct CompiledModule {
		ShaderModule          module;
		std::vector<uint32_t> spirv;
		uint32_t              compile_ms = 0;
	};

	struct RebuiltModule {
		ProgramKey                         key;
		ShaderRecompiler::IR::ResourcePlan resource_plan;
		CompiledModule                     compiled;
	};

	GraphicContext&                        m_graphics;
	const ShaderRecompiler::Spirv::Profile m_profile;
	ShaderRecompiler::IR::ImageHeapSource* m_image_heap;
	// FindGraphicsPrograms reads the programs with this held shared. The GPU thread, which alone
	// changes them, holds it while it adds a program, a module or a known variant.
	mutable std::shared_mutex              m_readers;
	std::unordered_map<ProgramKey, Program, ProgramKeyHash> m_program_cache;
	// Modules compiled per stage.
	std::array<uint32_t, static_cast<size_t>(ShaderType::TessellationEvaluation) + 1> m_compiled {};
	ProgramKey                             m_lookup_key;
	LastPixel                              m_last_pixel;
	vk::PipelineCache             m_driver_cache = nullptr;
	std::filesystem::path         m_driver_cache_path;
	std::filesystem::path         m_shader_store_path;
	std::filesystem::path         m_shader_list_path;
	std::vector<ListedSource>     m_listed_sources; // Compute programs, until the warm-up is done.
	std::chrono::steady_clock::time_point m_next_driver_cache_save;
	bool                          m_driver_cache_dirty = false;
	std::atomic<uint64_t>         m_unsaved_compile_ms {0}; // Driver compiles since the last save.
	bool                          m_names_motion_target = false;
	uint64_t                      m_driver_cache_size  = 0; // Payload bytes in the file.
	std::unordered_map<GraphicsPipelineKey, Pipeline, GraphicsPipelineKeyHash> m_graphics_pipelines;
	// The entry of the last draw.
	std::pair<const GraphicsPipelineKey, Pipeline>*                            m_last_pipeline = nullptr;
	std::unordered_map<uint64_t, Pipeline>                                     m_compute_pipelines;
	// Dispatches of a few shaders take turns. The program of the last one with these registers, in a
	// slot picked by the shader's address.
	struct RecentProgram {
		uint64_t             shader_map        = 0; // ShaderMapVersion(); 0 if there was none.
		HW::CsStageRegisters registers;
		uint8_t              thread_dimensions = 0;
		ProgramEntry*        program           = nullptr; // Null until it is looked up.
	};
	std::array<RecentProgram, 2048>                                            m_recent_programs;
	[[nodiscard]] size_t RecentProgramSlot(uint64_t address) const {
		return (address >> 8u) % (g_lookup_tables ? m_recent_programs.size() : 256u);
	}
	// Entries of m_compute_pipelines by the module's id.
	std::array<std::pair<const uint64_t, Pipeline>*, 1024>                     m_recent_compute {};
	std::unordered_map<uint64_t, ShaderTessellationInputInfo>                  m_tess_layouts;
	// Records everything first created if a shader store is open, and writes the driver cache.
	ShaderStoreWriter m_store;
	// Compute shaders whose waves run as two subgroups, to find the one behind a wrong picture.
	std::set<uint64_t> m_split_waves;
	// Null unless a shader list is open.
	std::unique_ptr<ShaderStoreWriter> m_list;
	// What the list holds: module ids, graphics pipeline key hashes and tessellation layout keys.
	std::unordered_set<uint64_t> m_listed;
	// Optional worker pool for KYTY_ASYNC_SHADERS=1 (null when disabled).
	std::unique_ptr<ShaderCompilePool> m_compile_pool;
	// Builds the pipelines that the warm-up lacked; null until there is one.
	std::unique_ptr<ShaderCompilePool> m_build_pool;
	// Pipelines a worker finished that are not stored yet; null for a compute pipeline, whose module
	// is stored.
	std::mutex                              m_built_mutex;
	std::vector<const GraphicsPipelineKey*> m_built;
	std::atomic<bool>                       m_any_built {false};
	// Reads the plans of m_program_cache, so it goes first.
	std::unique_ptr<TableReadAhead> m_read_ahead;

	// Fills the state from the registers and calls program(params, input info, push data, known) for
	// each stage, which returns its module. False without all of them.
	template <bool GpuThread, typename GetStageProgram>
	bool PrepareGraphicsStages(const DrawRegisters& registers, DrawRenderState& state,
	                           LastPixel& last_pixel, GetStageProgram&& program);
	// KYTY_WORKER_READS=2: counts a draw that differs though none of the stages is outdated.
	void CheckDraw(bool same, const DrawTables::Stage* vertex, const DrawTables::Stage* pixel) const;
	template <typename InputInfo>
	const ShaderModule* FindProgram(const ShaderParams& params, InputInfo& input_info,
	                                ShaderRecompiler::IR::PushData::Window& push_data,
	                                ProgramEntry** known, const TableReadAhead::Place& place,
	                                Finder& finder, DrawTables::Stage& tables);
	// With known, *known is the entry of the same shader and static state, or null, which sets it.
	template <typename InputInfo>
	const ShaderModule* GetProgram(const ShaderParams& params, InputInfo& input_info,
	                               ShaderRecompiler::IR::PushData::Window& push_data,
	                               std::vector<std::pair<uint64_t, uint64_t>>* missing = nullptr,
	                               ProgramEntry** known = nullptr);
	ShaderModule& CompileModule(Program& program, const ProgramKey& key,
	                            ShaderRecompiler::CompileOptions       options,
	                            ShaderRecompiler::TranslateResult      translated,
	                            ShaderRecompiler::IR::PushData::Window push_data);
	// Compiles without touching the cache, so several threads may call it.
	CompiledModule CompileInputs(const ProgramKey& key, ShaderRecompiler::CompileOptions options,
	                             ShaderRecompiler::TranslateResult&&                 translated,
	                             const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	                             ShaderRecompiler::IR::PushData::Window              push_data,
	                             std::span<const uint32_t> function_code) const;
	// Compiles a listed module, on any thread; nothing if this build or host does not make the
	// same module of it.
	std::optional<RebuiltModule> RebuildModule(ModuleInputs inputs) const;
	// Adds a module to the shader list on its first use if the list lacks it.
	template <typename InputInfo>
	void ListModule(const ShaderParams& params, const InputInfo& input_info,
	                ShaderRecompiler::IR::PushData::Window push_data, const Program& program,
	                const ShaderModule& module);
	// Creates the layouts of a new pipeline and has a worker build the rest from copies of the stages.
	// key is null for a compute pipeline, else the key in m_graphics_pipelines.
	void BuildPipeline(Pipeline& pipeline, const GraphicsPipelineKey* key,
	                   const std::array<const ShaderModule*, 4>& stages);
	// Stores what the workers finished since the last call.
	void StoreBuilt();
	// Waits for the workers, too.
	void FinishBuilds();
	void InitializeDriverCache();
	// Marks the driver cache changed and, once per interval, has the store thread write it.
	void CheckpointDriverCache();
	void WriteDriverCache();
	void WriteMappedDriverCache();

	// pipelineSerialization.cpp
	void WarmUp(const std::filesystem::path& path, std::stop_token stop = {});
	bool LoadRecord(std::span<const uint8_t>& records);
	// Opens the shader list and rebuilds its modules that are not loaded. Returns the keys it added
	// to the graphics pipelines.
	std::vector<const GraphicsPipelineKey*> LoadShaderList(std::stop_token stop);
	void ListInputs(const ModuleInputs& inputs);
	void ListPipeline(const GraphicsPipelineKey& key);
	void ListLayout(uint64_t key, const ShaderTessellationInputInfo& layout);
	void StoreModule(const ProgramKey& key, const Program& program, const ShaderModule& module,
	                 const std::vector<uint32_t>& spirv);
	void NoteSplitWaves(const ShaderModule& module, std::span<const uint32_t> spirv);
	// These two also add to the shader list.
	void StorePipeline(const GraphicsPipelineKey& key);
	void StoreLayout(uint64_t key, const ShaderTessellationInputInfo& layout);
	// Compiles one module for the listed variants of a compute program that differ only in what a
	// module can serve together.
	void MergeListedModules(std::stop_token stop);
	// Forgets the compute modules that another one of their program serves, so that they need no
	// pipeline. They stay in the shader store and the shader list.
	void DropServedModules();
	// Every module by id, with id 0 naming an absent stage.
	[[nodiscard]] ModuleMap MapModules() const;
	// False when a stage id of the key is not in `modules`.
	bool CreateGraphicsPipeline(Pipeline& pipeline, const GraphicsPipelineKey& key,
	                            const ModuleMap& modules);
};

// The shader store of the running title; empty unless --shader-cache is on in a Release build
// without debug dumps, which change the SPIR-V.
std::filesystem::path ShaderStorePath();
// Shader list format, part of the file name so that a new format leaves old lists alone. Bump it
// whenever a listed struct changes layout or meaning: ModuleInputs and the input infos, push-data
// window and ResourceSpecialization in it, GraphicsPipelineKey, or the reflected
// ShaderTessellationInputInfo. Changes to the recompiler alone do not need it.
constexpr uint32_t kShaderListVersion = 1;
// The shader list of the running title; empty unless --shader-list is on.
std::filesystem::path ShaderListPath();
// Host capabilities that change the emitted SPIR-V.
ShaderRecompiler::Spirv::Profile SpirvProfile(const GraphicContext& graphics);

// Stages are indexed like GraphicsPipelineKey::stage_ids.
// Creates everything but the pipeline itself, for the stages that are not null.
void CreatePipelineLayouts(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                           std::span<const ShaderModule* const> stages);
// Build and publish the pipeline once its layouts exist. Any thread may call these.
void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const GraphicsPipelineKey&                 key,
                            const std::array<const ShaderModule*, 4>& stages,
                            vk::PipelineCache                          driver_cache);
void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const ShaderModule& module, vk::PipelineCache driver_cache);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_
