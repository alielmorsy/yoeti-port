#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include "common/assert.h"
#include "common/compileLimit.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/guestPause.h"
#include "common/logging/log.h"
#include "common/mappedOutput.h"
#include "common/parallelFor.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/pipeline/blendMapping.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/presentation/systemOverlay.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/Tessellation.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/shaderCompiler.h"
#include "kernel/memory.h"
#include "loader/systemContent.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <future>
#include <limits>
#include <mutex>
#include <ranges>
#include <span>
#include <string_view>
#include <spirv-tools/libspirv.hpp>
#include <thread>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

// Each save writes the whole cache, gigabytes after a while. It is saved at the end as well, so a crash
// costs the driver's compiles of this time at most; the shaders themselves are stored at once.
constexpr auto DriverCacheSaveInterval = std::chrono::minutes {10};

// KYTY_MAPPED_CACHE=0 saves the driver's cache through a buffer, as before.
bool MapsDriverCache() {
	static const bool maps = [] {
		const char* env = std::getenv("KYTY_MAPPED_CACHE");
		return env == nullptr || std::strcmp(env, "0") != 0;
	}();
	return maps;
}

// Cached once at first use (never per-draw).
// KYTY_ASYNC_SHADERS=1 enables the compile thread pool (and implies progress reporting).
// KYTY_SHADER_PROGRESS=1 enables only the throttled progress counter (keeps inline compile).
bool AsyncShadersEnabled() noexcept {
	static const bool enabled = []() {
		const char* env = std::getenv("KYTY_ASYNC_SHADERS");
		return env != nullptr && std::strcmp(env, "1") == 0;
	}();
	return enabled;
}

bool ShaderProgressEnabled() noexcept {
	static const bool enabled = []() {
		if (AsyncShadersEnabled()) {
			return true;
		}
		const char* env = std::getenv("KYTY_SHADER_PROGRESS");
		return env != nullptr && std::strcmp(env, "1") == 0;
	}();
	return enabled;
}

// Temporary, for measuring: 1 reads tables ahead on a helper thread, 2 also checks what it finds.
int ReadAheadMode() noexcept {
	const char* env = std::getenv("KYTY_READ_AHEAD");
	return env != nullptr ? std::atoi(env) : 0;
}

uint32_t AsyncShaderPoolSize() noexcept {
	const uint32_t hw = std::thread::hardware_concurrency();
	const uint32_t default_threads = hw > 2u ? hw - 1u : 2u;
	if (const char* env = std::getenv("KYTY_SHADER_THREADS"); env != nullptr && env[0] != '\0') {
		const long parsed = std::strtol(env, nullptr, 10);
		if (parsed > 0) {
			return static_cast<uint32_t>(parsed);
		}
	}
	return default_threads;
}

// Running counter only: PS5 shaders are compiled on-demand, so total count is unknown.
struct ShaderProgress {
	std::atomic<uint64_t> compiled {0};
	std::atomic<uint32_t> in_flight {0};
	std::atomic<uint32_t> queued {0};
	std::atomic<uint32_t> last_ms {0};
	std::atomic<int64_t>  last_log_ms {0};
};

ShaderProgress& GetShaderProgress() noexcept {
	static ShaderProgress progress;
	return progress;
}

void MaybeEmitShaderProgress(uint64_t compiled_now, bool force = false) {
	if (!ShaderProgressEnabled()) {
		return;
	}
	auto&      progress = GetShaderProgress();
	const auto now_ms   = std::chrono::duration_cast<std::chrono::milliseconds>(
	                        std::chrono::steady_clock::now().time_since_epoch())
	                        .count();
	const auto prev_ms = progress.last_log_ms.load(std::memory_order_relaxed);
	const bool by_time = (now_ms - prev_ms) >= 250;
	const bool by_cnt  = (compiled_now & 15u) == 0u;
	if (!force && !by_time && !by_cnt) {
		return;
	}
	progress.last_log_ms.store(now_ms, std::memory_order_relaxed);
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shaders: {} compiled, {} in-flight, {} queued (last {}ms)\n",
	    compiled_now,
	    progress.in_flight.load(std::memory_order_relaxed),
	    progress.queued.load(std::memory_order_relaxed),
	    progress.last_ms.load(std::memory_order_relaxed)));
}

uint8_t RemapSourceAlphaFactor(uint8_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Alpha);
		case Prospero::BlendFactor::kOneMinusSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
		default: return factor;
	}
}

vk::PolygonMode ResolvePolygonMode(const HW::ModeControl& mode, bool cull_front, bool cull_back) {
	// PA_SU_SC_MODE_CNTL.POLY_MODE disables both per-face modes when it is zero.
	if (mode.poly_mode == 0) {
		return vk::PolygonMode::eFill;
	}
	EXIT_NOT_IMPLEMENTED(mode.poly_mode != 1);
	if (cull_front && cull_back) {
		return vk::PolygonMode::eFill;
	}
	if (!cull_front && !cull_back && mode.polymode_front_ptype != mode.polymode_back_ptype) {
		EXIT("Pipeline: different polygon modes for two visible faces are unsupported\n");
	}
	// Vulkan has one polygon mode. A culled face does not constrain that mode.
	const auto polygon_mode = cull_front ? mode.polymode_back_ptype : mode.polymode_front_ptype;
	switch (polygon_mode) {
		case 0: return vk::PolygonMode::ePoint;
		case 1: return vk::PolygonMode::eLine;
		case 2: return vk::PolygonMode::eFill;
		default: EXIT("Pipeline: invalid polygon mode %u\n", polygon_mode);
	}
}

std::string DriverCacheSignature(const vk::PhysicalDeviceProperties& properties) {
	constexpr char hex[] = "0123456789abcdef";
	std::string    uuid(VK_UUID_SIZE * 2, '0');
	for (size_t i = 0; i < VK_UUID_SIZE; i++) {
		uuid[i * 2]     = hex[properties.pipelineCacheUUID[i] >> 4u];
		uuid[i * 2 + 1] = hex[properties.pipelineCacheUUID[i] & 0xfu];
	}
	// Driver cache entries already distinguish shader code and pipeline state across builds.
	return fmt::format("KytyPC2:{:08x}:{:08x}:{:08x}:{}\n",
	                   properties.vendorID, properties.deviceID, properties.driverVersion, uuid);
}

std::string PipelineCacheTitleId() {
	std::string title_id;
	if ((!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id.empty()) &&
	    (!Loader::SystemContentParamSfoGetString("CONTENT_ID", &title_id) || title_id.empty())) {
		return {};
	}
	if (!std::ranges::all_of(title_id, [](unsigned char c) {
		    return std::isalnum(c) != 0 || c == '-' || c == '_';
	    })) {
		return {};
	}
	return title_id;
}

template <typename... Args>
void PipelineCacheLog(fmt::format_string<Args...> format, Args&&... args) {
	auto message = fmt::format(format, std::forward<Args>(args)...);
	message += '\n';
	Log::WriteToConsoleAndLog(message);
}

bool ReadShaderGuestMemory(void*, uint64_t address, std::span<uint32_t> values) {
	// Scalar and unformatted buffer dependencies use the same backing as native raw loads.
	// Image synchronization belongs to formatted buffer bindings, not these reads.
	PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::ReadbackSrt);
	PerfDiag::g_reader = {ShaderRecompiler::IR::LastWalkedShader(), 0};
	if (values.empty()) {
		return false;
	}
	if (g_plain_table_reads != 0 && GuestGpu::IsGpuThread() &&
	    !Libs::LibKernel::Memory::MayNeedGpuReadback(address, values.size_bytes())) [[likely]] {
		if (g_plain_table_reads != 2) [[likely]] {
			return Libs::LibKernel::Memory::TryReadBacking(address, values.data(), values.size_bytes());
		}
		auto& stats = PerfDiag::GetStats();
		stats.plain_reads.fetch_add(1, std::memory_order_relaxed);
		if (Libs::LibKernel::Memory::NeedsGpuReadback(address, values.size_bytes())) {
			stats.plain_reads_wrong.fetch_add(1, std::memory_order_relaxed);
		}
	}
	if (Libs::LibKernel::Memory::NeedsGpuReadback(address, values.size_bytes()) &&
	    ShaderRecompiler::IR::MissSrtRead(address, values.size_bytes())) {
		std::ranges::fill(values, 0u);
		return true;
	}
	return Libs::LibKernel::Memory::TryReadBufferBacking(address, values.data(), values.size_bytes());
}

// The host itself reads the flattened words that hold global memory and TLAS addresses.
void ReadHostSrtWords(const ShaderRecompiler::IR::CompiledShaderInfo& program,
                      ShaderRecompiler::IR::ResourceSnapshot&         resources) {
	auto& words = resources.gpu_srt_words;
	if (words.empty()) {
		return;
	}
	const auto read = [&](const std::array<uint32_t, 2>& slots) {
		for (const auto slot: slots) {
			const auto word = std::ranges::find(words, slot, &std::pair<uint32_t, uint64_t>::first);
			if (word == words.end()) {
				continue;
			}
			PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::SrtWalkerFault);
			EXIT_IF(!Libs::LibKernel::Memory::TryReadBufferBacking(
			    word->second, &resources.flattened_srt[slot], sizeof(uint32_t)));
			words.erase(word);
		}
	};
	std::ranges::for_each(program.info.address_bases, read);
	if (program.bindings.ray_query_dword != ShaderRecompiler::IR::PushData::NoStart) {
		read(program.info.ray_query_tlas);
	}
}

void DumpShader(std::span<const uint32_t> words, const std::string& name) {
	if (!Config::GraphicsDebugDumpEnabled()) {
		return;
	}
	const auto path = Config::GetShaderLogFolder() / name;
	Common::File::CreateDirectories(path.parent_path());
	Common::File file(path);
	if (file.IsInvalid()) {
		const auto path_text = Common::PathToString(path);
		LOGF_COLOR(Log::Color::BrightRed, "Can't create file: %s\n", path_text.c_str());
		return;
	}
	file.Write(words.data(), words.size_bytes());
}

void ValidateShaderSpirv(const char* stage, uint64_t shader_hash,
                         const std::vector<uint32_t>& spirv, bool maintenance8_enabled) {
	if (!Config::ShaderValidationEnabled()) {
		return;
	}
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*,
	                                     const spv_position_t& position, const char* message) {
		messages += fmt::format("{}: {} ({}) {}\n", static_cast<int>(position.line),
		                        static_cast<int>(position.column), static_cast<int>(position.index),
		                        message);
	});
	spvtools::ValidatorOptions validator_options;
	validator_options.SetAllowOffsetTextureOperand(maintenance8_enabled);
	if (tools.Validate(spirv.data(), spirv.size(), validator_options)) {
		return;
	}
	spvtools::SpirvTools disassembler(SPV_ENV_VULKAN_1_2);
	std::string          text;
	disassembler.Disassemble(spirv, &text,
	                         static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_NO_HEADER) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COMMENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_INDENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COLOR));
	LOGF("%s\n", text.c_str());
	EXIT("ShaderRecompiler %s SPIR-V validation failed hash=0x%016" PRIx64 ":\n%s", stage,
	     shader_hash, messages.c_str());
}

// The compile options that follow from a stage's input info. The translation needs the profile as
// well as the emitter.
template <typename InputInfo>
ShaderRecompiler::CompileOptions StageOptions(const InputInfo&                        input_info,
                                              const ShaderRecompiler::Spirv::Profile& profile) {
	ShaderRecompiler::CompileOptions options {.wave_size = input_info.wave_size, .profile = &profile};
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		options.stage             = input_info.logical_stage;
		options.input_info.vertex = &input_info;
		options.user_data_base    = 8;
		if (options.stage == ShaderType::Mesh ||
		    options.stage == ShaderType::TessellationControl) {
			options.user_data_base = 0;
		}
		if (options.stage == ShaderType::Mesh) {
			options.wave_size = input_info.mesh.wave_size;
		}
	} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
		options.stage            = ShaderType::Pixel;
		options.input_info.pixel = &input_info;
	} else {
		static_assert(std::is_same_v<InputInfo, ShaderComputeInputInfo>);
		options.stage              = ShaderType::Compute;
		options.input_info.compute = &input_info;
	}
	return options;
}

uint32_t ComputeSubgroupSize(const GraphicContext& graphics) {
	return graphics.SupportsComputeWave64() ? 64u : 32u;
}

bool ComputeLdsInStorage(const GraphicContext& graphics, const ShaderComputeInputInfo& info) {
	return info.lds_size_dwords * 4u >
	       graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize;
}

bool HostFitsMesh(const GraphicContext& graphics, const ShaderMeshInputInfo& mesh) {
	const auto& limits = graphics.mesh_shader_properties;
	const auto  logical_threads =
	    mesh.threads_num[0] * mesh.threads_num[1] * mesh.threads_num[2];
	const auto host_threads = ((logical_threads + mesh.wave_size - 1u) / mesh.wave_size) *
	                          std::min(mesh.host_subgroup_size, mesh.wave_size);
	return host_threads <= limits.maxMeshWorkGroupInvocations &&
	       host_threads <= limits.maxMeshWorkGroupSize[0] &&
	       mesh.max_vertices <= limits.maxMeshOutputVertices &&
	       mesh.max_primitives <= limits.maxMeshOutputPrimitives &&
	       mesh.lds_size_dwords * sizeof(uint32_t) <= limits.maxMeshSharedMemorySize;
}

// A task shader launches each record's groups and passes its draw parameters in a payload beside
// the LDS, the allocation pair and the Layer array.
bool HostFitsMeshTask(const GraphicContext& graphics, const ShaderMeshInputInfo& mesh) {
	return (mesh.lds_size_dwords + 2u + mesh.max_vertices +
	        ShaderRecompiler::IR::PushData::MeshTaskPayloadDwordCount) * sizeof(uint32_t) <=
	       graphics.mesh_shader_properties.maxMeshPayloadAndSharedMemorySize;
}

std::array<uint32_t, 3> ResourceCounts(const ShaderRecompiler::IR::ResourcePlan& plan) {
	return {static_cast<uint32_t>(plan.info.buffers.size()),
	        static_cast<uint32_t>(plan.info.images.size()),
	        static_cast<uint32_t>(plan.info.samplers.size())};
}

// Set in the image count of a listed module that binds an image as either dimension. Builds that do
// not know those take it for changed resources and skip the module, which they could not compile.
constexpr uint32_t ListedEitherDimension = 1u << 31u;

bool BindsEitherDimension(const ShaderRecompiler::IR::ResourceSpecialization& specialization) {
	return std::ranges::any_of(specialization.images, [](const auto& image) {
		return image.indirect_search_iterations ==
		       ShaderRecompiler::IR::ImageResource::EitherDimension;
	});
}

} // namespace

class ShaderCompilePool {
public:
	explicit ShaderCompilePool(uint32_t thread_count)
	    : m_max_optional(std::max(thread_count, 2u) - 1u) {
		m_workers.reserve(thread_count);
		for (uint32_t i = 0; i < thread_count; ++i) {
			m_workers.emplace_back([this](std::stop_token stop) {
				while (true) {
					Job job;
					{
						std::unique_lock lock(m_mutex);
						while (!TakeJob(job)) {
							if (!m_jobs.empty()) {
								// Memory can become free without a call, so look again soon.
								m_cv.wait_for(lock, std::chrono::milliseconds {100});
							} else if (!m_cv.wait(lock, stop, [this] { return !m_jobs.empty(); })) {
								return;
							}
						}
					}
					GetShaderProgress().queued.fetch_sub(1, std::memory_order_relaxed);
					GetShaderProgress().in_flight.fetch_add(1, std::memory_order_relaxed);
					job.run();
					GetShaderProgress().in_flight.fetch_sub(1, std::memory_order_relaxed);
					if (job.words != 0) {
						{
							std::scoped_lock lock(m_mutex);
							m_limit.Finish(job.words);
							m_optional -= job.optional != nullptr ? 1u : 0u;
						}
						m_cv.notify_all();
					}
				}
			});
		}
	}

	~ShaderCompilePool() {
		for (auto& worker: m_workers) {
			worker.request_stop();
		}
		m_cv.notify_all();
		m_workers.clear();
	}

	// words: the SPIR-V words of a driver compile, for CompileLimit; 0 for any other job.
	// optional: names a job that nobody waits for until Await is called with it. It goes behind the
	// others.
	template <typename Fn>
	auto Submit(Fn&& fn, uint64_t words = 0, const void* optional = nullptr)
	    -> std::future<std::invoke_result_t<Fn>> {
		using ReturnT = std::invoke_result_t<Fn>;
		auto promise  = std::make_shared<std::promise<ReturnT>>();
		auto future   = promise->get_future();
		{
			std::scoped_lock lock(m_mutex);
			auto& job = m_jobs.emplace_back();
			job.run   = [promise = std::move(promise), fn = std::forward<Fn>(fn)]() mutable {
				promise->set_value(fn());
			};
			job.words    = words;
			job.optional = optional;
			job.since    = std::chrono::steady_clock::now();
		}
		GetShaderProgress().queued.fetch_add(1, std::memory_order_relaxed);
		m_cv.notify_one();
		return future;
	}

	void Await(const void* optional) {
		std::scoped_lock lock(m_mutex);
		if (const auto job = std::ranges::find(m_jobs, optional, &Job::optional); job != m_jobs.end()) {
			job->optional = nullptr;
		}
	}

	[[nodiscard]] uint32_t ThreadCount() const noexcept {
		return static_cast<uint32_t>(m_workers.size());
	}

private:
	struct Job {
		Common::UniqueFunction<void>          run;
		uint64_t                              words    = 0;
		const void*                           optional = nullptr;
		std::chrono::steady_clock::time_point since;
	};

	// Takes the oldest job that may start now, of those that are waited for if there is one. With
	// m_mutex held.
	bool TakeJob(Job& job) {
		const auto oldest = [this](bool optional) {
			return std::ranges::find_if(m_jobs, [this, optional](const Job& waiting) {
				return (waiting.optional != nullptr) == optional && m_limit.TryStart(waiting.words);
			});
		};
		auto next = oldest(false);
		if (next == m_jobs.end() && m_optional < m_max_optional) {
			next = oldest(true);
		}
		if (next == m_jobs.end()) {
			return false;
		}
		job = std::move(*next);
		m_optional += job.optional != nullptr ? 1u : 0u;
		m_jobs.erase(next);
		constexpr uint64_t                  LargeWords = 300'000;
		const std::chrono::duration<double> waited     = std::chrono::steady_clock::now() - job.since;
		if (job.words != 0 && (waited.count() >= 1.0 || job.words >= LargeWords)) {
			PipelineCacheLog("Driver compile of {} words starts after {:.1f} s, {:.1f} GB of commit "
			                 "free, {} waiting",
			                 job.words, waited.count(),
			                 static_cast<double>(Common::FreeCommitBytes()) / (1u << 30u),
			                 m_jobs.size());
		}
		return true;
	}

	// KYTY_COMPILE_LIMIT=0 starts every compile at once, as before.
	static bool LimitsCompiles() {
		const char* env = std::getenv("KYTY_COMPILE_LIMIT");
		return env == nullptr || std::strcmp(env, "0") != 0;
	}

	std::mutex                  m_mutex;
	std::condition_variable_any m_cv;
	std::deque<Job>             m_jobs;
	// Running jobs that nobody waited for, and how many may: a thread stays free for the others.
	uint32_t                    m_optional = 0;
	const uint32_t              m_max_optional;
	Common::CompileLimit        m_limit {LimitsCompiles()};
	std::vector<std::jthread>   m_workers;
};

ShaderRecompiler::Spirv::Profile SpirvProfile(const GraphicContext& graphics) {
	// AMD GPUs (vendor 0x1002) run NMin/NMax as v_min/v_max, which give the guest's NaN and
	// signed-zero results; GLSL.std.450 alone does not order -0 below +0. NVIDIA (0x10de) does the
	// same in hardware, and flushes f32 denormals by default (--host-float-only tests both).
	const auto vendor = graphics.physical_device_properties.vendorID;
	return {.maintenance8           = graphics.maintenance8_enabled,
	        .native_float_min_max   = vendor == 0x1002u || vendor == 0x10deu,
	        .device_clock_period_ps = graphics.device_clock_period_ps,
	        .robust_buffer_access   = graphics.robust_buffer_access_enabled,
	        .r8_srgb_views          = graphics.r8_srgb_views,
	        .r8g8_srgb_views        = graphics.r8g8_srgb_views,
	        .relaxed_float          = Config::RelaxedShaderFloatEnabled(),
	        .flushes_f32_denorms    = vendor == 0x10deu,
	        .native_f16             = graphics.native_f16_enabled,
	        .ray_query              = graphics.ray_query_enabled,
	        .vulkan_memory_model    = graphics.vulkan_memory_model_enabled};
}

std::filesystem::path ShaderStorePath() {
	if (KYTY_BUILD != KYTY_BUILD_RELEASE || !Config::ShaderCacheEnabled() ||
	    Config::GraphicsDebugDumpEnabled()) {
		return {};
	}
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return {};
	}
	return std::filesystem::path("_PipelineCache") /
	       (title_id + (ShaderRecompiler::Spirv::SplitsWaves() ? "" : ".wave64") +
	        (ShaderRecompiler::Spirv::AllowsNativeF16() ? "" : ".f32") +
	        (Config::NativeRtEnabled() ? ".rt" : "") + ".shaders");
}

std::filesystem::path ShaderListPath() {
	if (!Config::ShaderListEnabled()) {
		return {};
	}
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return {};
	}
	return std::filesystem::path("_PipelineCache") /
	       fmt::format("{}.v{}.shaderlist", title_id, kShaderListVersion);
}

bool GraphicsPipelineKey::operator==(const GraphicsPipelineKey& other) const {
	return std::memcmp(this, &other, sizeof(*this)) == 0;
}

void GraphicsPipelineKey::NameMotionTarget() {
	constexpr std::array GBuffer {vk::Format::eR8G8B8A8Unorm, vk::Format::eR32Uint,
	                              vk::Format::eR16G16Unorm, vk::Format::eR8G8B8A8Unorm,
	                              vk::Format::eR8G8Unorm, vk::Format::eUndefined};
	auto& formats = rendering.color_formats;
	if (!std::ranges::equal(std::span(formats).first(GBuffer.size()), GBuffer) ||
	    formats[7] != vk::Format::eUndefined) {
		return;
	}
	formats[5]                  = vk::Format::eR16G16Sfloat;
	static_params.color_mask[5] = 7u; // As where it is bound.
	rendering.color_count       = std::max(rendering.color_count, 6u);
}

std::size_t PipelineCache::GraphicsPipelineKeyHash::operator()(const GraphicsPipelineKey& key) const {
	return XXH3_64bits(&key, sizeof(key));
}

std::span<const uint32_t> PipelineCache::Program::FunctionCode() const {
	return call_source
	    ? std::span<const uint32_t>(call_source->linked->code).subspan(call_source->code.size())
	    : std::span<const uint32_t>{};
}

bool PipelineCache::Program::RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime) {
	const auto revision = call_source->revision;
	ShaderRecompiler::RefreshShaderSource(*call_source, runtime);
	resource_plan.source_reads = call_source->reads;
	return revision != call_source->revision;
}

// Whether the module's push data can start where the window has room for it.
static bool FitsPushData(const ShaderModule&                    module,
                         ShaderRecompiler::IR::PushData::Window push_data) {
	const auto& layout = module.info.bindings;
	return layout.push_data_start_dword ==
	       push_data.StartFor(layout.ShaderDataDwords(), module.info.stage);
}

template <bool HasCalls>
const ShaderModule* PipelineCache::Program::FindKnownModule(
    ShaderRecompiler::IR::PushData::Window              push_data,
    const ShaderRecompiler::IR::ResourceSpecialization& wanted, uint64_t hash,
    ShaderRecompiler::IR::ResourceSnapshot& snapshot, size_t& last,
    std::vector<uint32_t>& inputs) const {
	const auto matches = [&](const ShaderModule& candidate) {
		return candidate.specialization_hash == hash && FitsPushData(candidate, push_data) &&
		       (!HasCalls || std::ranges::equal(candidate.function_code, FunctionCode()));
	};
	if (last < modules.size() && matches(modules[last])) [[likely]] {
		return &modules[last];
	}
	if (!HasCalls && SharesModules()) {
		inputs.clear();
		for (const auto& known: served) {
			if (known.modules != modules.size() || known.push_data != push_data ||
			    known.wanted != hash) {
				continue;
			}
			if (inputs.empty()) {
				ShaderRecompiler::IR::ServingInputs(resource_plan, snapshot, inputs);
			}
			if (known.inputs == inputs) {
				const auto& module = modules[known.module];
				ShaderRecompiler::IR::FitSnapshot(resource_plan, module.specialization, wanted, snapshot);
				return &module;
			}
		}
	}
	const auto own = std::ranges::find_if(modules, matches);
	if (own == modules.end()) {
		return nullptr;
	}
	last = static_cast<size_t>(own - modules.begin());
	return &*own;
}

template <bool HasCalls>
const ShaderModule* PipelineCache::Program::FindModule(
    const ShaderRecompiler::IR::SrtRuntime& runtime,
    ShaderRecompiler::IR::PushData::Window push_data, std::shared_mutex& readers,
    std::optional<uint64_t> known_hash) {
	EXIT_IF(!known_hash && !ShaderRecompiler::IR::MaterializeResources(resource_plan, runtime, resources,
	                                                    specialization));
	const auto hash =
	    known_hash ? *known_hash : ShaderRecompiler::IR::HashSpecialization(specialization);
	if (const auto* known = FindKnownModule<HasCalls>(push_data, specialization, hash, resources,
	                                                  last_module, serving_inputs)) [[likely]] {
		return known;
	}
	if (HasCalls || !SharesModules()) return nullptr;
	const auto serves = [&](const ShaderModule& candidate) {
		return FitsPushData(candidate, push_data) &&
		       ShaderRecompiler::IR::ServesSpecialization(resource_plan, candidate.specialization,
		                                                  specialization, &resources);
	};
	auto best = modules.end();
	if (resource_plan.stage != ShaderType::Compute) {
		// Each module costs a pipeline per state. The oldest one that serves stays the same when
		// modules are added, so its pipelines exist already.
		best = std::ranges::find_if(modules, serves);
	} else {
		for (auto candidate = modules.begin(); candidate != modules.end(); ++candidate) {
			// The smallest table binds the fewest unused descriptors; the oldest module wins a tie.
			if ((best == modules.end() ||
			     candidate->specialization.buffers.size() < best->specialization.buffers.size()) &&
			    serves(*candidate)) {
				best = candidate;
			}
		}
	}
	if (best == modules.end()) return nullptr;
	ShaderRecompiler::IR::ServingInputs(resource_plan, resources, serving_inputs);
	{
		const std::scoped_lock lock {readers};
		if (served.size() < MaxServed) served.emplace_back();
		served[next_served] = {hash, serving_inputs, push_data, modules.size(),
		                       static_cast<size_t>(best - modules.begin())};
	}
	next_served = (next_served + 1) % MaxServed;
	ShaderRecompiler::IR::FitSnapshot(resource_plan, best->specialization, specialization, resources);
	return &*best;
}

bool PipelineCache::Program::SharesModules() const {
	// Where the push data of a later vertex stage starts depends on the size of an earlier one's.
	const auto stage = resource_plan.stage;
	return call_source == nullptr &&
	       (stage == ShaderType::Compute || stage == ShaderType::Pixel || stage == ShaderType::Vertex);
}

void PipelineCache::Program::GeneralizeSpecialization(bool stand_ins) {
	if (!SharesModules() || (modules.empty() && !stand_ins)) return;
	const auto wanted = specialization;
	std::vector<const ShaderRecompiler::IR::ResourceSpecialization*> known;
	for (const auto& module: modules) known.push_back(&module.specialization);
	ShaderRecompiler::IR::MergeSpecializations(resource_plan, known, &resources, specialization, stand_ins);
	ShaderRecompiler::IR::FitSnapshot(resource_plan, specialization, wanted, resources);
}

PipelineCache::CompiledModule PipelineCache::CompileInputs(
    const ProgramKey& key, ShaderRecompiler::CompileOptions options,
    ShaderRecompiler::TranslateResult&&                 translated,
    const ShaderRecompiler::IR::ResourceSpecialization& specialization,
    ShaderRecompiler::IR::PushData::Window              push_data,
    std::span<const uint32_t>                           function_code) const {
	const auto  t0         = std::chrono::steady_clock::now();
	const auto* stage_name = ShaderRecompiler::StageName(key.stage);
	auto result = ShaderRecompiler::CompileProgram(std::move(translated), options, specialization,
	                                               push_data);
	CompiledModule compiled;
	auto&          module = compiled.module;
	module.info           = std::move(result.program).TakeCompiledInfo();
	module.specialization = specialization;
	module.specialization_hash = ShaderRecompiler::IR::HashSpecialization(specialization);
	module.function_code.assign(function_code.begin(), function_code.end());

	// The same inputs give the same module id across runs.
	ShaderRecompiler::IR::Writer inputs;
	ShaderRecompiler::IR::IoAll(inputs, key.stage, key.hash, key.user_data_count, key.static_state,
	                            module.info.bindings.push_data_start_dword, specialization);
	inputs.Raw(function_code.data(), function_code.size_bytes()); // Last, so it needs no size.
	module.id = XXH3_64bits(inputs.bytes.data(), inputs.bytes.size());

	DumpShader(result.spirv, fmt::format("{}_{:016x}_{:016x}.spv", stage_name, key.hash, module.id));
	ValidateShaderSpirv(stage_name, key.hash, result.spirv, options.profile->maintenance8);
	module.module      = CompileSPV(result.spirv, m_graphics.device);
	module.spirv_words = result.spirv.size();
	// The inputs of these come from the stage's static key.
	if (key.stage == ShaderType::Pixel &&
	    options.input_info.pixel->parameter_mode == ShaderPixelParameterMode::Rectangle) {
		module.rect_parameters = RectListParameters(*options.input_info.pixel, module.info);
	} else if (key.stage == ShaderType::Mesh) {
		module.mesh_task = options.input_info.vertex->indirect_draw;
	}
	compiled.spirv      = std::move(result.spirv);
	compiled.compile_ms = static_cast<uint32_t>(
	    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
	        .count());
	return compiled;
}

ShaderModule& PipelineCache::CompileModule(Program& program, const ProgramKey& key,
                                           ShaderRecompiler::CompileOptions       options,
                                           ShaderRecompiler::TranslateResult      translated,
                                           ShaderRecompiler::IR::PushData::Window push_data) {
	Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::ShadersCompiled,
	                                         Common::DebugCounters::Counter::ShaderCompileNs,
	                                         Common::DebugCounters::Peak::ShaderCompileNs);
	auto run_compile = [&] {
		return CompileInputs(key, options, std::move(translated), program.specialization, push_data,
		                     program.FunctionCode());
	};

	CompiledModule compiled;
	const auto     compile =
	    Common::GuestPause::BeginCompile(0, key.stage != ShaderType::Compute);
	BeginLiveShaderCompile(key.hash);
	if (m_compile_pool != nullptr) {
		// SAFE mode: compile runs on the worker pool while the GPU thread waits for this module
		// so no geometry is dropped and push_data/cache mutation stay single-threaded.
		compiled = m_compile_pool->Submit(std::move(run_compile)).get();
	} else {
		if (ShaderProgressEnabled()) {
			GetShaderProgress().in_flight.fetch_add(1, std::memory_order_relaxed);
		}
		compiled = run_compile();
		if (ShaderProgressEnabled()) {
			GetShaderProgress().in_flight.fetch_sub(1, std::memory_order_relaxed);
		}
	}
	Common::GuestPause::NoteCompile(
	    fmt::format("{} {:016x} variant {} translated", ShaderRecompiler::StageName(key.stage), key.hash,
	                program.modules.size() + 1u),
	    compiled.compile_ms);
	Common::GuestPause::EndCompile(compile);
	EndLiveShaderCompile(compiled.compile_ms, true);

	auto& module = [&]() -> ShaderModule& {
		const std::scoped_lock lock {m_readers};
		return program.modules.emplace_back(std::move(compiled.module));
	}();
	m_compiled[static_cast<size_t>(key.stage)]++;
	if (ShaderProgressEnabled()) {
		auto& progress = GetShaderProgress();
		progress.last_ms.store(compiled.compile_ms, std::memory_order_relaxed);
		const auto total = progress.compiled.fetch_add(1, std::memory_order_relaxed) + 1;
		MaybeEmitShaderProgress(total);
	} else {
		// Guest geometry shaders are compiled through the host mesh stage.
		std::printf("Shaders: VS %u | PS %u | CS %u | GS %u | LS %u | HS %u | TES %u\n",
		            m_compiled[static_cast<size_t>(ShaderType::Vertex)],
		            m_compiled[static_cast<size_t>(ShaderType::Pixel)],
		            m_compiled[static_cast<size_t>(ShaderType::Compute)],
		            m_compiled[static_cast<size_t>(ShaderType::Mesh)],
		            m_compiled[static_cast<size_t>(ShaderType::Local)],
		            m_compiled[static_cast<size_t>(ShaderType::TessellationControl)],
		            m_compiled[static_cast<size_t>(ShaderType::TessellationEvaluation)]);
	}
	// Programs with GPU-selected calls depend on their callees' current code.
	if (program.call_source == nullptr) {
		StoreModule(key, program, module, compiled.spirv);
	}
	return module;
}

std::optional<PipelineCache::RebuiltModule> PipelineCache::RebuildModule(ModuleInputs inputs) const {
	using ShaderRecompiler::IR::PushData;
	// Compilation reads only the count of user data.
	constexpr decltype(ShaderParams::user_data) user_data {};
	auto&                                       mesh = inputs.vertex.mesh;
	if (inputs.code.empty() || inputs.user_data_count > user_data.size() ||
	    inputs.push_data.begin > inputs.push_data.end ||
	    inputs.push_data.end > PushData::DwordCount || inputs.vertex.resources_num < 0 ||
	    inputs.vertex.resources_num > ShaderVertexInputInfo::RES_MAX ||
	    inputs.pixel.input_num > std::size(inputs.pixel.interpolator_settings)) {
		return {};
	}
	RebuiltModule rebuilt;
	auto&         key = rebuilt.key;
	key.stage           = inputs.stage;
	key.hash            = inputs.hash;
	key.user_data_count = inputs.user_data_count;
	ShaderRecompiler::CompileOptions options;
	switch (inputs.stage) {
		case ShaderType::Pixel:
			options = StageOptions(inputs.pixel, m_profile);
			BuildStageStaticKey(inputs.pixel, key.static_state);
			break;
		case ShaderType::Compute:
			if (inputs.compute.host_subgroup_size != ComputeSubgroupSize(m_graphics)) {
				return {};
			}
			// The only host-dependent input outside the static key.
			inputs.compute.lds_storage = ComputeLdsInStorage(m_graphics, inputs.compute);
			options                    = StageOptions(inputs.compute, m_profile);
			BuildStageStaticKey(inputs.compute, key.static_state);
			break;
		case ShaderType::Mesh:
			if (!m_graphics.mesh_shader_enabled || mesh.wave_size == 0 ||
			    mesh.host_subgroup_size != m_graphics.subgroup_size ||
			    !HostFitsMesh(m_graphics, mesh) ||
			    (inputs.vertex.indirect_draw && !HostFitsMeshTask(m_graphics, mesh))) {
				return {};
			}
			[[fallthrough]];
		case ShaderType::Vertex:
		case ShaderType::Local:
		case ShaderType::TessellationControl:
		case ShaderType::TessellationEvaluation:
			if (inputs.vertex.logical_stage != inputs.stage) {
				return {};
			}
			options = StageOptions(inputs.vertex, m_profile);
			BuildStageStaticKey(inputs.vertex, key.static_state);
			break;
		default: return {};
	}
	options.shader_hash     = inputs.hash;
	options.user_data       = std::span(user_data).first(inputs.user_data_count);
	options.back_code       = inputs.back_code;
	options.dump_ir         = Config::GetShaderLogDirection() != Config::LogDirection::Silent;
	options.emit_debug_info = Config::GraphicsDebugDumpEnabled();
	bool       compiled     = false;
	// A record that does not fit its program fails one of the checks on the way.
	const auto failed = Common::FailedCheck([&] {
		const auto source = ShaderRecompiler::PrepareShaderSource(inputs.code, options);
		if (source.unsupported_call_pc != UINT32_MAX || !source.calls.empty()) {
			return;
		}
		auto translated       = ShaderRecompiler::TranslateProgram(source.decoded, options);
		rebuilt.resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
		if (BindsEitherDimension(inputs.specialization)) {
			inputs.resource_counts[1] &= ~ListedEitherDimension;
		}
		// The specialization fits only the resources it was made for.
		if (!rebuilt.resource_plan.resource_tracking_complete ||
		    ResourceCounts(rebuilt.resource_plan) != inputs.resource_counts) {
			PipelineCacheLog("Shader list: skipping shader 0x{:016x}, its resources changed", inputs.hash);
			return;
		}
		rebuilt.compiled = CompileInputs(key, options, std::move(translated), inputs.specialization,
		                                 inputs.push_data, {});
		compiled         = true;
	});
	if (failed) {
		PipelineCacheLog("Shader list: skipping shader 0x{:016x} module {:016x}, it does not fit ({}:{})",
		                 inputs.hash, inputs.id, failed->file, failed->line);
	}
	if (!compiled) {
		return {};
	}
	if (const auto& module = rebuilt.compiled.module; inputs.id != 0 && module.id != inputs.id) {
		PipelineCacheLog("Shader list: skipping shader 0x{:016x}, module {:016x} became {:016x}",
		                 inputs.hash, inputs.id, module.id);
		m_graphics.device.destroyShaderModule(module.module, nullptr);
		return {};
	}
	return rebuilt;
}

template <typename InputInfo>
void PipelineCache::ListModule(const ShaderParams& params, const InputInfo& input_info,
                               ShaderRecompiler::IR::PushData::Window push_data,
                               const Program& program, const ShaderModule& module) {
	{
		const std::scoped_lock lock {m_readers};
		module.listed = true;
	}
	if (m_listed.contains(module.id)) {
		return;
	}
	// A module found in the cache did not read the code, which the guest may have replaced since
	// it mapped the shader. Hashed as PrepareProgram does.
	auto hash = XXH3_64bits(params.code.data(), params.code.size_bytes());
	if (!params.back_code.empty()) {
		const uint64_t hashes[] = {
		    hash, XXH3_64bits(params.back_code.data(), params.back_code.size_bytes())};
		hash = XXH3_64bits(hashes, sizeof(hashes));
	}
	if (hash != params.hash) {
		return;
	}
	ModuleInputs inputs;
	inputs.id              = module.id;
	inputs.stage           = module.info.stage;
	inputs.hash            = params.hash;
	inputs.user_data_count = params.user_data_count;
	inputs.code.assign(params.code.begin(), params.code.end());
	inputs.back_code.assign(params.back_code.begin(), params.back_code.end());
	inputs.resource_counts = ResourceCounts(program.resource_plan);
	inputs.specialization  = module.specialization;
	if (BindsEitherDimension(inputs.specialization)) {
		inputs.resource_counts[1] |= ListedEitherDimension;
	}
	inputs.push_data       = push_data;
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		inputs.vertex = input_info;
	} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
		inputs.pixel = input_info;
	} else {
		inputs.compute = input_info;
	}
	ListInputs(inputs);
}

template <typename InputInfo>
const ShaderModule* PipelineCache::GetProgram(const ShaderParams& params, InputInfo& input_info,
                                              ShaderRecompiler::IR::PushData::Window& push_data,
                                              std::vector<std::pair<uint64_t, uint64_t>>* missing,
                                              ProgramEntry** known) {
	const auto user_data = std::span(params.user_data).first(params.user_data_count);
	ShaderRecompiler::IR::SrtRuntime runtime {
	    .user_data                  = user_data,
	    .shader_base                = params.Base(),
	    .read_specialization_memory = ReadShaderGuestMemory,
	    .image_heap                 = m_read_ahead != nullptr ? m_read_ahead->Observe(m_image_heap)
	                                                          : m_image_heap,
	    .can_bind_unreached         = Libs::LibKernel::Memory::CanBindUnreachedBuffer,
	    .page_watchers              = Libs::LibKernel::Memory::PageWatchers(),
	    .serve_load                 = Libs::LibKernel::Memory::ServeSrtWalkerLoad,
	};
	auto options = StageOptions(input_info, m_profile);
	if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
		runtime.workgroup_counts      = input_info.workgroup_counts;
		runtime.indirect_args_address = input_info.indirect_args_address;
		if (input_info.dispatch_thread_dimensions != 0) {
			for (uint32_t axis = 0; axis < 3u; ++axis) {
				runtime.indirect_group_size[axis] = std::max(input_info.threads_num[axis], 1u);
			}
		}
	}
	auto* entry = known != nullptr ? *known : nullptr;
	if (entry == nullptr) {
		m_lookup_key.stage           = options.stage;
		m_lookup_key.hash            = params.hash;
		m_lookup_key.user_data_count = params.user_data_count;
		BuildStageStaticKey(input_info, m_lookup_key.static_state);
		if (const auto found = m_program_cache.find(m_lookup_key); found != m_program_cache.end())
		    [[likely]] {
			entry = &*found;
		}
	}
	auto       reader = DescriptorReader::GpuThread;
	const auto bind   = [&](const ShaderModule& module) {
		if (known != nullptr) *known = entry;
		ReadHostSrtWords(module.info, entry->second.resources);
		input_info.stage = {.module      = &module,
		                    .resources   = &entry->second.resources,
		                    .plan        = &entry->second.resource_plan,
		                    .shader_base = params.Base(),
		                    .reader      = reader};
		// Programs with GPU-selected calls stay out of the list as they do of the store.
		if (m_list != nullptr && !module.listed && entry->second.call_source == nullptr) {
			ListModule(params, input_info, push_data, entry->second, module);
		}
		module.info.bindings.AdvancePushData(push_data, module.info.stage);
		return &module;
	};
	bool source_changed = false;
	if (entry != nullptr) [[likely]] {
		auto& cached = entry->second;
		if (cached.skip_dispatch) return nullptr;
		const ShaderModule* module = nullptr;
		if (cached.call_source) {
			source_changed = cached.RefreshCallSource(runtime);
			if (!source_changed) module = cached.FindModule<true>(runtime, push_data, m_readers);
		} else {
			uint64_t hash         = 0;
			bool     materialized = m_read_ahead != nullptr &&
			    m_read_ahead->Take(cached.resource_plan, runtime, cached.resources, cached.specialization,
			                       &hash);
			if (materialized) reader = DescriptorReader::Helper;
			if (m_read_ahead != nullptr) m_read_ahead->Learn(cached.resource_plan, runtime);
			if (!materialized && missing != nullptr && cached.needs_readbacks) {
				materialized = ShaderRecompiler::IR::ProbeResources(
				    cached.resource_plan, runtime, *missing, cached.resources, cached.specialization);
				if (!missing->empty()) return nullptr;
				materialized &= g_dispatch_fast;
				if (materialized) hash = ShaderRecompiler::IR::HashSpecialization(cached.specialization);
			}
			auto& needed = ShaderRecompiler::IR::t_srt_readbacks.needed;
			needed       = false;
			module       = cached.FindModule<false>(
			    runtime, push_data, m_readers, materialized ? std::optional {hash} : std::nullopt);
			cached.needs_readbacks |= needed;
		}
		if (module != nullptr) [[likely]] {
			const auto* bound = bind(*module);
			// After the host has read back the words it needs itself.
			if (m_read_ahead != nullptr && reader == DescriptorReader::GpuThread && cached.call_source == nullptr) {
				m_read_ahead->LearnGpuWords(cached.resource_plan, runtime, cached.resources);
			}
			return bound;
		}
	}

	options.shader_hash     = params.hash;
	options.user_data       = user_data;
	options.back_code       = params.back_code;
	options.dump_ir         = Config::GetShaderLogDirection() != Config::LogDirection::Silent;
	options.emit_debug_info = Config::GraphicsDebugDumpEnabled();
	ShaderRecompiler::ShaderSource source;
	if (entry == nullptr) {
		DumpShader(params.code, fmt::format("original/{}_{:016x}.bin",
		                                    ShaderRecompiler::StageName(options.stage), params.hash));
		source = ShaderRecompiler::PrepareShaderSource(params.code, options);
		if (source.unsupported_call_pc != UINT32_MAX) {
			PipelineCacheLog("!!! TEMPORARY COMPUTE DISPATCH SKIP !!! shader=0x{:016x} pc=0x{:08x} "
			                 "reason=unsupported GPU-selected callable target; rendering is incomplete",
			                 params.hash, source.unsupported_call_pc);
			const std::scoped_lock lock {m_readers};
			m_program_cache.emplace(m_lookup_key, Program {.skip_dispatch = true});
			return nullptr;
		}
	}
	auto* current = entry == nullptr ? &source : entry->second.call_source.get();
	ShaderRecompiler::TranslateResult translated;
	if (current != nullptr) {
		if (!current->calls.empty()) {
			if (entry == nullptr) ShaderRecompiler::RefreshShaderSource(*current, runtime);
			translated = ShaderRecompiler::TranslateProgram(current->linked->decoded, options);
			translated.program.source_reads = current->reads;
		} else {
			translated = ShaderRecompiler::TranslateProgram(current->decoded, options);
		}
	} else {
		translated = ShaderRecompiler::TranslateProgram(params.code, options);
	}
	if (entry == nullptr) {
		auto retained = !source.calls.empty()
		                    ? std::make_unique<ShaderRecompiler::ShaderSource>(std::move(source))
		                    : nullptr;
		Program added {
		    .call_source   = std::move(retained),
		    .resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program),
		};
		{
			const std::scoped_lock lock {m_readers};
			entry = &*m_program_cache.emplace(m_lookup_key, std::move(added)).first;
		}
		auto& program = entry->second;
		EXIT_IF(!ShaderRecompiler::IR::MaterializeResources(
		    program.resource_plan, runtime, program.resources, program.specialization));
	} else if (source_changed) {
		entry->second.resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
		if (const auto* module = entry->second.FindModule<true>(runtime, push_data, m_readers)) {
			return bind(*module);
		}
	}
	// Ghost of Yotei samples a 2D texture where a mesh lacks one of its 3D textures, and reads a
	// buffer of stride 8 where the real one is not there yet.
	entry->second.GeneralizeSpecialization(PipelineCacheTitleId() == "PPSA26344");
	return bind(CompileModule(entry->second, entry->first, options, std::move(translated),
	                          push_data));
}

PipelineCache::PipelineCache(GraphicContext&                         graphics,
                             ShaderRecompiler::IR::ImageHeapSource* image_heap,
                             const std::filesystem::path&           shader_store,
                             bool                                   run_warmup,
                             const std::filesystem::path&           shader_list)
    : m_graphics(graphics), m_profile(SpirvProfile(graphics)), m_image_heap(image_heap), m_shader_store_path(shader_store),
      m_shader_list_path(shader_list),
      m_next_driver_cache_save(std::chrono::steady_clock::now() + DriverCacheSaveInterval) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	m_names_motion_target =
	    graphics.unused_attachments_enabled && PipelineCacheTitleId() == "PPSA26344";
	ShaderRecompiler::IR::g_native_srgb_views = {.r8   = m_profile.r8_srgb_views,
	                                             .r8g8 = m_profile.r8g8_srgb_views};
	InitializeDriverCache();
	if (run_warmup) {
		RunWarmUp();
	}
	if (const auto mode = ReadAheadMode(); mode != 0) {
		m_read_ahead = std::make_unique<TableReadAhead>(
		    TableReadAhead::Memory {.read    = LibKernel::Memory::TryReadBacking,
		                            .compare = LibKernel::Memory::CompareTableWords},
		    mode == 2, &m_readers);
		PipelineCacheLog("KYTY_READ_AHEAD: mode {}", mode);
	}
	if (AsyncShadersEnabled()) {
		m_compile_pool = std::make_unique<ShaderCompilePool>(AsyncShaderPoolSize());
	}
	if (ShaderProgressEnabled()) {
		PipelineCacheLog("Shader progress: enabled (async={}, pool_threads={})",
		                 m_compile_pool != nullptr,
		                 m_compile_pool != nullptr ? m_compile_pool->ThreadCount() : 0u);
	}
}

void PipelineCache::RunWarmUp(std::stop_token stop) {
	// It drops entries.
	FinishBuilds();
	m_last_pixel    = {};
	m_recent_programs.fill({});
	m_last_pipeline = nullptr;
	WarmUp(m_shader_store_path, stop);
}

PipelineCache::~PipelineCache() {
	m_read_ahead.reset();
	m_compile_pool.reset();
	Save();
	auto destroy = [this](const auto& pipelines) {
		for (const auto& pipeline: pipelines | std::views::values) {
			m_graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
			m_graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
			m_graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
		}
	};
	destroy(m_graphics_pipelines);
	destroy(m_compute_pipelines);
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
			m_graphics.device.destroyShaderModule(module.module, nullptr);
		}
	}
	m_graphics.device.destroyPipelineCache(m_driver_cache, nullptr);
}

void PipelineCache::InitializeDriverCache() {
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return;
	}
	if (KYTY_BUILD != KYTY_BUILD_RELEASE) {
		PipelineCacheLog("Vulkan pipeline cache: disabled (non-Release build)");
		return;
	}
	m_driver_cache_path     = std::filesystem::path("_PipelineCache") / (title_id + ".bin");
	const auto path         = Common::PathToString(m_driver_cache_path);
	const bool cache_exists = Common::File::IsFileExisting(m_driver_cache_path);
	if (cache_exists) {
		PipelineCacheLog("Vulkan pipeline cache: loading {}", path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initializing {}", path);
	}
	Common::MappedInput      mapped_cache;
	std::span<const uint8_t> initial_payload;
	constexpr size_t         DefaultCompactBytes = size_t {3} << 30u; // Compact before 4 GiB cap.
	const size_t             compact_bytes       = [] {
		const char* env = std::getenv("KYTY_DRIVER_CACHE_COMPACT_MB");
		if (env != nullptr && *env >= '0' && *env <= '9') {
			const auto mb = std::strtoull(env, nullptr, 10);
			return mb == 0 ? size_t {0} : static_cast<size_t>(mb) << 20u;
		}
		return DefaultCompactBytes;
	}();
	if (cache_exists) {
		const auto signature = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
		const size_t prefix  = signature.size() + sizeof(uint64_t);
		if (mapped_cache.Open(m_driver_cache_path) && mapped_cache.Bytes().size() >= prefix &&
		    mapped_cache.Bytes().size() <= std::numeric_limits<uint32_t>::max()) {
			const auto bytes = mapped_cache.Bytes();
			if (compact_bytes != 0 && bytes.size() >= compact_bytes) {
				PipelineCacheLog(
				    "Vulkan pipeline cache: compacting {} ({:.2f} MB >= {:.2f} MB limit); "
				    "rebuilding from shader store",
				    path, static_cast<double>(bytes.size()) / 1'000'000.0,
				    static_cast<double>(compact_bytes) / 1'000'000.0);
				mapped_cache.Close();
			} else {
				uint64_t payload_hash = 0;
				std::memcpy(&payload_hash, bytes.data() + signature.size(), sizeof(payload_hash));
				const auto payload = bytes.subspan(prefix);
				const bool sig_ok =
				    std::memcmp(bytes.data(), signature.data(), signature.size()) == 0;
				if (sig_ok && XXH3_64bits(payload.data(), payload.size()) == payload_hash) {
					initial_payload = payload;
				} else {
					mapped_cache.Close();
					PipelineCacheLog(
					    "Vulkan pipeline cache: invalidating {} (driver or data mismatch)", path);
				}
			}
		} else {
			mapped_cache.Close();
			PipelineCacheLog("Vulkan pipeline cache: invalidating {} (invalid file size)", path);
		}
	}

	vk::PipelineCacheCreateInfo create {};
	create.initialDataSize = initial_payload.size();
	create.pInitialData    = initial_payload.empty() ? nullptr : initial_payload.data();
	auto result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	if (result != vk::Result::eSuccess && !initial_payload.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: driver rejected {} ({}); starting empty", path,
		                 vk::to_string(result));
		initial_payload        = {};
		create.initialDataSize = 0;
		create.pInitialData    = nullptr;
		result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	}
	const size_t loaded_size = initial_payload.size();
	mapped_cache.Close();
	if (result != vk::Result::eSuccess) {
		PipelineCacheLog("Vulkan pipeline cache: disabled ({})", vk::to_string(result));
		m_driver_cache = nullptr;
		return;
	}
	m_driver_cache_size = loaded_size;
	if (loaded_size != 0) {
		PipelineCacheLog("Vulkan pipeline cache: loaded {:.2f} MB from {}",
		                 static_cast<double>(loaded_size) / 1'000'000.0, path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initialized empty");
	}
}

void PipelineCache::CheckpointDriverCache() {
	if (m_driver_cache == nullptr) {
		return;
	}
	m_driver_cache_dirty = true;
	const auto now   = std::chrono::steady_clock::now();
	if (now >= m_next_driver_cache_save) {
		m_driver_cache_dirty     = false;
		m_next_driver_cache_save = now + DriverCacheSaveInterval;
		// The cache object is internally synchronized, so pipelines may be created meanwhile.
		m_store.Post([this] { WriteDriverCache(); });
	}
}

void PipelineCache::Save() {
	FinishBuilds();
	m_store.Finish();
	if (m_list != nullptr) {
		m_list->Finish();
	}
	if (m_driver_cache_dirty) {
		m_driver_cache_dirty = false;
		WriteDriverCache();
	}
}

// Lets the driver copy its cache straight into the new file. As a buffer it took as much memory
// again as the cache, which grows to gigabytes. The old file stays until the new one is complete.
void PipelineCache::WriteMappedDriverCache() {
	const auto log_failure = [](std::string_view what, size_t size) {
		PipelineCacheLog("Vulkan pipeline cache: not saved, {} ({:.2f} MB)", what,
		                 static_cast<double>(size) / 1'000'000.0);
	};
	size_t size   = 0;
	auto   result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, nullptr);
	if (result != vk::Result::eSuccess || size == 0) {
		log_failure(vk::to_string(result), size);
		return;
	}
	// The cache only grows, so the same size means the file already holds everything.
	if (size == m_driver_cache_size && Common::File::IsFileExisting(m_driver_cache_path)) {
		PipelineCacheLog("Vulkan pipeline cache: unchanged, not saved");
		return;
	}
	if (!Common::File::CreateDirectories(m_driver_cache_path.parent_path())) {
		log_failure("no directory", size);
		return;
	}
	auto temp_path = m_driver_cache_path;
	temp_path += ".tmp";
	// The layout of the buffered way: signature, hash of the payload, payload.
	const auto       signature = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
	const size_t     prefix    = signature.size() + sizeof(uint64_t);
	constexpr size_t Room      = size_t {64} << 20u; // The cache may grow meanwhile.
	std::error_code  error;

	Common::MappedOutput output;
	if (!output.Create(temp_path, prefix + size + Room)) {
		log_failure("cannot create the file", size);
		return;
	}
	const auto payload = output.Bytes().subspan(prefix);
	size               = payload.size();
	result             = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, payload.data());
	// The loader takes files of up to 32 bits of size.
	const bool usable = result == vk::Result::eSuccess && size != 0 &&
	                    prefix + size <= std::numeric_limits<uint32_t>::max();
	if (usable) {
		const uint64_t payload_hash = XXH3_64bits(payload.data(), size);
		std::memcpy(output.Bytes().data(), signature.data(), signature.size());
		std::memcpy(output.Bytes().data() + signature.size(), &payload_hash, sizeof(payload_hash));
	}
	const bool complete = output.Finish(usable ? prefix + size : 0) && usable &&
	                      std::filesystem::file_size(temp_path, error) == prefix + size && !error;
	if (complete) {
		std::filesystem::rename(temp_path, m_driver_cache_path, error);
	}
	if (!complete || error) {
		log_failure(result != vk::Result::eSuccess ? vk::to_string(result) : "could not write the file",
		            size);
		return;
	}
	m_driver_cache_size = size;
	PipelineCacheLog("Vulkan pipeline cache: saved {:.2f} MB to {}",
	                 static_cast<double>(size) / 1'000'000.0,
	                 Common::PathToString(m_driver_cache_path));
}

void PipelineCache::WriteDriverCache() {
	if (MapsDriverCache()) {
		WriteMappedDriverCache();
		return;
	}
	size_t               size = 0;
	vk::Result           result;
	std::vector<uint8_t> payload;
	for (uint32_t attempt = 0; attempt < 3; attempt++) {
		size   = 0;
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, nullptr);
		if (result != vk::Result::eSuccess || size == 0 ||
		    size > std::numeric_limits<uint32_t>::max()) {
			break;
		}
		// The cache only grows, so the same size means the file already holds everything.
		if (size == m_driver_cache_size && Common::File::IsFileExisting(m_driver_cache_path)) {
			PipelineCacheLog("Vulkan pipeline cache: unchanged, not saved");
			return;
		}
		payload.resize(size);
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, payload.data());
		if (result != vk::Result::eIncomplete) {
			break;
		}
	}
	if (result != vk::Result::eSuccess || size == 0 ||
	    size > std::numeric_limits<uint32_t>::max()) {
		PipelineCacheLog("Vulkan pipeline cache: save failed ({}, {:.2f} MB)",
		                 vk::to_string(result), static_cast<double>(size) / 1'000'000.0);
		return;
	}
	payload.resize(size);
	auto       prefix       = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
	const auto payload_hash = XXH3_64bits(payload.data(), payload.size());
	prefix.append(reinterpret_cast<const char*>(&payload_hash), sizeof(payload_hash));
	if (!Common::File::CreateDirectories(m_driver_cache_path.parent_path())) {
		PipelineCacheLog("Vulkan pipeline cache: failed to create cache directory");
		return;
	}
	auto temp_path = m_driver_cache_path;
	temp_path += ".tmp";
	Common::File file;
	uint32_t     prefix_written  = 0;
	uint32_t     payload_written = 0;
	if (file.Create(temp_path)) {
		file.Write(prefix.data(), static_cast<uint32_t>(prefix.size()), &prefix_written);
		file.Write(payload.data(), static_cast<uint32_t>(payload.size()), &payload_written);
	}
	const bool flushed = !file.IsInvalid() && file.Flush();
	file.Close();
	const bool written = prefix_written == prefix.size() && payload_written == payload.size() && flushed;
	std::error_code error;
	if (written) {
		std::filesystem::rename(temp_path, m_driver_cache_path, error);
	}
	if (!written || error) {
		PipelineCacheLog("Vulkan pipeline cache: failed to write {}",
		                 Common::PathToString(m_driver_cache_path));
		return;
	}
	m_driver_cache_size = payload.size();
	PipelineCacheLog("Vulkan pipeline cache: saved {:.2f} MB to {}",
	                 static_cast<double>(payload.size()) / 1'000'000.0,
	                 Common::PathToString(m_driver_cache_path));
}

// Fills the input info of the pixel stage from the registers. color_output_mask follows from the
// shader registers and the target mask. LastPixel::Matches compares all of what is read here.
static ShaderParams PreparePixelStage(const GraphicContext& graphics, const HW::Context& context,
                                      const HW::PixelShaderInfo& pixel_regs, uint32_t color_output_mask,
                                      ShaderPixelParameterMode parameter_mode,
                                      ShaderPixelInputInfo&    pixel_info) {
	std::array<Prospero::ColorComponentMapping, RENDER_COLOR_ATTACHMENTS_MAX>
	    target_export_mapping {};
	for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
		const auto& rt = context.GetRenderTarget(slot);
		if ((color_output_mask & (1u << slot)) != 0 && rt.base.addr != 0) {
			target_export_mapping[slot] =
			    TextureGetRenderTargetFormat(graphics, rt.info.format, rt.info.channel_type,
			                                 rt.info.channel_order)
			        .export_mapping;
		}
	}
	const auto params = PrepareProgram(pixel_regs, context.GetShaderRegisters(),
	                                   target_export_mapping, pixel_info);
	pixel_info.object_primitive_id = context.HasObjectPrimitiveIdOutput();
	for (uint32_t export_index = 0; export_index < 8u; export_index++) {
		const auto slot = ShaderPixelExportTarget(pixel_info.target_shader_mask, export_index);
		if (slot >= 8u || pixel_info.target_output_mode[export_index] == 0u) continue;
		const auto& rt = context.GetRenderTarget(slot);
		const auto target_mask = render_target_mask_slot(context.GetRenderTargetMask(), slot);
		if (rt.base.addr == 0 || target_mask == 0u) continue;
		if (rt.info.channel_type == Prospero::ChannelType::kUInt) {
			pixel_info.target_uint_mask |= 1u << export_index;
		} else if (rt.info.channel_type == Prospero::ChannelType::kSInt) {
			pixel_info.target_sint_mask |= 1u << export_index;
		}
		const auto format = Prospero::ResolveRenderTargetFormat(rt.info.format, rt.info.channel_type);
		if (format.buffer_format != Prospero::BufferFormat::k11_11_10UNorm) continue;
		const auto mapping = pixel_info.target_export_mapping[export_index];
		const auto shader_mask = render_target_mask_slot(pixel_info.target_shader_mask, slot);
		const bool blend = context.GetBlendControl(slot).enable && !rt.info.blend_bypass;
		if (blend || (mapping.ApplyMask(target_mask) & 7u) != 7u ||
		    (mapping.ApplyMask(shader_mask) & 7u) != 7u ||
		    pixel_info.target_output_mode[export_index] != 9u) {
			EXIT("unsupported packed UNorm render-target export: slot=%u export=%u mode=%u "
			     "target_mask=0x%x shader_mask=0x%x mapping=0x%02x blend=%u\n",
			     slot, export_index, pixel_info.target_output_mode[export_index], target_mask,
			     shader_mask, mapping.packed, static_cast<uint32_t>(blend));
		}
		pixel_info.target_packed_unorm_mask |= 1u << export_index;
		pixel_info.target_round_mode |= static_cast<uint8_t>(rt.info.round_mode) << export_index;
	}
	pixel_info.parameter_mode = parameter_mode;
	const auto& blend = context.GetBlendControl(0);
	pixel_info.dual_source_blending =
	    blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
	    (BlendFactorIsDualSource(blend.color_srcblend) ||
	     BlendFactorIsDualSource(blend.color_destblend) ||
	     (blend.separate_alpha_blend && (BlendFactorIsDualSource(blend.alpha_srcblend) ||
	                                     BlendFactorIsDualSource(blend.alpha_destblend))));
	if (pixel_info.dual_source_blending) {
		// MRT1 supplies the second blend source for target 0; blended targets are not integer.
		pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
		pixel_info.target_export_mapping[1] = pixel_info.target_export_mapping[0];
		pixel_info.target_uint_mask &= ~2u;
		pixel_info.target_sint_mask &= ~2u;
	} else if (blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
	           pixel_info.target_output_mode[0] != 0 && pixel_info.target_output_mode[0] != 7 &&
	           std::all_of(std::begin(pixel_info.target_output_mode) + 1,
	                       std::end(pixel_info.target_output_mode),
	                       [](uint8_t mode) { return mode == 0; })) {
		switch (ClassifyBlendMapping(blend, pixel_info.target_export_mapping[0])) {
			case BlendMappingSupport::SourceAlpha:
				pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlpha;
				break;
			case BlendMappingSupport::SourceAlphaOne:
				pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaOne;
				break;
			case BlendMappingSupport::SourceAlphaZero:
				pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaZero;
				break;
			default: break;
		}
		if (pixel_info.alpha_blend_source != ShaderAlphaBlendSource::None) {
			pixel_info.dual_source_blending     = true;
			pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
			pixel_info.target_export_mapping[1] = {};
		}
	}
	return params;
}

// Padding can only make equal registers differ.
template <typename T>
static bool SameBytes(const T& a, const T& b) {
	static_assert(std::is_trivially_copyable_v<T>);
	return std::memcmp(&a, &b, sizeof(T)) == 0;
}

bool PipelineCache::LastPixel::Matches(uint64_t version, const HW::Context& context,
                                       const HW::PixelShaderInfo& regs,
                                       ShaderPixelParameterMode   mode) const {
	if (shader_map != version) [[unlikely]] {
		return false;
	}
	if (target_mask != context.GetRenderTargetMask() || parameter_mode != mode ||
	    !SameBytes(stage, regs.ps_regs) ||
	    !SameBytes(shader, context.GetShaderRegisters())) {
		return false;
	}
	for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
		if (slot != 0 && render_target_mask_slot(target_mask, slot) == 0) {
			continue;
		}
		const auto& target = context.GetRenderTarget(slot);
		if (targets[slot].bound != (target.base.addr != 0) ||
		    !SameBytes(targets[slot].info, target.info) ||
		    !SameBytes(targets[slot].blend, context.GetBlendControl(slot))) {
			return false;
		}
	}
	return true;
}

void PipelineCache::LastPixel::Remember(uint64_t version, const HW::Context& context,
                                        const HW::PixelShaderInfo& regs,
                                        ShaderPixelParameterMode   mode) {
	const auto copy = [](auto& to, const auto& from) { std::memcpy(&to, &from, sizeof(to)); };
	shader_map      = version;
	target_mask     = context.GetRenderTargetMask();
	parameter_mode  = mode;
	copy(stage, regs.ps_regs);
	copy(shader, context.GetShaderRegisters());
	for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
		const auto& target  = context.GetRenderTarget(slot);
		targets[slot].bound = target.base.addr != 0;
		copy(targets[slot].info, target.info);
		copy(targets[slot].blend, context.GetBlendControl(slot));
	}
}

std::unique_ptr<PipelineCache::Finder> PipelineCache::NewFinder() const {
	return std::make_unique<Finder>();
}

// Serves the loads of ReadAgain. The generated code that calls it cannot be unwound, and makes a load
// itself that is not served.
static thread_local bool t_unserved = false;

static uint64_t KYTY_SYSV_ABI ServeAgain(uint64_t rip, uint64_t address) {
	uint64_t value = ShaderRecompiler::IR::SrtLoadUnserved;
	(void)Common::FailedCheck([&] { value = Libs::LibKernel::Memory::ServeSrtWalkerLoad(rip, address); });
	if (value == ShaderRecompiler::IR::SrtLoadUnserved) {
		t_unserved = true;
		return 0;
	}
	return value;
}

bool PipelineCache::ReadAgain(const ShaderStageRuntime&               stage,
                              ShaderRecompiler::IR::ResourceSnapshot& resources) {
	namespace IR = ShaderRecompiler::IR;
	if (stage.plan == nullptr || stage.plan->info.uses_image_heap) {
		return false;
	}
	const IR::SrtRuntime runtime {
	    .user_data                  = stage.resources->user_data,
	    .shader_base                = stage.shader_base,
	    .read_specialization_memory = ReadShaderGuestMemory,
	    .can_bind_unreached         = Libs::LibKernel::Memory::CanBindUnreachedBuffer,
	    .page_watchers              = IR::SrtServeAll,
	    .serve_load                 = ServeAgain,
	};
	// The results of the walk that the stage is from stay as they are.
	IR::ResourcePlan scratch;
	scratch.srt_scratch.assign(stage.plan->srt_scratch.size(), 0u);
	scratch.selector_keys.resize(stage.plan->selector_keys.size());
	std::vector<std::pair<uint64_t, uint64_t>> missing;
	IR::ResourceSpecialization                 specialization;
	const auto last   = std::exchange(IR::t_scratch_plan, &scratch);
	bool       good   = false;
	t_unserved        = false;
	const auto failed = Common::FailedCheck([&] {
		good = IR::ProbeResources(*stage.plan, runtime, missing, resources, specialization);
	});
	IR::t_srt_readbacks.missing = nullptr; // Also after a failed check.
	IR::t_scratch_plan          = last;
	return good && !failed && !t_unserved;
}

void PipelineCache::AddCounts(Finder& finder) {
	if (m_read_ahead != nullptr) {
		m_read_ahead->AddCounts(finder.taker);
	}
}

// For the check modes: whether the GPU thread found the same for a stage.
static bool SameStage(const ShaderModule* module, const ShaderRecompiler::IR::ResourceSnapshot& a,
                      const ShaderStageRuntime& again) {
	if (module != again.module) return false;
	const auto& b = *again.resources;
	return a.buffers == b.buffers && a.images == b.images && a.samplers == b.samplers &&
	       a.flattened_srt == b.flattened_srt && a.gpu_srt_words == b.gpu_srt_words &&
	       a.user_data == b.user_data && a.specialization_reads == b.specialization_reads &&
	       a.uniform_fill == b.uniform_fill;
}

// The same for all that the registers and the attribute tables gave.
template <typename InputInfo>
static bool SameInputs(InputInfo a, const InputInfo& b) {
	a.stage = b.stage;
	return a == b;
}

void PipelineCache::CheckDraw(bool same, const DrawTables::Stage* vertex, const DrawTables::Stage* pixel) const {
	const auto holds = [&](const auto* stage) { return stage == nullptr || m_read_ahead->Holds(stage->read); };
	const auto hash  = [](const auto* stage) { return stage != nullptr ? stage->module->info.shader_hash : 0u; };
	if (!same && holds(vertex) && holds(pixel) &&
	    PerfDiag::GetStats().draws_wrong.fetch_add(1, std::memory_order_relaxed) < 16) {
		PipelineCacheLog("KYTY_WORKER_READS: wrong result, shaders 0x{:016x} 0x{:016x}", hash(vertex), hash(pixel));
	}
}

void PipelineCache::GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state,
                                        DrawTables* tables) {
	const DrawRegisters registers {command.GetRegisters(), command.GetUserConfig(),
	                               command.GetShaders()};
	(void)PrepareGraphicsStages<true>(
	    registers, state, m_last_pixel,
	    [&](const ShaderParams& params, auto& input_info, auto& push_data, ProgramEntry** known) {
		    if constexpr (std::is_same_v<std::remove_cvref_t<decltype(input_info)>, ShaderPixelInputInfo>) {
			    if (tables != nullptr && tables->pixel.module != nullptr &&
			        FinishStage(*tables, tables->pixel)) {
				    const auto* module = tables->pixel.module;
				    if (g_worker_reads == 2) [[unlikely]] {
					    auto again      = input_info;
					    auto again_data = push_data;
					    (void)GetProgram(params, again, again_data, nullptr, known);
					    CheckDraw(SameStage(module, tables->pixel.resources, again.stage), nullptr,
					              &tables->pixel);
				    }
				    input_info.stage   = {.module      = module,
				                          .resources   = &tables->pixel.resources,
				                          .plan        = tables->pixel.plan,
				                          .shader_base = params.Base(),
				                          .reader      = tables->pixel.reader};
				    module->info.bindings.AdvancePushData(push_data, module->info.stage);
				    return module;
			    }
		    }
		    return GetProgram(params, input_info, push_data, nullptr, known);
	    });
}

bool PipelineCache::FindGraphicsPrograms(const DrawRegisters&         registers,
                                         const TableReadAhead::Place& place, Finder& finder,
                                         DrawTables& tables, DrawRenderState& state) {
	tables.vertex.module = tables.pixel.module = nullptr;
	if (m_read_ahead == nullptr) {
		return false;
	}
	tables.shader_map    = ShaderMapVersion();
	state.mrt_mask       = 0;
	state.vertex_info[0] = {};
	state.ps_input_info  = {};
	return PrepareGraphicsStages<false>(
	    registers, state, finder.last_pixel,
	    [&](const ShaderParams& params, auto& input_info, auto& push_data, ProgramEntry** known) {
		    auto& stage = std::is_same_v<std::remove_cvref_t<decltype(input_info)>, ShaderPixelInputInfo>
		                      ? tables.pixel
		                      : tables.vertex;
		    stage.module = FindProgram(params, input_info, push_data, known, place, finder, stage);
		    return stage.module;
	    });
}

bool PipelineCache::FinishStage(const DrawTables& tables, DrawTables::Stage& stage) const {
	if (tables.shader_map != ShaderMapVersion()) [[unlikely]] {
		return false;
	}
	const bool holds = m_read_ahead->Holds(stage.read);
	m_read_ahead->NoteUse(stage.read, holds);
	if (!holds) [[unlikely]] {
		return false;
	}
	ReadHostSrtWords(stage.module->info, stage.resources);
	return true;
}

bool PipelineCache::FinishGraphicsPrograms(const CommandBuffer& command, DrawTables& tables,
                                           const DrawRenderState& state) {
	if ((state.ps_active && !FinishStage(tables, tables.pixel)) || !FinishStage(tables, tables.vertex))
	    [[unlikely]] {
		return false;
	}
	if (g_worker_reads == 2) [[unlikely]] {
		DrawRenderState again {.topology                 = state.topology,
		                       .primitive_restart_enable = state.primitive_restart_enable};
		GetGraphicsPrograms(command, again);
		const bool same =
		    again.ps_active == state.ps_active && again.mrt_mask == state.mrt_mask &&
		    SameInputs(state.vertex_info[0], again.vertex_info[0]) &&
		    SameInputs(state.ps_input_info, again.ps_input_info) &&
		    SameStage(tables.vertex.module, tables.vertex.resources, again.vertex_info[0].stage) &&
		    (!state.ps_active ||
		     SameStage(tables.pixel.module, tables.pixel.resources, again.ps_input_info.stage));
		CheckDraw(same, &tables.vertex, state.ps_active ? &tables.pixel : nullptr);
	}
	return true;
}

template <typename InputInfo>
const ShaderModule* PipelineCache::FindProgram(const ShaderParams& params, InputInfo& input_info,
                                               ShaderRecompiler::IR::PushData::Window& push_data,
                                               ProgramEntry**               known,
                                               const TableReadAhead::Place& place, Finder& finder,
                                               DrawTables::Stage& tables) {
	auto* entry = known != nullptr ? *known : nullptr;
	if (entry == nullptr) {
		finder.key.stage           = StageOptions(input_info, m_profile).stage;
		finder.key.hash            = params.hash;
		finder.key.user_data_count = params.user_data_count;
		BuildStageStaticKey(input_info, finder.key.static_state);
		const auto found = m_program_cache.find(finder.key);
		if (found == m_program_cache.end()) [[unlikely]] {
			return nullptr;
		}
		entry = &*found;
	}
	const Program& program = entry->second;
	if (program.skip_dispatch || program.call_source != nullptr) [[unlikely]] {
		return nullptr;
	}
	ShaderRecompiler::IR::SrtRuntime runtime {
	    .user_data   = std::span(params.user_data).first(params.user_data_count),
	    .shader_base = params.Base(),
	};
	if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
		runtime.workgroup_counts = input_info.workgroup_counts;
	}
	uint64_t hash = 0;
	tables.reader = DescriptorReader::Helper;
	if (!m_read_ahead->TakeAhead(place, finder.taker, program.resource_plan, runtime,
	                             tables.resources, tables.specialization, tables.read, &hash) &&
	    (g_worker_reads == 0 ||
	     !m_read_ahead->ReadHere(finder.taker, program.resource_plan, runtime, tables.resources,
	                             tables.specialization, tables.read, &hash))) {
		return nullptr;
	}
	if (tables.read.shader_base != 0) tables.reader = DescriptorReader::DrawThread;
	auto& last = finder.last[(reinterpret_cast<uintptr_t>(&program) >> 6u) % finder.last.size()];
	if (last.program != &program) {
		last = {&program};
	}
	const auto* module = program.FindKnownModule<false>(
	    push_data, tables.specialization, hash, tables.resources, last.module, finder.serving_inputs);
	if (module == nullptr || (m_list != nullptr && !module->listed)) [[unlikely]] {
		return nullptr;
	}
	if (known != nullptr) *known = entry;
	tables.plan      = &program.resource_plan;
	input_info.stage = {.module      = module,
	                    .resources   = &tables.resources,
	                    .plan        = tables.plan,
	                    .shader_base = runtime.shader_base,
	                    .reader      = tables.reader};
	module->info.bindings.AdvancePushData(push_data, module->info.stage);
	return module;
}

bool PipelineCache::FindComputeProgram(const HW::ComputeShaderInfo& regs,
                                       const TableReadAhead::Place& place, Finder& finder,
                                       DrawTables& tables, ShaderComputeInputInfo& input_info) {
	auto& stage                   = tables.vertex;
	tables.shader_map             = ShaderMapVersion();
	input_info.host_subgroup_size = ComputeSubgroupSize(m_graphics);
	const auto params             = PrepareProgram(regs, input_info);
	input_info.lds_storage        = ComputeLdsInStorage(m_graphics, input_info);
	ShaderRecompiler::IR::PushData::Window push_data;
	stage.module = FindProgram(params, input_info, push_data, nullptr, place, finder, stage);
	return stage.module != nullptr;
}

bool PipelineCache::FinishComputeProgram(const HW::ComputeShaderInfo& regs, DrawTables& tables,
                                         const ShaderComputeInputInfo& input_info) {
	auto& stage = tables.vertex;
	if (!FinishStage(tables, stage)) [[unlikely]] {
		return false;
	}
	if (g_dispatch_runs == 2) [[unlikely]] {
		auto again = input_info;
		if ((GetComputeProgram(regs, again) == nullptr ||
		     !SameStage(stage.module, stage.resources, again.stage)) &&
		    m_read_ahead->Holds(stage.read)) {
			if (PerfDiag::GetStats().dispatches_wrong.fetch_add(1, std::memory_order_relaxed) < 16) {
				PipelineCacheLog("KYTY_DISPATCH_RUNS: wrong result, shader 0x{:016x}",
				                 stage.module->info.shader_hash);
			}
		}
	}
	EXIT_NOT_IMPLEMENTED(input_info.async_compute && stage.module->info.info.reads_queue_id);
	ShaderRecompiler::IR::SetLastWalk(*stage.plan);
	return true;
}

bool PipelineCache::CanNoteDispatch(const HW::ComputeShaderInfo& regs, bool thread_dimensions) const {
	const auto& recent = m_recent_programs[RecentProgramSlot(regs.cs_regs.data_addr)];
	return recent.program != nullptr && recent.shader_map == ShaderMapVersion() &&
	       recent.thread_dimensions == uint8_t {thread_dimensions} &&
	       SameBytes(recent.registers, regs.cs_regs) && !recent.program->second.needs_readbacks &&
	       !recent.program->second.skip_dispatch && recent.program->second.call_source == nullptr;
}

template <bool GpuThread, typename GetStageProgram>
bool PipelineCache::PrepareGraphicsStages(const DrawRegisters& registers, DrawRenderState& state,
                                          LastPixel& last_pixel, GetStageProgram&& program) {
	const auto& context           = registers.context;
	const auto& user_config       = registers.user_config;
	const auto& sh                = context.GetShaderRegisters();
	const auto& vertex_regs       = registers.shaders.GetVs();
	const auto& pixel_regs        = registers.shaders.GetPs();
	auto&       vertex_info       = state.vertex_info;
	auto&       pixel_info        = state.ps_input_info;
	const bool  object_primitive_id = context.HasObjectPrimitiveIdOutput();
	const auto  write_mask          = context.GetRenderTargetMask() & sh.m_cbShaderMask;
	uint32_t    color_output_mask   = object_primitive_id ? 1u << 7u : 0;
	for (uint32_t index = 0; index < RENDER_COLOR_ATTACHMENTS_MAX; index++) {
		const auto slot = ShaderPixelExportTarget(sh.m_cbShaderMask, index);
		if (slot >= RENDER_COLOR_ATTACHMENTS_MAX) {
			break;
		}
		if (sh.target_output_mode[index] != 0 && render_target_mask_slot(write_mask, slot) != 0) {
			color_output_mask |= 1u << slot;
		}
	}
	const auto& db = sh.db_shader_control;
	// Without color outputs, a pixel shader still runs for its depth or coverage side effects.
	const bool pixel_active =
	    pixel_regs.ps_regs.data_addr != 0 &&
	    (color_output_mask != 0 || db.shader_kill_enable || db.shader_z_export_enable ||
	     db.shader_mask_export_enable || db.shader_dual_export_enable ||
	     db.shader_execute_on_noop || sh.AlphaToMask());
	state.ps_active = pixel_active;
	const bool tess_active = user_config.GetPrimType() == Prospero::PrimitiveType::kPatch;
	if (!GpuThread && tess_active) {
		return false; // The layouts may grow, and there are more stages than tables.
	}
	std::array<ShaderParams, 3> vertex_params;
	if (tess_active) {
		// Guest geometry shaders run as host mesh shaders, which cannot follow tessellation.
		if ((context.GetShaderStages() & 0x20u) != 0) {
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(
				    "Warning: dropping tessellation draws with a geometry shader.\n");
			}
			return false;
		}
		vertex_params = PrepareTessellationPrograms(vertex_regs, context, vertex_info);
		// Reflection decodes both programs; the key also covers the VGT fields in tess.
		const uint64_t layout_key[] = {vertex_params[0].hash, vertex_params[1].hash,
		                               uint64_t {sh.m_vgtLsHsConfig & 0xfff00u} << 32u |
		                                   sh.m_vgtTfParam};
		const auto [layout, inserted] = m_tess_layouts.try_emplace(
		    XXH3_64bits(layout_key, sizeof(layout_key)), vertex_info[0].tess);
		if (inserted) {
			ShaderRecompiler::AnalyzeTessellationPrograms(vertex_params[0].code,
			                                              vertex_params[1].code, layout->second);
			StoreLayout(layout->first, layout->second);
		}
		for (auto& stage: vertex_info) {
			stage.tess = layout->second;
		}
	} else {
		vertex_params[0] = PrepareProgram(vertex_regs, context, user_config, vertex_info[0]);
	}
	const bool mesh_active = vertex_info[0].logical_stage == ShaderType::Mesh;
	if (!tess_active && !mesh_active) {
		vertex_info[0].indirect_offsets = state.indirect_offsets;
		vertex_info[0].indirect_draw    = state.indirect_draw;
	}
	if (object_primitive_id) {
		// PA_CL_OBJPRIM_ID_CNTL = 2: VGT_OBJECT_ID plus the pipelined 32-bit primitive ID.
		EXIT_NOT_IMPLEMENTED(sh.m_paClObjprimIdCntl != 2u || !pixel_active ||
		                     (sh.m_vgtDrawPayloadCntl & 8u) == 0 ||
		                     (!mesh_active && user_config.GetPrimType() != Prospero::PrimitiveType::kTriList));
		const auto& target = context.GetRenderTarget(7);
		EXIT_NOT_IMPLEMENTED(Prospero::ResolveRenderTargetFormat(target.info.format,
		                                                       target.info.channel_type)
		                         .buffer_format != Prospero::BufferFormat::k32UInt);
	}
	if (mesh_active) {
		EXIT_NOT_IMPLEMENTED(!m_graphics.mesh_shader_enabled);
		auto& mesh              = vertex_info[0].mesh;
		mesh.output_primitive_id = object_primitive_id;
		mesh.host_subgroup_size = m_graphics.subgroup_size;
		if (!HostFitsMesh(m_graphics, mesh)) {
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: dropping mesh draws the host does not support (shader 0x{:016x}).\n",
				    vertex_params[0].hash));
			}
			return false;
		}
		// Without room for the task payload, the CPU reads the records.
		if (state.indirect_draw && HostFitsMeshTask(m_graphics, mesh)) {
			vertex_info[0].indirect_offsets = state.indirect_offsets;
			vertex_info[0].indirect_draw    = true;
		}
	}
	if (pixel_active) {
		auto parameter_mode = ShaderPixelParameterMode::FirstVertex;
		if (!mesh_active && !tess_active && Prospero::IsRectList(user_config.GetPrimType())) {
			parameter_mode = ShaderPixelParameterMode::Rectangle;
		} else if (context.GetModeControl().provoking_vtx_last) {
			parameter_mode = ShaderPixelParameterMode::LastVertex;
		}
		// Read before the shader, so that one mapped meanwhile outdates what is remembered.
		const auto version = ShaderMapVersion();
		bool       same    = last_pixel.Matches(version, context, pixel_regs, parameter_mode);
		if (same) {
			std::copy_n(pixel_regs.ps_user_sgpr.value, last_pixel.params.user_data_count,
			            last_pixel.params.user_data.begin());
		} else {
			last_pixel.shader_map = 0; // Matches nothing if a check fails below.
			last_pixel.info       = {};
			last_pixel.params  = PreparePixelStage(m_graphics, context, pixel_regs, color_output_mask,
			                                       parameter_mode, last_pixel.info);
			last_pixel.program = nullptr;
			last_pixel.Remember(version, context, pixel_regs, parameter_mode);
		}
		pixel_info = last_pixel.info;
	}
	auto&       last_stage   = vertex_info[tess_active ? 2u : 0u];
	const auto& clip_control = context.GetClipControl();
	if (clip_control.clip_disable) {
		const auto& viewport = context.GetScreenViewport().viewports[0];
		const auto& limits   = m_graphics.GetPhysicalDeviceProperties().limits;
		auto&       clip     = last_stage.clip_space;
		clip.scale[0]        = viewport.xscale;
		clip.scale[1]        = viewport.yscale;
		clip.offset[0]       = viewport.xoffset;
		clip.offset[1]       = viewport.yoffset;
		clip.half_extent[0] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[0], 16384u)) * 0.5f;
		clip.half_extent[1] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[1], 16384u)) * 0.5f;
		clip.enabled = true;
	} else if (clip_control.user_clip_planes != 0) {
		// CLIP_DISABLE also disables user planes. How they combine with shader clip and cull
		// distances is unverified; draw push constants only reach VS/mesh and PS, and the
		// generated RECTLIST stages do not forward clip distances.
		EXIT_NOT_IMPLEMENTED((last_stage.pa_cl_vs_out_cntl & 0xffffu) != 0 || tess_active ||
		                     Prospero::IsRectList(user_config.GetPrimType()));
		last_stage.user_clip_planes = clip_control.user_clip_planes;
	}
	auto push_data = ShaderRecompiler::IR::PushData::GraphicsWindow(
	    mesh_active, object_primitive_id, last_stage.user_clip_planes);
	if (pixel_active) {
		const auto* pixel_module =
		    program(last_pixel.params, pixel_info, push_data, &last_pixel.program);
		if (!GpuThread && pixel_module == nullptr) {
			return false;
		}
		for (const auto& output: pixel_module->info.info.outputs) {
			if (output.kind == ShaderRecompiler::IR::StageOutputKind::Mrt ||
			    output.kind == ShaderRecompiler::IR::StageOutputKind::ObjectPrimitiveId) {
				state.mrt_mask |= 1u << output.location;
			}
		}
		state.mrt_mask &= color_output_mask;
	}
	for (uint32_t i = 0; i < (tess_active ? 3u : 1u); i++) {
		if (program(vertex_params[i], vertex_info[i], push_data, nullptr) == nullptr) [[unlikely]] {
			if (!GpuThread) return false;
		}
	}
	return true;
}

const ShaderModule* PipelineCache::GetComputeProgram(const HW::ComputeShaderInfo& regs,
                                                     ShaderComputeInputInfo&      input_info,
                                                     std::vector<std::pair<uint64_t, uint64_t>>* missing) {
	input_info.host_subgroup_size = ComputeSubgroupSize(m_graphics);
	const auto        shader_map  = ShaderMapVersion();
	const auto        params      = PrepareProgram(regs, input_info);
	input_info.lds_storage = ComputeLdsInStorage(m_graphics, input_info);
	ShaderRecompiler::IR::PushData::Window push_data;
	ProgramEntry**                         known = nullptr;
	if (g_dispatch_fast) [[likely]] {
		// The program follows from these and the mapped shaders alone.
		auto& recent = m_recent_programs[RecentProgramSlot(regs.cs_regs.data_addr)];
		if (recent.shader_map != shader_map ||
		    recent.thread_dimensions != input_info.dispatch_thread_dimensions ||
		    !SameBytes(recent.registers, regs.cs_regs)) {
			recent.shader_map        = shader_map;
			recent.thread_dimensions = input_info.dispatch_thread_dimensions;
			recent.program           = nullptr;
			std::memcpy(&recent.registers, &regs.cs_regs, sizeof(recent.registers));
		}
		known = &recent.program;
	}
	const auto* module = GetProgram(params, input_info, push_data, missing, known);
	// HW_ID2 reads are translated with the graphics compute queue's values.
	EXIT_NOT_IMPLEMENTED(module != nullptr && input_info.async_compute &&
	                     module->info.info.reads_queue_id);
	return module;
}

PipelineCache::Pipeline& PipelineCache::GetGraphicsPipeline(const CommandBuffer&   command,
                                                            const DrawRenderState& state,
                                                            const DrawTargets&     targets) {
	const auto* colors        = targets.colors;
	const auto& depth         = targets.depth;
	const auto  vertex_info   = state.VertexStages();
	const auto& ps_input_info = state.ps_input_info;
	const auto& vs_input_info = vertex_info.front();
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Gfx)", profiler::colors::DeepOrangeA200);

	const bool ps_active    = state.ps_active;
	const bool tessellation = vertex_info.size() == 3;
	std::array<const ShaderModule*, 4> stages {};
	for (uint32_t i = 0; i < vertex_info.size(); i++) {
		stages[i] = vertex_info[i].stage.module;
	}
	if (ps_active) {
		stages[3] = ps_input_info.stage.module;
	}
	const bool mesh        = stages[0]->info.stage == ShaderType::Mesh;
	const auto color_count = targets.color_count;

	auto&             ctx = command.GetRegisters();

	const HW::ModeControl& mc = ctx.GetModeControl();

	GraphicsPipelineKey key {};
	for (uint32_t i = 0; i < stages.size(); i++) {
		if (stages[i] != nullptr) {
			key.stage_ids[i] = stages[i]->id;
		}
	}
	auto&    static_params      = key.static_params;
	auto&    rendering          = key.rendering;
	uint32_t attachment_samples = 0;
	for (uint32_t i = 0; i < color_count; i++) {
		const auto slot = colors[i].target_slot;
		EXIT_IF(slot >= RENDER_COLOR_ATTACHMENTS_MAX);
		rendering.color_count = std::max(rendering.color_count, slot + 1);
		EXIT_IF(!colors[i].image_id || colors[i].desc.view_info.format == vk::Format::eUndefined);
		static_params.color_mask[slot] = colors[i].export_mapping.ApplyMask(
		    render_target_mask_slot(ctx.GetRenderTargetMask(), colors[i].target_slot));
		if (colors[i].desc.info.guest_format == Prospero::BufferFormat::k11_11_10UNorm) {
			static_params.color_mask[slot] = 1u;
		}
		rendering.color_formats[slot] = colors[i].desc.view_info.format;
		if (attachment_samples == 0) {
			attachment_samples = colors[i].desc.info.samples;
		} else if (attachment_samples != colors[i].desc.info.samples) {
			EXIT("mixed color attachment sample counts are unsupported: %u and %u\n",
			     attachment_samples, colors[i].desc.info.samples);
		}
		const auto& rt                        = ctx.GetRenderTarget(colors[i].target_slot);
		const auto& bc                        = ctx.GetBlendControl(colors[i].target_slot);
		auto alpha_source = ShaderAlphaBlendSource::None;
		if (slot == 0 && ps_active) {
			alpha_source = ps_input_info.alpha_blend_source;
		}
		static_params.blend_enable[slot] = bc.enable && !rt.info.blend_bypass;
		if (static_params.blend_enable[slot] && alpha_source == ShaderAlphaBlendSource::None &&
		    ClassifyBlendMapping(bc, colors[i].export_mapping) != BlendMappingSupport::Direct) {
			static_params.blend_enable[slot] = false;
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: blending disabled for unsupported color mapping "
				    "(slot={} mapping=0x{:02x} color={}/{} alpha={}/{} separate={}).\n",
				    slot, colors[i].export_mapping.packed, bc.color_srcblend, bc.color_destblend,
				    bc.alpha_srcblend, bc.alpha_destblend, bc.separate_alpha_blend ? 1 : 0));
			}
		}
		if (static_params.blend_enable[slot]) {
			auto blend = bc;
			switch (alpha_source) {
				case ShaderAlphaBlendSource::SourceAlpha:
					blend.color_srcblend  = RemapSourceAlphaFactor(blend.color_srcblend);
					blend.color_destblend = RemapSourceAlphaFactor(blend.color_destblend);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::SourceAlphaOne:
				case ShaderAlphaBlendSource::SourceAlphaZero:
					// The second source carries the mapped source factor; its alpha stays logical Sa.
					blend.color_srcblend = static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Color);
					blend.color_destblend =
					    static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::None: break;
			}
			static_params.color_srcblend[slot]       = blend.color_srcblend;
			static_params.color_comb_fcn[slot]       = blend.color_comb_fcn;
			static_params.color_destblend[slot]      = blend.color_destblend;
			static_params.separate_alpha_blend[slot] = blend.separate_alpha_blend;
			if (blend.separate_alpha_blend) {
				static_params.alpha_srcblend[slot]  = blend.alpha_srcblend;
				static_params.alpha_comb_fcn[slot]  = blend.alpha_comb_fcn;
				static_params.alpha_destblend[slot] = blend.alpha_destblend;
			}
		}
	}
	const bool with_depth =
	    depth.desc.view_info.format != vk::Format::eUndefined && static_cast<bool>(depth.image_id);
	if (with_depth) {
		const auto aspects       = depth.desc.view_info.aspect;
		rendering.depth_format   = aspects & vk::ImageAspectFlagBits::eDepth
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		rendering.stencil_format = aspects & vk::ImageAspectFlagBits::eStencil
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		if (attachment_samples == 0) {
			attachment_samples = depth.desc.info.samples;
		} else if (attachment_samples != depth.desc.info.samples) {
			EXIT("mixed color/depth sample counts are unsupported: %u and %u\n", attachment_samples,
			     depth.desc.info.samples);
		}
	}
	if (color_count == 0 && !with_depth) {
		attachment_samples = render_sample_count(ctx.GetAaConfig().msaa_num_samples);
		EXIT_IF(!static_cast<bool>(
		    m_graphics.GetPhysicalDeviceProperties().limits.framebufferNoAttachmentsSampleCounts &
		    vulkan_sample_count(attachment_samples)));
	}
	EXIT_IF(attachment_samples == 0 ||
	        vulkan_sample_count(attachment_samples) == vk::SampleCountFlagBits {});

	const auto& clip_control               = ctx.GetClipControl();
	static_params.negative_one_to_one      = !clip_control.dx_clip_space;
	static_params.depth_clip_enable        = clip_control.IsZClipEnabled();
	static_params.topology                 = state.topology;
	static_params.primitive_restart_enable = state.primitive_restart_enable;
	static_params.samples                  = attachment_samples;
	static_params.sample_shading_enable =
	    ps_active && attachment_samples > 1 && ps_input_info.ps_sample_shading;
	static_params.alpha_to_coverage_enable = ps_active && ctx.GetShaderRegisters().AlphaToMask();
	const bool rect_list = Prospero::IsRectList(command.GetUserConfig().GetPrimType());
	static_params.provoking_vtx_last = mc.provoking_vtx_last;
	static_params.polygon_mode =
	    ResolvePolygonMode(mc, !rect_list && mc.cull_front, !rect_list && mc.cull_back);
	if (tessellation) {
		static_params.patch_control_points = vs_input_info.tess.input_control_points;
	} else if (!mesh && static_params.topology == vk::PrimitiveTopology::ePatchList) {
		// Rectangle lists expand through generated tessellation stages.
		static_params.patch_control_points = 3;
	}

	if (!mesh) {
		EXIT_IF(vs_input_info.buffers_num < 0 ||
		        vs_input_info.buffers_num > ShaderVertexInputInfo::RES_MAX ||
		        vs_input_info.resources_num < 0 ||
		        vs_input_info.resources_num > ShaderVertexInputInfo::RES_MAX);
		key.vertex_input.binding_count   = static_cast<uint8_t>(vs_input_info.buffers_num);
		key.vertex_input.attribute_count = static_cast<uint8_t>(vs_input_info.resources_num);
		for (int binding = 0; binding < vs_input_info.buffers_num; binding++) {
			const auto& buffer = vs_input_info.buffers[binding];
			key.vertex_input.bindings[binding] = {.stride   = buffer.stride,
			                                      .instance = buffer.fetch_index != 0};
		}
		for (int attribute = 0; attribute < vs_input_info.resources_num; attribute++) {
			const auto binding = vs_input_info.resources_dst[attribute].buffer_index;
			EXIT_IF(binding < 0 || binding >= vs_input_info.buffers_num);
			key.vertex_input.attributes[attribute] = {
			    .offset = static_cast<uint32_t>(vs_input_info.resources[attribute].Base48() -
			                                    vs_input_info.buffers[binding].addr),
			    .binding = static_cast<uint8_t>(binding),
			    .format  = vs_input_info.resources[attribute].RawFormat(),
			};
		}
	}

	if (m_names_motion_target) {
		key.NameMotionTarget();
	}
	if (m_any_built.load(std::memory_order_relaxed)) [[unlikely]] {
		StoreBuilt();
	}
	if (m_last_pipeline != nullptr && m_last_pipeline->first == key) {
		return m_last_pipeline->second;
	}
	auto [iter, inserted] = m_graphics_pipelines.try_emplace(key);
	auto& pipeline        = iter->second;
	m_last_pipeline       = &*iter;
	if (!inserted) [[likely]] {
		return pipeline;
	}

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(vs_input_info);
		if (ps_active) {
			ShaderDbgDumpInputInfo(ps_input_info);
		}
	}

	BuildPipeline(pipeline, &iter->first, stages);
	return pipeline;
}

void PipelineCache::BuildPipeline(Pipeline& pipeline, const GraphicsPipelineKey* key,
                                  const std::array<const ShaderModule*, 4>& stages) {
	CreatePipelineLayouts(m_graphics, pipeline, stages);
	if (m_build_pool == nullptr) {
		m_build_pool = std::make_unique<ShaderCompilePool>(
		    static_cast<uint32_t>(Common::PipelineBuildThreads()));
	}
	// Modules move when their program gets another one.
	std::array<std::optional<ShaderModule>, 4> copies;
	for (size_t i = 0; i < stages.size(); i++) {
		if (stages[i] != nullptr) copies[i] = *stages[i];
	}
	const bool track_live = !IsShaderWarmUpActive();
	uint64_t   words      = 0; // Nothing limits the warm-up.
	std::string stages_built;
	if (track_live) {
		for (const auto& stage: copies) {
			if (stage) {
				words += stage->spirv_words;
				stages_built += fmt::format("{} {:016x} ", ShaderRecompiler::StageName(stage->info.stage),
				                            stage->info.shader_hash);
			}
		}
		pipeline.words   = words;
		pipeline.compile = Common::GuestPause::BeginCompile(words, key != nullptr, stages_built);
		BeginLiveShaderCompile();
	}
	const bool optional = words != 0 && key != nullptr && Common::GuestPause::LeavesOutDraws();
	(void)m_build_pool->Submit([this, &pipeline, key, track_live, words, compile = pipeline.compile,
	                            stages_built = std::move(stages_built), copies = std::move(copies)] {
		const auto start = std::chrono::steady_clock::now();
		{
			Common::DebugCounters::ScopedTimer timer(
			    Common::DebugCounters::Counter::PipelinesCreated,
			    Common::DebugCounters::Counter::PipelineCreateNs,
			    Common::DebugCounters::Peak::PipelineCreateNs);
			if (key != nullptr) {
				std::array<const ShaderModule*, 4> modules {};
				for (size_t i = 0; i < modules.size(); i++) {
					modules[i] = copies[i] ? &*copies[i] : nullptr;
				}
				CreatePipelineInternal(m_graphics, pipeline, *key, modules, m_driver_cache);
			} else {
				CreatePipelineInternal(m_graphics, pipeline, *copies[0], m_driver_cache);
			}
		}
		{
			std::scoped_lock lock(m_built_mutex);
			m_built.push_back(key);
		}
		m_any_built.store(true, std::memory_order_release);
		const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
		    std::chrono::steady_clock::now() - start);
		if (track_live) {
			const auto size = Common::GuestPause::Automatic() ? fmt::format("{} words ", words)
			                                                  : std::string {};
			Common::GuestPause::NoteCompile(stages_built + size + "driver",
			                                static_cast<uint32_t>(ms.count()));
			Common::GuestPause::EndCompile(compile);
			EndLiveShaderCompile(static_cast<uint32_t>(ms.count()), true);
		}
		return ms;
	}, words, optional ? &pipeline : nullptr);
}

void PipelineCache::Await(Pipeline& pipeline) {
	if (!pipeline.awaited) {
		pipeline.awaited = true;
		m_build_pool->Await(&pipeline);
		Common::GuestPause::AwaitCompile(pipeline.compile);
	}
}

void PipelineCache::StoreBuilt() {
	std::vector<const GraphicsPipelineKey*> built;
	{
		std::scoped_lock lock(m_built_mutex);
		built.swap(m_built);
		m_any_built.store(false, std::memory_order_relaxed);
	}
	for (const auto* key: built) {
		if (key != nullptr) {
			StorePipeline(*key);
		}
	}
	if (!built.empty()) {
		CheckpointDriverCache();
	}
}

void PipelineCache::FinishBuilds() {
	m_build_pool.reset(); // Its workers do every job first.
	StoreBuilt();
}

void PipelineCache::ReleaseComputeModule(const ShaderModule& module) {
	if (module.module != nullptr) {
		m_graphics.device.destroyShaderModule(std::exchange(module.module, nullptr), nullptr);
	}
}

PipelineCache::Pipeline& PipelineCache::GetComputePipeline(const ShaderComputeInputInfo& input_info) {
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Compute)", profiler::colors::RedA100);

	const auto& module = *input_info.stage.module;

	if (m_any_built.load(std::memory_order_relaxed)) [[unlikely]] {
		StoreBuilt();
	}
	auto*& recent = m_recent_compute[module.id % (g_lookup_tables ? m_recent_compute.size() : 64u)];
	if (recent != nullptr && recent->first == module.id && module.module == nullptr &&
	    g_dispatch_fast) [[likely]] {
		return recent->second;
	}
	auto [iter, inserted] = m_compute_pipelines.try_emplace(module.id);
	auto& pipeline        = iter->second;
	recent                = &*iter;
	if (!inserted) [[likely]] {
		if (module.module != nullptr && pipeline.Ready() != nullptr) [[unlikely]] {
			ReleaseComputeModule(module);
		}
		return pipeline;
	}

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(input_info);
	}

	BuildPipeline(pipeline, nullptr, {&module});
	return pipeline;
}
} // namespace Libs::Graphics
