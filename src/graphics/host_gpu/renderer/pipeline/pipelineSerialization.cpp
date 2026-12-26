#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include "common/logging/log.h"
#include "common/parallelFor.h"
#include "common/stringUtils.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/presentation/systemOverlay.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/shaderCompiler.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstring>
#include <fmt/format.h>
#include <mutex>
#include <optional>
#include <ranges>
#include <spirv/unified1/spirv.hpp>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <xxhash.h>
#include <zstd.h>

// The shader store: a header, then zstd-compressed records of everything a run created first.
// Records are only appended, so a store cut short by a crash keeps every complete record.
// The shader list has the same records without a header, but holds what modules are compiled from
// instead of the modules, so it outlives changes to the recompiler and to the store.
namespace Libs::Graphics {

namespace {

using ShaderRecompiler::IR::IoAll;
using ShaderRecompiler::IR::Reader;
using ShaderRecompiler::IR::Writer;

enum class Record : uint8_t { Module, GraphicsPipeline, TessellationLayout, ModuleInputs };

// Precedes each record's zstd frame.
struct Frame {
	uint32_t compressed_size = 0;
	uint32_t raw_size        = 0;
	uint64_t checksum        = 0; // XXH3 of the compressed bytes.
};

// Explicit shader-store format version so unrelated rebuilds do not wipe cached shaders.
// Bump when serialized record layouts or ShaderRecompiler IR serialization changes, and when the
// same guest shader gives other SPIR-V or another resource plan: the store holds both.
constexpr uint64_t kShaderStoreVersion = 20;

// What every record depends on besides its own fields.
std::vector<uint8_t> StoreHeader(const GraphicContext& graphics) {
	Writer header;
	IoAll(header, kShaderStoreVersion, SpirvProfile(graphics),
	      graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize,
	      ShaderRecompiler::Spirv::SplitsWaves());
	return std::move(header.bytes);
}

// Record fields, shared by writing and reading.
template <class S, class Key> void IoKey(S& io, Key& key) {
	auto& [stage, hash, user_data_count, static_state] = key;
	IoAll(io, stage, hash, user_data_count, static_state);
}

template <class S, class Module> void IoModule(S& io, Module& stage) {
	// The handle and the word count come from the SPIR-V; stored programs have no function code.
	auto& [id, handle, info, specialization, specialization_hash, function_code, spirv_words,
	       rect_parameters, mesh_task, listed] = stage;
	IoAll(io, id, info, specialization, rect_parameters, mesh_task);
}

template <class S, class Inputs> void IoInputs(S& io, Inputs& inputs) {
	IoAll(io, inputs.id, inputs.stage, inputs.hash, inputs.user_data_count, inputs.code,
	      inputs.back_code, inputs.resource_counts, inputs.specialization, inputs.push_data);
	switch (inputs.stage) {
		case ShaderType::Pixel: IoAll(io, inputs.pixel); break;
		case ShaderType::Compute: IoAll(io, inputs.compute); break;
		default: IoAll(io, inputs.vertex); break;
	}
}

// Equal for listed inputs that give interchangeable modules, whatever build listed them under which
// id. Nothing for a record that no build wrote.
template <class Inputs> std::optional<uint64_t> InputsIdentity(const Inputs& inputs) {
	std::vector<uint32_t> static_state;
	switch (inputs.stage) {
		case ShaderType::Pixel:
			if (inputs.pixel.input_num > std::size(inputs.pixel.interpolator_settings)) return {};
			BuildStageStaticKey(inputs.pixel, static_state);
			break;
		case ShaderType::Compute: BuildStageStaticKey(inputs.compute, static_state); break;
		default:
			if (inputs.vertex.resources_num < 0 ||
			    inputs.vertex.resources_num > ShaderVertexInputInfo::RES_MAX) return {};
			BuildStageStaticKey(inputs.vertex, static_state);
			break;
	}
	Writer bytes;
	IoAll(bytes, inputs.stage, inputs.hash, inputs.user_data_count, static_state, inputs.push_data,
	      ShaderRecompiler::IR::HashSpecialization(inputs.specialization));
	return XXH3_64bits(bytes.bytes.data(), bytes.bytes.size());
}

// Drops what older builds made variants of and this one does not.
void UpdateSpecialization(ShaderRecompiler::IR::ResourceSpecialization& specialization) {
	const auto& native = ShaderRecompiler::IR::g_native_srgb_views;
	for (auto& image: specialization.images) {
		image.skip_degamma = false;
		if ((image.srgb_decode == Prospero::BufferFormat::k8Srgb && native.r8) ||
		    (image.srgb_decode == Prospero::BufferFormat::k8_8Srgb && native.r8g8)) {
			image.srgb_decode = Prospero::BufferFormat::kInvalid;
		}
	}
}

std::vector<uint8_t> PipelineRecord(const GraphicsPipelineKey& key) {
	Writer record;
	IoAll(record, Record::GraphicsPipeline);
	record.Raw(&key, sizeof(key));
	return std::move(record.bytes);
}

std::vector<uint8_t> LayoutRecord(uint64_t key, const ShaderTessellationInputInfo& layout) {
	Writer record;
	IoAll(record, Record::TessellationLayout, key, layout);
	return std::move(record.bytes);
}

// Reads a whole file; a missing one is empty. False if it exists but was not read completely.
bool ReadBytes(const std::filesystem::path& path, std::vector<uint8_t>& bytes) {
	if (!Common::File::IsFileExisting(path)) {
		return true;
	}
	Common::File file;
	if (!file.Open(path, Common::File::Mode::Read)) {
		return false;
	}
	bytes.resize(file.Size());
	uint32_t read = 0;
	file.Read(bytes.data(), static_cast<uint32_t>(bytes.size()), &read);
	const bool complete = read == bytes.size();
	bytes.resize(read);
	return complete;
}

// Unpacks the first record into `raw` and returns its size in the file, or 0 if it is damaged.
size_t ReadFrame(std::span<const uint8_t> records, std::vector<uint8_t>& raw) {
	// Far above any record; bounds what a damaged size can allocate.
	constexpr uint32_t MaxRecordSize = 256u << 20u;
	Frame              frame;
	if (records.size() < sizeof(frame)) {
		return 0;
	}
	std::memcpy(&frame, records.data(), sizeof(frame));
	if (records.size() - sizeof(frame) < frame.compressed_size || frame.raw_size > MaxRecordSize) {
		return 0;
	}
	const auto compressed = records.subspan(sizeof(frame), frame.compressed_size);
	if (XXH3_64bits(compressed.data(), compressed.size()) != frame.checksum ||
	    ZSTD_getFrameContentSize(compressed.data(), compressed.size()) != frame.raw_size) {
		return 0;
	}
	raw.resize(frame.raw_size);
	if (ZSTD_decompress(raw.data(), raw.size(), compressed.data(), compressed.size()) != raw.size()) {
		return 0;
	}
	return sizeof(frame) + compressed.size();
}

} // namespace

void ShaderStoreWriter::Open(const std::filesystem::path& path, std::span<const uint8_t> header,
                             uint64_t kept) {
	Common::File::CreateDirectories(path.parent_path());
	if (kept == 0) {
		if (m_file.Create(path)) {
			m_file.Write(header.data(), static_cast<uint32_t>(header.size()));
		}
	} else if (m_file.Open(path, Common::File::Mode::ReadWrite)) {
		m_file.Truncate(kept);
		m_file.Seek(kept);
	}
}

ShaderStoreWriter::ShaderStoreWriter() {
	m_thread = std::jthread([this](std::stop_token stop) {
		std::unique_lock lock(m_mutex);
		// Once stop is requested the wait returns false only when the queue is empty.
		while (m_ready.wait(lock, stop, [this] { return !m_jobs.empty(); })) {
			const auto job = std::move(m_jobs.front());
			m_jobs.pop();
			lock.unlock();
			job();
			lock.lock();
		}
	});
}

void ShaderStoreWriter::Append(std::vector<uint8_t>&& record) {
	Post([this, record = std::move(record)] {
		std::vector<uint8_t> bytes(sizeof(Frame) + ZSTD_compressBound(record.size()));
		const auto size = ZSTD_compress(bytes.data() + sizeof(Frame), bytes.size() - sizeof(Frame),
		                                record.data(), record.size(), 3);
		EXIT_IF(ZSTD_isError(size));
		const Frame frame {.compressed_size = static_cast<uint32_t>(size),
		                   .raw_size        = static_cast<uint32_t>(record.size()),
		                   .checksum        = XXH3_64bits(bytes.data() + sizeof(Frame), size)};
		std::memcpy(bytes.data(), &frame, sizeof(frame));
		// A failed write leaves a partial record; the next run drops it and everything after it.
		m_file.Write(bytes.data(), static_cast<uint32_t>(sizeof(Frame) + size));
	});
}

void ShaderStoreWriter::Post(Common::UniqueFunction<void>&& job) {
	{
		std::scoped_lock lock(m_mutex);
		m_jobs.push(std::move(job));
	}
	m_ready.notify_one();
}

void PipelineCache::WarmUp(const std::filesystem::path& path, std::stop_token stop) {
	if (path.empty() && m_shader_list_path.empty()) {
		return;
	}
	struct WarmUpActiveGuard {
		explicit WarmUpActiveGuard(uint32_t threads) { SetShaderWarmUpActive(true, threads); }
		~WarmUpActiveGuard() { SetShaderWarmUpActive(false, 0); }
		WarmUpActiveGuard(const WarmUpActiveGuard&)            = delete;
		WarmUpActiveGuard& operator=(const WarmUpActiveGuard&) = delete;
	};
	const auto threads = static_cast<uint32_t>(Common::ParallelThreads());
	WarmUpActiveGuard active_guard(threads);

	const auto start = std::chrono::steady_clock::now();
	if (!path.empty()) {
		const auto header = StoreHeader(m_graphics);
		SetShaderWarmUpPhase(ShaderWarmUpPhase::ReadingCache);
		std::vector<uint8_t> bytes;
		(void)ReadBytes(path, bytes);
		SetShaderWarmUpFileBytes(bytes.size());
		Log::WriteToConsoleAndLog(fmt::format(
		    "Shader cache: compiling shaders and pipelines from {} ({:.1f} MB) with {} threads\n",
		    Common::PathToString(path), static_cast<double>(bytes.size()) / 1'000'000.0, threads));
		auto       records  = std::span<const uint8_t>(bytes);
		const bool reusable = records.size() >= header.size() &&
		                      std::ranges::equal(records.first(header.size()), header);
		if (reusable) {
			SetShaderWarmUpPhase(ShaderWarmUpPhase::LoadingModules);
			records              = records.subspan(header.size());
			uint32_t record_step = 0;
			while (!stop.stop_requested() && LoadRecord(records)) {
				if ((++record_step & 31u) == 0u) {
					SetShaderWarmUpLoadedCounts(static_cast<uint32_t>(m_program_cache.size()),
					                            record_step);
				}
			}
		}
		if (stop.stop_requested()) {
			Log::WriteToConsoleAndLog("Shader cache: warmup cancelled during load\n");
			return;
		}
		// A damaged record ends the store; the records before it stay.
		m_store.Open(path, header, reusable ? bytes.size() - records.size() : 0);
	}
	std::vector<const GraphicsPipelineKey*> listed_pipelines;
	if (!m_shader_list_path.empty()) {
		listed_pipelines = LoadShaderList(stop);
	}

	DropServedModules();
	MergeListedModules(stop);
	const auto modules = MapModules();
	SetShaderWarmUpLoadedCounts(static_cast<uint32_t>(m_program_cache.size()),
	                            static_cast<uint32_t>(modules.size() - 1));
	// Names the pipelines that hold up a rebuild. The log takes one writer at a time.
	std::mutex slow_mutex;
	const auto log_slow = [&](std::chrono::steady_clock::time_point job_start, const char* stage,
	                          uint64_t hash, uint64_t id) {
		const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
		                    std::chrono::steady_clock::now() - job_start)
		                    .count();
		if (ms >= 10000) {
			std::scoped_lock lock(slow_mutex);
			Log::WriteToConsoleAndLog(fmt::format(
			    "Shader cache: slow {} pipeline, shader 0x{:016x} module {}, {} ms\n", stage, hash,
			    id, ms));
		}
	};
	std::vector<Common::UniqueFunction<void>> jobs;
	jobs.reserve(m_graphics_pipelines.size() + modules.size());
	for (auto& node: m_graphics_pipelines) {
		jobs.emplace_back([this, &modules, &node, &log_slow] {
			const auto job_start = std::chrono::steady_clock::now();
			if (CreateGraphicsPipeline(node.second, node.first, modules)) {
				const auto* last = modules.at(node.first.stage_ids.back());
				log_slow(job_start, "graphics", last != nullptr ? last->info.shader_hash : 0,
				         node.first.stage_ids.back());
			}
		});
	}
	// A compute pipeline depends only on its module.
	for (const auto* module: modules | std::views::values) {
		if (module != nullptr && module->info.stage == ShaderType::Compute) {
			jobs.emplace_back([this, module, &log_slow,
			                   &pipeline = m_compute_pipelines[module->id]] {
				const auto job_start = std::chrono::steady_clock::now();
				CreatePipelineLayouts(m_graphics, pipeline, {&module, 1});
				CreatePipelineInternal(m_graphics, pipeline, *module, m_driver_cache);
				log_slow(job_start, "compute", module->info.shader_hash, module->id);
			});
		}
	}
	SetShaderWarmUpPhase(ShaderWarmUpPhase::CompilingPipelines);
	SetShaderWarmUpPipelineCounts(0, static_cast<uint32_t>(jobs.size()));
	Common::ParallelFor(jobs.size(), [&](size_t i) {
		if (stop.stop_requested()) {
			return;
		}
		jobs[i]();
		IncrementShaderWarmUpPipelinesDone();
	});
	for (const auto* module: modules | std::views::values) {
		if (module != nullptr && module->info.stage == ShaderType::Compute &&
		    m_compute_pipelines[module->id].pipeline != nullptr) {
			ReleaseComputeModule(*module);
		}
	}
	for (const auto* key: listed_pipelines) {
		if (m_graphics_pipelines.at(*key).pipeline != nullptr) {
			StorePipeline(*key);
		}
	}
	// A key with a stage missing from the store keeps no pipeline.
	std::erase_if(m_graphics_pipelines,
	              [](const auto& entry) { return entry.second.pipeline == nullptr; });
	if (!stop.stop_requested() &&
	    (!m_graphics_pipelines.empty() || !m_compute_pipelines.empty())) {
		SetShaderWarmUpPhase(ShaderWarmUpPhase::SavingCache);
		// Everything was built anew, which can take many minutes: a crash must not cost that again.
		if (m_driver_cache_size == 0) m_next_driver_cache_save = {};
		CheckpointDriverCache();
	}
	std::string split_waves;
	for (const auto hash: m_split_waves) split_waves += fmt::format(" 0x{:016x}", hash);
	Log::WriteToConsoleAndLog(fmt::format(
	    "Compute waves as two subgroups (KYTY_WAVE32_CS): {}, shader cache {}, {} shaders:{}\n",
	    ShaderRecompiler::Spirv::SplitsWaves() ? "on" : "off", Common::PathToString(path),
	    m_split_waves.size(), split_waves));
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: {} {} programs, {} modules, {} pipelines in {} ms\n",
	    stop.stop_requested() ? "cancelled after" : "loaded",
	    m_program_cache.size(), modules.size() - 1,
	    m_graphics_pipelines.size() + m_compute_pipelines.size(),
	    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
	                                                          start)
	        .count()));
}

std::vector<const GraphicsPipelineKey*> PipelineCache::LoadShaderList(std::stop_token stop) {
	const auto start = std::chrono::steady_clock::now();
	const auto name  = Common::PathToString(m_shader_list_path);
	SetShaderWarmUpPhase(ShaderWarmUpPhase::ReadingCache);
	std::vector<uint8_t> bytes;
	if (!ReadBytes(m_shader_list_path, bytes)) {
		// Opening it for writing would start it over.
		Log::WriteToConsoleAndLog(fmt::format("Shader list: cannot read {}, disabled\n", name));
		return {};
	}
	SetShaderWarmUpFileBytes(bytes.size());
	SetShaderWarmUpPhase(ShaderWarmUpPhase::LoadingModules);
	const auto                              loaded = MapModules();
	std::vector<ModuleInputs>               missing;
	std::vector<GraphicsPipelineKey>        listed_keys;
	std::vector<const GraphicsPipelineKey*> pipelines;
	// Another build may give a listed module another id. The pipelines find it by what it was made of:
	// the identity of each listed id, and the module that there is for each identity.
	std::unordered_map<uint64_t, uint64_t>  identities, current;
	std::unordered_set<ProgramKey, ProgramKeyHash> sources;
	uint32_t                                found = 0, cached = 0, skipped = 0;
	auto                                    records = std::span<const uint8_t>(bytes);
	std::vector<uint8_t>                    raw;
	while (const auto size = ReadFrame(records, raw)) {
		if (stop.stop_requested()) {
			return pipelines;
		}
		records = records.subspan(size);
		found++;
		Reader     reader {raw};
		auto       type     = Record::Module;
		const auto complete = [&] { return reader.ok && reader.bytes.empty(); };
		IoAll(reader, type);
		// An intact record this build cannot use stays in the file.
		switch (type) {
			case Record::ModuleInputs: {
				ModuleInputs inputs;
				IoInputs(reader, inputs);
				UpdateSpecialization(inputs.specialization);
				if (complete() && inputs.stage == ShaderType::Compute) {
					ProgramKey key {.stage           = inputs.stage,
					                .hash            = inputs.hash,
					                .user_data_count = inputs.user_data_count};
					BuildStageStaticKey(inputs.compute, key.static_state);
					if (sources.insert(key).second) m_listed_sources.push_back({std::move(key), inputs});
				}
				const auto identity = complete() ? InputsIdentity(inputs) : std::nullopt;
				if (identity) identities.emplace(inputs.id, *identity);
				if (!identity) {
					skipped++;
				} else if (loaded.contains(inputs.id)) {
					m_listed.insert(inputs.id);
					current.insert_or_assign(*identity, inputs.id);
					cached++;
				} else if (!m_listed.insert(inputs.id).second) {
					cached++;
				} else {
					missing.push_back(std::move(inputs));
				}
				break;
			}
			case Record::GraphicsPipeline: {
				GraphicsPipelineKey key;
				reader.Raw(&key, sizeof(key));
				if (!complete() || key.rendering.color_count > RENDER_COLOR_ATTACHMENTS_MAX ||
				    key.vertex_input.binding_count > ShaderVertexInputInfo::RES_MAX ||
				    key.vertex_input.attribute_count > ShaderVertexInputInfo::RES_MAX) {
					skipped++;
					break;
				}
				m_listed.insert(GraphicsPipelineKeyHash {}(key));
				listed_keys.push_back(key);
				break;
			}
			case Record::TessellationLayout: {
				uint64_t                    key = 0;
				ShaderTessellationInputInfo layout;
				IoAll(reader, key, layout);
				if (!complete()) {
					skipped++;
					break;
				}
				cached++; // Needs no rebuild.
				m_listed.insert(key);
				if (m_tess_layouts.try_emplace(key, layout).second) {
					StoreLayout(key, layout);
				}
				break;
			}
			default: skipped++; break;
		}
	}
	// A damaged record ends the list; the records before it stay.
	m_list = std::make_unique<ShaderStoreWriter>();
	m_list->Open(m_shader_list_path, {}, bytes.size() - records.size());
	if (!*m_list) {
		m_list.reset();
		Log::WriteToConsoleAndLog(fmt::format("Shader list: cannot write {}\n", name));
	}
	// Modules from the store join on their first use, which has their guest code.
	for (const auto& key: m_graphics_pipelines | std::views::keys) {
		ListPipeline(key);
	}
	for (const auto& [key, layout]: m_tess_layouts) {
		ListLayout(key, layout);
	}

	// Of records with the same identity one is enough.
	std::unordered_set<uint64_t> building;
	cached += static_cast<uint32_t>(std::erase_if(missing, [&](const ModuleInputs& inputs) {
		const auto identity = identities.at(inputs.id);
		return current.contains(identity) || !building.insert(identity).second;
	}));

	SetShaderWarmUpPhase(ShaderWarmUpPhase::RebuildingShaders);
	SetShaderWarmUpPipelineCounts(0, static_cast<uint32_t>(missing.size()));
	std::vector<std::optional<RebuiltModule>> results(missing.size());
	Common::ParallelFor(missing.size(), [&](size_t i) {
		if (stop.stop_requested()) {
			return;
		}
		auto inputs = missing[i];
		inputs.id   = 0; // The id may be another one now.
		results[i]  = RebuildModule(std::move(inputs));
		IncrementShaderWarmUpPipelinesDone();
	});
	uint32_t                     rebuilt = 0, renamed = 0;
	std::unordered_set<uint64_t> added;
	for (size_t i = 0; i < results.size(); ++i) {
		auto& result = results[i];
		if (!result) {
			skipped++;
			continue;
		}
		rebuilt++;
		auto& [key, resource_plan, compiled] = *result;
		const auto id                        = compiled.module.id;
		current.insert_or_assign(identities.at(missing[i].id), id);
		if (id != missing[i].id) {
			// Listed under its new id as well, so that the next start finds it in the store.
			renamed++;
			missing[i].id = id;
			m_listed.erase(id); // Two records may become one module; each needs its entry.
			ListInputs(missing[i]);
		}
		if (loaded.contains(id) || !added.insert(id).second) {
			m_graphics.device.destroyShaderModule(compiled.module.module, nullptr);
			continue;
		}
		const auto [entry, inserted]         = m_program_cache.try_emplace(std::move(key));
		auto& program                        = entry->second;
		if (inserted) {
			program.resource_plan = std::move(resource_plan);
		}
		StoreModule(entry->first, program, compiled.module, compiled.spirv);
		program.modules.push_back(std::move(compiled.module));
	}
	for (auto& key: listed_keys) {
		for (auto& id: key.stage_ids) {
			const auto identity = loaded.contains(id) ? identities.end() : identities.find(id);
			if (identity == identities.end()) continue;
			if (const auto module = current.find(identity->second); module != current.end()) id = module->second;
		}
		if (m_names_motion_target) key.NameMotionTarget();
		const auto [entry, inserted] = m_graphics_pipelines.try_emplace(key);
		if (inserted) {
			pipelines.push_back(&entry->first);
		} else {
			cached++;
		}
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader list: {} records in {}, {} already cached, {} shaders rebuilt ({} under a new id), {} "
	    "skipped, {} pipelines to build, {} ms{}\n",
	    found, name, cached, rebuilt, renamed, skipped, pipelines.size(),
	    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
	                                                          start)
	        .count(),
	    stop.stop_requested() ? " (cancelled)" : ""));
	return pipelines;
}

bool PipelineCache::LoadRecord(std::span<const uint8_t>& records) {
	std::vector<uint8_t> raw;
	const auto           size = ReadFrame(records, raw);
	if (size == 0) {
		return false;
	}
	Reader     reader {raw};
	auto       type     = Record::Module;
	const auto complete = [&] { return reader.ok && reader.bytes.empty(); };
	IoAll(reader, type);
	switch (type) {
		case Record::Module: {
			ProgramKey            key;
			std::vector<uint8_t>  plan;
			ShaderModule          module;
			std::vector<uint32_t> spirv;
			IoKey(reader, key);
			IoAll(reader, plan);
			IoModule(reader, module);
			IoAll(reader, spirv);
			if (!complete()) {
				return false;
			}
			const auto [program, inserted] = m_program_cache.try_emplace(std::move(key));
			if (inserted &&
			    !ShaderRecompiler::IR::LoadResourcePlan(plan, program->second.resource_plan)) {
				m_program_cache.erase(program);
				return false;
			}
			module.module              = CompileSPV(spirv, m_graphics.device);
			module.spirv_words         = spirv.size();
			module.specialization_hash = ShaderRecompiler::IR::HashSpecialization(module.specialization);
			NoteSplitWaves(module, spirv);
			program->second.modules.push_back(std::move(module));
			break;
		}
		case Record::GraphicsPipeline: {
			GraphicsPipelineKey key;
			reader.Raw(&key, sizeof(key));
			if (!complete()) {
				return false;
			}
			if (m_names_motion_target) key.NameMotionTarget();
			// WarmUp creates the pipeline once every record is loaded.
			m_graphics_pipelines.try_emplace(key);
			break;
		}
		case Record::TessellationLayout: {
			uint64_t                    key = 0;
			ShaderTessellationInputInfo layout;
			IoAll(reader, key, layout);
			if (!complete()) {
				return false;
			}
			m_tess_layouts.try_emplace(key, layout);
			break;
		}
		default: return false;
	}
	records = records.subspan(size);
	return true;
}

// Two halves in one thread always declare the ballot capability, a half of its own never does.
void PipelineCache::NoteSplitWaves(const ShaderModule& module, std::span<const uint32_t> spirv) {
	if (module.info.stage != ShaderType::Compute || module.info.wave_size != 64u ||
	    m_graphics.subgroup_size != 32u) {
		return;
	}
	for (size_t at = 5; at + 1 < spirv.size() && (spirv[at] & spv::OpCodeMask) == spv::OpCapability;
	     at += spirv[at] >> spv::WordCountShift) {
		if (spirv[at + 1] == spv::CapabilityGroupNonUniformBallot) return;
	}
	if (m_split_waves.insert(module.info.shader_hash).second && !IsShaderWarmUpActive()) {
		LOGF("Compute waves as two subgroups: also shader 0x%016" PRIx64 "\n",
		     module.info.shader_hash);
	}
}

// Records are encoded here, since programs and modules change later.
void PipelineCache::StoreModule(const ProgramKey& key, const Program& program,
                                const ShaderModule& module, const std::vector<uint32_t>& spirv) {
	NoteSplitWaves(module, spirv);
	if (!m_store) {
		return;
	}
	Writer record;
	IoAll(record, Record::Module);
	IoKey(record, key);
	IoAll(record, ShaderRecompiler::IR::SaveResourcePlan(program.resource_plan));
	IoModule(record, module);
	IoAll(record, spirv);
	m_store.Append(std::move(record.bytes));
}

void PipelineCache::StorePipeline(const GraphicsPipelineKey& key) {
	ListPipeline(key);
	if (m_store) {
		m_store.Append(PipelineRecord(key));
	}
}

void PipelineCache::StoreLayout(uint64_t key, const ShaderTessellationInputInfo& layout) {
	ListLayout(key, layout);
	if (m_store) {
		m_store.Append(LayoutRecord(key, layout));
	}
}

void PipelineCache::ListInputs(const ModuleInputs& inputs) {
	if (m_list != nullptr && m_listed.insert(inputs.id).second) {
		Writer record;
		IoAll(record, Record::ModuleInputs);
		IoInputs(record, inputs);
		m_list->Append(std::move(record.bytes));
	}
}

void PipelineCache::ListPipeline(const GraphicsPipelineKey& key) {
	if (m_list != nullptr && m_listed.insert(GraphicsPipelineKeyHash {}(key)).second) {
		m_list->Append(PipelineRecord(key));
	}
}

void PipelineCache::ListLayout(uint64_t key, const ShaderTessellationInputInfo& layout) {
	if (m_list != nullptr && m_listed.insert(key).second) {
		m_list->Append(LayoutRecord(key, layout));
	}
}

void PipelineCache::MergeListedModules(std::stop_token stop) {
	using Specialization = ShaderRecompiler::IR::ResourceSpecialization;
	auto                      sources = std::exchange(m_listed_sources, {});
	std::vector<ModuleInputs> merges;
	for (auto& [key, inputs]: sources) {
		const auto found = m_program_cache.find(key);
		// Two variants are both compiled already; from three on, more combinations are likely.
		if (found == m_program_cache.end() || found->second.modules.size() < 3u ||
		    found->second.call_source != nullptr) {
			continue;
		}
		const auto& [program_key, program] = *found;
		std::vector<const Specialization*> variants;
		for (const auto& module: program.modules) {
			variants.push_back(&module.specialization);
		}
		// Shapes come from the variant with the fewest empty buffers. The order does not depend on
		// that of the records, so that every start gives the same module.
		const auto empty = [](const Specialization* variant) {
			return std::ranges::count_if(variant->buffers, [](const auto& buffer) {
				return buffer.zero_stride_oob || buffer.scalar_empty;
			});
		};
		std::ranges::sort(variants, {}, [&](const Specialization* variant) {
			ShaderRecompiler::IR::Writer bytes;
			IoAll(bytes, *variant);
			return std::pair {empty(variant), XXH3_64bits(bytes.bytes.data(), bytes.bytes.size())};
		});
		// Only for shaders that select textures by material: the rules for Ghost of Yotei would build
		// others anew without need, some of which take the driver minutes.
		const bool materials =
		    m_shader_list_path.filename().string().starts_with("PPSA26344") && // Named after its game.
		    std::ranges::any_of(variants, [](const Specialization* variant) {
			    return std::ranges::any_of(variant->images, [](const auto& image) {
				    return image.indirect_search_iterations != 0u &&
				           image.indirect_search_iterations != ShaderRecompiler::IR::ImageResource::EitherDimension;
			    });
		    });
		auto merged = *variants.front();
		ShaderRecompiler::IR::MergeSpecializations(program.resource_plan, std::span(variants).subspan(1),
		                                           nullptr, merged, materials);
		// A module that already serves the merged variant is the merged one of an earlier start.
		if (std::ranges::any_of(variants, [&](const Specialization* variant) {
			    return ShaderRecompiler::IR::ServesSpecialization(program.resource_plan, *variant, merged,
			                                                      nullptr);
		    })) {
			continue;
		}
		inputs.id             = 0;
		inputs.specialization = std::move(merged);
		merges.push_back(std::move(inputs));
	}
	std::vector<std::optional<RebuiltModule>> results(merges.size());
	Common::ParallelFor(merges.size(), [&](size_t i) {
		if (!stop.stop_requested()) results[i] = RebuildModule(merges[i]);
	});
	uint32_t merged = 0;
	for (size_t i = 0; i < merges.size(); ++i) {
		if (!results[i]) {
			continue;
		}
		auto& compiled = results[i]->compiled;
		auto& program  = m_program_cache.at(results[i]->key);
		StoreModule(results[i]->key, program, compiled.module, compiled.spirv);
		merges[i].id = compiled.module.id;
		ListInputs(merges[i]);
		program.modules.push_back(std::move(compiled.module));
		merged++;
	}
	Log::WriteToConsoleAndLog(fmt::format("Shader list: merged the variants of {} compute shaders\n", merged));
	DropServedModules();
}

void PipelineCache::DropServedModules() {
	uint32_t dropped = 0;
	for (auto& [key, program]: m_program_cache) {
		if (key.stage != ShaderType::Compute || program.call_source != nullptr) {
			continue;
		}
		auto& modules = program.modules;
		for (size_t i = 0; i < modules.size();) {
			const auto& module = modules[i];
			if (std::ranges::none_of(modules, [&](const ShaderModule& other) {
				    return &other != &module && ShaderRecompiler::IR::ServesSpecialization(
				                                    program.resource_plan, other.specialization,
				                                    module.specialization, nullptr);
			    })) {
				i++;
				continue;
			}
			m_graphics.device.destroyShaderModule(module.module, nullptr);
			modules.erase(modules.begin() + static_cast<ptrdiff_t>(i));
			dropped++;
		}
	}
	Log::WriteToConsoleAndLog(
	    fmt::format("Shader cache: {} compute modules are served by others\n", dropped));
}

PipelineCache::ModuleMap PipelineCache::MapModules() const {
	ModuleMap modules {{0, nullptr}};
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
			modules.emplace(module.id, &module);
		}
	}
	return modules;
}

bool PipelineCache::CreateGraphicsPipeline(Pipeline& pipeline, const GraphicsPipelineKey& key,
                                           const ModuleMap& modules) {
	std::array<const ShaderModule*, 4> stages {};
	for (size_t i = 0; i < stages.size(); i++) {
		const auto found = modules.find(key.stage_ids[i]);
		if (found == modules.end()) {
			return false;
		}
		stages[i] = found->second;
	}
	CreatePipelineLayouts(m_graphics, pipeline, stages);
	CreatePipelineInternal(m_graphics, pipeline, key, stages, m_driver_cache);
	return true;
}

} // namespace Libs::Graphics
