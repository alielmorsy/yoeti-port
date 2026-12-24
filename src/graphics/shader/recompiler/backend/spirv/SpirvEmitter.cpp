#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"

#include "common/assert.h"
#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInternal.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

namespace {

[[noreturn]] void Fail(const IR::Program& program, const char* reason) {
	EXIT("SPIR-V validation failed: hash=0x%016" PRIx64 " stage=%u reason=%s\n",
	     program.shader_hash, static_cast<unsigned>(program.stage), reason);
	std::abort();
}

// Whether the compute shader has loads that need to see the stores of its own workgroup only. Loads
// that may hit L0 promise no more than those with GLC. Atomics and cache invalidation synchronize
// workgroups, and a wait for stores only releases them, so such shaders keep Coherent buffers.
bool SeesOnlyOwnWorkgroup(const IR::Program& program, const Profile& profile,
                          ShaderStageInputInfo input_info) {
	if (!profile.vulkan_memory_model || program.stage != ShaderType::Compute ||
	    input_info.compute->lds_storage || program.info.uses_gds ||
	    program.has_address_writes || !program.info.images.empty()) {
		return false;
	}
	bool found = false;
	for (const auto* block: program.blocks) {
		for (const auto& inst: *block) {
			const auto op     = inst.GetOpcode();
			const auto access = IR::BufferAccessOf(op);
			if (op == IR::ValueOpcode::DataCacheInvalidate ||
			    op == IR::ValueOpcode::StoreCompletion || access == IR::BufferAccess::Atomic) {
				return false;
			}
			found |= access == IR::BufferAccess::Read &&
			         program.memory_info[inst.Flags<IR::MemoryFlags>().index].workgroup_coherent;
		}
	}
	return found;
}

// Coherent and Volatile make NVIDIA load past L1. Under the Vulkan memory model each access names who
// takes part instead: volatile loads and all stores everyone, other loads the own workgroup.
std::vector<uint32_t> NameObservers(const IR::Program& program, const std::vector<uint32_t>& module,
                                    uint32_t workgroup, uint32_t everyone) {
	std::unordered_map<uint32_t, uint32_t> storage_classes; // Of pointer types.
	std::unordered_map<uint32_t, uint32_t> pointer_types;
	std::vector<uint32_t>                  result(module.begin(), module.begin() + 5);
	result.reserve(module.size() + module.size() / 16u);
	for (size_t at = 5; at < module.size(); at += module[at] >> spv::WordCountShift) {
		const auto* words = &module[at];
		const auto  count = words[0] >> spv::WordCountShift;
		const auto  op    = words[0] & spv::OpCodeMask;
		const auto  decoration = op == spv::OpDecorate         ? words[2]
		                         : op == spv::OpMemberDecorate ? words[3]
		                                                       : spv::DecorationMax;
		if (decoration == spv::DecorationCoherent) continue;
		if (op == spv::OpTypePointer) storage_classes[words[1]] = words[2];
		if (op == spv::OpVariable || op == spv::OpAccessChain || op == spv::OpConvertUToPtr) {
			pointer_types[words[2]] = words[1];
		}
		const auto start = result.size();
		result.insert(result.end(), words, words + count);
		if (op != spv::OpLoad && op != spv::OpStore) continue;
		const bool load          = op == spv::OpLoad;
		const auto mask_word     = load ? 4u : 3u;
		const auto mask          = count > mask_word ? words[mask_word] : 0u;
		const bool is_volatile   = (mask & spv::MemoryAccessVolatileMask) != 0u;
		const auto type          = pointer_types.find(words[load ? 3 : 1]);
		if (type == pointer_types.end()) Fail(program, "access through an unknown pointer");
		const auto storage_class = storage_classes.at(type->second);
		if (storage_class != spv::StorageClassStorageBuffer &&
		    storage_class != spv::StorageClassWorkgroup && !is_volatile) {
			continue;
		}
		if (count == mask_word) result.push_back(0u);
		result[start + mask_word] = mask | spv::MemoryAccessNonPrivatePointerMask |
		                            (load ? spv::MemoryAccessMakePointerVisibleMask
		                                  : spv::MemoryAccessMakePointerAvailableMask);
		const bool own = storage_class == spv::StorageClassWorkgroup || (load && !is_volatile);
		result.push_back(own ? workgroup : everyone);
		result[start] = static_cast<uint32_t>(result.size() - start) << spv::WordCountShift | op;
	}
	return result;
}

} // namespace

std::vector<uint32_t> EmitProgram(IR::Program& program, ShaderStageInputInfo input_info,
                                  IR::PushData::Window push_data, const Profile& profile,
                                  bool emit_debug_info) {
	using namespace Emitter;

	if (!program.srt_plan_complete || !program.resource_tracking_complete ||
	    !program.shader_info_complete) {
		Fail(program, "SPIR-V emitter requires a fully planned native shader program");
	}
	IR::ValidateProgram(program);
	program.bindings = {};
	EmitterState state(program, input_info, profile);
	state.push_data = push_data;
	if (emit_debug_info) {
		char name[64];
		std::snprintf(name, sizeof(name), "rdna2-%016" PRIx64 "-block-byte-pc-plus-one",
		              program.shader_hash);
		state.debug_source = state.builder.AddString(name);
		state.builder.EnableNames();
	}
	const auto* workgroup = ShaderWorkgroupInput(program.stage, input_info);
	// DispatchDirect asks for 32 threads of these two only where lanes 32-63 stay empty. Other small
	// groups keep both halves.
	const bool low_half_only =
	    (program.shader_hash == 0x9ef8d7490c3c2086ull || program.shader_hash == 0x2c38c3b24c35f102ull) &&
	    workgroup != nullptr && workgroup->threads_num[0] == 32u && workgroup->threads_num[1] <= 1u &&
	    workgroup->threads_num[2] <= 1u;
	state.lane_count =
	    workgroup != nullptr && program.wave_size == 64u && workgroup->host_subgroup_size == 32u &&
	    !low_half_only
	        ? 2u
	        : 1u;
	state.workgroup_visibility = SeesOnlyOwnWorkgroup(program, profile, input_info);
	DefineModule(state);
	EmitProgram(state);
	state.builder.AddEntryPoint(ExecutionModelForStage(state.program.stage), state.main_func,
	                            "main", state.interface_variables);

	if (state.workgroup_visibility) {
		const auto workgroup = ConstantU32(state, spv::ScopeWorkgroup);
		const auto everyone  = ConstantU32(state, spv::ScopeQueueFamily);
		return NameObservers(program, state.builder.Build(), workgroup, everyone);
	}
	return state.builder.Build();
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv
