#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"

#include "common/assert.h"
#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInternal.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/WaveHalves.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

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
// takes part instead: loads marked Volatile or NonPrivatePointer and all stores everyone, other loads
// the own workgroup. Accesses that name someone already stay as they are. No shader
// stores to `page_table`, so its loads name nobody and can be merged.
std::vector<uint32_t> NameObservers(const IR::Program& program, const std::vector<uint32_t>& module,
                                    uint32_t workgroup, uint32_t everyone, uint32_t page_table) {
	std::unordered_map<uint32_t, uint32_t> storage_classes; // Of pointer types.
	std::unordered_map<uint32_t, uint32_t> pointer_types;
	std::unordered_set<uint32_t>           read_only;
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
		if (op == spv::OpAccessChain && words[3] == page_table) read_only.insert(words[2]);
		const auto start = result.size();
		result.insert(result.end(), words, words + count);
		if (op != spv::OpLoad && op != spv::OpStore) continue;
		if (op == spv::OpLoad && read_only.contains(words[3])) continue;
		const bool load          = op == spv::OpLoad;
		const auto mask_word     = load ? 4u : 3u;
		const auto mask          = count > mask_word ? words[mask_word] : 0u;
		if ((mask & spv::MemoryAccessMakePointerVisibleMask) != 0u) continue;
		const bool for_everyone  = (mask & (spv::MemoryAccessVolatileMask |
		                                    spv::MemoryAccessNonPrivatePointerMask)) != 0u;
		const auto type          = pointer_types.find(words[load ? 3 : 1]);
		if (type == pointer_types.end()) Fail(program, "access through an unknown pointer");
		const auto storage_class = storage_classes.at(type->second);
		if (storage_class != spv::StorageClassStorageBuffer &&
		    storage_class != spv::StorageClassWorkgroup && !for_everyone) {
			continue;
		}
		if (count == mask_word) result.push_back(0u);
		result[start + mask_word] = mask | spv::MemoryAccessNonPrivatePointerMask |
		                            (load ? spv::MemoryAccessMakePointerVisibleMask
		                                  : spv::MemoryAccessMakePointerAvailableMask);
		const bool own = storage_class == spv::StorageClassWorkgroup || (load && !for_everyone);
		result.push_back(own ? workgroup : everyone);
		result[start] = static_cast<uint32_t>(result.size() - start) << spv::WordCountShift | op;
	}
	return result;
}

// Whether a load or atomic can follow a store. A wave sees its own stores, other subgroups need not.
// shortcut: any two accesses count as the same memory, compare resources if a costly shader needs it.
bool LoadFollowsStore(const IR::BlockList& blocks) {
	std::unordered_set<const IR::Block*> stored; // Blocks a store can come before.
	for (bool changed = true; changed;) {
		changed = false;
		for (const auto* block: blocks) {
			bool open = stored.contains(block);
			for (const auto& inst: *block) {
				const auto op      = inst.GetOpcode();
				const auto buffer  = IR::BufferAccessOf(op);
				const auto address = IR::AddressOpcodeInfoOf(op).access;
				const auto image   = IR::ImageOpcodeInfoOf(op).access;
				const bool atomic =
				    buffer == IR::BufferAccess::Atomic || image == IR::ImageAccess::Atomic;
				if (open &&
				    (atomic || buffer == IR::BufferAccess::Read ||
				     address == IR::AddressAccess::Read || image == IR::ImageAccess::Read ||
				     op == IR::ValueOpcode::BvhIntersect || op == IR::ValueOpcode::Bvh8Intersect)) {
					return true;
				}
				open |= atomic || buffer == IR::BufferAccess::Write ||
				        address == IR::AddressAccess::Write || image == IR::ImageAccess::Write;
			}
			if (!open) continue;
			for (const auto* next: block->ImmSuccessors()) changed |= stored.insert(next).second;
		}
	}
	return false;
}

// Whether the halves of each wave can run as subgroups of their own with the same result: no lane may
// depend on another. LanesIgnoreGrouping judges the branches, as code behind a branch on EXEC can restore
// EXEC or set scalar values for all lanes, and then a half without a live lane would miss it.
bool RunsHalvesAlone(const IR::Program& program, const ShaderWorkgroupInputInfo* workgroup) {
	if (!SplitsWaves() || program.stage != ShaderType::Compute || program.wave_size != 64u ||
	    workgroup == nullptr || workgroup->host_subgroup_size != 32u ||
	    program.dispatcher_fallback) {
		return false;
	}
	const uint64_t x     = std::max(workgroup->threads_num[0], 1u);
	const uint64_t y     = std::max(workgroup->threads_num[1], 1u);
	const uint64_t z     = std::max(workgroup->threads_num[2], 1u);
	const uint64_t total = x * y * z;
	if (total < 64u || total > 1024u || x > 1024u || y > 1024u || z > 64u) {
		return false;
	}
	const auto& info = program.info;
	if (info.uses_lds || info.uses_gds || info.uses_swizzle || info.subgroup_ballot ||
	    info.subgroup_shuffle || info.subgroup_arithmetic || info.subgroup_local_invocation_id ||
	    info.subgroup_barrier || info.compute_derivatives || info.ray_query || info.function_lds) {
		return false;
	}
	using Op = IR::ValueOpcode;
	for (const auto* block: program.blocks) {
		for (const auto& inst: *block) {
			switch (inst.GetOpcode()) {
				case Op::Barrier:
				case Op::Ballot:
				case Op::LiveMask:
				case Op::ReadFirstLane:
				case Op::ReadLane:
				case Op::WriteLane:
				case Op::SubgroupReduceU32:
				case Op::LaneId:
				case Op::DppMoveU32:
				case Op::DppUpdateU32:
				case Op::SwizzleU32:
				case Op::Permlane16U32:
				case Op::PermuteU32:
				case Op::BpermuteU32:
				case Op::DataAppend:
				case Op::DataConsume:
				case Op::MeshAllocate: return false;
				default: break;
			}
		}
	}
	return !LoadFollowsStore(program.blocks) && IR::LanesIgnoreGrouping(program.blocks);
}

} // namespace

bool SplitsWaves() {
	const auto* value = std::getenv("KYTY_WAVE32_CS");
	return value == nullptr || std::strcmp(value, "0") != 0;
}

bool AllowsNativeF16() {
	const auto* value = std::getenv("KYTY_NATIVE_F16");
	return value == nullptr || std::strcmp(value, "0") != 0;
}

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
	// DispatchDirect asks for 32 threads of these only where lanes 32-63 stay empty. Other small groups
	// keep both halves.
	const bool low_half_only =
	    PlacesMeshParticles(program.shader_hash) && workgroup != nullptr &&
	    workgroup->threads_num[0] == 32u && workgroup->threads_num[1] <= 1u &&
	    workgroup->threads_num[2] <= 1u;
	state.lane_count =
	    workgroup != nullptr && program.wave_size == 64u && workgroup->host_subgroup_size == 32u &&
	    !low_half_only && !RunsHalvesAlone(program, workgroup)
	        ? 2u
	        : 1u;
	state.workgroup_visibility = SeesOnlyOwnWorkgroup(program, profile, input_info);
	DefineModule(state);
	EmitProgram(state);
	state.builder.AddEntryPoint(ExecutionModelForStage(state.program.stage), state.main_func,
	                            "main", state.interface_variables);

	// A ray traversal with 51 lookups inlined ran a third slower on NVIDIA; one with 29 did not.
	if (state.bda_pointer_calls > 48) {
		state.builder.SetFunctionControl(state.bda_pointer_function,
		                                 spv::FunctionControlDontInlineMask);
	}

	if (state.workgroup_visibility) {
		const auto workgroup = ConstantU32(state, spv::ScopeWorkgroup);
		const auto everyone  = ConstantU32(state, spv::ScopeQueueFamily);
		return NameObservers(program, state.builder.Build(), workgroup, everyone,
		                     state.bda_pagetable_variable);
	}
	return state.builder.Build();
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv
