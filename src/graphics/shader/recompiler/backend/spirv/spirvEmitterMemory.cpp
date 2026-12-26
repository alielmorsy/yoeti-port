#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <set>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

uint32_t AndCondition(EmitterState& state, uint32_t lhs, uint32_t rhs) {
	return Binary(state, spv::OpLogicalAnd, TypeBool(state), lhs, rhs);
}

uint32_t EmitDsMaskedLaneRead(EmitterState& state, uint32_t source, uint32_t target,
                              uint32_t exec) {
	if (state.lane_count == 2) {
		target = Binary(state, spv::OpBitwiseAnd, TypeU32(state), target, ConstantU32(state, 31));
	}
	const auto shuffled = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, TypeU32(state), shuffled,
	                          ConstantU32(state, spv::ScopeSubgroup), source, target);
	const auto source_exec = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, TypeBool(state), source_exec,
	                          ConstantU32(state, spv::ScopeSubgroup), exec, target);
	const auto source_active =
	    AndCondition(state, source_exec, EmitSubgroupLaneActiveBool(state, target));
	return Select(state, TypeU32(state), source_active, shuffled, ConstantU32(state, 0));
}

struct BufferAddress {
	uint32_t offset;
	uint32_t byte;
};

BufferAddress CalculateBufferAddress(EmitterState& state, uint32_t index, uint32_t offset,
                                     uint32_t soffset, uint32_t immediate, uint32_t stride,
                                     uint32_t swizzle, uint32_t index_stride) {
	const auto zero = ConstantU32(state, 0);
	const auto one  = ConstantU32(state, 1);
	const auto add = [&](uint32_t lhs, uint32_t rhs) {
		return lhs == zero ? rhs : rhs == zero ? lhs
		                                      : Binary(state, spv::OpIAdd, TypeU32(state), lhs, rhs);
	};
	const auto mul = [&](uint32_t lhs, uint32_t rhs) {
		return lhs == zero || rhs == zero ? zero
		       : lhs == one              ? rhs
		       : rhs == one              ? lhs
		                                 : Binary(state, spv::OpIMul, TypeU32(state), lhs, rhs);
	};
	if (immediate != 0u) {
		offset = add(offset, ConstantU32(state, immediate));
	}
	auto address = add(mul(index, stride), offset);
	const auto swizzled = [&]() {
		const auto index_shift =
		    Binary(state, spv::OpIAdd, TypeU32(state), index_stride, ConstantU32(state, 3));
		const auto indices = Binary(state, spv::OpShiftLeftLogical, TypeU32(state),
		                            ConstantU32(state, 1), index_shift);
		const auto index_msb =
		    Binary(state, spv::OpShiftRightLogical, TypeU32(state), index, index_shift);
		const auto index_lsb =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), index,
		           Binary(state, spv::OpISub, TypeU32(state), indices, ConstantU32(state, 1)));
		const auto offset_msb =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), offset, ConstantU32(state, ~3u));
		const auto offset_lsb =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), offset, ConstantU32(state, 3u));
		const auto msb = mul(add(mul(index_msb, stride), offset_msb), indices);
		const auto lsb = add(Binary(state, spv::OpShiftLeftLogical, TypeU32(state), index_lsb,
		                            ConstantU32(state, 2u)), offset_lsb);
		return add(msb, lsb);
	};
	if (swizzle != 0u) {
		// Most V#s known at run time only are linear: branch around the arithmetic, which loads nothing.
		address = state.linear_indirect || swizzle == ConstantBool(state, true)
		              ? EmitValueOrDefaultIfCondition(state, swizzle, TypeU32(state), address, swizzled)
		              : Select(state, TypeU32(state), swizzle, swizzled(), address);
	}
	return {offset, add(address, soffset)};
}

uint32_t BufferLane(EmitterState& state) {
	return Binary(state, spv::OpBitwiseAnd, TypeU32(state), EmitSubgroupLocalInvocationId(state),
	              ConstantU32(state, 63));
}

uint32_t BufferByteAddress(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem) {
	auto&      state  = ctx.state;
	const auto packed = StorageBufferPackedStride(state, mem);
	const auto stride = packed & 0x3fffu;
	auto       index  = ctx.Arg(inst, 1);
	if ((packed & (1u << 20u)) != 0u) {
		index = Binary(state, spv::OpIAdd, TypeU32(state), index, BufferLane(state));
	}
	const bool swizzle = stride != 0u && (packed & (1u << 14u)) != 0u;
	const auto factor =
	    packed == IR::BufferResource::RuntimeStride
	        ? state.memory_byte_strides[state.program.info.buffers[mem.resource].descriptor_index]
	        : ConstantU32(state, stride);
	return CalculateBufferAddress(state, index, ctx.Arg(inst, 2), ctx.Arg(inst, 3), mem.offset, factor,
	                              swizzle ? ConstantBool(state, true) : 0u,
	                              ConstantU32(state, (packed >> 16u) & 3u))
	    .byte;
}

uint32_t AddU64Low(EmitterState& state, uint32_t low, uint32_t high, uint32_t add_low,
                   uint32_t add_high, uint32_t& out_high) {
	const auto result = Binary(state, spv::OpIAdd, TypeU32(state), low, add_low);
	const auto carry  = Binary(state, spv::OpULessThan, TypeBool(state), result, low);
	out_high =
	    Binary(state, spv::OpIAdd, TypeU32(state),
	           Binary(state, spv::OpIAdd, TypeU32(state), high, add_high),
	           Select(state, TypeU32(state), carry, ConstantU32(state, 1), ConstantU32(state, 0)));
	return result;
}

uint32_t AddAddressOffset(EmitterState& state, const IR::MemoryInfo& mem, uint32_t low,
                          uint32_t& high) {
	const auto immediate = static_cast<int32_t>(mem.offset);
	if (immediate == 0) return low;
	const auto immediate_low  = ConstantU32(state, static_cast<uint32_t>(immediate));
	const auto immediate_high = ConstantU32(state, immediate < 0 ? UINT32_MAX : 0u);
	return AddU64Low(state, low, high, immediate_low, immediate_high, high);
}

uint32_t ScratchByteAddress(ValueEmitContext& ctx, const IR::MemoryInfo& mem, uint32_t low,
                            uint32_t high) {
	auto& state = ctx.state;
	low = AddAddressOffset(state, mem, low, high);
	const auto valid = Binary(state, spv::OpIEqual, TypeBool(state), high, ConstantU32(state, 0));
	return Select(state, TypeU32(state), valid, low, ConstantU32(state, UINT32_MAX));
}

uint32_t GuestAddress(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem) {
	auto& state = ctx.state;
	auto  low   = ctx.Arg(inst, 1);
	if (mem.kind == IR::ResourceKind::ScalarAddress) {
		low = Binary(state, spv::OpBitwiseAnd, TypeU32(state), low, ConstantU32(state, ~3u));
	}
	uint32_t address = 0;
	if (mem.address_is_full) {
		address = PackU64(state, low, ctx.Arg(inst, 2));
	} else {
		const auto* handle = inst.Arg(0).Resolve().TryInstruction();
		if (handle == nullptr || handle->GetOpcode() != IR::ValueOpcode::GetAddressResource ||
		    handle->NumArgs() != 2) {
			ctx.Fail(inst, "has no address base pair");
			return ConstantU64(state, 0);
		}
		auto base_low = ctx.Arg(*handle, 0);
		if (mem.kind == IR::ResourceKind::ScalarAddress) {
			base_low = Binary(state, spv::OpBitwiseAnd, TypeU32(state), base_low,
			                  ConstantU32(state, ~3u));
		}
		const auto base = PackU64(state, base_low, ctx.Arg(*handle, 1));
		address         = Binary(state, spv::OpIAdd, TypeU64(state), base,
		                         Unary(state, spv::OpUConvert, TypeU64(state), low));
	}
	auto immediate = static_cast<int32_t>(mem.offset);
	if (mem.kind == IR::ResourceKind::ScalarAddress) {
		immediate = static_cast<int32_t>(static_cast<uint32_t>(immediate) & ~3u);
	}
	return immediate == 0
	           ? address
	           : Binary(state, spv::OpIAdd, TypeU64(state), address,
	                    ConstantU64(state, static_cast<uint64_t>(static_cast<int64_t>(immediate))));
}

uint32_t FaultElementPointer(EmitterState& state, uint32_t index) {
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypeStorageBufferElementPointer(state), pointer,
	                          state.fault_buffer_variable, ConstantU32(state, 0), index);
	return pointer;
}

void RecordBdaFault(EmitterState& state, uint32_t page) {
	const auto word =
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), page, ConstantU32(state, 5));
	const auto bit =
	    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), ConstantU32(state, 1),
	           Binary(state, spv::OpBitwiseAnd, TypeU32(state), page, ConstantU32(state, 31)));
	// One atomic OR: lanes faulting on pages of the same bitmap word keep each other's bits.
	state.builder.AddFunction(spv::OpAtomicOr, TypeU32(state), state.builder.AllocateId(),
	                          FaultElementPointer(state, word),
	                          ConstantU32(state, spv::ScopeDevice),
	                          ConstantU32(state, spv::MemorySemanticsMaskNone), bit);
}

// A dword at a translated address, 0 where get_bda_pointer found no page. Under the Vulkan memory
// model a coherent load sees the stores of `scope`.
uint32_t LoadTranslatedDword(ValueEmitContext& ctx, uint32_t bda, bool coherent,
                             spv::Scope scope = spv::ScopeQueueFamily) {
	auto&      state   = ctx.state;
	const auto present =
	    Binary(state, spv::OpINotEqual, TypeBool(state), bda, ConstantU64(state, 0));
	// A page that no buffer backs yet reads as zero, except in BVH traversal shaders: there it
	// reads as all ones, the absent-node link bvh_intersect returns, because guest list walks end
	// on negative links and would advance over zero entries forever.
	const auto missing = ConstantU32(state, state.program.info.bvh ? ~0u : 0u);
	return EmitValueOrDefaultIfCondition(state, present, TypeU32(state), missing, [&]() {
		auto pointer = state.builder.AllocateId();
		if (coherent) {
			const auto block = state.builder.DecoratedType(
			    spv::OpTypeStruct, {{spv::OpMemberDecorate, {0, spv::DecorationOffset, 0}},
			                        {spv::OpMemberDecorate, {0, spv::DecorationCoherent}},
			                        {spv::OpDecorate, {spv::DecorationBlock}}}, TypeU32(state));
			state.builder.AddFunction(
			    spv::OpConvertUToPtr, TypePointer(state, spv::StorageClassPhysicalStorageBuffer, block),
			    pointer, bda);
			const auto base = pointer;
			pointer = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpAccessChain, TypePhysicalU32Pointer(state), pointer,
			                          base, ConstantU32(state, 0));
		} else {
			state.builder.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer,
			                          bda);
		}
		const auto         value     = state.builder.AllocateId();
		constexpr uint32_t alignment = sizeof(uint32_t);
		auto               access    = spv::MemoryAccessAlignedMask;
		if (coherent && (!state.drop_volatile || LoadPolls(state))) {
			access = access | spv::MemoryAccessVolatileMask;
		}
		if (coherent && state.workgroup_visibility) {
			state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, pointer,
			                          access | spv::MemoryAccessNonPrivatePointerMask |
			                              spv::MemoryAccessMakePointerVisibleMask,
			                          alignment, ConstantU32(state, scope));
		} else {
			state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, pointer, access, alignment);
		}
		return value;
	});
}

uint32_t LoadBdaDword(ValueEmitContext& ctx, uint32_t address, bool coherent = false) {
	return LoadTranslatedDword(ctx, GetBdaPointer(ctx.state, address), coherent);
}

// get_bda_pointer for the dword at `address`, which lies `offset` bytes after the base of `load`. The
// entry read at the base gives the same pointer in the same page. It never stands for a missing page:
// then the lookup runs as always and records the fault.
uint32_t LookUpNearBase(ValueEmitContext& ctx, const IR::Inst& load, uint32_t address,
                        uint32_t offset) {
	auto&      state = ctx.state;
	const auto found = state.page_base_of_load.find(&load);
	if (found == state.page_base_of_load.end()) return GetBdaPointer(state, address);
	const auto& base  = state.page_bases[found->second];
	const auto  entry = base.entry[ctx.half];
	if (entry == 0u) return GetBdaPointer(state, address);
	const auto u32     = TypeU32(state);
	const auto u64     = TypeU64(state);
	const auto in_page = EmitAddU32(state, base.offset[ctx.half], ConstantU32(state, offset));
	const auto known   = AndCondition(
	    state,
	    Binary(state, spv::OpULessThan, TypeBool(state), in_page,
	           ConstantU32(state, static_cast<uint32_t>(BufferCache::CACHING_PAGESIZE))),
	    Binary(state, spv::OpINotEqual, TypeBool(state), entry, ConstantU64(state, 0)));
	const auto pointer = Binary(
	    state, spv::OpIAdd, u64, entry,
	    Unary(state, spv::OpUConvert, u64,
	          Binary(state, spv::OpBitwiseAnd, u32, in_page, ConstantU32(state, ~3u))));
	return EmitValueOrDefaultIfCondition(state, EmitLogicalNotBool(state, known), u64, pointer,
	                                     [&]() { return GetBdaPointer(state, address); });
}

// Whether the value is known to be a multiple of four, also after 32-bit wrap-around.
bool IsAligned4(IR::Value value, uint32_t depth = 0) {
	value = value.Resolve();
	if (value.IsImmediate()) return value.GetType() == IR::Type::U32 && (value.U32() & 3u) == 0u;
	const auto* inst = value.TryInstruction();
	if (inst == nullptr || depth == 8u) return false;
	const auto aligned = [&](size_t arg) { return IsAligned4(inst->Arg(arg), depth + 1u); };
	switch (inst->GetOpcode()) {
		case IR::ValueOpcode::BitwiseAnd32:
		case IR::ValueOpcode::IMul32: return aligned(0) || aligned(1);
		case IR::ValueOpcode::ShiftLeftLogical32: {
			const auto shift = inst->Arg(1).Resolve();
			return aligned(0) || (shift.IsImmediate() && (shift.U32() & 31u) >= 2u);
		}
		case IR::ValueOpcode::IAdd32:
		case IR::ValueOpcode::ISub32:
		case IR::ValueOpcode::BitwiseOr32:
		case IR::ValueOpcode::BitwiseXor32: return aligned(0) && aligned(1);
		case IR::ValueOpcode::SelectU32: return aligned(1) && aligned(2);
		default: return false;
	}
}

// Whether GuestAddress gives a multiple of four for this vector load.
bool IsGuestAddressAligned4(const IR::Inst& inst, const IR::MemoryInfo& mem) {
	if ((mem.offset & 3u) != 0u || !IsAligned4(inst.Arg(1))) return false;
	if (mem.address_is_full) return true;
	const auto* handle = inst.Arg(0).Resolve().TryInstruction();
	return handle != nullptr && handle->GetOpcode() == IR::ValueOpcode::GetAddressResource &&
	       handle->NumArgs() == 2 && IsAligned4(handle->Arg(0));
}

uint32_t LoadBda(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t address, uint32_t active,
                 uint32_t bits) {
	auto&       state    = ctx.state;
	const auto& mem      = ctx.Memory(inst);
	const auto  offset   = mem.offset;
	const bool  coherent = mem.coherent;
	const auto  scope    = state.drop_volatile && SeesWorkgroupStoresOnly(state, mem)
	                           ? spv::ScopeWorkgroup : spv::ScopeQueueFamily;
	return EmitValueOrZeroIfCondition(state, active, [&]() {
		if (bits == 32u && state.aligned_bda && IsGuestAddressAligned4(inst, mem)) {
			return LoadTranslatedDword(ctx, LookUpNearBase(ctx, inst, address, offset), coherent, scope);
		}
		const auto aligned = Binary(state, spv::OpBitwiseAnd, TypeU64(state), address,
		                            ConstantU64(state, ~uint64_t {3}));
		const auto first =
		    LoadTranslatedDword(ctx, LookUpNearBase(ctx, inst, aligned, offset), coherent, scope);
		const auto byte =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state),
		           Unary(state, spv::OpUConvert, TypeU32(state), address), ConstantU32(state, 3));
		const auto crosses =
		    bits == 8u ? ConstantBool(state, false)
		               : Binary(state, bits == 16u ? spv::OpUGreaterThan : spv::OpINotEqual,
		                        TypeBool(state), byte, ConstantU32(state, bits == 16u ? 2u : 0u));
		const auto second = EmitValueOrZeroIfCondition(state, crosses, [&]() {
			const auto next = Binary(state, spv::OpIAdd, TypeU64(state), aligned,
			                         ConstantU64(state, sizeof(uint32_t)));
			return LoadTranslatedDword(
			    ctx, LookUpNearBase(ctx, inst, next, offset + 4u), coherent, scope);
		});
		const auto shift =
		    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), byte, ConstantU32(state, 3));
		const auto upper_shift =
		    Binary(state, spv::OpShiftLeftLogical, TypeU32(state),
		           Binary(state, spv::OpBitwiseAnd, TypeU32(state),
		                  Binary(state, spv::OpISub, TypeU32(state), ConstantU32(state, 4), byte),
		                  ConstantU32(state, 3)),
		           ConstantU32(state, 3));
		const auto merged =
		    Binary(state, spv::OpBitwiseOr, TypeU32(state),
		           Binary(state, spv::OpShiftRightLogical, TypeU32(state), first, shift),
		           Binary(state, spv::OpShiftLeftLogical, TypeU32(state), second, upper_shift));
		return bits == 32u ? merged
		                   : Binary(state, spv::OpBitwiseAnd, TypeU32(state), merged,
		                            ConstantU32(state, bits == 8u ? 0xffu : 0xffffu));
	});
}

uint32_t ByteAddress(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                     uint32_t prefix = 0) {
	if (mem.kind == IR::ResourceKind::Buffer) {
		const auto resource = ctx.state.program.info.buffers.at(mem.resource).descriptor_index;
		if (prefix == 0u) prefix = ctx.state.memory_byte_offsets[resource];
		const auto address = Binary(ctx.state, spv::OpIAdd, TypeU32(ctx.state),
		                            BufferByteAddress(ctx, inst, mem), prefix);
		// The host binding prefix must not wrap an out-of-range guest address into the buffer.
		return Select(ctx.state, TypeU32(ctx.state),
		              Binary(ctx.state, spv::OpUGreaterThanEqual, TypeBool(ctx.state), address, prefix),
		              address, ConstantU32(ctx.state, UINT32_MAX));
	}
	if (mem.kind == IR::ResourceKind::Lds || mem.kind == IR::ResourceKind::Gds) {
		if (mem.offset == 0u) {
			return ctx.Arg(inst, 0);
		}
		return Binary(ctx.state, spv::OpIAdd, TypeU32(ctx.state), ctx.Arg(inst, 0),
		              ConstantU32(ctx.state, mem.offset));
	}
	if (mem.kind != IR::ResourceKind::Scratch) {
		EXIT("physical address memory must use the BDA emitter\n");
	}
	return ScratchByteAddress(ctx, mem, ctx.Arg(inst, 1), ctx.Arg(inst, 2));
}

uint32_t DwordIndex(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                    uint32_t prefix = 0) {
	return Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state),
	              ByteAddress(ctx, inst, mem, prefix), ConstantU32(ctx.state, 2));
}

uint32_t LoadWordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource,
                          uint32_t index);

uint32_t LoadSubwordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource,
                             uint32_t address, uint32_t index, uint32_t bits);

template <typename Fn>
auto EmitBufferAccess(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem,
                      uint32_t components, Fn&& emit) {
	auto& state = ctx.state;
	constexpr bool has_result = !std::is_void_v<
	    std::invoke_result_t<Fn, const IR::MemoryInfo&, const MemoryResourceAccess&>>;
	const auto access = [&](uint32_t resource) {
		mem.resource = resource;
		if (mem.kind == IR::ResourceKind::Buffer) {
			const auto& buffer = state.program.info.buffers[resource];
			if (IsEmptyTableEntry(state, buffer)) {
				// Empty candidates still carry the format/swizzle needed for OOB loads.
				return emit(mem, MemoryResourceAccess{});
			}
		}
		return emit(mem, PrepareMemoryResourceAccess(state, mem, 0u, has_result));
	};
	if (mem.kind != IR::ResourceKind::Buffer ||
	    state.program.info.buffers[mem.resource].indirect_root != mem.resource) {
		return access(mem.resource);
	}
	const auto root_resource = mem.resource;
	const auto& buffer = state.program.info.buffers[root_resource];
	const auto& handle = *inst.Arg(0).ResolveInstruction();
	const auto selected = ctx.Arg(handle, 0);
	const auto representative = SharedIndirectBufferResource(state, root_resource);
	const auto shared = representative != UINT32_MAX;
	const auto empty_root = shared && buffer.packed_stride == 0u;
	const auto table = shared ? BufferTable {} : GroupBufferTable(state, root_resource);
	const auto selected_access = [&]() {
		if (shared) {
			const auto root_slot = buffer.descriptor_index;
			const auto child_slot = state.program.info.buffers[buffer.indirect_resources[1]].descriptor_index;
			auto slot = EmitAddU32(state, selected, ConstantU32(state, child_slot - 1u));
			if (!empty_root && child_slot != root_slot + 1u) {
				slot = Select(state, TypeU32(state),
				    Binary(state, spv::OpIEqual, TypeBool(state), selected, ConstantU32(state, 0u)),
				    ConstantU32(state, root_slot), slot);
			}
			mem.resource = representative;
			return emit(mem, PrepareMemoryResourceAccess(state, mem, slot, has_result));
		}
		const auto type = has_result ? TypeU32Composite(state, components) : 0u;
		if (table.entries.empty()) {
			return EmitIndexSwitch(state, selected, buffer.indirect_resources.size(), type,
			    [&](uint32_t item) { return access(buffer.indirect_resources[item]); });
		}
		const auto entry = LoadConstantWord(state, table.entries, selected);
		const auto kind  = Binary(state, spv::OpShiftRightLogical, TypeU32(state), entry,
		                          ConstantU32(state, BufferTable::BindingBits));
		const auto slot  = Binary(state, spv::OpBitwiseAnd, TypeU32(state), entry,
		                          ConstantU32(state, (1u << BufferTable::BindingBits) - 1u));
		return EmitIndexSwitch(state, kind, static_cast<uint32_t>(table.kinds.size()), type,
		    [&](uint32_t item) {
			    if (!table.kinds[item].dynamic) return access(table.kinds[item].resource);
			    mem.resource = table.kinds[item].resource;
			    return emit(mem, PrepareMemoryResourceAccess(state, mem, slot, has_result));
		    });
	};
	if constexpr (!has_result) {
		// The switch over all entries has no case for an index outside.
		if (!shared && table.entries.empty()) return selected_access();
	}
	auto valid = Binary(state, spv::OpULessThan, TypeBool(state), selected,
	                          ConstantU32(state, buffer.indirect_resources.size()));
	if constexpr (has_result) {
		return EmitValueOrDefaultIfCondition(state, valid, TypeU32Composite(state, components),
		    ConstantU32CompositeZero(state, components), [&]() {
			    if (!empty_root) return selected_access();
			    return EmitValueOrDefaultIfCondition(state,
			        Binary(state, spv::OpINotEqual, TypeBool(state), selected, ConstantU32(state, 0u)),
			        TypeU32Composite(state, components), access(root_resource), selected_access);
		    });
	} else {
		if (empty_root) valid = AndCondition(state, valid,
		    Binary(state, spv::OpINotEqual, TypeBool(state), selected, ConstantU32(state, 0u)));
		EmitIfCondition(state, valid, selected_access);
	}
}

uint32_t BufferIndexInBounds(ValueEmitContext& ctx, const IR::Inst& inst,
                             const IR::MemoryInfo& mem, const MemoryResourceAccess& resource,
                             uint32_t payload_in_bounds) {
	if (mem.kind != IR::ResourceKind::Buffer) return payload_in_bounds;
	auto& state = ctx.state;
	const auto& buffer = state.program.info.buffers[mem.resource];
	const auto& sources = state.program.descriptor_sources;
	if (buffer.source >= sources.size() || !sources[buffer.source].indirect_descriptor ||
	    !sources[buffer.source].indirect_descriptor->indexed) return payload_in_bounds;
	const auto bytes = Binary(state, spv::OpIMul, TypeU32(state), resource.length,
	                          ConstantU32(state, resource.element_bits / 8u));
	const auto first_byte = mem.offset == 0u ? resource.byte_offset
	    : EmitAddU32(state, resource.byte_offset, ConstantU32(state, mem.offset));
	const auto available = Binary(state, spv::OpISub, TypeU32(state), bytes, first_byte);
	// Bound the original index before multiplying by the stride and adding the field offset.
	const auto last_record = Binary(state, spv::OpUDiv, TypeU32(state),
	    Binary(state, spv::OpISub, TypeU32(state), available, ConstantU32(state, 1u)),
	    ConstantU32(state, buffer.packed_stride & 0x3fffu));
	return AndCondition(state, payload_in_bounds,
	    AndCondition(state,
	        Binary(state, spv::OpUGreaterThan, TypeBool(state), bytes, first_byte),
	        Binary(state, spv::OpULessThanEqual, TypeBool(state), ctx.Arg(inst, 1), last_record)));
}

uint32_t LoadWordPrepared(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                          const MemoryResourceAccess& resource) {
	const auto index = DwordIndex(ctx, inst, mem, resource.byte_offset);
	return EmitValueOrZeroIfCondition(
	    ctx.state, EmitStorageElementInBounds(ctx.state, resource, index),
	    [&]() { return LoadWordInBounds(ctx, resource, index); });
}

// The device bounds a robust storage buffer, so its loads may run in every lane and drop the value
// where EXEC is off. A binding picked at run time keeps the branch: robustness does not cover the
// array index an inactive lane holds. LDS, GDS and page-table loads are not bounded by the device.
bool LoadsInEveryLane(const EmitterState& state, const IR::MemoryInfo& mem) {
	return state.profile.robust_buffer_access && mem.kind == IR::ResourceKind::Buffer &&
	       state.program.info.buffers.at(mem.resource).indirect_root != mem.resource;
}

uint32_t ZeroUnless(EmitterState& state, uint32_t condition, uint32_t value) {
	return condition == ConstantBool(state, true)
	           ? value : Select(state, TypeU32(state), condition, value, ConstantU32(state, 0));
}

template <typename Fn>
uint32_t LoadIfActive(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                      Fn&& load) {
	const auto active = ctx.Arg(inst, inst.NumArgs() - 1);
	return LoadsInEveryLane(ctx.state, mem) ? ZeroUnless(ctx.state, active, load())
	                                        : EmitValueOrZeroIfCondition(ctx.state, active, load);
}

uint32_t LoadWord(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem) {
	return LoadIfActive(ctx, inst, mem, [&]() {
		const auto resource = PrepareMemoryResourceAccess(ctx.state, mem, 0u, true);
		return LoadWordPrepared(ctx, inst, mem, resource);
	});
}

uint32_t LoadSubwordPrepared(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                             const MemoryResourceAccess& resource, uint32_t bits) {
	const auto address = ByteAddress(ctx, inst, mem, resource.byte_offset);
	const auto index = Binary(
	    ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), address,
	    ConstantU32(ctx.state, std::countr_zero(resource.element_bits / 8u)));
	return EmitValueOrZeroIfCondition(
	    ctx.state, EmitStorageElementInBounds(ctx.state, resource, index),
	    [&]() { return LoadSubwordInBounds(ctx, resource, address, index, bits); });
}

uint32_t LoadWordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource,
                          uint32_t index) {
	const auto value   = ctx.state.builder.AllocateId();
	const auto pointer = EmitMemoryElementPointer(ctx.state, resource, index);
	ctx.state.builder.AddFunction(spv::OpLoad, TypeU32(ctx.state), value, pointer,
	                              resource.memory_access);
	return value;
}

uint32_t LoadSubwordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource,
                             uint32_t address, uint32_t index, uint32_t bits) {
	uint32_t value;
	if (resource.element_bits < 32u) {
		const auto loaded = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(spv::OpLoad,
		                              ctx.state.storage_buffers[bits == 8u ? 0 : 1].element_type, loaded,
		                              EmitMemoryElementPointer(ctx.state, resource, index),
		                              resource.memory_access);
		value = Unary(ctx.state, spv::OpUConvert, TypeU32(ctx.state), loaded);
	} else {
		const auto word = LoadWordInBounds(ctx, resource, index);
		const auto byte = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), address,
		                         ConstantU32(ctx.state, 3));
		const auto shift = Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state), byte,
		                          ConstantU32(ctx.state, 3));
		value = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state),
		               Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), word, shift),
		               ConstantU32(ctx.state, bits == 8u ? 0xffu : 0xffffu));
	}
	return value;
}

uint32_t LoadSubword(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem,
                     uint32_t bits) {
	return LoadIfActive(ctx, inst, mem, [&]() {
		const auto resource = PrepareMemoryResourceAccess(ctx.state, mem, 0u, true);
		return LoadSubwordPrepared(ctx, inst, mem, resource, bits);
	});
}

Prospero::BufferFormat BufferFormat(const ValueEmitContext& ctx, const IR::MemoryInfo& mem) {
	return mem.typed ? Format::DecodeTBufferFormat(mem.data_format, mem.number_format)
	                 : StorageBufferFormat(ctx.state, mem);
}

IR::MemoryInfo RebaseRawComponent(IR::MemoryInfo mem, uint32_t component) {
	mem.offset += component * 4u;
	mem.data_dwords     = 1u;
	mem.component_index = component;
	return mem;
}

using Format::FormattedSource;
using Format::FormattedSourceKind;

FormattedSource ResolveFormattedSource(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                                       const Format::BufferFormatInfo& info,
                                       uint32_t                        output_component) {
	if (mem.typed) {
		return output_component < info.component_count
		           ? FormattedSource {FormattedSourceKind::Memory, output_component}
		           : FormattedSource {};
	}
	const auto selector = GetDstSel(ctx.state.program.info.buffers[mem.resource].descriptor_swizzle,
	                                output_component);
	const auto source = Format::ResolveFormattedSource(info, selector);
	if (source.kind == FormattedSourceKind::Invalid) {
		ExitDescriptorBindingFailure(ctx.state, IR::DescriptorBindingKind::Buffers, mem.resource,
		                             "buffer descriptor has reserved dst_sel");
	}
	return source;
}

bool D16PassthroughEnabled() {
	const auto* value = std::getenv("KYTY_D16_PASSTHROUGH");
	return value == nullptr || std::strcmp(value, "0") != 0;
}

bool IsRawD16FloatFormat(const Format::BufferFormatInfo& info) {
	if (info.type != Format::ComponentType::Float || info.component_count == 0u) {
		return false;
	}
	for (uint32_t component = 0; component < info.component_count; ++component) {
		if (info.component_bits[component] != 16u) {
			return false;
		}
	}
	return true;
}

uint32_t FormattedConstant(ValueEmitContext& ctx, const Format::BufferFormatInfo& info,
                           FormattedSourceKind kind, bool raw_f16 = false) {
	if (raw_f16) {
		return ConstantU32(ctx.state, kind == FormattedSourceKind::One ? 0x3c00u : 0u);
	}
	return ConstantU32(ctx.state, Format::FormattedConstantBits(info, kind));
}

template <typename LoadWordFn, typename LoadSubwordFn>
uint32_t LoadFormattedComponent(ValueEmitContext& ctx, const Format::BufferFormatInfo& info,
                                FormattedSource source, LoadWordFn&& load_word,
                                LoadSubwordFn&& load_subword, bool raw_f16 = false) {
	if (source.kind != FormattedSourceKind::Memory) {
		return FormattedConstant(ctx, info, source.kind, raw_f16);
	}
	const auto component = source.component;
	const auto bits      = info.component_bits[component];
	auto raw = info.packed_bitfield || bits == 32u ? load_word(component)
	                                                : load_subword(component, bits);
	if (info.packed_bitfield || (bits < 32u && IsSignedFormatComponent(info.type))) {
		const auto type =
		    IsSignedFormatComponent(info.type) ? TypeI32(ctx.state) : TypeU32(ctx.state);
		const auto source_value =
		    type == TypeI32(ctx.state) ? Unary(ctx.state, spv::OpBitcast, type, raw) : raw;
		const auto extracted = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(IsSignedFormatComponent(info.type) ? spv::OpBitFieldSExtract
		                                                                 : spv::OpBitFieldUExtract,
		                              type, extracted, source_value,
		                              ConstantU32(ctx.state, info.packed_bitfield
		                                                         ? info.component_bit_offset[component]
		                                                         : 0u),
		                              ConstantU32(ctx.state, bits));
		raw = type == TypeI32(ctx.state)
		          ? Unary(ctx.state, spv::OpBitcast, TypeU32(ctx.state), extracted)
		          : extracted;
	}
	return raw_f16 ? raw : NormalizeFormatComponent(ctx.state, info, component, raw);
}

void StoreSubwordInBounds(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                          const MemoryResourceAccess& resource, uint32_t address, uint32_t index,
                          uint32_t bits, uint32_t data) {
	const auto pointer = EmitMemoryElementPointer(ctx.state, resource, index);
	if (resource.element_bits < 32u) {
		ctx.state.builder.AddFunction(
		    spv::OpStore, pointer,
		    Unary(ctx.state, spv::OpUConvert,
		          ctx.state.storage_buffers[bits == 8u ? 0 : 1].element_type, data),
		    resource.memory_access);
		return;
	}
	const auto shift   = Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state),
	                            Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), address,
	                                   ConstantU32(ctx.state, 3)),
	                            ConstantU32(ctx.state, 3));
	const auto mask    = Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state),
	                            ConstantU32(ctx.state, bits == 8u ? 0xffu : 0xffffu), shift);
	const auto value   = Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state),
	                            Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), data,
	                                   ConstantU32(ctx.state, bits == 8u ? 0xffu : 0xffffu)),
	                            shift);
	const auto merge   = [&](uint32_t old) {
		return Binary(ctx.state, spv::OpBitwiseOr, TypeU32(ctx.state),
		              Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), old,
		                     Unary(ctx.state, spv::OpNot, TypeU32(ctx.state), mask)),
		              value);
	};
	if (mem.kind == IR::ResourceKind::Scratch) {
		const auto old = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(spv::OpLoad, TypeU32(ctx.state), old, pointer);
		ctx.state.builder.AddFunction(spv::OpStore, pointer, merge(old));
	} else {
		AtomicUpdate(ctx.state, pointer, mem.kind, merge);
	}
}

void StoreSubwordPrepared(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                          const MemoryResourceAccess& resource, uint32_t bits, uint32_t data) {
	if (resource.object_pointer == 0u) return;
	const auto address = ByteAddress(ctx, inst, mem, resource.byte_offset);
	const auto index = Binary(
	    ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), address,
	    ConstantU32(ctx.state, std::countr_zero(resource.element_bits / 8u)));
	// 32-bit views merge subwords in a compare-exchange loop, and out-of-range atomics return
	// undefined values.
	const auto in_bounds = resource.element_bits < 32u
	                           ? EmitStorageElementInBounds(ctx.state, resource, index)
	                           : EmitMemoryElementInBounds(ctx.state, resource, index);
	EmitIfCondition(ctx.state, BufferIndexInBounds(ctx, inst, mem, resource, in_bounds), [&]() {
		StoreSubwordInBounds(ctx, mem, resource, address, index, bits, data);
	});
}

void StoreSubword(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem, uint32_t bits) {
	EmitIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		EmitBufferAccess(ctx, inst, mem, 0u, [&](const auto& selected, const auto& resource) {
			StoreSubwordPrepared(ctx, inst, selected, resource, bits, ctx.Arg(inst, inst.NumArgs() - 2));
		});
	});
}

void StoreWordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource, uint32_t index,
                       uint32_t data) {
	ctx.state.builder.AddFunction(spv::OpStore,
	                              EmitMemoryElementPointer(ctx.state, resource, index), data,
	                              resource.memory_access);
}

template <typename Fn>
void ForEachLocalFlatAccess(ValueEmitContext& ctx, const IR::Inst& inst, Fn&& emit) {
	auto& state = ctx.state;
	auto mem = ctx.Memory(inst);
	auto high = ctx.Arg(inst, 2);
	const auto low = AddAddressOffset(state, mem, ctx.Arg(inst, 1), high);
	const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), low, ConstantU32(state, 2));
	const auto aligned = Binary(state, spv::OpIEqual, TypeBool(state), ConstantU32(state, 0),
	    Binary(state, spv::OpBitwiseAnd, TypeU32(state), low, ConstantU32(state, 3)));
	for (const auto kind: {IR::ResourceKind::Scratch, IR::ResourceKind::Lds}) {
		mem.kind = kind;
		const auto resource = PrepareMemoryResourceAccess(state, mem);
		const auto aperture = kind == IR::ResourceKind::Scratch ? Decoder::PrivateApertureHigh
		                                                       : Decoder::SharedApertureHigh;
		const auto selected = Binary(state, spv::OpIEqual, TypeBool(state), high, ConstantU32(state, aperture));
		const auto valid = AndCondition(state, aligned,
		    AndCondition(state, selected, EmitMemoryElementInBounds(state, resource, index)));
		emit(resource, index, valid);
	}
}

uint32_t LoadLocalFlat(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitValueOrZeroIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		uint32_t result = 0;
		ForEachLocalFlatAccess(ctx, inst, [&](const auto& resource, uint32_t index, uint32_t valid) {
			const auto value = EmitValueOrZeroIfCondition(ctx.state, valid, [&]() {
				return LoadWordInBounds(ctx, resource, index);
			});
			result = result == 0 ? value : Binary(ctx.state, spv::OpBitwiseOr, TypeU32(ctx.state), result, value);
		});
		return result;
	});
}

void StoreLocalFlat(ValueEmitContext& ctx, const IR::Inst& inst) {
	EmitIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		ForEachLocalFlatAccess(ctx, inst, [&](const auto& resource, uint32_t index, uint32_t valid) {
			EmitIfCondition(ctx.state, valid, [&]() {
				StoreWordInBounds(ctx, resource, index, ctx.Arg(inst, inst.NumArgs() - 2));
			});
		});
	});
}

void StoreWordPrepared(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                       const MemoryResourceAccess& resource, uint32_t data) {
	if (resource.object_pointer == 0u) return;
	const auto index = DwordIndex(ctx, inst, mem, resource.byte_offset);
	const auto in_bounds = BufferIndexInBounds(ctx, inst, mem, resource,
	    EmitStorageElementInBounds(ctx.state, resource, index));
	EmitIfCondition(ctx.state, in_bounds, [&]() {
		StoreWordInBounds(ctx, resource, index, data);
	});
}

void StoreWord(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem) {
	EmitIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		EmitBufferAccess(ctx, inst, mem, 0u, [&](const auto& selected, const auto& resource) {
			StoreWordPrepared(ctx, inst, selected, resource, ctx.Arg(inst, inst.NumArgs() - 2));
		});
	});
}

template <typename Fn>
uint32_t EmitAtomicAccess(ValueEmitContext& ctx, const IR::Inst& inst,
                          const IR::MemoryInfo& mem, Fn&& operation) {
	return EmitValueOrZeroIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		auto index = DwordIndex(ctx, inst, mem);
		if (mem.kind == IR::ResourceKind::Lds || mem.kind == IR::ResourceKind::Gds) {
			// Keep region-address truncation local to DS atomics.
			index = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), index,
			               ConstantU32(ctx.state, 0x3fffu));
		}
		const auto resource = PrepareMemoryResourceAccess(ctx.state, mem);
		return EmitValueOrZeroIfCondition(
		    ctx.state, EmitMemoryElementInBounds(ctx.state, resource, index), [&]() {
			    return operation(EmitMemoryElementPointer(ctx.state, resource, index));
		    });
	});
}

template <typename Fn>
uint32_t EmitAtomicUpdate(ValueEmitContext& ctx, const IR::Inst& inst,
                          const IR::MemoryInfo& mem, Fn&& replacement) {
	const auto value = ctx.Arg(inst, inst.NumArgs() - 2);
	return EmitAtomicAccess(ctx, inst, mem, [&](uint32_t pointer) {
		return AtomicUpdate(ctx.state, pointer, mem.kind, [&](uint32_t old) {
			return replacement(ctx.state, old, value);
		});
	});
}

uint32_t AtomicIncrement(EmitterState& state, uint32_t old, uint32_t limit) {
	// old >= limit ? 0 : old + 1 (unsigned).
	const auto wrap = Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), old, limit);
	const auto next = Binary(state, spv::OpIAdd, TypeU32(state), old, ConstantU32(state, 1));
	return Select(state, TypeU32(state), wrap, ConstantU32(state, 0), next);
}

uint32_t AtomicDecrement(EmitterState& state, uint32_t old, uint32_t limit) {
	// old == 0 || old > limit ? limit : old - 1 (unsigned).
	const auto zero  = Binary(state, spv::OpIEqual, TypeBool(state), old, ConstantU32(state, 0));
	const auto above = Binary(state, spv::OpUGreaterThan, TypeBool(state), old, limit);
	const auto wrap  = Binary(state, spv::OpLogicalOr, TypeBool(state), zero, above);
	const auto next  = Binary(state, spv::OpISub, TypeU32(state), old, ConstantU32(state, 1));
	return Select(state, TypeU32(state), wrap, limit, next);
}

struct PreparedFormattedMemory {
	Format::BufferFormatInfo info;
	MemoryResourceAccess     resource;
	uint32_t                 base = 0;
	uint32_t                 in_bounds = 0;
};

PreparedFormattedMemory PrepareFormattedMemory(ValueEmitContext& ctx, const IR::Inst& inst,
                                               const IR::MemoryInfo& mem,
                                               const MemoryResourceAccess& resource,
                                               const Format::BufferFormatInfo& info) {
	PreparedFormattedMemory plan;
	plan.info      = info;
	plan.resource  = resource;
	const auto start = ByteAddress(ctx, inst, mem, resource.byte_offset);
	// Check the whole, unaligned format span before aligning the actual memory address.
	const auto end = Binary(ctx.state, spv::OpIAdd, TypeU32(ctx.state), start,
	                        ConstantU32(ctx.state, info.byte_size - 1u));
	const auto last_index = Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), end,
	                               ConstantU32(ctx.state, std::countr_zero(resource.element_bits / 8u)));
	plan.in_bounds = BufferIndexInBounds(ctx, inst, mem, resource, AndCondition(
	    ctx.state, Binary(ctx.state, spv::OpUGreaterThanEqual, TypeBool(ctx.state), end, start),
	    EmitMemoryElementInBounds(ctx.state, plan.resource, last_index)));
	plan.base = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), start,
	                   ConstantU32(ctx.state, ~(std::min(4u, info.byte_size) - 1u)));
	return plan;
}

std::pair<uint32_t, uint32_t> FormattedComponentAddress(EmitterState& state,
                                                       const PreparedFormattedMemory& plan,
                                                       uint32_t component) {
	// Components advance sequentially from one address; do not reapply buffer swizzling.
	const auto offset = Format::GetFormatComponentByteOffset(plan.info, component);
	const auto address = offset == 0u ? plan.base : Binary(
	    state, spv::OpIAdd, TypeU32(state), plan.base, ConstantU32(state, offset));
	return {address, Binary(state, spv::OpShiftRightLogical, TypeU32(state), address,
	                        ConstantU32(state, std::countr_zero(plan.resource.element_bits / 8u)))};
}

uint32_t ConstructU32Composite(EmitterState& state, uint32_t components,
                               const std::array<uint32_t, 4>& values) {
	if (components == 1u) return values[0];
	const auto            result = state.builder.AllocateId();
	std::vector<uint32_t> words {spv::OpCompositeConstruct, TypeU32Composite(state, components),
	                             result};
	words.insert(words.end(), values.begin(), values.begin() + components);
	state.builder.AddFunction(words);
	return result;
}

uint32_t LoadFormattedComponents(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                                 const Format::BufferFormatInfo& info, uint32_t components,
                                 const auto& load_word, const auto& load_subword,
                                 bool raw_f16 = false) {
	std::array<uint32_t, 4> values {};
	for (uint32_t output = 0; output < components; ++output) {
		const auto source = ResolveFormattedSource(ctx, mem, info, output);
		values[output] =
		    LoadFormattedComponent(ctx, info, source, load_word, load_subword, raw_f16);
	}
	return ConstructU32Composite(ctx.state, components, values);
}

uint32_t FormattedOutOfBoundsValue(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                                   const PreparedFormattedMemory& plan, uint32_t components,
                                   bool raw_f16 = false) {
	std::array<uint32_t, 4> values {};
	for (uint32_t component = 0; component < components; component++) {
		const auto source = ResolveFormattedSource(ctx, mem, plan.info, component);
		values[component] = FormattedConstant(ctx, plan.info, source.kind, raw_f16);
	}
	return ConstructU32Composite(ctx.state, components, values);
}

uint32_t LoadFormattedPrepared(ValueEmitContext& ctx, const IR::Inst& inst,
                               const IR::MemoryInfo& mem, const MemoryResourceAccess& resource,
                               const Format::BufferFormatInfo& info, uint32_t components) {
	auto&      state = ctx.state;
	const auto count = mem.data_bits == 16u ? mem.component_count : components;
	const bool raw_f16 =
	    mem.data_bits == 16u && IsRawD16FloatFormat(info) && D16PassthroughEnabled();
	const auto plan = resource.object_pointer == 0u ? PreparedFormattedMemory{.info = info}
	                                              : PrepareFormattedMemory(ctx, inst, mem, resource, info);
	const auto out_of_bounds = FormattedOutOfBoundsValue(ctx, mem, plan, count, raw_f16);
	const auto value = resource.object_pointer == 0u ? out_of_bounds : EmitValueOrDefaultIfCondition(
	    state, plan.in_bounds, TypeU32Composite(state, count), out_of_bounds, [&]() {
		    return LoadFormattedComponents(ctx, mem, info, count, [&](uint32_t component) {
			    return LoadWordInBounds(ctx, resource, FormattedComponentAddress(state, plan, component).second);
		    }, [&](uint32_t component, uint32_t bits) {
			    const auto [address, index] = FormattedComponentAddress(state, plan, component);
			    return LoadSubwordInBounds(ctx, resource, address, index, bits);
		    }, raw_f16);
	    });
	if (mem.data_bits != 16u) return value;
	const bool integer = raw_f16 || info.type == Format::ComponentType::Uint ||
	                     info.type == Format::ComponentType::Sint;
	const auto scalar = [&](uint32_t component) {
		if (component >= count) return integer ? ConstantU32(state, 0u) : ConstantF32(state, 0);
		auto result = value;
		if (count != 1u) {
			result = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), result, value,
			                          component);
		}
		if (raw_f16) {
			return result;
		}
		if (info.type == Format::ComponentType::Uint) {
			return EmitUMin32(state, result, ConstantU32(state, 0xffffu));
		}
		if (info.type == Format::ComponentType::Sint) {
			const auto lower = EmitSMax32(state, result, ConstantU32(state, 0xffff8000u));
			return EmitSMin32(state, lower, ConstantU32(state, 0x7fffu));
		}
		return EmitBitCastF32U32(state, result);
	};
	std::array<uint32_t, 4> packed {};
	for (uint32_t word = 0; word < components; word++) {
		const auto low  = scalar(word * 2u);
		const auto high = scalar(word * 2u + 1u);
		if (integer) {
			packed[word] = Binary(
			    state, spv::OpBitwiseOr, TypeU32(state),
			    Binary(state, spv::OpBitwiseAnd, TypeU32(state), low, ConstantU32(state, 0xffffu)),
			    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), high, ConstantU32(state, 16u)));
		} else {
			const auto pair = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 2), pair,
			                          low, high);
			packed[word] = EmitPackHalf2x16(state, pair);
		}
	}
	return ConstructU32Composite(state, components, packed);
}

void StoreFormattedPrepared(ValueEmitContext& ctx, const IR::Inst& inst,
                             const IR::MemoryInfo& mem, const MemoryResourceAccess& resource,
                             const Format::BufferFormatInfo& info, uint32_t data,
                             uint32_t components) {
	if (resource.object_pointer == 0u) return;
	// RDNA2 formatted stores transfer the entire format, zero-filling missing VGPRs.
	const auto count = mem.data_bits == 16u ? mem.component_count : components;
	const auto plan = PrepareFormattedMemory(ctx, inst, mem, resource, info);
	EmitIfCondition(ctx.state, plan.in_bounds, [&]() {
		auto packed = ConstantU32(ctx.state, 0);
		for (uint32_t component = 0; component < info.component_count; component++) {
			auto value = ConstantU32(ctx.state, 0);
			if (component < count) {
				const auto word = mem.data_bits == 16u ? component / 2u : component;
				value = data;
				if (components != 1u) {
					value = ctx.state.builder.AllocateId();
					ctx.state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(ctx.state),
					                              value, data, word);
				}
				if (mem.data_bits == 16u && (component & 1u) != 0u)
					value = Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), value,
					               ConstantU32(ctx.state, 16u));
			}
			value = EncodeFormattedStoreComponent(ctx.state, info, component, value, mem.data_bits);
			const auto bits = info.component_bits[component];
			if (info.packed_bitfield) {
				packed = EmitBitFieldInsert(
				    ctx.state, packed, value,
				    ConstantU32(ctx.state, info.component_bit_offset[component]),
				    ConstantU32(ctx.state, bits));
			} else {
				const auto [address, index] = FormattedComponentAddress(ctx.state, plan, component);
				if (bits == 8u || bits == 16u) {
					StoreSubwordInBounds(ctx, mem, plan.resource, address, index, bits, value);
				} else {
					StoreWordInBounds(ctx, plan.resource, index, value);
				}
			}
		}
		if (info.packed_bitfield) {
			StoreWordInBounds(ctx, plan.resource,
			                  FormattedComponentAddress(ctx.state, plan, 0u).second, packed);
		}
	});
}

// The address a scalar load through a run-time V# reads, `offset` being its 64-bit byte offset.
uint32_t IndirectScalarAddress(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t offset) {
	auto&       state  = ctx.state;
	const auto& handle = *inst.Arg(0).ResolveInstruction();
	const auto  base   = PackU64(state,
	                             Binary(state, spv::OpBitwiseAnd, TypeU32(state), ctx.Arg(handle, 0),
	                                    ConstantU32(state, ~3u)),
	                             Binary(state, spv::OpBitwiseAnd, TypeU32(state), ctx.Arg(handle, 1),
	                                    ConstantU32(state, 0xffffu)));
	return Binary(state, spv::OpIAdd, TypeU64(state), base, offset);
}

uint32_t IndirectScalarOffset(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t constant) {
	auto& state = ctx.state;
	return Binary(state, spv::OpIAdd, TypeU64(state),
	              Unary(state, spv::OpUConvert, TypeU64(state),
	                    Binary(state, spv::OpBitwiseAnd, TypeU32(state), ctx.Arg(inst, 1),
	                           ConstantU32(state, ~3u))),
	              ConstantU64(state, constant));
}

uint32_t LoadIndirectScalarBuffer(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&       state  = ctx.state;
	const auto& handle = *inst.Arg(0).ResolveInstruction();
	const auto  word1  = ctx.Arg(handle, 1);
	const auto  stride = EmitBitFieldUExtract(state, word1, ConstantU32(state, 16),
	                                         ConstantU32(state, 14));
	const auto  size   = Binary(state, spv::OpIMul, TypeU64(state),
	                            Unary(state, spv::OpUConvert, TypeU64(state),
	                                  EmitUMax32(state, stride, ConstantU32(state, 1))),
	                            Unary(state, spv::OpUConvert, TypeU64(state), ctx.Arg(handle, 2)));
	const auto  constant = ctx.Memory(inst).offset & ~3u;
	const auto  offset   = IndirectScalarOffset(ctx, inst, constant);
	const auto  end =
	    Binary(state, spv::OpIAdd, TypeU64(state), offset, ConstantU64(state, sizeof(uint32_t)));
	return EmitValueOrZeroIfCondition(
	    state, Binary(state, spv::OpULessThanEqual, TypeBool(state), end, size), [&]() {
		    const auto address = IndirectScalarAddress(ctx, inst, offset);
		    return LoadTranslatedDword(ctx, LookUpNearBase(ctx, inst, address, constant), false);
	    });
}

struct IndirectBufferAccess {
	uint32_t address;
	uint32_t offset;
	uint32_t stride;
	uint32_t swizzle;
	uint32_t format;
	uint32_t selectors;
	uint32_t mode;
	uint32_t records;
	uint32_t index_in_bounds;
	uint32_t scalar_in_bounds;
	uint32_t raw_records;
	uint32_t raw_index_in_bounds;
};

std::array<uint32_t, 8> IndirectBufferArgs(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	const auto& handle = *inst.Arg(0).ResolveInstruction();
	auto offset = ctx.Arg(inst, 2);
	if (ctx.Memory(inst).offset != 0u) {
		const auto immediate = ConstantU32(state, ctx.Memory(inst).offset);
		offset = offset == ConstantU32(state, 0) ? immediate
		    : Binary(state, spv::OpIAdd, TypeU32(state), offset, immediate);
	}
	return {ctx.Arg(handle, 0), ctx.Arg(handle, 1), ctx.Arg(handle, 2), ctx.Arg(handle, 3),
	        ctx.Arg(inst, 1), offset, ctx.Arg(inst, 3), BufferLane(state)};
}

IndirectBufferAccess PrepareIndirectBuffer(EmitterState& state,
                                           const std::array<uint32_t, 8>& args) {
	const auto& [word0, word1, records, word3, input_index, offset, soffset, lane] = args;
	const auto field = [&](uint32_t word, uint32_t first, uint32_t count) {
		return EmitBitFieldUExtract(state, word, ConstantU32(state, first), ConstantU32(state, count));
	};
	const auto nonzero = [&](uint32_t value) {
		return Binary(state, spv::OpINotEqual, TypeBool(state), value, ConstantU32(state, 0));
	};
	const auto stride  = field(word1, 16, 14);
	const auto swizzle = AndCondition(state, nonzero(stride), nonzero(field(word1, 31, 1)));
	const auto index = Binary(
	    state, spv::OpIAdd, TypeU32(state), input_index,
	    Select(state, TypeU32(state), nonzero(field(word3, 23, 1)), lane,
	           ConstantU32(state, 0)));
	const auto address = CalculateBufferAddress(state, index, offset, soffset, 0u, stride, swizzle,
	                                            field(word3, 21, 2));
	const auto base        = PackU64(state, word0, field(word1, 0, 16));
	const auto raw_records = Binary(state, spv::OpISub, TypeU32(state), records, soffset);
	return {
	    .address          = Binary(state, spv::OpIAdd, TypeU64(state), base,
	                               Unary(state, spv::OpUConvert, TypeU64(state), address.byte)),
	    .offset           = address.offset,
	    .stride           = stride,
	    .swizzle          = swizzle,
	    .format           = field(word3, 12, 7),
	    .selectors        = word3,
	    .mode             = field(word3, 28, 2),
	    .records          = records,
	    .index_in_bounds  = Binary(state, spv::OpULessThan, TypeBool(state), index, records),
	    .scalar_in_bounds = Binary(state, spv::OpULessThanEqual, TypeBool(state), soffset, records),
	    .raw_records      = raw_records,
	    .raw_index_in_bounds = Binary(state, spv::OpULessThan, TypeBool(state), index, raw_records),
	};
}

// An access of some bytes at `offset` is in bounds where `valid` holds and offset <= last.
struct IndirectBufferBounds {
	uint32_t offset;
	uint32_t valid;
	uint32_t last;
};

IndirectBufferBounds PrepareIndirectBufferBounds(EmitterState& state, const IndirectBufferAccess& buffer,
                                                 uint32_t bytes, bool formatted) {
	const auto u32     = TypeU32(state);
	const auto boolean = TypeBool(state);
	const auto is_mode = [&](uint32_t mode) {
		return Binary(state, spv::OpIEqual, boolean, buffer.mode, ConstantU32(state, mode));
	};
	const auto fits = [&](uint32_t size, uint32_t count) {
		return Binary(state, spv::OpUGreaterThanEqual, boolean, size, count);
	};
	const auto structured = is_mode(0), raw = is_mode(3);
	// OOB_SELECT=0 checks only the first byte of an unformatted access.
	const auto structured_bytes = formatted ? bytes : ConstantU32(state, 1);
	// OOB_SELECT=3 reduces NUM_RECORDS by SOFFSET before its offset/index checks.
	const auto raw_size  = Select(state, u32, buffer.swizzle, buffer.stride, buffer.raw_records);
	const auto raw_valid = AndCondition(
	    state, AndCondition(state, buffer.scalar_in_bounds, fits(raw_size, bytes)),
	    Select(state, boolean, buffer.swizzle, buffer.raw_index_in_bounds, ConstantBool(state, true)));
	const auto has_records =
	    Binary(state, spv::OpINotEqual, boolean, buffer.records, ConstantU32(state, 0));
	const auto structured_valid =
	    AndCondition(state, buffer.index_in_bounds, fits(buffer.stride, structured_bytes));
	// Where an access does not fit, `last` wraps, but `valid` is false then.
	return {
	    .offset = buffer.offset,
	    .valid  = Select(state, boolean, structured, structured_valid,
	                     Select(state, boolean, raw, raw_valid,
	                            Select(state, boolean, is_mode(2), has_records, buffer.index_in_bounds))),
	    .last   = Select(state, u32, structured,
	                     Binary(state, spv::OpISub, u32, buffer.stride, structured_bytes),
	                     Select(state, u32, raw, Binary(state, spv::OpISub, u32, raw_size, bytes),
	                            ConstantU32(state, UINT32_MAX))),
	};
}

uint32_t IndirectBufferInBounds(EmitterState& state, const IndirectBufferBounds& bounds,
                                uint32_t displacement) {
	const auto offset = displacement == 0u ? bounds.offset : Binary(
	    state, spv::OpIAdd, TypeU32(state), bounds.offset, ConstantU32(state, displacement));
	return AndCondition(state, bounds.valid,
	                    Binary(state, spv::OpULessThanEqual, TypeBool(state), offset, bounds.last));
}

// Two to four dwords in a row touch at most two pages: translate the first and the last dword that
// is in bounds, the last one only where it lies in another page, and pick one of them per dword.
// There is no arm with grouped loads next to a slow one: NVIDIA drivers hang on that shape or give
// lanes the values of others (AnyPS5 5623c0e937, f1b2e605e7, 8c04efcfbc).
void LoadIndirectDwords(ValueEmitContext& ctx, const IndirectBufferAccess& buffer, uint32_t valid,
                        uint32_t base, uint32_t components, bool coherent,
                        std::array<uint32_t, 4>& values) {
	auto&      state = ctx.state;
	const auto u64   = TypeU64(state);
	const auto zero  = ConstantU64(state, 0);
	const auto bounds = PrepareIndirectBufferBounds(state, buffer, ConstantU32(state, 4u), false);
	std::array<uint32_t, 4> in_bounds {}, address {};
	for (uint32_t i = 0; i < components; ++i) {
		in_bounds[i] = AndCondition(state, valid, IndirectBufferInBounds(state, bounds, i * 4u));
		address[i]   = i == 0u ? base : Binary(state, spv::OpIAdd, u64, base, ConstantU64(state, i * 4u));
	}
	auto first = address[components - 1u], last = address[0], any = in_bounds[0];
	for (uint32_t i = 1; i < components; ++i) {
		first = Select(state, u64, in_bounds[components - 1u - i], address[components - 1u - i], first);
		last  = Select(state, u64, in_bounds[i], address[i], last);
		any   = Binary(state, spv::OpLogicalOr, TypeBool(state), any, in_bounds[i]);
	}
	const auto same_page = [&](uint32_t lhs, uint32_t rhs) {
		return Binary(state, spv::OpULessThan, TypeBool(state), Binary(state, spv::OpBitwiseXor, u64, lhs, rhs),
		              ConstantU64(state, BufferCache::CACHING_PAGESIZE));
	};
	const auto first_bda = EmitValueOrDefaultIfCondition(state, any, u64, zero, [&]() {
		return GetBdaPointer(state, first);
	});
	const auto crosses  = AndCondition(state, any, Unary(state, spv::OpLogicalNot, TypeBool(state),
	                                                     same_page(first, last)));
	const auto last_bda = EmitValueOrDefaultIfCondition(state, crosses, u64, first_bda, [&]() {
		return GetBdaPointer(state, last);
	});
	for (uint32_t i = 0; i < components; ++i) {
		values[i] = EmitValueOrZeroIfCondition(state, in_bounds[i], [&]() {
			if (i == 0u) return LoadTranslatedDword(ctx, first_bda, coherent); // It is the first one.
			const auto near_first = same_page(address[i], first);
			const auto from = Select(state, u64, near_first, first, last);
			const auto bda  = Select(state, u64, near_first, first_bda, last_bda);
			return LoadTranslatedDword(
			    ctx, Select(state, u64, Binary(state, spv::OpIEqual, TypeBool(state), bda, zero), zero,
			                Binary(state, spv::OpIAdd, u64, bda,
			                       Binary(state, spv::OpISub, u64, address[i], from))), coherent);
		});
	}
}

uint32_t LoadIndirectBuffer(ValueEmitContext& ctx, const IndirectBufferAccess& buffer,
                            uint32_t bits, uint32_t components, bool coherent) {
	auto& state = ctx.state;
	const auto valid_format = Binary(state, spv::OpINotEqual, TypeBool(state), buffer.format,
	                                  ConstantU32(state, 0));
	const auto base         = Binary(state, spv::OpBitwiseAnd, TypeU64(state), buffer.address,
	                                 ConstantU64(state, ~uint64_t {3}));
	std::array<uint32_t, 4> values {};
	if (bits == 32u && components > 1u) {
		LoadIndirectDwords(ctx, buffer, valid_format, base, components, coherent, values);
		return ConstructU32Composite(state, components, values);
	}
	const auto bounds = PrepareIndirectBufferBounds(state, buffer, ConstantU32(state, bits / 8u), false);
	for (uint32_t component = 0; component < components; ++component) {
		const auto address = component == 0u ? base
		                                     : Binary(state, spv::OpIAdd, TypeU64(state), base,
		                                              ConstantU64(state, component * 4u));
		values[component] = EmitValueOrZeroIfCondition(
		    state, AndCondition(state, valid_format, IndirectBufferInBounds(state, bounds, component * 4u)),
		    [&]() {
			    const auto value = LoadBdaDword(ctx, address, coherent);
			    if (bits == 32u) return value;
			    const auto byte = Binary(
			        state, spv::OpBitwiseAnd, TypeU32(state),
			        Unary(state, spv::OpUConvert, TypeU32(state), buffer.address),
			        ConstantU32(state, bits == 8u ? 3u : 2u));
			    return EmitBitFieldUExtract(
			        state, value,
			        Binary(state, spv::OpShiftLeftLogical, TypeU32(state), byte, ConstantU32(state, 3u)),
			        ConstantU32(state, bits));
		    });
	}
	return ConstructU32Composite(state, components, values);
}

uint32_t PackFormattedD16Static(EmitterState& state, uint32_t value, uint32_t count,
                                  uint32_t components, Format::ComponentType type,
                                  bool raw_f16 = false) {
	const bool integer = raw_f16 || type == Format::ComponentType::Uint ||
	                     type == Format::ComponentType::Sint;
	const auto scalar  = [&](uint32_t component) {
		if (component >= count) return integer ? ConstantU32(state, 0u) : ConstantF32(state, 0);
		auto result = value;
		if (count != 1u) {
			result = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), result, value,
			                          component);
		}
		if (raw_f16) {
			return result;
		}
		if (type == Format::ComponentType::Uint) {
			return EmitUMin32(state, result, ConstantU32(state, 0xffffu));
		}
		if (type == Format::ComponentType::Sint) {
			const auto lower = EmitSMax32(state, result, ConstantU32(state, 0xffff8000u));
			return EmitSMin32(state, lower, ConstantU32(state, 0x7fffu));
		}
		return EmitBitCastF32U32(state, result);
	};
	std::array<uint32_t, 4> packed {};
	for (uint32_t word = 0; word < components; word++) {
		const auto low  = scalar(word * 2u);
		const auto high = scalar(word * 2u + 1u);
		if (integer) {
			packed[word] = Binary(
			    state, spv::OpBitwiseOr, TypeU32(state),
			    Binary(state, spv::OpBitwiseAnd, TypeU32(state), low, ConstantU32(state, 0xffffu)),
			    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), high, ConstantU32(state, 16u)));
		} else {
			const auto pair = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 2), pair,
			                          low, high);
			packed[word] = EmitPackHalf2x16(state, pair);
		}
	}
	return ConstructU32Composite(state, components, packed);
}

uint32_t LoadIndirectTyped(ValueEmitContext& ctx, const IndirectBufferAccess& buffer,
                           const IR::MemoryInfo& mem, uint32_t components) {
	auto& state = ctx.state;
	const auto info = Format::GetFormatInfo(BufferFormat(ctx, mem));
	const auto zero = ConstantU32CompositeZero(state, components);
	if (info.byte_size == 0u) return zero;
	const auto count = mem.data_bits == 16u ? mem.component_count : components;
	const bool raw_f16 =
	    mem.data_bits == 16u && IsRawD16FloatFormat(info) && D16PassthroughEnabled();
	// MTBUF overrides the format and selects channels in order. An invalid V# is still unbound.
	const auto valid = Binary(state, spv::OpINotEqual, TypeBool(state), buffer.format,
	                          ConstantU32(state, 0u));
	const auto in_bounds = IndirectBufferInBounds(
	    state, PrepareIndirectBufferBounds(state, buffer, ConstantU32(state, info.byte_size), true), 0u);
	const auto loaded = EmitValueOrDefaultIfCondition(
	    state, AndCondition(state, valid, in_bounds), TypeU32Composite(state, count),
	    ConstantU32CompositeZero(state, count), [&] {
		const auto base = Binary(state, spv::OpBitwiseAnd, TypeU64(state), buffer.address,
		                         ConstantU64(state, ~uint64_t {3}));
		std::array<uint32_t, 4> words {};
		const auto load_word = [&](uint32_t component) {
			const auto slot = Format::GetFormatComponentByteOffset(info, component) / 4u;
			auto& word = words[slot];
			if (word != 0u) return word;
			const auto address = slot == 0u ? base : Binary(
			    state, spv::OpIAdd, TypeU64(state), base, ConstantU64(state, slot * 4u));
			word = LoadBdaDword(ctx, address, mem.coherent);
			if (info.byte_size < 4u) {
				const auto byte = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
				    Unary(state, spv::OpUConvert, TypeU32(state), buffer.address),
				    ConstantU32(state, 4u - info.byte_size));
				word = Binary(state, spv::OpShiftRightLogical, TypeU32(state), word,
				    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), byte, ConstantU32(state, 3)));
			}
			return word;
		};
		const auto load_subword = [&](uint32_t component, uint32_t bits) {
			const auto byte = Format::GetFormatComponentByteOffset(info, component) % 4u;
			return EmitBitFieldUExtract(state, load_word(component), ConstantU32(state, byte * 8u),
			                            ConstantU32(state, bits));
		};
		return LoadFormattedComponents(ctx, mem, info, count, load_word, load_subword, raw_f16);
	});
	if (mem.data_bits != 16u) return loaded;
	return PackFormattedD16Static(state, loaded, count, components, info.type, raw_f16);
}

uint32_t LoadIndirectFormatted(ValueEmitContext& ctx, const IndirectBufferAccess& buffer,
                               uint32_t components, uint32_t count, uint32_t data_bits,
                               bool coherent) {
	auto& state = ctx.state;
	const auto geometry = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpFunctionCall, TypeU32Composite(state, 4), geometry,
	                          state.indirect_format_geometry_function, buffer.format);
	const auto field = [&](uint32_t index) {
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), value, geometry, index);
		return value;
	};
	const auto bytes = field(0);
	const auto alignment = Unary(state, spv::OpUConvert, TypeU64(state), field(3));
	const auto base = Binary(state, spv::OpBitwiseAnd, TypeU64(state), buffer.address,
	                         Unary(state, spv::OpNot, TypeU64(state), alignment));
	const auto format_components = field(1);
	const auto spacing = field(2);
	const auto in_bounds = AndCondition(
	    state, Binary(state, spv::OpINotEqual, TypeBool(state), bytes, ConstantU32(state, 0)),
	    IndirectBufferInBounds(state, PrepareIndirectBufferBounds(state, buffer, bytes, true), 0u));
	std::array<uint32_t, 4> values {};
	for (uint32_t output = 0; output < count; ++output) {
		const auto selector = EmitBitFieldUExtract(state, buffer.selectors,
		    ConstantU32(state, output * 3u), ConstantU32(state, 3u));
		const auto component = Binary(
		    state, spv::OpUMod, TypeU32(state),
		    Binary(state, spv::OpISub, TypeU32(state), selector, ConstantU32(state, 4)),
		    format_components);
		const auto address = Binary(
		    state, spv::OpIAdd, TypeU64(state), base,
		    Unary(state, spv::OpUConvert, TypeU64(state),
		          Binary(state, spv::OpIMul, TypeU32(state), component, spacing)));
		const auto from_memory = Binary(state, spv::OpUGreaterThanEqual, TypeBool(state),
		                                selector, ConstantU32(state, 4));
		const auto raw = EmitValueOrZeroIfCondition(
		    state, AndCondition(state, from_memory, in_bounds),
		    [&]() {
			    // Format alignment and component spacing keep every selected component within one DWORD.
			    const auto word = LoadBdaDword(
			        ctx, Binary(state, spv::OpBitwiseAnd, TypeU64(state), address,
			                    ConstantU64(state, ~uint64_t {3})), coherent);
			    const auto byte = Binary(
			        state, spv::OpBitwiseAnd, TypeU32(state),
			        Unary(state, spv::OpUConvert, TypeU32(state), address), ConstantU32(state, 3));
			    return Binary(state, spv::OpShiftRightLogical, TypeU32(state), word,
			                  Binary(state, spv::OpShiftLeftLogical, TypeU32(state), byte,
			                         ConstantU32(state, 3)));
		    });
		values[output] = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFunctionCall, TypeU32(state), values[output],
		                          state.indirect_format_function, buffer.format, selector,
		                          component, raw);
	}
	if (data_bits != 16u) return ConstructU32Composite(state, components, values);

	constexpr auto format_count =
	    static_cast<uint32_t>(Prospero::BufferFormat::k32_32_32_32Float) + 1u;
	// 0 = float/normalized (packHalf2x16), 1 = unsigned int, 2 = signed int.
	const auto numeric_kind = EmitIndexSwitch(
	    state, buffer.format, format_count, TypeU32(state), [&](uint32_t format) {
		    const auto info = Format::GetFormatInfo(static_cast<Prospero::BufferFormat>(format));
		    if (info.type == Format::ComponentType::Uint) return ConstantU32(state, 1u);
		    if (info.type == Format::ComponentType::Sint) return ConstantU32(state, 2u);
		    return ConstantU32(state, 0u);
	    });
	const auto is_uint = Binary(state, spv::OpIEqual, TypeBool(state), numeric_kind,
	                            ConstantU32(state, 1u));
	const auto is_sint = Binary(state, spv::OpIEqual, TypeBool(state), numeric_kind,
	                            ConstantU32(state, 2u));
	std::array<uint32_t, 4> packed {};
	for (uint32_t word = 0; word < components; ++word) {
		const auto low_u32  = values[word * 2u];
		const auto high_u32 = word * 2u + 1u < count ? values[word * 2u + 1u] : ConstantU32(state, 0u);

		const auto pair = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 2), pair,
		                          EmitBitCastF32U32(state, low_u32),
		                          EmitBitCastF32U32(state, high_u32));
		const auto float_word = EmitPackHalf2x16(state, pair);

		const auto u_low  = EmitUMin32(state, low_u32, ConstantU32(state, 0xffffu));
		const auto u_high = EmitUMin32(state, high_u32, ConstantU32(state, 0xffffu));
		const auto uint_word = Binary(
		    state, spv::OpBitwiseOr, TypeU32(state),
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), u_low, ConstantU32(state, 0xffffu)),
		    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), u_high, ConstantU32(state, 16u)));

		const auto s_low = EmitSMin32(
		    state, EmitSMax32(state, low_u32, ConstantU32(state, 0xffff8000u)),
		    ConstantU32(state, 0x7fffu));
		const auto s_high = EmitSMin32(
		    state, EmitSMax32(state, high_u32, ConstantU32(state, 0xffff8000u)),
		    ConstantU32(state, 0x7fffu));
		const auto sint_word = Binary(
		    state, spv::OpBitwiseOr, TypeU32(state),
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), s_low, ConstantU32(state, 0xffffu)),
		    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), s_high, ConstantU32(state, 16u)));

		packed[word] = Select(state, TypeU32(state), is_uint, uint_word,
		                      Select(state, TypeU32(state), is_sint, sint_word, float_word));
	}
	return ConstructU32Composite(state, components, packed);
}

uint32_t LoadRawBuffer(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                       const MemoryResourceAccess& resource, uint32_t components,
                       uint32_t active) {
	auto&      state  = ctx.state;
	const auto scalar = [&] {
		std::array<uint32_t, 4> values {};
		for (uint32_t component = 0; component < components; component++) {
			values[component] = ZeroUnless(state, active,
			    LoadWordPrepared(ctx, inst, RebaseRawComponent(mem, component), resource));
		}
		return ConstructU32Composite(state, components, values);
	};
	if (!mem.IsCoherentBufferPairLoad(inst.GetOpcode())) return scalar();

	const auto first  = ByteAddress(ctx, inst, mem, resource.byte_offset);
	const auto second = ByteAddress(ctx, inst, RebaseRawComponent(mem, 1), resource.byte_offset);
	const auto wide =
	    PrepareStorageBufferResourceAccess(state, mem, state.storage_buffers[3],
	                                       resource.non_uniform ? resource.descriptor_index : 0u);
	const auto index =
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), first, ConstantU32(state, 3));
	auto atomic =
	    Binary(state, spv::OpIEqual, TypeBool(state),
	           Binary(state, spv::OpBitwiseAnd, TypeU32(state), first, ConstantU32(state, 7)),
	           ConstantU32(state, 0));
	atomic = AndCondition(state, atomic,
	                      Binary(state, spv::OpIEqual, TypeBool(state), second,
	                             EmitAddU32(state, first, ConstantU32(state, 4))));
	// The 64-bit alias requires the entire pair; partial and swizzled reads retain DWORD bounds.
	atomic = AndCondition(state, atomic, EmitMemoryElementInBounds(state, wide, index));
	const auto atomic_label = state.builder.AllocateId(), scalar_label = state.builder.AllocateId();
	const auto merge = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, atomic, atomic_label, scalar_label);
	EmitLabel(state, atomic_label);
	const auto pointer = EmitStorageBufferElementPointer(
	    state, wide, index, TypeStorageBufferElementPointer(state, 64));
	const auto snapshot = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAtomicLoad, TypeU64(state), snapshot, pointer,
	                          ConstantU32(state, spv::ScopeDevice),
	                          ConstantU32(state, spv::MemorySemanticsAcquireMask |
	                                                 spv::MemorySemanticsUniformMemoryMask));
	const std::array<uint32_t, 4> words {
	    EmitCompositeExtractU64(state, snapshot, IR::Value(0u)),
	    EmitCompositeExtractU64(state, snapshot, IR::Value(1u))};
	const auto pair = ConstructU32Composite(state, 2, words);
	state.builder.AddFunction(spv::OpBranch, merge);
	EmitLabel(state, scalar_label);
	const auto fallback    = scalar();
	const auto scalar_exit = state.current_label;
	state.builder.AddFunction(spv::OpBranch, merge);
	EmitLabel(state, merge);
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpPhi, TypeU32Composite(state, 2), result, pair, atomic_label,
	                          fallback, scalar_exit);
	return result;
}

std::array<uint32_t, 5> IndirectBufferLoadKey(const IR::MemoryInfo& mem, uint32_t components) {
	const auto count = (mem.data_bits == 16u && mem.formatted) ? mem.component_count : components;
	return {mem.data_bits, components | (count << 8u), uint32_t(mem.coherent), uint32_t(mem.formatted),
	        mem.typed ? uint32_t(Format::DecodeTBufferFormat(mem.data_format, mem.number_format)) : UINT32_MAX};
}

uint32_t LoadBufferWhere(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                         uint32_t components, uint32_t active) {
	auto&      state  = ctx.state;
	const auto always = ConstantBool(state, true);
	const bool every_lane = !mem.formatted && !mem.IsCoherentBufferPairLoad(inst.GetOpcode()) &&
	                        LoadsInEveryLane(state, mem);
	return EmitValueOrDefaultIfCondition(
	    state, every_lane ? always : active, TypeU32Composite(state, components),
	    ConstantU32CompositeZero(state, components), [&]() {
		    if (mem.kind == IR::ResourceKind::IndirectBuffer) {
			    const auto function = state.indirect_buffer_load_functions.at(IndirectBufferLoadKey(mem, components));
			    const auto args = IndirectBufferArgs(ctx, inst);
			    return EmitHelperCall(state, TypeU32Composite(state, components), function, args);
		    }
		    return EmitBufferAccess(ctx, inst, mem, components, [&](const auto& selected, const auto& resource) {
			    const auto info = Format::GetFormatInfo(
			        selected.formatted ? BufferFormat(ctx, selected) : Prospero::BufferFormat::kInvalid);
			    if (info.type != Format::ComponentType::Unknown) {
				    return LoadFormattedPrepared(ctx, inst, selected, resource, info, components);
			    }
			    if (resource.object_pointer == 0u) return ConstantU32CompositeZero(state, components);
			    return LoadRawBuffer(ctx, inst, selected, resource, components,
			                         every_lane ? active : always);
		    });
	    });
}

constexpr uint32_t MeshWalkTriangleDwords = 6u; // Two per vertex.

// The table's copy of a vertex where the triangle is in the table, else what was loaded.
uint32_t SelectMeshWalkVertex(ValueEmitContext& ctx, uint32_t triangle, uint32_t in_table,
                              uint32_t vertex, uint32_t active, uint32_t loaded) {
	auto&      state  = ctx.state;
	const auto u32    = TypeU32(state);
	const auto stored = EmitLogicalAndBool(state, active, in_table);
	const auto first  = EmitBinaryU32(
	    state, spv::OpIMul, Select(state, u32, in_table, triangle, ConstantU32(state, 0u)),
	    ConstantU32(state, MeshWalkTriangleDwords));
	std::array<uint32_t, 4> values {};
	for (uint32_t component = 0; component < 2u; component++) {
		const auto pointer = state.builder.AllocateId();
		const auto shared  = state.builder.AllocateId();
		const auto other   = state.builder.AllocateId();
		state.builder.AddFunction(
		    spv::OpAccessChain, TypeU32ElementPointer(state, spv::StorageClassWorkgroup), pointer,
		    state.mesh_walk_table,
		    EmitAddU32(state, first, ConstantU32(state, vertex * 2u + component)));
		state.builder.AddFunction(spv::OpLoad, u32, shared, pointer);
		state.builder.AddFunction(spv::OpCompositeExtract, u32, other, loaded, component);
		values[component] = Select(state, u32, stored, shared, other);
	}
	return ConstructU32Composite(state, 2u, values);
}

uint32_t LoadBuffer(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	const auto mem = ctx.Memory(inst);
	const auto active = ctx.Arg(inst, inst.NumArgs() - 1);
	for (const auto& walk: state.mesh_walks) {
		if (walk.limit == 0u) continue;
		const auto index  = std::ranges::find(walk.indices, &inst);
		const auto vertex = std::ranges::find(walk.vertices, &inst);
		if (index == walk.indices.end() && vertex == walk.vertices.end()) continue;
		const auto triangle = ctx.Result(*walk.triangle);
		const auto in_table =
		    Binary(state, spv::OpULessThan, TypeBool(state), triangle, walk.limit);
		const auto loaded = LoadBufferWhere(
		    ctx, inst, mem, components,
		    EmitLogicalAndBool(state, active, EmitLogicalNotBool(state, in_table)));
		// Only the vertex loads use an index, and only for triangles past the table.
		if (index != walk.indices.end()) return loaded;
		return SelectMeshWalkVertex(ctx, triangle, in_table,
		                            static_cast<uint32_t>(vertex - walk.vertices.begin()), active,
		                            loaded);
	}
	return LoadBufferWhere(ctx, inst, mem, components, active);
}

void StoreBuffer(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	EmitIfCondition(state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		const auto mem = ctx.Memory(inst);
		const auto composite = ctx.Arg(inst, inst.NumArgs() - 2);
		EmitBufferAccess(ctx, inst, mem, 0u, [&](const auto& selected, const auto& resource) {
			const auto info = Format::GetFormatInfo(
			    selected.formatted ? BufferFormat(ctx, selected) : Prospero::BufferFormat::kInvalid);
			if (info.type != Format::ComponentType::Unknown) {
				StoreFormattedPrepared(ctx, inst, selected, resource, info, composite, components);
				return;
			}
			for (uint32_t component = 0; component < components; component++) {
				auto data = composite;
				if (components != 1u) {
					data = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), data, composite,
					                          component);
				}
				StoreWordPrepared(ctx, inst, RebaseRawComponent(selected, component), resource, data);
			}
		});
	});
}

uint32_t LoadWideShared(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    state, ctx.Arg(inst, inst.NumArgs() - 1), TypeU32Composite(state, components),
	    ConstantU32CompositeZero(state, components), [&]() {
		    const auto              mem      = ctx.Memory(inst);
		    const auto              resource = PrepareMemoryResourceAccess(state, mem);
		    const auto              base     = ByteAddress(ctx, inst, mem);
		    std::array<uint32_t, 4> values {};
		    for (uint32_t component = 0; component < components; component++) {
			    const auto address   = component == 0u
			                               ? base
			                               : Binary(state, spv::OpIAdd, TypeU32(state), base,
			                                        ConstantU32(state, component * 4u));
			    const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state),
			                                  address, ConstantU32(state, 2));
			    values[component]    = EmitValueOrZeroIfCondition(
			        state, EmitMemoryElementInBounds(state, resource, index),
			        [&]() { return LoadWordInBounds(ctx, resource, index); });
		    }
		    return ConstructU32Composite(state, components, values);
	    });
}

void StoreWideShared(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	EmitIfCondition(state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		const auto mem      = ctx.Memory(inst);
		const auto resource = PrepareMemoryResourceAccess(state, mem);
		const auto base     = ByteAddress(ctx, inst, mem);
		for (uint32_t component = 0; component < components; component++) {
			const auto address = component == 0u ? base
			                                     : Binary(state, spv::OpIAdd, TypeU32(state), base,
			                                              ConstantU32(state, component * 4u));
			const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), address,
			                              ConstantU32(state, 2));
			EmitIfCondition(state, EmitMemoryElementInBounds(state, resource, index),
			                [&]() {
				                StoreWordInBounds(ctx, resource, index, ctx.Arg(inst, component + 1u));
			                });
		}
	});
}

void DefineIndirectBufferFormats(ValueEmitContext& ctx) {
	auto& state = ctx.state;
	const auto type = TypeU32(state);
	constexpr auto format_count =
	    static_cast<uint32_t>(Prospero::BufferFormat::k32_32_32_32Float) + 1u;
	{
		const auto result_type = TypeU32Composite(state, 4);
		const auto function_type = state.builder.Type(spv::OpTypeFunction, result_type, type);
		state.indirect_format_geometry_function = state.builder.AllocateId();
		const auto format = state.builder.AllocateId();
		state.builder.AddName(state.indirect_format_geometry_function,
		                      "indirect_buffer_format_geometry");
		state.builder.AddFunction(spv::OpFunction, result_type,
		                          state.indirect_format_geometry_function,
		                          spv::FunctionControlDontInlineMask, function_type);
		state.builder.AddFunction(spv::OpFunctionParameter, type, format);
		EmitLabel(state, state.builder.AllocateId());
		const auto result = EmitIndexSwitch(
		    state, format, format_count, result_type, [&](uint32_t format) {
			    const auto info = Format::GetFormatInfo(static_cast<Prospero::BufferFormat>(format));
			    return state.builder.Constant(
			        spv::OpConstantComposite, result_type, ConstantU32(state, info.byte_size),
			        ConstantU32(state, std::max(1u, info.component_count)),
			        ConstantU32(state, info.packed_bitfield ? 0u : info.component_bits[0] / 8u),
			        ConstantU32(state, info.byte_size == 0u ? 0u : std::min(4u, info.byte_size) - 1u));
		    });
		state.builder.AddFunction(spv::OpReturnValue, result);
		state.builder.AddFunction(spv::OpFunctionEnd);
	}
	const auto function_type = state.builder.Type(spv::OpTypeFunction, type, type, type, type, type);
	state.indirect_format_function = state.builder.AllocateId();
	const auto format = state.builder.AllocateId();
	const auto selector = state.builder.AllocateId();
	const auto component = state.builder.AllocateId();
	const auto raw = state.builder.AllocateId();
	state.builder.AddName(state.indirect_format_function, "convert_indirect_buffer_format");
	state.builder.AddFunction(spv::OpFunction, type, state.indirect_format_function,
	                          spv::FunctionControlDontInlineMask, function_type);
	state.builder.AddFunction(spv::OpFunctionParameter, type, format);
	state.builder.AddFunction(spv::OpFunctionParameter, type, selector);
	state.builder.AddFunction(spv::OpFunctionParameter, type, component);
	state.builder.AddFunction(spv::OpFunctionParameter, type, raw);
	EmitLabel(state, state.builder.AllocateId());
	const auto result = EmitIndexSwitch(
	    state, format, format_count, TypeU32(state), [&](uint32_t format) {
		    const auto info = Format::GetFormatInfo(static_cast<Prospero::BufferFormat>(format));
		    if (info.type == Format::ComponentType::Unknown) return ConstantU32(state, 0);
		    const auto constant = Select(
		        state, TypeU32(state),
		        Binary(state, spv::OpIEqual, TypeBool(state), selector, ConstantU32(state, 1)),
		        FormattedConstant(ctx, info, FormattedSourceKind::One), ConstantU32(state, 0));
		    return EmitValueOrDefaultIfCondition(
		        state, Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), selector,
		                      ConstantU32(state, 4)),
		        TypeU32(state), constant, [&]() {
			        const auto emit_component = [&](uint32_t component) {
				        return LoadFormattedComponent(
				            ctx, info, {FormattedSourceKind::Memory, component},
				            [&](uint32_t) { return raw; },
				            [&](uint32_t, uint32_t bits) {
					            return Binary(state, spv::OpBitwiseAnd, TypeU32(state), raw,
					                          ConstantU32(state, bits == 8u ? 0xffu : 0xffffu));
				            });
			        };
			        if (!info.packed_bitfield) return emit_component(0u);
			        return EmitIndexSwitch(state, component, info.component_count, TypeU32(state),
			                               emit_component);
		        });
	    });
	state.builder.AddFunction(spv::OpReturnValue, result);
	state.builder.AddFunction(spv::OpFunctionEnd);
}

} // namespace

uint32_t GetBdaPointer(EmitterState& state, uint32_t address) {
	const auto result = state.builder.AllocateId();
	state.bda_pointer_calls++;
	state.builder.AddFunction(spv::OpFunctionCall, TypeU64(state), result,
	                          state.bda_pointer_function, address);
	return result;
}

void EmitHelperFunction(EmitterState& state, uint32_t function, uint32_t result_type,
                        std::span<const uint32_t> types) {
	state.helper_result = 0;
	auto return_type    = result_type;
	if (state.lane_count == 2) {
		state.helper_result = state.builder.DefineGlobalVariable(
		    TypePointer(state, spv::StorageClassPrivate, result_type), spv::StorageClassPrivate);
		state.helper_results.emplace(function, state.helper_result);
		return_type = TypeVoid(state);
	}
	state.builder.AddFunction(spv::OpFunction, return_type, function,
	                          spv::FunctionControlDontInlineMask,
	                          state.builder.Type(spv::OpTypeFunction, return_type, types));
}

void EmitHelperReturn(EmitterState& state, uint32_t value) {
	if (state.helper_result != 0) {
		state.builder.AddFunction(spv::OpStore, state.helper_result, value);
		state.builder.AddFunction(spv::OpReturn);
	} else {
		state.builder.AddFunction(spv::OpReturnValue, value);
	}
}

uint32_t EmitHelperCall(EmitterState& state, uint32_t result_type, uint32_t function,
                        std::span<const uint32_t> args) {
	const auto result   = state.builder.AllocateId();
	const auto variable = state.helper_results.find(function);
	if (variable == state.helper_results.end()) {
		state.builder.AddFunction(spv::OpFunctionCall, result_type, result, function, args);
		return result;
	}
	state.builder.AddFunction(spv::OpFunctionCall, TypeVoid(state), state.builder.AllocateId(),
	                          function, args);
	state.builder.AddFunction(spv::OpLoad, result_type, result, variable->second);
	return result;
}

void DefineIndirectBufferLoads(ValueEmitContext& ctx) {
	auto& state = ctx.state;
	const auto components_of = [&](const IR::Inst& inst) {
		if (inst.GetOpcode() == IR::ValueOpcode::ReadConstBuffer) return 0u;
		const auto components = IR::BufferComponentCount(inst.GetOpcode());
		return components != 0u && ctx.Memory(inst).kind == IR::ResourceKind::IndirectBuffer &&
		               ctx.Memory(inst).SupportsIndirectBufferLoad(inst.GetOpcode())
		           ? components : 0u;
	};
	// One polling caller keeps the loads of the function it shares Volatile.
	std::set<std::array<uint32_t, 5>> polled;
	for (const auto* block: state.program.blocks) {
		for (const auto& inst: *block) {
			if (components_of(inst) == 1u && ctx.Memory(inst).coherent && LoopsWithoutSync(state, block)) {
				polled.insert(IndirectBufferLoadKey(ctx.Memory(inst), 1u));
			}
		}
	}
	for (const auto* block: state.program.blocks) {
		for (const auto& inst: *block) {
			const auto components = components_of(inst);
			if (components == 0u) continue;
			const auto& memory = ctx.Memory(inst);
			auto [entry, inserted] = state.indirect_buffer_load_functions.try_emplace(
			    IndirectBufferLoadKey(memory, components), 0u);
			if (!inserted) continue;
			if (memory.formatted && !memory.typed && state.indirect_format_function == 0u) {
				DefineIndirectBufferFormats(ctx);
			}
			const auto function = entry->second = state.builder.AllocateId();
			const auto type = TypeU32(state);
			const auto result_type = TypeU32Composite(state, components);
			const auto count =
			    (memory.data_bits == 16u && memory.formatted) ? memory.component_count : components;
			const auto name = "load_indirect_buffer_" + std::to_string(memory.data_bits) + "x" +
			                  std::to_string(components) + (memory.coherent ? "_coherent" : "") +
			                  (memory.formatted ? "_formatted" : "") +
			                  (memory.data_bits == 16u && memory.formatted
			                       ? "_c" + std::to_string(count)
			                       : "");
			state.builder.AddName(function, name.c_str());
			std::array<uint32_t, 8> args;
			args.fill(type);
			EmitHelperFunction(state, function, result_type, args);
			for (auto& arg: args) {
				arg = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpFunctionParameter, type, arg);
			}
			EmitLabel(state, state.builder.AllocateId());
			state.helper_polls = polled.contains(entry->first);
			const auto buffer = PrepareIndirectBuffer(state, args);
			const auto result = memory.typed ? LoadIndirectTyped(ctx, buffer, memory, components)
			    : memory.formatted
			        ? LoadIndirectFormatted(ctx, buffer, components, count, memory.data_bits,
			                                memory.coherent)
			        : LoadIndirectBuffer(ctx, buffer, memory.data_bits, components, memory.coherent);
			EmitHelperReturn(state, result);
			state.builder.AddFunction(spv::OpFunctionEnd);
		}
	}
}

// The page of a guest address and its page table entry, 0 where no buffer backs it.
static std::pair<uint32_t, uint32_t> LoadPageEntry(EmitterState& state, uint32_t address) {
	const auto type     = TypeU64(state);
	const auto extended = Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), address,
	                             ConstantU64(state, LibKernel::Memory::kExtendedMemoryBase));
	const auto packed   = Select(
	    state, type, extended,
	    Binary(state, spv::OpISub, type, address,
	           ConstantU64(state, LibKernel::Memory::kExtendedMemoryBase - LOWER_ADDRESS_SIZE)),
	    address);
	const auto page64        = Binary(state, spv::OpShiftRightLogical, type, packed,
	                                  ConstantU32(state, BufferCache::CACHING_PAGEBITS));
	const auto page          = Unary(state, spv::OpUConvert, TypeU32(state), page64);
	const auto entry_pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypeStorageBufferElementPointer(state, 64),
	                          entry_pointer, state.bda_pagetable_variable, ConstantU32(state, 0),
	                          page);
	const auto entry = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, type, entry, entry_pointer);
	return {page, entry};
}

void FindPageBases(ValueEmitContext& ctx) {
	auto&       state   = ctx.state;
	const auto& program = state.program;
	// An inactive lane may hold any address, and only robust access bounds the page table then.
	if (!program.info.uses_dma || !state.profile.robust_buffer_access || program.dispatcher_fallback) {
		return;
	}
	// The values an address is made of, without the constant of the load.
	const auto parts = [](const IR::MemoryInfo& mem, const IR::Inst& load) {
		std::array<IR::Value, 3> values {load.Arg(1).Resolve(), IR::Value(0u), IR::Value(0u)};
		if (mem.kind == IR::ResourceKind::IndirectBuffer) {
			const auto& handle = *load.Arg(0).ResolveInstruction();
			values[1]          = handle.Arg(0).Resolve();
			values[2]          = handle.Arg(1).Resolve();
		} else if (mem.address_is_full) {
			values[1] = load.Arg(2).Resolve();
		} else {
			const auto* handle = load.Arg(0).Resolve().TryInstruction();
			if (handle != nullptr && handle->GetOpcode() == IR::ValueOpcode::GetAddressResource &&
			    handle->NumArgs() == 2) {
				values[1] = handle->Arg(0).Resolve();
				values[2] = handle->Arg(1).Resolve();
			}
		}
		return values;
	};
	// The inner loops of the cloth solver, which has hundreds of loads, read by scalar loads and
	// through run-time V#s, and many addresses serve one load. The ray traversal
	// 0xd32c993b8a2f732e, with few loads, got 6 % slower with entries for one load.
	size_t loads = 0;
	for (const auto* block: program.blocks) {
		loads += std::ranges::count_if(*block, [](const auto& inst) {
			return IR::AddressOpcodeInfoOf(inst.GetOpcode()).access == IR::AddressAccess::Read;
		});
	}
	const bool many = loads > 32u && !program.info.bvh;
	struct Group {
		std::array<IR::Value, 3>     values;
		bool                         full;
		IR::ResourceKind             kind; // Global for Flat too.
		std::vector<const IR::Inst*> loads;
	};
	std::vector<Group>                            groups;
	std::unordered_map<const IR::Inst*, uint32_t> order;
	std::unordered_map<const IR::Block*, const IR::Inst*> first_of_block; // Behind the phis.
	for (const auto* block: program.blocks) {
		for (const auto& inst: *block) {
			order.emplace(&inst, static_cast<uint32_t>(order.size()));
			if (inst.GetOpcode() != IR::ValueOpcode::Phi) first_of_block.emplace(block, &inst);
			const bool by_buffer = inst.GetOpcode() == IR::ValueOpcode::ReadConstBuffer;
			if (!by_buffer &&
			    IR::AddressOpcodeInfoOf(inst.GetOpcode()).access != IR::AddressAccess::Read) {
				continue;
			}
			const auto& mem  = ctx.Memory(inst);
			const auto  kind = mem.kind == IR::ResourceKind::Flat ? IR::ResourceKind::Global : mem.kind;
			const bool  scalar = kind == (by_buffer ? IR::ResourceKind::IndirectBuffer
			                                        : IR::ResourceKind::ScalarAddress);
			if ((scalar ? !many || mem.planning_only : by_buffer || kind != IR::ResourceKind::Global) ||
			    mem.offset >= BufferCache::CACHING_PAGESIZE) {
				continue; // Offsets are signed, so this leaves out negative ones too.
			}
			const auto values = parts(mem, inst);
			auto group = std::ranges::find_if(groups, [&](const Group& other) {
				return other.full == mem.address_is_full && other.kind == kind &&
				       other.values == values;
			});
			if (group == groups.end()) {
				group = groups.insert(
				    group, Group {.values = values, .full = mem.address_is_full, .kind = kind});
			}
			group->loads.push_back(&inst);
		}
	}
	for (const auto& group: groups) {
		if (group.loads.size() < 2u && !many) continue;
		// Every value dominates the loads, so the last one emitted is dominated by the others.
		const IR::Inst* last = nullptr;
		for (const auto& value: group.values) {
			const auto* inst = value.TryInstruction();
			if (inst == nullptr) continue;
			if (!order.contains(inst)) {
				last = nullptr;
				break;
			}
			if (last == nullptr || order.at(inst) > order.at(last)) last = inst;
		}
		if (last == nullptr) continue;
		size_t after = 1;
		if (last->GetOpcode() == IR::ValueOpcode::Phi) {
			const auto first = first_of_block.find(last->Parent());
			if (first == first_of_block.end()) continue;
			last  = first->second;
			after = 0;
		}
		const auto index = static_cast<uint32_t>(state.page_bases.size());
		state.page_bases.push_back({.load = group.loads.front()});
		state.page_bases_at[after][last].push_back(index);
		for (const auto* load: group.loads) state.page_base_of_load.emplace(load, index);
	}
}

void EmitPageEntries(ValueEmitContext& ctx, const IR::Inst& inst, size_t after) {
	auto&       state = ctx.state;
	const auto& bases = state.page_bases_at[after];
	if (bases.empty()) return;
	const auto found = bases.find(&inst);
	if (found == bases.end()) return;
	for (const auto index: found->second) {
		auto& base = state.page_bases[index];
		auto  mem  = ctx.Memory(*base.load);
		mem.offset = 0;
		const auto address =
		    mem.kind == IR::ResourceKind::IndirectBuffer
		        ? IndirectScalarAddress(ctx, *base.load, IndirectScalarOffset(ctx, *base.load, 0u))
		        : GuestAddress(ctx, *base.load, mem);
		base.entry[ctx.half]  = LoadPageEntry(state, address).second;
		base.offset[ctx.half] = Binary(
		    state, spv::OpBitwiseAnd, TypeU32(state),
		    Unary(state, spv::OpUConvert, TypeU32(state), address),
		    ConstantU32(state, static_cast<uint32_t>(BufferCache::CACHING_PAGESIZE - 1u)));
		state.builder.AddName(base.entry[ctx.half], "page_entry");
	}
}

void DefineGetBdaPointer(EmitterState& state) {
	if (!state.program.info.uses_dma) {
		return;
	}
	const auto type            = TypeU64(state);
	const auto function_type   = state.builder.Type(spv::OpTypeFunction, type, type);
	state.bda_pointer_function = state.builder.AllocateId();
	const auto address         = state.builder.AllocateId();
	const auto entry_label     = state.builder.AllocateId();
	state.builder.AddName(state.bda_pointer_function, "get_bda_pointer");
	// Inlining makes the code of a few loads smaller, but NVIDIA compiles the shaders with hundreds
	// of them twice as long and to 40 % more code.
	size_t loads = 0;
	for (const auto* block: state.program.blocks) {
		loads += std::ranges::count_if(*block, [](const auto& inst) {
			return IR::AddressOpcodeInfoOf(inst.GetOpcode()).access == IR::AddressAccess::Read;
		});
	}
	state.builder.AddFunction(spv::OpFunction, type, state.bda_pointer_function,
	                          loads <= 32u ? spv::FunctionControlMaskNone
	                                       : spv::FunctionControlDontInlineMask, function_type);
	state.builder.AddFunction(spv::OpFunctionParameter, type, address);
	EmitLabel(state, entry_label);

	const auto [page, entry] = LoadPageEntry(state, address);
	const auto unbacked =
	    Binary(state, spv::OpIEqual, TypeBool(state), entry, ConstantU64(state, 0));
	const auto fault_label = state.builder.AllocateId();
	const auto merge_label = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, unbacked, fault_label, merge_label);

	EmitLabel(state, fault_label);
	RecordBdaFault(state, page);
	state.builder.AddFunction(spv::OpReturnValue, ConstantU64(state, 0));

	EmitLabel(state, merge_label);
	const auto offset = Binary(state, spv::OpBitwiseAnd, type, address,
	                           ConstantU64(state, BufferCache::CACHING_PAGESIZE - 1));
	state.builder.AddFunction(spv::OpReturnValue, Binary(state, spv::OpIAdd, type, entry, offset));
	state.builder.AddFunction(spv::OpFunctionEnd);
}

uint32_t EmitAtomic32(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem = ctx.Memory(inst);
	return EmitAtomicAccess(ctx, inst, mem, [&](uint32_t pointer) {
		const auto scope =
		    mem.kind == IR::ResourceKind::Lds ? spv::ScopeWorkgroup : spv::ScopeDevice;
		const auto old = EmitAtomicOperation(ctx, inst, pointer, scope);
		EmitAtomicMemoryBarrier(ctx.state, mem.kind);
		return old;
	});
}

uint32_t EmitBufferAtomic64(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem   = ctx.Memory(inst);
	auto&       state = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    state, ctx.Arg(inst, inst.NumArgs() - 1), TypeU64(state), ConstantU64(state, 0), [&]() {
		    const auto resource =
		        PrepareStorageBufferResourceAccess(state, mem, state.storage_buffers[3]);
		    const auto byte_address = ByteAddress(ctx, inst, mem);
		    const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), byte_address,
		                              ConstantU32(state, 3u));
		    return EmitValueOrDefaultIfCondition(
		        state, EmitMemoryElementInBounds(state, resource, index), TypeU64(state),
		        ConstantU64(state, 0), [&]() {
			        const auto pointer = EmitStorageBufferElementPointer(
			            state, resource, index, TypeStorageBufferElementPointer(state, 64));
			        const auto old = EmitAtomicOperation(ctx, inst, pointer, spv::ScopeDevice);
			        EmitAtomicMemoryBarrier(state, mem.kind);
			        return old;
		        });
	    });
}

void EmitSharedAtomic64(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	const auto& mem = ctx.Memory(inst);
	EnsureLdsStorage(state);
	const auto address = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                            ByteAddress(ctx, inst, mem), ConstantU32(state, 0xfff8u));
	const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), address,
	                          ConstantU32(state, 3u));
	const auto in_bounds = Binary(state, spv::OpULessThan, TypeBool(state), index,
	                              ConstantU32(state, LdsDwordCount(state) / 2u));
	const auto active = EmitLogicalAndBool(state, ctx.Arg(inst, inst.NumArgs() - 1), in_bounds);
	const auto emit = [&]() {
		auto native_index = index;
		auto semantics = spv::MemorySemanticsWorkgroupMemoryMask;
		if (state.lds_storage_class == spv::StorageClassStorageBuffer) {
			native_index = EmitAddU32(state, index, EmitBinaryU32(
			    state, spv::OpShiftRightLogical, state.lds_base_dwords, ConstantU32(state, 1)));
			semantics = spv::MemorySemanticsUniformMemoryMask;
		}
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(
		    spv::OpAccessChain, TypePointer(state, state.lds_storage_class, TypeU64(state)),
		    pointer, state.lds_u64_variable, ConstantU32(state, 0), native_index);
		const auto old = state.builder.AllocateId();
		const auto opcode = SpirvAtomicOpcode(inst.GetOpcode());
		const auto scope = ConstantU32(state, spv::ScopeWorkgroup);
		const auto acquire_release =
		    ConstantU32(state, spv::MemorySemanticsAcquireReleaseMask | semantics);
		if (opcode == spv::OpAtomicCompareExchange) {
			// RDNA2 DS compares DATA and stores DATA2, opposite to BUFFER atomics.
			state.builder.AddFunction(
			    opcode, TypeU64(state), old, pointer, scope, acquire_release,
			    ConstantU32(state, spv::MemorySemanticsAcquireMask | semantics),
			    ctx.Arg(inst, 2), ctx.Arg(inst, 1));
		} else {
			state.builder.AddFunction(opcode, TypeU64(state), old, pointer, scope,
			                          acquire_release, ctx.Arg(inst, 1));
		}
		return old;
	};
	if (inst.HasUses()) {
		ctx.Define(inst, EmitValueOrDefaultIfCondition(
		    state, active, TypeU64(state), ConstantU64(state, 0), emit));
	} else {
		EmitIfCondition(state, active, emit);
	}
}

uint32_t EmitBufferFloatAtomic(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem       = ctx.Memory(inst);
	const bool  max_value = inst.GetOpcode() == IR::ValueOpcode::BufferAtomicFMax32;
	return EmitAtomicUpdate(ctx, inst, mem,
	                        [max_value](EmitterState& state, uint32_t old, uint32_t value) {
		                        return EmitFloatAtomicReplacement(state, old, value, max_value);
	                        });
}

void EmitSharedFloatAtomic(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem       = ctx.Memory(inst);
	const bool  max_value = inst.GetOpcode() == IR::ValueOpcode::SharedAtomicFMax32;
	EmitAtomicUpdate(ctx, inst, mem,
	                 [max_value](EmitterState& state, uint32_t old, uint32_t value) {
		                 return EmitDsFloatAtomicReplacement(state, old, value, max_value);
	                 });
}

uint32_t EmitAppendConsume(ValueEmitContext& ctx, const IR::Inst& inst) {
	const bool append = inst.GetOpcode() == IR::ValueOpcode::DataAppend;
	auto&      state  = ctx.state;
	if (ctx.half == 1) {
		return ctx.other_half->Def(IR::Value(const_cast<IR::Inst*>(&inst)));
	}
	const auto mem           = ctx.Memory(inst);
	const auto offset        = mem.offset & 0xfffcu;
	auto       address       = ConstantU32(state, offset);
	uint32_t   region_bounds = 0;
	if (mem.kind == IR::ResourceKind::Gds) {
		const auto m0 = ctx.Arg(inst, 0);
		const auto base =
		    Binary(state, spv::OpShiftRightLogical, TypeU32(state), m0, ConstantU32(state, 16));
		const auto size =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), m0, ConstantU32(state, 0xffffu));
		address = Binary(state, spv::OpIAdd, TypeU32(state), base, address);
		// The entire M0 region must fit the PS5's 48 KiB GDS partition.
		region_bounds = AndCondition(
		    state, Binary(state, spv::OpULessThan, TypeBool(state),
		                  ConstantU32(state, offset + 3u), size),
		    Binary(state, spv::OpULessThanEqual, TypeBool(state),
		           Binary(state, spv::OpIAdd, TypeU32(state), base, size),
		           ConstantU32(state, 0xc000u)));
	}
	const auto index =
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), address, ConstantU32(state, 2));
	const auto access = PrepareMemoryResourceAccess(state, mem);
	// Elect and count from the guest EXEC words, which V_MBCNT also ranks lanes by.
	const auto low   = ctx.Arg(inst, 1);
	const auto high  = ctx.Arg(inst, 2);
	const auto count = Binary(state, spv::OpIAdd, TypeU32(state),
	                          Unary(state, spv::OpBitCount, TypeU32(state), low),
	                          Unary(state, spv::OpBitCount, TypeU32(state), high));
	const auto mask  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(state, 4), mask, low, high,
	                          ConstantU32(state, 0), ConstantU32(state, 0));
	const auto first = ctx.FirstLane(mask);
	const auto source_lane =
	    state.lane_count == 2
	        ? Binary(state, spv::OpBitwiseAnd, TypeU32(state), first, ConstantU32(state, 31))
	        : first;
	const auto is_first       = Binary(state, spv::OpIEqual, TypeBool(state),
	                                   EmitSubgroupLocalInvocationId(state), source_lane);
	auto bounds = EmitMemoryElementInBounds(state, access, index);
	if (mem.kind == IR::ResourceKind::Gds) {
		bounds = AndCondition(state, bounds, region_bounds);
	}
	const auto condition = AndCondition(
	    state, is_first,
	    AndCondition(state,
	                 Binary(state, spv::OpINotEqual, TypeBool(state), count, ConstantU32(state, 0)),
	                 bounds));
	const auto atomic = EmitValueOrZeroIfCondition(state, condition, [&]() {
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(append ? spv::OpAtomicIAdd : spv::OpAtomicISub, TypeU32(state),
		                          value, EmitMemoryElementPointer(state, access, index),
		                          ConstantU32(state, mem.kind == IR::ResourceKind::Gds
		                                                 ? spv::ScopeDevice
		                                                 : spv::ScopeWorkgroup),
		                          ConstantU32(state, spv::MemorySemanticsMaskNone), count);
		return value;
	});
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, TypeU32(state), result,
	                          ConstantU32(state, spv::ScopeSubgroup), atomic, source_lane);
	return result;
}

uint32_t EmitReadConst(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	if (state.flattened_srt_uniform_variable != 0) {
		const auto word    = inst.Arg(1).Resolve().U32();
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain,
		                          TypePointer(state, spv::StorageClassUniform, TypeU32(state)), pointer,
		                          state.flattened_srt_uniform_variable, ConstantU32(state, 0),
		                          ConstantU32(state, word / 4u), ConstantU32(state, word % 4u));
		return EmitNative<spv::OpLoad, IR::Type::U32>(state, pointer);
	}
	if (state.flattened_srt_variable == 0) {
		ctx.Fail(inst, "requires the flattened SRT descriptor");
	}
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypeStorageBufferElementPointer(state), pointer,
	                          state.flattened_srt_variable, ConstantU32(state, 0),
	                          ctx.Arg(inst, 1));
	return EmitNative<spv::OpLoad, IR::Type::U32>(state, pointer);
}

void EmitReadConstBuffer(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto mem = ctx.Memory(inst);
	if (mem.planning_only) return;
	if (mem.kind == IR::ResourceKind::IndirectBuffer) {
		ctx.Define(inst, LoadIndirectScalarBuffer(ctx, inst));
		return;
	}
	auto& state        = ctx.state;
	mem.kind           = IR::ResourceKind::ScalarBuffer;
	const auto offset = inst.Arg(1).Resolve();
	auto       index  = offset.IsImmediate()
	                        ? ConstantU32(state, (offset.U32() >> 2u) + (mem.offset >> 2u))
	                        : Binary(state, spv::OpShiftRightLogical, TypeU32(state),
	                                 ctx.Arg(inst, 1), ConstantU32(state, 2));
	if (!offset.IsImmediate() && mem.offset >= 4u) {
		index = Binary(state, spv::OpIAdd, TypeU32(state), index, ConstantU32(state, mem.offset >> 2u));
	}
	const auto access    = PrepareMemoryResourceAccess(state, mem, 0u, true);
	// Scalar buffer addressing aligns the base and each offset independently.
	auto element = Binary(
	    state, spv::OpIAdd, TypeU32(state), index,
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), access.byte_offset, ConstantU32(state, 2)));
	// The device computes byte offsets in 32 bits, so elements from 2^30 on would wrap back into
	// the range; the host prefix adds at most 63.
	constexpr uint32_t last_element = UINT32_MAX >> 2u;
	if (state.profile.robust_buffer_access &&
	    (!offset.IsImmediate() || (offset.U32() >> 2u) + (mem.offset >> 2u) > last_element - 63u)) {
		element = EmitGlsl<GLSLstd450UMin, IR::Type::U32>(state, element,
		                                                  ConstantU32(state, last_element));
	}
	const auto condition = EmitStorageElementInBounds(state, access, element);
	ctx.Define(inst, EmitValueOrZeroIfCondition(state, condition, [&]() {
		           return EmitNative<spv::OpLoad, IR::Type::U32>(
		               state, EmitMemoryElementPointer(state, access, element));
	           }));
}

uint32_t EmitLoadDeviceAddressU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	return EmitValueOrZeroIfCondition(state, ctx.Arg(inst, 3), [&]() {
		const auto address = Binary(
		    state, spv::OpIAdd, TypeU64(state), PackU64(state, ctx.Arg(inst, 0), ctx.Arg(inst, 1)),
		    Unary(state, spv::OpUConvert, TypeU64(state), ctx.Arg(inst, 2)));
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(
		    spv::OpLoad, TypeU32(state), value,
		    Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), address),
		    spv::MemoryAccessAlignedMask, 4u);
		return value;
	});
}

uint32_t EmitGetBufferResourceIndex(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& buffer = ctx.state.program.info.buffers.at(inst.Flags<uint32_t>());
	if (buffer.indirect_resources.empty()) return ConstantU32(ctx.state, 0u);
	return EmitIndirectResourceIndex(ctx.state, ctx.Arg(inst, 0), EmitTableOffset(ctx.state, &buffer),
	                                 buffer.indirect_search_iterations, UINT32_MAX);
}

void EmitLoadMemory(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto  op  = inst.GetOpcode();
	const auto& mem = ctx.Memory(inst);
	if (op == IR::ValueOpcode::LoadAddressU32 && mem.planning_only) return;
	const auto buffer_components = IR::BufferComponentCount(op);
	const auto shared_components = IR::SharedComponentCount(op);
	const auto address_info      = IR::AddressOpcodeInfoOf(op);
	uint32_t   value;
	if (mem.kind == IR::ResourceKind::FlatLocal)
		value = LoadLocalFlat(ctx, inst);
	else if (buffer_components > 1u ||
	         (buffer_components == 1u && mem.kind == IR::ResourceKind::IndirectBuffer) ||
	         (op == IR::ValueOpcode::LoadBufferU32 && mem.formatted))
		value = LoadBuffer(ctx, inst, buffer_components);
	else if (shared_components > 1u)
		value = LoadWideShared(ctx, inst, shared_components);
	else if (mem.kind == IR::ResourceKind::ScalarAddress)
		value = LoadTranslatedDword(
		    ctx, LookUpNearBase(ctx, inst, GuestAddress(ctx, inst, mem), mem.offset & ~3u), false);
	else if (address_info.access == IR::AddressAccess::Read &&
	         mem.kind != IR::ResourceKind::Scratch)
		value = LoadBda(ctx, inst, GuestAddress(ctx, inst, mem), ctx.Arg(inst, inst.NumArgs() - 1),
		                address_info.data_bits);
	else if (inst.GetType() == IR::Type::U8)
		value = LoadSubword(ctx, inst, mem, 8);
	else if (inst.GetType() == IR::Type::U16)
		value = LoadSubword(ctx, inst, mem, 16);
	else
		value = LoadWord(ctx, inst, mem);
	ctx.Define(inst, value);
}

void EmitStoreMemory(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto  op                = inst.GetOpcode();
	const auto& mem               = ctx.Memory(inst);
	const auto  buffer_components = IR::BufferComponentCount(op);
	const auto  shared_components = IR::SharedComponentCount(op);
	const auto  type              = inst.Arg(inst.NumArgs() - 2).GetType();
	if (mem.kind == IR::ResourceKind::FlatLocal)
		StoreLocalFlat(ctx, inst);
	else if (buffer_components > 1u)
		StoreBuffer(ctx, inst, buffer_components);
	else if (shared_components > 1u)
		StoreWideShared(ctx, inst, shared_components);
	else if (op == IR::ValueOpcode::StoreBufferU32 && mem.formatted)
		StoreBuffer(ctx, inst, 1u);
	else if (type == IR::Type::U8)
		StoreSubword(ctx, inst, mem, 8);
	else if (type == IR::Type::U16)
		StoreSubword(ctx, inst, mem, 16);
	else
		StoreWord(ctx, inst, mem);
}

uint32_t EmitSharedIncDec(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto replacement =
	    inst.GetOpcode() == IR::ValueOpcode::SharedAtomicInc32 ? AtomicIncrement : AtomicDecrement;
	return EmitAtomicUpdate(ctx, inst, ctx.Memory(inst), replacement);
}

void EmitSharedAtomicMaskedOr32(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto keep = Unary(ctx.state, spv::OpNot, TypeU32(ctx.state), ctx.Arg(inst, 1));
	EmitAtomicUpdate(ctx, inst, ctx.Memory(inst),
	                 [keep](EmitterState& state, uint32_t old, uint32_t value) {
		                 return Binary(state, spv::OpBitwiseOr, TypeU32(state),
		                               Binary(state, spv::OpBitwiseAnd, TypeU32(state), old, keep), value);
	                 });
}

uint32_t EmitSwizzleU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	state.builder.AddFunction(spv::OpStore, ctx.scratch_u32_variable, ctx.Arg(inst, 0));
	const auto source = EmitNative<spv::OpLoad, IR::Type::U32>(state, ctx.scratch_u32_variable);
	const auto target = EmitDsSwizzleTargetLane(state, EmitSubgroupLocalInvocationId(state),
	                                            inst.Arg(1).IsImmediate() ? inst.Arg(1).U32() : 0);
	return EmitDsMaskedLaneRead(state, source, target, ctx.Arg(inst, 2));
}

uint32_t EmitPermuteU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state   = ctx.state;
	auto       lane    = EmitSubgroupLocalInvocationId(state);
	if (state.lane_count == 2) {
		lane = Binary(state, spv::OpBitwiseAnd, TypeU32(state), lane, ConstantU32(state, 31));
	}
	const auto address = ctx.Arg(inst, 1);
	const auto word    = Binary(state, spv::OpShiftRightLogical, TypeU32(state), lane,
	                            ConstantU32(state, 5));
	const auto ballot_word = [&](uint32_t predicate) {
		const auto ballot = state.builder.AllocateId();
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpGroupNonUniformBallot, TypeU32Vector(state, 4), ballot,
		                          ConstantU32(state, spv::ScopeSubgroup), predicate);
		state.builder.AddFunction(spv::OpVectorExtractDynamic, TypeU32(state), result, ballot, word);
		return result;
	};
	// RDNA2 permutes independently within each 32-lane half. Intersect the source
	// address bit ballots to find this destination's enabled writers without LDS.
	auto writers = ballot_word(ctx.Arg(inst, 2));
	for (uint32_t bit = 0; bit < 5; ++bit) {
		const auto address_bit = Binary(state, spv::OpBitwiseAnd, TypeU32(state), address,
		                                ConstantU32(state, 1u << (bit + 2)));
		const auto mask = ballot_word(Binary(state, spv::OpINotEqual, TypeBool(state),
		                                      address_bit, ConstantU32(state, 0)));
		const auto lane_bit = Binary(state, spv::OpBitwiseAnd, TypeU32(state), lane,
		                             ConstantU32(state, 1u << bit));
		const auto selected = Select(
		    state, TypeU32(state),
		    Binary(state, spv::OpINotEqual, TypeBool(state), lane_bit, ConstantU32(state, 0)),
		    mask, Unary(state, spv::OpNot, TypeU32(state), mask));
		writers = Binary(state, spv::OpBitwiseAnd, TypeU32(state), writers, selected);
	}
	const auto active = Binary(state, spv::OpINotEqual, TypeBool(state), writers,
	                           ConstantU32(state, 0));
	const auto base = Binary(state, spv::OpBitwiseAnd, TypeU32(state), lane,
	                         ConstantU32(state, ~31u));
	const auto source = Select(state, TypeU32(state), active,
	                           Binary(state, spv::OpBitwiseOr, TypeU32(state), base,
	                                  EmitFindUMsb32(state, writers)), lane);
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, TypeU32(state), result,
	                          ConstantU32(state, spv::ScopeSubgroup), ctx.Arg(inst, 0), source);
	return Select(state, TypeU32(state), active, result, ConstantU32(state, 0));
}

uint32_t EmitBpermuteU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state  = ctx.state;
	const auto source = ctx.Arg(inst, 0);
	const auto index  = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                           Binary(state, spv::OpShiftRightLogical, TypeU32(state),
	                                  ctx.Arg(inst, 1), ConstantU32(state, 2)),
	                           ConstantU32(state, 31));
	const auto base   = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                           EmitSubgroupLocalInvocationId(state), ConstantU32(state, ~31u));
	const auto target = Binary(state, spv::OpBitwiseOr, TypeU32(state), base, index);
	return EmitDsMaskedLaneRead(state, source, target, ctx.Arg(inst, 2));
}

// Whether `ready` holds for the count and for everything the descriptors of a walk's loads need.
template <class Ready>
static bool MeshWalkInputs(ValueEmitContext& ctx, const MeshWalk& walk, const Ready& ready) {
	const auto descriptor_ready = [&](const IR::Inst* load) {
		const auto& mem    = ctx.Memory(*load);
		const auto& handle = *load->Arg(0).ResolveInstruction();
		if (mem.kind == IR::ResourceKind::IndirectBuffer) {
			return ready(handle.Arg(0)) && ready(handle.Arg(1)) && ready(handle.Arg(2)) &&
			       ready(handle.Arg(3));
		}
		return ctx.state.program.info.buffers[mem.resource].indirect_root != mem.resource ||
		       ready(handle.Arg(0));
	};
	return ready(walk.bound->Arg(1)) && std::ranges::all_of(walk.indices, descriptor_ready) &&
	       std::ranges::all_of(walk.vertices, descriptor_ready);
}

void FindMeshWalks(ValueEmitContext& ctx) {
	using Op            = IR::ValueOpcode;
	auto&       state   = ctx.state;
	const auto& program = state.program;
	if (!PlacesMeshParticles(program.shader_hash)) return;
	const auto* workgroup = ShaderWorkgroupInput(program.stage, state.input_info);
	if (workgroup == nullptr || program.dispatcher_fallback ||
	    InputVariableForKind(state, IR::StageInputKind::LocalInvocationIndex) == 0u) {
		return;
	}
	// The table is filled between barriers. Only a group of one wave is sure to reach them together.
	uint64_t threads = 1;
	for (const auto count: workgroup->threads_num) threads *= std::max(count, 1u);
	if (threads > program.wave_size) return;
	state.mesh_walk_lanes = state.lane_count == 2 ? 32u : static_cast<uint32_t>(threads);
	// shortcut: 32 KiB with the guest's LDS, which every desktop GPU has. Triangles past the table are
	// loaded in the loop as before; raise it to maxComputeSharedMemorySize for larger meshes.
	constexpr uint32_t shared_bytes = 32u * 1024u;
	const auto lds_bytes = program.info.uses_lds ? workgroup->lds_size_dwords * 4u : 0u;
	state.mesh_walk_capacity = (shared_bytes - std::min(lds_bytes, shared_bytes)) /
	                           (MeshWalkTriangleDwords * 4u);
	// Whole rounds, as every invocation stores in every round.
	state.mesh_walk_capacity -= state.mesh_walk_capacity % state.mesh_walk_lanes;
	if (state.mesh_walk_capacity == 0u) return;

	const auto instruction = [](IR::Value value) -> const IR::Inst* {
		return value.Resolve().TryInstruction();
	};
	// The operand next to an immediate one.
	const auto beside_immediate = [&](const IR::Inst* inst, Op opcode,
	                                  uint32_t& immediate) -> const IR::Inst* {
		if (inst == nullptr || inst->GetOpcode() != opcode) return nullptr;
		for (size_t arg = 0; arg < 2u; arg++) {
			const auto value = inst->Arg(arg).Resolve();
			if (!value.IsImmediate()) continue;
			immediate = value.U32();
			return instruction(inst->Arg(1u - arg));
		}
		return nullptr;
	};
	// Every lane of one round must load the same: no offsets by register, no thread id in the address.
	const auto same_in_every_lane = [&](const IR::Inst& load) {
		auto mem = ctx.Memory(load);
		if (!mem.formatted || mem.coherent || !load.Arg(2).Resolve().IsImmediate() ||
		    !load.Arg(3).Resolve().IsImmediate()) {
			return false;
		}
		// EmitMeshWalkTables tests the thread id bit of these when the shader runs.
		if (mem.kind == IR::ResourceKind::IndirectBuffer) return true;
		if (mem.kind != IR::ResourceKind::Buffer) return false;
		const auto adds_thread_id = [&](uint32_t resource) {
			mem.resource = resource;
			return (StorageBufferPackedStride(state, mem) & (1u << 20u)) != 0u;
		};
		const auto& candidates = program.info.buffers.at(mem.resource).indirect_resources;
		return !adds_thread_id(mem.resource) && std::ranges::none_of(candidates, adds_thread_id);
	};
	for (const auto* block: program.blocks) {
		for (const auto& load: *block) {
			if (load.GetOpcode() != Op::LoadBufferU32x2) continue;
			const auto* index = instruction(load.Arg(1));
			if (index == nullptr || index->GetOpcode() != Op::LoadBufferU32 || index->UseCount() != 1u ||
			    !same_in_every_lane(load) || !same_in_every_lane(*index)) {
				continue;
			}
			// The index of the index is triangle * 3 + vertex.
			uint32_t    vertex = 0, factor = 0;
			const auto* product = instruction(index->Arg(1));
			if (const auto* base = beside_immediate(product, Op::IAdd32, vertex); base != nullptr) {
				product = base;
			}
			const auto* triangle = beside_immediate(product, Op::IMul32, factor);
			const auto* active   = instruction(load.Arg(4));
			if (triangle == nullptr || factor != 3u || vertex >= 3u || active == nullptr ||
			    active != instruction(index->Arg(4)) || triangle->GetOpcode() != Op::Phi ||
			    active->GetOpcode() != Op::Phi || active->Parent() != triangle->Parent()) {
				continue;
			}
			auto walk = std::ranges::find(state.mesh_walks, triangle, &MeshWalk::triangle);
			if (walk == state.mesh_walks.end()) {
				walk = state.mesh_walks.insert(
				    walk, MeshWalk {.triangle = triangle, .active = active});
			}
			if (walk->active != active) continue;
			walk->indices[vertex]  = index;
			walk->vertices[vertex] = &load;
		}
	}
	for (auto& walk: state.mesh_walks) {
		for (const auto& use: walk.triangle->Uses()) {
			if (use.user->GetOpcode() == Op::ULessThan32 && use.operand == 0u &&
			    use.user->Parent() != nullptr) {
				walk.bound = use.user;
			}
		}
		for (size_t arg = 0; arg < walk.triangle->NumArgs(); arg++) {
			const auto value = walk.triangle->Arg(arg).Resolve();
			if (value.IsImmediate() && value.U32() == 0u) walk.preheader = walk.triangle->PhiBlock(arg);
		}
	}
	std::erase_if(state.mesh_walks, [](const MeshWalk& walk) {
		return walk.vertices[0] == nullptr || walk.vertices[1] == nullptr ||
		       walk.vertices[2] == nullptr || walk.bound == nullptr || walk.preheader == nullptr || walk.triangle->NumArgs() != 2u ||
		       !walk.triangle->Parent()->terminator.loop_header ||
		       walk.preheader->terminator.loop_header ||
		       walk.preheader->terminator.kind != CFG::TerminatorKind::Branch;
	});
	// All four walks or none: a shader with another shape stays exactly as it was.
	const auto place = [&](const IR::Block* block) {
		return std::ranges::find(program.blocks, block) - program.blocks.begin();
	};
	const auto known_before_loop = [&](const MeshWalk& walk) {
		const auto end = place(walk.preheader);
		return MeshWalkInputs(ctx, walk, [&](IR::Value value) {
			const auto* inst = instruction(value);
			return inst == nullptr || place(inst->Parent()) <= end;
		});
	};
	if (state.mesh_walks.size() != 4u || !std::ranges::all_of(state.mesh_walks, known_before_loop)) {
		state.mesh_walks.clear();
		return;
	}
	state.mesh_walk_table = state.builder.DefineGlobalVariable(
	    TypeU32ArrayPointer(state, spv::StorageClassWorkgroup,
	                        state.mesh_walk_capacity * MeshWalkTriangleDwords),
	    spv::StorageClassWorkgroup);
	state.builder.AddName(state.mesh_walk_table, "mesh_walk_table");
}

void EmitMeshWalkTables(ValueEmitContext& ctx, const IR::Block* block) {
	auto&      state = ctx.state;
	if (state.mesh_walks.empty()) return;
	const auto ready = [](IR::Value value) {
		value = value.Resolve();
		return value.IsImmediate() || value.ResolveInstruction()->Definition(0) != 0u;
	};
	const auto u32     = TypeU32(state);
	const auto barrier = [&]() {
		state.builder.AddFunction(spv::OpControlBarrier, ConstantU32(state, spv::ScopeWorkgroup),
		                          ConstantU32(state, spv::ScopeWorkgroup),
		                          ConstantU32(state, spv::MemorySemanticsAcquireReleaseMask |
		                                                 spv::MemorySemanticsWorkgroupMemoryMask));
	};
	for (auto& walk: state.mesh_walks) {
		if (walk.preheader != block || !MeshWalkInputs(ctx, walk, ready)) continue;
		auto limit = EmitUMin32(state, ctx.Arg(*walk.bound, 1),
		                        ConstantU32(state, state.mesh_walk_capacity));
		const auto drop_if_thread_id = [&](const IR::Inst* load) {
			if (ctx.Memory(*load).kind != IR::ResourceKind::IndirectBuffer) return;
			// ADD_TID_ENABLE: each lane has its own address, so there is nothing to share.
			const auto bit = EmitAndConstant(
			    state, ctx.Arg(*load->Arg(0).ResolveInstruction(), 3), 1u << 23u);
			limit = Select(state, u32, EmitCompareU32Constant(state, spv::OpIEqual, bit, 0u), limit,
			               ConstantU32(state, 0u));
		};
		std::ranges::for_each(walk.indices, drop_if_thread_id);
		std::ranges::for_each(walk.vertices, drop_if_thread_id);

		// Every invocation takes every n-th triangle, whatever EXEC is. All leave the loop in the same
		// round, so that the group is still together at the next vote and barrier: one that is out of
		// triangles repeats the last one into a slot that is never read.
		barrier();
		const auto lane     = EmitLocalInvocationIndex(state);
		const auto entry    = state.current_label;
		const auto header   = state.builder.AllocateId();
		const auto body     = state.builder.AllocateId();
		const auto cont     = state.builder.AllocateId();
		const auto merge    = state.builder.AllocateId();
		const auto first    = state.builder.AllocateId();
		const auto next     = state.builder.AllocateId();
		const auto more     = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpBranch, header);
		EmitLabel(state, header);
		state.builder.AddFunction(spv::OpPhi, u32, first, ConstantU32(state, 0u), entry, next, cont);
		state.builder.AddFunction(spv::OpGroupNonUniformAny, TypeBool(state), more,
		                          ConstantU32(state, spv::ScopeSubgroup),
		                          Binary(state, spv::OpULessThan, TypeBool(state), first, limit));
		state.builder.AddFunction(spv::OpLoopMerge, merge, cont, spv::LoopControlMaskNone);
		state.builder.AddFunction(spv::OpBranchConditional, more, body, merge);
		EmitLabel(state, body);
		const auto slot     = EmitAddU32(state, first, lane);
		const auto triangle = EmitUMin32(
		    state, slot, EmitBinaryU32(state, spv::OpISub, limit, ConstantU32(state, 1u)));
		// The loop's own loads, with this triangle and every lane active.
		walk.active->SetDefinition(0, ConstantBool(state, true));
		const auto first_index =
		    EmitBinaryU32(state, spv::OpIMul, triangle, ConstantU32(state, 3u));
		for (uint32_t vertex = 0; vertex < 3u; vertex++) {
			walk.indices[vertex]->Arg(1).ResolveInstruction()->SetDefinition(
			    0, EmitAddU32(state, first_index, ConstantU32(state, vertex)));
			EmitLoadMemory(ctx, *walk.indices[vertex]);
		}
		for (const auto* load: walk.vertices) EmitLoadMemory(ctx, *load);
		const auto first_dword = EmitBinaryU32(state, spv::OpIMul, slot,
		                                       ConstantU32(state, MeshWalkTriangleDwords));
		for (uint32_t dword = 0; dword < MeshWalkTriangleDwords; dword++) {
			const auto value   = state.builder.AllocateId();
			const auto pointer = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeExtract, u32, value,
			                          walk.vertices[dword / 2u]->Definition(0), dword % 2u);
			state.builder.AddFunction(
			    spv::OpAccessChain, TypeU32ElementPointer(state, spv::StorageClassWorkgroup), pointer,
			    state.mesh_walk_table,
			    EmitAddU32(state, first_dword, ConstantU32(state, dword)));
			state.builder.AddFunction(spv::OpStore, pointer, value);
		}
		// The loop emits them again with its own operands.
		walk.active->ResetDefinitions();
		for (uint32_t vertex = 0; vertex < 3u; vertex++) {
			walk.indices[vertex]->Arg(1).ResolveInstruction()->ResetDefinitions();
			walk.indices[vertex]->ResetDefinitions();
			walk.vertices[vertex]->ResetDefinitions();
		}
		state.builder.AddFunction(spv::OpBranch, cont);
		EmitLabel(state, cont);
		state.builder.AddFunction(spv::OpIAdd, u32, next, first,
		                          ConstantU32(state, state.mesh_walk_lanes));
		state.builder.AddFunction(spv::OpBranch, header);
		EmitLabel(state, merge);
		barrier();
		walk.limit = limit;
	}
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
