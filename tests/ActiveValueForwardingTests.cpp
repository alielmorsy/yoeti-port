#include "graphics/shader/recompiler/ir/passes/ActiveValueForwarding.h"

#include <functional>
#include <gtest/gtest.h>
#include <memory>

namespace {

using namespace Libs::Graphics;
using namespace Libs::Graphics::ShaderRecompiler::IR;

// A program under construction. Values cross blocks; ~Program detaches them.
struct Shader {
	Program program;
	Block*  block = nullptr;

	explicit Shader(ShaderType stage = ShaderType::Compute) {
		program.stage = stage;
		program.memory_info.resize(1u);
		program.memory_info[0].kind = ResourceKind::Buffer;
		block                       = Add();
	}
	Block* Add() {
		program.block_storage.push_back(std::make_unique<Block>());
		program.blocks.push_back(program.block_storage.back().get());
		return program.blocks.back();
	}
	Value Emit(ValueOpcode op, std::initializer_list<Value> args = {}) {
		return Value(&block->AppendNewInst(op, args));
	}
	Value Input(uint32_t index) { return Emit(ValueOpcode::GetBuiltin, {Value(index), Value(0u)}); }
	Value Predicate(uint32_t index) { return Emit(ValueOpcode::INotEqual32, {Input(index), Value(0u)}); }
	Value And(Value lhs, Value rhs) { return Emit(ValueOpcode::LogicalAnd, {lhs, rhs}); }
	// What a VGPR write emits.
	Value Write(Value exec, Value value, Value old) {
		return Emit(ValueOpcode::SelectU32, {exec, value, old});
	}
	Value Phi(Block* first, Value first_value, Block* second, Value second_value, Type type = Type::U32) {
		auto& phi = block->AppendNewInst(ValueOpcode::Phi);
		phi.SetFlags(type);
		phi.AddPhiOperand(first, first_value);
		phi.AddPhiOperand(second, second_value);
		return Value(&phi);
	}
	Inst& Store(Value address, Value data, Value active) {
		const auto handle = Emit(ValueOpcode::GetBufferResource, {Value(0u), Value(0u), Value(0u), Value(0u)});
		return block->AppendNewInst(ValueOpcode::StoreBufferU32,
		                            {handle, address, Value(0u), Value(0u), data, active});
	}
	void Run() { ForwardActiveValues(program); }
};

TEST(ActiveValueForwarding, ForwardsWithinOneMask) {
	Shader     s;
	const auto exec = s.Predicate(0), old = s.Input(1), value = s.Input(2);
	const auto written = s.Write(exec, value, old);
	const auto sum     = s.Emit(ValueOpcode::IAdd32, {written, Value(1u)});
	auto&      store   = s.Store(Value(0u), s.Write(exec, sum, old), exec);
	s.Run();
	EXPECT_EQ(store.Arg(4), sum);
	EXPECT_EQ(sum.Instruction()->Arg(0), value);
	// The old value of an overwritten register skips the write it hides.
	const auto again = s.Write(exec, sum, written);
	auto&      live  = s.Store(Value(0u), again, Value(true));
	s.Run();
	EXPECT_EQ(live.Arg(4), again);
	EXPECT_EQ(again.Instruction()->Arg(2), old);
}

// A store, a load or an atomic under a narrower mask only needs the value where both hold.
TEST(ActiveValueForwarding, NarrowerMaskImpliesTheWiderOne) {
	Shader     s;
	const auto outer = s.Predicate(0), inner = s.And(outer, s.Predicate(1)), value = s.Input(2);
	const auto written = s.Write(outer, value, s.Input(3));
	auto&      narrow  = s.Store(written, written, inner);
	s.Run();
	EXPECT_EQ(narrow.Arg(1), value);
	EXPECT_EQ(narrow.Arg(4), value);
}

TEST(ActiveValueForwarding, KeepsValuesUsedUnderAnotherMask) {
	Shader     s;
	const auto outer = s.Predicate(0), inner = s.And(outer, s.Predicate(1));
	const auto written = s.Write(inner, s.Input(2), s.Input(3));
	// EXEC restored, an unrelated mask, and no mask at all.
	auto& restored  = s.Store(Value(0u), written, outer);
	auto& unrelated = s.Store(Value(0u), written, s.Predicate(4));
	auto& always    = s.Store(Value(0u), written, Value(true));
	s.Run();
	EXPECT_EQ(restored.Arg(4), written);
	EXPECT_EQ(unrelated.Arg(4), written);
	EXPECT_EQ(always.Arg(4), written);
}

// One shared operation: a use under the write's mask must not hide one under a wider mask.
TEST(ActiveValueForwarding, EveryUseMustAgree) {
	Shader     s;
	const auto exec = s.Predicate(0), written = s.Write(exec, s.Input(1), s.Input(2));
	const auto sum = s.Emit(ValueOpcode::IAdd32, {written, Value(1u)});
	s.Store(Value(0u), sum, exec);
	s.Store(Value(0u), sum, Value(true));
	s.Run();
	EXPECT_EQ(sum.Instruction()->Arg(0), written);
}

// Operations that read other lanes see what inactive lanes hold, whatever mask their result or
// they themselves use.
TEST(ActiveValueForwarding, KeepsValuesOtherLanesRead) {
	using Make = std::function<Value(Shader&, Value written, Value exec)>;
	const auto op = [](ValueOpcode opcode) {
		return Make([opcode](Shader& s, Value written, Value exec) {
			return s.Emit(opcode, {written, Value(4u), exec});
		});
	};
	const std::pair<const char*, Make> cases[] = {
	    {"readfirstlane", [](Shader& s, Value w, Value e) { return s.Emit(ValueOpcode::ReadFirstLane, {w, e}); }},
	    {"readlane", [](Shader& s, Value w, Value) { return s.Emit(ValueOpcode::ReadLane, {w, Value(3u)}); }},
	    {"writelane", [](Shader& s, Value w, Value) {
		     return s.Emit(ValueOpcode::WriteLane, {w, Value(9u), Value(3u)});
	     }},
	    {"reduce", [](Shader& s, Value w, Value) { return s.Emit(ValueOpcode::SubgroupReduceU32, {w}); }},
	    {"dpp move", [](Shader& s, Value w, Value e) { return s.Emit(ValueOpcode::DppMoveU32, {w, e}); }},
	    {"dpp update", [](Shader& s, Value w, Value e) {
		     return s.Emit(ValueOpcode::DppUpdateU32, {Value(1u), w, e});
	     }},
	    {"permlane", [](Shader& s, Value w, Value e) {
		     return s.Emit(ValueOpcode::Permlane16U32, {w, Value(0u), Value(0u), e, Value(0u)});
	     }},
	    {"swizzle", op(ValueOpcode::SwizzleU32)},
	    {"permute", op(ValueOpcode::PermuteU32)},
	    {"bpermute", op(ValueOpcode::BpermuteU32)},
	};
	for (const auto& [name, make]: cases) {
		Shader     s;
		const auto exec = s.Predicate(0), written = s.Write(exec, s.Input(1), s.Input(2));
		const auto result = make(s, written, exec);
		s.Store(Value(0u), result, exec);
		s.Run();
		const auto& inst = *result.Instruction();
		bool        kept = false;
		for (size_t arg = 0; arg < inst.NumArgs(); ++arg) kept |= inst.Arg(arg) == written;
		EXPECT_TRUE(kept) << name;
	}
}

// Lane masks: a comparison feeding a ballot, as every VCC, SCC or EXEC word does, is read by all
// lanes, so an inactive lane's bit may only be dropped where the mask itself clears it.
TEST(ActiveValueForwarding, KeepsLaneMaskBits) {
	Shader     s;
	const auto exec = s.Predicate(0), written = s.Write(exec, s.Input(1), s.Input(2));
	const auto test  = s.Emit(ValueOpcode::INotEqual32, {written, Value(7u)});
	const auto words = s.Emit(ValueOpcode::Ballot, {test});
	s.Store(Value(0u), s.Emit(ValueOpcode::CompositeExtractU32x4, {words, Value(0u)}), exec);
	s.Run();
	EXPECT_EQ(test.Instruction()->Arg(0), written);

	Shader     vote;
	const auto mask = vote.Predicate(0), stored = vote.Write(mask, vote.Input(1), vote.Input(2));
	const auto decides = vote.Emit(ValueOpcode::INotEqual32, {stored, Value(7u)});
	vote.block->SetCondition(vote.Emit(ValueOpcode::ConditionRef, {decides}));
	vote.Run();
	EXPECT_EQ(decides.Instruction()->Arg(0), stored);

	// A VALU comparison ands its result with EXEC, which clears those bits.
	Shader     masked;
	const auto active = masked.Predicate(0), value = masked.Input(1);
	const auto kept    = masked.Write(active, value, masked.Input(2));
	const auto compare = masked.Emit(ValueOpcode::INotEqual32, {kept, Value(7u)});
	masked.block->SetCondition(
	    masked.Emit(ValueOpcode::ConditionRef, {masked.And(active, compare)}));
	masked.Run();
	EXPECT_EQ(compare.Instruction()->Arg(0), value);
}

// An implicit LOD differentiates coordinates across the quad, helper lanes included.
TEST(ActiveValueForwarding, KeepsImplicitLodCoordinates) {
	for (const bool explicit_lod: {false, true}) {
		Shader s(ShaderType::Pixel);
		s.program.memory_info[0].kind = ResourceKind::Image;
		s.program.memory_info[0].image_sample_flags =
		    explicit_lod ? ShaderRecompiler::Decoder::ImageSampleFlagLevelZero : 0u;
		const auto exec = s.Predicate(0), value = s.Input(1), written = s.Write(exec, value, s.Input(2));
		const Value zero(0u);
		const auto  image = s.Emit(ValueOpcode::GetImageResource, {zero, zero, zero, zero, zero, zero, zero, zero});
		const auto  sampler = s.Emit(ValueOpcode::GetSamplerResource, {zero, zero, zero, zero});
		const auto  address = s.Emit(ValueOpcode::MakeImageAddress, {written, zero, zero, zero, zero, zero, zero,
		                                                             zero, zero, zero, zero, zero, zero});
		const auto  texel = s.Emit(ValueOpcode::ImageSampleRaw, {image, sampler, address, exec});
		s.Store(zero, s.Emit(ValueOpcode::CompositeExtractU32x4, {texel, zero}), exec);
		s.Run();
		EXPECT_EQ(address.Instruction()->Arg(0), explicit_lod ? value : written);
	}
}

// A scalar load runs for the whole wave and ignores its lane predicate.
TEST(ActiveValueForwarding, KeepsScalarAddresses) {
	for (const auto kind: {ResourceKind::ScalarAddress, ResourceKind::Global}) {
		Shader s;
		s.program.memory_info[0].kind = kind;
		const auto exec = s.Predicate(0), value = s.Input(1), written = s.Write(exec, value, s.Input(2));
		const auto base = s.Emit(ValueOpcode::GetAddressResource, {Value(0u), Value(0u)});
		const auto load = s.Emit(ValueOpcode::LoadAddressU32, {base, written, Value(0u), exec});
		s.Store(Value(0u), load, Value(true));
		s.Run();
		EXPECT_EQ(load.Instruction()->Arg(1), kind == ResourceKind::ScalarAddress ? written : value);
	}
}

// if (c) x = new; use(x) under the restored mask: the merge needs the lanes the branch left out.
TEST(ActiveValueForwarding, KeepsValuesLiveAcrossAMerge) {
	Shader     s;
	auto*      head = s.block;
	const auto outer = s.Predicate(0), inner = s.And(outer, s.Predicate(1));
	const auto old = s.Input(2), value = s.Input(3);
	auto *     then = s.Add(), *merge = s.Add();
	head->AddBranch(then);
	head->AddBranch(merge);
	then->AddBranch(merge);
	s.block            = then;
	const auto written = s.Write(inner, value, old);
	s.block            = merge;
	const auto phi     = s.Phi(then, written, head, old);
	s.Store(Value(0u), phi, outer);
	s.Run();
	EXPECT_EQ(phi.Instruction()->Arg(0), written);

	// Under the inner mask alone the merged value is the new one.
	Shader     same;
	auto*      top = same.block;
	const auto exec = same.Predicate(0), before = same.Input(1), after = same.Input(2);
	auto *     body = same.Add(), *end = same.Add();
	top->AddBranch(body);
	top->AddBranch(end);
	body->AddBranch(end);
	same.block        = body;
	const auto masked = same.Write(exec, after, before);
	same.block        = end;
	const auto merged = same.Phi(body, masked, top, before);
	same.Store(Value(0u), merged, exec);
	same.Run();
	EXPECT_EQ(merged.Instruction()->Arg(0), after);
}

// while (exec) { x = f(x); exec &= c; } use(x): lanes that left the loop keep their value, although
// inside the loop each iteration only needs the lanes that continue.
TEST(ActiveValueForwarding, KeepsValuesLiveAcrossABackEdge) {
	for (const bool used_after_loop: {false, true}) {
		Shader     s;
		auto*      entry = s.block;
		const auto outer = s.Predicate(0), start = s.Input(1);
		auto *     loop = s.Add(), *exit = s.Add();
		entry->AddBranch(loop);
		loop->AddBranch(loop);
		loop->AddBranch(exit);
		s.block         = loop;
		auto& exec_phi  = loop->AppendNewInst(ValueOpcode::Phi);
		auto& value_phi = loop->AppendNewInst(ValueOpcode::Phi);
		exec_phi.SetFlags(Type::U1);
		value_phi.SetFlags(Type::U32);
		const Value exec(&exec_phi), current(&value_phi);
		const auto  next    = s.Emit(ValueOpcode::IAdd32, {current, Value(3u)});
		const auto  written = s.Write(exec, next, current);
		s.Store(Value(0u), written, exec);
		const auto remaining = s.And(exec, s.Emit(ValueOpcode::ULessThan32, {written, Value(9u)}));
		exec_phi.AddPhiOperand(entry, outer);
		exec_phi.AddPhiOperand(loop, remaining);
		value_phi.AddPhiOperand(entry, start);
		value_phi.AddPhiOperand(loop, written);
		s.block = exit;
		if (used_after_loop) s.Store(Value(0u), written, outer);
		s.Run();
		// The back edge carries the value on for the lanes of `remaining`, which implies `exec`.
		EXPECT_EQ(value_phi.Arg(1), used_after_loop ? written : next);
	}
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
