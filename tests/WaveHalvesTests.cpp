#include "graphics/shader/recompiler/ir/passes/WaveHalves.h"

#include <gtest/gtest.h>
#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

namespace {

using namespace Libs::Graphics::ShaderRecompiler;
using namespace Libs::Graphics::ShaderRecompiler::IR;
using Op = ValueOpcode;

// Head votes on a lane's own predicate and runs body or skips to after.
class WaveHalves: public testing::Test {
protected:
	~WaveHalves() override {
		// Values cross blocks, so detach them before any block is destroyed.
		for (auto* block: blocks)
			for (auto& inst: *block)
				inst.DropArgs();
	}

	Block& Add() {
		return *blocks.emplace_back(storage.emplace_back(std::make_unique<Block>()).get());
	}

	static Value Emit(Block& block, Op op, std::initializer_list<Value> args, uint64_t flags = 0) {
		return Value(&block.AppendNewInst(op, args, flags));
	}
	// A value of its own in every lane.
	static Value LaneValue(Block& block) {
		return Emit(block, Op::LoadAddressU32, {Value(0u), Value(0u), Value(0u), Value(true)});
	}
	static Value LaneBool(Block& block) {
		return Emit(block, Op::INotEqual32, {LaneValue(block), Value(0u)});
	}
	// The same value in all lanes.
	static Value SharedBool(Block& block) {
		const auto user = Emit(block, Op::GetUserData, {Value(static_cast<ScalarReg>(0))});
		return Emit(block, Op::INotEqual32, {user, Value(0u)});
	}
	static void Store(Block& block, Value data, Value exec) {
		block.AppendNewInst(Op::StoreAddressU32, {Value(0u), Value(0u), Value(0u), data, exec});
	}
	static void Vote(Block& block, Value predicate, Block& yes, Block& no) {
		block.SetCondition(Emit(block, Op::ConditionRef, {predicate},
		                        static_cast<uint64_t>(CFG::BranchCondition::ExecNonZero)));
		block.terminator = {
		    .kind = CFG::TerminatorKind::ConditionalBranch, .true_block = &yes, .false_block = &no};
		block.AddBranch(&yes);
		block.AddBranch(&no);
	}
	static void Jump(Block& block, Block& to) {
		block.terminator = {.kind = CFG::TerminatorKind::Branch, .true_block = &to};
		block.AddBranch(&to);
	}
	static Inst& Phi(Block& block, std::initializer_list<std::pair<Block*, Value>> arms) {
		auto& phi = block.AppendNewInst(Op::Phi);
		phi.SetFlags(Type::U32);
		for (const auto& [from, value]: arms)
			phi.AddPhiOperand(from, value);
		return phi;
	}

	std::vector<std::unique_ptr<Block>> storage;
	BlockList                           blocks;
	Block&                              head  = Add();
	Block&                              body  = Add();
	Block&                              after = Add();
	Value                               exec  = LaneBool(head);
	Value                               other = LaneBool(head);
	Value                               old   = LaneValue(head);
};

TEST_F(WaveHalves, WritesUnderExecAreLeftOut) {
	const auto fresh  = LaneValue(body);
	const auto masked = Emit(body, Op::SelectU32, {exec, fresh, old});
	Store(body, fresh, Emit(body, Op::LogicalAnd, {other, exec}));
	Vote(head, exec, body, after);
	Jump(body, after);
	Store(after, Value(&Phi(after, {{&head, old}, {&body, masked}})), Value(true));
	EXPECT_TRUE(LanesIgnoreGrouping(blocks));
}

TEST_F(WaveHalves, RestoredExecNeedsTheWholeWave) {
	Store(body, old, Value(true));
	Vote(head, exec, body, after);
	Jump(body, after);
	EXPECT_FALSE(LanesIgnoreGrouping(blocks));
}

TEST_F(WaveHalves, WidenedExecNeedsTheWholeWave) {
	Store(body, old, Emit(body, Op::LogicalOr, {exec, other}));
	Vote(head, exec, body, after);
	Jump(body, after);
	EXPECT_FALSE(LanesIgnoreGrouping(blocks));
}

TEST_F(WaveHalves, ScalarSetUnderTheBranchNeedsTheWholeWave) {
	Vote(head, exec, body, after);
	Jump(body, after);
	Store(after, Value(&Phi(after, {{&head, Value(1u)}, {&body, Value(2u)}})), Value(true));
	EXPECT_FALSE(LanesIgnoreGrouping(blocks));
}

// The body can leave past the skip target, where a skipping lane would still
// have code to run.
TEST_F(WaveHalves, BranchPastTheSkipTargetNeedsTheWholeWave) {
	auto& exit = Add();
	Vote(head, exec, body, after);
	Vote(body, SharedBool(body), after, exit);
	Store(after, old, Value(true));
	Jump(after, exit);
	EXPECT_FALSE(LanesIgnoreGrouping(blocks));
}

TEST_F(WaveHalves, UniformConditionMaySetScalars) {
	Vote(head, SharedBool(head), body, after);
	Store(body, old, Value(true));
	Jump(body, after);
	Store(after, Value(&Phi(after, {{&head, Value(1u)}, {&body, Value(2u)}})), Value(true));
	EXPECT_TRUE(LanesIgnoreGrouping(blocks));
}

// The body repeats while any lane is live. A lane that is done keeps its masked
// value, but not a counter that all lanes share. The result is used right after
// the loop or only after an outer one.
TEST_F(WaveHalves, LoopKeepsMaskedValuesOnly) {
	for (const auto [masked, nested]:
	     {std::pair {true, false}, std::pair {false, false}, std::pair {true, true},
	      std::pair {false, true}}) {
		SCOPED_TRACE(testing::Message() << "masked " << masked << ", nested " << nested);
		BlockList list;
		auto&     entry      = Add();
		auto&     outer      = Add();
		auto&     loop       = Add();
		auto&     next_outer = Add();
		auto&     exit       = Add();
		list                 = {&entry, &outer, &loop, &next_outer, &exit};
		const auto start     = LaneBool(outer);
		Jump(entry, outer);
		Jump(outer, loop);
		auto& count = loop.AppendNewInst(Op::Phi);
		auto& live  = loop.AppendNewInst(Op::Phi);
		count.SetFlags(Type::U32);
		live.SetFlags(Type::U1);
		const auto more = Emit(loop, Op::IAdd32, {Value(&count), Value(1u)});
		const auto next =
		    masked ? Emit(loop, Op::SelectU32, {Value(&live), more, Value(&count)}) : more;
		const auto rest = Emit(loop, Op::LogicalAnd, {Value(&live), LaneBool(loop)});
		count.AddPhiOperand(&outer, Value(0u));
		count.AddPhiOperand(&loop, next);
		live.AddPhiOperand(&outer, start);
		live.AddPhiOperand(&loop, rest);
		Vote(loop, rest, loop, next_outer);
		if (nested) {
			Vote(next_outer, SharedBool(next_outer), outer, exit);
		} else {
			Jump(next_outer, exit);
		}
		Store(exit, next, Value(true));
		EXPECT_EQ(LanesIgnoreGrouping(list), masked);
	}
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
