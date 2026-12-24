#include "graphics/shader/recompiler/ir/passes/WaveHalves.h"

#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

constexpr uint32_t None = UINT32_MAX;

// Constant for one lane during the whole dispatch.
bool IsInput(const Inst& inst) {
	switch (inst.GetOpcode()) {
		case ValueOpcode::GetUserData:
		case ValueOpcode::GetDispatchThreadExtent:
		case ValueOpcode::GetShaderBase:
		case ValueOpcode::GetBuiltin:
		case ValueOpcode::GetSrtResource:
		case ValueOpcode::ReadConst: return true;
		default: return false;
	}
}

// Follows from the operands alone.
bool IsPure(ValueOpcode op) {
	// From BitCastU16F16 to FPFract64 the opcode list holds only arithmetic, apart from these.
	return (op >= ValueOpcode::BitCastU16F16 && op <= ValueOpcode::FPFract64 &&
	        op != ValueOpcode::DppMoveU32 && op != ValueOpcode::DppUpdateU32 &&
	        op != ValueOpcode::WqmU64) ||
	       op == ValueOpcode::SelectU32 || op == ValueOpcode::Identity;
}

bool IsSelect(ValueOpcode op) {
	return op == ValueOpcode::SelectU1 || op == ValueOpcode::SelectU32 ||
	       op == ValueOpcode::SelectF32 || op == ValueOpcode::SelectF64;
}

bool IsLogic(ValueOpcode op) {
	return op == ValueOpcode::LogicalAnd || op == ValueOpcode::LogicalOr ||
	       op == ValueOpcode::LogicalNot || op == ValueOpcode::LogicalXor || IsSelect(op);
}

// What a lane knows of a value: not computed yet, equal to `value`, or anything.
struct Fact {
	enum class Kind : uint8_t { Unreached, Known, Any } kind = Kind::Unreached;
	Value value;

	static Fact Of(Value value) { return {Kind::Known, value}; }
	static Fact Anything() { return {Kind::Any, {}}; }
	[[nodiscard]] bool Is(bool expected) const {
		return kind == Kind::Known && value == Value(expected);
	}
	bool operator==(const Fact& other) const {
		return kind == other.kind && (kind != Kind::Known || value == other.value);
	}
};

Fact Meet(const Fact& a, const Fact& b) {
	if (a.kind == Fact::Kind::Unreached) return b;
	if (b.kind == Fact::Kind::Unreached) return a;
	return a == b ? a : Fact::Anything();
}

// The result of a logic operation or select, or `other` if the facts do not decide it.
template <typename Arg> Fact Fold(ValueOpcode op, Arg&& arg, const Fact& other) {
	using Kind   = Fact::Kind;
	const auto a = arg(0);
	if (op == ValueOpcode::LogicalNot) {
		if (a.Is(false)) return Fact::Of(Value(true));
		if (a.Is(true)) return Fact::Of(Value(false));
		return a.kind == Kind::Unreached ? a : other;
	}
	const auto b = arg(1);
	if (IsSelect(op)) {
		const auto c = arg(2);
		if (a.kind == Kind::Unreached) return a;
		if (a.Is(true)) return b;
		if (a.Is(false)) return c;
		if (b.kind == Kind::Unreached || c.kind == Kind::Unreached) return {};
		return b == c && b.kind == Kind::Known ? b : other;
	}
	if (op != ValueOpcode::LogicalXor) {
		const bool absorbing = op == ValueOpcode::LogicalOr;
		if (a.Is(absorbing) || b.Is(absorbing)) return Fact::Of(Value(absorbing));
		if (a.Is(!absorbing)) return b;
		if (b.Is(!absorbing)) return a;
		if (a.kind != Kind::Unreached && a == b && a.kind == Kind::Known) return a;
	} else {
		if (a.Is(false)) return b;
		if (b.Is(false)) return a;
	}
	return a.kind == Kind::Unreached || b.kind == Kind::Unreached ? Fact {} : other;
}

class Graph {
public:
	explicit Graph(const BlockList& list): blocks(list) {
		for (uint32_t i = 0; i < blocks.size(); i++) {
			m_index.emplace(blocks[i], i);
			for (const auto& inst: *blocks[i]) {
				m_insts.emplace(&inst, static_cast<uint32_t>(m_insts.size()));
			}
		}
		FindDominators();
		FindVarying();
	}

	[[nodiscard]] uint32_t Index(const Block* block) const { return m_index.at(block); }
	[[nodiscard]] uint32_t Index(const Inst* inst) const { return m_insts.at(inst); }
	[[nodiscard]] size_t   InstCount() const { return m_insts.size(); }
	[[nodiscard]] uint32_t Order(uint32_t block) const { return m_order[block]; }

	[[nodiscard]] bool Dominates(uint32_t dominator, uint32_t block) const {
		while (m_order[block] != None && m_order[block] > m_order[dominator]) block = m_idom[block];
		return block == dominator;
	}

	// Whether lanes of one wave can hold different values.
	[[nodiscard]] bool Varies(Value value) const {
		value = value.Resolve();
		return !value.IsImmediate() && m_varying[Index(value.TryInstruction())];
	}

	const BlockList& blocks;

private:
	void FindDominators() {
		m_order.assign(blocks.size(), None);
		m_idom.assign(blocks.size(), None);
		std::vector<uint32_t>                    postorder;
		std::vector<std::pair<uint32_t, size_t>> path {{0u, 0u}};
		std::vector<bool>                        seen(blocks.size());
		seen[0] = true;
		while (!path.empty()) {
			auto& [block, next]   = path.back();
			const auto successors = blocks[block]->ImmSuccessors();
			if (next == successors.size()) {
				postorder.push_back(block);
				path.pop_back();
				continue;
			}
			const auto successor = Index(successors[next++]);
			if (!seen[successor]) {
				seen[successor] = true;
				path.emplace_back(successor, 0u);
			}
		}
		std::ranges::reverse(postorder);
		for (uint32_t i = 0; i < postorder.size(); i++) m_order[postorder[i]] = i;
		m_idom[0] = 0;
		for (bool changed = true; changed;) {
			changed = false;
			for (const auto block: postorder) {
				if (block == 0) continue;
				uint32_t dominator = None;
				for (const auto* predecessor: blocks[block]->ImmPredecessors()) {
					auto other = Index(predecessor);
					if (m_idom[other] == None) continue;
					if (dominator == None) dominator = other;
					while (dominator != other) {
						auto& later = m_order[dominator] > m_order[other] ? dominator : other;
						later       = m_idom[later];
					}
				}
				changed |= std::exchange(m_idom[block], dominator) != dominator;
			}
		}
	}

	void FindVarying() {
		m_varying.assign(m_insts.size(), false);
		std::vector<const Inst*> pending;
		const auto               mark = [&](const Inst* inst) {
			auto varying = m_varying[Index(inst)];
			if (!varying) {
				varying = true;
				pending.push_back(inst);
			}
		};
		for (const auto* block: blocks) {
			for (const auto& inst: *block) {
				const auto op     = inst.GetOpcode();
				bool       shared = IsPure(op) || op == ValueOpcode::Phi ||
				              op == ValueOpcode::ConditionRef || IsInput(inst);
				if (op == ValueOpcode::GetBuiltin) {
					const auto kind = inst.Arg(0).Resolve();
					shared = kind.IsImmediate() &&
					         (kind.U32() == static_cast<uint32_t>(StageInputKind::WorkgroupId) ||
					          kind.U32() == static_cast<uint32_t>(StageInputKind::NumWorkgroups));
				}
				if (!shared) mark(&inst);
			}
		}
		// The vote of a varying predicate depends on who takes part, so it varies as well.
		while (!pending.empty()) {
			const auto* inst = pending.back();
			pending.pop_back();
			for (const auto& use: inst->Uses()) {
				if (m_insts.contains(use.user)) mark(use.user);
			}
		}
	}

	std::unordered_map<const Block*, uint32_t> m_index;
	std::unordered_map<const Inst*, uint32_t>  m_insts;
	std::vector<uint32_t>                      m_order; // Reverse postorder; None if unreachable.
	std::vector<uint32_t>                      m_idom;
	std::vector<bool>                          m_varying;
};

// Follows a lane whose own `predicate` is false from `branch` through the code behind `target` until
// it reaches `skip`. A value from before the branch stands for what it held at the branch.
class Bystander {
public:
	Bystander(const Graph& graph, uint32_t branch, uint32_t target, uint32_t skip, Value predicate)
	    : m_graph(graph), m_branch(branch), m_target(target), m_skip(skip),
	      m_inside(graph.blocks.size()), m_facts(graph.InstCount()) {
		Assume(predicate, false);
	}

	bool GetsNothing() {
		if (!FindRegion()) return false;
		for (bool changed = true; changed;) {
			changed = false;
			for (const auto block: m_region) {
				for (const auto& inst: *m_graph.blocks[block]) {
					auto&      fact = m_facts[m_graph.Index(&inst)];
					const auto next = Meet(fact, Evaluate(inst, block));
					if (next == fact) continue;
					fact    = next;
					changed = true;
				}
			}
		}
		return std::ranges::none_of(m_region, [&](auto block) { return Writes(block); }) &&
		       ArrivesUnchanged();
	}

private:
	void Assume(Value value, bool is) {
		value            = value.Resolve();
		const auto* inst = value.TryInstruction();
		if (inst == nullptr || !m_known.emplace(inst, is).second) return;
		const auto op = inst->GetOpcode();
		if (op == ValueOpcode::LogicalNot) Assume(inst->Arg(0), !is);
		if (op == (is ? ValueOpcode::LogicalAnd : ValueOpcode::LogicalOr)) {
			Assume(inst->Arg(0), is);
			Assume(inst->Arg(1), is);
		}
	}

	// The blocks between target and skip in reverse postorder, the branch included if it is in a loop.
	bool FindRegion() {
		std::vector<uint32_t> pending {m_target};
		m_inside[m_target] = true;
		while (!pending.empty()) {
			const auto block = pending.back();
			pending.pop_back();
			m_region.push_back(block);
			const auto successors = m_graph.blocks[block]->ImmSuccessors();
			if (successors.empty()) return false; // The skipping lane would go on.
			for (const auto* successor: successors) {
				const auto next = m_graph.Index(successor);
				if (next == m_skip || m_inside[next]) continue;
				m_inside[next] = true;
				pending.push_back(next);
			}
		}
		std::ranges::sort(m_region, {}, [&](auto block) { return m_graph.Order(block); });
		return true;
	}

	// The value held at the branch.
	Value AtBranch(Value value) {
		value            = value.Resolve();
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return value;
		if (const auto known = m_known.find(inst); known != m_known.end()) return Value(known->second);
		if (const auto found = m_at_branch.find(inst); found != m_at_branch.end()) return found->second;
		if (IsLogic(inst->GetOpcode())) {
			const auto fact = Fold(
			    inst->GetOpcode(), [&](size_t i) { return Fact::Of(AtBranch(inst->Arg(i))); },
			    Fact::Of(value));
			value = fact.value;
		}
		return m_at_branch[inst] = value;
	}

	// Whether the start of `block` can still see what `definition` computed before the branch.
	bool SeesOld(uint32_t definition, uint32_t block) {
		const auto [found, inserted] = m_sees_old.try_emplace(definition);
		auto& reached                = found->second;
		if (inserted) {
			reached.resize(m_graph.blocks.size());
			std::vector<uint32_t> pending;
			const auto            visit = [&](uint32_t next) {
				if (next == definition || !m_inside[next] || reached[next]) return;
				reached[next] = true;
				pending.push_back(next);
			};
			visit(m_target);
			while (!pending.empty()) {
				const auto* from = m_graph.blocks[pending.back()];
				pending.pop_back();
				for (const auto* successor: from->ImmSuccessors()) visit(m_graph.Index(successor));
			}
		}
		return reached[block];
	}

	// The value as `block` of the region sees it.
	Fact Seen(Value value, uint32_t block) {
		value            = value.Resolve();
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return Fact::Of(value);
		const auto definition = m_graph.Index(inst->Parent());
		if (!m_inside[definition]) return Fact::Of(AtBranch(value));
		const auto& fact = m_facts[m_graph.Index(inst)];
		return definition != block && m_graph.Dominates(definition, m_branch) &&
		               SeesOld(definition, block)
		           ? Meet(fact, Fact::Of(AtBranch(value)))
		           : fact;
	}

	Fact Evaluate(const Inst& inst, uint32_t block) {
		const auto op = inst.GetOpcode();
		if (op == ValueOpcode::Phi) {
			Fact result;
			for (size_t i = 0; i < inst.NumArgs(); i++) {
				const auto from = m_graph.Index(inst.PhiBlock(i));
				if (from == m_branch && block == m_target) {
					result = Meet(result, Fact::Of(AtBranch(inst.Arg(i))));
				}
				if (m_inside[from]) result = Meet(result, Seen(inst.Arg(i), from));
			}
			return result;
		}
		const auto arg = [&](size_t i) { return Seen(inst.Arg(i), block); };
		if (IsLogic(op)) {
			const auto fact = Fold(op, arg, Fact::Anything());
			if (fact.kind != Fact::Kind::Any) return fact;
		}
		// The same operands give the value the lane already had.
		bool same = (IsPure(op) || IsInput(inst)) && m_graph.Dominates(block, m_branch);
		for (size_t i = 0; i < inst.NumArgs(); i++) {
			const auto fact = arg(i);
			if (fact.kind == Fact::Kind::Unreached) return fact;
			same = same && fact == Fact::Of(AtBranch(inst.Arg(i)));
		}
		return same ? Fact::Of(AtBranch(Value(const_cast<Inst*>(&inst)))) : Fact::Anything();
	}

	bool Writes(uint32_t block) {
		return std::ranges::any_of(*m_graph.blocks[block], [&](const Inst& inst) {
			const auto op = inst.GetOpcode();
			if (!inst.MayHaveSideEffects() || op == ValueOpcode::Reference ||
			    op == ValueOpcode::ReferenceU32 || op == ValueOpcode::StoreCompletion) {
				return false;
			}
			// Memory operations take the lane's EXEC last.
			const auto last = inst.NumArgs();
			return last == 0 || inst.Arg(last - 1).GetType() != Type::U1 ||
			       !Seen(inst.Arg(last - 1), block).Is(false);
		});
	}

	bool ArrivesUnchanged() {
		std::vector<uint32_t> exits;
		for (const auto block: m_region) {
			for (const auto* successor: m_graph.blocks[block]->ImmSuccessors()) {
				if (m_graph.Index(successor) == m_skip) exits.push_back(block);
			}
		}
		const auto unchanged = [&](Value value, Value expected, uint32_t exit) {
			const auto fact = Seen(value, exit);
			return fact.kind == Fact::Kind::Unreached || fact == Fact::Of(AtBranch(expected));
		};
		for (const auto& phi: *m_graph.blocks[m_skip]) {
			if (phi.GetOpcode() != ValueOpcode::Phi) break;
			std::optional<Value> skipped;
			for (size_t i = 0; i < phi.NumArgs(); i++) {
				if (m_graph.Index(phi.PhiBlock(i)) == m_branch) skipped = phi.Arg(i);
			}
			if (!skipped) return false;
			for (size_t i = 0; i < phi.NumArgs(); i++) {
				const auto from = m_graph.Index(phi.PhiBlock(i));
				if (m_inside[from] && !unchanged(phi.Arg(i), *skipped, from)) return false;
			}
		}
		// Values of a loop around the branch that are used after it.
		for (const auto block: m_region) {
			if (!m_graph.Dominates(block, m_branch)) continue;
			for (const auto& inst: *m_graph.blocks[block]) {
				const bool leaves = std::ranges::any_of(inst.Uses(), [&](const Use& use) {
					const auto* user = use.user;
					const auto* at   = user->GetOpcode() == ValueOpcode::Phi
					                       ? user->PhiBlock(use.operand)
					                       : user->Parent();
					return at != nullptr && !m_inside[m_graph.Index(at)];
				});
				const Value value(const_cast<Inst*>(&inst));
				if (leaves && !std::ranges::all_of(exits, [&](auto exit) {
					    return unchanged(value, value, exit);
				    })) {
					return false;
				}
			}
		}
		return true;
	}

	const Graph&                                      m_graph;
	uint32_t                                          m_branch;
	uint32_t                                          m_target;
	uint32_t                                          m_skip;
	std::vector<bool>                                 m_inside;
	std::vector<uint32_t>                             m_region;
	std::vector<Fact>                                 m_facts; // By instruction, for the region.
	std::unordered_map<const Inst*, bool>             m_known;
	std::unordered_map<const Inst*, Value>            m_at_branch;
	std::unordered_map<uint32_t, std::vector<bool>>   m_sees_old;
};

} // namespace

bool LanesIgnoreGrouping(const BlockList& blocks) {
	if (blocks.empty()) return true;
	const Graph graph(blocks);
	for (uint32_t i = 0; i < blocks.size(); i++) {
		const auto& terminator = blocks[i]->terminator;
		if (terminator.kind == CFG::TerminatorKind::IndirectBranch) {
			if (graph.Varies(blocks[i]->IndirectTarget())) return false;
			continue;
		}
		if (terminator.kind != CFG::TerminatorKind::ConditionalBranch ||
		    terminator.true_block == terminator.false_block || !graph.Varies(blocks[i]->Condition())) {
			continue;
		}
		if (terminator.true_block == nullptr || terminator.false_block == nullptr) return false;
		auto  target    = graph.Index(terminator.true_block);
		auto  skip      = graph.Index(terminator.false_block);
		auto* condition = blocks[i]->Condition().Resolve().TryInstruction();
		while (condition->GetOpcode() == ValueOpcode::LogicalNot) {
			std::swap(target, skip);
			condition = condition->Arg(0).Resolve().TryInstruction();
		}
		const auto kind = condition->Flags<CFG::BranchCondition>();
		if (condition->GetOpcode() != ValueOpcode::ConditionRef ||
		    (kind != CFG::BranchCondition::ExecNonZero && kind != CFG::BranchCondition::VccNonZero &&
		     kind != CFG::BranchCondition::SccNonZero) ||
		    !Bystander(graph, i, target, skip, condition->Arg(0)).GetsNothing()) {
			return false;
		}
	}
	// A varying vote may only decide branches, whose code is checked above.
	for (const auto* block: blocks) {
		for (const auto& inst: *block) {
			if (inst.GetOpcode() != ValueOpcode::ConditionRef || !graph.Varies(inst.Arg(0))) continue;
			std::vector<const Inst*> pending {&inst};
			while (!pending.empty()) {
				const auto* value = pending.back();
				pending.pop_back();
				for (const auto& use: value->Uses()) {
					const auto op = use.user->GetOpcode();
					if (op == ValueOpcode::Reference) continue;
					if (op != ValueOpcode::LogicalNot && op != ValueOpcode::Identity) return false;
					pending.push_back(use.user);
				}
			}
		}
	}
	return true;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
