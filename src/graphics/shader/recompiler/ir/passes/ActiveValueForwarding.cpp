#include "graphics/shader/recompiler/ir/passes/ActiveValueForwarding.h"

#include <algorithm>
#include <deque>
#include <iterator>
#include <optional>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

// A predicate and its value: the U1 instruction's index * 2 + the value. Sorted and unique.
using Facts = std::vector<uint32_t>;

// shortcut: a use keeps this many facts, the innermost predicates; raise it if nesting gets deeper.
constexpr size_t MaxFacts = 24;

Facts Union(const Facts& lhs, const Facts& rhs) {
	Facts result;
	std::ranges::set_union(lhs, rhs, std::back_inserter(result));
	if (result.size() > MaxFacts) {
		result.erase(result.begin(), result.end() - MaxFacts);
	}
	return result;
}

// Whether each lane's result depends only on the same lane's arguments.
bool IsLaneLocal(const Program& program, const Inst& inst) {
	const auto op = inst.GetOpcode();
	switch (op) {
		case ValueOpcode::DppMoveU32:
		case ValueOpcode::DppUpdateU32:
		case ValueOpcode::WqmU64: return false;
		case ValueOpcode::SelectU32:
		case ValueOpcode::MakeImageAddress: return true;
		case ValueOpcode::ImageGatherRaw: return true;
		case ValueOpcode::ImageSampleRaw:
			// An implicit LOD differentiates the coordinates of the whole quad.
			return program.stage != ShaderType::Pixel ||
			       (program.memory_info[inst.Flags<MemoryFlags>().index].image_sample_flags &
			        (Decoder::ImageSampleFlagDerivative | Decoder::ImageSampleFlagLod |
			         Decoder::ImageSampleFlagLevelZero)) != 0u;
		default: return op >= ValueOpcode::BitCastU16F16 && op <= ValueOpcode::FPFract64;
	}
}

// The argument that makes an inactive lane skip the operation and read zero, whatever its other
// arguments are.
std::optional<size_t> ActiveArg(const Program& program, const Inst& inst) {
	const auto op = inst.GetOpcode();
	if (op == ValueOpcode::ImageRead || op == ValueOpcode::ImageWrite ||
	    ImageOpcodeInfoOf(op).access == ImageAccess::Atomic || op == ValueOpcode::BvhIntersect) {
		return inst.NumArgs() - 1u;
	}
	const auto shared = SharedAccessOf(op);
	if ((BufferAccessOf(op) == BufferAccess::None && AddressOpcodeInfoOf(op).access == AddressAccess::None &&
	     shared == SharedAccess::None) ||
	    shared == SharedAccess::Append || shared == SharedAccess::Consume ||
	    op == ValueOpcode::ReadConstBuffer ||
	    program.memory_info[inst.Flags<MemoryFlags>().index].kind == ResourceKind::ScalarAddress) {
		return {};
	}
	return inst.NumArgs() - 1u;
}

class Pass {
public:
	explicit Pass(Program& program): m_program(program) {
		size_t count = 0;
		for (const auto* block: program.blocks) count += block->Instructions().size();
		m_nodes.reserve(count);
		m_index.reserve(count);
		for (auto* block: program.blocks) {
			for (auto& inst: *block) {
				m_index.emplace(&inst, static_cast<uint32_t>(m_nodes.size()));
				m_nodes.push_back({&inst});
			}
		}
		m_implied.resize(count * 2u);
		FindDominators();
	}

	void Run() {
		// Everything that is not a value of its own lane is needed without conditions.
		for (auto& node: m_nodes) {
			if (node.inst->GetOpcode() != ValueOpcode::Phi && !IsLaneLocal(m_program, *node.inst)) {
				node.reached = true;
				Queue(node);
			}
		}
		// Facts only shrink, so this ends; a node whose facts shrank is visited again.
		while (!m_queue.empty()) {
			auto& node = *m_queue.front();
			m_queue.pop_front();
			node.queued = false;
			for (size_t arg = 0; arg < node.inst->NumArgs(); ++arg) {
				const auto found = m_index.find(node.inst->Arg(arg).Resolve().TryInstruction());
				if (found == m_index.end()) continue;
				auto& used  = m_nodes[found->second];
				auto  facts = ArgFacts(node, arg);
				if (!facts) continue;
				if (used.reached) {
					Facts common;
					std::ranges::set_intersection(used.facts, *facts, std::back_inserter(common));
					if (common.size() == used.facts.size()) continue;
					facts = std::move(common);
				}
				used.reached = true;
				used.facts   = std::move(*facts);
				Queue(used);
			}
		}
		// Rewrite only after every use is known: facts name the original predicates.
		struct Change {
			Inst*  inst;
			size_t arg;
			Value  value;
		};
		std::vector<Change> changes;
		for (const auto& node: m_nodes) {
			if (!node.reached) continue;
			for (size_t arg = 0; arg < node.inst->NumArgs(); ++arg) {
				const auto original = node.inst->Arg(arg).Resolve();
				if (original.TryInstruction() == nullptr) continue;
				const auto facts = ArgFacts(node, arg);
				if (!facts || facts->empty()) continue;
				const auto value = Forward(original, *facts);
				if (value != original) changes.push_back({node.inst, arg, value});
			}
		}
		for (const auto& change: changes) change.inst->SetArg(change.arg, change.value);
	}

private:
	struct Node {
		Inst* inst    = nullptr;
		Facts facts   = {}; // What holds in every lane that needs the value.
		bool  reached = false;
		bool  queued  = false;
	};

	void Queue(Node& node) {
		if (node.queued) return;
		node.queued = true;
		m_queue.push_back(&node);
	}

	// What follows from a predicate having a value.
	const Facts& Implied(Value value, bool truth) {
		static const Facts none;
		const auto found = m_index.find(value.Resolve().TryInstruction());
		if (found == m_index.end()) return none;
		auto& entry = m_implied[found->second * 2u + (truth ? 1u : 0u)];
		if (!entry.empty()) return entry;
		const auto& inst  = *found->first;
		Facts       facts = {found->second * 2u + (truth ? 1u : 0u)};
		entry             = facts; // Operands never lead back here, except through a phi.
		const auto op     = inst.GetOpcode();
		if (op == ValueOpcode::LogicalNot) {
			facts = Union(facts, Implied(inst.Arg(0), !truth));
		} else if (op == (truth ? ValueOpcode::LogicalAnd : ValueOpcode::LogicalOr)) {
			facts = Union(facts, Union(Implied(inst.Arg(0), truth), Implied(inst.Arg(1), truth)));
		}
		return m_implied[found->second * 2u + (truth ? 1u : 0u)] = std::move(facts);
	}

	// What holds in the lanes that need this argument, or nothing if no lane does.
	std::optional<Facts> ArgFacts(const Node& node, size_t arg) {
		const auto& inst = *node.inst;
		switch (inst.GetOpcode()) {
			case ValueOpcode::Phi: return PhiArgFacts(node, arg);
			case ValueOpcode::SelectU1:
			case ValueOpcode::SelectU32:
			case ValueOpcode::SelectF32:
			case ValueOpcode::SelectF64:
				return arg == 0u ? node.facts : Union(node.facts, Implied(inst.Arg(0), arg == 1u));
			case ValueOpcode::LogicalAnd:
			case ValueOpcode::LogicalOr:
				// The first operand alone decides the result when it is false, or true for an OR.
				return arg == 0u ? node.facts
				                 : Union(node.facts, Implied(inst.Arg(0), inst.GetOpcode() ==
				                                                              ValueOpcode::LogicalAnd));
			default: break;
		}
		if (const auto active = ActiveArg(m_program, inst); active && arg != *active) {
			// A resource handle's index selects the binding inside the same conditional access.
			return Union(node.facts, Implied(inst.Arg(*active), true));
		}
		return node.facts;
	}

	// A predicate keeps its value along the edge if it was computed before the phi's block. One the
	// block merges itself is the value that its phi takes from the same predecessor.
	std::optional<Facts> PhiArgFacts(const Node& node, size_t arg) {
		const auto& phi = *node.inst;
		Facts       facts;
		for (const auto fact: node.facts) {
			const auto& predicate = *m_nodes[fact / 2u].inst;
			const bool  truth     = (fact & 1u) != 0u;
			if (predicate.Parent() == phi.Parent()) {
				if (predicate.GetOpcode() != ValueOpcode::Phi) continue;
				for (size_t index = 0; index < predicate.NumArgs(); ++index) {
					if (predicate.PhiBlock(index) != phi.PhiBlock(arg)) continue;
					const auto value = predicate.Arg(index).Resolve();
					if (value.IsImmediate()) {
						if (value.U1() != truth) return {};
					} else {
						facts = Union(facts, Implied(value, truth));
					}
				}
			} else if (Dominates(predicate.Parent(), phi.Parent())) {
				facts = Union(facts, {fact});
			}
		}
		return facts;
	}

	Value Forward(Value value, const Facts& facts) {
		const auto known = [&](Value predicate, bool truth) {
			const auto found = m_index.find(predicate.Resolve().TryInstruction());
			return found != m_index.end() &&
			       std::ranges::binary_search(facts, found->second * 2u + (truth ? 1u : 0u));
		};
		while (const auto* inst = value.TryInstruction()) {
			switch (inst->GetOpcode()) {
				case ValueOpcode::SelectU1:
				case ValueOpcode::SelectU32:
				case ValueOpcode::SelectF32:
				case ValueOpcode::SelectF64:
					if (known(inst->Arg(0), true)) value = inst->Arg(1).Resolve();
					else if (known(inst->Arg(0), false)) value = inst->Arg(2).Resolve();
					else return value;
					break;
				default: return value;
			}
		}
		return value;
	}

	void FindDominators() {
		std::vector<Block*>                    order;
		std::vector<std::pair<Block*, size_t>> stack {{m_program.blocks.front(), 0}};
		m_blocks.emplace(m_program.blocks.front(), 0u);
		while (!stack.empty()) {
			auto& [block, next] = stack.back();
			if (const auto successors = block->ImmSuccessors(); next < successors.size()) {
				if (auto* successor = successors[next++]; m_blocks.emplace(successor, 0u).second) {
					stack.push_back({successor, 0});
				}
				continue;
			}
			order.push_back(block);
			stack.pop_back();
		}
		std::ranges::reverse(order);
		for (uint32_t index = 0; index < order.size(); ++index) m_blocks[order[index]] = index;
		m_dominator.assign(order.size(), UINT32_MAX);
		m_dominator[0] = 0u;
		for (bool changed = true; changed;) {
			changed = false;
			for (uint32_t index = 1; index < order.size(); ++index) {
				auto dominator = UINT32_MAX;
				for (const auto* predecessor: order[index]->ImmPredecessors()) {
					const auto found = m_blocks.find(predecessor);
					if (found == m_blocks.end() || m_dominator[found->second] == UINT32_MAX) continue;
					auto other = found->second;
					if (dominator == UINT32_MAX) dominator = other;
					while (dominator != other) {
						if (dominator > other) dominator = m_dominator[dominator];
						else other = m_dominator[other];
					}
				}
				changed |= std::exchange(m_dominator[index], dominator) != dominator;
			}
		}
	}

	bool Dominates(const Block* dominator, const Block* block) const {
		const auto first = m_blocks.find(dominator), last = m_blocks.find(block);
		if (first == m_blocks.end() || last == m_blocks.end()) return false;
		auto index = last->second;
		while (index > first->second) index = m_dominator[index];
		return index == first->second;
	}

	Program&                                   m_program;
	std::vector<Node>                          m_nodes; // In program order.
	std::unordered_map<const Inst*, uint32_t>  m_index;
	std::vector<Facts>                         m_implied; // By fact, empty until asked for.
	std::unordered_map<const Block*, uint32_t> m_blocks;  // Reverse post-order indices.
	std::vector<uint32_t>                      m_dominator;
	std::deque<Node*>                          m_queue;
};

} // namespace

void ForwardActiveValues(Program& program) {
	Pass(program).Run();
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
