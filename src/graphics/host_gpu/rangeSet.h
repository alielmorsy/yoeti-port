// SPDX-FileCopyrightText: Copyright 2026 TheCruZ and the KytyPS5-GTA contributors
// SPDX-License-Identifier: GPL-2.0-only

#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RANGESET_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RANGESET_H_

#include "common/assert.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class RangeSet final {
public:
	void Add(uint64_t address, uint64_t size) {
		const auto end = End(address, size);
		// Intervals that overlap or touch [address, end) merge with it.
		auto first = LowerBound(address);
		if (first != Pos {} && At(Prev(first)).end >= address) {
			first = Prev(first);
			if (At(first).begin <= address && At(first).end >= end) {
				return;
			}
		} else if (first != EndPos() && At(first).begin == address && At(first).end >= end) {
			return;
		}
		uint64_t begin = address;
		uint64_t last  = end;
		auto     it    = first;
		for (; it != EndPos() && At(it).begin <= last; it = Next(it)) {
			begin = std::min(begin, At(it).begin);
			last  = std::max(last, At(it).end);
		}
		const Interval merged {begin, last};
		Replace(first, it, &merged, 1);
	}

	void Subtract(uint64_t address, uint64_t size) {
		const auto end   = End(address, size);
		auto       first = LowerBound(address);
		if (first != Pos {} && At(Prev(first)).end > address) {
			first = Prev(first);
		}
		auto last = first;
		while (last != EndPos() && At(last).begin < end) {
			last = Next(last);
		}
		if (first == last) {
			return;
		}
		// What remains of the first and the last interval replaces them all.
		Interval parts[2];
		size_t   count = 0;
		if (At(first).begin < address) {
			parts[count++] = {At(first).begin, address};
		}
		if (const auto tail = At(Prev(last)).end; tail > end) {
			parts[count++] = {end, tail};
		}
		Replace(first, last, parts, count);
	}

	// Empties the set but keeps a block's memory for the next time it outgrows m_small.
	void Clear() {
		m_small_count = 0;
		if (!m_blocks.empty()) {
			m_spare = std::move(m_blocks.front());
			m_spare.clear();
			m_blocks.clear();
			m_heads.clear();
		}
	}

	template <typename Func>
	void ForEach(Func&& func) const {
		for (size_t block = 0; block < BlockCount(); ++block) {
			for (const auto& range: Block(block)) {
				func(range.begin, range.end);
			}
		}
	}

	[[nodiscard]] bool Intersects(uint64_t address, uint64_t size) const {
		const auto end = End(address, size);
		const auto it  = LowerBound(address);
		if (it != Pos {} && At(Prev(it)).end > address) {
			return true;
		}
		return it != EndPos() && At(it).begin < end;
	}

	[[nodiscard]] bool Contains(uint64_t address, uint64_t size) const {
		const auto end = End(address, size);
		const auto it  = UpperBound(address);
		if (it == Pos {}) {
			return false;
		}
		const auto& range = At(Prev(it));
		return range.begin <= address && range.end >= end;
	}

	template <typename Func>
	void ForEachInRange(uint64_t address, uint64_t size, Func&& func) const {
		const auto end = End(address, size);
		auto       it  = UpperBound(address);
		if (it != Pos {}) {
			it = Prev(it);
		}
		for (; it != EndPos() && At(it).begin < end; it = Next(it)) {
			const auto begin = std::max(address, At(it).begin);
			const auto last  = std::min(end, At(it).end);
			if (begin < last) {
				func(begin, last);
			}
		}
	}

	[[nodiscard]] bool Empty() const { return BlockCount() == 0; }

private:
	struct Interval {
		uint64_t begin = 0;
		uint64_t end   = 0;
	};
	using Intervals                  = std::vector<Interval>;
	static constexpr size_t BlockMax = 128;
	static constexpr size_t SmallMax = 8;

	[[nodiscard]] size_t BlockCount() const {
		return m_blocks.empty() ? static_cast<size_t>(m_small_count != 0) : m_blocks.size();
	}
	[[nodiscard]] std::span<const Interval> Block(size_t block) const {
		return m_blocks.empty() ? std::span<const Interval>(m_small.data(), m_small_count)
		                        : std::span<const Interval>(m_blocks[block]);
	}

	// An interval's place: its block and its index there ({block count, 0}: the end; {0, 0}: the
	// first interval, and the end of an empty set).
	struct Pos {
		size_t block = 0;
		size_t index = 0;
		bool   operator==(const Pos& other) const = default;
	};
	[[nodiscard]] Pos             EndPos() const { return {BlockCount(), 0}; }
	[[nodiscard]] const Interval& At(Pos pos) const { return Block(pos.block)[pos.index]; }
	[[nodiscard]] Pos             Next(Pos pos) const {
        return ++pos.index < Block(pos.block).size() ? pos : Pos {pos.block + 1, 0};
	}
	[[nodiscard]] Pos Prev(Pos pos) const {
		return pos.index != 0 ? Pos {pos.block, pos.index - 1}
		                      : Pos {pos.block - 1, Block(pos.block - 1).size() - 1};
	}
	// The first interval beginning at or after the address (LowerBound), after it (UpperBound):
	// in the last block whose first one begins before (at or before) it, else the next block's
	// first.
	[[nodiscard]] Pos LowerBound(uint64_t address) const {
		const auto block =
		    m_blocks.empty()
		        ? BlockCount()
		        : static_cast<size_t>(std::lower_bound(m_heads.begin(), m_heads.end(), address) -
		                              m_heads.begin());
		if (block == 0) {
			return {};
		}
		const auto ranges = Block(block - 1);
		const auto index  = static_cast<size_t>(
            std::lower_bound(ranges.begin(), ranges.end(), address,
                             [](const Interval& range, uint64_t value) { return range.begin < value; }) -
            ranges.begin());
		return index < ranges.size() ? Pos {block - 1, index} : Pos {block, 0};
	}
	[[nodiscard]] Pos UpperBound(uint64_t address) const {
		const auto block =
		    m_blocks.empty()
		        ? BlockCount()
		        : static_cast<size_t>(std::upper_bound(m_heads.begin(), m_heads.end(), address) -
		                              m_heads.begin());
		if (block == 0) {
			return {};
		}
		const auto ranges = Block(block - 1);
		const auto index  = static_cast<size_t>(
            std::upper_bound(ranges.begin(), ranges.end(), address,
                             [](uint64_t value, const Interval& range) { return value < range.begin; }) -
            ranges.begin());
		return index < ranges.size() ? Pos {block - 1, index} : Pos {block, 0};
	}

	// The intervals [first, last) replaced with `count` intervals that keep the order.
	void Replace(Pos first, Pos last, const Interval* items, size_t count) {
		if (m_blocks.empty()) {
			auto*      data = m_small.data();
			const auto from = first.block == 0 ? first.index : m_small_count;
			const auto to   = last.block == 0 ? last.index : m_small_count;
			const auto size = m_small_count - (to - from) + count;
			if (size <= SmallMax) {
				std::memmove(data + from + count, data + to,
				             (m_small_count - to) * sizeof(Interval));
				std::copy_n(items, count, data + from);
				m_small_count = size;
				return;
			}
			auto& block = m_blocks.emplace_back(std::move(m_spare));
			block.reserve(BlockMax + 1);
			block.assign(data, data + m_small_count);
			m_heads.push_back(data[0].begin);
			m_small_count = 0;
			first         = {0, from};
			last          = {0, to};
		}
		// (The end is the last block's end; a block's start, the previous block's end when it
		// closes a removal.)
		const auto at_end = [&](Pos& pos) {
			if (pos.block == m_blocks.size()) {
				pos = {pos.block - 1, m_blocks[pos.block - 1].size()};
			}
		};
		at_end(first);
		at_end(last);
		if (last.index == 0 && last.block > first.block) {
			last = {last.block - 1, m_blocks[last.block - 1].size()};
		}
		if (first.block == last.block) {
			auto& block = m_blocks[first.block];
			if (count == last.index - first.index) {
				std::copy(items, items + count, block.begin() + static_cast<ptrdiff_t>(first.index));
			} else {
				block.erase(block.begin() + static_cast<ptrdiff_t>(first.index),
				            block.begin() + static_cast<ptrdiff_t>(last.index));
				block.insert(block.begin() + static_cast<ptrdiff_t>(first.index), items, items + count);
			}
			Fix(first.block);
			return;
		}
		// The first block's tail, the blocks between and the last block's head go; the items end
		// the first block.
		auto& head_block = m_blocks[first.block];
		auto& tail_block = m_blocks[last.block];
		tail_block.erase(tail_block.begin(), tail_block.begin() + static_cast<ptrdiff_t>(last.index));
		head_block.erase(head_block.begin() + static_cast<ptrdiff_t>(first.index), head_block.end());
		head_block.insert(head_block.end(), items, items + count);
		m_blocks.erase(m_blocks.begin() + static_cast<ptrdiff_t>(first.block + 1),
		               m_blocks.begin() + static_cast<ptrdiff_t>(last.block));
		m_heads.erase(m_heads.begin() + static_cast<ptrdiff_t>(first.block + 1),
		              m_heads.begin() + static_cast<ptrdiff_t>(last.block));
		// (The last block, next to the first now: fixed first, the first block's index holds.)
		Fix(first.block + 1);
		Fix(first.block);
	}

	// A changed block: removed when empty, split when over BlockMax, joined with the next when
	// both are small; its head set again.
	void Fix(size_t b) {
		if (m_blocks[b].empty()) {
			m_blocks.erase(m_blocks.begin() + static_cast<ptrdiff_t>(b));
			m_heads.erase(m_heads.begin() + static_cast<ptrdiff_t>(b));
			return;
		}
		if (m_blocks[b].size() > BlockMax) {
			std::vector<Intervals> pieces;
			auto&                  block = m_blocks[b];
			for (size_t at = BlockMax / 2; at < block.size(); at += BlockMax / 2) {
				pieces.emplace_back(
				    block.begin() + static_cast<ptrdiff_t>(at),
				    block.begin() + static_cast<ptrdiff_t>(std::min(block.size(), at + BlockMax / 2)));
			}
			block.resize(BlockMax / 2);
			for (size_t i = 0; i < pieces.size(); ++i) {
				m_heads.insert(m_heads.begin() + static_cast<ptrdiff_t>(b + 1 + i),
				               pieces[i].front().begin);
				m_blocks.insert(m_blocks.begin() + static_cast<ptrdiff_t>(b + 1 + i),
				                std::move(pieces[i]));
			}
		} else if (b + 1 < m_blocks.size() &&
		           m_blocks[b].size() + m_blocks[b + 1].size() <= BlockMax / 2) {
			auto& next = m_blocks[b + 1];
			m_blocks[b].insert(m_blocks[b].end(), next.begin(), next.end());
			m_blocks.erase(m_blocks.begin() + static_cast<ptrdiff_t>(b + 1));
			m_heads.erase(m_heads.begin() + static_cast<ptrdiff_t>(b + 1));
		}
		m_heads[b] = m_blocks[b].front().begin;
	}

	static uint64_t End(uint64_t address, uint64_t size) {
		if (size == 0 || size > UINT64_MAX - address) {
			EXIT("invalid range-set address or size\n");
		}
		return address + size;
	}

	// Disjoint, non-adjacent intervals in ascending order. Up to SmallMax of them lie in m_small
	// and need no allocation: most sets hold what one dispatch or packet accesses. A set that
	// outgrows it lies in blocks of at most BlockMax intervals until it is empty again, with each
	// block's first address in m_heads: a lookup searches two short arrays, and a change moves the
	// tail of one block.
	std::array<Interval, SmallMax> m_small;
	size_t                         m_small_count = 0; // 0 if there are blocks.
	std::vector<Intervals>         m_blocks;
	std::vector<uint64_t>          m_heads;
	Intervals                      m_spare; // Empty: memory for the first block.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RANGESET_H_
