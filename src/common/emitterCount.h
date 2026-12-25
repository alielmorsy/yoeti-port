// Measuring only, with KYTY_COUNT_EMITTERS=1 and for Ghost of Yotei 1.512. The game's main thread
// waits every frame for particle counts the GPU has just written. This counts the emitters for which
// an upper bound would not do instead, and checks that nothing but the CPU writes +0x30 of a record.
#ifndef KYTY_COMMON_EMITTER_COUNT_H_
#define KYTY_COMMON_EMITTER_COUNT_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <shared_mutex>

namespace EmitterCount {

inline bool Enabled() {
	static const bool enabled = [] {
		const char* env = std::getenv("KYTY_COUNT_EMITTERS");
		return env != nullptr && env[0] == '1';
	}();
	return enabled;
}

// Address of the MOV RBX, RDI at 0x11e0438, replaced by an instruction that traps, or 0. RDI is the
// emitter there.
inline std::atomic<uint64_t> g_hook {0};
constexpr uint64_t           HookOffset   = 0x11e0438;
constexpr uint64_t           BudgetOffset = 0x6aac24c;

enum Group : uint32_t { Maximum, KeepAlive, BoxCentre, Field1c, Field20, GroupCount };

struct Counts {
	uint64_t                         calls = 0, none = 0, unread = 0, closed = 0, must = 0, must_closed = 0;
	uint64_t                         sizes = 0, size_wrong = 0, landings = 0, landing_changes = 0;
	uint32_t                         budget_max = 0;
	std::array<uint64_t, GroupCount> groups {}, alone {};
	uint64_t                         frames = 0, frames_must = 0, pages = 0, pages_must = 0;
	std::set<uint64_t>               page_set, page_must_set;

	void EndFrame() {
		frames++;
		pages += page_set.size();
		pages_must += page_must_set.size();
		frames_must += page_must_set.empty() ? 0 : 1;
		page_set.clear();
		page_must_set.clear();
	}
};
inline std::mutex g_mutex;
inline Counts     g_counts;

// The addresses of +0x30 of all records seen.
inline std::shared_mutex     g_watch_mutex;
inline std::set<uint64_t>    g_watch;
inline std::atomic<uint64_t> g_watch_low {UINT64_MAX}, g_watch_high {0};

inline void Watch(uint64_t vaddr) {
	{
		std::shared_lock lock(g_watch_mutex);
		if (g_watch.contains(vaddr)) {
			return;
		}
	}
	std::unique_lock lock(g_watch_mutex);
	g_watch.insert(vaddr);
	g_watch_low  = *g_watch.begin();
	g_watch_high = *g_watch.rbegin();
}

// Before bytes the GPU wrote replace those in guest memory.
template <typename Read>
void CheckLanding(uint64_t vaddr, const void* data, uint64_t size, Read&& read) {
	if (vaddr > g_watch_high.load(std::memory_order_relaxed) ||
	    vaddr + size <= g_watch_low.load(std::memory_order_relaxed)) {
		return;
	}
	uint64_t         landings = 0, changes = 0;
	std::shared_lock lock(g_watch_mutex);
	for (auto at = g_watch.lower_bound(vaddr); at != g_watch.end() && *at + 4 <= vaddr + size; ++at) {
		uint32_t before = 0, after = 0;
		std::memcpy(&after, static_cast<const uint8_t*>(data) + (*at - vaddr), sizeof(after));
		if (!read(*at, before)) {
			continue;
		}
		landings++;
		if (before != after && changes++ < 4) {
			std::fprintf(stderr, "[EMITTERS] a copy changes 0x%llx: %u to %u\n",
			             static_cast<unsigned long long>(*at), before, after);
		}
	}
	lock.unlock(); // Count takes the two locks in the other order.
	std::lock_guard counts(g_mutex);
	g_counts.landings += landings;
	g_counts.landing_changes += changes;
}

// read(address, value&) and closed(address, size) come from the caller.
template <typename Read, typename Closed>
void Count(uint64_t object, uint64_t budget, Read&& read, Closed&& closed) {
	std::lock_guard lock(g_mutex);
	auto&           c = g_counts;
	c.calls++;
	uint64_t definition = 0, constants = 0, record = 0;
	uint8_t  started = 0;
	if (!read(object + 0x30, definition) || !read(object + 0x118, constants) ||
	    !read(object + 0x120, record) || !read(object + 0x90, started)) {
		c.unread++;
		return;
	}
	if (record == 0) {
		c.none++;
		return;
	}
	uint32_t maximum = 0, capacity = 0, spawn = 0, centre = 0, reads_1c = 0, skips_20 = 0;
	uint32_t at_1c = 0, at_20 = 0, total = 0, table = 0, kind = 0;
	int32_t  per_slot = 0;
	if (definition == 0 || constants == 0 || !read(definition + 0xbc, maximum) ||
	    !read(constants + 0x2c, capacity) || !read(definition + 0x168, spawn) ||
	    !read(definition + 0x80, centre) || !read(definition + 0xb8, reads_1c) ||
	    !read(definition + 0x220, skips_20) || !read(record + 0x1c, at_1c) ||
	    !read(record + 0x20, at_20) || !read(budget, total) || !read(record + 0x30, table) ||
	    !read(definition + 0xa4, kind) || !read(definition + 0xf8, per_slot)) {
		c.unread++;
		return;
	}
	c.budget_max = std::max(c.budget_max, total);
	// The size as the game computed it when it set the record up (0x11dbf4d-0x11dbf70).
	Watch(record + 0x30);
	const uint32_t expected = kind == 5 ? 0 : static_cast<uint32_t>(std::max(per_slot, 1)) * capacity;
	c.sizes++;
	if (table != expected && c.size_wrong++ < 20) {
		std::fprintf(stderr, "[EMITTERS] table size at 0x%llx is %u, expected %u\n",
		             static_cast<unsigned long long>(record + 0x30), table, expected);
	}
	const std::array<bool, GroupCount> in {
	    maximum != 0 && capacity >= maximum, spawn == 4 && started == 0, centre == 1,
	    reads_1c != 0 && at_1c != 0, skips_20 == 0 && at_20 != 0};
	const auto waits = closed(record + 4, uint64_t {4});
	const auto hits  = std::ranges::count(in, true);
	for (uint32_t i = 0; i < GroupCount; ++i) {
		c.groups[i] += in[i] ? 1 : 0;
		c.alone[i] += in[i] && hits == 1 ? 1 : 0;
	}
	c.must += hits != 0 ? 1 : 0;
	if (waits) {
		c.closed++;
		c.page_set.insert(record >> 12u);
		if (hits != 0) {
			c.must_closed++;
			c.page_must_set.insert(record >> 12u);
		}
	}
}

inline void EndFrame() {
	std::lock_guard lock(g_mutex);
	g_counts.EndFrame();
}

inline void Print(FILE* out) {
	std::lock_guard lock(g_mutex);
	const auto&     c = g_counts;
	const double    f = static_cast<double>(std::max<uint64_t>(c.frames, 1));
	std::fprintf(out,
	             "  EMITTERS per frame over %llu frames: called %.2f, no record %.2f, unread %.2f, record "
	             "closed %.2f on %.2f pages | must wait %.2f, of them closed %.2f on %.2f pages, in "
	             "%.1f%% of the frames | budget at most %u\n",
	             static_cast<unsigned long long>(c.frames), c.calls / f, c.none / f, c.unread / f,
	             c.closed / f, c.pages / f, c.must / f, c.must_closed / f, c.pages_must / f,
	             100 * c.frames_must / f, c.budget_max);
	constexpr std::array names {"maximum", "keep_alive", "box_centre", "field_1c", "field_20"};
	std::fprintf(out, "  EMITTER_GROUPS per frame (only this group):");
	for (uint32_t i = 0; i < GroupCount; ++i) {
		std::fprintf(out, " %s %.2f (%.2f)", names[i], c.groups[i] / f, c.alone[i] / f);
	}
	std::fprintf(out, " | table sizes checked %llu, wrong %llu | copies over them %llu, changed %llu\n",
	             static_cast<unsigned long long>(c.sizes), static_cast<unsigned long long>(c.size_wrong),
	             static_cast<unsigned long long>(c.landings),
	             static_cast<unsigned long long>(c.landing_changes));
	g_counts = {};
}

} // namespace EmitterCount

#endif // KYTY_COMMON_EMITTER_COUNT_H_
