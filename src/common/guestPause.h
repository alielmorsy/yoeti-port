#ifndef KYTY_COMMON_GUEST_PAUSE_H_
#define KYTY_COMMON_GUEST_PAUSE_H_

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>
#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#endif

// --pause-on-compile: holds guest time and guest threads while live shader compilation stalls the
// GPU thread. --auto-pause-on-compile does it only for large shaders, see AutoStall. Guest threads stop by themselves in emulated calls: a suspended one could hold the
// heap or driver lock the compile needs.
namespace Common::GuestPause {

// A host clock the guest reads, min(host, limit) - offset. The sequence is odd during a change.
// The loader's RDTSC rewrite reads the same fields.
struct GuestClock {
	std::atomic<uint64_t> sequence {0};
	std::atomic<uint64_t> limit {UINT64_MAX};
	std::atomic<uint64_t> offset {0};

	template <typename HostClock>
	[[nodiscard]] uint64_t Read(HostClock host) const {
		for (;;) {
			const auto begin = sequence.load(std::memory_order_acquire);
			if ((begin & 1u) == 0) {
				OrderHostClock();
				const auto now = host();
				OrderHostClock();
				const auto value = std::min(now, limit.load(std::memory_order_relaxed)) -
				                   offset.load(std::memory_order_relaxed);
				std::atomic_thread_fence(std::memory_order_acquire);
				if (sequence.load(std::memory_order_relaxed) == begin) {
					return value;
				}
			}
			std::this_thread::yield();
		}
	}

	// Hold and Release read the host clock after the sequence turns odd, so no reader has already
	// returned a later value. They need external locking.
	template <typename HostClock>
	void Hold(HostClock host) {
		BeginChange();
		limit.store(host(), std::memory_order_relaxed);
		sequence.fetch_add(1, std::memory_order_release);
	}

	// Returns how long the clock was held.
	template <typename HostClock>
	uint64_t Release(HostClock host) {
		BeginChange();
		const auto held = host() - limit.load(std::memory_order_relaxed);
		offset.fetch_add(held, std::memory_order_relaxed);
		limit.store(UINT64_MAX, std::memory_order_relaxed);
		sequence.fetch_add(1, std::memory_order_release);
		return held;
	}

private:
	// RDTSC is not ordered with the loads around it.
	static void OrderHostClock() {
#if defined(_M_X64) || defined(__x86_64__)
		_mm_lfence();
#else
		std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
	}

	void BeginChange() {
		sequence.fetch_add(1, std::memory_order_relaxed);
		std::atomic_thread_fence(std::memory_order_seq_cst);
		OrderHostClock();
	}
};
static_assert(std::is_standard_layout_v<GuestClock> && sizeof(GuestClock) == 24);

// Decides when compiles hold the guest. Every time is in nanoseconds of one monotonic clock.
class CompileStall {
public:
	// Small compiles must not cause a hitch. This counts compile time only, so a game that builds
	// one small shader per frame is not held.
	static constexpr uint64_t THRESHOLD_NS = 200'000'000;
	// Compiles this close together are one stall.
	static constexpr uint64_t GAP_NS = 75'000'000;

	explicit CompileStall(uint64_t threshold = THRESHOLD_NS): m_threshold(threshold) {}

	void Begin(uint64_t now) {
		if (m_active++ == 0) {
			if (now - m_end >= GAP_NS) {
				m_busy = 0;
			}
			m_begin = now;
		}
	}

	void End(uint64_t now) {
		if (m_active != 0 && --m_active == 0) {
			m_busy += now - m_begin;
			m_end = now;
		}
	}

	// Whether the compile that just began is the first of a stall.
	[[nodiscard]] bool IsNew() const { return m_active == 1 && m_busy == 0; }

	// When a running guest is to be paused, or a paused one resumed; UINT64_MAX for not yet known.
	[[nodiscard]] uint64_t NextChange(bool paused) const {
		if (paused) {
			return m_active == 0 ? m_end + GAP_NS : UINT64_MAX;
		}
		return m_active != 0 ? m_begin + (m_threshold - std::min(m_busy, m_threshold))
		                     : UINT64_MAX;
	}

private:
	uint64_t m_threshold;
	uint32_t m_active = 0;
	uint64_t m_begin  = 0;
	uint64_t m_end    = 0;
	uint64_t m_busy   = 0;
};

// The same decision for --auto-pause-on-compile, by the size of what is compiled in SPIR-V words,
// which is known before the slow part begins. Somebody waits for a compute pipeline and for a large
// draw pipeline; the draws of a small one are left out, unless Await() says that they cannot be.
//
// The sizes are from the driver times of 927 live compiles of Ghost of Yotei on an RTX 3070 Ti.
class AutoStall {
public:
	struct Limits {
		// All stages of a draw pipeline whose draws are left out. Up to here it is there after 320 ms
		// (median of the largest, 90 % within 420 ms), beyond it after 400 ms to 3 s.
		uint64_t draw_words = 60'000;
		// Anything that is waited for. Up to here the wait is 30 to 90 ms, beyond it 290 ms and more.
		uint64_t wait_words = 20'000;
		// Everything being compiled. A thread does about 150 words per ms, so 30,000 of them are the
		// 200 ms after which --pause-on-compile pauses.
		uint64_t sum_words = SUM_WORDS_PER_THREAD;
	};
	static constexpr uint64_t SUM_WORDS_PER_THREAD = 30'000;
	// Small ones that are waited for one after the other. Hardly any takes this long alone.
	static constexpr uint64_t THRESHOLD_NS = 500'000'000;
	// Short grace before pausing on a large or combined compile, so 0 ms driver cache hits finish
	// without pausing the guest.
	static constexpr uint64_t IMMEDIATE_GRACE_NS = 25'000'000;

	explicit AutoStall(Limits limits): m_limits(limits) {}

	void Begin(uint64_t id, uint64_t words, bool draw, std::string name, uint64_t now) {
		const bool waited = !draw || words > m_limits.draw_words;
		m_compiles.push_back({id, words, waited, std::move(name)});
		if (waited) {
			m_stall.Begin(now);
			m_waited_count++;
			m_words += words;
			CheckSum(now);
		}
		UpdateImmediate(now);
	}
	// Somebody waits for a draw pipeline after all.
	void Await(uint64_t id, uint64_t now) {
		if (const auto compile = Find(id); compile != m_compiles.end() && !compile->waited) {
			compile->waited = true;
			m_stall.Begin(now);
			m_waited_count++;
			m_words += compile->words;
			CheckSum(now);
			UpdateImmediate(now);
		}
	}
	void End(uint64_t id, uint64_t now) {
		if (const auto compile = Find(id); compile != m_compiles.end()) {
			const auto [_, words, waited, name] = *compile;
			m_compiles.erase(compile);
			if (waited) {
				m_stall.End(now);
				m_waited_count--;
				m_words -= words;
				CheckSum(now);
			}
			UpdateImmediate(now);
		}
	}

	[[nodiscard]] bool IsNew() const { return m_stall.IsNew(); }

	// As CompileStall::NextChange; IMMEDIATE_GRACE_NS after a large or combined compile starts.
	[[nodiscard]] uint64_t NextChange(bool paused) const {
		const auto stall_due = m_stall.NextChange(paused);
		if (!paused && m_immediate_since != UINT64_MAX) {
			return std::min(stall_due, m_immediate_since + IMMEDIATE_GRACE_NS);
		}
		return stall_due;
	}

	// What a pause that begins now is for.
	[[nodiscard]] std::string Reason() const {
		if (const auto* large = Large(); large != nullptr) {
			return large->name + "of " + std::to_string(large->words) + " words";
		}
		if (m_over_sum) {
			return std::to_string(m_waited_count) + " compiles of " + std::to_string(m_words) +
			       " words together";
		}
		return "small compiles one after the other";
	}

private:
	struct Compile {
		uint64_t    id;
		uint64_t    words;
		bool        waited;
		std::string name; // Ends with a space.
	};

	[[nodiscard]] std::vector<Compile>::iterator Find(uint64_t id) {
		return std::ranges::find(m_compiles, id, &Compile::id);
	}
	// The largest that is waited for too long.
	[[nodiscard]] const Compile* Large() const {
		const Compile* large = nullptr;
		for (const auto& compile: m_compiles) {
			if (compile.waited && compile.words > m_limits.wait_words &&
			    (large == nullptr || compile.words > large->words)) {
				large = &compile;
			}
		}
		return large;
	}
	// Too much at once counts as one more that is waited for.
	void CheckSum(uint64_t now) {
		if (const bool over = m_words > m_limits.sum_words && m_waited_count > 1;
		    over != m_over_sum) {
			m_over_sum = over;
			if (over) {
				m_stall.Begin(now);
			} else {
				m_stall.End(now);
			}
		}
	}
	void UpdateImmediate(uint64_t now) {
		if (m_over_sum || Large() != nullptr) {
			if (m_immediate_since == UINT64_MAX) {
				m_immediate_since = now;
			}
		} else {
			m_immediate_since = UINT64_MAX;
		}
	}

	Limits               m_limits;
	CompileStall         m_stall {THRESHOLD_NS};
	std::vector<Compile> m_compiles;
	uint64_t             m_words           = 0;
	uint32_t             m_waited_count    = 0;
	bool                 m_over_sum        = false;
	uint64_t             m_immediate_since = UINT64_MAX;
};

void Initialize();
// Ends a pause and allows no other.
void Shutdown();

struct Lifecycle {
	static constexpr const char* name               = "GuestPause";
	static constexpr auto        initialize         = GuestPause::Initialize;
	static constexpr auto        shutdown           = GuestPause::Shutdown;
	static constexpr auto        emergency_shutdown = GuestPause::Shutdown;
};

[[nodiscard]] bool Enabled();
// Whether --auto-pause-on-compile decides, and whether draws may be left out until their pipeline is
// there, which KYTY_AUTO_PAUSE_SKIP=0 turns off.
[[nodiscard]] bool Automatic();
[[nodiscard]] bool LeavesOutDraws();
[[nodiscard]] uint64_t LeftOutDrawWords(); // AutoStall::Limits::draw_words
// Up to here waiting for a draw pipeline would not pause the game, so more of its draws are left out
// instead, see LeaveOut::WhyWait. 0 with KYTY_ASYNC_SKIP_NONPAUSING=0.
[[nodiscard]] uint64_t SkippedDrawWords();

// A compile that starts, whose number the other calls take. words: SPIR-V words, 0 for one without a
// size. Only AutoStall looks at the arguments. name ends with a space.
[[nodiscard]] uint64_t BeginCompile(uint64_t words = 0, bool draw = false, std::string name = {});
void                   AwaitCompile(uint64_t id);
void                   EndCompile(uint64_t id);
// Names a compile that is about to end in the line of its pause.
void NoteCompile(std::string_view work, uint32_t ms);

// Only threads marked here ever wait in WaitWhilePaused().
void MarkGuestThread();
// Call without a lock that the GPU, present or window thread can need.
void WaitWhilePaused();
// How long the current pause has lasted; 0 while the guest runs.
[[nodiscard]] uint64_t PausedForNs();
// All pauses since the start, the current one included.
[[nodiscard]] uint64_t PausedInAllNs();

// Since the last call, with --auto-pause-on-compile.
struct Counts {
	uint64_t unpaused    = 0; // Compiles during which the game was never paused.
	uint64_t unpaused_ns = 0;
	uint64_t pauses      = 0; // That ended.
	uint64_t paused_ns   = 0;
};
[[nodiscard]] Counts TakeCounts();

[[nodiscard]] uint64_t HostTsc();

// Host clocks without the paused time.
[[nodiscard]] uint64_t                              GuestTsc();
[[nodiscard]] uint64_t                              GuestNs();
[[nodiscard]] std::chrono::steady_clock::time_point GuestNow();
// What GuestTsc() reads, for generated code; null when the option is off.
[[nodiscard]] const GuestClock* TscClock();

} // namespace Common::GuestPause

#endif /* KYTY_COMMON_GUEST_PAUSE_H_ */
