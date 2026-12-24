#ifndef KYTY_COMMON_GUEST_PAUSE_H_
#define KYTY_COMMON_GUEST_PAUSE_H_

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <string_view>
#include <thread>
#include <type_traits>
#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#endif

// --pause-on-compile: holds guest time and guest threads while live shader compilation stalls the
// GPU thread. Guest threads stop by themselves in emulated calls: a suspended one could hold the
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
		return m_active != 0 ? m_begin + (THRESHOLD_NS - std::min(m_busy, THRESHOLD_NS))
		                     : UINT64_MAX;
	}

private:
	uint32_t m_active = 0;
	uint64_t m_begin  = 0;
	uint64_t m_end    = 0;
	uint64_t m_busy   = 0;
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

void BeginCompile();
void EndCompile();
// Names a compile that is about to end in the line of its pause.
void NoteCompile(std::string_view work, uint32_t ms);

// Only threads marked here ever wait in WaitWhilePaused().
void MarkGuestThread();
// Call without a lock that the GPU, present or window thread can need.
void WaitWhilePaused();
// How long the current pause has lasted; 0 while the guest runs.
[[nodiscard]] uint64_t PausedForNs();

[[nodiscard]] uint64_t HostTsc();

// Host clocks without the paused time.
[[nodiscard]] uint64_t                              GuestTsc();
[[nodiscard]] uint64_t                              GuestNs();
[[nodiscard]] std::chrono::steady_clock::time_point GuestNow();
// What GuestTsc() reads, for generated code; null when the option is off.
[[nodiscard]] const GuestClock* TscClock();

} // namespace Common::GuestPause

#endif /* KYTY_COMMON_GUEST_PAUSE_H_ */
