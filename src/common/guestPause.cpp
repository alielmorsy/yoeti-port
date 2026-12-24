#include "common/guestPause.h"

#include "common/common.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/timer.h"

#include <condition_variable>
#include <ctime>
#include <fmt/chrono.h>
#include <fmt/format.h>
#include <iterator>
#include <mutex>
#include <string>
#include <utility>

#if defined(_M_X64) || defined(__x86_64__)
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#endif

namespace Common::GuestPause {

namespace {

struct State {
	std::mutex              mutex;
	std::condition_variable changed;
	CompileStall            stall;
	std::string             notes; // The compiles of the current stall.
	uint32_t                noted  = 0;
	bool                    closed = false;
};

GuestClock        g_tsc_clock;
GuestClock        g_ns_clock;
std::atomic<bool> g_enabled {false};
// Host time the current pause started; 0 while the guest runs. Guest threads wait on this value and
// take no lock: a guest signal handler can interrupt them anywhere, and the GPU thread needs the
// mutex.
std::atomic<uint64_t> g_paused_since {0};
thread_local bool     g_guest_thread = false;

// Never destroyed: the GPU thread can still report compiles while the process exits.
State& GetState() {
	static auto& state = *new State;
	return state;
}

bool IsPaused() {
	return g_paused_since.load(std::memory_order_acquire) != 0;
}

void Pause() {
	g_tsc_clock.Hold(HostTsc);
	g_ns_clock.Hold(Common::SteadyNs);
	g_paused_since.store(Common::SteadyNs(), std::memory_order_release);
}

uint64_t Resume() {
	const auto held_ns = g_ns_clock.Release(Common::SteadyNs);
	g_tsc_clock.Release(HostTsc);
	g_paused_since.store(0, std::memory_order_release);
	g_paused_since.notify_all();
	return held_ns;
}

// Pauses and resumes on time. The GPU thread is inside the driver then, and the present thread can
// be waiting for it.
void TimingThread() {
	auto&            state = GetState();
	std::unique_lock lock(state.mutex);
	while (!state.closed) {
		const bool paused = IsPaused();
		const auto due    = state.stall.NextChange(paused);
		const auto now    = Common::SteadyNs();
		if (due == UINT64_MAX) {
			state.changed.wait(lock);
		} else if (now < due) {
			state.changed.wait_for(lock, std::chrono::nanoseconds(due - now));
		} else if (!paused) {
			Pause();
		} else {
			const auto held_ns  = Resume();
			const auto total_ns = g_ns_clock.offset.load(std::memory_order_relaxed);
			const auto notes    = std::exchange(state.notes, {});
			const auto noted    = std::exchange(state.noted, 0u);
			const auto wall     = std::time(nullptr);
			lock.unlock();
			Log::WriteToConsoleAndLog(fmt::format(
			    "Game paused {:.2f} s for shader compilation, {:.2f} s in total, until {:%H:%M:%S}, "
			    "{} compiles:{}\n",
			    static_cast<double>(held_ns) / 1e9, static_cast<double>(total_ns) / 1e9,
			    *std::localtime(&wall), noted, notes));
			lock.lock();
		}
	}
}

} // namespace

void Initialize() {
	if (Config::PauseOnCompileEnabled()) {
		g_enabled.store(true, std::memory_order_relaxed);
		std::thread(TimingThread).detach();
	}
}

void Shutdown() {
	if (!Enabled()) {
		return;
	}
	auto&           state = GetState();
	std::lock_guard lock(state.mutex);
	state.closed = true;
	if (IsPaused()) {
		Resume();
	}
	state.changed.notify_one();
}

bool Enabled() {
	return g_enabled.load(std::memory_order_relaxed);
}

void BeginCompile() {
	if (Enabled()) {
		auto&           state = GetState();
		std::lock_guard lock(state.mutex);
		state.stall.Begin(Common::SteadyNs());
		if (state.stall.IsNew() && !IsPaused()) {
			state.notes.clear();
			state.noted = 0;
		}
		state.changed.notify_one();
	}
}

void EndCompile() {
	if (Enabled()) {
		auto&           state = GetState();
		std::lock_guard lock(state.mutex);
		state.stall.End(Common::SteadyNs());
		state.changed.notify_one();
	}
}

void NoteCompile(std::string_view work, uint32_t ms) {
	constexpr uint32_t MaxNotes = 16;
	if (Enabled()) {
		auto&           state = GetState();
		std::lock_guard lock(state.mutex);
		if (state.noted++ < MaxNotes) {
			fmt::format_to(std::back_inserter(state.notes), " [{} {} ms]", work, ms);
		}
	}
}

void MarkGuestThread() {
	g_guest_thread = true;
}

void WaitWhilePaused() {
	auto since = g_paused_since.load(std::memory_order_acquire);
	while (since != 0 && g_guest_thread) {
		g_paused_since.wait(since, std::memory_order_acquire);
		since = g_paused_since.load(std::memory_order_acquire);
	}
}

uint64_t PausedForNs() {
	const auto since = g_paused_since.load(std::memory_order_acquire);
	return since != 0 ? Common::SteadyNs() - since : 0;
}

uint64_t HostTsc() {
#if defined(_M_X64) || defined(__x86_64__)
	return __rdtsc();
#else
	return Common::SteadyNs();
#endif
}

uint64_t GuestTsc() {
	return Enabled() ? g_tsc_clock.Read(HostTsc) : HostTsc();
}

uint64_t GuestNs() {
	return Enabled() ? g_ns_clock.Read(Common::SteadyNs) : Common::SteadyNs();
}

std::chrono::steady_clock::time_point GuestNow() {
	using Clock = std::chrono::steady_clock;
	return Clock::time_point(
	    std::chrono::duration_cast<Clock::duration>(std::chrono::nanoseconds(GuestNs())));
}

const GuestClock* TscClock() {
	return Enabled() ? &g_tsc_clock : nullptr;
}

} // namespace Common::GuestPause
