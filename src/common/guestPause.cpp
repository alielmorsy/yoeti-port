#include "common/guestPause.h"

#include "common/common.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/parallelFor.h"
#include "common/timer.h"

#include <condition_variable>
#include <cstdlib>
#include <ctime>
#include <fmt/chrono.h>
#include <fmt/format.h>
#include <iterator>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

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
	AutoStall               automatic {AutoStall::Limits {}}; // In place of stall if g_automatic.
	std::string             notes; // The compiles of the current stall.
	std::string             reason; // Of the current pause, if g_automatic.
	uint32_t                noted  = 0;
	bool                    closed = false;

	// For the counts.
	struct Running {
		uint64_t id;
		uint64_t begin;
		bool     paused;
	};
	std::vector<Running> running;
	uint64_t             last_id = 0;
	Counts               counts;
};

GuestClock        g_tsc_clock;
GuestClock        g_ns_clock;
std::atomic<bool> g_enabled {false};
std::atomic<bool> g_automatic {false};
std::atomic<bool> g_leaves_out {false};
uint64_t          g_draw_words = 0; // Before g_leaves_out.
uint64_t          g_skip_words = 0; // Before g_leaves_out.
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

uint64_t EnvWords(const char* name, uint64_t otherwise) {
	const char* value = std::getenv(name);
	return value != nullptr && *value >= '0' && *value <= '9' ? std::strtoull(value, nullptr, 10)
	                                                          : otherwise;
}

// A compile, or the wait for one, began. With the mutex held.
void AfterBegin(State& state) {
	if ((Automatic() ? state.automatic.IsNew() : state.stall.IsNew()) && !IsPaused()) {
		state.notes.clear();
		state.noted = 0;
	}
	state.changed.notify_one();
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
		const auto due    = Automatic() ? state.automatic.NextChange(paused)
		                                : state.stall.NextChange(paused);
		const auto now    = Common::SteadyNs();
		if (due == UINT64_MAX) {
			state.changed.wait(lock);
		} else if (now < due) {
			state.changed.wait_for(lock, std::chrono::nanoseconds(due - now));
		} else if (!paused) {
			if (Automatic()) {
				state.reason = state.automatic.Reason();
				for (auto& compile: state.running) {
					compile.paused = true;
				}
			}
			Pause();
		} else {
			const auto held_ns  = Resume();
			const auto total_ns = g_ns_clock.offset.load(std::memory_order_relaxed);
			const auto notes    = std::exchange(state.notes, {});
			const auto noted    = std::exchange(state.noted, 0u);
			const auto reason   = std::exchange(state.reason, {});
			const auto wall     = std::time(nullptr);
			state.counts.pauses++;
			state.counts.paused_ns += held_ns;
			lock.unlock();
			Log::WriteToConsoleAndLog(fmt::format(
			    "Game paused {:.2f} s for shader compilation, {:.2f} s in total, until {:%H:%M:%S}, "
			    "{}{}{} compiles:{}\n",
			    static_cast<double>(held_ns) / 1e9, static_cast<double>(total_ns) / 1e9,
			    *std::localtime(&wall), reason.empty() ? "" : "because of " + reason,
			    reason.empty() ? "" : ", ", noted, notes));
			lock.lock();
		}
	}
}

} // namespace

void Initialize() {
	if (Config::AutoPauseOnCompileEnabled()) {
		// As many as PipelineCache builds pipelines with.
		AutoStall::Limits limits;
		limits.draw_words = EnvWords("KYTY_AUTO_PAUSE_DRAW_WORDS", limits.draw_words);
		limits.wait_words = EnvWords("KYTY_AUTO_PAUSE_WAIT_WORDS", limits.wait_words);
		limits.sum_words  = EnvWords("KYTY_AUTO_PAUSE_SUM_WORDS",
		                             AutoStall::SUM_WORDS_PER_THREAD * PipelineBuildThreads());
		const char* skip  = std::getenv("KYTY_AUTO_PAUSE_SKIP");
		const bool  leaves_out = skip == nullptr || *skip != '0';
		GetState().automatic   = AutoStall(limits);
		g_draw_words           = limits.draw_words;
		const char* nonpausing = std::getenv("KYTY_ASYNC_SKIP_NONPAUSING");
		g_skip_words = nonpausing == nullptr || *nonpausing != '0' ? limits.wait_words : 0;
		g_leaves_out.store(leaves_out, std::memory_order_release);
		g_automatic.store(true, std::memory_order_release);
		Log::WriteToConsoleAndLog(fmt::format(
		    "Automatic pause for compiles over {} words, {} words together{}\n", limits.wait_words,
		    limits.sum_words,
		    leaves_out ? fmt::format("; draws are left out for up to {} words", limits.draw_words)
		               : std::string {}));
	}
	if (Automatic() || Config::PauseOnCompileEnabled()) {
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
	g_leaves_out.store(false, std::memory_order_release);
	if (IsPaused()) {
		Resume();
	}
	state.changed.notify_one();
}

bool Enabled() {
	return g_enabled.load(std::memory_order_relaxed);
}

bool Automatic() {
	return g_automatic.load(std::memory_order_acquire);
}

bool LeavesOutDraws() {
	return g_leaves_out.load(std::memory_order_acquire);
}

uint64_t LeftOutDrawWords() {
	return g_draw_words;
}

uint64_t SkippedDrawWords() {
	return g_skip_words;
}

uint64_t BeginCompile(uint64_t words, bool draw, std::string name) {
	if (!Enabled()) {
		return 0;
	}
	auto&           state = GetState();
	std::lock_guard lock(state.mutex);
	const auto      now = Common::SteadyNs();
	const auto      id  = ++state.last_id;
	if (Automatic()) {
		state.automatic.Begin(id, words, draw && LeavesOutDraws(), std::move(name), now);
		state.running.push_back({id, now, IsPaused()});
	} else {
		state.stall.Begin(now);
	}
	AfterBegin(state);
	return id;
}

void AwaitCompile(uint64_t id) {
	if (Automatic()) {
		auto&           state = GetState();
		std::lock_guard lock(state.mutex);
		state.automatic.Await(id, Common::SteadyNs());
		AfterBegin(state);
	}
}

void EndCompile(uint64_t id) {
	if (!Enabled()) {
		return;
	}
	auto&           state = GetState();
	std::lock_guard lock(state.mutex);
	const auto      now = Common::SteadyNs();
	if (Automatic()) {
		state.automatic.End(id, now);
		const auto compile = std::ranges::find(state.running, id, &State::Running::id);
		if (compile != state.running.end()) {
			if (!compile->paused) {
				state.counts.unpaused++;
				state.counts.unpaused_ns += now - compile->begin;
			}
			state.running.erase(compile);
		}
	} else {
		state.stall.End(now);
	}
	state.changed.notify_one();
}

Counts TakeCounts() {
	auto&           state = GetState();
	std::lock_guard lock(state.mutex);
	return std::exchange(state.counts, {});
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

uint64_t PausedInAllNs() {
	return g_ns_clock.offset.load(std::memory_order_acquire) + PausedForNs();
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
