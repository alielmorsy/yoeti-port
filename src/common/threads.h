#ifndef KYTY_COMMON_THREADS_H_
#define KYTY_COMMON_THREADS_H_

#include "common/common.h"

#include <string>

#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
#include <condition_variable>
#include <mutex>
#endif

namespace Common {

// Call on the main thread before starting other threads.
void InitializeThreads();

namespace Thread {

void SleepMicro(uint32_t micros);
void SleepNano(uint64_t nanos);
bool IsMainThread();
// Unique per thread; never reused by another thread.
int GetThreadIdUnique();
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
// Windows only. Sets the calling thread to THREAD_PRIORITY_HIGHEST so busy guest threads do not
// take its core. Returns false when the host refuses.
bool SetCurrentPriorityHighest();
#endif
// For work the emulator can do without: guest threads get the core first. Does nothing elsewhere
// than on Windows.
void SetCurrentPriorityBelowNormal();
// Back from either. Does nothing elsewhere than on Windows.
void SetCurrentPriorityNormal();
// Keeps short waits short for this process, also while no display shows its window, and the PC and
// its display awake as long as the calling thread lives. KYTY_TIMER_REQUEST=0 leaves both to Windows.
// Does nothing elsewhere. Returns what was done, for the log.
std::string KeepProcessAwake();
// Gives the calling thread the host's top-ranked physical core, which other emulator threads
// leave. Returns the lowest logical processor it reserves, or -1 when no core is reserved.
int ReserveCoreForCurrentThread();
#ifdef __linux__
// Gives the calling thread the affinity the process started with, which exec keeps.
void RestoreProcessAffinity();
#endif

} // namespace Thread

// Recursive.
class Mutex {
public:
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	Mutex();
	~Mutex();

	void Lock();
	void Unlock();

	KYTY_CLASS_NO_COPY(Mutex);

private:
	// A CRITICAL_SECTION.
	alignas(8) unsigned char m_cs[40];
#else
	void Lock() { m_mutex.lock(); }
	void Unlock() { m_mutex.unlock(); }

private:
	std::recursive_mutex m_mutex;
#endif

	friend class CondVar;
};

class CondVar {
public:
	CondVar() = default;

	void Wait(Mutex* mutex);
	bool WaitFor(Mutex* mutex, uint32_t micros);
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	void Signal();
	void SignalAll();
#else
	void Signal() { m_cv.notify_one(); }
	void SignalAll() { m_cv.notify_all(); }
#endif

	KYTY_CLASS_NO_COPY(CondVar);

private:
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// A CONDITION_VARIABLE, whose initial state is zero.
	void* m_cv = nullptr;
#else
	std::condition_variable_any m_cv;
#endif
};

class LockGuard {
public:
	using mutex_type = Mutex;

	// NOLINTNEXTLINE(google-runtime-references)
	explicit LockGuard(mutex_type& m): m_mutex(m) { m_mutex.Lock(); }

	~LockGuard() { m_mutex.Unlock(); }

	KYTY_CLASS_NO_COPY(LockGuard);

private:
	mutex_type& m_mutex;
};

} // namespace Common

#endif /* KYTY_COMMON_THREADS_H_ */
