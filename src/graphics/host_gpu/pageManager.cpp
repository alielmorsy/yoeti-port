#include "graphics/host_gpu/pageManager.h"

#include "common/alignment.h"
#include "common/threads.h"
#include "common/virtualMemory.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <xmmintrin.h>
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace Libs::Graphics {
namespace {

constexpr uint64_t PAGE_SIZE    = TRACKER_PAGE_SIZE;
constexpr uint64_t REGION_SIZE  = TRACKER_REGION_SIZE;
constexpr uint64_t ADDRESS_SIZE = TRACKER_ADDRESS_SIZE;
constexpr uint64_t REGION_COUNT = ADDRESS_SIZE / REGION_SIZE;

constexpr uint64_t REGION_PAGES = REGION_SIZE / PAGE_SIZE;

[[noreturn]] void Fatal(const char* format, ...) {
	std::fputs("PageManager fatal: ", stderr);
	va_list args;
	va_start(args, format);
	std::vfprintf(stderr, format, args);
	va_end(args);
	std::fputc('\n', stderr);
	std::fflush(stderr);
	std::_Exit(322);
}

class SpinGuard final {
public:
	explicit SpinGuard(std::atomic_flag& lock): m_lock(lock) {
		while (m_lock.test_and_set(std::memory_order_acquire)) {
#if defined(__x86_64__) || defined(_M_X64)
			_mm_pause();
#elif defined(_M_ARM64)
			__yield();
#elif defined(__aarch64__)
			asm volatile("yield");
#endif
		}
	}
	~SpinGuard() { m_lock.clear(std::memory_order_release); }
	KYTY_CLASS_NO_COPY(SpinGuard);

private:
	std::atomic_flag& m_lock;
};

void Pause() {
#if defined(__x86_64__) || defined(_M_X64)
	_mm_pause();
#else
	std::this_thread::yield();
#endif
}

int LateCloseMode() {
	static const int mode = [] {
		const char* value = std::getenv("KYTY_LATE_CLOSES");
		return value == nullptr ? 1 : std::atoi(value);
	}();
	return mode;
}

// KYTY_CLOSE_UNLOCKED=0: whoever asks for a late close waits while others of the region are made.
const bool g_close_unlocked = [] {
	const char* value = std::getenv("KYTY_CLOSE_UNLOCKED");
	return value == nullptr || value[0] != '0';
}();

// The manager whose pages the calling thread closes late.
thread_local const PageManager* t_closes_late = nullptr;

void ValidateRange(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		Fatal("invalid range vaddr=0x%016" PRIx64 ", size=0x%016" PRIx64, vaddr, size);
	}
}

} // namespace

struct PageManager::Impl {
	struct PageState {
		uint8_t write_watchers  = 0;
		uint8_t access_watchers = 0;

		[[nodiscard]] Common::VirtualMemory::Mode Perms() const noexcept {
			if (access_watchers != 0) {
				return Common::VirtualMemory::Mode::NoAccess;
			}
			if (write_watchers != 0) {
				return Common::VirtualMemory::Mode::Read;
			}
			return Common::VirtualMemory::Mode::ReadWrite;
		}

		template <int delta, bool is_read>
		uint32_t AddDelta(uint64_t address) {
			static_assert(delta >= -1 && delta <= 1);
			if constexpr (is_read) {
				if constexpr (delta == 1) {
					if (access_watchers == UINT8_MAX) {
						Fatal("read-watcher overflow at 0x%016" PRIx64, address);
					}
					return ++access_watchers;
				} else if constexpr (delta == -1) {
					if (access_watchers == 0) {
						Fatal("read-watcher underflow at 0x%016" PRIx64, address);
					}
					return --access_watchers;
				} else {
					return access_watchers;
				}
			} else {
				if constexpr (delta == 1) {
					if (write_watchers == UINT8_MAX) {
						Fatal("write-watcher overflow at 0x%016" PRIx64, address);
					}
					return ++write_watchers;
				} else if constexpr (delta == -1) {
					if (write_watchers == 0) {
						Fatal("write-watcher underflow at 0x%016" PRIx64, address);
					}
					return --write_watchers;
				} else {
					return write_watchers;
				}
			}
		}
	};
	static_assert(sizeof(PageState) == TRACKER_PAGE_STATE_SIZE &&
	              offsetof(PageState, access_watchers) == TRACKER_PAGE_ACCESS_OFFSET);

	struct Region {
		std::array<PageState, REGION_PAGES>             pages;
		std::atomic_flag                                lock = ATOMIC_FLAG_INIT;
		// Held for every protection call and taken before `lock`. A late close gives `lock` back during its
		// call, so all that relies on the protections or takes watchers away holds both.
		std::atomic_flag                                protect = ATOMIC_FLAG_INIT;
		std::array<std::atomic<uint32_t>, REGION_PAGES> stamps {};
		// Pages that nobody may read, though the host still lets them. Changed with the lock held.
		RegionBits                                      late;
		bool                                            queued = false; // While `late` is not empty.
	};
	static_assert(offsetof(Region, pages) == 0);

	// Other threads may count a write meanwhile.
	static void SetOdd(std::atomic<uint32_t>& stamp, bool odd) noexcept {
		auto value = stamp.load(std::memory_order_relaxed);
		while (((value & 1u) != 0) != odd && !stamp.compare_exchange_weak(value, value + 1u)) {
		}
	}

	template <typename Fn>
	void ForEachStamp(uint64_t vaddr, uint64_t size, Fn&& fn) const noexcept {
		if (size == 0 || vaddr >= ADDRESS_SIZE || size > ADDRESS_SIZE - vaddr) [[unlikely]] {
			return;
		}
		for (auto page = vaddr / PAGE_SIZE; page <= (vaddr + size - 1u) / PAGE_SIZE; ++page) {
			if (auto* region = FindRegion(page * PAGE_SIZE); region != nullptr) [[likely]] {
				fn(region->stamps[page % REGION_PAGES]);
			}
		}
	}

	Impl() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		SYSTEM_INFO info {};
		GetSystemInfo(&info);
		if (info.dwPageSize != PAGE_SIZE) {
			Fatal("unsupported host page size 0x%08" PRIx32,
			      static_cast<uint32_t>(info.dwPageSize));
		}
#elif defined(__APPLE__)
		// Under Rosetta the host page size is 4 KB, matching TRACKER_PAGE_SIZE.
		if (static_cast<uint64_t>(getpagesize()) != PAGE_SIZE) {
			Fatal("unsupported host page size 0x%08" PRIx32, static_cast<uint32_t>(getpagesize()));
		}
#else
		const auto host_page_size = ::sysconf(_SC_PAGESIZE);
		if (host_page_size < 0 || static_cast<uint64_t>(host_page_size) != PAGE_SIZE) {
			Fatal("unsupported host page size %ld", static_cast<long>(host_page_size));
		}
#endif
		regions = std::make_unique<std::atomic<Region*>[]>(REGION_COUNT);
	}

	~Impl() {
		for (const auto& region: region_storage) {
			SpinGuard lock(region->lock);
			for (auto& page: region->pages) {
				if (page.write_watchers != 0 || page.access_watchers != 0) {
					Fatal("destroyed with live page state");
				}
			}
		}
	}

	Region* FindRegion(uint64_t vaddr) const noexcept {
		return regions[vaddr / REGION_SIZE].load(std::memory_order_acquire);
	}

	Region* GetOrCreateRegion(uint64_t vaddr) {
		const auto index = vaddr / REGION_SIZE;
		if (auto* region = regions[index].load(std::memory_order_acquire); region != nullptr) {
			return region;
		}
		std::lock_guard lock(region_mutex);
		if (auto* region = regions[index].load(std::memory_order_acquire); region != nullptr) {
			return region;
		}
		auto  region = std::make_unique<Region>();
		auto* ptr    = region.get();
		region_storage.push_back(std::move(region));
		regions[index].store(ptr, std::memory_order_release);
		return ptr;
	}

	void Protect(uint64_t vaddr, uint64_t size, Common::VirtualMemory::Mode mode) noexcept {
		if (!Libs::LibKernel::Memory::ProtectGuestHostMemory(vaddr, size, mode)) {
			Fatal("address-space protection failed at 0x%016" PRIx64 ", mode=0x%08" PRIx32, vaddr,
			      static_cast<uint32_t>(mode));
		}
	}

	template <bool track, bool is_read, bool masked>
	void UpdateRegionWatchers(Region& region, uint64_t base_addr, size_t first, size_t last,
	                          const RegionBits* mask = nullptr, bool late = false) {
		if (late && g_close_unlocked) {
			SpinGuard lock(region.lock);
			// A page open to stores is closed at once, which needs the other lock too.
			bool all_late = true;
			for (auto page = first; page < last && all_late; ++page) {
				all_late = (masked && !mask->Get(page)) ||
				           region.pages[page].Perms() != Common::VirtualMemory::Mode::ReadWrite;
			}
			if (all_late) [[likely]] {
				if (region.protect.test(std::memory_order_relaxed)) {
					late_passed.fetch_add(1, std::memory_order_relaxed);
				}
				UpdateLocked<track, is_read, masked>(region, base_addr, first, last, mask, true);
				return;
			}
		}
		SpinGuard protect(region.protect);
		SpinGuard lock(region.lock);
		UpdateLocked<track, is_read, masked>(region, base_addr, first, last, mask, late);
	}

	template <bool track, bool is_read, bool masked>
	void UpdateLocked(Region& region, uint64_t base_addr, size_t first, size_t last,
	                  const RegionBits* mask, bool late) {
		auto      perms                 = region.pages[first].Perms();
		uint64_t  range_begin           = 0;
		uint64_t  range_bytes           = 0;
		uint64_t  potential_range_bytes = 0;

		const auto release_pending = [&] {
			if (range_bytes != 0) {
				const auto range_end = range_begin + range_bytes / PAGE_SIZE;
				if (late && perms == Common::VirtualMemory::Mode::NoAccess) {
					region.late.SetRange(range_begin, range_end);
					AskToClose(region, base_addr);
					range_bytes           = 0;
					potential_range_bytes = 0;
					return;
				}
				if (region.queued) {
					region.late.UnsetRange(range_begin, range_end);
				}
				Protect(base_addr + range_begin * PAGE_SIZE, range_bytes, perms);
				if (perms == Common::VirtualMemory::Mode::Read) {
					// Only now does every store trap.
					for (auto page = range_begin; page < range_begin + range_bytes / PAGE_SIZE; ++page) {
						SetOdd(region.stamps[page], true);
					}
				}
				range_bytes           = 0;
				potential_range_bytes = 0;
			}
		};

		constexpr int delta = track ? 1 : -1;
		for (size_t page_index = first; page_index < last; page_index++) {
			auto&      page    = region.pages[page_index];
			const auto address = base_addr + page_index * PAGE_SIZE;
			const bool update  = !masked || mask->Get(page_index);

			const auto old_perms = page.Perms();
			const auto new_count = update ? page.AddDelta<delta, is_read>(address)
			                              : page.AddDelta<0, is_read>(address);
			const auto new_perms = page.Perms();
			if (old_perms == Common::VirtualMemory::Mode::Read && new_perms != old_perms) {
				// Before the first store can get through.
				SetOdd(region.stamps[page_index], false);
			}

			if (new_perms != perms) [[unlikely]] {
				release_pending();
				perms = new_perms;
			} else if (range_bytes != 0) {
				potential_range_bytes += PAGE_SIZE;
			}

			if (!update) {
				continue;
			}

			const bool watcher_edge = (track && new_count == 1) || (!track && new_count == 0);
			// Whoever closes a page at once relies on it, also if its watcher is not the first.
			const bool overdue = track && is_read && !late && region.queued && region.late.Get(page_index);
			if ((watcher_edge && old_perms != new_perms) || overdue) {
				// Stores must trap as soon as the state says so. They do already on a watched page.
				late = late && old_perms != Common::VirtualMemory::Mode::ReadWrite;
				if (range_bytes == 0) {
					range_begin           = page_index;
					potential_range_bytes = PAGE_SIZE;
				}
				range_bytes = potential_range_bytes;
			}
		}

		release_pending();
	}

	// ---- Late closes. Lock order: a region's lock, then late_mutex.

	struct LateRegion {
		Region*  region;
		uint64_t base_addr;
		uint64_t number; // From 1, in the order of the queue.
	};

	static constexpr uint32_t WakeAfter = 8; // Closes. Fewer are left to FinishCloses.
	static constexpr size_t   MaxGap    = 16; // Closed pages between two late ranges.
	static constexpr auto     SpinTime  = std::chrono::microseconds(150);

	// With the region's lock held.
	void AskToClose(Region& region, uint64_t base_addr) {
		late_asked.fetch_add(1, std::memory_order_relaxed);
		if (!region.queued) {
			region.queued = true;
			std::lock_guard lock(late_mutex);
			const auto      number = late_added.load(std::memory_order_relaxed) + 1u;
			late_queue.push_back({&region, base_addr, number});
			late_added.store(number, std::memory_order_release);
		}
		if (late_unseen.fetch_add(1, std::memory_order_relaxed) + 1u == WakeAfter) {
			late_unseen.store(0, std::memory_order_relaxed);
			late_wake.fetch_add(1);
			if (late_sleeping.load()) {
				late_wake.notify_one();
			}
		}
	}

	// Closes everything late of the region, giving its locks back in between.
	void CloseRegion(const LateRegion& entry, bool own_thread) {
		auto& region = *entry.region;
		for (;;) {
			SpinGuard protect(region.protect);
			size_t    first = 0;
			size_t    last  = 0;
			{
				SpinGuard lock(region.lock);
				std::tie(first, last) = region.late.FirstRange();
				if (first == last) {
					region.queued = false;
					return;
				}
				for (;;) {
					const auto next = region.late.FirstRangeFrom(last);
					if (next.first == next.second || next.first - last > MaxGap ||
					    !std::all_of(region.pages.begin() + static_cast<ptrdiff_t>(last),
					                 region.pages.begin() + static_cast<ptrdiff_t>(next.first),
					                 [](const PageState& page) { return page.access_watchers != 0; })) {
						break;
					}
					last = next.second;
				}
			}
			// Every page of the range has a read watcher, which nobody can take away now. More late closes
			// may be asked for meanwhile, of other pages. Until the call is made these count as late.
			while (late_hold_call.load(std::memory_order_relaxed)) [[unlikely]] {
				late_held.store(true);
				Pause();
			}
			const auto address = entry.base_addr + first * PAGE_SIZE;
			Protect(address, (last - first) * PAGE_SIZE, Common::VirtualMemory::Mode::NoAccess);
			{
				SpinGuard lock(region.lock);
				region.late.UnsetRange(first, last);
			}
			late_made.fetch_add(1, std::memory_order_relaxed);
			late_made_by_thread.fetch_add(own_thread ? 1u : 0u, std::memory_order_relaxed);
			if (LateCloseMode() == 2) [[unlikely]] {
				CheckClosed(region, address, first, last);
			}
		}
	}

	void CheckClosed(const Region& region, uint64_t address, size_t first, size_t last) {
		bool wrong = std::any_of(region.pages.begin() + static_cast<ptrdiff_t>(first),
		                         region.pages.begin() + static_cast<ptrdiff_t>(last),
		                         [](const PageState& page) { return page.access_watchers == 0; });
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		MEMORY_BASIC_INFORMATION info {};
		wrong |= VirtualQuery(reinterpret_cast<const void*>(address), &info, sizeof(info)) != 0 &&
		         info.State == MEM_COMMIT && info.Protect != PAGE_NOACCESS;
#endif
		if (wrong) {
			NoteWrong("a page was closed that should be open, or stayed open", address);
		}
	}

	void NoteWrong(const char* what, uint64_t address) {
		if (late_wrong.fetch_add(1, std::memory_order_relaxed) < 8) {
			std::fprintf(stderr, "LATE_CLOSES WRONG: %s, 0x%016" PRIx64 "\n", what, address);
		}
	}

	// Closes the queued regions with a number up to `upto`, whoever would be next to.
	void CloseQueued(uint64_t upto, bool own_thread) {
		for (;;) {
			LateRegion             entry {};
			std::atomic<uint64_t>* active = nullptr;
			{
				std::lock_guard lock(late_mutex);
				if (late_queue.empty() || late_queue.front().number > upto) {
					return;
				}
				const auto slot = std::find_if(late_active.begin(), late_active.end(),
				                               [](const auto& number) { return number.load() == 0; });
				if (slot != late_active.end()) {
					entry = late_queue.front();
					late_queue.pop_front();
					active = &*slot;
					active->store(entry.number);
				}
			}
			if (active == nullptr) {
				Pause(); // As many threads as slots are at it.
				continue;
			}
			CloseRegion(entry, own_thread);
			active->store(0, std::memory_order_release);
		}
	}

	void FinishCloses(uint64_t closes) {
		closes = std::min(closes, late_added.load(std::memory_order_acquire));
		if (closes <= late_finished.load(std::memory_order_acquire)) [[likely]] {
			return;
		}
		CloseQueued(closes, false);
		bool waited = false;
		for (const auto& active: late_active) {
			for (auto number = active.load(std::memory_order_acquire); number != 0 && number <= closes;
			     number      = active.load(std::memory_order_acquire)) {
				waited = true;
				Pause();
			}
		}
		late_waits.fetch_add(waited ? 1u : 0u, std::memory_order_relaxed);
		auto finished = late_finished.load(std::memory_order_relaxed);
		while (finished < closes && !late_finished.compare_exchange_weak(finished, closes)) {
		}
	}

	void CloseLate(const std::stop_token& stop) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		// It holds locks that the GPU thread needs.
		(void)Common::Thread::SetCurrentPriorityHighest();
#endif
		using Clock = std::chrono::steady_clock;
		auto seen   = late_wake.load();
		auto since  = Clock::now();
		while (!stop.stop_requested()) {
			if (const auto wake = late_wake.load(); wake != seen) {
				seen = wake;
				if (!late_hold.load(std::memory_order_relaxed)) [[likely]] {
					CloseQueued(late_added.load(std::memory_order_acquire), true);
				}
				since = Clock::now();
			} else if (Clock::now() - since < SpinTime) {
				for (int i = 0; i < 16; ++i) Pause();
			} else {
				late_sleeping.store(true);
				if (late_wake.load() == seen && !stop.stop_requested()) {
					late_wake.wait(seen);
				}
				late_sleeping.store(false);
				since = Clock::now();
			}
		}
	}

	template <bool track, bool is_read>
	void UpdatePageWatchers(uint64_t vaddr, uint64_t size, bool late = false) {
		ValidateRange(vaddr, size);
		const auto begin = Common::AlignDown(vaddr, PAGE_SIZE);
		const auto end   = Common::AlignUp(vaddr + size, PAGE_SIZE);
		for (auto chunk_begin = begin; chunk_begin < end;) {
			const auto chunk_end = std::min(end, Common::AlignUp(chunk_begin + 1, REGION_SIZE));
			const auto region_base = Common::AlignDown(chunk_begin, REGION_SIZE);
			auto*      region = track ? GetOrCreateRegion(chunk_begin) : FindRegion(chunk_begin);
			if (region == nullptr) {
				Fatal("untracking unknown page 0x%016" PRIx64, chunk_begin);
			}
			const auto first = static_cast<size_t>((chunk_begin - region_base) / PAGE_SIZE);
			const auto last  = static_cast<size_t>((chunk_end - region_base) / PAGE_SIZE);
			UpdateRegionWatchers<track, is_read, false>(*region, region_base, first, last, nullptr,
			                                            late);
			chunk_begin = chunk_end;
		}
	}

	std::unique_ptr<std::atomic<Region*>[]> regions;
	std::vector<std::unique_ptr<Region>>    region_storage;
	std::mutex                              region_mutex;

	std::mutex                              late_mutex;
	std::deque<LateRegion>                  late_queue;
	std::array<std::atomic<uint64_t>, 8>    late_active {}; // What is being closed, by number.
	alignas(64) std::atomic<uint64_t>       late_added {0};
	std::atomic<uint64_t>                   late_finished {0}; // All up to it are closed.
	std::atomic<uint32_t>                   late_unseen {0};   // Closes since the last wake.
	alignas(64) std::atomic<uint32_t>       late_wake {0};
	std::atomic<bool>                       late_sleeping {false};
	std::atomic<bool>                       late_hold {false};
	std::atomic<bool>                       late_hold_call {false}, late_held {false}; // Tests.
	std::atomic<uint64_t> late_asked {0}, late_made {0}, late_made_by_thread {0}, late_waits {0},
	    late_wrong {0}, late_passed {0};
	std::jthread                            late_thread;
};

static_assert(std::atomic<void*>::is_always_lock_free &&
              sizeof(std::atomic<void*>) == sizeof(void*));

PageManager::PageManager(): m_impl(std::make_unique<Impl>()) {}

PageManager::~PageManager() {
	if (m_impl->late_thread.joinable()) {
		m_impl->FinishCloses(UINT64_MAX);
		m_impl->late_thread.request_stop();
		m_impl->late_wake.fetch_add(1);
		m_impl->late_wake.notify_all();
		m_impl->late_thread.join();
	}
}

void PageManager::StartLateCloses() {
	if (LateCloseMode() != 0 && !m_impl->late_thread.joinable()) {
		m_impl->late_thread =
		    std::jthread([impl = m_impl.get()](const std::stop_token& stop) { impl->CloseLate(stop); });
	}
}

void PageManager::CloseLateHere(bool late) const noexcept {
	t_closes_late = late && m_impl->late_thread.joinable() ? this : nullptr;
}

uint64_t PageManager::Closes() const noexcept {
	return m_impl->late_added.load(std::memory_order_acquire);
}

void PageManager::FinishCloses(uint64_t closes) noexcept {
	m_impl->FinishCloses(closes);
}

bool PageManager::AwaitsClose(uint64_t vaddr, uint64_t size) const noexcept {
	if (m_impl->late_added.load(std::memory_order_acquire) ==
	    m_impl->late_finished.load(std::memory_order_acquire)) [[likely]] {
		return false;
	}
	if (size == 0 || vaddr >= ADDRESS_SIZE || size > ADDRESS_SIZE - vaddr) [[unlikely]] {
		return false;
	}
	for (auto page = vaddr / PAGE_SIZE; page <= (vaddr + size - 1u) / PAGE_SIZE; ++page) {
		const auto* region = m_impl->FindRegion(page * PAGE_SIZE);
		if (region != nullptr && region->late.Get(page % REGION_PAGES)) {
			return true;
		}
	}
	return false;
}

void PageManager::NoteSignal() noexcept {
	if (LateCloseMode() == 2 && t_closes_late == this &&
	    m_impl->late_added.load(std::memory_order_acquire) !=
	        m_impl->late_finished.load(std::memory_order_acquire)) [[unlikely]] {
		m_impl->NoteWrong("the guest gets a signal before pages are closed", 0);
	}
}

PageManager::LateCloseCounts PageManager::TakeLateCloseCounts() noexcept {
	return {.asked          = m_impl->late_asked.exchange(0, std::memory_order_relaxed),
	        .made           = m_impl->late_made.exchange(0, std::memory_order_relaxed),
	        .made_by_thread = m_impl->late_made_by_thread.exchange(0, std::memory_order_relaxed),
	        .waits          = m_impl->late_waits.exchange(0, std::memory_order_relaxed),
	        .wrong          = m_impl->late_wrong.load(std::memory_order_relaxed),
	        .passed         = m_impl->late_passed.exchange(0, std::memory_order_relaxed)};
}

void PageManager::PrintLateCloses(std::FILE* out, uint64_t frames) {
	const auto counts = TakeLateCloseCounts();
	const auto n      = static_cast<double>(std::max<uint64_t>(frames, 1));
	std::fprintf(out,
	             "  LATE_CLOSES per frame: %.1f asked for, %.1f calls made, %.1f of them on their own "
	             "thread | waited for it %.1f times | asked during a call %.1f times | wrong %llu\n",
	             static_cast<double>(counts.asked) / n, static_cast<double>(counts.made) / n,
	             static_cast<double>(counts.made_by_thread) / n, static_cast<double>(counts.waits) / n,
	             static_cast<double>(counts.passed) / n,
	             static_cast<unsigned long long>(counts.wrong));
}

void PageManager::HoldLateCloses(bool hold) noexcept {
	m_impl->late_hold.store(hold);
}

void PageManager::HoldCloseCall(bool hold) noexcept {
	m_impl->late_held.store(false);
	m_impl->late_hold_call.store(hold);
}

void PageManager::AwaitHeldCall() const noexcept {
	while (!m_impl->late_held.load()) Pause();
}

const void* PageManager::Watchers() const noexcept {
	return m_impl->regions.get();
}

uint8_t PageManager::MaxWriteWatchers(uint64_t vaddr, uint64_t size) const noexcept {
	if (size == 0 || vaddr >= ADDRESS_SIZE || size > ADDRESS_SIZE - vaddr) [[unlikely]] {
		return 0;
	}
	uint8_t max_count = 0;
	for (auto page = vaddr / PAGE_SIZE; page <= (vaddr + size - 1u) / PAGE_SIZE; ++page) {
		const auto* region = m_impl->FindRegion(page * PAGE_SIZE);
		if (region == nullptr) {
			continue;
		}
		const uint8_t count = region->pages[page % REGION_PAGES].write_watchers;
		if (count > max_count) {
			max_count = count;
			if (max_count >= 2) {
				return max_count;
			}
		}
	}
	return max_count;
}

uint32_t PageManager::Stamp(uint64_t vaddr) const noexcept {
	if (vaddr >= ADDRESS_SIZE) [[unlikely]] {
		return 0;
	}
	const auto* region = m_impl->FindRegion(vaddr);
	if (region == nullptr) [[unlikely]] {
		return 0;
	}
	return region->stamps[vaddr / PAGE_SIZE % REGION_PAGES].load(std::memory_order_acquire);
}

void PageManager::NoteWrite(uint64_t vaddr, uint64_t size) const noexcept {
	m_impl->ForEachStamp(vaddr, size, [](std::atomic<uint32_t>& stamp) { stamp.fetch_add(2u); });
}

void PageManager::ForgetStamps(uint64_t vaddr, uint64_t size) const noexcept {
	m_impl->ForEachStamp(vaddr, size, [](std::atomic<uint32_t>& stamp) { Impl::SetOdd(stamp, false); });
}

template <bool track, bool is_read>
void PageManager::UpdatePageWatchers(uint64_t vaddr, uint64_t size) {
	m_impl->UpdatePageWatchers<track, is_read>(vaddr, size);
}

template void PageManager::UpdatePageWatchers<true, true>(uint64_t, uint64_t);
template void PageManager::UpdatePageWatchers<true, false>(uint64_t, uint64_t);
template void PageManager::UpdatePageWatchers<false, true>(uint64_t, uint64_t);
template void PageManager::UpdatePageWatchers<false, false>(uint64_t, uint64_t);

template <bool track, bool is_read>
void PageManager::UpdatePageWatchersForRegion(uint64_t base_addr, RegionBits& mask) {
	const auto start_range = mask.FirstRange();
	const auto end_range   = mask.LastRange();
	const auto first       = start_range.first;
	const auto last        = end_range.second;
	const bool late        = track && is_read && t_closes_late == this;
	if (start_range.second == end_range.second) {
		m_impl->UpdatePageWatchers<track, is_read>(base_addr + first * PAGE_SIZE,
		                                           (last - first) * PAGE_SIZE, late);
		return;
	}

	auto* region = track ? m_impl->GetOrCreateRegion(base_addr) : m_impl->FindRegion(base_addr);
	if (region == nullptr) {
		Fatal("untracking unknown region 0x%016" PRIx64, base_addr);
	}
	m_impl->UpdateRegionWatchers<track, is_read, true>(*region, base_addr, first, last, &mask, late);
}

template void PageManager::UpdatePageWatchersForRegion<true, true>(uint64_t, RegionBits&);
template void PageManager::UpdatePageWatchersForRegion<true, false>(uint64_t, RegionBits&);
template void PageManager::UpdatePageWatchersForRegion<false, true>(uint64_t, RegionBits&);
template void PageManager::UpdatePageWatchersForRegion<false, false>(uint64_t, RegionBits&);

} // namespace Libs::Graphics
