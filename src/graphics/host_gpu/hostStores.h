#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_HOSTSTORES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_HOSTSTORES_H_

#include "common/common.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <utility>

namespace Libs::Graphics {

// Bytes host threads stored in guest memory on pages that still wait for GPU-written bytes. The
// GPU thread copies them into the cached buffers between packets, in the order of its commands.
// Until then they are newer than any download of the same bytes.
class HostStores final {
public:
	HostStores() = default;
	KYTY_CLASS_NO_COPY(HostStores);

	// `write` stores the bytes and returns whether it could.
	template <typename Write>
	[[nodiscard]] bool Store(uint64_t vaddr, uint64_t size, Write&& write) {
		std::lock_guard lock(m_mutex);
		if (!write()) {
			return false;
		}
		m_ranges.Add(vaddr, size);
		m_pending.store(true, std::memory_order_release);
		return true;
	}

	// Calls write(begin, end) for the parts of a download that no store replaced.
	template <typename Write>
	void Publish(uint64_t vaddr, uint64_t size, Write&& write) {
		std::lock_guard lock(m_mutex);
		auto            begin = vaddr;
		m_ranges.ForEachInRange(vaddr, size, [&](uint64_t first, uint64_t last) {
			if (begin < first) {
				write(begin, first);
			}
			begin = last;
		});
		if (begin < vaddr + size) {
			write(begin, vaddr + size);
		}
	}

	[[nodiscard]] bool Pending() const noexcept {
		return m_pending.load(std::memory_order_acquire);
	}

	[[nodiscard]] RangeSet Take() {
		std::lock_guard lock(m_mutex);
		m_pending.store(false, std::memory_order_relaxed);
		return std::exchange(m_ranges, {});
	}

	void Drop(uint64_t vaddr, uint64_t size) {
		std::lock_guard lock(m_mutex);
		m_ranges.Subtract(vaddr, size);
	}

private:
	std::mutex        m_mutex;
	RangeSet          m_ranges;
	std::atomic<bool> m_pending {false};
};

// The latest submission that writes a block of guest memory, for host threads, which cannot read
// the GPU thread's write log. Blocks that share an entry share the later tick, and a write shows up
// only at the next packet, so the answer may only decide how a store is made, not what it stores.
class GpuWriteTicks final {
public:
	// Between packets, with ascending ticks.
	void Note(uint64_t vaddr, uint64_t size, uint64_t tick) noexcept {
		const auto first = vaddr / BlockSize;
		const auto last  = std::min((vaddr + size - 1) / BlockSize, first + Blocks - 1);
		for (auto block = first; block <= last; ++block) {
			m_ticks[block % Blocks].store(tick, std::memory_order_relaxed);
		}
	}

	[[nodiscard]] uint64_t Latest(uint64_t vaddr) const noexcept {
		return m_ticks[vaddr / BlockSize % Blocks].load(std::memory_order_relaxed);
	}

private:
	static constexpr uint64_t BlockSize = 64 * 1024;
	static constexpr uint64_t Blocks    = 4096;

	std::array<std::atomic<uint64_t>, Blocks> m_ticks {};
};

// Whether a store beside GPU-written bytes is made in place. Each one faults, so many of them cost
// as much as a readback, which opens the page and its neighbours. An instruction that ran into the
// limit, as a copy loop does, takes the readback at once for a while. A readback of bytes the GPU
// still writes waits for the GPU though, so up to the same number of stores goes on in place then.
class StoreLimit final {
public:
	using Clock = std::chrono::steady_clock;
	static constexpr std::chrono::milliseconds Window {16};
	static constexpr std::chrono::seconds      Rest {2};

	enum class Way : uint8_t {
		InPlace,
		KeptInPlace,  // Over the limit, but the GPU still writes there.
		ReadFinished, // Over the limit, and the readback need not wait for the GPU.
		Wait          // Over both limits.
	};
	struct Thread {
		Clock::time_point start;
		uint32_t          stores = 0;
		uint32_t          kept   = 0;
	};

	explicit StoreLimit(uint32_t max_stores = 512) noexcept: m_max_stores(max_stores) {}

	// `finished` tells whether the GPU is done with its writes around the store.
	template <typename Finished>
	[[nodiscard]] Way Choose(Thread& thread, uint64_t pc, Clock::time_point now,
	                         Finished&& finished) {
		// The site table is only a hint, so its races do no harm.
		auto& site = m_sites[(pc ^ (pc >> 8u)) % m_sites.size()];
		if (now - thread.start > Window) {
			thread = {.start = now};
		}
		const bool resting = site.pc.load(std::memory_order_relaxed) == pc &&
		                     now < site.until.load(std::memory_order_relaxed);
		if (!resting && thread.stores < m_max_stores) {
			thread.stores++;
			return Way::InPlace;
		}
		const bool done = finished();
		if (!done && thread.kept < m_max_stores) {
			thread.kept++;
			return Way::KeptInPlace;
		}
		if (!resting) {
			site.pc.store(pc, std::memory_order_relaxed);
			site.until.store(now + Rest, std::memory_order_relaxed);
		}
		thread.stores = 0;
		return done ? Way::ReadFinished : Way::Wait;
	}

private:
	struct Site {
		std::atomic<uint64_t>          pc {0};
		std::atomic<Clock::time_point> until {};
	};

	std::array<Site, 256> m_sites;
	const uint32_t        m_max_stores;
};

// Finds stores that never get through. While draws follow each other closely, each uploads the pages
// written since the last and closes them. A thread that opens such a page can find it closed again
// before its store runs, hundreds of times in a row. Its stores are better made past the protection.
class RepeatedFaults final {
public:
	using Clock = std::chrono::steady_clock;
	static constexpr std::chrono::microseconds Repeat {200}; // Two faults of one store.
	static constexpr std::chrono::milliseconds Hold {1};
	static constexpr uint32_t                  MaxStores = 64; // Each faults, so then it opens.

	struct Thread {
		uint64_t          pc    = 0;
		uint64_t          vaddr = 0;
		Clock::time_point last;
		uint64_t          page = UINT64_MAX;
		Clock::time_point since;
		uint32_t          left = 0;
	};

	// A write fault on a page without GPU-written bytes: whether to leave the page closed and make
	// the store past its protection.
	[[nodiscard]] static bool StorePast(Thread& thread, uint64_t pc, uint64_t vaddr,
	                                    Clock::time_point now) noexcept {
		const auto page = vaddr / TRACKER_PAGE_SIZE;
		if (thread.left != 0 && thread.page == page && now - thread.since <= Hold) {
			thread.left--;
			return true;
		}
		const bool repeated = thread.pc == pc && thread.vaddr == vaddr && now - thread.last <= Repeat;
		thread.pc           = pc;
		thread.vaddr        = vaddr;
		thread.last         = now;
		if (repeated) {
			thread.page  = page;
			thread.since = now;
			thread.left  = MaxStores - 1;
		}
		return repeated;
	}
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_HOSTSTORES_H_
