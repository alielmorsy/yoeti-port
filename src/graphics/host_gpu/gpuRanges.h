#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_GPURANGES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_GPURANGES_H_

#include "common/alignment.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <utility>

namespace Libs::Graphics {

// The bytes the GPU wrote that guest memory lacks. Uses composition so callers cannot bypass
// m_mutex via a RangeSet&. Only the GPU thread mutates and calls Ranges()/ForEach*; guest threads
// use Load().
class GpuRanges final {
public:
	void Add(uint64_t vaddr, uint64_t size) {
		std::lock_guard lock(m_mutex);
		m_ranges.Add(vaddr, size);
	}

	void Subtract(uint64_t vaddr, uint64_t size) {
		std::lock_guard lock(m_mutex);
		m_ranges.Subtract(vaddr, size);
	}

	[[nodiscard]] bool Empty() const noexcept { return m_ranges.Empty(); }

	[[nodiscard]] bool Intersects(uint64_t vaddr, uint64_t size) const {
		return m_ranges.Intersects(vaddr, size);
	}

	[[nodiscard]] bool Contains(uint64_t vaddr, uint64_t size) const {
		return m_ranges.Contains(vaddr, size);
	}

	template <typename Func>
	void ForEach(Func&& func) const {
		m_ranges.ForEach(std::forward<Func>(func));
	}

	template <typename Func>
	void ForEachInRange(uint64_t vaddr, uint64_t size, Func&& func) const {
		m_ranges.ForEachInRange(vaddr, size, std::forward<Func>(func));
	}

	// GPU thread only: underlying set for tracker validation checks.
	[[nodiscard]] const RangeSet& Ranges() const noexcept { return m_ranges; }

	// Calls read(), which loads the bytes from guest memory, unless the GPU wrote one of them. A
	// write added later comes after the load. closed(page) tells whether the page is protected for
	// GPU-written bytes.
	template <typename Closed, typename Read>
	[[nodiscard]] bool Load(uint64_t vaddr, uint64_t size, Closed&& closed, Read&& read) {
		if (!GuestRange {vaddr, size}.Valid()) {
			return false;
		}
		std::lock_guard lock(m_mutex);
		if (m_ranges.Intersects(vaddr, size)) {
			return false;
		}
		for (auto page = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE); page < vaddr + size;
		     page += TRACKER_PAGE_SIZE) {
			// A download removes its bytes here before they reach guest memory, and only then opens
			// the page. Acquire pairs with the release fence emitted before unmarking the page.
			const bool is_closed = closed(page);
			std::atomic_thread_fence(std::memory_order_acquire);
			if (is_closed && !m_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
				return false;
			}
		}
		return read();
	}

private:
	RangeSet   m_ranges;
	std::mutex m_mutex;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_GPURANGES_H_
