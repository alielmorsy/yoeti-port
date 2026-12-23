#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_HOSTSTORES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_HOSTSTORES_H_

#include "common/common.h"
#include "graphics/host_gpu/rangeSet.h"

#include <algorithm>
#include <atomic>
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

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_HOSTSTORES_H_
