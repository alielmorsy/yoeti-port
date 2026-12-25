#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_HOTPAGES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_HOTPAGES_H_

#include "graphics/host_gpu/regionDefinitions.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace Libs::Graphics {

// Tracker pages host threads keep waiting for. Once the GPU work that writes such a page is
// submitted, its bytes are copied ahead of the next read. GPU thread only.
// The rule follows EagerReadbackPages by Jetsku, KytyPS5 a66ef633 and a3458ee7 (GPL-2.0).
class HotPages final {
public:
	static constexpr size_t   MaxPages       = 2048;
	static constexpr uint64_t IdleFrames     = 256; // Copied pages do not fault, so reads go unseen.
	static constexpr uint32_t CopiesPerFrame = 4;

	// A host thread waits for the page. It is hot from the second frame this happens in.
	void NoteWait(uint64_t page, uint64_t frame) {
		auto at = LowerBound(m_addresses, page);
		if (at == m_addresses.size() || m_addresses[at] != page) {
			if (m_pages.size() >= MaxPages) {
				// Evict the oldest entry (preferring non-hot on ties) to make room.
				size_t evict = 0;
				for (size_t i = 1; i < m_pages.size(); ++i) {
					if (m_pages[i].last_wait < m_pages[evict].last_wait ||
					    (m_pages[i].last_wait == m_pages[evict].last_wait && m_pages[evict].hot &&
					     !m_pages[i].hot)) {
						evict = i;
					}
				}
				if (m_pages[evict].written) {
					std::erase(m_written, m_addresses[evict]);
				}
				m_addresses.erase(m_addresses.begin() + static_cast<ptrdiff_t>(evict));
				m_pages.erase(m_pages.begin() + static_cast<ptrdiff_t>(evict));
				if (evict < at) {
					--at;
				}
			}
			m_addresses.insert(m_addresses.begin() + static_cast<ptrdiff_t>(at), page);
			m_pages.insert(m_pages.begin() + static_cast<ptrdiff_t>(at), Page {.last_wait = frame});
			return;
		}
		m_pages[at].hot |= m_pages[at].last_wait != frame;
		m_pages[at].last_wait = frame;
	}

	// Commands recorded for `tick` write the range.
	void NoteWrite(uint64_t address, uint64_t size, uint64_t tick) {
		for (auto at = LowerBound(m_addresses, address & ~(TRACKER_PAGE_SIZE - 1));
		     at < m_addresses.size() && m_addresses[at] < address + size; ++at) {
			auto& page = m_pages[at];
			if (!page.hot) {
				continue;
			}
			page.tick = tick;
			if (!page.written) {
				page.written     = true;
				const auto place = LowerBound(m_written, m_addresses[at]);
				m_written.insert(m_written.begin() + static_cast<ptrdiff_t>(place), m_addresses[at]);
			}
		}
	}

	[[nodiscard]] bool   AnyWritten() const noexcept { return !m_written.empty(); }
	[[nodiscard]] size_t Size() const noexcept { return m_pages.size(); }

	// Calls copy(page, tick) for the pages whose latest writes were submitted, in address order,
	// until it returns false. That page and the rest stay for the next call.
	template <typename Copy>
	void ForEachSubmitted(uint64_t current_tick, uint64_t frame, Copy&& copy) {
		bool stopped = false;
		std::erase_if(m_written, [&](uint64_t address) {
			if (stopped) {
				return false;
			}
			auto& page = m_pages[LowerBound(m_addresses, address)];
			if (page.tick >= current_tick) {
				return false;
			}
			if (page.copy_frame != frame) {
				page.copy_frame = frame;
				page.copies     = 0;
			}
			if (page.copies < CopiesPerFrame) {
				if (!copy(address, page.tick)) {
					stopped = true;
					return false;
				}
				page.copies++;
			}
			page.written = false;
			return true;
		});
	}

	void Forget(uint64_t frame) {
		size_t kept = 0;
		for (size_t at = 0; at < m_pages.size(); ++at) {
			if (frame - m_pages[at].last_wait > IdleFrames) {
				std::erase(m_written, m_addresses[at]);
				continue;
			}
			m_addresses[kept] = m_addresses[at];
			m_pages[kept++]   = m_pages[at];
		}
		m_addresses.resize(kept);
		m_pages.resize(kept);
	}

private:
	struct Page {
		uint64_t last_wait  = 0;
		uint64_t copy_frame = 0;
		uint64_t tick       = 0; // Of the latest write.
		uint32_t copies     = 0; // In copy_frame.
		bool     hot        = false;
		bool     written    = false; // Listed in m_written.
	};

	// The index of the first address at or after the given one.
	static size_t LowerBound(const std::vector<uint64_t>& addresses, uint64_t address) {
		return static_cast<size_t>(std::ranges::lower_bound(addresses, address) - addresses.begin());
	}

	// Every GPU write looks its pages up, so their addresses lie close together, in order.
	std::vector<uint64_t> m_addresses;
	std::vector<Page>     m_pages;   // One per address.
	std::vector<uint64_t> m_written; // Hot pages with writes not yet copied, in order.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_HOTPAGES_H_
