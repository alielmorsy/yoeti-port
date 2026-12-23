#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_HOTPAGES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_HOTPAGES_H_

#include "graphics/host_gpu/regionDefinitions.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>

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
		auto it = m_pages.find(page);
		if (it == m_pages.end()) {
			if (m_pages.size() < MaxPages) {
				m_pages.emplace(page, Page {.last_wait = frame});
			}
			return;
		}
		it->second.hot |= it->second.last_wait != frame;
		it->second.last_wait = frame;
	}

	// Commands recorded for `tick` write the range.
	void NoteWrite(uint64_t address, uint64_t size, uint64_t tick) {
		for (auto it = m_pages.lower_bound(address & ~(TRACKER_PAGE_SIZE - 1));
		     it != m_pages.end() && it->first < address + size; ++it) {
			if (it->second.hot) {
				it->second.tick = tick;
				m_written.insert(it->first);
			}
		}
	}

	[[nodiscard]] bool   AnyWritten() const noexcept { return !m_written.empty(); }
	[[nodiscard]] size_t Size() const noexcept { return m_pages.size(); }

	// Calls copy(page, tick) for the pages whose latest writes were submitted, in address order,
	// until it returns false. That page and the rest stay for the next call.
	template <typename Copy>
	void ForEachSubmitted(uint64_t current_tick, uint64_t frame, Copy&& copy) {
		for (auto it = m_written.begin(); it != m_written.end();) {
			auto& page = m_pages.at(*it);
			if (page.tick >= current_tick) {
				++it;
				continue;
			}
			if (page.copy_frame != frame) {
				page.copy_frame = frame;
				page.copies     = 0;
			}
			if (page.copies < CopiesPerFrame) {
				if (!copy(*it, page.tick)) {
					return;
				}
				page.copies++;
			}
			it = m_written.erase(it);
		}
	}

	void Forget(uint64_t frame) {
		std::erase_if(m_pages, [&](const auto& entry) {
			const bool idle = frame - entry.second.last_wait > IdleFrames;
			if (idle) {
				m_written.erase(entry.first);
			}
			return idle;
		});
	}

private:
	struct Page {
		uint64_t last_wait  = 0;
		uint64_t copy_frame = 0;
		uint64_t tick       = 0; // Of the latest write.
		uint32_t copies     = 0; // In copy_frame.
		bool     hot        = false;
	};

	std::map<uint64_t, Page> m_pages;
	std::set<uint64_t>       m_written; // Hot pages with writes not yet copied.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_HOTPAGES_H_
