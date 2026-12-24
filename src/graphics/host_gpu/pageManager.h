#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_

#include "common/common.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <memory>

namespace Libs::Graphics {

enum class PageFaultAccess { Read, Write, Execute };

class PageManager final {
public:
	PageManager();
	// The owner must stop all PageManager callers before destruction.
	~PageManager();

	KYTY_CLASS_NO_COPY(PageManager);

	template <bool track, bool is_read = false>
	void UpdatePageWatchers(uint64_t vaddr, uint64_t size);
	template <bool track, bool is_read = false>
	void UpdatePageWatchersForRegion(uint64_t base_addr, RegionBits& mask);

	// The live watcher table (TRACKER_PAGE_STATE_SIZE), for code that asks without a lock whether a
	// read would trap. The count changes before the protection does, so a page can still trap.
	[[nodiscard]] const void* Watchers() const noexcept;

	// Any thread, without a lock. While a page's stamp is odd, stores to it trap and none of its
	// bytes are GPU-written; any change of the page also changes the stamp. So bytes read after an
	// odd stamp are still the same as long as the stamp is. It only covers stores at this address.
	[[nodiscard]] uint32_t Stamp(uint64_t vaddr) const noexcept;
	// The range was written past its protection, or may be writable whatever the watchers say.
	void NoteWrite(uint64_t vaddr, uint64_t size) const noexcept;
	void ForgetStamps(uint64_t vaddr, uint64_t size) const noexcept;

private:
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_
