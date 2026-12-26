#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_

#include "common/common.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <cstdint>
#include <cstdio>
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
	// Maximum write-watcher count across the range, or 2+ capped at 2. Lock-free read.
	[[nodiscard]] uint8_t     MaxWriteWatchers(uint64_t vaddr, uint64_t size) const noexcept;

	// Any thread, without a lock. While a page's stamp is odd, stores to it trap and none of its
	// bytes are GPU-written; any change of the page also changes the stamp. So bytes read after an
	// odd stamp are still the same as long as the stamp is. It only covers stores at this address.
	[[nodiscard]] uint32_t Stamp(uint64_t vaddr) const noexcept;
	// The range was written past its protection, or may be writable whatever the watchers say.
	void NoteWrite(uint64_t vaddr, uint64_t size) const noexcept;
	void ForgetStamps(uint64_t vaddr, uint64_t size) const noexcept;

	// Late closing: a thread that called CloseLateHere leaves it to another one to take a page's read
	// access away after UpdatePageWatchersForRegion<true, true>. The watchers and stamps change at
	// once, only the host's protection does later, for neighbours together. Only pages already closed
	// to stores wait like this, so stores trap as before. Until then guest reads get the bytes from
	// before the GPU's writes. That is right as long as nothing told the guest of them, so FinishCloses
	// comes before anything the guest may take for a signal, and before their submission reaches the
	// GPU. A guest that polls the bytes themselves reads old ones a moment longer. All other read
	// watchers close their pages at once, also those that wait for it.
	//
	// KYTY_LATE_CLOSES=0 turns it off, 2 also checks the protections and counts what is wrong.
	// KYTY_CLOSE_UNLOCKED=0: whoever asks for a close waits for those being made in the same region.
	void StartLateCloses();
	// The calling thread, for this manager. Without StartLateCloses it changes nothing.
	void CloseLateHere(bool late) const noexcept;
	// Any thread: what FinishCloses takes to wait only for what was asked for up to now.
	[[nodiscard]] uint64_t Closes() const noexcept;
	// Any thread without the locks of a page's trackers: afterwards those closes are made.
	void                   FinishCloses(uint64_t closes = UINT64_MAX) noexcept;
	// Whether a page of the range still has to be closed.
	[[nodiscard]] bool     AwaitsClose(uint64_t vaddr, uint64_t size) const noexcept;
	// For the check: the calling thread, one that closes late, is about to signal the guest.
	void                   NoteSignal() noexcept;
	void                   PrintLateCloses(std::FILE* out, uint64_t frames);

	struct LateCloseCounts {
		uint64_t asked = 0, made = 0, made_by_thread = 0, waits = 0, wrong = 0;
		uint64_t passed = 0; // Asked for while a call for the same region was made.
	};
	// Since the last call; wrong since the start.
	[[nodiscard]] LateCloseCounts TakeLateCloseCounts() noexcept;
	// Tests: while it is set, only FinishCloses closes pages.
	void                          HoldLateCloses(bool hold) noexcept;
	// Tests: while it is set, late closes stop before their protection call; the other waits for that.
	void                          HoldCloseCall(bool hold) noexcept;
	void                          AwaitHeldCall() const noexcept;

private:
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_
