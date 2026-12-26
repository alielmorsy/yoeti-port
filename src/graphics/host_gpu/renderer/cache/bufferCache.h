#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/lruCache.h"
#include "common/slotVector.h"
#include "graphics/host_gpu/gpuRanges.h"
#include "graphics/host_gpu/hostStores.h"
#include "graphics/host_gpu/memoryTracker.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/faultManager.h"
#include "graphics/host_gpu/hotPages.h"
#include "graphics/host_gpu/renderer/cache/multiLevelPageTable.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/cache/transferSubmits.h"

#include <array>
#include <atomic>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

struct GraphicContext;
class CommandScheduler;
class TextureCache;

using BufferId = Common::SlotId;
inline constexpr BufferId NULL_BUFFER_ID {0};

// Finished writes are read at once and a landed copy is noticed without a sleep. KYTY_FAST_POLLS=0
// turns it off.
[[nodiscard]] bool FastReadbackPolls();

class BufferCache {
public:
	static constexpr uint32_t CACHING_PAGEBITS  = 14;
	static constexpr uint64_t CACHING_PAGESIZE  = uint64_t {1} << CACHING_PAGEBITS;
	static constexpr uint64_t CACHING_NUMPAGES  = (LOWER_ADDRESS_SIZE + LibKernel::Memory::kExtendedMemorySize) >> CACHING_PAGEBITS;
	static constexpr uint64_t BDA_PAGETABLE_SIZE =
	    CACHING_NUMPAGES * sizeof(vk::DeviceAddress);

	static constexpr uint64_t PageIndex(uint64_t address) {
		return (address < LOWER_ADDRESS_SIZE
		            ? address
		            : address - LibKernel::Memory::kExtendedMemoryBase + LOWER_ADDRESS_SIZE) >>
		       CACHING_PAGEBITS;
	}
	static constexpr uint64_t GuestAddress(uint64_t offset) {
		return offset < LOWER_ADDRESS_SIZE
		           ? offset
		           : offset - LOWER_ADDRESS_SIZE + LibKernel::Memory::kExtendedMemoryBase;
	}

	BufferCache(GraphicContext& graphics, CommandScheduler& scheduler, PageManager& page_manager,
	            TextureCache& texture_cache);
	~BufferCache();
	KYTY_CLASS_NO_COPY(BufferCache);

	void                   InvalidateMemory(uint64_t vaddr, uint64_t size);
	void                   HandleWriteFault(uint64_t vaddr, uint64_t size = 1);
	// Any thread: the pages a buffer holds that faulted since the last call.
	[[nodiscard]] RangeSet TakeFaultedPages();
	// Any thread: closes such pages before their upload is due.
	void                   CloseAhead(uint64_t vaddr, uint64_t size);
	// GPU thread: it stored to closed pages past their protection.
	void                   NoteOwnStore(uint64_t vaddr, uint64_t size);
	// The same for a store another thread made. False if the GPU wrote to its pages meanwhile.
	// Any thread: makes a store past the protection of pages without GPU-written bytes, and notes it.
	template <typename Store>
	[[nodiscard]] MemoryTracker::StorePastResult StorePast(uint64_t vaddr, uint64_t size, Store&& store) {
		return m_memory_tracker.StorePast(
		    vaddr, size, std::forward<Store>(store),
		    [this](uint64_t addr, uint64_t bytes) { QueueBdaSync(addr, bytes); });
	}
	// The range is no longer mapped. Leaves none of its pages closed.
	void                   ForgetClosedPages(uint64_t vaddr, uint64_t size);
	void                   ReadMemory(uint64_t vaddr, uint64_t size, bool is_write = false);
	// Fetches where FindBuffer looks first.
	void                   FetchLookup(uint64_t vaddr) const noexcept {
#if defined(__x86_64__) || defined(_M_X64)
		_mm_prefetch(reinterpret_cast<const char*>(&m_page_lookups[(vaddr >> CACHING_PAGEBITS) % PAGE_LOOKUPS]),
		             _MM_HINT_T0);
#endif
	}
	// Between guest GPU packets: starts copies of the pages host threads keep waiting for, once
	// the work that writes them is finished, and publishes the copies that landed.
	void                   CopyHotPages() {
		if (!m_hot_pages.AnyWritten() && m_hot_transfers.empty()) {
			return;
		}
		const bool poll = ++m_hot_polls % 64 == 0;
		if (m_hot_pages.AnyWritten()) {
			if (const auto limit = HotCopyLimit(poll); limit != m_hot_tick) {
				StartHotCopies(limit);
			}
		}
		if (poll) {
			PublishHotCopies();
		}
	}
	void                   PublishHotCopies();
	// Ends the draw window, whose draws share the stream copies of CPU-written ranges.
	void                   EndDrawWindow() noexcept { m_draw_window++; }
	[[nodiscard]] uint64_t DrawWindow() const noexcept { return m_draw_window; }
	// How often buffers entered or left the page table of shaders that read by address.
	[[nodiscard]] uint64_t PageTableChanges() const noexcept {
		return m_page_table_changes.load(std::memory_order_acquire);
	}
	// Any thread: what FindBuffer would find without a search, or nothing. It holds while PageTableChanges
	// stays the one read before the call.
	[[nodiscard]] BufferId PeekBuffer(uint64_t vaddr, uint64_t size) noexcept;
	// GPU thread, to check that: the buffer around the address by the table itself.
	[[nodiscard]] BufferId OwnerOf(uint64_t vaddr) const {
		const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
		return vaddr == 0 ? NULL_BUFFER_ID : owner != nullptr ? *owner : BufferId {};
	}
	// Whether pages wait for SynchronizeBda.
	[[nodiscard]] bool     HasQueuedBdaSync();
	[[nodiscard]] bool     IsQueuedForBdaSync(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool     HasTrackerRegion(uint64_t vaddr) const noexcept {
		return m_memory_tracker.HasRegion(vaddr);
	}
	[[nodiscard]] uint64_t UploadSeq() const noexcept {
		return m_upload_seq.load(std::memory_order_acquire);
	}
	// Opens a hot closed CPU-dirty page directly without taking a fault; false if GPU-dirty.
	[[nodiscard]] bool     TryOpenPageForWrites(uint64_t page);
	[[nodiscard]] Buffer&  GetBuffer(BufferId id) { return m_slot_buffers[id]; }
	[[nodiscard]] BufferId FindBuffer(uint64_t vaddr, uint64_t size);
	// Finds the buffer of memory that shaders read by address, and keeps it from the collector as
	// long as all such buffers that nothing else uses stay below a limit.
	void                   KeepForAddressReads(uint64_t vaddr, uint64_t size);
	// The guest unmaps the range: buffers inside it age again.
	void                   ForgetAddressReads(uint64_t vaddr, uint64_t size);
	// Bytes of a range, from its start.
	struct Part {
		uint32_t offset = 0, size = 0;
	};
	// written_parts: all that a written range can receive, if that is not the whole of it. The other
	// bytes stay the guest's, so reading them waits for nothing.
	[[nodiscard]] std::pair<Buffer*, uint64_t> ObtainBuffer(uint64_t vaddr, uint64_t size,
	                                                        bool     is_written,
	                                                        bool     is_texel_buffer = false,
	                                                        BufferId id              = {},
	                                                        std::span<const Part> written_parts = {});
	// Check mode of written_parts: the range was noted as written, but should keep its bytes. Downloads
	// compare them until something else writes there.
	void                                       ExpectUnwritten(uint64_t vaddr, uint64_t size);
	[[nodiscard]] uint64_t                     WrongParts() const noexcept { return m_wrong_parts; }
	[[nodiscard]] StreamBuffer&                GetUtilityBuffer(MemoryUsage usage) noexcept {
		switch (usage) {
			case MemoryUsage::Upload: return m_staging_buffer;
			case MemoryUsage::Stream: return m_stream_buffer;
			case MemoryUsage::Download: return m_download_buffer;
			case MemoryUsage::DeviceLocal: return *m_device_buffer;
		}
		EXIT("BufferCache: invalid utility-buffer usage\n");
	}
	// The device-local utility buffer, first replaced by a larger one if it is below size.
	[[nodiscard]] StreamBuffer& GetDeviceBuffer(uint64_t size);
	[[nodiscard]] const Buffer* GetGdsBuffer() const noexcept { return &m_gds_buffer; }
	[[nodiscard]] Buffer* GetBdaPageTableBuffer() noexcept { return &m_bda_pagetable_buffer; }
	[[nodiscard]] Buffer* GetFaultBuffer() noexcept { return m_fault_manager.GetFaultBuffer(); }
	[[nodiscard]] std::pair<Buffer*, uint64_t> ObtainBufferForImage(uint64_t vaddr, uint64_t size);
	void FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds);
	// An upload in place, or a store the emulator made itself in the order of the packets: what is
	// recorded already must not see these bytes, so their uploads stay in place in this submission.
	void NoteUploadInPlace(uint64_t vaddr, uint64_t size);
	// Copies guest dwords, as {destination index, guest address}, into the stream ring at offset
	// for the draw being prepared.
	void CopyWordsToStream(std::span<const std::pair<uint32_t, uint64_t>> words, uint64_t offset);
	void CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
	                bool src_gds);
	// Cache-index and exact dirty-range queries require GPU-thread serialization.
	[[nodiscard]] bool IsRegionRegistered(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool HasGpuDirtyBytes(uint64_t vaddr, uint64_t size);
	template <typename Func>
	void ForEachGpuDirtyRange(uint64_t vaddr, uint64_t size, Func&& func) const {
		m_gpu_modified_ranges.ForEachInRange(vaddr, size, std::forward<Func>(func));
	}
	[[nodiscard]] bool HasOnlyGpuDirtyBytes(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionCpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionGpuModified(uint64_t vaddr, uint64_t size);
	// Color metadata the GPU found free of the clear keys in `keys` (bits of code >> 5) stays so
	// until a GPU write or download.
	void               MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys);
	[[nodiscard]] bool IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const;
	void               ProcessFaultBuffer();
	// Uploads the CPU-dirty bytes of the queued ranges `mapped` covers behind one barrier pair.
	void SynchronizeBda(const RangeSet& mapped);
	// Queue after the range's state change becomes visible, or a drain could consume it first.
	void               QueueBdaSync(uint64_t vaddr, uint64_t size);
	// GPU thread, between packets: whether guest memory holds the page's GPU-written bytes. Until
	// it does, a copy is on its way; ask again later.
	[[nodiscard]] bool PollReadback(uint64_t vaddr, uint64_t size);
	// Publishes the landed copies of PollReadback. True if there was one.
	bool               FinishPolledReadbacks();
	[[nodiscard]] bool HasPolledReadback() const { return !m_polled_readbacks.empty(); }
	// Whether the GPU still has to finish a write to the range's pages.
	[[nodiscard]] bool HasUnfinishedWrites(uint64_t vaddr, uint64_t size);
	void               RunGarbageCollector();
	void               DumpDiagStats(FILE* out);
	// Between guest GPU packets: every write noted so far is recorded by the current tick.
	// Returns whether one of them writes memory that made the GPU thread wait before.
	bool               StampGpuWrites() { return !m_unstamped_writes.Empty() && LogGpuWrites(); }
	// Any thread: stores bytes in guest memory without waiting for the GPU-written bytes around
	// them. False, with nothing stored, if older bytes could still land on top of them.
	[[nodiscard]] bool StoreInPlace(uint64_t vaddr, const void* data, uint64_t size);
	[[nodiscard]] bool FillInPlace(uint64_t vaddr, uint8_t value, uint64_t size);
	// Any thread: loads bytes from guest memory without waiting for the GPU-written bytes around
	// them. False if the GPU wrote one of them or a download/write-back could still replace them.
	[[nodiscard]] bool LoadInPlace(uint64_t vaddr, void* data, uint64_t size);
	// Any thread: whether the GPU is done with its latest writes around the address, as far as known.
	[[nodiscard]] bool GpuWritesFinished(uint64_t vaddr);
	// Between guest GPU packets: gives the cached buffers the bytes stored since the last call.
	// Within one draw window the guest cannot tell which draws its stores precede.
	void               ApplyHostStores() {
		if (m_host_stores.Pending() && m_stores_window != m_draw_window) {
			m_stores_window = m_draw_window;
			CopyHostStores();
		}
	}
	// Forgets stores to memory that is going away.
	void               DropHostStores(uint64_t vaddr, uint64_t size) { m_host_stores.Drop(vaddr, size); }

private:
	friend struct BufferCacheTestAccess;

	// Opens the range to stores, after a readback of GPU-written bytes. queue(in_buffer) makes the
	// pages known to the upload pass; in_buffer: a buffer holds them for certain.
	template <typename Queue>
	void InvalidateRange(uint64_t vaddr, uint64_t size, Queue&& queue);

	bool IsBufferInvalid(BufferId id) const { return !id || m_slot_buffers[id].is_deleted; }

	using BufferMap = std::map<uint64_t, BufferId>;
	struct OverlapResult {
		BufferMap::iterator first;
		BufferMap::iterator last;
		uint64_t            begin;
		uint64_t            end;
		bool                has_stream_leap;
	};

	// Copies [previous upload's end, end) go to `buffer`.
	struct BufferUpload {
		Buffer* buffer;
		size_t  end;
	};

	// The stream copy of a CPU-written range, in a slot picked by its address.
	struct StreamCopy {
		uint64_t vaddr    = 0;
		uint64_t size     = 0;
		uint64_t window   = 0;
		uint64_t tick     = 0;
		uint64_t offset   = 0;
		uint64_t position = 0;
	};
	static constexpr uint32_t STREAM_COPY_BITS = 10;
	static constexpr uint64_t Untouched        = UINT64_MAX; // No tick of the collector.

	// The buffer around a page, noted when a lookup accessed it, in a slot picked by the page.
	// Unregister forgets it. PeekBuffer reads it on other threads, so NoteLookup and Unregister write it.
	struct PageLookup {
		uint64_t page = UINT64_MAX;
		uint64_t end  = 0; // Of the buffer.
		uint64_t tick = Untouched; // Of the collector at that access.
		BufferId id;
		uint32_t version = 0; // For PeekBuffer: odd while NoteLookup writes.
	};
	static constexpr size_t PAGE_LOOKUPS = 4096;

	// Bytes GPU work of one scheduler tick writes, or a later tick than the write's own.
	struct WriteBatch {
		uint64_t tick;
		RangeSet ranges;
	};

	enum class DownloadMode { Async, Sync, Transfer };

	static constexpr uint64_t BDA_BACKING_SIZE = 1024 * 1024; // Maps 2 GiB of guest addresses.
	static_assert(BDA_PAGETABLE_SIZE % BDA_BACKING_SIZE == 0);

	using PageTable = MultiLevelPageTable<BufferId, CACHING_PAGEBITS, 44, 20>;
	static_assert(CACHING_PAGESIZE == (uint64_t {1} << PageTable::kPageBits));
	void WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source, uint64_t size);
	void TouchBuffer(const Buffer& buffer);
	// The noted lookup of a registered buffer that holds the range, or null.
	[[nodiscard]] const PageLookup* FindPageLookup(uint64_t vaddr, uint64_t size) const;
	// tick: of the collector, if the buffer was touched for it, else Untouched.
	void NoteLookup(uint64_t page, uint64_t end, BufferId id, uint64_t tick) noexcept;
	[[nodiscard]] uint64_t CurrentTick() const;
	// Hot pages last written before this tick can be copied. Nobody waits for them yet, so a copy
	// that would have to wait for the GPU itself is not worth a place in the queue.
	[[nodiscard]] uint64_t HotCopyLimit(bool refresh);
	void                   StartHotCopies(uint64_t limit);
	[[nodiscard]] OverlapResult ResolveOverlaps(uint64_t vaddr, uint64_t size);
	void JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score);
	[[nodiscard]] BufferId CreateBuffer(uint64_t vaddr, uint64_t size);
	void                   Register(BufferId id);
	void Unregister(BufferId id);
	template <bool insert>
	void ChangeRegister(BufferId id);
	void DeleteBuffer(BufferId id);
	void               RecordGpuClose(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size,
	                                     bool is_written, bool is_texel_buffer);
	void UploadCopies(std::span<const BufferUpload> uploads, std::span<vk::BufferCopy> copies,
	                  uint64_t total_size);
	[[nodiscard]] bool SynchronizeBufferFromImage(Buffer& buffer, uint64_t vaddr, uint64_t size);
	// Synchronous and transfer downloads publish before returning; asynchronous callers wait
	// before reuse. A transfer download needs the range's writes submitted by write_tick.
	template <DownloadMode mode>
	[[nodiscard]] bool DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size,
	                                        uint64_t write_tick = 0);
	void               SubmitTransfer(const Buffer& source, const StreamBuffer::Download& download,
	                                  std::span<const vk::BufferCopy> copies, uint64_t size,
	                                  uint64_t write_tick, uint64_t compute_tick);
	// Records that the GPU work being prepared writes a cached range.
	void                   NoteGpuWrite(uint64_t vaddr, uint64_t size);
	void                   UnmarkGpuModified(uint64_t vaddr, uint64_t size);
	// Stores bytes the host knows into guest memory and, in GPU order, into the cached copy of a
	// range on GPU-modified pages, so reading them needs no readback. False if it did neither.
	[[nodiscard]] bool     WriteKnownBytes(uint64_t vaddr, const void* data, uint64_t size);
	bool                   LogGpuWrites();
	// Whether a command recorded since the last submission writes any of the bytes.
	[[nodiscard]] bool     WrittenInBuffer(uint64_t vaddr, uint64_t size) const;
	// Puts the copies ahead of what is recorded (KYTY_FRONT_COPIES), or returns false.
	[[nodiscard]] bool     UploadFirst(const Buffer& source, std::span<const BufferUpload> uploads,
	                                   std::span<const vk::BufferCopy> copies);
	// Whether the shader words can be copied ahead of what is recorded, as nothing in it writes them.
	// Sets ordered if the copy has to follow an upload there.
	[[nodiscard]] bool     CopiesWordsFirst(std::span<const std::pair<uint32_t, uint64_t>> words, bool& ordered);
	// For the check mode: the bytes a command of this buffer reads.
	void                   NoteBoundBytes(uint64_t vaddr, uint64_t size);
	void                   CheckBoundBytes(uint64_t vaddr, uint64_t size);
	// The latest unfinished tick that writes the range, the current one if it is not yet known,
	// or 0.
	[[nodiscard]] uint64_t PendingWriteTick(uint64_t vaddr, uint64_t size);
	// The latest submission whose part on the compute queue still writes the range, or 0. A later tick
	// can be done before it.
	[[nodiscard]] uint64_t PendingComputeTick(uint64_t vaddr, uint64_t size) const;
	// A readback another thread waits for. It holds a slot from SubmitGuestTransfer until the GPU
	// thread publishes it.
	struct GuestTransfer {
		std::unique_ptr<Buffer>     staging;
		vk::CommandBuffer           command = nullptr;
		vk::Fence                   own_fence = nullptr;
		vk::Fence                   fence   = nullptr; // Its batch's first slot's own one.
		bool                        busy    = false; // Until its bytes are published.
		uint32_t                    waiters = 0; // Threads that still use the fence.
		uint64_t                    start   = 0; // The window it reads.
		uint64_t                    size    = 0;
		uint64_t                    first   = 0; // Guest address of staging's first byte.
		uint64_t                    floor   = 0; // Writes from this tick on make it stale.
		uint64_t                    tick    = 0; // The writes it waits for.
		uint64_t                    compute_tick = 0; // Also those of PendingComputeTick, or 0.
		uint64_t                    submit  = 0; // Its number at m_transfer_submits, or 0: made.
		bool                        finished = false; // They were finished when it was submitted.
		std::vector<std::pair<uint64_t, uint64_t>> ranges; // GPU-written [begin, end).
	};
	// What another thread waits for before it runs ReadMemoryOnGpuThread again.
	struct GuestWait {
		uint64_t       tick     = 0;
		GuestTransfer* transfer = nullptr;
		bool           unwritten = false; // The transfer itself waits for the GPU's writes.
	};
	// Whether ReadMemoryOnGpuThread can run for a waiting thread in the middle of a packet.
	[[nodiscard]] bool CanReadInsidePacket(uint64_t vaddr, uint64_t size);
	// A transfer in progress that will publish the page, or null.
	[[nodiscard]] GuestTransfer* FindGuestTransfer(uint64_t page);
	// GPU thread part of ReadMemory; returns true once done. With `wait`, sets it and returns
	// false instead of blocking.
	[[nodiscard]] bool ReadMemoryOnGpuThread(uint64_t vaddr, uint64_t size, bool is_write,
	                                         GuestWait* wait);
	[[nodiscard]] GuestTransfer* SubmitGuestTransfer(const Buffer& buffer, uint64_t start,
	                                                 uint64_t size, uint64_t write_tick);
	// Adds a transfer to the unsubmitted ones begun with `batch`, or begins a batch without it.
	// All of a batch need the same write_tick, and it must be submitted before anything waits.
	[[nodiscard]] GuestTransfer* RecordGuestTransfer(const Buffer& buffer, uint64_t start,
	                                                 uint64_t size, uint64_t write_tick,
	                                                 GuestTransfer* batch);
	void                         SubmitGuestTransfers(GuestTransfer& batch);
	[[nodiscard]] bool           IsUnused(const GuestTransfer& slot) const;
	// Whether the transfer only waits for another one ahead of it, which a new copy would pass.
	[[nodiscard]] bool IsHeldUp(const GuestTransfer& transfer);
	// Publishes the pages of a finished transfer that the GPU did not write meanwhile. Transfers can
	// finish in any order: pages written or published since this one was submitted are left alone.
	void FinishGuestTransfer(GuestTransfer& transfer);
	// Buffers must outlive the transfers reading them.
	void WaitGuestTransfers();
	// Whether the transfer's copy has landed, and any thread's wait for it.
	[[nodiscard]] bool HasLanded(const GuestTransfer& transfer) const;
	void               WaitLanded(const GuestTransfer& transfer) const;
	// Returns whether the writes were finished already. With `number`, m_transfer_submits may make the
	// submission later, and gets asked for it by that number.
	bool SubmitTransferCommand(vk::CommandBuffer command, vk::Fence fence, uint64_t write_tick,
	                           uint64_t compute_tick, uint64_t* number = nullptr);
	void                   CopyHostStores();
	// Whether an image download or write-back over the range has yet to reach guest memory.
	// Caller holds m_texture_cache.m_write_back_mutex.
	[[nodiscard]] bool     HasImageDownloadOrWriteBack(uint64_t vaddr, uint64_t size) const;
	// Stores downloaded bytes in guest memory, except those a host thread stored since.
	void                   PublishDownload(uint64_t vaddr, const uint8_t* data, uint64_t size);
	void                   BackBdaPageTable(uint64_t offset, uint64_t size);
	void               ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size);

	GraphicContext&                                   m_graphics;
	CommandScheduler&                                 m_scheduler;
	FaultManager                                      m_fault_manager;
	Buffer                                            m_gds_buffer;
	Buffer                                            m_bda_pagetable_buffer;
	Common::SlotVector<Buffer>                        m_slot_buffers;
	Common::LeastRecentlyUsedCache<BufferId, uint64_t> m_lru_cache;
	BufferMap                                         m_buffers;
	PageTable                                         m_page_table;
	GpuRanges                                         m_gpu_modified_ranges;
	RangeSet                                          m_expected_unwritten; // See ExpectUnwritten.
	uint64_t                                          m_wrong_parts = 0;
	RangeSet                                          m_unstamped_writes;
	// Of tick m_front_tick: what was uploaded in place, and what the copies ahead of it write and read.
	uint64_t                                          m_front_tick = 0;
	RangeSet                                          m_in_place, m_front_writes, m_front_reads;
	struct BoundBytes {
		uint64_t             address = 0;
		std::vector<uint8_t> bytes;
	};
	std::vector<BoundBytes>                           m_bound_bytes; // Check mode.
	uint64_t                                          m_front_wrong = 0;
	void                                              EnterFrontTick();
	HostStores                                        m_host_stores;
	void (*m_before_host_store_hook)(uint64_t) = nullptr; // For tests.
	GpuWriteTicks                                     m_write_ticks;
	uint64_t                                          m_stores_window = UINT64_MAX; // Last copied in.
	RangeSet                                          m_stored_pages; // Diagnostics, since the last GC.
	std::deque<WriteBatch>                            m_write_log; // Ascending ticks.
	vk::CommandPool                                   m_transfer_pool    = nullptr;
	vk::CommandBuffer                                 m_transfer_command = nullptr;
	vk::Fence                                         m_transfer_fence   = nullptr;
	std::array<GuestTransfer, 32>                     m_guest_transfers;
	std::unique_ptr<TransferSubmits>                  m_transfer_submits; // Null: see Create.
	HotPages                                          m_hot_pages;
	std::deque<GuestTransfer*>                        m_hot_transfers;
	uint64_t                                          m_hot_tick  = 0; // Limit of the last start.
	uint32_t                                          m_hot_polls = 0;
	// Pages whose unfinished writes made the GPU thread wait.
	RangeSet                                          m_awaited_pages;
	uint64_t                                          m_upload_position = 0; // At the last GC.
	// Memory behind each BDA_BACKING_SIZE of a sparse page table; empty if it is not sparse.
	std::vector<VmaAllocation>                        m_bda_backing;
	vk::Fence                                         m_bda_bind_fence = nullptr;
	// One per TileManager::ColorClearSlots key slot.
	std::array<RangeSet, 8>                           m_checked_color_metadata;
	RangeSet                                          m_any_checked_color_metadata; // Of them all.
	MemoryTracker                                     m_memory_tracker;
	std::atomic<uint64_t>                             m_upload_seq {0};
	std::mutex                                        m_bda_sync_mutex;
	RangeSet                                          m_bda_sync;
	RangeSet                                          m_faulted_pages; // Not yet closed again.
	StreamBuffer                                      m_staging_buffer;
	StreamBuffer                                      m_stream_buffer;
	StreamBuffer                                      m_download_buffer;
	std::unique_ptr<StreamBuffer>                     m_device_buffer;
	std::array<StreamCopy, 1u << STREAM_COPY_BITS>    m_stream_copies {};
	std::vector<PageLookup>                           m_page_lookups =
	    std::vector<PageLookup>(PAGE_LOOKUPS);
	uint64_t                                          m_draw_window = 0;
	std::atomic<uint64_t>                             m_page_table_changes {1};
	RangeSet                                          m_gpu_closes; // Of the tick, for diagnostics.
	uint64_t                                          m_gpu_closes_tick = 0;
	TextureCache&                                     m_texture_cache;
	uint64_t                                          m_total_used_memory  = 0;
	uint64_t m_trigger_gc_memory  = 1ull * 1024 * 1024 * 1024;
	uint64_t m_critical_gc_memory = 2ull * 1024 * 1024 * 1024;
	uint64_t m_max_address_read_bytes = 256ull * 1024 * 1024;
	uint64_t m_gc_tick            = 0;
	std::vector<GuestTransfer*> m_polled_readbacks; // Of PollReadback, not yet finished.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_
