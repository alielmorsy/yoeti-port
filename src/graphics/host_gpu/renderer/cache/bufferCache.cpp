#include "graphics/host_gpu/renderer/cache/bufferCache.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "kernel/memory.h"

#include <algorithm>
#include <format>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

namespace {

void Pause() {
#if defined(__x86_64__) || defined(_M_X64)
	_mm_pause();
#else
	std::this_thread::yield();
#endif
}

constexpr uint64_t MiB           = 1024 * 1024;
constexpr uint64_t GdsBufferSize = 64 * 1024;
// GPU-modified ranges come as many small scattered islands, so a readback widens to a window.
constexpr uint64_t DownloadWindowSize = 512 * 1024;

bool CopyHotPagesEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_COPY_HOT_PAGES");
		return value == nullptr || value[0] != '0';
	}();
	return enabled;
}

std::pair<Buffer*, uint64_t> UploadMemory(GraphicContext& graphics, CommandScheduler& scheduler,
                                        StreamBuffer& staging, uint64_t size, uint64_t alignment,
                                        vk::BufferUsageFlags usage, const auto& write) {
	const auto [mapped, offset] = staging.Map(size, alignment);
	if (mapped != nullptr) {
		write(mapped, offset);
		staging.Commit();
		return {&staging, offset};
	}

	// Large transfers use the same one-time host allocation as ordinary buffer uploads.
	auto temporary = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Upload, 0,
	                                         usage, size);
	write(temporary->Mapped().data(), 0);
	temporary->Flush(0, size);
	auto* buffer = temporary.get();
	scheduler.DeferOperation([owner = std::move(temporary)]() mutable { owner.reset(); });
	return {buffer, 0};
}

} // namespace

void BufferCache::WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source,
                                  uint64_t size) {
	auto* bytes = static_cast<const uint8_t*>(source);
	while (size != 0) {
		const auto chunk  = std::min(size, m_staging_buffer.Size());
		// Copy waits for ring reuse and flushes the fresh host data before submission.
		const auto offset = m_staging_buffer.Copy(bytes, chunk, 4);
		const auto destination_offset = buffer.Offset(address);
		EXIT_IF(destination_offset > buffer.Size() || chunk > buffer.Size() - destination_offset);
		m_scheduler.EndRendering();
		const auto command = m_scheduler.Current().Handle(PerfDiag::ComputeBarrier::Upload);
		vk::BufferMemoryBarrier2 before {};
		before.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		before.srcAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		before.dstStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		before.dstAccessMask = vk::AccessFlagBits2::eTransferWrite;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer        = buffer.Handle();
		before.offset        = destination_offset;
		before.size          = chunk;
		vk::DependencyInfo dependency {};
		dependency.dependencyFlags          = vk::DependencyFlagBits::eByRegion;
		dependency.bufferMemoryBarrierCount = 1;
		dependency.pBufferMemoryBarriers    = &before;
		command.pipelineBarrier2(dependency);
		const vk::BufferCopy copy {offset, destination_offset, chunk};
		command.copyBuffer(m_staging_buffer.Handle(), buffer.Handle(), 1, &copy);
		auto after          = before;
		after.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		after.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
		after.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		after.dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		dependency.pBufferMemoryBarriers = &after;
		command.pipelineBarrier2(dependency);
		bytes += chunk;
		address += chunk;
		size -= chunk;
	}
}

void BufferCache::Register(BufferId id) {
	ChangeRegister<true>(id);
}

void BufferCache::Unregister(BufferId id) {
	ChangeRegister<false>(id);
}

template <bool insert>
void BufferCache::ChangeRegister(BufferId id) {
	// Dispatches on the compute queue may read by address through the table.
	m_scheduler.WaitForCompute(PerfDiag::AsyncWait::Table);
	auto& buffer = m_slot_buffers[id];
	m_page_table_changes.fetch_add(1, std::memory_order_relaxed);
	PageTable::PageRange pages {};
	EXIT_IF(!(GuestRange {buffer.CpuAddress(), buffer.Size()}.Valid()) ||
	        !PageTable::TryGetPageRange(buffer.CpuAddress(), buffer.Size(), pages));
	for (size_t page = pages.first; page < pages.last_exclusive; ++page) {
		if constexpr (insert) {
			std::atomic_ref(m_page_table[page].index).store(id.index, std::memory_order_relaxed);
		} else {
			std::atomic_ref(m_page_table[page].index)
			    .store(BufferId {}.index, std::memory_order_relaxed);
			if (auto& lookup = m_page_lookups[page % PAGE_LOOKUPS]; lookup.page == page) {
				std::atomic_ref(lookup.page).store(UINT64_MAX, std::memory_order_relaxed);
			}
		}
	}
	// Again, for PeekBuffer: who reads this one sees the lookups above gone.
	m_page_table_changes.fetch_add(1, std::memory_order_release);
	const auto size_pages = pages.last_exclusive - pages.first;
	const auto table_offset = PageIndex(buffer.CpuAddress()) * sizeof(vk::DeviceAddress);
	if constexpr (insert) {
		BackBdaPageTable(table_offset, size_pages * sizeof(vk::DeviceAddress));
		m_buffers.emplace(buffer.CpuAddress(), id);
		m_total_used_memory += buffer.Size();
		buffer.lru_id = m_lru_cache.Insert(id, m_gc_tick);
		std::vector<vk::DeviceAddress> addresses;
		addresses.reserve(size_pages);
		for (uint64_t i = 0; i < size_pages; ++i) {
			addresses.push_back(buffer.BufferDeviceAddress() + (i << CACHING_PAGEBITS));
		}
		WriteDataBuffer(m_bda_pagetable_buffer, table_offset,
		                addresses.data(), addresses.size() * sizeof(vk::DeviceAddress));
		QueueBdaSync(buffer.CpuAddress(), buffer.Size());
	} else {
		m_buffers.erase(m_buffers.find(buffer.CpuAddress()));
		m_total_used_memory -= buffer.Size();
		m_lru_cache.Free(buffer.lru_id);
		m_bda_pagetable_buffer.Fill(table_offset,
		                            size_pages * sizeof(vk::DeviceAddress), 0);
		buffer.is_deleted = true;
	}
}

void BufferCache::TouchBuffer(const Buffer& buffer) {
	m_lru_cache.Touch(buffer.lru_id, m_gc_tick);
}

void BufferCache::DeleteBuffer(BufferId id) {
	Unregister(id);
	if (m_scheduler.Active()) {
		m_scheduler.DeferOperation([this, id] {
			WaitGuestTransfers();
			m_slot_buffers.erase(id);
		});
	} else {
		WaitGuestTransfers();
		m_slot_buffers.erase(id);
	}
}

void BufferCache::BackBdaPageTable(uint64_t offset, uint64_t size) {
	if (m_bda_backing.empty()) {
		return;
	}
	const auto last = (offset + size - 1) / BDA_BACKING_SIZE;
	for (auto chunk = offset / BDA_BACKING_SIZE; chunk <= last; ++chunk) {
		auto& backing = m_bda_backing[chunk];
		if (backing != nullptr) {
			continue;
		}
		// New memory holds garbage until the fill below, so no submitted shader may read it.
		if (m_scheduler.Active()) {
			m_scheduler.Wait(m_scheduler.CurrentTick());
		}
		const auto table = m_bda_pagetable_buffer.Handle();
		auto       requirements = static_cast<VkMemoryRequirements>(
		    m_graphics.device.getBufferMemoryRequirements(table));
		EXIT_IF(BDA_BACKING_SIZE % requirements.alignment != 0);
		requirements.size = BDA_BACKING_SIZE;
		VmaAllocationCreateInfo allocation_info {};
		allocation_info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
		VmaAllocationInfo memory {};
		RequireVulkanSuccess(m_graphics.Allocate([&] {
			return vmaAllocateMemory(m_graphics.allocator, &requirements, &allocation_info, &backing,
			                         &memory);
		}),
		                     "allocate BDA page table memory");
		const vk::SparseMemoryBind bind {.resourceOffset = chunk * BDA_BACKING_SIZE,
		                                 .size           = BDA_BACKING_SIZE,
		                                 .memory         = memory.deviceMemory,
		                                 .memoryOffset   = memory.offset};
		const vk::SparseBufferMemoryBindInfo buffer_bind {
		    .buffer = table, .bindCount = 1, .pBinds = &bind};
		const vk::BindSparseInfo info {.bufferBindCount = 1, .pBufferBinds = &buffer_bind};
		RequireVulkanSuccess(m_graphics.device.resetFences(1, &m_bda_bind_fence),
		                     "reset BDA page table fence");
		CommandRecorder::SyncQueue();
		{
			Common::LockGuard lock(m_graphics.queue_mutex);
			RequireVulkanSuccess(m_graphics.queue.bindSparse(1, &info, m_bda_bind_fence),
			                     "bind BDA page table memory");
		}
		RequireVulkanSuccess(
		    m_graphics.device.waitForFences(1, &m_bda_bind_fence, VK_TRUE, UINT64_MAX),
		    "wait for BDA page table memory");
		m_bda_pagetable_buffer.Fill(chunk * BDA_BACKING_SIZE, BDA_BACKING_SIZE, 0);
	}
}

StreamBuffer& BufferCache::GetDeviceBuffer(uint64_t size) {
	if (m_device_buffer->Size() < size) {
		m_scheduler.DeferOperation([old = std::move(m_device_buffer)] {});
		m_device_buffer = std::make_unique<StreamBuffer>(
		    m_graphics, m_scheduler, MemoryUsage::DeviceLocal, std::bit_ceil(size));
	}
	return *m_device_buffer;
}

void BufferCache::NoteGpuWrite(uint64_t vaddr, uint64_t size) {
	if (m_graphics.transfer_queue != nullptr) {
		m_unstamped_writes.Add(vaddr, size);
		PerfDiag::RecordGpuWrite(vaddr, size);
	}
}

bool BufferCache::LogGpuWrites() {
	bool awaited = false;
	m_unstamped_writes.ForEach([&](uint64_t begin, uint64_t end) {
		awaited |= m_awaited_pages.Intersects(begin, end - begin);
	});
	auto known = m_scheduler.GetMasterSemaphore().KnownGpuTick();
	for (const auto& transfer: m_guest_transfers) {
		if (transfer.busy) {
			known = std::min(known, transfer.floor - 1);
		}
	}
	while (!m_write_log.empty() && m_write_log.front().tick <= known) {
		m_write_log.pop_front();
	}
	const auto tick = m_scheduler.CurrentTick();
	m_unstamped_writes.ForEach([&](uint64_t begin, uint64_t end) {
		m_hot_pages.NoteWrite(begin, end - begin, tick);
		m_write_ticks.Note(begin, end - begin, tick);
	});
	if (m_write_log.empty() || m_write_log.back().tick != tick) {
		m_write_log.push_back({tick, std::exchange(m_unstamped_writes, {})});
		return awaited;
	}
	m_unstamped_writes.ForEach([&](uint64_t begin, uint64_t end) {
		m_write_log.back().ranges.Add(begin, end - begin);
	});
	m_unstamped_writes.Clear();
	return awaited;
}

uint64_t BufferCache::CurrentTick() const {
	return m_scheduler.CurrentTick();
}

// shortcut: while the compute queue runs, writes the graphics queue has finished since wait too, and
// threads that read them copy on their own; give each page its own tick if that shows in the waits.
uint64_t BufferCache::HotCopyLimit(bool refresh) {
	if (!GraphicContext::FinishedCopiesFirst()) {
		return m_scheduler.CurrentTick();
	}
	auto& master = m_scheduler.GetMasterSemaphore();
	if (refresh) {
		master.Refresh();
	}
	return master.KnownGpuTick() + 1;
}

void BufferCache::StartHotCopies(uint64_t limit) {
	constexpr size_t   MaxTransfers = 16; // The others stay free for threads that wait.
	constexpr uint64_t MaxGap       = 32 * 1024;
	m_hot_tick           = limit;
	uint64_t       begin = 0;
	uint64_t       end   = 0;
	GuestTransfer* batch = nullptr;
	const auto record = [&] {
		if (begin == end) {
			return;
		}
		auto& buffer = m_slot_buffers[*m_page_table.Find(begin >> PageTable::kPageBits)];
		if (auto* transfer = RecordGuestTransfer(buffer, begin, end - begin, limit - 1, batch)) {
			batch = batch != nullptr ? batch : transfer;
			m_hot_transfers.push_back(transfer);
			PerfDiag::GetStats().hot_copies.fetch_add(1, std::memory_order_relaxed);
		}
	};
	m_hot_pages.ForEachSubmitted(m_hot_tick, m_gc_tick, [&](uint64_t page, uint64_t) {
		if (!m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
			return true; // Read back already.
		}
		const auto* owner = m_page_table.Find(page >> PageTable::kPageBits);
		if (owner == nullptr || IsBufferInvalid(*owner)) {
			return true;
		}
		// A pending write to a page in the gap would be missing from the copy, unnoticed.
		if (begin == end || page - end > MaxGap || page + TRACKER_PAGE_SIZE - begin > DownloadWindowSize ||
		    (page != end && PendingWriteTick(end, page - end) != 0) ||
		    !m_slot_buffers[*owner].IsInBounds(begin, TRACKER_PAGE_SIZE)) {
			record();
			begin = end = 0;
			if (m_hot_transfers.size() >= MaxTransfers) {
				return false;
			}
			begin = page;
		}
		end = page + TRACKER_PAGE_SIZE;
		return true;
	});
	record();
	if (batch != nullptr) {
		SubmitGuestTransfers(*batch);
	}
}

void BufferCache::PublishHotCopies() {
	const auto finish = [&](GuestTransfer& transfer) {
		if (!transfer.busy) {
			return true;
		}
		if (!HasLanded(transfer)) {
			return false;
		}
		{
			// Publishing would wait for an unfinished image download over the window; try later.
			std::scoped_lock lock {m_texture_cache.m_write_back_mutex};
			if (std::ranges::any_of(m_texture_cache.m_image_downloads, [&](const auto& download) {
				    return download.range.address < transfer.start + transfer.size &&
				           transfer.start < download.range.End() &&
				           !m_scheduler.IsFinished(download.tick);
			    })) {
				return false;
			}
		}
		PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::HotPageCopy);
		FinishGuestTransfer(transfer);
		return true;
	};
	bool blocked = false;
	std::erase_if(m_hot_transfers, [&](GuestTransfer* transfer) {
		if (blocked) {
			return false;
		}
		const bool done = finish(*transfer);
		blocked         = !done && !GraphicContext::FinishedCopiesFirst();
		return done;
	});
}

uint64_t BufferCache::PendingWriteTick(uint64_t vaddr, uint64_t size) {
	// The scheduler can submit while a draw is prepared, so a noted write's tick is known only
	// at the next packet.
	if (m_unstamped_writes.Intersects(vaddr, size)) {
		return m_scheduler.CurrentTick();
	}
	const auto known = m_scheduler.GetMasterSemaphore().KnownGpuTick();
	for (auto batch = m_write_log.rbegin(); batch != m_write_log.rend(); ++batch) {
		if (batch->tick <= known) {
			break;
		}
		if (batch->ranges.Intersects(vaddr, size) &&
		    !m_scheduler.GetMasterSemaphore().IsFinished(batch->tick)) {
			return batch->tick;
		}
	}
	return 0;
}

uint64_t BufferCache::PendingComputeTick(uint64_t vaddr, uint64_t size) const {
	const auto& master = m_scheduler.GetMasterSemaphore();
	const auto  known  = master.KnownGpuTick();
	for (auto batch = m_write_log.rbegin(); batch != m_write_log.rend() && batch->tick > known; ++batch) {
		if (master.RunsCompute(batch->tick) && batch->ranges.Intersects(vaddr, size)) {
			return batch->tick;
		}
	}
	return 0;
}

void BufferCache::SubmitTransfer(const Buffer& source, const StreamBuffer::Download& download,
                                 std::span<const vk::BufferCopy> copies, uint64_t size,
                                 uint64_t write_tick, uint64_t compute_tick) {
	const vk::CommandBufferBeginInfo begin {
	    .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
	RequireVulkanSuccess(m_transfer_command.begin(&begin), "begin readback commands");
	m_transfer_command.copyBuffer(source.Handle(), download.buffer->Handle(),
	                              static_cast<uint32_t>(copies.size()), copies.data());
	const vk::BufferMemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                                       .dstAccessMask = vk::AccessFlagBits::eHostRead,
	                                       .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	                                       .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	                                       .buffer = download.buffer->Handle(),
	                                       .offset = download.offset,
	                                       .size   = size};
	m_transfer_command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                                   vk::PipelineStageFlagBits::eHost, {}, 0, nullptr, 1,
	                                   &barrier, 0, nullptr);
	RequireVulkanSuccess(m_transfer_command.end(), "end readback commands");

	const bool finished =
	    SubmitTransferCommand(m_transfer_command, m_transfer_fence, write_tick, compute_tick);
	Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GpuWaits,
	                                         Common::DebugCounters::Counter::GpuWaitNs);
	const auto start = std::chrono::steady_clock::now();
	// Short non-blocking poll first so fast copies wake without a kernel wait, then progressively
	// back off while draining other threads' readbacks so they need not wait for this packet.
	constexpr auto     SpinBudget = std::chrono::microseconds(30);
	constexpr uint64_t MinPollNs  = 50'000;
	constexpr uint64_t MaxPollNs  = 500'000;
	auto               result     = m_graphics.device.getFenceStatus(m_transfer_fence);
	if (result == vk::Result::eNotReady) {
		while (std::chrono::steady_clock::now() - start < SpinBudget) {
			for (int i = 0; i < 16; ++i) {
				Pause();
			}
			result = m_graphics.device.getFenceStatus(m_transfer_fence);
			if (result != vk::Result::eNotReady) {
				break;
			}
		}
	}
	if (result == vk::Result::eNotReady) {
		uint64_t poll_ns = MinPollNs;
		for (;;) {
			m_scheduler.Context().GetGpu().ProcessReadbacks();
			result = m_graphics.device.waitForFences(1, &m_transfer_fence, VK_TRUE, poll_ns);
			if (result != vk::Result::eTimeout) {
				break;
			}
			poll_ns = std::min(poll_ns * 2, MaxPollNs);
		}
	}
	RequireVulkanSuccess(result, "wait for readback");
	const auto waited = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                              std::chrono::steady_clock::now() - start)
	                                              .count());
	PerfDiag::RecordWait(PerfDiag::CurrentWaitReason(), waited);
	if (finished) {
		PerfDiag::RecordFinishedCopyWait(waited);
	}
}

bool BufferCache::SubmitTransferCommand(vk::CommandBuffer command, vk::Fence fence,
                                        uint64_t write_tick, uint64_t compute_tick,
                                        uint64_t* number) {
	const bool finished = m_scheduler.IsGraphicsDone(write_tick) &&
	                      (compute_tick == 0 || m_scheduler.IsFinished(compute_tick));
	auto       queue    = m_graphics.transfer_queue;
	if (finished && m_graphics.ready_transfer_queue != nullptr) {
		queue = m_graphics.ready_transfer_queue;
	}
	auto& stats = PerfDiag::GetStats();
	(finished ? stats.finished_copies : stats.unfinished_copies).fetch_add(1, std::memory_order_relaxed);
	const TransferSubmit submit {.queue   = queue,
	                             .command = command,
	                             .fence   = fence,
	                             .master  = m_scheduler.GetMasterSemaphore().Handle(),
	                             .tick    = write_tick,
	                             .compute = compute_tick != 0
	                                            ? m_scheduler.GetMasterSemaphore().ComputeHandle()
	                                            : vk::Semaphore {},
	                             .compute_tick = compute_tick,
	                             .submits = finished ? 0u : CommandRecorder::Submits()};
	if (number != nullptr && m_transfer_submits != nullptr) [[likely]] {
		*number = m_transfer_submits->Add(submit);
	} else {
		TransferSubmits::Submit(m_graphics, submit);
	}
	return finished;
}

bool BufferCache::HasLanded(const GuestTransfer& transfer) const {
	if (m_transfer_submits != nullptr && !m_transfer_submits->IsMade(transfer.submit)) {
		return false;
	}
	const auto status = m_graphics.device.getFenceStatus(transfer.fence);
	if (status == vk::Result::eNotReady) {
		return false;
	}
	RequireVulkanSuccess(status, "poll guest readback");
	return true;
}

void BufferCache::WaitLanded(const GuestTransfer& transfer) const {
	if (m_transfer_submits != nullptr) {
		m_transfer_submits->Wait(transfer.submit);
	}
	RequireVulkanSuccess(
	    m_graphics.device.waitForFences(1, &transfer.fence, VK_TRUE, UINT64_MAX),
	    "wait for guest readback");
}

bool BufferCache::IsUnused(const GuestTransfer& slot) const {
	// The transfers of a batch use the fence and the commands of its first slot.
	return std::ranges::none_of(m_guest_transfers, [&](const GuestTransfer& transfer) {
		return (transfer.busy || transfer.waiters != 0) &&
		       (&transfer == &slot || transfer.fence == slot.own_fence);
	});
}

BufferCache::GuestTransfer* BufferCache::SubmitGuestTransfer(const Buffer& buffer, uint64_t start,
                                                             uint64_t size, uint64_t write_tick) {
	auto* transfer = RecordGuestTransfer(buffer, start, size, write_tick, nullptr);
	if (transfer != nullptr) {
		SubmitGuestTransfers(*transfer);
	}
	return transfer;
}

BufferCache::GuestTransfer* BufferCache::RecordGuestTransfer(const Buffer& buffer, uint64_t start,
                                                             uint64_t size, uint64_t write_tick,
                                                             GuestTransfer* batch) {
	const auto slot = std::ranges::find_if(
	    m_guest_transfers, [&](const GuestTransfer& transfer) { return IsUnused(transfer); });
	if (slot == m_guest_transfers.end() || size > DownloadWindowSize) {
		return nullptr;
	}
	// A waiting thread may have finished the slot's last transfer before its list noticed.
	std::erase(m_hot_transfers, &*slot);
	std::erase(m_polled_readbacks, &*slot);
	slot->ranges.clear();
	m_memory_tracker.ForEachDownloadRange<false>(
	    start, size, [&](uint64_t address, uint64_t bytes) noexcept {
		    m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t begin, uint64_t end) {
			    slot->ranges.emplace_back(begin, end);
		    });
	    });
	if (slot->ranges.empty()) {
		return nullptr;
	}
	if (slot->staging == nullptr) {
		slot->staging = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::Download, 0,
		                                         vk::BufferUsageFlagBits::eTransferDst,
		                                         DownloadWindowSize);
		const vk::CommandBufferAllocateInfo command_info {
		    .commandPool        = m_transfer_pool,
		    .level              = vk::CommandBufferLevel::ePrimary,
		    .commandBufferCount = 1};
		RequireVulkanSuccess(
		    m_graphics.device.allocateCommandBuffers(&command_info, &slot->command),
		    "allocate guest readback commands");
		const vk::FenceCreateInfo fence_info {};
		RequireVulkanSuccess(m_graphics.device.createFence(&fence_info, nullptr, &slot->own_fence),
		                     "create guest readback fence");
	}
	slot->start = start;
	slot->size  = size;
	slot->tick  = write_tick;
	// The span may hold older writes of the compute queue, which later ticks do not wait for.
	slot->compute_tick = PendingComputeTick(start, size);
	slot->first = slot->ranges.front().first;
	slot->floor = m_scheduler.CurrentTick();
	// One copy of the whole span is cheaper than one per island; only the islands are published.
	// Graphics work recorded later may write the span during the copy. Validation reports that
	// race, but it is harmless: FinishGuestTransfer drops a span the GPU rewrote, and other
	// writes there are uploads into bytes it does not publish.
	const auto          span = slot->ranges.back().second - slot->first;
	const vk::BufferCopy copy {buffer.Offset(slot->first), 0, span};
	if (batch == nullptr) {
		batch = &*slot;
		const vk::CommandBufferBeginInfo begin {
		    .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
		RequireVulkanSuccess(slot->command.begin(&begin), "begin guest readback commands");
	}
	batch->command.copyBuffer(buffer.Handle(), slot->staging->Handle(), 1, &copy);
	slot->fence = batch->own_fence;
	slot->busy  = true;
	return &*slot;
}

void BufferCache::SubmitGuestTransfers(GuestTransfer& batch) {
	const vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                                 .dstAccessMask = vk::AccessFlagBits::eHostRead};
	batch.command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                              vk::PipelineStageFlagBits::eHost, {}, 1, &barrier, 0, nullptr, 0,
	                              nullptr);
	RequireVulkanSuccess(batch.command.end(), "end guest readback commands");
	uint64_t   number   = 0;
	uint64_t   compute_tick = 0;
	for (const auto& transfer: m_guest_transfers) {
		if (transfer.busy && transfer.fence == batch.fence) {
			compute_tick = std::max(compute_tick, transfer.compute_tick);
		}
	}
	const bool finished =
	    SubmitTransferCommand(batch.command, batch.fence, batch.tick, compute_tick, &number);
	for (auto& transfer: m_guest_transfers) {
		if (transfer.busy && transfer.fence == batch.fence) {
			transfer.finished = finished;
			transfer.submit   = number;
		}
	}
}

void BufferCache::FinishGuestTransfer(GuestTransfer& transfer) {
	if (TransferSubmits::Checks() && !HasLanded(transfer)) [[unlikely]] {
		if (PerfDiag::GetStats().transfer_wrong.fetch_add(1, std::memory_order_relaxed) < 8) {
			std::fprintf(stderr, "TRANSFER_CHECK WRONG: a copy of 0x%016" PRIx64 " was used before it landed\n",
			             transfer.start);
		}
	}
	transfer.busy = false;
	RangeSet   rewritten;
	const auto add = [&rewritten](uint64_t begin, uint64_t end) { rewritten.Add(begin, end - begin); };
	m_unstamped_writes.ForEachInRange(transfer.start, transfer.size, add);
	for (auto batch = m_write_log.rbegin();
	     batch != m_write_log.rend() && batch->tick >= transfer.floor; ++batch) {
		batch->ranges.ForEachInRange(transfer.start, transfer.size, add);
	}
	RangeSet pages;
	for (const auto& [begin, end]: transfer.ranges) {
		for (auto page = Common::AlignDown(begin, TRACKER_PAGE_SIZE); page < end;
		     page += TRACKER_PAGE_SIZE) {
			// A page without GPU-written bytes is open, or a download in progress will open it.
			if (!rewritten.Intersects(page, TRACKER_PAGE_SIZE) &&
			    m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
				pages.Add(page, TRACKER_PAGE_SIZE);
			}
		}
	}
	if (pages.Empty()) {
		return;
	}
	// Older write-backs over the range publish first. The copy waited for its tick on the card, so the last
	// tick seen done here can still be an earlier one.
	m_scheduler.WaitPriorityOperations(transfer.tick);
	m_texture_cache.WaitImageDownloads(transfer.start, transfer.size);
	transfer.staging->Invalidate(0, transfer.ranges.back().second - transfer.first);
	uint64_t bytes = 0;
	pages.ForEach([&](uint64_t first, uint64_t last) {
		// Bytes no longer GPU-written here were published or stored by the CPU meanwhile.
		m_gpu_modified_ranges.ForEachInRange(first, last - first, [&](uint64_t begin, uint64_t end) {
			PublishDownload(begin, transfer.staging->Mapped().data() + (begin - transfer.first),
			                end - begin);
			bytes += end - begin;
		});
		m_gpu_modified_ranges.Subtract(first, last - first);
		ForgetColorMetadataChecks(first, last - first);
		std::atomic_thread_fence(std::memory_order_release);
		UnmarkGpuModified(first, last - first);
	});
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, bytes);
	PerfDiag::RecordDownload(PerfDiag::CurrentWaitReason(), bytes);
}

bool BufferCache::HasImageDownloadOrWriteBack(uint64_t vaddr, uint64_t size) const {
	const auto overlaps = [&](const auto& entry) {
		return entry.range.address < vaddr + size && vaddr < entry.range.End();
	};
	return std::ranges::any_of(m_texture_cache.m_image_downloads, overlaps) ||
	       std::ranges::any_of(m_texture_cache.m_write_backs, overlaps);
}

bool BufferCache::LoadInPlace(uint64_t vaddr, void* data, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		return false;
	}
	// Hold m_write_back_mutex across both the pending check and the backing read so no image
	// download or write-back lands concurrently with the load.
	std::scoped_lock lock {m_texture_cache.m_write_back_mutex};
	return !HasImageDownloadOrWriteBack(vaddr, size) &&
	       m_gpu_modified_ranges.Load(
	           vaddr, size, [&](uint64_t page) { return IsRegionGpuModified(page, 1); },
	           [&] {
		           return m_scheduler.Context().IsMapped(vaddr, size) &&
		                  LibKernel::Memory::TryReadBacking(vaddr, data, size);
	           });
}

bool BufferCache::StoreInPlace(uint64_t vaddr, const void* data, uint64_t size) {
	// An older image download would land on top of the store, also one that began during it.
	if (m_texture_cache.HasPendingImageDownload(vaddr, size)) [[unlikely]] {
		return false;
	}
	if (m_before_host_store_hook != nullptr) [[unlikely]] {
		m_before_host_store_hook(vaddr);
	}
	// The mapping is checked under the same lock DropHostStores takes once it is gone.
	return m_host_stores.Store(vaddr, size, [&] {
		return m_scheduler.Context().IsMapped(vaddr, size) &&
		       LibKernel::Memory::TryWriteBacking(vaddr, data, size);
	}) && !m_texture_cache.LandsOnStore(vaddr, size);
}

bool BufferCache::FillInPlace(uint64_t vaddr, uint8_t value, uint64_t size) {
	if (m_texture_cache.HasPendingImageDownload(vaddr, size)) [[unlikely]] {
		return false;
	}
	return m_host_stores.Store(vaddr, size, [&] {
		return m_scheduler.Context().IsMapped(vaddr, size) &&
		       LibKernel::Memory::TryFillBacking(vaddr, value, size);
	}) && !m_texture_cache.LandsOnStore(vaddr, size);
}

bool BufferCache::GpuWritesFinished(uint64_t vaddr) {
	return m_scheduler.IsFree(m_write_ticks.Latest(vaddr));
}

void BufferCache::CopyHostStores() {
	std::vector<vk::BufferCopy> copies;
	std::vector<BufferUpload>   uploads;
	uint64_t                    total_size = 0;
	const auto                  stores     = m_host_stores.Take();
	stores.ForEach([&](uint64_t begin, uint64_t end) {
		if (PerfDiag::g_enabled) {
			PerfDiag::RecordHostStore(begin, m_gpu_modified_ranges.Intersects(begin, end - begin));
		}
		m_gpu_modified_ranges.Subtract(begin, end - begin);
		ForgetColorMetadataChecks(begin, end - begin);
		auto it = m_buffers.upper_bound(begin);
		if (it != m_buffers.begin()) {
			--it;
		}
		for (; it != m_buffers.end() && it->first < end; ++it) {
			auto&      buffer = m_slot_buffers[it->second];
			const auto first  = std::max(buffer.CpuAddress(), begin);
			const auto last   = std::min(buffer.CpuAddress() + buffer.Size(), end);
			if (first < last) {
				if (uploads.empty() || uploads.back().buffer != &buffer) {
					uploads.push_back({&buffer, 0});
				}
				copies.emplace_back(total_size, buffer.Offset(first), last - first);
				uploads.back().end = copies.size();
				total_size += last - first;
			}
		}
		for (auto page = Common::AlignDown(begin, TRACKER_PAGE_SIZE); page < end;
		     page += TRACKER_PAGE_SIZE) {
			m_stored_pages.Add(page, TRACKER_PAGE_SIZE);
			// Nothing is left to download, so a fault on the page would never be resolved.
			if (!m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
				std::atomic_thread_fence(std::memory_order_release);
				UnmarkGpuModified(page, TRACKER_PAGE_SIZE);
			}
		}
	});
	PerfDiag::GetStats().host_store_copies.fetch_add(copies.size(), std::memory_order_relaxed);
	UploadCopies(uploads, copies, total_size);
	// Only now: an image read from a buffer before this copy lacks the stores.
	stores.ForEach([&](uint64_t begin, uint64_t end) {
		m_texture_cache.InvalidateMemory(begin, end - begin);
		m_scheduler.Context().GetImageHeap().InvalidateMemory(begin, end - begin);
	});
}

void BufferCache::ExpectUnwritten(uint64_t vaddr, uint64_t size) {
	m_expected_unwritten.Add(vaddr, size);
}

void BufferCache::PublishDownload(uint64_t vaddr, const uint8_t* data, uint64_t size) {
	m_host_stores.Publish(vaddr, size, [&](uint64_t begin, uint64_t end) {
		if (!m_expected_unwritten.Empty()) [[unlikely]] {
			m_expected_unwritten.ForEachInRange(begin, end - begin, [&](uint64_t first, uint64_t last) {
				std::vector<uint8_t> now(last - first);
				if (LibKernel::Memory::TryReadBacking(first, now.data(), now.size()) &&
				    std::memcmp(now.data(), data + (first - vaddr), now.size()) != 0 && m_wrong_parts++ < 8) {
					Log::WriteToConsoleAndLog(fmt::format(
					    "KYTY_WRITTEN_PARTS: a shader wrote to 0x{:x}-0x{:x}, which it should not\n", first, last));
				}
			});
		}
		LibKernel::Memory::WriteBacking(begin, data + (begin - vaddr), end - begin);
	});
}

void BufferCache::WaitGuestTransfers() {
	for (const auto& transfer: m_guest_transfers) {
		// The writes a transfer waits for precede its buffer's deletion, so a transfer that still
		// waits reads another buffer.
		if (transfer.busy && m_scheduler.IsFree(transfer.tick)) {
			WaitLanded(transfer);
		}
	}
}

bool BufferCache::IsHeldUp(const GuestTransfer& transfer) {
	const bool held_up =
	    m_graphics.ready_transfer_queue != nullptr && transfer.busy && !transfer.finished &&
	    m_scheduler.IsGraphicsDone(transfer.tick) &&
	    (transfer.compute_tick == 0 || m_scheduler.IsFinished(transfer.compute_tick)) &&
	    (m_transfer_submits == nullptr || m_transfer_submits->IsMade(transfer.submit)) &&
	    !HasLanded(transfer);
	if (held_up) {
		PerfDiag::GetStats().held_up_copies.fetch_add(1, std::memory_order_relaxed);
	}
	return held_up;
}

BufferCache::GuestTransfer* BufferCache::FindGuestTransfer(uint64_t page) {
	for (auto& transfer: m_guest_transfers) {
		if (!transfer.busy || page < transfer.start || page - transfer.start >= transfer.size ||
		    std::ranges::none_of(transfer.ranges, [&](const auto& range) {
			    return range.first < page + TRACKER_PAGE_SIZE && page < range.second;
		    })) {
			continue;
		}
		bool rewritten = m_unstamped_writes.Intersects(page, TRACKER_PAGE_SIZE);
		for (auto batch = m_write_log.rbegin();
		     !rewritten && batch != m_write_log.rend() && batch->tick >= transfer.floor; ++batch) {
			rewritten = batch->ranges.Intersects(page, TRACKER_PAGE_SIZE);
		}
		if (!rewritten && !IsHeldUp(transfer)) {
			return &transfer;
		}
	}
	return nullptr;
}

bool BufferCache::CanReadInsidePacket(uint64_t vaddr, uint64_t size) {
	const auto  first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto  bytes = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - first;
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner == nullptr || IsBufferInvalid(*owner) ||
	    !m_slot_buffers[*owner].IsInBounds(vaddr, size)) {
		return false; // The packet can hold references to buffers.
	}
	if (!IsRegionGpuModified(vaddr, size)) {
		return true;
	}
	// Pages without GPU-written bytes belong to the download the GPU thread waits for. Bytes of
	// this packet or of recorded commands would need a submission.
	return bytes == TRACKER_PAGE_SIZE && m_gpu_modified_ranges.Intersects(first, bytes) &&
	       PendingWriteTick(first, bytes) != m_scheduler.CurrentTick() &&
	       (FindGuestTransfer(first) != nullptr ||
	        std::ranges::any_of(m_guest_transfers, [&](const GuestTransfer& transfer) {
		        return IsUnused(transfer);
	        }));
}

template <BufferCache::DownloadMode mode>
bool BufferCache::DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size,
                                       uint64_t write_tick) {
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size     = 0;
	const auto                  buffer_address = buffer.CpuAddress();
	const auto                  compute_tick   = PendingComputeTick(vaddr, size);
	m_memory_tracker.ForEachDownloadRange<false>(
	    vaddr, size, [&](uint64_t address, uint64_t bytes) noexcept {
		    m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges.Ranges(), address, bytes,
		                                           "buffer download");
		    m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t start, uint64_t end) {
			    copies.emplace_back(start - buffer_address, total_size, end - start);
			    // Start each packed range on its own 64-byte cache line.
			    total_size += Common::AlignUp(end - start, 64);
		    });
		    // Ranges leave m_gpu_modified_ranges before PublishDownload and
		    // UnmarkRegionAsGpuModified run. Safe with GpuRanges::Load Rule 2 only because whole
		    // TRACKER_PAGE_SIZE-aligned pages are subtracted here and the GPU thread is the sole
		    // writer of m_gpu_modified_ranges and adds no range to these still-closed pages until
		    // the unmark finishes.
		    m_gpu_modified_ranges.Subtract(address, bytes);
		    ForgetColorMetadataChecks(address, bytes);
	    });
	if (copies.empty()) {
		return false;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, total_size);
	PerfDiag::RecordDownload(PerfDiag::CurrentWaitReason(), total_size);

	auto download = m_download_buffer.MapDownload(total_size, 64);
	for (auto& copy: copies) {
		copy.dstOffset += download.offset;
	}

	const auto publish_ranges = [this, total_size, buffer_address](const auto& source,
	                                                               const auto& ranges) {
		source.buffer->Invalidate(source.offset, total_size);
		for (const auto& copy: ranges) {
			PublishDownload(buffer_address + copy.srcOffset,
			                source.mapped + (copy.dstOffset - source.offset), copy.size);
		}
	};
	if constexpr (mode == DownloadMode::Transfer) {
		SubmitTransfer(buffer, download, copies, total_size, write_tick, compute_tick);
		// Older write-backs over the range publish first.
		m_scheduler.WaitPriorityOperations(write_tick);
		m_texture_cache.WaitImageDownloads(vaddr, size);
		publish_ranges(download, copies);
		return true;
	}

	if (compute_tick != 0 || m_scheduler.RecordsCompute()) {
		m_scheduler.WaitForCompute(PerfDiag::AsyncWait::Copy);
	}
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.Handle();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = buffer.Handle();
	before.offset              = 0;
	before.size                = buffer.Size();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1, &before, 0,
	                       nullptr);
	GpuTimer::Note(GpuTimer::BufferCopy);
	native.copyBuffer(buffer.Handle(), download.buffer->Handle(),
	                  static_cast<uint32_t>(copies.size()), copies.data());

	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	after.buffer        = download.buffer->Handle();
	after.offset        = download.offset;
	after.size          = total_size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands |
	                           vk::PipelineStageFlagBits::eHost,
	                       {}, 0, nullptr, 1, &after, 0, nullptr);
	auto publish = [publish_ranges, copies = std::move(copies), download = std::move(download)] {
		publish_ranges(download, copies);
	};
	if constexpr (mode == DownloadMode::Async) {
		m_scheduler.DeferPriorityOperation(std::move(publish));
	} else {
		PerfDiag::ScopedWaitReasonIfUnknown scope(PerfDiag::WaitReason::ReadbackOther);
		const auto tick = m_scheduler.CurrentTick();
		m_scheduler.WaitFinished(tick);
		m_scheduler.WaitPriorityOperations(tick);
		publish();
	}
	return true;
}

BufferCache::BufferCache(GraphicContext& graphics, CommandScheduler& scheduler,
                         PageManager& page_manager, TextureCache& texture_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_fault_manager(graphics, scheduler, *this),
      m_gds_buffer(graphics, scheduler, MemoryUsage::Stream, 0, AllFlags, GdsBufferSize),
      m_bda_pagetable_buffer(
          graphics.sparse_buffers_enabled
              ? Buffer(graphics, scheduler, AllFlags, BDA_PAGETABLE_SIZE)
              : Buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags,
                       BDA_PAGETABLE_SIZE)),
      m_memory_tracker(page_manager),
      m_staging_buffer(graphics, scheduler, MemoryUsage::Upload, 256 * MiB),
      m_stream_buffer(graphics, scheduler, MemoryUsage::Stream, 64 * MiB),
      m_download_buffer(graphics, scheduler, MemoryUsage::Download, 64 * MiB),
      m_device_buffer(std::make_unique<StreamBuffer>(graphics, scheduler, MemoryUsage::DeviceLocal,
                                                     16 * MiB)),
      m_texture_cache(texture_cache) {
	std::memset(m_gds_buffer.Mapped().data(), 0, static_cast<size_t>(m_gds_buffer.Size()));
	m_gds_buffer.Flush(0, m_gds_buffer.Size());
	SetVulkanObjectNameF(m_graphics.device, m_bda_pagetable_buffer.Handle(),
	                     "BDA Page Table Buffer");
	m_scheduler.BeginCommand();
	auto* fault_buffer = m_fault_manager.GetFaultBuffer();
	fault_buffer->Fill(0, fault_buffer->Size(), 0);
	if (m_graphics.sparse_buffers_enabled) {
		m_bda_backing.resize(BDA_PAGETABLE_SIZE / BDA_BACKING_SIZE);
		const vk::FenceCreateInfo fence_info {};
		RequireVulkanSuccess(
		    m_graphics.device.createFence(&fence_info, nullptr, &m_bda_bind_fence),
		    "create BDA page table fence");
	} else {
		m_bda_pagetable_buffer.Fill(0, m_bda_pagetable_buffer.Size(), 0);
	}
	if (m_graphics.transfer_queue != nullptr) {
		const vk::CommandPoolCreateInfo pool_info {
		    .flags            = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
		    .queueFamilyIndex = m_graphics.transfer_queue_family};
		RequireVulkanSuccess(
		    m_graphics.device.createCommandPool(&pool_info, nullptr, &m_transfer_pool),
		    "create readback command pool");
		const vk::CommandBufferAllocateInfo command_info {
		    .commandPool        = m_transfer_pool,
		    .level              = vk::CommandBufferLevel::ePrimary,
		    .commandBufferCount = 1};
		RequireVulkanSuccess(
		    m_graphics.device.allocateCommandBuffers(&command_info, &m_transfer_command),
		    "allocate readback commands");
		const vk::FenceCreateInfo fence_info {};
		RequireVulkanSuccess(
		    m_graphics.device.createFence(&fence_info, nullptr, &m_transfer_fence),
		    "create readback fence");
		m_transfer_submits = TransferSubmits::Create(m_graphics);
	}
	const auto null_id =
	    m_slot_buffers.insert(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 16);
	EXIT_IF(null_id != NULL_BUFFER_ID);
	SetVulkanObjectNameF(m_graphics.device, GetBuffer(null_id).Handle(), "Kyty.NullBuffer");
	if (!m_graphics.CanReportMemoryUsage()) {
		return;
	}
	constexpr int64_t GiB              = 1024ll * 1024 * 1024;
	constexpr int64_t target_threshold = 8 * GiB;
	const auto        budget =
	    static_cast<int64_t>(std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
	const auto threshold = std::min(budget, target_threshold);
	const auto expected  = std::min(budget - 6 * threshold / 10, budget - GiB);
	const auto critical  = std::min(budget - 2 * threshold / 10, budget - GiB / 2);
	m_trigger_gc_memory  = static_cast<uint64_t>(std::max<int64_t>(expected, GiB));
	m_critical_gc_memory = static_cast<uint64_t>(std::max<int64_t>(critical, 2 * GiB));
}

BufferCache::~BufferCache() {
	WaitGuestTransfers();
	m_transfer_submits.reset();
	if (!m_gpu_modified_ranges.Empty()) {
		EXIT("BufferCache: destroyed with pending GPU-modified ranges\n");
	}
	for (const auto& [vaddr, id]: m_buffers) {
		(void)vaddr;
		const auto& buffer = m_slot_buffers[id];
		if (m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size())) {
			EXIT("BufferCache: destroyed with GPU-modified buffer\n");
		}
	}
	m_graphics.device.destroyFence(m_bda_bind_fence, nullptr);
	m_graphics.device.destroyFence(m_transfer_fence, nullptr);
	for (const auto& transfer: m_guest_transfers) {
		m_graphics.device.destroyFence(transfer.own_fence, nullptr);
	}
	m_graphics.device.destroyCommandPool(m_transfer_pool, nullptr);
	for (const auto backing: m_bda_backing) {
		vmaFreeMemory(m_graphics.allocator, backing);
	}
}

void BufferCache::InvalidateMemory(uint64_t vaddr, uint64_t size) {
	InvalidateRange(vaddr, size, [this, vaddr, size](bool) { QueueBdaSync(vaddr, size); });
}

template <typename Queue>
void BufferCache::InvalidateRange(uint64_t vaddr, uint64_t size, Queue&& queue) {
	bool flushed = false;
	// Queued before the pages open: another thread could store to an open page and submit work
	// before this one goes on. And after a readback, which only queues it on the GPU thread.
	m_memory_tracker.InvalidateRegion(
	    vaddr, size,
	    [this, vaddr, size, &flushed] {
		    PerfDiag::ScopedWaitReasonIfUnknown scope(PerfDiag::WaitReason::ReadbackGuestWrite);
		    ReadMemory(vaddr, size, true);
		    flushed = true;
	    },
	    queue);
	queue(flushed);
}

void BufferCache::HandleWriteFault(uint64_t vaddr, uint64_t size) {
	const auto page  = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto bytes = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - page;
	InvalidateRange(vaddr, size, [this, page, bytes](bool in_buffer) {
		std::lock_guard lock(m_bda_sync_mutex);
		m_bda_sync.Add(page, bytes);
		if (in_buffer) {
			m_faulted_pages.Add(page, bytes);
		}
	});
}

RangeSet BufferCache::TakeFaultedPages() {
	std::lock_guard lock(m_bda_sync_mutex);
	return std::exchange(m_faulted_pages, {});
}

void BufferCache::CloseAhead(uint64_t vaddr, uint64_t size) {
	m_memory_tracker.CloseCpuModified(vaddr, size);
}

void BufferCache::NoteOwnStore(uint64_t vaddr, uint64_t size) {
	m_memory_tracker.MarkRegionAsStored(
	    vaddr, size, [this](uint64_t addr, uint64_t bytes) { QueueBdaSync(addr, bytes); });
}

bool BufferCache::TryOpenPageForWrites(uint64_t page) {
	return m_memory_tracker.TryInvalidateCpuRegion(
	    page, TRACKER_PAGE_SIZE, [this, page](bool in_buffer) {
		    std::lock_guard lock(m_bda_sync_mutex);
		    m_bda_sync.Add(page, TRACKER_PAGE_SIZE);
		    if (in_buffer) {
			    m_faulted_pages.Add(page, TRACKER_PAGE_SIZE);
		    }
	    });
}

void BufferCache::ForgetClosedPages(uint64_t vaddr, uint64_t size) {
	if (size != 0) {
		std::lock_guard lock(m_bda_sync_mutex);
		m_faulted_pages.Subtract(vaddr, size);
	}
	m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
}

void BufferCache::ReadMemory(uint64_t vaddr, uint64_t size, bool is_write) {
	if (!GuestGpu::IsGpuThread() && CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported buffer readback from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	const auto reason = PerfDiag::CurrentWaitReason();
	// Another thread waits for writes and copies itself, so the GPU thread keeps recording. The
	// last attempt blocks the GPU thread, which ends a race with writes that never stop.
	constexpr uint32_t MaxDeferrals = 64;
	const bool         other_thread =
	    m_graphics.transfer_queue != nullptr && !GuestGpu::IsGpuThread();
	GuestWait wait;
	for (uint32_t attempt = 0;; ++attempt) {
		bool       done      = false;
		const bool may_defer = other_thread && attempt < MaxDeferrals;
		m_scheduler.Context().GetGpu().SendReadbackSync([&](bool inside_packet) {
			PerfDiag::ScopedWaitReason scope(reason);
			if (other_thread && !inside_packet) {
				(void)StampGpuWrites();
			}
			if (wait.transfer != nullptr) {
				if (wait.transfer->busy) {
					FinishGuestTransfer(*wait.transfer);
				}
				wait.transfer->waiters--;
			}
			wait = {};
			if (inside_packet) {
				if (!may_defer || !CanReadInsidePacket(vaddr, size)) {
					return false;
				}
				PerfDiag::GetStats().readbacks_inside.fetch_add(1, std::memory_order_relaxed);
			}
			done = ReadMemoryOnGpuThread(vaddr, size, is_write, may_defer ? &wait : nullptr);
			return true;
		});
		if (done) {
			return;
		}
		PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::GuestOffGpuThread);
		if (wait.transfer != nullptr) {
			const auto start = std::chrono::steady_clock::now();
			WaitLanded(*wait.transfer);
			const auto waited =
			    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
			                              std::chrono::steady_clock::now() - start)
			                              .count());
			PerfDiag::RecordWait(wait.unwritten ? PerfDiag::WaitReason::GuestOffGpuThread
			                                    : PerfDiag::WaitReason::GuestCopyOffGpuThread,
			                     waited);
			if (!wait.unwritten) {
				PerfDiag::RecordFinishedCopyWait(waited);
			}
		} else {
			m_scheduler.GetMasterSemaphore().WaitFinished(wait.tick);
		}
	}
}

bool BufferCache::ReadMemoryOnGpuThread(uint64_t vaddr, uint64_t size, bool is_write,
                                        GuestWait* wait) {
	if (is_write && !IsRegionRegistered(vaddr, size)) {
		return true;
	}
	auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
	if (IsRegionGpuModified(vaddr, size)) {
		if (m_stored_pages.Intersects(vaddr, size)) {
			PerfDiag::GetStats().host_store_reads.fetch_add(1, std::memory_order_relaxed);
		}
		const auto buffer_end = buffer.CpuAddress() + buffer.Size();
		auto       start =
		    std::max(Common::AlignDown(vaddr, DownloadWindowSize), buffer.CpuAddress());
		auto end = std::min(std::max(start + DownloadWindowSize, vaddr + size), buffer_end);
		auto tick = m_graphics.transfer_queue != nullptr ? PendingWriteTick(start, end - start)
		                                                 : m_scheduler.CurrentTick();
		if (tick != 0 && m_graphics.transfer_queue != nullptr) {
			// Leave out neighbours that would delay the requested pages.
			const auto first     = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
			const auto last      = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
			const auto requested = PendingWriteTick(first, last - first);
			// Another thread can note these writes as finished meanwhile, so the ticks may never be equal.
			for (auto window = DownloadWindowSize / 2; tick > requested && window >= TRACKER_PAGE_SIZE;
			     window /= 2) {
				start = std::max(Common::AlignDown(vaddr, window), buffer.CpuAddress());
				end   = std::min(std::max(start + window, last), buffer_end);
				if (window <= TRACKER_PAGE_SIZE) {
					start = first;
					end   = last;
				}
				tick = PendingWriteTick(start, end - start);
			}
		}
		if (wait != nullptr && CopyHotPagesEnabled()) {
			m_hot_pages.NoteWait(Common::AlignDown(vaddr, TRACKER_PAGE_SIZE), m_gc_tick);
		}
		const bool recording = tick == m_scheduler.CurrentTick();
		const bool pending   = tick != 0 && !m_scheduler.IsFinished(tick);
		// Of the graphics queue: the copy waits for the compute queue by a tick of its own.
		const auto known     = m_scheduler.GetMasterSemaphore().KnownGraphicsTick();
		if (wait != nullptr) {
			if (!m_gpu_modified_ranges.Intersects(vaddr, size)) {
				PerfDiag::GetStats().readbacks_beside.fetch_add(1, std::memory_order_relaxed);
			}
			if (recording) {
				PerfDiag::GetStats().readbacks_recorded.fetch_add(1, std::memory_order_relaxed);
				m_scheduler.Flush();
			}
			// The copy waits on the GPU for the writes, so the thread comes back only once.
			wait->transfer = FindGuestTransfer(Common::AlignDown(vaddr, TRACKER_PAGE_SIZE));
			if (wait->transfer != nullptr) {
				PerfDiag::GetStats().readbacks_joined.fetch_add(1, std::memory_order_relaxed);
			} else {
				wait->transfer =
				    SubmitGuestTransfer(buffer, start, end - start, std::max(tick, known));
			}
			if (wait->transfer != nullptr) {
				PerfDiag::RecordReadback(pending ? PerfDiag::ReadbackPath::Deferred
				                                 : PerfDiag::ReadbackPath::GuestTransfer);
				PerfDiag::RecordReadbackSite(vaddr);
				wait->transfer->waiters++;
				wait->unwritten = pending;
				return false;
			}
			if (pending) {
				wait->tick = tick;
				return false;
			}
		} else if (pending && m_graphics.transfer_queue != nullptr) {
			const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
			m_awaited_pages.Add(first, Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - first);
		}
		PerfDiag::RecordReadback(recording ? PerfDiag::ReadbackPath::Drain
		                         : pending ? PerfDiag::ReadbackPath::TransferPending
		                                   : PerfDiag::ReadbackPath::TransferReady);
		PerfDiag::RecordReadbackSite(vaddr);
		const bool downloaded =
		    recording ? DownloadBufferMemory<DownloadMode::Sync>(buffer, start, end - start)
		              : DownloadBufferMemory<DownloadMode::Transfer>(buffer, start, end - start,
		                                                             std::max(tick, known));
		if (downloaded) {
			std::atomic_thread_fence(std::memory_order_release);
			UnmarkGpuModified(start, end - start);
		}
	}
	if (is_write) {
		m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
		QueueBdaSync(vaddr, size);
	}
	return true;
}

bool BufferCache::HasUnfinishedWrites(uint64_t vaddr, uint64_t size) {
	m_scheduler.GetMasterSemaphore().Refresh();
	const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	return PendingWriteTick(first, Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - first) != 0;
}

bool FastReadbackPolls() {
	static const bool enabled = [] {
		const auto* value = std::getenv("KYTY_FAST_POLLS");
		return value == nullptr || value[0] != '0';
	}();
	return enabled;
}

bool BufferCache::FinishPolledReadbacks() {
	return std::erase_if(m_polled_readbacks, [&](GuestTransfer* transfer) {
		if (transfer->busy) {
			if (!HasLanded(*transfer)) {
				return false;
			}
			FinishGuestTransfer(*transfer);
		}
		return true;
	}) != 0;
}

bool BufferCache::PollReadback(uint64_t vaddr, uint64_t size) {
	(void)FinishPolledReadbacks();
	if (!HasGpuDirtyBytes(vaddr, size)) {
		return true;
	}
	if (std::ranges::any_of(m_polled_readbacks, [&](const GuestTransfer* transfer) {
		    return transfer->start <= vaddr && vaddr + size <= transfer->start + transfer->size &&
		           !IsHeldUp(*transfer);
	    })) {
		return false;
	}
	// A copy of finished writes takes less time than suspending a queue. Half of the slots stay free
	// for other threads' readbacks.
	if (m_graphics.transfer_queue != nullptr &&
	    (!FastReadbackPolls() || HasUnfinishedWrites(vaddr, size)) &&
	    m_polled_readbacks.size() < m_guest_transfers.size() / 2) {
		const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		const auto bytes = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - first;
		const auto known = m_scheduler.GetMasterSemaphore().KnownGraphicsTick();
		const auto tick  = PendingWriteTick(first, bytes);
		if (tick == m_scheduler.CurrentTick()) {
			m_scheduler.Flush();
		}
		auto* transfer = SubmitGuestTransfer(m_slot_buffers[FindBuffer(vaddr, size)], first, bytes,
		                                     std::max(tick, known));
		if (transfer != nullptr) {
			m_polled_readbacks.push_back(transfer);
			return false;
		}
	}
	ReadMemory(vaddr, size);
	return true;
}

const BufferCache::PageLookup* BufferCache::FindPageLookup(uint64_t vaddr, uint64_t size) const {
	const auto  page   = vaddr >> CACHING_PAGEBITS;
	const auto& lookup = m_page_lookups[page % PAGE_LOOKUPS];
	// Buffers hold whole pages. An empty range wraps and is left to the full path's checks.
	return lookup.page == page && size - 1 < lookup.end - vaddr ? &lookup : nullptr;
}

void BufferCache::NoteLookup(uint64_t page, uint64_t end, BufferId id, uint64_t tick) noexcept {
	auto& lookup = m_page_lookups[page % PAGE_LOOKUPS];
	lookup.tick  = tick;
	if (lookup.page == page && lookup.end == end && lookup.id == id) [[likely]] {
		return;
	}
	const auto version = lookup.version;
	std::atomic_ref(lookup.version).store(version + 1u, std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	std::atomic_ref(lookup.page).store(page, std::memory_order_relaxed);
	std::atomic_ref(lookup.end).store(end, std::memory_order_relaxed);
	std::atomic_ref(lookup.id.index).store(id.index, std::memory_order_relaxed);
	std::atomic_ref(lookup.version).store(version + 2u, std::memory_order_release);
}

BufferId BufferCache::PeekBuffer(uint64_t vaddr, uint64_t size) noexcept {
	if (vaddr == 0) {
		return NULL_BUFFER_ID;
	}
	const auto page    = vaddr >> CACHING_PAGEBITS;
	auto&      lookup  = m_page_lookups[page % PAGE_LOOKUPS];
	const auto version = std::atomic_ref(lookup.version).load(std::memory_order_acquire);
	const bool same    = std::atomic_ref(lookup.page).load(std::memory_order_relaxed) == page;
	const auto end     = std::atomic_ref(lookup.end).load(std::memory_order_relaxed);
	const BufferId id {std::atomic_ref(lookup.id.index).load(std::memory_order_relaxed)};
	std::atomic_thread_fence(std::memory_order_acquire);
	const bool stable = (version & 1u) == 0 &&
	                    std::atomic_ref(lookup.version).load(std::memory_order_relaxed) == version;
	if (stable && same && size - 1 < end - vaddr) [[likely]] {
		return id;
	}
	// The slot holds another page. Buffers own whole pages, so one owner at both ends has the range.
	PageTable::PageRange pages {};
	if (!PageTable::TryGetPageRange(vaddr, size, pages)) {
		return {};
	}
	const auto owner = [this](size_t at) {
		auto* entry = m_page_table.Find(at);
		return entry != nullptr
		           ? BufferId {std::atomic_ref(entry->index).load(std::memory_order_relaxed)}
		           : BufferId {};
	};
	const auto found = owner(pages.first);
	return found && found == owner(pages.last_exclusive - 1) ? found : BufferId {};
}

BufferId BufferCache::FindBuffer(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0) {
		return NULL_BUFFER_ID;
	}
	if (const auto* lookup = FindPageLookup(vaddr, size); lookup != nullptr) [[likely]] {
		return lookup->id;
	}
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid buffer discovery request, addr=0x%016" PRIx64 " size=0x%016" PRIx64
		     "\n",
		     vaddr, size);
	}
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			// Small ranges the CPU writes get a copy in the stream ring, so ObtainBuffer never comes to
			// noting them, and no draw thread would ever find the buffers of a shader that reads one. A lookup
			// that ObtainBuffer used in this frame keeps its place.
			if (const auto page = vaddr >> CACHING_PAGEBITS; m_page_lookups[page % PAGE_LOOKUPS].tick != m_gc_tick) {
				NoteLookup(page, buffer.CpuAddress() + buffer.Size(), *owner, Untouched);
			}
			return *owner;
		}
	}
	return CreateBuffer(vaddr, size);
}

BufferCache::OverlapResult BufferCache::ResolveOverlaps(uint64_t vaddr, uint64_t size) {
	static constexpr int      StreamLeapThreshold = 16;
	static constexpr uint64_t StreamLeapSize      = CACHING_PAGESIZE * 128;

	auto       begin      = vaddr;
	auto       end        = vaddr + size;
	const auto find_first = [&](uint64_t address) {
		auto first = m_buffers.lower_bound(address);
		if (first != m_buffers.begin()) {
			const auto  previous = std::prev(first);
			const auto& buffer   = m_slot_buffers[previous->second];
			if (buffer.CpuAddress() + buffer.Size() > address) {
				first = previous;
			}
		}
		return first;
	};
	auto first           = find_first(begin);
	auto last            = first;
	int  stream_score    = 0;
	bool has_stream_leap = false;
	for (; last != m_buffers.end() && last->first < end; ++last) {
		const auto& buffer        = m_slot_buffers[last->second];
		const auto  buffer_begin  = buffer.CpuAddress();
		const auto  buffer_end    = buffer_begin + buffer.Size();
		const bool  expands_left  = buffer_begin < begin;
		const bool  expands_right = buffer_end > end;
		begin                     = std::min(begin, buffer_begin);
		end                       = std::max(end, buffer_end);
		if (!has_stream_leap && (stream_score += buffer.StreamScore()) > StreamLeapThreshold) {
			has_stream_leap = true;
			// Reserve space in the incoming stream's direction of growth.
			// The old buffer extending left of the request predicts growth to the right, and vice versa.
			if (expands_left) {
				end += std::min(StreamLeapSize, (vaddr < LOWER_ADDRESS_SIZE ? LOWER_ADDRESS_SIZE
				                                       : LibKernel::Memory::kExtendedMemoryBase +
				                                             LibKernel::Memory::kExtendedMemorySize) - end);
			}
			if (expands_right) {
				const auto minimum = vaddr < LOWER_ADDRESS_SIZE
				                         ? CACHING_PAGESIZE * 2
				                         : LibKernel::Memory::kExtendedMemoryBase;
				if (begin > minimum) {
					begin -= std::min(StreamLeapSize, begin - minimum);
				}
				first = find_first(begin);
				begin = std::min(begin, first->first);
			}
		}
	}
	return {first, last, begin, end, has_stream_leap};
}

void BufferCache::KeepForAddressReads(uint64_t vaddr, uint64_t size) {
	const auto id = FindBuffer(vaddr, size);
	if (id == NULL_BUFFER_ID) {
		return; // A null pointer. The null buffer has no place in the LRU list.
	}
	auto& buffer           = m_slot_buffers[id];
	buffer.read_by_address = true;
	TouchBuffer(buffer);
}

void BufferCache::ForgetAddressReads(uint64_t vaddr, uint64_t size) {
	for (auto it = m_buffers.lower_bound(vaddr); it != m_buffers.end() && it->first < vaddr + size;
	     ++it) {
		auto& buffer = m_slot_buffers[it->second];
		if (buffer.CpuAddress() + buffer.Size() <= vaddr + size) {
			buffer.read_by_address = false;
		}
	}
}

void BufferCache::JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score) {
	auto& new_buffer = m_slot_buffers[new_id];
	auto& overlap    = m_slot_buffers[overlap_id];
	if (accumulate_stream_score) {
		new_buffer.IncreaseStreamScore(overlap.StreamScore() + 1);
	}
	new_buffer.read_by_address |= overlap.read_by_address;
	new_buffer.CopyFrom(m_scheduler.Current(), overlap, 0,
	                    overlap.CpuAddress() - new_buffer.CpuAddress(), overlap.Size());
	{
		PerfDiag::ScopedWriter writer(PerfDiag::Writer::BufferMerge);
		NoteGpuWrite(overlap.CpuAddress(), overlap.Size());
	}
	DeleteBuffer(overlap_id);
}

BufferId BufferCache::CreateBuffer(uint64_t vaddr, uint64_t size) {
	const auto end = Common::AlignUp(vaddr + size, CACHING_PAGESIZE);
	vaddr = Common::AlignDown(vaddr, CACHING_PAGESIZE);
	size               = end - vaddr;
	// Before the copies out of the buffers it replaces, which those dispatches may write.
	m_scheduler.WaitForCompute(PerfDiag::AsyncWait::Table);
	const auto overlap = ResolveOverlaps(vaddr, size);

	const auto id = m_slot_buffers.insert(
	    m_graphics, m_scheduler, MemoryUsage::DeviceLocal, overlap.begin,
	    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, overlap.end - overlap.begin);
	const auto& buffer = m_slot_buffers[id];
	SetVulkanObjectNameF(m_graphics.device, buffer.Handle(),
	                     "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", overlap.begin,
	                     overlap.end - overlap.begin);
	for (auto it = overlap.first; it != overlap.last;) {
		const auto old_id = (it++)->second;
		JoinOverlap(id, old_id, !overlap.has_stream_leap);
	}
	Register(id);
	return id;
}

// Counts how many protection calls would be left if the pages that GPU writes close were closed in
// one sorted pass before the submission that contains the writes.
void BufferCache::RecordGpuClose(uint64_t vaddr, uint64_t size) {
	if (!PerfDiag::g_enabled) {
		return;
	}
	if (const auto tick = m_scheduler.CurrentTick(); tick != m_gpu_closes_tick) {
		uint64_t runs = 0;
		m_gpu_closes.ForEach([&](uint64_t, uint64_t) { runs++; });
		PerfDiag::GetStats().gpu_close_runs.fetch_add(runs, std::memory_order_relaxed);
		m_gpu_closes.Clear();
		m_gpu_closes_tick = tick;
	}
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	m_gpu_closes.Add(begin, Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - begin);
	PerfDiag::GetStats().gpu_closes.fetch_add(1, std::memory_order_relaxed);
}

bool BufferCache::SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size, bool is_written,
                                    bool is_texel_buffer) {
	if (is_written && !m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		RecordGpuClose(vaddr, size);
	}
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size = 0;
	struct UploadGuard {
		std::atomic<uint64_t>* seq;
		explicit UploadGuard(std::atomic<uint64_t>& s)
		    : seq(LibKernel::Memory::FastWritesMode() == 2 ? &s : nullptr) {
			if (seq != nullptr) [[unlikely]] {
				seq->fetch_add(1, std::memory_order_seq_cst);
			}
		}
		~UploadGuard() {
			if (seq != nullptr) [[unlikely]] {
				seq->fetch_add(1, std::memory_order_seq_cst);
			}
		}
	} guard {m_upload_seq};
	m_memory_tracker.ForEachUploadRange(
	    vaddr, size, is_written,
	    [&](uint64_t address, uint64_t bytes) noexcept {
		    copies.emplace_back(total_size, buffer.Offset(address), bytes);
		    total_size += bytes;
	    },
	    [&]() noexcept {
		    const BufferUpload upload {&buffer, copies.size()};
		    UploadCopies({&upload, 1}, copies, total_size);
	    });
	if (is_texel_buffer && !is_written) {
		return SynchronizeBufferFromImage(buffer, vaddr, size);
	}
	return false;
}

void BufferCache::EnterFrontTick() {
	if (const auto tick = m_scheduler.CurrentTick(); m_front_tick != tick) {
		m_front_tick = tick;
		m_in_place.Clear();
		m_front_writes.Clear();
		m_front_reads.Clear();
		m_bound_bytes.clear();
	}
}

bool BufferCache::WrittenInBuffer(uint64_t vaddr, uint64_t size) const {
	const auto tick = m_scheduler.CurrentTick();
	// Writes get their tick once they are recorded, as preparing them can submit.
	return m_unstamped_writes.Intersects(vaddr, size) ||
	       (!m_write_log.empty() && m_write_log.back().tick == tick &&
	        m_write_log.back().ranges.Intersects(vaddr, size)) ||
	       (m_front_tick == tick && m_in_place.Intersects(vaddr, size));
}

void BufferCache::NoteUploadInPlace(uint64_t vaddr, uint64_t size) {
	if (g_front_copies != 0) [[likely]] {
		EnterFrontTick();
		m_in_place.Add(vaddr, size);
	}
}

void BufferCache::NoteBoundBytes(uint64_t vaddr, uint64_t size) {
	// Larger ranges are often bound for a part of them, whose place is not known here.
	constexpr uint64_t MaxSize  = 16 * 1024;
	constexpr size_t   MaxCount = 2048;
	EnterFrontTick();
	if (size > MaxSize || m_bound_bytes.size() >= MaxCount || IsRegionGpuModified(vaddr, size)) {
		return;
	}
	std::vector<uint8_t> bytes(size);
	if (LibKernel::Memory::TryReadBacking(vaddr, bytes.data(), size)) {
		m_bound_bytes.push_back({vaddr, std::move(bytes)});
	}
}

void BufferCache::CheckBoundBytes(uint64_t vaddr, uint64_t size) {
	for (const auto& bound: m_bound_bytes) {
		const auto first = std::max(vaddr, bound.address);
		const auto last  = std::min(vaddr + size, bound.address + bound.bytes.size());
		if (first >= last) continue;
		std::vector<uint8_t> now(last - first);
		if (LibKernel::Memory::TryReadBacking(first, now.data(), now.size()) &&
		    std::memcmp(now.data(), bound.bytes.data() + (first - bound.address), now.size()) != 0) {
			PerfDiag::GetStats().front_wrong.fetch_add(1, std::memory_order_relaxed);
			if (m_front_wrong++ < 16) {
				std::fprintf(stderr, "KYTY_FRONT_COPIES: 0x%" PRIx64 "+0x%" PRIx64
				             " changed after a command of the same buffer bound it\n",
				             first, last - first);
			}
		}
	}
}

bool BufferCache::UploadFirst(const Buffer& source, std::span<const BufferUpload> uploads,
                              std::span<const vk::BufferCopy> copies) {
	// Only with a transfer queue are the GPU's writes known.
	if (g_front_copies == 0 || m_graphics.transfer_queue == nullptr || !m_scheduler.TakesCopiesFirst()) {
		return false;
	}
	auto&      stats   = PerfDiag::GetStats();
	const auto for_all = [&](auto&& func) {
		size_t first = 0;
		for (const auto& upload: uploads) {
			for (const auto& copy: copies.subspan(first, upload.end - first)) {
				func(upload.buffer->CpuAddress() + copy.dstOffset, copy.size);
			}
			first = upload.end;
		}
	};
	if (m_scheduler.GuestSignalled()) {
		stats.uploads_after_signal.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	EnterFrontTick();
	bool written = false, ordered = false;
	for_all([&](uint64_t address, uint64_t size) {
		written = written || WrittenInBuffer(address, size);
		ordered = ordered || m_front_writes.Intersects(address, size) || m_front_reads.Intersects(address, size);
	});
	if (written) {
		stats.uploads_over_writes.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	if (ordered) {
		m_front_writes.Clear();
		m_front_reads.Clear();
	}
	for_all([&](uint64_t address, uint64_t size) {
		m_front_writes.Add(address, size);
		if (g_front_copies == 2) [[unlikely]] CheckBoundBytes(address, size);
	});
	size_t first = 0;
	for (const auto& upload: uploads) {
		m_scheduler.CopyFirst(source.Handle(), upload.buffer->Handle(),
		                      copies.subspan(first, upload.end - first), std::exchange(ordered, false));
		first = upload.end;
	}
	stats.uploads_first.fetch_add(1, std::memory_order_relaxed);
	return true;
}

void BufferCache::UploadCopies(std::span<const BufferUpload> uploads,
                               std::span<vk::BufferCopy> copies, uint64_t total_size) {
	if (copies.empty()) {
		return;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, total_size);

	const auto source = UploadMemory(
	    m_graphics, m_scheduler, m_staging_buffer, total_size, 4,
	    vk::BufferUsageFlagBits::eTransferSrc, [&](uint8_t* mapped, uint64_t base_offset) {
		    size_t first = 0;
		    for (const auto& upload: uploads) {
			    for (auto& copy: copies.subspan(first, upload.end - first)) {
				    const auto address = upload.buffer->CpuAddress() + copy.dstOffset;
				    if (!LibKernel::Memory::CopySparseMemory(address, mapped + copy.srcOffset,
					                                         copy.size)) {
					    EXIT("BufferCache: failed to read sparse guest buffer memory\n");
				    }
				    copy.srcOffset += base_offset;
			    }
			    first = upload.end;
		    }
	    });
	// Dispatches on the compute queue wait for the tick's graphics part, so they get the uploads made for
	// them, and those they do not wait for are not theirs: what the CPU may store meanwhile, the guest
	// told it by a label, and no label comes before they are done.
	const CommandScheduler::HoistScope hoist(m_scheduler);
	m_scheduler.NoteUpload();
	if (UploadFirst(*source.first, uploads, copies)) [[likely]] {
		return;
	}
	size_t noted = 0;
	for (const auto& upload: uploads) {
		for (; noted < upload.end; ++noted) {
			NoteUploadInPlace(upload.buffer->CpuAddress() + copies[noted].dstOffset, copies[noted].size);
		}
	}
	auto& command = m_scheduler.Current();
	command.EndRendering();
	if (GpuTimer::TimesGroups()) [[unlikely]] {
		for (const auto& copy: copies.first(std::min<size_t>(copies.size(), 6))) {
			const auto  upload = std::ranges::find_if(uploads, [&](const auto& entry) {
				return static_cast<size_t>(&copy - copies.data()) < entry.end;
			});
			GpuTimer::Describe(std::format(" up:{:x}+{:x}", upload->buffer->CpuAddress() + copy.dstOffset,
			                               copy.size));
		}
		GpuTimer::Describe(std::format(" up/{}={:x}", copies.size(), total_size));
	}
	const auto native = g_one_barrier ? command.SyncAll(PerfDiag::ComputeBarrier::Upload)
	                                  : command.Handle(PerfDiag::ComputeBarrier::Upload);
	if (!g_one_barrier) [[unlikely]] {
		const vk::MemoryBarrier before {
		    .srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite |
		                     vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite,
		    .dstAccessMask = vk::AccessFlagBits::eTransferWrite};
		native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
		                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
		                       1, &before, 0, nullptr, 0, nullptr);
	}
	size_t first = 0;
	for (const auto& upload: uploads) {
		GpuTimer::Note(GpuTimer::BufferCopy);
		native.copyBuffer(source.first->Handle(), upload.buffer->Handle(),
		                  static_cast<uint32_t>(upload.end - first), copies.data() + first);
		first = upload.end;
	}
	const vk::MemoryBarrier after {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                               .dstAccessMask = vk::AccessFlagBits::eMemoryRead |
	                                                vk::AccessFlagBits::eMemoryWrite};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 1, &after, 0, nullptr, 0, nullptr);
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBuffer(uint64_t vaddr, uint64_t size,
                                                       bool is_written, bool is_texel_buffer,
                                                       BufferId id, std::span<const Part> written_parts) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()));

	// A read needs nothing but the buffer if the collector has seen it used since its last run, no
	// page of the range waits for an upload and no image at the address could hold newer texels.
	// Only the GPU thread registers images, so it reads their table without the lock.
	if (const auto* lookup = is_written ? nullptr : FindPageLookup(vaddr, size);
	    lookup != nullptr && lookup->tick == m_gc_tick &&
	    !m_memory_tracker.IsRegionCpuModified(vaddr, size)) [[likely]] {
		bool has_image = false;
		if (is_texel_buffer) {
			m_texture_cache.ForEachImageWithAddress(vaddr,
			                                        [&](ImageId, Image&) { has_image = true; });
		}
		if (!has_image) [[likely]] {
			if (g_front_copies == 2) [[unlikely]] NoteBoundBytes(vaddr, size);
			auto& buffer = m_slot_buffers[lookup->id];
			return {&buffer, buffer.Offset(vaddr)};
		}
	}

	if (!is_written && size <= CACHING_PAGESIZE &&
	    !m_memory_tracker.IsRegionGpuModified(vaddr, size) &&
	    m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
		// Within one draw window the guest has no signal to rewrite the range. A copy made in this
		// tick at most an eighth of a lap ago is nearly a lap ahead of the ring's writes, like a
		// fresh copy, even if the draw's preparation submits the tick.
		auto& copy = m_stream_copies[(vaddr * 0x9e3779b97f4a7c15ull) >> (64u - STREAM_COPY_BITS)];
		const auto tick = m_scheduler.CurrentTick();
		if (copy.vaddr == vaddr && copy.size == size && copy.window == m_draw_window &&
		    copy.tick == tick &&
		    m_stream_buffer.Position() - copy.position <= m_stream_buffer.Size() / 8) {
			return {&m_stream_buffer, copy.offset};
		}
		const auto alignment = std::max<uint64_t>(
		    m_graphics.physical_device_properties.limits.minUniformBufferOffsetAlignment, 1);
		auto [mapped, offset] = m_stream_buffer.Map(size, alignment, false);
		if (mapped != nullptr) {
			if (!LibKernel::Memory::CopySparseMemory(vaddr, mapped, size)) {
				EXIT("BufferCache: failed to read sparse guest buffer memory\n");
			}
			m_stream_buffer.Commit();
			copy = {vaddr, size, m_draw_window, tick, offset, m_stream_buffer.Position()};
			return {&m_stream_buffer, offset};
		}
	}

	if (IsBufferInvalid(id) || !m_slot_buffers[id].IsInBounds(vaddr, size)) {
		id = FindBuffer(vaddr, size);
	}
	auto& buffer = m_slot_buffers[id];
	TouchBuffer(buffer);
	const auto page = vaddr >> CACHING_PAGEBITS;
	NoteLookup(page, buffer.CpuAddress() + buffer.Size(), id, m_gc_tick);
	(void)SynchronizeBuffer(buffer, vaddr, size, is_written && written_parts.empty(), is_texel_buffer);
	const auto note = [&](uint64_t address, uint64_t bytes) {
		m_gpu_modified_ranges.Add(address, bytes);
		NoteGpuWrite(address, bytes);
		ForgetColorMetadataChecks(address, bytes);
		if (!m_expected_unwritten.Empty()) [[unlikely]] {
			m_expected_unwritten.Subtract(address, bytes);
		}
	};
	if (is_written && written_parts.empty()) {
		note(vaddr, size);
	} else if (is_written) [[unlikely]] {
		for (const auto& part: written_parts) {
			EXIT_IF(part.size == 0 || uint64_t {part.offset} + part.size > size);
			(void)SynchronizeBuffer(buffer, vaddr + part.offset, part.size, true, is_texel_buffer);
			note(vaddr + part.offset, part.size);
		}
	} else if (g_front_copies == 2) [[unlikely]] {
		NoteBoundBytes(vaddr, size);
	}
	return {&buffer, buffer.Offset(vaddr)};
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBufferForImage(uint64_t vaddr, uint64_t size) {
	// An evicted image's contents may still be on their way to the guest memory read here.
	m_texture_cache.WaitImageDownloads(vaddr, size);
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			TouchBuffer(buffer);
			(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
			return {&buffer, buffer.Offset(vaddr)};
		}
	}
	if (IsRegionGpuModified(vaddr, size)) {
		return ObtainBuffer(vaddr, size, false, false);
	}

	return UploadMemory(m_graphics, m_scheduler, m_staging_buffer, size, 16,
	    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eStorageBuffer,
	    [&](uint8_t* mapped, uint64_t) {
		if (!Libs::LibKernel::Memory::TryReadSparseBacking(vaddr, mapped, size)) {
			EXIT("BufferCache: failed to read mapped guest image backing\n");
		}
	});
}

void BufferCache::FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds) {
	if ((vaddr & 3u) != 0 || size == 0 || (size & 3u) != 0 || size > UINT64_MAX - vaddr) {
		EXIT("BufferCache: fill range must be dword aligned\n");
	}
	if (is_gds) {
		if (vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - vaddr) {
			EXIT("BufferCache: GDS fill range is out of bounds\n");
		}
		m_gds_buffer.Fill(vaddr, size, value);
		return;
	}
	if (vaddr == 0) {
		EXIT("BufferCache: invalid fill memory address\n");
	}
	if (!IsRegionGpuModified(vaddr, size)) {
		(void)m_scheduler.Context().InvalidateMemory(vaddr, size);
		auto* destination = reinterpret_cast<uint32_t*>(vaddr);
		std::fill(destination, destination + size / sizeof(uint32_t), value);
		// Often in place of a dispatch, which is no signal. A packet that fills is noted as one itself.
		NoteUploadInPlace(vaddr, size);
		m_texture_cache.NoteMetaFill(vaddr, size, value, true);
		return;
	}

	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size);
	PerfDiag::ScopedWriter writer(PerfDiag::Writer::Fill);
	auto [dst, dst_offset] = ObtainBuffer(vaddr, size, true, true);
	dst->Fill(dst_offset, size, value);
	m_texture_cache.NoteMetaFill(vaddr, size, value, false);
}

bool BufferCache::WriteKnownBytes(uint64_t vaddr, const void* data, uint64_t size) {
	// An older image download must not land on top of the new bytes.
	m_texture_cache.WaitImageDownloads(vaddr, size);
	m_scheduler.NoteGuestSignal(); // What is recorded already must not see the store.
	if (!IsRegionGpuModified(vaddr, size)) {
		// The write fault route updates every cache.
		std::memcpy(reinterpret_cast<void*>(vaddr), data, size);
		return true;
	}
	if (!LibKernel::Memory::TryWriteBacking(vaddr, data, size)) {
		return false;
	}
	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size);
	auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
	TouchBuffer(buffer);
	(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
	WriteDataBuffer(buffer, vaddr, data, size);
	NoteUploadInPlace(vaddr, size);
	m_gpu_modified_ranges.Subtract(vaddr, size);
	ForgetColorMetadataChecks(vaddr, size);
	m_scheduler.Context().GetImageHeap().InvalidateMemory(vaddr, size);
	// A page without GPU-written bytes has nothing to download, so a read fault on it would never
	// be resolved.
	const auto end = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	for (auto page = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE); page < end;
	     page += TRACKER_PAGE_SIZE) {
		if (m_memory_tracker.IsRegionGpuModified(page, TRACKER_PAGE_SIZE) &&
		    !m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
			std::atomic_thread_fence(std::memory_order_release);
			UnmarkGpuModified(page, TRACKER_PAGE_SIZE);
		}
	}
	return true;
}

bool BufferCache::CopiesWordsFirst(std::span<const std::pair<uint32_t, uint64_t>> words, bool& ordered) {
	if (g_front_copies == 0 || m_graphics.transfer_queue == nullptr || !m_scheduler.TakesCopiesFirst() ||
	    m_scheduler.PreparesCompute() || m_scheduler.WrittenByAddress()) {
		return false;
	}
	EnterFrontTick();
	// Words often follow each other, so a stretch of them is looked up at once, and one by one only if
	// something in it is written.
	constexpr uint64_t MaxGap = 256;
	const auto         all_of = [&](auto&& func) {
		for (size_t i = 0; i < words.size();) {
			auto   begin = words[i].second, end = begin + sizeof(uint32_t);
			size_t next = i + 1;
			for (; next < words.size() && words[next].second >= begin && words[next].second < end + MaxGap; ++next) {
				end = std::max(end, words[next].second + sizeof(uint32_t));
			}
			if (!func(begin, end - begin, words.subspan(i, next - i))) return false;
			i = next;
		}
		return true;
	};
	if (!all_of([&](uint64_t begin, uint64_t size, auto stretch) {
		    ordered = ordered || m_front_writes.Intersects(begin, size);
		    return !WrittenInBuffer(begin, size) || std::ranges::none_of(stretch, [&](const auto& word) {
			           return WrittenInBuffer(word.second, sizeof(uint32_t));
		           });
	    })) {
		return false;
	}
	if (ordered) {
		m_front_writes.Clear();
		m_front_reads.Clear();
	}
	(void)all_of([&](uint64_t begin, uint64_t size, auto) {
		m_front_reads.Add(begin, size);
		return true;
	});
	PerfDiag::GetStats().words_first.fetch_add(1, std::memory_order_relaxed);
	return true;
}

void BufferCache::CopyWordsToStream(std::span<const std::pair<uint32_t, uint64_t>> words,
                                    uint64_t offset) {
	if (words.empty()) [[unlikely]] {
		return;
	}
	static const bool batch_copies = [] {
		const auto* value = std::getenv("KYTY_BATCH_COPY_WORDS");
		return value == nullptr || value[0] != '0';
	}();
	struct WordCopy {
		vk::Buffer     source;
		vk::BufferCopy copy;
		size_t         order;
	};
	thread_local std::vector<WordCopy>       copies;
	thread_local std::vector<vk::BufferCopy> regions;
	copies.clear();
	copies.reserve(words.size());
	for (size_t i = 0; i < words.size(); ++i) {
		const auto [index, address]        = words[i];
		const auto [source, source_offset] = ObtainBuffer(address, sizeof(uint32_t), false);
		copies.push_back({source->Handle(),
		                  vk::BufferCopy {source_offset, offset + index * sizeof(uint32_t),
		                                  sizeof(uint32_t)},
		                  i});
	}
	bool              ordered = false;
	const bool        first   = CopiesWordsFirst(words, ordered);
	vk::CommandBuffer native  = nullptr;
	if (!first) {
		auto& command = m_scheduler.ForDispatch();
		command.EndRendering();
		const bool need_sync = !g_skip_word_sync || !command.IsSynced() ||
		                       std::ranges::any_of(words, [&](const auto& word) {
			                       return command.ComputeWrites(word.second, sizeof(uint32_t));
		                       });
		if (GpuTimer::TimesGroups()) [[unlikely]] {
			GpuTimer::Describe(std::format(" words:{}@{:x}{}", words.size(), words[0].second,
			                               need_sync ? "" : ":nosync"));
		}
		native = !need_sync      ? command.Native()
		         : g_one_barrier ? command.SyncAll(PerfDiag::ComputeBarrier::Command)
		                         : command.Handle();
		if (need_sync && !g_one_barrier) [[unlikely]] {
			const vk::MemoryBarrier before {.srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
			                                .dstAccessMask = vk::AccessFlagBits::eTransferRead |
			                                                 vk::AccessFlagBits::eTransferWrite};
			native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
			                       vk::PipelineStageFlagBits::eTransfer, {}, 1, &before, 0, nullptr, 0,
			                       nullptr);
		}
	}
	const auto dst  = m_stream_buffer.Handle();
	const auto copy = [&](vk::Buffer source, std::span<const vk::BufferCopy> parts) {
		if (first) [[likely]] {
			m_scheduler.CopyFirst(source, dst, parts, std::exchange(ordered, false));
			return;
		}
		GpuTimer::Note(GpuTimer::BufferCopy);
		native.copyBuffer(source, dst, static_cast<uint32_t>(parts.size()), parts.data());
	};
	if (copies.size() == 1 || !batch_copies) {
		for (const auto& entry: copies) {
			copy(entry.source, {&entry.copy, 1});
		}
	} else {
		// The regions of one call must not overlap, so of two words for one place the last counts.
		std::sort(copies.begin(), copies.end(), [](const WordCopy& a, const WordCopy& b) {
			if (a.copy.dstOffset != b.copy.dstOffset) {
				return a.copy.dstOffset < b.copy.dstOffset;
			}
			return a.order < b.order;
		});
		size_t unique_count = 0;
		for (size_t i = 0; i < copies.size(); ++i) {
			if (i + 1 < copies.size() &&
			    copies[i].copy.dstOffset == copies[i + 1].copy.dstOffset) [[unlikely]] {
				continue;
			}
			copies[unique_count++] = copies[i];
		}
		copies.resize(unique_count);
		// Group by source buffer, then coalesce adjacent (srcOffset, dstOffset) runs.
		std::sort(copies.begin(), copies.end(), [](const WordCopy& a, const WordCopy& b) {
			return a.source != b.source ? a.source < b.source
			                            : a.copy.dstOffset < b.copy.dstOffset;
		});
		size_t start = 0;
		while (start < copies.size()) {
			const auto source = copies[start].source;
			regions.clear();
			regions.push_back(copies[start].copy);
			size_t end = start + 1;
			for (; end < copies.size() && copies[end].source == source; ++end) {
				auto&       prev = regions.back();
				const auto& cur  = copies[end].copy;
				if (prev.srcOffset + prev.size == cur.srcOffset &&
				    prev.dstOffset + prev.size == cur.dstOffset) {
					prev.size += cur.size;
				} else {
					regions.push_back(cur);
				}
			}
			copy(source, regions);
			start = end;
		}
	}
	if (first) [[likely]] {
		return;
	}
	const vk::MemoryBarrier after {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                               .dstAccessMask = vk::AccessFlagBits::eMemoryRead |
	                                                vk::AccessFlagBits::eMemoryWrite};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands, {}, 1, &after, 0, nullptr, 0,
	                       nullptr);
}

void BufferCache::CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
                             bool src_gds) {
	const bool dst_memory = !dst_gds;
	const bool src_memory = !src_gds;
	if ((dst_memory && dst_vaddr == 0) || (src_memory && src_vaddr == 0) || size == 0 ||
	    ((dst_gds || src_gds) && ((dst_vaddr | src_vaddr | size) & 3u) != 0) ||
	    size > UINT64_MAX - dst_vaddr || size > UINT64_MAX - src_vaddr || (dst_gds && src_gds) ||
	    (dst_gds && (dst_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - dst_vaddr)) ||
	    (src_gds && (src_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - src_vaddr))) {
		EXIT("BufferCache: invalid copy range, src=0x%016" PRIx64 " dst=0x%016" PRIx64
		     " size=0x%016" PRIx64 " src_gds=%d dst_gds=%d\n",
		     src_vaddr, dst_vaddr, size, static_cast<int>(src_gds), static_cast<int>(dst_gds));
	}
	// A copy into whole levels of a GPU-written image lands on its GPU contents, not stale guest
	// bytes, while no buffer holds the range.
	if (src_memory && dst_memory && !IsRegionRegistered(dst_vaddr, size) &&
	    m_texture_cache.CopyToImage(dst_vaddr, src_vaddr, size)) {
		return;
	}
	if (src_memory && dst_memory && !IsRegionGpuModified(dst_vaddr, size) &&
	    !IsRegionGpuModified(src_vaddr, size) && !m_texture_cache.FindImageFromRange(src_vaddr, size)) {
		m_scheduler.NoteGuestSignal(); // As in WriteKnownBytes.
		std::memcpy(reinterpret_cast<void*>(dst_vaddr), reinterpret_cast<const void*>(src_vaddr),
		            size);
		return;
	}

	auto& command = m_scheduler.Current();
	if (dst_memory) {
		m_texture_cache.InvalidateMemoryFromGPU(dst_vaddr, size);
	}
	// Bytes only the host wrote stay readable on the host, even beside GPU-written ones.
	constexpr uint64_t MaxKnownCopy = 64 * 1024;
	if (src_memory && dst_memory && size <= MaxKnownCopy && !HasGpuDirtyBytes(src_vaddr, size) &&
	    m_texture_cache.WriteBackTick(src_vaddr, size) == 0 &&
	    !m_texture_cache.FindImageFromRange(src_vaddr, size)) {
		m_texture_cache.WaitImageDownloads(src_vaddr, size);
		std::vector<uint8_t> bytes(size);
		if (LibKernel::Memory::TryReadBacking(src_vaddr, bytes.data(), size) &&
		    WriteKnownBytes(dst_vaddr, bytes.data(), size)) {
			return;
		}
	}

	PerfDiag::ScopedWriter writer(PerfDiag::Writer::Copy);
	const auto src_id      = src_memory ? FindBuffer(src_vaddr, size) : BufferId {};
	const auto dst_id      = dst_memory ? FindBuffer(dst_vaddr, size) : BufferId {};
	auto [src, src_offset] = src_memory ? ObtainBuffer(src_vaddr, size, false, true, src_id)
	                                    : std::pair {&m_gds_buffer, src_vaddr};
	auto [dst, dst_offset] = dst_memory ? ObtainBuffer(dst_vaddr, size, true, true, dst_id)
	                                    : std::pair {&m_gds_buffer, dst_vaddr};
	dst->CopyFrom(command, *src, src_offset, dst_offset, size);
}

bool BufferCache::IsRegionRegistered(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid registered-region query\n");
	}
	// Cached buffers are ordered and non-overlapping. The last buffer beginning before the query
	// end is therefore the only possible intersection.
	const auto candidate = m_buffers.lower_bound(vaddr + size);
	if (candidate == m_buffers.begin()) {
		return false;
	}
	const auto& [address, id] = *std::prev(candidate);
	return address + m_slot_buffers[id].Size() > vaddr;
}

void BufferCache::MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) {
	m_any_checked_color_metadata.Add(vaddr, size);
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0) {
			m_checked_color_metadata[slot].Add(vaddr, size);
		}
	}
}

bool BufferCache::IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0 && !m_checked_color_metadata[slot].Contains(vaddr, size)) {
			return false;
		}
	}
	return true;
}

void BufferCache::ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size) {
	if (g_dispatch_fast && !m_any_checked_color_metadata.Intersects(vaddr, size)) [[likely]] {
		return;
	}
	m_any_checked_color_metadata.Subtract(vaddr, size);
	for (auto& checked: m_checked_color_metadata) {
		checked.Subtract(vaddr, size);
	}
}

void BufferCache::UnmarkGpuModified(uint64_t vaddr, uint64_t size) {
	const bool track_seq = LibKernel::Memory::FastWritesMode() == 2;
	if (track_seq) [[unlikely]] {
		m_upload_seq.fetch_add(1, std::memory_order_seq_cst);
	}
	m_memory_tracker.UnmarkRegionAsGpuModified(vaddr, size);
	if (track_seq) [[unlikely]] {
		m_upload_seq.fetch_add(1, std::memory_order_seq_cst);
	}
}

bool BufferCache::IsRegionGpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionGpuModified(vaddr, size);
}

bool BufferCache::HasGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return m_gpu_modified_ranges.Intersects(vaddr, size);
}

bool BufferCache::HasOnlyGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return m_gpu_modified_ranges.Contains(vaddr, size);
}

bool BufferCache::IsRegionCpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionCpuModified(vaddr, size);
}

void BufferCache::DumpDiagStats(FILE* out) {
	uint64_t total_count = 0;
	uint64_t total_bytes = 0;
	uint64_t dirty_count = 0;
	uint64_t dirty_bytes = 0;
	for (const auto& [vaddr, id]: m_buffers) {
		(void)vaddr;
		if (IsBufferInvalid(id)) {
			continue;
		}
		const auto& b = m_slot_buffers[id];
		total_count++;
		total_bytes += b.Size();
		if (m_memory_tracker.IsRegionGpuModified(b.CpuAddress(), b.Size())) {
			dirty_count++;
			dirty_bytes += b.Size();
		}
	}
	std::fprintf(out,
	             "  BUFFER_CACHE: count=%llu (%.1f MB) gpu_mod=%llu (%.1f MB) | gc_used=%.1f MB trig=%.1f MB crit=%.1f MB tick=%llu\n",
	             static_cast<unsigned long long>(total_count), total_bytes / (1024.0 * 1024.0),
	             static_cast<unsigned long long>(dirty_count), dirty_bytes / (1024.0 * 1024.0),
	             m_total_used_memory / (1024.0 * 1024.0), m_trigger_gc_memory / (1024.0 * 1024.0),
	             m_critical_gc_memory / (1024.0 * 1024.0),
	             static_cast<unsigned long long>(m_gc_tick));
}

void BufferCache::RunGarbageCollector() {
	PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::BufferGc);
	const auto tick = m_gc_tick++;
	m_stored_pages = {};
	if (tick % 256 == 0) {
		// Forget pages the GPU thread no longer waits for.
		m_awaited_pages = {};
	}
	m_hot_pages.Forget(tick);
	PerfDiag::GetStats().hot_pages.store(m_hot_pages.Size(), std::memory_order_relaxed);
	const auto uploaded = m_staging_buffer.Position() - std::exchange(m_upload_position,
	                                                                  m_staging_buffer.Position());
	PerfDiag::RecordPeak(PerfDiag::GetStats().upload_frame_peak, uploaded);
	if (m_graphics.CanReportMemoryUsage()) {
		m_total_used_memory = m_graphics.GetCacheMemoryUsage();
	}
	if (m_total_used_memory < m_trigger_gc_memory) {
		return;
	}

	const bool     aggressive = m_total_used_memory >= m_critical_gc_memory;
	const uint64_t age        = std::min<uint64_t>(aggressive ? 80 : 160, tick);
	const size_t   limit      = aggressive ? 64 : 32;

	std::vector<BufferId> dirty_buffers;
	size_t                retire_count = 0;
	uint64_t              address_read_bytes = 0; // Of the buffers old enough to go.
	m_lru_cache.ForEachItemBelow(tick - age, [&](BufferId id) {
		const auto& buffer = m_slot_buffers[id];
		address_read_bytes += buffer.read_by_address ? buffer.Size() : 0;
	});
	m_lru_cache.ForEachItemBelow(tick - age, [&](BufferId id) {
		auto& buffer = m_slot_buffers[id];
		if (buffer.read_by_address && address_read_bytes <= m_max_address_read_bytes) {
			// Its age says nothing: a buffer read in every frame would go, and be read as zero until
			// the fault handler has brought it back.
			// shortcut: past the limit the oldest go, used or not; if a game reaches it, note uses in
			// the shaders as AnyKyty does (7fd679c816).
			return false;
		}
		m_memory_tracker.ValidateGpuDirtyOwnership(m_gpu_modified_ranges.Ranges(), buffer.CpuAddress(),
		                                           buffer.Size(), "garbage collection");
		const bool dirty = m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size());
		if (dirty && !aggressive) {
			return false;
		}
		address_read_bytes -= buffer.read_by_address ? buffer.Size() : 0;
		if (dirty) {
			EXIT_NOT_IMPLEMENTED(!DownloadBufferMemory<DownloadMode::Async>(
			    buffer, buffer.CpuAddress(), buffer.Size()));
			dirty_buffers.push_back(id);
		} else {
			{
				std::lock_guard lock(m_bda_sync_mutex);
				m_faulted_pages.Subtract(buffer.CpuAddress(), buffer.Size());
			}
			m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
			DeleteBuffer(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferEvictions);
		}
		return ++retire_count == limit;
	});
	if (dirty_buffers.empty()) {
		return;
	}

	// Publish all queued downloads before releasing their tracked pages and owners.
	const auto completion_tick = m_scheduler.CurrentTick();
	m_scheduler.Wait(completion_tick);
	m_scheduler.WaitPriorityOperations(completion_tick);
	for (const auto id: dirty_buffers) {
		auto& buffer = m_slot_buffers[id];
		{
			std::lock_guard lock(m_bda_sync_mutex);
			m_faulted_pages.Subtract(buffer.CpuAddress(), buffer.Size());
		}
		std::atomic_thread_fence(std::memory_order_release);
		UnmarkGpuModified(buffer.CpuAddress(), buffer.Size());
		m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
		Unregister(id);
		WaitGuestTransfers();
		m_slot_buffers.erase(id);
	}
}

void BufferCache::ProcessFaultBuffer() {
	m_fault_manager.ProcessFaultBuffer();
}

void BufferCache::QueueBdaSync(uint64_t vaddr, uint64_t size) {
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	std::lock_guard lock(m_bda_sync_mutex);
	m_bda_sync.Add(begin, end - begin);
}

bool BufferCache::HasQueuedBdaSync() {
	std::lock_guard lock(m_bda_sync_mutex);
	return !m_bda_sync.Empty();
}

bool BufferCache::IsQueuedForBdaSync(uint64_t vaddr, uint64_t size) {
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	std::lock_guard lock(m_bda_sync_mutex);
	return m_bda_sync.Contains(begin, end - begin);
}

void BufferCache::SynchronizeBda(const RangeSet& mapped) {
	const auto start     = std::chrono::steady_clock::now();
	const bool track_seq = LibKernel::Memory::FastWritesMode() == 2;
	if (track_seq) [[unlikely]] {
		m_upload_seq.fetch_add(1, std::memory_order_seq_cst);
	}
	const auto queued = [this] {
		std::lock_guard lock(m_bda_sync_mutex);
		return std::exchange(m_bda_sync, {});
	}();
	std::vector<vk::BufferCopy> copies;
	std::vector<BufferUpload>   uploads;
	uint64_t                    total_size = 0;
	const auto synchronize = [&](uint64_t begin, uint64_t end) {
		mapped.ForEachInRange(begin, end - begin, [&](uint64_t start, uint64_t finish) {
			auto it = m_buffers.upper_bound(start);
			if (it != m_buffers.begin()) {
				--it;
			}
			for (; it != m_buffers.end() && it->first < finish; ++it) {
				auto&      buffer = m_slot_buffers[it->second];
				const auto first  = std::max(buffer.CpuAddress(), start);
				const auto last   = std::min(buffer.CpuAddress() + buffer.Size(), finish);
				if (first < last) {
					// Reads follow every range's protection; a write in between re-queues its page.
					m_memory_tracker.ForEachUploadRange(
					    first, last - first, false,
					    [&](uint64_t address, uint64_t bytes) noexcept {
						    if (uploads.empty() || uploads.back().buffer != &buffer) {
							    uploads.push_back({&buffer, 0});
						    }
						    copies.emplace_back(total_size, buffer.Offset(address), bytes);
						    uploads.back().end = copies.size();
						    total_size += bytes;
					    },
					    []() noexcept {});
				}
			}
		});
	};
	// Ranges a few pages apart are done as one. The pages between them are closed already, and one
	// call that closes them all costs less than two.
	constexpr uint64_t MaxGap = 32 * TRACKER_PAGE_SIZE;
	uint64_t           begin  = 0;
	uint64_t           end    = 0;
	queued.ForEach([&](uint64_t first, uint64_t last) {
		if (end == 0 || first - end > MaxGap) {
			if (end != 0) synchronize(begin, end);
			begin = first;
		}
		end = last;
	});
	if (end != 0) synchronize(begin, end);
	if (track_seq) [[unlikely]] {
		m_upload_seq.fetch_add(1, std::memory_order_seq_cst);
	}
	UploadCopies(uploads, copies, total_size);
	PerfDiag::RecordBdaSync(!queued.Empty(), std::chrono::steady_clock::now() - start);
}

} // namespace Libs::Graphics
