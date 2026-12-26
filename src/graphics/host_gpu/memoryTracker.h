#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_

#include "common/assert.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/regionManager.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <type_traits>
#include <vector>

namespace Libs::Graphics {

class MemoryTracker final {
public:
	explicit MemoryTracker(PageManager& page_manager);
	~MemoryTracker();

	KYTY_CLASS_NO_COPY(MemoryTracker);

	[[nodiscard]] bool IsRegionCpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionGpuModified(uint64_t vaddr, uint64_t size);
	void               MarkRegionAsCpuModified(uint64_t vaddr, uint64_t size);
	void               UnmarkRegionAsGpuModified(uint64_t vaddr, uint64_t size);
	// Any thread: closes the CPU-modified pages to stores before their upload is due. Leaves out
	// those of a region that is busy, since the upload closes them anyway.
	void               CloseCpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool HasRegion(uint64_t vaddr) const noexcept {
		return vaddr < TRACKER_ADDRESS_SIZE &&
		       m_regions[vaddr / TRACKER_REGION_SIZE].load(std::memory_order_acquire) != nullptr;
	}
	// The caller stored to pages without GPU-modified bytes past their protection.
	void               MarkRegionAsStored(uint64_t vaddr, uint64_t size);
	template <typename OnMarked>
	void MarkRegionAsStored(uint64_t vaddr, uint64_t size, OnMarked&& on_marked) {
		ValidateRange(vaddr, size);
		uint64_t remaining = size;
		uint64_t index     = vaddr / TRACKER_REGION_SIZE;
		uint64_t offset    = vaddr % TRACKER_REGION_SIZE;
		while (remaining != 0) {
			const auto bytes   = std::min(TRACKER_REGION_SIZE - offset, remaining);
			auto*      manager = m_regions[index].load(std::memory_order_acquire);
			if (manager == nullptr) {
				on_marked(index * TRACKER_REGION_SIZE + offset, bytes);
			} else {
				std::scoped_lock lock(manager->lock);
				(void)manager->MarkStored(offset, bytes);
				on_marked(index * TRACKER_REGION_SIZE + offset, bytes);
			}
			remaining -= bytes;
			offset = 0;
			index++;
		}
	}
	enum class StorePastResult : uint8_t { BlockedByGpu, NotStored, AlreadyDirty, MarkedDirty };
	// The same on any thread, together with the store itself. Apart, the GPU thread could mark a page
	// between the two, read its old bytes back over the new ones and unmark it, and nobody would know.
	// So `store` runs with the regions locked: it may not touch guest memory by its address, which can
	// fault, nor take a lock under which others come here. It returns whether it stored.
	// Without a store or a mark if one of the pages has GPU-modified bytes. AlreadyDirty: every page
	// was dirty and closed. on_marked runs per region otherwise, still with the lock.
	template <typename Store, typename OnMarked>
	[[nodiscard]] StorePastResult StorePast(uint64_t vaddr, uint64_t size, Store&& store,
	                                        OnMarked&& on_marked) {
		ValidateRange(vaddr, size);
		EXIT_IF(size == 0 || size > TRACKER_REGION_SIZE);
		const auto offset = vaddr % TRACKER_REGION_SIZE;
		const auto first  = std::min(TRACKER_REGION_SIZE - offset, size);
		// Without a region the GPU thread could make one meanwhile.
		auto* const lower = GetOrCreateRegion(vaddr / TRACKER_REGION_SIZE);
		auto* const upper = first != size ? GetOrCreateRegion(vaddr / TRACKER_REGION_SIZE + 1u) : nullptr;
		// In ascending order, as ForEachUploadRange.
		std::unique_lock lower_lock(lower->lock);
		std::unique_lock<TrackingSpinLock> upper_lock;
		if (upper != nullptr) [[unlikely]] {
			upper_lock = std::unique_lock(upper->lock);
		}
		if (lower->IsModified<DirtySource::Gpu>(offset, first) ||
		    (upper != nullptr && upper->IsModified<DirtySource::Gpu>(0, size - first))) [[unlikely]] {
			return StorePastResult::BlockedByGpu;
		}
		if (!store()) [[unlikely]] {
			return StorePastResult::NotStored;
		}
		bool marked = lower->MarkStored(offset, first);
		if (marked) {
			on_marked(vaddr, first);
		}
		if (upper != nullptr && upper->MarkStored(0, size - first)) [[unlikely]] {
			on_marked(vaddr + first, size - first);
			marked = true;
		}
		return marked ? StorePastResult::MarkedDirty : StorePastResult::AlreadyDirty;
	}
	// Non-blocking page open for hot closed pages; returns false if any page is GPU-dirty.
	template <typename Dirty>
	[[nodiscard]] bool TryInvalidateCpuRegion(uint64_t vaddr, uint64_t size, Dirty&& on_dirty) {
		ValidateRange(vaddr, size);
		uint64_t remaining = size;
		uint64_t index     = vaddr / TRACKER_REGION_SIZE;
		uint64_t offset    = vaddr % TRACKER_REGION_SIZE;
		while (remaining != 0) {
			const auto bytes   = std::min(TRACKER_REGION_SIZE - offset, remaining);
			auto*      manager = m_regions[index].load(std::memory_order_acquire);
			if (manager != nullptr) {
				std::scoped_lock lock(manager->lock);
				if (manager->IsModified<DirtySource::Gpu>(offset, bytes)) [[unlikely]] {
					return false;
				}
				manager->ChangeState<DirtySource::Cpu, true>(offset, bytes, on_dirty);
			}
			remaining -= bytes;
			offset = 0;
			index++;
		}
		return true;
	}
	// Removes protection from a range and flushes GPU-owned data when required.
	// on_dirty(watched) runs per region before its pages open, so no store can land that it does not
	// know of; on_flush takes care of its own. watched: the region had closed one of the pages, so a
	// buffer holds it. Otherwise only others watch them.
	template <typename Flush, typename Dirty = void (*)(bool)>
	void InvalidateRegion(uint64_t vaddr, uint64_t size, Flush&& on_flush,
	                      Dirty&& on_dirty = [](bool) {}) noexcept {
		static_assert(std::is_invocable_v<Flush&>);
		Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			const bool should_flush = [&] {
				// Perform both the GPU modification check and CPU state change with the lock in
				// case the GPU thread is racing to mark the page modified. If a flush is needed,
				// on_flush performs the CPU state change.
				std::scoped_lock lock(manager->lock);
				if (manager->IsModified<DirtySource::Gpu>(offset, bytes)) {
					return true;
				}
				manager->ChangeState<DirtySource::Cpu, true>(offset, bytes, on_dirty);
				return false;
			}();
			if (should_flush) {
				on_flush();
			}
		});
	}
#if KYTY_BUILD == KYTY_BUILD_DEBUG
	void ValidateGpuDirtyPages(const RangeSet& dirty, uint64_t vaddr, uint64_t size,
	                           const char* operation) const noexcept;
	void ValidateGpuDirtyOwnership(const RangeSet& dirty, uint64_t vaddr, uint64_t size,
	                               const char* operation);
#else
	void ValidateGpuDirtyPages(const RangeSet&, uint64_t, uint64_t, const char*) const noexcept {}
	void ValidateGpuDirtyOwnership(const RangeSet&, uint64_t, uint64_t, const char*) {}
#endif

	template <bool clear, typename Func>
	void ForEachDownloadRange(uint64_t vaddr, uint64_t size, Func&& func) {
		static_assert(std::is_nothrow_invocable_v<Func&, uint64_t, uint64_t>);
		Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			std::scoped_lock lock(manager->lock);
			manager->ForEachModifiedRange<DirtySource::Gpu, false>(offset, bytes, func);
			if constexpr (clear) {
				manager->ChangeState<DirtySource::Gpu, false>(offset, bytes);
			}
		});
	}

	template <typename RangeFunc, typename UploadFunc>
	void ForEachUploadRange(uint64_t vaddr, uint64_t size, bool is_written, RangeFunc&& range_func,
	                        UploadFunc&& upload_func) {
		static_assert(std::is_nothrow_invocable_v<RangeFunc&, uint64_t, uint64_t>);
		static_assert(std::is_nothrow_invocable_v<UploadFunc&>);
		// Pages the GPU wrote before hold nothing to upload and are closed. Only this thread changes
		// that, so no lock is needed.
		if (is_written && g_dispatch_fast &&
		    !Iterate<true>(vaddr, size, [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			    return !manager->IsGpuModifiedThroughout(offset, bytes);
		    })) {
			upload_func();
			return;
		}
		Iterate<true>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			if (!is_written && !manager->IsModified<DirtySource::Cpu>(offset, bytes)) {
				return;
			}
			manager->lock.lock();
			manager->ForEachModifiedRange<DirtySource::Cpu, true>(offset, bytes, range_func);
			if (!is_written) {
				manager->lock.unlock();
			}
		});
		upload_func();
		if (is_written) {
			Iterate<false>(vaddr, size,
			               [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
				               manager->ChangeState<DirtySource::Gpu, true>(offset, bytes);
				               manager->lock.unlock();
			               });
		}
	}

private:
	static constexpr size_t REGION_COUNT = TRACKER_ADDRESS_SIZE / TRACKER_REGION_SIZE;

	template <bool create, typename Func>
	bool Iterate(uint64_t vaddr, uint64_t size, Func&& func) {
		ValidateRange(vaddr, size);
		using Result = std::invoke_result_t<Func, RegionManager*, uint64_t, uint64_t>;
		constexpr bool returns_bool = std::is_same_v<Result, bool>;
		uint64_t       remaining    = size;
		uint64_t       index        = vaddr / TRACKER_REGION_SIZE;
		uint64_t       offset       = vaddr % TRACKER_REGION_SIZE;
		while (remaining != 0) {
			const auto bytes   = std::min(TRACKER_REGION_SIZE - offset, remaining);
			auto*      manager = m_regions[index].load(std::memory_order_acquire);
			if (manager == nullptr && create) {
				manager = GetOrCreateRegion(index);
			}
			if (manager != nullptr) {
				if constexpr (returns_bool) {
					if (func(manager, offset, bytes)) {
						return true;
					}
				} else {
					func(manager, offset, bytes);
				}
			}
			remaining -= bytes;
			offset = 0;
			index++;
		}
		return false;
	}

	static void    ValidateRange(uint64_t vaddr, uint64_t size);
	RegionManager* GetOrCreateRegion(uint64_t index);

	std::unique_ptr<std::atomic<RegionManager*>[]> m_regions;
	std::vector<std::unique_ptr<RegionManager>>    m_region_storage;
	std::mutex                                     m_region_mutex;
	PageManager&                                   m_page_manager;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_
