#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/lruCache.h"
#include "common/slotVector.h"
#include "common/smallVector.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionManager.h"
#include "graphics/host_gpu/renderer/cache/multiLevelPageTable.h"
#include "graphics/host_gpu/renderer/cache/resolveStamp.h"
#include "graphics/host_gpu/renderer/image/blitHelper.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/image/tiler.h"

#include <algorithm>
#include <bitset>
#include <chrono>
#include <map>
#include <mutex>
#include <source_location>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

struct GraphicContext;
class Buffer;
class BufferCache;
class CommandBuffer;
class CommandScheduler;
class RenderExecutor;
class ResolveCache;
class TextureCache;
struct TextureBinding;
struct TextureCacheTestAccess;

namespace BcAlias {
[[nodiscard]] bool Matches(const ImageInfo& requested, const ImageInfo& cached);
[[nodiscard]] bool Publish(TextureCache& cache, Image& image);
} // namespace BcAlias

// ZMask, bits 3:0 of an HTile word in both layouts, is 0 for a cleared depth tile.
[[nodiscard]] constexpr bool IsHtileClear(uint32_t fill_value) {
	return (fill_value & 0xfu) == 0;
}

// What a fill of HTile words does to the tiles: Expand leaves none cleared, and ClearDepth keeps the
// state of stencil, SMem in bits 9:8.
enum class HtileFill : uint8_t { Clear, ClearDepth, Expand };

class TextureCache {
public:
	enum class BindingType : uint8_t { Texture, Storage, RenderTarget, DepthTarget, VideoOut };

	struct ImageDesc {
		ImageInfo     info;
		ImageViewInfo view_info;
		BindingType   type = BindingType::Texture;
		bool          heap = false; // PS5: resolved for a resident image heap.
		// A storage access consumed as an attachment clear, which needs no storage view.
		bool          stencil_clear = false;
		// A storage access that writes every texel of the image, so its old contents are not loaded.
		bool          overwritten = false;
		// PS5: set by FindImage.
		ResolveStamp stamp;
	};

	TextureCache(GraphicContext& graphics, CommandScheduler& scheduler, PageManager& page_manager,
	             BufferCache& buffer_cache, ResolveCache& resolve_cache);
	~TextureCache();
	KYTY_CLASS_NO_COPY(TextureCache);

	[[nodiscard]] ImageId       FindImage(ImageDesc& desc, bool exact_format = false);
	void                        UpdateImage(ImageId id);
	[[nodiscard]] ImageId       FindImageFromRange(uint64_t address, uint64_t size,
	                                               bool ensure_valid = true);
	[[nodiscard]] vk::ImageView FindTexture(ImageId id, const ImageDesc& desc);
	[[nodiscard]] vk::ImageView FindRenderTarget(ImageId id, const ImageDesc& desc);
	[[nodiscard]] vk::ImageView FindDepthTarget(ImageId id, const ImageDesc& desc);
	[[nodiscard]] Image&        GetImage(ImageId id) {
		auto& image = m_slot_images[id];
		TouchImage(image);
		return image;
	}
	void MarkGpuWritten(ImageId id);
	// Fetches what binding the image as a texture looks at. GPU thread, like all that adds images.
	void FetchImage(ImageId id) const noexcept {
#if defined(__x86_64__) || defined(_M_X64)
		const auto& image = m_slot_images[id];
		_mm_prefetch(reinterpret_cast<const char*>(&image.binding), _MM_HINT_T0);
		_mm_prefetch(reinterpret_cast<const char*>(&image.backing.first_level), _MM_HINT_T0);
		_mm_prefetch(reinterpret_cast<const char*>(&image.block_alias), _MM_HINT_T0);
#endif
	}

	[[nodiscard]] bool ClearImageFromBuffer(CommandBuffer& command, uint64_t address, uint64_t size,
	                                        uint32_t packed_clear);
	// Notes that a dispatch just filled the range, for the images that are exactly this range. Unless
	// anything else writes to them, their next use clears them instead of loading them from there. Returns
	// whether there is one. See Image::Fill for value and head_bytes.
	bool NoteImageFill(uint64_t address, uint64_t size, uint64_t value, uint32_t head_bytes);
	// A shader may write to any address.
	void ForgetImageFills() noexcept { m_fill_epoch++; }
	// The images that overlap a range, as text, or nothing if none begins at its address.
	[[nodiscard]] std::string DescribeImagesAt(uint64_t address, uint64_t size);
	void               InvalidateMemory(uint64_t address, uint64_t size);
	void               InvalidateMemoryFromGPU(uint64_t address, uint64_t size);
	// Writes a copy into whole levels of one layer of a GPU-written image straight into it, and
	// returns false for any other copy.
	[[nodiscard]] bool CopyToImage(uint64_t address, uint64_t source, uint64_t size);
	[[nodiscard]] bool IsRegionRegistered(uint64_t address, uint64_t size);

	[[nodiscard]] bool IsMeta(uint64_t address);
	[[nodiscard]] bool IsMetaCleared(uint64_t address, uint32_t slice);
	// Marks the HTile slices that lie wholly inside the range as cleared, or as no longer cleared if
	// the fill expands them; returns whether any is cleared now.
	bool ClearMeta(uint64_t address, uint64_t size, HtileFill fill = HtileFill::Clear);
	// Notes a fill, done in guest memory or on the GPU, and does the same, also to the slices of a
	// surface that takes this HTile over within the next frame. Returns whether a slice of a known
	// surface is cleared now.
	bool NoteMetaFill(uint64_t address, uint64_t size, uint32_t value, bool in_memory,
	                  bool keeps_stencil = false);
	// Takes the pending HTile clears of a depth bind. True if every bound layer has one, so that the
	// attachment can load them as its clear; if only some have, this clears those layers.
	[[nodiscard]] bool TakeMetaClears(ImageId id, const ImageDesc& desc);
	// Accesses sampled textures whose views are known. False if FindTexture would do more for one of
	// them; the caller then calls it for all.
	[[nodiscard]] bool AccessTextures(std::span<const TextureBinding> textures);
	// Whether the range is whole known HTile slices, the first of them at the start of a surface.
	[[nodiscard]] bool IsWholeMeta(uint64_t address, uint64_t size);
	[[nodiscard]] bool TouchMeta(uint64_t address, uint32_t slice, bool is_clear);

	void UnmapMemory(uint64_t address, uint64_t size);
	// Images created before their memory was mapped hold zeros there and watch no page of it.
	void MapMemory(uint64_t address, uint64_t size);
	void ProcessDownloadImages();
	// With storage readback, a GL2 writeback makes GPU-written images visible to the CPU; returns
	// whether a download was recorded.
	[[nodiscard]] bool WriteBackImages();
	// The tick of the latest write-back pending over the range's pages, or 0 when none is.
	[[nodiscard]] uint64_t WriteBackTick(uint64_t address, uint64_t size);
	// Lock-free hints; nonzero callers still verify under m_write_back_mutex / m_lock.
	[[nodiscard]] bool     HasPendingImageDownloads() const noexcept {
		return m_pending_image_downloads.load(std::memory_order_acquire) != 0;
	}
	[[nodiscard]] bool     HasPendingImageDownload(uint64_t address, uint64_t size);
	// After a store past the protection: whether an image download will land on it that did not see
	// it. DownloadImageMemory notes itself before it reads the memory.
	[[nodiscard]] bool     LandsOnStore(uint64_t address, uint64_t size) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return HasPendingImageDownload(address, size);
	}
	[[nodiscard]] uint64_t ImageDownloadTick(uint64_t address, uint64_t size);
	[[nodiscard]] bool     MayOverlapMetaFills(uint64_t address, uint64_t size) const noexcept {
		const auto s0 = m_meta_fill_seq.load(std::memory_order_acquire);
		if ((s0 & 1u) != 0) [[unlikely]] {
			return true;
		}
		const auto begin = m_meta_fill_begin.load(std::memory_order_relaxed);
		const auto end   = m_meta_fill_end.load(std::memory_order_relaxed);
		std::atomic_thread_fence(std::memory_order_acquire);
		if (m_meta_fill_seq.load(std::memory_order_relaxed) != s0) [[unlikely]] {
			return true;
		}
		return begin < end && address < end && begin < address + size;
	}
	[[nodiscard]] uint64_t TrackEpoch() const noexcept {
		return m_track_epoch.load(std::memory_order_acquire);
	}
	[[nodiscard]] bool     HasCleanTrackedImage(uint64_t address, uint64_t size);
	// GPU thread: returns once every recorded image download over the range is in guest memory.
	void WaitImageDownloads(uint64_t address, uint64_t size);
	void RunGarbageCollector();
	void DumpDiagStats(FILE* out, double seconds = 1.0);

private:
	struct MetaDataInfo {
		// PS5 DB_DEPTH_VIEW encodes 13-bit base and last array-slice indices.
		std::bitset<8192> clear_mask;
		// Those of them a fill cleared. The others only mean that the surface is new.
		std::bitset<8192> by_fill;
		// The depth image that last acquired this HTile range.
		ImageId  owner;
		uint64_t slice_size = 0;
		uint64_t size       = 0; // Of the most slices a bind has shown.
		uint64_t filled     = 0; // Bytes from the start that a fill cleared since the last bind.
		bool     stencil_compressed = false;
	};

	// A fill with an HTile clear value. The approach (keep the fills of two frames, drop them on
	// later writes, compare memory at the bind) is that of AnyKyty by Jan Slegl, GPL-2.0:
	// github.com/simnJS/AnyPS5 50ac8d3387, 2196bfbf48, f9d4407204, 845fe773ab, and 409f6edf80 by Simon.
	// shortcut: a store by the CPU between a fill on the GPU and the bind goes unnoticed; if a game
	// does that, port the write protection of 2affc91af3 and f41e7d80e3 too.
	struct MetaFill {
		uint64_t size      = 0;
		uint64_t tick      = 0;
		uint32_t value     = 0;
		bool     in_memory = false;
	};

	struct OverlapResult {
		ImageId image;
		int32_t mip   = -1;
		int32_t layer = -1;
	};

	// A recorded image download whose guest pages stay inaccessible until it lands.
	struct WriteBack {
		GuestRange range;
		uint64_t   tick;
	};

	// PS5: guest addresses span 44 bits, so an entry keeps the whole image address.
	struct BucketEntry {
		uint64_t address;
		uint32_t size;
		ImageId  id;

		[[nodiscard]] bool Overlaps(uint64_t addr, size_t size) const noexcept {
			return address < addr + size && addr < address + this->size;
		}
	};

	struct alignas(64) Bucket {
		Common::SmallVector<BucketEntry, 3, uint32_t> entries;
	};
	static_assert(sizeof(Bucket) == 64);

	using ImagePageTable = MultiLevelPageTable<Bucket, 20, 44, 14>;

	// Callers pass a nonempty, valid guest range.
	template <typename Func>
	static void ForEachPage(uint64_t address, size_t size, Func&& func) {
		static constexpr bool RETURNS_BOOL =
		    std::is_same_v<std::invoke_result_t<Func, uint64_t>, bool>;
		const uint64_t page_end = (address + size - 1) >> ImagePageTable::kPageBits;
		for (uint64_t page = address >> ImagePageTable::kPageBits; page <= page_end; ++page) {
			if constexpr (RETURNS_BOOL) {
				if (func(page)) {
					break;
				}
			} else {
				func(page);
			}
		}
	}

	// The walks below iterate the page entries in place: func must not insert, register,
	// unregister or free images. Caller holds m_lock.

	// Calls func once per image overlapping the region, from the first page both share; a func
	// returning true stops the walk.
	template <typename Func>
	void ForEachImageInRegion(uint64_t address, size_t size, Func&& func) {
		static constexpr bool BOOL_BREAK =
		    std::is_same_v<std::invoke_result_t<Func, ImageId, Image&>, bool>;
		ImagePageTable::PageRange pages {};
		if (!ImagePageTable::TryGetPageRange(address, size, pages)) {
			return;
		}
		const uint64_t first_page = address >> ImagePageTable::kPageBits;
		ForEachPage(address, size, [&](uint64_t page) {
			const auto* bucket = m_image_page_table.Find(page);
			if (bucket == nullptr) {
				if constexpr (BOOL_BREAK) {
					return false;
				} else {
					return;
				}
			}
			for (const auto& entry: bucket->entries) {
				const uint64_t base_page = entry.address >> ImagePageTable::kPageBits;
				if (page != std::max(first_page, base_page)) {
					continue;
				}
				if (!entry.Overlaps(address, size)) {
					continue;
				}
				Image& image = m_slot_images[entry.id];
				if constexpr (BOOL_BREAK) {
					if (func(entry.id, image)) {
						return true;
					}
				} else {
					func(entry.id, image);
				}
			}
			if constexpr (BOOL_BREAK) {
				return false;
			}
		});
	}

	// Calls func for each image registered at address.
	template <typename Func>
	void ForEachImageWithAddress(uint64_t address, Func&& func) {
		const auto* bucket = m_image_page_table.Find(address >> ImagePageTable::kPageBits);
		if (bucket == nullptr) {
			return;
		}
		for (const auto& entry: bucket->entries) {
			if (entry.address == address) {
				func(entry.id, m_slot_images[entry.id]);
			}
		}
	}

	[[nodiscard]] ImageId     InsertImage(const ImageInfo& info);
	// A retired image with info's guest range and native layout, zeroed as new memory is, or none.
	[[nodiscard]] ImageId     ReuseImage(const ImageInfo& info);
	// Drops an image whose contents moved to its replacement, but keeps it and its stencil planes a
	// few frames for ReuseImage: games flip depth and color uses of one target every frame.
	void                      RetireImage(ImageId id);
	void                      TrimRetiredImages();
	void                      RegisterImage(ImageId id);
	void                      UnregisterImage(ImageId id);
	void                      DeleteImage(ImageId id, bool retire = false);
	void FreeImage(ImageId id, std::source_location from = std::source_location::current());
	void                      TouchImage(Image& image);
	// Textures of the guest's memory that no frame used for a while stay in a list of their own until
	// they take too much together.
	[[nodiscard]] static uint64_t KeptSize(const Image& image) noexcept;
	void                      KeepTexture(ImageId id, Image& image);
	void                      ParkImage(Image& image);
	void                      UnparkImage(ImageId id, Image& image);
	void                      TrimKeptTextures();
	void                      TrackImage(ImageId id);
	void                      UntrackImage(ImageId id);
	void                      UntrackImageHead(ImageId id);
	void                      UntrackImageTail(ImageId id);
	// Marks the image CPU dirty if the guest wrote to its untracked head or tail page.
	void                      MarkDirtyIfEdgesModified(Image& image);
	void                      MarkAsMaybeDirty(ImageId id, Image& image);
	void                      TrackImageDownload(ImageId id, Image& image);
	[[nodiscard]] static bool SameBacking(const ImageInfo& cached, const ImageInfo& requested,
	                                      bool exact_format);
	[[nodiscard]] static BindingType UploadBinding(const Image& image);

	[[nodiscard]] OverlapResult ResolveOverlap(const ImageInfo& requested, BindingType binding,
	                                           ImageId cached, ImageId merged, bool exact_format);
	[[nodiscard]] ImageId       ResolveDepthOverlap(const ImageInfo& requested, BindingType binding,
	                                                ImageId cached);
	[[nodiscard]] ImageId       ExpandImage(const ImageInfo& info, ImageId source);
	void                        RefreshImage(ImageId id);
	void                        ClearMetaLayer(ImageId id, uint32_t layer);
	void                        ApplyMetaClears(ImageId id, uint32_t first, uint32_t count);
	[[nodiscard]] bool          ClearFilledImage(ImageId id);
	void                        CheckFill(const Image& image, const Image::Fill& fill);
	[[nodiscard]] bool          TakeMetaFill(GuestRange range, uint32_t value);
	uint64_t                    m_fill_epoch = 0; // GPU thread.
	void                        ApplyMetaFills(const ImageMetadataInfo& metadata, MetaDataInfo& meta);
	void                        DropMetaFills(uint64_t address, uint64_t size);
	void                        MaterializeColorClear(ImageId id, const ImageDesc& desc,
	                                                uint32_t metadata_base_layer);
	void                        InitializeImage(ImageId id);
	// Calls func for each image over the same memory whose texels are the other's blocks.
	template <typename Func>
	void ForEachBlockAlias(const ImageInfo& info, Func&& func);
	void PublishBlockAliases(const Image& image);
	void SupersedeBlockAliases(const Image& image);
	[[nodiscard]] bool          CanDownload(const Image& image) const;
	void UploadImage(Image& image, Buffer& source, uint64_t source_offset);
	// Reloads the array layers that hold image.stale; false if they are no whole layers to reload.
	[[nodiscard]] bool UploadStaleLayers(Image& image);
	void DownloadImage(Image& image, Buffer& destination, uint64_t destination_offset,
	                   uint64_t destination_size, uint32_t levels);
	void DownloadDepth(Image& image, Buffer& destination, uint64_t destination_offset);
	void CommitGpuWrite(Image& image);
	// Where a shader that reads this depth image can write some of its texels, instead of moving the
	// image to an R32F one and back. Null unless it is a plain single-layer 32-bit depth image.
	[[nodiscard]] vk::ImageView BeginDepthWrites(ImageId id);
	void                        ApplyDepthWrites(ImageId id);
	// Caller holds m_lock. Volume layer ranges select depth slices.
	void ClearImage(CommandBuffer& command, ImageId id, vk::Format format,
	                const vk::ImageSubresourceRange& range, const vk::ClearValue& clear);
	// Caller holds m_lock and ends rendering. Begins rendering `layers` layers of one color mip
	// through a `format` view, clearing them or, when `clear` is null, loading them; returns the
	// render area.
	vk::Rect2D BeginColorRendering(Image& image, vk::Format format, uint32_t level,
	                               uint32_t layer, uint32_t layers, const vk::ClearValue* clear,
	                               vk::CommandBuffer command);
	void RefreshCopySource(ImageId id);
	[[nodiscard]] bool CopyD16(Image& destination, Image& source);
	void               CopyImage(ImageId destination, ImageId source);
	// The depth image's stencil plane record covering exactly range, or none.
	[[nodiscard]] ImageId FindStencilPlane(const Image& depth, GuestRange range) const;
	[[nodiscard]] ImageId AssociateStencil(ImageId depth, GuestRange stencil);
	// Copies a single-sample stencil plane between images that hold it as stencil or one-byte color.
	void CopyStencil(const ImageInfo& plane, Image& source, uint32_t source_layer,
	                 Image& destination, uint32_t destination_layer);
	// Moves an attached plane with its contents from the single-sample depth image to an image of
	// its own.
	[[nodiscard]] ImageId ReleaseStencil(ImageId plane);
	void CopyImageMip(ImageId destination, ImageId source, uint32_t mip, uint32_t layer);
	void ValidateImageDesc(const ImageDesc& desc) const;
	// Whether a new image can be made of a texture and filled. With other, an image over its whole range
	// may serve it instead.
	[[nodiscard]] bool CanCreate(const ImageInfo& info, bool other);
	void ConfigureGarbageCollectionBudget(uint64_t available_budget);

	// Caller holds m_lock. With unlocked_copy, m_lock is released while the guest bytes are copied
	// and the download is dropped if the image changed meanwhile, so the caller must not keep
	// references or iterators into the cache across the call.
	[[nodiscard]] bool DownloadImageMemory(ImageId id, bool unlocked_copy = false);
	void (*m_download_read_hook)(uint64_t address, bool read) = nullptr; // For tests.
	[[nodiscard]] bool DownloadQueuedImages();

	GraphicContext&                                   m_graphics;
	CommandScheduler&                                 m_scheduler;
	TrackingSpinLock                                  m_lock;
	PageManager&                                      m_page_manager;
	BlitHelper                                        m_blit_helper;
	TileManager                                       m_tiler;
	BufferCache&                                      m_buffer_cache;
	ResolveCache&                                     m_resolve_cache;
	Common::SlotVector<Image>                         m_slot_images;
	ImagePageTable                                    m_image_page_table;
	Common::LeastRecentlyUsedCache<ImageId, uint64_t> m_lru_cache;
	Common::LeastRecentlyUsedCache<ImageId, uint64_t> m_kept_textures; // Not in m_lru_cache.
	uint64_t m_kept_bytes = 0, m_max_kept_bytes = 512ull << 20u;
	uint64_t m_kept_cut   = 0; // How far a full card has lowered the limit, at most by half.
	uint64_t m_lru_uses = 0, m_lru_moves = 0; // Since the last statistics.
	std::vector<std::pair<ImageId, uint64_t>>         m_retired_images; // Unregistered; GC tick.
	uint32_t                                          m_reused_images = 0; // Since the last print.
	std::unordered_set<ImageId>                       m_download_images;
	std::mutex                                        m_write_back_mutex;
	std::vector<WriteBack>                            m_write_backs;
	std::vector<WriteBack>                            m_image_downloads; // Not yet published.
	void UpdateMetaFillRangeLocked();

	std::atomic<uint32_t>                             m_pending_write_backs {0};
	std::atomic<uint32_t>                             m_pending_image_downloads {0};
	std::atomic<uint64_t>                             m_meta_fill_seq {0};
	std::atomic<uint64_t>                             m_meta_fill_begin {UINT64_MAX};
	std::atomic<uint64_t>                             m_meta_fill_end {0};
	std::atomic<uint64_t>                             m_track_epoch {0};
	std::map<uint64_t, MetaDataInfo>                  m_surface_metas;
	std::map<uint64_t, MetaFill>                      m_meta_fills;
	uint64_t                                          m_total_used_memory  = 0;
	uint64_t                                          m_trigger_gc_memory  = 0;
	uint64_t                                          m_pressure_gc_memory = 1536ull * 1024 * 1024;
	uint64_t m_critical_gc_memory      = 3ull * 1024 * 1024 * 1024;
	uint64_t m_full_gc_memory          = 4ull * 1024 * 1024 * 1024; // The whole budget.
	uint64_t m_gc_tick                 = 0;
	bool     m_card_full               = false;
	// Frames in about 3 s, from 20 to 80, counted anew every 3 s.
	uint64_t                              m_frames_of_3s = 80;
	uint64_t                              m_3s_tick      = 0;
	std::chrono::steady_clock::time_point m_3s_start     = std::chrono::steady_clock::now();
	const ImageDesc* m_diag_lookup     = nullptr; // The FindImage under way.
	bool     m_readback_linear_images  = false;
	bool     m_readback_tiled_images   = false;
	bool     m_readback_storage_images = false;

	friend struct TextureCacheTestAccess;
	friend class BufferCache;
	friend class RenderExecutor;
	friend class ImageHeap;
	friend class ResolveCache;
	friend bool BcAlias::Matches(const ImageInfo&, const ImageInfo&);
	friend bool BcAlias::Publish(TextureCache&, Image&);
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_
