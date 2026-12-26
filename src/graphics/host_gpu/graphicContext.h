#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/threads.h"
#include "graphics/host_gpu/vulkanCommon.h" // IWYU pragma: export

#include <atomic>
#include <condition_variable>
#include <map>
#include <mutex>
#include <queue>
#include <span>
#include <thread>
#include <tuple>
#include <vector>
#include <vk_mem_alloc.h>

namespace Libs::Graphics {

struct VulkanImage;

inline constexpr uint32_t VULKAN_TARGET_API_VERSION = VK_API_VERSION_1_3;

struct GraphicContext {
	vk::Instance                       instance                              = nullptr;
	vk::DebugUtilsMessengerEXT         debug_messenger                       = nullptr;
	vk::PhysicalDevice                 physical_device                       = nullptr;
	vk::PhysicalDeviceProperties       physical_device_properties            = {};
	vk::PhysicalDeviceMemoryProperties physical_device_memory_properties     = {};
	vk::Device                         device                                = nullptr;
	VmaAllocator                       allocator                             = nullptr;
	bool                               memory_budget_ext_enabled             = false;
	bool                               memory_priority_enabled               = false;
	bool                               compute_subgroup_size_control_enabled = false;
	bool                               shader_image_int64_atomics_enabled    = false;
	bool                               attachment_feedback_loop_enabled      = false;
	// A pipeline may name color targets that a draw does not bind.
	bool                               unused_attachments_enabled            = false;
	bool                               provoking_vertex_last_enabled         = false;
	bool                               maintenance8_enabled                  = false;
	bool                               robust_buffer_access_enabled          = false;
	bool                               native_f16_enabled                    = false;
	bool                               vulkan_memory_model_enabled           = false;
	bool                               ray_query_enabled                     = false;
	bool                               r8_srgb_views                         = false;
	bool                               r8g8_srgb_views                       = false;
	bool                               r4g4b4a4_render_targets               = false;
	bool                               conditional_rendering_enabled         = false;
	bool                               sampler_filter_minmax_enabled         = false;
	bool                               draw_indirect_count_enabled           = false;
	bool                               occlusion_queries_enabled             = false;
	bool                               occlusion_query_precise_enabled       = false;
	bool                               supports_block_texel_view              = false;
	bool                                      mesh_shader_enabled                   = false;
	vk::PhysicalDeviceMeshShaderPropertiesEXT mesh_shader_properties                = {};
	uint32_t                           subgroup_size                         = 0;
	uint32_t                           min_subgroup_size                     = 0;
	uint32_t                           max_subgroup_size                     = 0;
	uint32_t                           max_push_descriptors                  = 0;
	uint32_t                           device_clock_period_ps                = 0;
	vk::DescriptorSetLayout            image_heap_layout                     = nullptr;
	Common::Mutex                      queue_mutex;
	uint32_t                           queue_family = static_cast<uint32_t>(-1);
	vk::Queue                          queue        = nullptr;
	// Dedicated async compute family/queue when available; falls back to `queue` otherwise.
	uint32_t                           compute_queue_family        = static_cast<uint32_t>(-1);
	vk::Queue                          compute_queue               = nullptr;
	Common::Mutex                      compute_queue_mutex;
	bool                               has_dedicated_compute_queue = false;
	// Whether the renderer submits to it, see KYTY_ASYNC_COMPUTE.
	bool                               async_compute               = false;
	// A copy-only family's queue for buffer readbacks, or null.
	uint32_t                           transfer_queue_family = static_cast<uint32_t>(-1);
	vk::Queue                          transfer_queue        = nullptr;
	// The family's second queue, or null. A queue runs its submissions in order, so copies of
	// finished writes go here, past those that wait for the GPU.
	vk::Queue                          ready_transfer_queue  = nullptr;
	Common::Mutex                      transfer_queue_mutex;       // Protects transfer_queue.
	Common::Mutex                      ready_transfer_queue_mutex; // Protects ready_transfer_queue.

	[[nodiscard]] Common::Mutex& ComputeQueueMutex() noexcept {
		return has_dedicated_compute_queue ? compute_queue_mutex : queue_mutex;
	}
	// Partially resident buffers whose unbound ranges read zero, bound on `queue`.
	bool                               sparse_buffers_enabled = false;
	// Finest levels of large compressed textures that get no memory. 0 without sparse images.
	uint32_t                           skipped_texture_levels = 0;
	// Counts the binds of memory to such textures, and the semaphore signaled with the number of each.
	// The first submission of a scheduler after a bind waits for it, see CommandScheduler::Submit.
	std::atomic<uint64_t>              texture_binds {0};
	vk::Semaphore                      texture_bind_semaphore = nullptr; // Set before the first is counted.

	[[nodiscard]] const vk::PhysicalDeviceProperties& GetPhysicalDeviceProperties() const {
		return physical_device_properties;
	}

	[[nodiscard]] vk::FormatProperties GetFormatProperties(vk::Format format) const {
		std::scoped_lock lock(m_format_properties_mutex);
		auto [it, inserted] = m_format_properties.try_emplace(format);
		if (inserted) {
			physical_device.getFormatProperties(format, &it->second);
		}
		return it->second;
	}

	// Sampled views of format filter linearly, as guest samplers may.
	[[nodiscard]] bool SamplesFiltered(vk::Format format) const {
		constexpr vk::FormatFeatureFlags features =
		    vk::FormatFeatureFlagBits::eSampledImage |
		    vk::FormatFeatureFlagBits::eSampledImageFilterLinear;
		return (GetFormatProperties(format).optimalTilingFeatures & features) == features;
	}

	[[nodiscard]] vk::Result GetImageFormatProperties(vk::Format format, vk::ImageType type,
	                                                  vk::ImageTiling            tiling,
	                                                  vk::ImageUsageFlags        usage,
	                                                  vk::ImageCreateFlags       flags,
	                                                  vk::ImageFormatProperties* properties) const {
		using Key = std::tuple<vk::Format, vk::ImageType, vk::ImageTiling, vk::ImageUsageFlags,
		                       vk::ImageCreateFlags>;
		std::scoped_lock lock(m_image_format_properties_mutex);
		auto [it, inserted] =
		    m_image_format_properties.try_emplace(Key {format, type, tiling, usage, flags});
		if (inserted) {
			it->second.first = physical_device.getImageFormatProperties(format, type, tiling, usage,
			                                                            flags, &it->second.second);
		}
		if (properties != nullptr) {
			*properties = it->second.second;
		}
		return it->second.first;
	}

	[[nodiscard]] bool SupportsComputeWave64() const noexcept {
		return subgroup_size == 64u || compute_subgroup_size_control_enabled;
	}

	[[nodiscard]] vk::DeviceSize StorageMinAlignment() const {
		const auto alignment = physical_device_properties.limits.minStorageBufferOffsetAlignment;
		return alignment != 0 ? alignment : 1;
	}

	[[nodiscard]] bool CreateAllocator();
	void               DestroyAllocator();
	void               LogMemoryBudget() const;
	[[nodiscard]] bool CanReportMemoryUsage() const noexcept { return memory_budget_ext_enabled; }
	[[nodiscard]] uint64_t GetDeviceMemoryUsage() const;
	// What the caches compare with their budget: GetDeviceMemoryUsage without the system-memory
	// blocks the driver charges to the card, while system memory has room for them.
	[[nodiscard]] uint64_t GetCacheMemoryUsage() const;
	// Whether the process holds more of the card than Windows grants it, those blocks included.
	[[nodiscard]] bool     IsCardFull() const;
	// Whether copies of finished writes may not wait behind others (KYTY_READY_TRANSFER_QUEUE=0: off).
	[[nodiscard]] static bool     FinishedCopiesFirst();
	[[nodiscard]] static uint32_t TransferQueueCount(vk::PhysicalDevice device, uint32_t family);
	[[nodiscard]] uint64_t GetTotalMemoryBudget() const;
	// Bytes of host-heap blocks the host cannot map. NVIDIA charges them to the device heap.
	[[nodiscard]] uint64_t GetHiddenHostBlocks() const noexcept { return m_hidden_host_blocks; }
	// The first copy-only queue family, or -1. KYTY_TRANSFER_READBACK=0 hides it.
	[[nodiscard]] static uint32_t FindTransferQueueFamily(vk::PhysicalDevice device);
	// Whether `family` can bind sparse buffers whose unbound ranges read zero.
	// KYTY_SPARSE_BDA=0 turns them off.
	[[nodiscard]] static bool SupportsSparseBuffers(vk::PhysicalDevice device, uint32_t family);

	struct HeapUsage {
		uint64_t usage        = 0; // Whole process, as reported by VK_EXT_memory_budget.
		uint64_t budget       = 0;
		uint32_t allocations  = 0;
		uint64_t allocated    = 0; // Bytes in VMA allocations.
		uint64_t blocks       = 0; // Bytes in the VkDeviceMemory blocks holding them.
		bool     device_local = false;
	};
	[[nodiscard]] uint32_t GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const;
	// Block-compressed textures beyond their share of device memory go to system memory, so that
	// render targets and buffers, which the GPU reads and writes far more, stay in device memory.
	[[nodiscard]] bool     CreateImage(const vk::ImageCreateInfo& info, VulkanImage& image,
	                                   bool texture = false);
	[[nodiscard]] bool     IsDeviceLocal(uint32_t memory_type) const {
		return static_cast<bool>(physical_device_memory_properties.memoryTypes[memory_type].propertyFlags &
		                         vk::MemoryPropertyFlagBits::eDeviceLocal);
	}
	// A compressed texture whose levels before first_level have no memory: writes to them are
	// dropped, so views must not read them. False if the device cannot do it.
	[[nodiscard]] bool     CreateImageFromLevel(vk::ImageCreateInfo info, uint32_t first_level,
	                                            VulkanImage& image);
	void                   DeleteImage(VulkanImage& image);
	// Destroys a buffer the GPU is done with, as DeleteImage does. The driver takes long to free memory,
	// so another thread does it, and the caller waits only while too much is left to free.
	// KYTY_FREE_THREAD=0: the caller waits for it every time.
	void                   DeleteBuffer(vk::Buffer buffer, VmaAllocation allocation);
	// Until all that was deleted is freed.
	void                   WaitForFrees();
	// Before `size` bytes of the card are allocated that must not end up in system memory: over its
	// budget Windows moves memory there instead of failing, so what is being freed has to go first.
	void                   WaitForRoom(uint64_t size);
	// The result of `allocate`, which runs again after the frees if it fails.
	template <typename Function>
	[[nodiscard]] vk::Result Allocate(Function&& allocate) {
		auto result = allocate();
		if (result != VK_SUCCESS) [[unlikely]] {
			WaitForFrees();
			result = allocate();
		}
		return static_cast<vk::Result>(result);
	}
	// Of the shared blocks. What takes more than half of one gets memory of its own.
	static constexpr uint64_t MemoryBlockSize = 64ull << 20u;

	uint32_t screen_width  = 0;
	uint32_t screen_height = 0;

private:
	// Whether the card would be over its budget with `more` bytes.
	[[nodiscard]] bool                     IsOverBudget(int64_t more) const;
	[[nodiscard]] VmaAllocationCreateFlags DedicatedFlag(uint64_t size) const;
	void DescribeImage(const vk::ImageCreateInfo& info, const VmaAllocationInfo& allocated,
	                   bool texture, VulkanImage& image);

	struct Freed {
		vk::Image     image      = nullptr; // Or a buffer.
		vk::Buffer    buffer     = nullptr;
		VmaAllocation allocation = nullptr;
		uint64_t      bind       = 0; // See VulkanImage::bind.
		uint64_t      size       = 0;
		uint64_t      device     = 0; // Bytes of the card that it surely gives back.
	};
	void Free(Freed freed);
	void FreeThread(const std::stop_token& stop);

	uint64_t              m_texture_device_limit = UINT64_MAX;
	std::atomic<uint64_t> m_texture_device_bytes {0};
	std::atomic<uint64_t> m_hidden_host_blocks {0};
	std::atomic<uint32_t> m_device_memories {0}; // Live VkDeviceMemory objects.
	mutable std::mutex                                 m_format_properties_mutex;
	mutable std::map<vk::Format, vk::FormatProperties> m_format_properties;
	mutable std::mutex                                 m_image_format_properties_mutex;
	mutable std::map<std::tuple<vk::Format, vk::ImageType, vk::ImageTiling, vk::ImageUsageFlags,
	                            vk::ImageCreateFlags>,
	                 std::pair<vk::Result, vk::ImageFormatProperties>>
	    m_image_format_properties;

	std::mutex                  m_free_mutex;
	std::condition_variable_any m_free_added;
	std::condition_variable     m_free_done;
	std::queue<Freed>           m_to_free; // The one being freed stays in front.
	uint64_t                    m_freeing_bytes = 0;
	std::atomic<uint64_t>       m_freeing_device_bytes {0}; // Still in the driver's usage.
	std::jthread                m_free_thread; // Last: it ends before what it uses.
};

struct VulkanImageState {
	vk::PipelineStageFlags2 pl_stage    = vk::PipelineStageFlagBits2::eAllCommands;
	vk::AccessFlags2        access_mask = vk::AccessFlagBits2::eNone;
	vk::ImageLayout         layout      = vk::ImageLayout::eUndefined;
	// Last used by a guest dispatch; those are ordered by CommandBuffer::BeginCompute.
	bool by_dispatch = false;
};

struct VulkanImage {
	VulkanImage() = default;
	KYTY_CLASS_NO_COPY(VulkanImage);

	vk::Format                    format      = vk::Format::eUndefined;
	vk::ImageType                 image_type  = vk::ImageType::e2D;
	vk::Extent3D                  extent      = {1, 1, 1};
	uint32_t                      layers      = 1;
	uint32_t                      mip_levels  = 1;
	uint32_t                      first_level = 0; // The finest one with memory.
	uint32_t                      samples     = 1;
	vk::ImageUsageFlags           usage       = {};
	vk::ImageCreateFlags          flags       = {};
	vk::Image                     image       = nullptr;
	VulkanImageState              state;
	std::vector<VulkanImageState> subresource_states;
	VmaAllocation                allocation = nullptr;
	uint64_t                     texture_device_bytes = 0; // Counted against the textures' share.
	uint64_t                     bind = 0; // Of its memory, in GraphicContext::texture_binds, or 0.
};



} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_ */
