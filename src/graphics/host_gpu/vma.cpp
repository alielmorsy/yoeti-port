#include "graphics/host_gpu/vulkanCommon.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
#pragma clang diagnostic ignored "-Wunused-private-field"
#pragma clang diagnostic ignored "-Wunused-variable"
#endif

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <utility>

namespace Libs::Graphics {

// Every VkDeviceMemory in a device-local type gets the highest priority. At the default 0.5, one
// allocated while the card is full stays in system memory, although textures of the host heap that
// the driver placed on the card could make room. VMA cannot do this: its shared blocks have 0.5.
static uint32_t g_device_local_types = 0;

static VKAPI_ATTR VkResult VKAPI_CALL AllocateWithPriority(VkDevice                     device,
                                                           const VkMemoryAllocateInfo*  info,
                                                           const VkAllocationCallbacks* callbacks,
                                                           VkDeviceMemory*              memory) {
	const bool local = (g_device_local_types >> info->memoryTypeIndex & 1u) != 0;
	const VkMemoryPriorityAllocateInfoEXT priority {
	    .sType    = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT,
	    .pNext    = info->pNext,
	    .priority = local ? 1.0f : 0.5f};
	auto prioritized  = *info;
	prioritized.pNext = &priority;
	return VULKAN_HPP_DEFAULT_DISPATCHER.vkAllocateMemory(device, &prioritized, callbacks, memory);
}

bool GraphicContext::CreateAllocator() {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(instance == nullptr || physical_device == nullptr || device == nullptr ||
	        allocator != nullptr);

	VmaVulkanFunctions functions {};
	functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	functions.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
	if (memory_priority_enabled) {
		g_device_local_types = 0;
		for (uint32_t type = 0; type < physical_device_memory_properties.memoryTypeCount; type++) {
			g_device_local_types |= static_cast<uint32_t>(IsDeviceLocal(type)) << type;
		}
		functions.vkAllocateMemory = AllocateWithPriority;
	}

	VmaAllocatorCreateInfo info {};
	info.instance         = instance;
	info.physicalDevice   = physical_device;
	info.device           = device;
	info.pVulkanFunctions = &functions;
	info.vulkanApiVersion = VULKAN_TARGET_API_VERSION;
	info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	// VMA's 256 MiB blocks keep what a loading screen freed: up to 0.8 GB on a card that is full.
	info.preferredLargeHeapBlockSize = 64ull << 20u;
	if (memory_budget_ext_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
	}

	// Counted here because the caches ask on every collection, and VMA's own statistics by memory
	// type walk every allocation.
	VmaDeviceMemoryCallbacks callbacks {};
	callbacks.pUserData   = this;
	callbacks.pfnAllocate = [](VmaAllocator, uint32_t type, VkDeviceMemory, VkDeviceSize size, void* data) {
		auto& context = *static_cast<GraphicContext*>(data);
		context.m_device_memories++;
		if (!context.physical_device_memory_properties.memoryTypes[type].propertyFlags) {
			context.m_hidden_host_blocks += size;
		}
	};
	callbacks.pfnFree = [](VmaAllocator, uint32_t type, VkDeviceMemory, VkDeviceSize size, void* data) {
		auto& context = *static_cast<GraphicContext*>(data);
		context.m_device_memories--;
		if (!context.physical_device_memory_properties.memoryTypes[type].propertyFlags) {
			context.m_hidden_host_blocks -= size;
		}
	};
	info.pDeviceMemoryCallbacks = &callbacks;

	const auto result = static_cast<vk::Result>(vmaCreateAllocator(&info, &allocator));
	if (result != vk::Result::eSuccess) {
		LOGF("vmaCreateAllocator failed: %s\n", vk::to_string(result).c_str());
		return false;
	}
	if (physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu) {
		// Other device memory needs about 7.5 GiB, so cards up to 8 GiB reserve none for textures.
		// NVIDIA drivers still keep host-placed textures in video memory while there is room.
		constexpr uint64_t others = 7680ull << 20u;
		uint64_t           local  = 0;
		for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
			const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
			if (properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
				local = std::max<uint64_t>(local, properties.size);
			}
		}
		m_texture_device_limit = local > 8192ull << 20u ? local - others : 0;
		if (const auto* limit = std::getenv("KYTY_TEXTURE_VRAM_MB"); limit != nullptr) {
			m_texture_device_limit = std::strtoull(limit, nullptr, 10) << 20u;
		}
	}
	return true;
}

void GraphicContext::DestroyAllocator() {
	if (allocator == nullptr) {
		return;
	}
	vmaDestroyAllocator(allocator);
	allocator = nullptr;
}

void GraphicContext::LogMemoryBudget() const {
	if (allocator == nullptr || physical_device == nullptr) {
		return;
	}

	const auto& properties = physical_device_memory_properties;
	VmaBudget   budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	for (uint32_t i = 0; i < properties.memoryHeapCount; i++) {
		LOGF("VMA heap %u: usage=%" PRIu64 ", budget=%" PRIu64 ", allocation=%" PRIu64
		     ", blocks=%" PRIu64 "\n",
		     i, static_cast<uint64_t>(budgets[i].usage), static_cast<uint64_t>(budgets[i].budget),
		     static_cast<uint64_t>(budgets[i].statistics.allocationBytes),
		     static_cast<uint64_t>(budgets[i].statistics.blockBytes));
	}
}

static bool DisabledByEnvironment(const char* name) {
	const auto* value = std::getenv(name);
	return value != nullptr && value[0] == '0';
}

uint64_t GraphicContext::GetDeviceMemoryUsage() const {
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t usage = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const bool device_local =
		    static_cast<bool>(physical_device_memory_properties.memoryHeaps[heap].flags &
		                      vk::MemoryHeapFlagBits::eDeviceLocal);
		if (!discrete || device_local) {
			usage += budgets[heap].usage;
		}
	}
	return usage;
}

// System-memory blocks the driver charges to the card instead: usage missing from the host heap that
// the device heap shows beyond its own blocks. Past the host heap's budget they cannot leave the
// card, so they count again.
// Only blocks the host cannot map (`hidden`) are ever charged so.
static constexpr uint64_t MischargedHostBytes(const VmaBudget& host, const VmaBudget& device,
                                              uint64_t hidden) {
	const auto below = [](uint64_t value, uint64_t limit) {
		return limit > value ? limit - value : uint64_t {0};
	};
	return host.statistics.blockBytes > host.budget
	           ? 0
	           : std::min({below(host.usage, host.statistics.blockBytes),
	                       below(device.statistics.blockBytes, device.usage), hidden});
}
// In MB: an RTX 3070 Ti, a driver that charges each heap its own blocks, one that reports no host
// usage, system memory over its budget, and few blocks the host cannot map.
static_assert(MischargedHostBytes({{0, 0, 4256}, 573, 15556}, {{0, 0, 3659}, 8314, 7009}, 3808) == 3683);
static_assert(MischargedHostBytes({{0, 0, 4256}, 4500, 15556}, {{0, 0, 3659}, 4500, 7009}, 3808) == 0);
static_assert(MischargedHostBytes({{0, 0, 4256}, 0, 15556}, {{0, 0, 3659}, 3800, 7009}, 3808) == 141);
static_assert(MischargedHostBytes({{0, 0, 4256}, 573, 4000}, {{0, 0, 3659}, 8314, 7009}, 3808) == 0);
static_assert(MischargedHostBytes({{0, 0, 4256}, 0, 15556}, {{0, 0, 3659}, 8314, 7009}, 500) == 500);

uint64_t GraphicContext::GetCacheMemoryUsage() const {
	if (!CanReportMemoryUsage() || allocator == nullptr || DisabledByEnvironment("KYTY_CACHE_BUDGET_FIX") ||
	    physical_device_properties.deviceType != vk::PhysicalDeviceType::eDiscreteGpu) {
		return GetDeviceMemoryUsage();
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	VmaBudget host {};
	uint32_t  device = 0; // The card's largest heap, which the driver charges.
	uint64_t  usage  = 0;
	uint64_t  size   = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		if (properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
			usage += budgets[heap].usage;
			if (properties.size > size) {
				size   = properties.size;
				device = heap;
			}
			continue;
		}
		host.statistics.blockBytes += budgets[heap].statistics.blockBytes;
		host.usage += budgets[heap].usage;
		host.budget += budgets[heap].budget;
	}
	return usage - MischargedHostBytes(host, budgets[device], GetHiddenHostBlocks());
}

uint32_t GraphicContext::GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const auto count = physical_device_memory_properties.memoryHeapCount;
	for (uint32_t heap = 0; heap < count; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		heaps[heap] = {.usage        = budgets[heap].usage,
		               .budget       = budgets[heap].budget,
		               .allocations  = budgets[heap].statistics.allocationCount,
		               .allocated    = budgets[heap].statistics.allocationBytes,
		               .blocks       = budgets[heap].statistics.blockBytes,
		               .device_local = static_cast<bool>(properties.flags &
		                                                 vk::MemoryHeapFlagBits::eDeviceLocal)};
	}
	return count;
}

uint32_t GraphicContext::FindTransferQueueFamily(vk::PhysicalDevice device) {
	if (DisabledByEnvironment("KYTY_TRANSFER_READBACK")) {
		return static_cast<uint32_t>(-1);
	}
	const auto families = device.getQueueFamilyProperties();
	for (uint32_t family = 0; family < families.size(); family++) {
		const auto flags = families[family].queueFlags;
		if (families[family].queueCount != 0 && (flags & vk::QueueFlagBits::eTransfer) &&
		    !(flags & (vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute))) {
			return family;
		}
	}
	return static_cast<uint32_t>(-1);
}

bool GraphicContext::FinishedCopiesFirst() {
	static const bool enabled = !DisabledByEnvironment("KYTY_READY_TRANSFER_QUEUE");
	return enabled;
}

uint32_t GraphicContext::TransferQueueCount(vk::PhysicalDevice device, uint32_t family) {
	const auto families = device.getQueueFamilyProperties();
	return family < families.size() && FinishedCopiesFirst()
	           ? std::min(families[family].queueCount, 2u)
	           : 1u;
}

bool GraphicContext::SupportsSparseBuffers(vk::PhysicalDevice device, uint32_t family) {
	const auto families = device.getQueueFamilyProperties();
	const auto features = device.getFeatures();
	return !DisabledByEnvironment("KYTY_SPARSE_BDA") && family < families.size() &&
	       (families[family].queueFlags & vk::QueueFlagBits::eSparseBinding) &&
	       features.sparseBinding && features.sparseResidencyBuffer &&
	       device.getProperties().sparseProperties.residencyNonResidentStrict;
}

uint64_t GraphicContext::GetTotalMemoryBudget() const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t budget = 0;
	uint64_t local  = 0;
	uint64_t usage  = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		const bool  device_local =
		    static_cast<bool>(properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal);
		if (device_local) {
			local += properties.size;
		}
		if (!discrete || device_local) {
			budget += CanReportMemoryUsage() ? budgets[heap].budget : properties.size;
			usage += CanReportMemoryUsage() ? budgets[heap].usage : 0;
		}
	}
	if (discrete) {
		return budget - std::min<uint64_t>(budget / 8, 1024ull * 1024 * 1024);
	}
	constexpr uint64_t system_reserve = 8ull * 1024 * 1024 * 1024;
	const auto         available      = budget > usage ? budget - usage : uint64_t {0};
	return std::max(local, available > system_reserve ? available - system_reserve : uint64_t {0});
}

bool GraphicContext::CreateImage(const vk::ImageCreateInfo& image_info, VulkanImage& image,
                                 bool texture) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);

	VmaAllocationCreateInfo alloc_info {};
	// Not WITHIN_BUDGET: that would silently put late images, mostly render targets, in system
	// memory.
	alloc_info.usage = texture && m_texture_device_bytes >= m_texture_device_limit
	                       ? VMA_MEMORY_USAGE_AUTO_PREFER_HOST
	                       : VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	// Large images get memory of their own, which goes back to the driver with them. The driver
	// rounds it up to 64 KiB. A device promises only so many (4096 on NVIDIA), and VMA does not watch
	// the limit when asked for dedicated memory, so the last quarter is kept for shared blocks.
	const vk::DeviceImageMemoryRequirements query {.pCreateInfo = &image_info};
	if (m_device_memories < physical_device_properties.limits.maxMemoryAllocationCount / 4u * 3u &&
	    device.getImageMemoryRequirements(query).memoryRequirements.size >= 512u << 10u) {
		alloc_info.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
	}

	VmaAllocationInfo allocated {};
	vk::Image::CType native_image = VK_NULL_HANDLE;
	const auto        result       = static_cast<vk::Result>(
	    vmaCreateImage(allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info),
	                   &alloc_info, &native_image, &image.allocation, &allocated));
	image.image = native_image;
	if (result != vk::Result::eSuccess) {
		LogMemoryBudget();
		return false;
	}

	if (texture && IsDeviceLocal(allocated.memoryType)) {
		image.texture_device_bytes = allocated.size;
		m_texture_device_bytes += allocated.size;
	}
	image.format     = image_info.format;
	image.image_type = image_info.imageType;
	image.extent     = image_info.extent;
	image.layers     = image_info.arrayLayers;
	image.mip_levels = image_info.mipLevels;
	image.samples    = static_cast<uint32_t>(image_info.samples);
	image.usage      = image_info.usage;
	image.flags      = image_info.flags;
	image.state      = {.layout = image_info.initialLayout};
	image.subresource_states.clear();

	return true;
}

void GraphicContext::DeleteImage(VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image == nullptr || image.allocation == nullptr);

	CommandRecorder::DrainBeforeDestroy();
	vmaDestroyImage(allocator, image.image, image.allocation);
	m_texture_device_bytes -= std::exchange(image.texture_device_bytes, 0);
	image.image      = nullptr;
	image.allocation = nullptr;
}

} // namespace Libs::Graphics
