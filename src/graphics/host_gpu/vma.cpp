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
#include "graphics/host_gpu/renderer/masterSemaphore.h"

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
	info.preferredLargeHeapBlockSize = MemoryBlockSize;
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
	if (m_free_thread.joinable()) {
		m_free_thread.request_stop(); // It frees what is left first.
		m_free_thread.join();
	}
	device.destroySemaphore(texture_bind_semaphore, nullptr);
	texture_bind_semaphore = nullptr;
	texture_binds          = 0;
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
	return usage - std::min<uint64_t>(usage, m_freeing_device_bytes);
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
	usage -= MischargedHostBytes(host, budgets[device], GetHiddenHostBlocks());
	return usage - std::min<uint64_t>(usage, m_freeing_device_bytes);
}

bool GraphicContext::IsCardFull() const {
	return IsOverBudget(-static_cast<int64_t>(m_freeing_device_bytes));
}

bool GraphicContext::IsOverBudget(int64_t more) const {
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return false;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	uint64_t size = 0;
	bool     over = false;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		if ((properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal) && properties.size > size) {
			size = properties.size;
			over = static_cast<int64_t>(budgets[heap].usage) + more >
			       static_cast<int64_t>(budgets[heap].budget);
		}
	}
	return over;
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

// Large images get memory of their own, which goes back to the driver with them. The driver
// rounds it up to 64 KiB. A device promises only so many (4096 on NVIDIA), and VMA does not watch
// the limit when asked for dedicated memory, so the last quarter is kept for shared blocks.
VmaAllocationCreateFlags GraphicContext::DedicatedFlag(uint64_t size) const {
	return size >= 512u << 10u && m_device_memories < physical_device_properties.limits
	                                                          .maxMemoryAllocationCount / 4u * 3u
	           ? VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT
	           : 0;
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
	const vk::DeviceImageMemoryRequirements query {.pCreateInfo = &image_info};
	const auto size  = device.getImageMemoryRequirements(query).memoryRequirements.size;
	alloc_info.flags = DedicatedFlag(size);
	if (!texture && alloc_info.flags != 0) {
		WaitForRoom(size);
	}

	VmaAllocationInfo allocated {};
	vk::Image::CType native_image = VK_NULL_HANDLE;
	const auto        result       = Allocate([&] {
		return vmaCreateImage(allocator,
		                      static_cast<const vk::ImageCreateInfo::NativeType*>(image_info),
		                      &alloc_info, &native_image, &image.allocation, &allocated);
	});
	image.image = native_image;
	if (result != vk::Result::eSuccess) {
		LogMemoryBudget();
		return false;
	}
	DescribeImage(image_info, allocated, texture, image);
	return true;
}

bool GraphicContext::CreateImageFromLevel(vk::ImageCreateInfo info, uint32_t first_level,
                                          VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);
	info.flags |=
	    vk::ImageCreateFlagBits::eSparseBinding | vk::ImageCreateFlagBits::eSparseResidency;
	if (info.arrayLayers != 1 || first_level >= info.mipLevels ||
	    GetImageFormatProperties(info.format, info.imageType, info.tiling, info.usage, info.flags,
	                             nullptr) != vk::Result::eSuccess) {
		return false;
	}
	vk::Image native = nullptr;
	if (device.createImage(&info, nullptr, &native) != vk::Result::eSuccess) {
		return false;
	}
	const auto fail = [&] {
		device.destroyImage(native, nullptr);
		return false;
	};
	auto       requirements = static_cast<VkMemoryRequirements>(device.getImageMemoryRequirements(native));
	const auto sparse       = device.getImageSparseMemoryRequirements(native);
	if (sparse.size() != 1 || first_level > sparse.front().imageMipTailFirstLod) {
		return fail(); // The skipped levels share the tail's memory.
	}
	const auto& layout  = sparse.front();
	const auto  page    = layout.formatProperties.imageGranularity;
	const auto  tail    = std::min(layout.imageMipTailFirstLod, info.mipLevels);
	uint64_t    size    = 0;
	std::array<vk::SparseImageMemoryBind, 16> levels {};
	EXIT_IF(info.mipLevels > levels.size());
	for (uint32_t level = first_level; level < tail; level++) {
		const vk::Extent3D extent {std::max(info.extent.width >> level, 1u),
		                           std::max(info.extent.height >> level, 1u), 1u};
		levels[level] = {.subresource  = {vk::ImageAspectFlagBits::eColor, level, 0},
		                 .extent       = extent,
		                 .memoryOffset = size};
		size += requirements.alignment * ((extent.width + page.width - 1u) / page.width) *
		        ((extent.height + page.height - 1u) / page.height);
	}
	vk::SparseMemoryBind tail_bind {
	    .resourceOffset = layout.imageMipTailOffset, .size = layout.imageMipTailSize, .memoryOffset = size};
	const bool has_tail = tail < info.mipLevels;
	size += has_tail ? layout.imageMipTailSize : 0;
	requirements.size = size;

	VmaAllocationCreateInfo alloc_info {};
	alloc_info.flags          = DedicatedFlag(size);
	alloc_info.preferredFlags = m_texture_device_bytes >= m_texture_device_limit
	                                ? 0
	                                : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	VmaAllocationInfo allocated {};
	if (Allocate([&] {
		    return vmaAllocateMemory(allocator, &requirements, &alloc_info, &image.allocation,
		                             &allocated);
	    }) != vk::Result::eSuccess) {
		image.allocation = nullptr;
		return fail();
	}
	for (auto& bind: levels) {
		bind.memory = allocated.deviceMemory;
		bind.memoryOffset += allocated.offset;
	}
	tail_bind.memory = allocated.deviceMemory;
	tail_bind.memoryOffset += allocated.offset;
	const vk::SparseImageMemoryBindInfo level_binds {
	    .image = native, .bindCount = tail - std::min(first_level, tail), .pBinds = &levels[first_level]};
	const vk::SparseImageOpaqueMemoryBindInfo tail_binds {
	    .image = native, .bindCount = 1, .pBinds = &tail_bind};
	vk::BindSparseInfo bind_info {.imageOpaqueBindCount = has_tail ? 1u : 0u,
	                              .pImageOpaqueBinds    = &tail_binds,
	                              .imageBindCount       = level_binds.bindCount != 0 ? 1u : 0u,
	                              .pImageBinds          = &level_binds};
	const bool ready = ready_transfer_queue != nullptr; // Its copies never wait for the GPU.
	if (!ready) {
		CommandRecorder::SyncQueue();
	}
	{
		Common::LockGuard lock(ready ? ready_transfer_queue_mutex : queue_mutex);
		if (texture_bind_semaphore == nullptr) [[unlikely]] {
			texture_bind_semaphore = CreateTimeline(device);
		}
		// Binds of one queue may finish in any order, and the semaphore must only count up.
		const uint64_t before = texture_binds.load(std::memory_order_relaxed);
		image.bind            = before + 1u;
		const vk::TimelineSemaphoreSubmitInfo timeline {.waitSemaphoreValueCount   = 1,
		                                                .pWaitSemaphoreValues      = &before,
		                                                .signalSemaphoreValueCount = 1,
		                                                .pSignalSemaphoreValues    = &image.bind};
		bind_info.pNext                = &timeline;
		bind_info.waitSemaphoreCount   = 1;
		bind_info.pWaitSemaphores      = &texture_bind_semaphore;
		bind_info.signalSemaphoreCount = 1;
		bind_info.pSignalSemaphores    = &texture_bind_semaphore;
		RequireVulkanSuccess((ready ? ready_transfer_queue : queue).bindSparse(1, &bind_info, nullptr),
		                     "bind texture memory");
		texture_binds.store(image.bind, std::memory_order_release);
	}

	image.image = native;
	DescribeImage(info, allocated, true, image);
	image.first_level = first_level;
	return true;
}

void GraphicContext::DescribeImage(const vk::ImageCreateInfo& image_info,
                                   const VmaAllocationInfo& allocated, bool texture,
                                   VulkanImage& image) {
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
}

void GraphicContext::DeleteImage(VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image == nullptr || image.allocation == nullptr);

	CommandRecorder::DrainBeforeDestroy();
	Free({.image = image.image, .allocation = image.allocation, .bind = std::exchange(image.bind, 0)});
	m_texture_device_bytes -= std::exchange(image.texture_device_bytes, 0);
	image.image       = nullptr;
	image.allocation  = nullptr;
	image.first_level = 0;
}

void GraphicContext::DeleteBuffer(vk::Buffer buffer, VmaAllocation allocation) {
	EXIT_IF(allocator == nullptr || buffer == nullptr);

	CommandRecorder::DrainBeforeDestroy();
	Free({.buffer = buffer, .allocation = allocation});
}

void GraphicContext::Free(Freed freed) {
	// What is left to free still takes room on the card, and one frame can delete a whole scene.
	constexpr uint64_t MaxFreeingBytes = 128ull << 20u;
	if (freed.allocation != nullptr) [[likely]] {
		VmaAllocationInfo2 info {};
		vmaGetAllocationInfo2(allocator, freed.allocation, &info);
		freed.size = info.allocationInfo.size;
		// Shared blocks may stay. Of system memory, GetCacheMemoryUsage already leaves out what the
		// driver charges to the card.
		freed.device =
		    info.dedicatedMemory && IsDeviceLocal(info.allocationInfo.memoryType) ? freed.size : 0;
	}
	{
		std::unique_lock lock(m_free_mutex);
		if (!m_free_thread.joinable()) [[unlikely]] {
			m_free_thread = std::jthread([this](const std::stop_token& stop) { FreeThread(stop); });
		}
		m_free_done.wait(lock, [&] {
			return m_freeing_bytes == 0 || m_freeing_bytes + freed.size <= MaxFreeingBytes;
		});
		m_freeing_bytes += freed.size;
		m_freeing_device_bytes += freed.device;
		m_to_free.push(freed);
	}
	m_free_added.notify_one();
	static const bool ahead = !DisabledByEnvironment("KYTY_FREE_THREAD");
	if (!ahead) [[unlikely]] {
		WaitForFrees();
	}
}

void GraphicContext::WaitForFrees() {
	std::unique_lock lock(m_free_mutex);
	m_free_done.wait(lock, [this] { return m_to_free.empty(); });
}

void GraphicContext::WaitForRoom(uint64_t size) {
	if (m_freeing_device_bytes == 0 || !IsOverBudget(static_cast<int64_t>(size))) [[likely]] {
		return;
	}
	std::unique_lock lock(m_free_mutex);
	m_free_done.wait(lock, [this] { return m_freeing_device_bytes == 0; });
}

void GraphicContext::FreeThread(const std::stop_token& stop) {
	KYTY_PROFILER_THREAD("Thread_Free");
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// The GPU thread can wait for it, for a lock of the allocator or for room.
	(void)Common::Thread::SetCurrentPriorityHighest();
#endif
	std::unique_lock lock(m_free_mutex);
	// Once stopped, what is left is still freed.
	while (m_free_added.wait(lock, stop, [this] { return !m_to_free.empty(); })) {
		const auto freed = m_to_free.front();
		lock.unlock();
		if (freed.bind != 0) {
			// No submission may have waited for it yet.
			const vk::SemaphoreWaitInfo wait {.semaphoreCount = 1,
			                                  .pSemaphores    = &texture_bind_semaphore,
			                                  .pValues        = &freed.bind};
			RequireVulkanSuccess(device.waitSemaphores(&wait, UINT64_MAX), "wait for texture memory");
		}
		if (freed.image != nullptr) {
			vmaDestroyImage(allocator, freed.image, freed.allocation);
		} else {
			vmaDestroyBuffer(allocator, freed.buffer, freed.allocation);
		}
		lock.lock();
		m_to_free.pop();
		m_freeing_bytes -= freed.size;
		m_freeing_device_bytes -= freed.device;
		m_free_done.notify_all();
	}
}

} // namespace Libs::Graphics
