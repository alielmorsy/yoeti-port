#include "common/emulatorConfig.h"
#include "graphics/host_gpu/renderer/upscaler/frameGeneration.h"
#include "graphics/presentation/framePacing.h"

#include <SDL3/SDL_loadso.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <string_view>
#include <vector>

// The shader-compile HUD, which creating a feature reports to, is not part of these tests.
namespace Libs::Graphics {
void BeginLiveShaderCompile(uint64_t, bool) noexcept {}
void EndLiveShaderCompile(uint32_t, bool) noexcept {}
} // namespace Libs::Graphics

namespace {

using namespace Libs::Graphics;
using namespace std::chrono_literals;
using Step = FrameGenerationLimit::Step;
using Time = FrameSchedule::Clock::time_point;

TEST(FrameGenerationLimit, KeepsToThePercentage) {
	for (uint32_t percent = 1; percent <= 100; ++percent) {
		FrameGenerationLimit limit(percent);
		uint32_t             generated = 0;
		for (uint32_t real = 1; real <= 1000; ++real) {
			const auto planned = limit.Plan(true);
			const auto step    = limit.Next(true, true);
			ASSERT_EQ(step, planned);
			generated += step == Step::Generate ? 1 : 0;
			ASSERT_LE(generated * 100, real * percent) << percent << " % after " << real;
		}
		EXPECT_GE(generated, 1000 * percent / 100 - 1) << percent;
	}
}

TEST(FrameGenerationLimit, TwentyPercentFillsEveryFifthGapAndRecordsTheFrameBefore) {
	FrameGenerationLimit limit(20);
	for (int round = 0; round < 3; ++round) {
		for (const auto step: {Step::None, Step::None, Step::None, Step::Record, Step::Generate}) {
			EXPECT_EQ(limit.Next(true, true), step) << round;
		}
	}
}

TEST(FrameGenerationLimit, FillsNoGapWithoutInputsOrAcrossABreak) {
	FrameGenerationLimit limit(100);
	EXPECT_EQ(limit.Next(true, true), Step::Record);
	EXPECT_EQ(limit.Next(true, true), Step::Generate);
	EXPECT_EQ(limit.Next(true, false), Step::Record); // A cut.
	EXPECT_EQ(limit.Next(true, true), Step::Generate);
	EXPECT_EQ(limit.Next(false, true), Step::None); // A menu.
	EXPECT_EQ(limit.Next(true, true), Step::Record);
	EXPECT_EQ(limit.Next(true, true), Step::Generate);

	// Gaps left empty in a long menu are not made up for.
	FrameGenerationLimit slow(20);
	for (int i = 0; i < 100; ++i) {
		EXPECT_EQ(slow.Next(false, true), Step::None);
	}
	int generated = 0;
	for (int i = 0; i < 10; ++i) {
		generated += slow.Next(true, true) == Step::Generate ? 1 : 0;
	}
	EXPECT_LE(generated, 3);
}

// Shown minus depicted time must not change, or motion changes its speed.
TEST(FrameSchedule, EveryPictureIsShownTheSameTimeAfterItsMoment) {
	for (const uint32_t percent: {20u, 50u, 100u}) {
		FrameGenerationLimit limit(percent);
		FrameSchedule        schedule;
		const Time           start = Time {} + 1h;
		for (int i = 0; i < 40; ++i) {
			const auto now   = start + i * 80ms;
			const bool made  = limit.Next(true, true) == Step::Generate;
			const auto times = schedule.Arrive(now, true, made);
			if (i < 2) {
				continue; // The delay is not known yet.
			}
			EXPECT_EQ(times.real - now, 40ms);
			ASSERT_EQ(times.generated.has_value(), made);
			if (made) {
				EXPECT_EQ(*times.generated, now); // Depicts now - 40 ms.
			}
		}
	}
}

TEST(FrameSchedule, StaysInOrderWithUnevenFrames) {
	FrameSchedule schedule;
	Time          now   = Time {} + 1h;
	Time          shown = now;
	for (const auto gap: {33ms, 33ms, 90ms, 20ms, 5ms, 60ms, 95ms, 16ms, 400ms, 33ms, 33ms}) {
		now += gap;
		const auto times = schedule.Arrive(now, true, true);
		EXPECT_GE(times.real, now);
		EXPECT_LE(times.real, std::max(now + 50ms, shown));
		EXPECT_GE(times.real, shown);
		if (times.generated) {
			EXPECT_LE(gap, 100ms);
			EXPECT_GE(*times.generated, now);
			EXPECT_GE(*times.generated, shown);
			EXPECT_LT(*times.generated, times.real);
		}
		shown = times.real;
	}
}

TEST(FrameSchedule, ShowsFramesWithoutMotionVectorsAtOnce) {
	FrameSchedule schedule;
	Time          now = Time {} + 1h;
	for (int i = 0; i < 5; ++i) {
		(void)schedule.Arrive(now += 33ms, true, false);
	}
	const auto times = schedule.Arrive(now += 33ms, false, true);
	EXPECT_EQ(times.real, now);
	EXPECT_FALSE(times.generated.has_value());
}

TEST(FrameGeneration, ReadsTheCamera) {
	constexpr float NEAR_PLANE = 0.1f, FAR_PLANE = 5000.0f, TANGENT = 0.5f;
	const float     finite[4] {-NEAR_PLANE / (FAR_PLANE - NEAR_PLANE),
	                NEAR_PLANE * FAR_PLANE / (FAR_PLANE - NEAR_PLANE), 0.9f, TANGENT};
	auto            camera = FrameGeneration::ReadCamera(finite, 1.0f);
	ASSERT_TRUE(camera.has_value());
	EXPECT_NEAR(camera->near_plane, NEAR_PLANE, 1e-4f);
	EXPECT_NEAR(camera->far_plane, FAR_PLANE, 5.0f);
	EXPECT_NEAR(camera->vertical_fov, 0.9273f, 1e-3f);

	const float infinite[4] {-std::numeric_limits<float>::epsilon(), NEAR_PLANE, 0.9f, TANGENT};
	camera = FrameGeneration::ReadCamera(infinite, 0.0f);
	ASSERT_TRUE(camera.has_value());
	EXPECT_NEAR(camera->near_plane, NEAR_PLANE, 1e-4f);
	EXPECT_EQ(camera->far_plane, 0.0f);
	EXPECT_EQ(camera->meters, 1.0f);

	const float none[4] {};
	EXPECT_FALSE(FrameGeneration::ReadCamera(none, 1.0f).has_value());
}

TEST(FrameGeneration, IsOffByDefault) {
	Config::Initialize();
	Config::ConfigOptions options;
	EXPECT_FALSE(options.frame_generation);
	EXPECT_EQ(options.frame_generation_max, 20u);
	Config::Load(options);
	FrameGeneration::Load();
	EXPECT_FALSE(FrameGeneration::Enabled());
	Config::Shutdown();
}

VKAPI_ATTR vk::Bool32 VKAPI_CALL
CountError(vk::DebugUtilsMessageSeverityFlagBitsEXT, vk::DebugUtilsMessageTypeFlagsEXT,
           const vk::DebugUtilsMessengerCallbackDataEXT* data, void* user) {
	if (!FrameGeneration::IsKnownError(data->pMessageIdName, data->pMessage)) {
		std::printf("validation: %s\n", data->pMessage);
		++*static_cast<int*>(user);
	}
	return VK_FALSE;
}

struct TestImage {
	vk::Image        image;
	vk::DeviceMemory memory;
	vk::Format       format;
	uint32_t         width;
	uint32_t         height;

	[[nodiscard]] Dlss::Resource Describe(bool write) const {
		return {.image      = static_cast<VkImage>(image),
		        .format     = static_cast<VkFormat>(format),
		        .width      = width,
		        .height     = height,
		        .read_write = write};
	}
};

// A bright square moves to the right over a dark ground: between the pictures it must be half way.
// Runs at the sizes of Ghost of Yotei and prints what that costs. Needs the DLLs in fsr\.
TEST(FrameGeneration, InterpolatesOnTheGpuWithoutValidationErrors) {
	Config::Initialize();
	Config::ConfigOptions options;
	options.frame_generation = true;
	Config::Load(options);
	FrameGeneration::Load();
	auto* loader = SDL_LoadObject("vulkan-1.dll");
	if (!FrameGeneration::Enabled() || loader == nullptr) {
		FrameGeneration::Shutdown();
		Config::Shutdown();
		GTEST_SKIP() << "no FidelityFX DLLs or no Vulkan";
	}
	VULKAN_HPP_DEFAULT_DISPATCHER.init(reinterpret_cast<PFN_vkGetInstanceProcAddr>(
	    SDL_LoadFunction(loader, "vkGetInstanceProcAddr")));

	int                             errors = 0;
	const vk::ApplicationInfo       app {.apiVersion = VK_API_VERSION_1_3};
	const std::array                layers {"VK_LAYER_KHRONOS_validation"};
	const std::array                instance_extensions {VK_EXT_DEBUG_UTILS_EXTENSION_NAME};
	vk::InstanceCreateInfo          instance_info {.pApplicationInfo = &app};
	const auto available_layers = EnumerateVulkan<vk::LayerProperties>(
	    "layers", [](uint32_t* count, vk::LayerProperties* values) {
		    return vk::enumerateInstanceLayerProperties(count, values);
	    });
	const bool validation =
	    std::ranges::any_of(available_layers, [&](const vk::LayerProperties& layer) {
		    return std::string_view(layer.layerName.data()) == layers[0];
	    });
	if (validation) {
		instance_info.enabledLayerCount       = 1;
		instance_info.ppEnabledLayerNames     = layers.data();
		instance_info.enabledExtensionCount   = 1;
		instance_info.ppEnabledExtensionNames = instance_extensions.data();
	}
	vk::Instance instance;
	ASSERT_EQ(vk::createInstance(&instance_info, nullptr, &instance), vk::Result::eSuccess);
	VULKAN_HPP_DEFAULT_DISPATCHER.init(instance);
	vk::DebugUtilsMessengerEXT messenger;
	if (validation) {
		const vk::DebugUtilsMessengerCreateInfoEXT info {
		    .messageSeverity = vk::DebugUtilsMessageSeverityFlagBitsEXT::eError,
		    .messageType     = vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation,
		    .pfnUserCallback = CountError,
		    .pUserData       = &errors};
		ASSERT_EQ(instance.createDebugUtilsMessengerEXT(&info, nullptr, &messenger),
		          vk::Result::eSuccess);
	}

	const auto devices = EnumerateVulkan<vk::PhysicalDevice>(
	    "devices", [&](uint32_t* count, vk::PhysicalDevice* values) {
		    return instance.enumeratePhysicalDevices(count, values);
	    });
	ASSERT_FALSE(devices.empty());
	auto physical = devices[0];
	for (const auto candidate: devices) {
		if (candidate.getProperties().deviceType == vk::PhysicalDeviceType::eDiscreteGpu) {
			physical = candidate;
			break;
		}
	}
	const auto families = physical.getQueueFamilyProperties();
	uint32_t   family   = 0;
	while (family < families.size() &&
	       !(families[family].queueFlags & vk::QueueFlagBits::eGraphics)) {
		++family;
	}
	ASSERT_LT(family, families.size());

	// The features that vulkanWindow.cpp turns on for this library.
	vk::StructureChain<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan12Features,
	                   vk::PhysicalDeviceVulkan13Features,
	                   vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR>
	    supported;
	const std::array device_extensions {VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME};
	const auto       available_extensions = EnumerateVulkan<vk::ExtensionProperties>(
	    "device extensions", [&](uint32_t* count, vk::ExtensionProperties* values) {
		    return physical.enumerateDeviceExtensionProperties(nullptr, count, values);
	    });
	const bool derivatives =
	    std::ranges::any_of(available_extensions, [&](const vk::ExtensionProperties& extension) {
		    return std::string_view(extension.extensionName.data()) == device_extensions[0];
	    });
	if (!derivatives) {
		supported.unlink<vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR>();
	}
	physical.getFeatures2(&supported.get<vk::PhysicalDeviceFeatures2>());
	const auto& core = supported.get<vk::PhysicalDeviceFeatures2>().features;
	const auto& in12 = supported.get<vk::PhysicalDeviceVulkan12Features>();
	const auto& in13 = supported.get<vk::PhysicalDeviceVulkan13Features>();
	const float priority = 1.0f;
	const vk::DeviceQueueCreateInfo queue_info {
	    .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
	vk::StructureChain<vk::DeviceCreateInfo, vk::PhysicalDeviceFeatures2,
	                   vk::PhysicalDeviceVulkan12Features, vk::PhysicalDeviceVulkan13Features,
	                   vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR>
	    create;
	auto& device_info                = create.get<vk::DeviceCreateInfo>();
	device_info.queueCreateInfoCount = 1;
	device_info.pQueueCreateInfos    = &queue_info;
	if (derivatives) {
		device_info.enabledExtensionCount   = 1;
		device_info.ppEnabledExtensionNames = device_extensions.data();
		auto& linear = create.get<vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR>();
		linear.computeDerivativeGroupLinear =
		    supported.get<vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR>()
		        .computeDerivativeGroupLinear;
	} else {
		create.unlink<vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR>();
	}
	auto& features                                = create.get<vk::PhysicalDeviceFeatures2>().features;
	features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
	features.shaderStorageImageReadWithoutFormat  = core.shaderStorageImageReadWithoutFormat;
	features.shaderInt16                          = core.shaderInt16;
	auto& features12                              = create.get<vk::PhysicalDeviceVulkan12Features>();
	features12.shaderFloat16                      = in12.shaderFloat16;
	features12.shaderInt8                         = in12.shaderInt8;
	features12.separateDepthStencilLayouts        = in12.separateDepthStencilLayouts;
	auto& features13                              = create.get<vk::PhysicalDeviceVulkan13Features>();
	features13.synchronization2                   = VK_TRUE;
	features13.subgroupSizeControl                = in13.subgroupSizeControl;
	features13.computeFullSubgroups               = in13.computeFullSubgroups;
	features13.shaderIntegerDotProduct            = in13.shaderIntegerDotProduct;
	vk::Device device;
	ASSERT_EQ(physical.createDevice(&create.get<vk::DeviceCreateInfo>(), nullptr, &device),
	          vk::Result::eSuccess);
	VULKAN_HPP_DEFAULT_DISPATCHER.init(device);
	vk::Queue queue;
	device.getQueue(family, 0, &queue);
	FrameGeneration::Init(physical, device, VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr);
	ASSERT_TRUE(FrameGeneration::Enabled());

	const auto memories = physical.getMemoryProperties();
	const auto allocate = [&](const vk::MemoryRequirements& needs, vk::MemoryPropertyFlags flags) {
		uint32_t type = 0;
		while (type < memories.memoryTypeCount &&
		       ((needs.memoryTypeBits >> type & 1u) == 0 ||
		        (memories.memoryTypes[type].propertyFlags & flags) != flags)) {
			++type;
		}
		const vk::MemoryAllocateInfo info {.allocationSize = needs.size, .memoryTypeIndex = type};
		vk::DeviceMemory             memory;
		EXPECT_EQ(device.allocateMemory(&info, nullptr, &memory), vk::Result::eSuccess);
		return memory;
	};
	const auto make_image = [&](vk::Format format, uint32_t width, uint32_t height, bool storage) {
		TestImage                 image {.format = format, .width = width, .height = height};
		const vk::ImageCreateInfo info {
		    .imageType   = vk::ImageType::e2D,
		    .format      = format,
		    .extent      = {width, height, 1},
		    .mipLevels   = 1,
		    .arrayLayers = 1,
		    .samples     = vk::SampleCountFlagBits::e1,
		    .tiling      = vk::ImageTiling::eOptimal,
		    .usage = vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst |
		             vk::ImageUsageFlagBits::eSampled |
		             (storage ? vk::ImageUsageFlagBits::eStorage : vk::ImageUsageFlags {})};
		EXPECT_EQ(device.createImage(&info, nullptr, &image.image), vk::Result::eSuccess);
		image.memory = allocate(device.getImageMemoryRequirements(image.image),
		                        vk::MemoryPropertyFlagBits::eDeviceLocal);
		EXPECT_EQ(device.bindImageMemory(image.image, image.memory, 0), vk::Result::eSuccess);
		return image;
	};

	constexpr uint32_t WIDTH = 2560, HEIGHT = 1440, RENDER_WIDTH = 1792, RENDER_HEIGHT = 1008;
	constexpr uint32_t SIDE = 240, TOP = 600, MOVE = 160;
	constexpr std::array<uint32_t, 2> LEFT {400, 400 + MOVE}; // Of the square in each picture.
	const std::array colors {
	    make_image(vk::Format::eA2B10G10R10UnormPack32, WIDTH, HEIGHT, false),
	    make_image(vk::Format::eA2B10G10R10UnormPack32, WIDTH, HEIGHT, false)};
	const std::array depths {
	    make_image(vk::Format::eR32Sfloat, RENDER_WIDTH, RENDER_HEIGHT, false),
	    make_image(vk::Format::eR32Sfloat, RENDER_WIDTH, RENDER_HEIGHT, false)};
	const std::array motions {
	    make_image(vk::Format::eR16G16Sfloat, RENDER_WIDTH, RENDER_HEIGHT, false),
	    make_image(vk::Format::eR16G16Sfloat, RENDER_WIDTH, RENDER_HEIGHT, false)};
	const auto output = make_image(vk::Format::eA2B10G10R10UnormPack32, WIDTH, HEIGHT, true);

	constexpr vk::DeviceSize   STAGING = vk::DeviceSize {WIDTH} * HEIGHT * 4;
	const vk::BufferCreateInfo buffer_info {.size  = STAGING,
	                                        .usage = vk::BufferUsageFlagBits::eTransferSrc |
	                                                 vk::BufferUsageFlagBits::eTransferDst};
	vk::Buffer                 staging;
	ASSERT_EQ(device.createBuffer(&buffer_info, nullptr, &staging), vk::Result::eSuccess);
	const auto staging_memory = allocate(device.getBufferMemoryRequirements(staging),
	                                     vk::MemoryPropertyFlagBits::eHostVisible |
	                                         vk::MemoryPropertyFlagBits::eHostCoherent);
	ASSERT_EQ(device.bindBufferMemory(staging, staging_memory, 0), vk::Result::eSuccess);
	void* mapped = nullptr;
	ASSERT_EQ(device.mapMemory(staging_memory, 0, STAGING, {}, &mapped), vk::Result::eSuccess);
	auto* pixels = static_cast<uint32_t*>(mapped);

	const vk::CommandPoolCreateInfo pool_info {.queueFamilyIndex = family};
	vk::CommandPool                 pool;
	ASSERT_EQ(device.createCommandPool(&pool_info, nullptr, &pool), vk::Result::eSuccess);
	const vk::QueryPoolCreateInfo query_info {.queryType  = vk::QueryType::eTimestamp,
	                                          .queryCount = 2};
	vk::QueryPool                 queries;
	ASSERT_EQ(device.createQueryPool(&query_info, nullptr, &queries), vk::Result::eSuccess);
	const auto run = [&](auto&& record) {
		const vk::CommandBufferAllocateInfo info {.commandPool        = pool,
		                                          .commandBufferCount = 1};
		vk::CommandBuffer                   command;
		EXPECT_EQ(device.allocateCommandBuffers(&info, &command), vk::Result::eSuccess);
		const vk::CommandBufferBeginInfo begin {
		    .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
		EXPECT_EQ(command.begin(&begin), vk::Result::eSuccess);
		record(command);
		const vk::MemoryBarrier2 barrier {.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
		                                  .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
		                                  .dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
		                                  .dstAccessMask = vk::AccessFlagBits2::eMemoryRead |
		                                                   vk::AccessFlagBits2::eMemoryWrite};
		command.pipelineBarrier2(
		    vk::DependencyInfo {.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
		EXPECT_EQ(command.end(), vk::Result::eSuccess);
		const vk::SubmitInfo submit {.commandBufferCount = 1, .pCommandBuffers = &command};
		EXPECT_EQ(queue.submit(1, &submit, nullptr), vk::Result::eSuccess);
		EXPECT_EQ(queue.waitIdle(), vk::Result::eSuccess);
		device.freeCommandBuffers(pool, 1, &command);
	};
	const auto to_general = [](vk::CommandBuffer command, const TestImage& image) {
		const vk::ImageMemoryBarrier2 barrier {
		    .srcStageMask        = vk::PipelineStageFlagBits2::eAllCommands,
		    .dstStageMask        = vk::PipelineStageFlagBits2::eAllCommands,
		    .dstAccessMask       = vk::AccessFlagBits2::eMemoryRead |
		                           vk::AccessFlagBits2::eMemoryWrite,
		    .oldLayout           = vk::ImageLayout::eUndefined,
		    .newLayout           = vk::ImageLayout::eGeneral,
		    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .image               = image.image,
		    .subresourceRange    = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}};
		command.pipelineBarrier2(
		    vk::DependencyInfo {.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier});
	};
	const auto region = [](const TestImage& image) {
		return vk::BufferImageCopy {
		    .imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
		    .imageExtent      = {image.width, image.height, 1}};
	};
	// Fills an image with `ground` and the square of picture `index` with `square`.
	const auto fill = [&](const TestImage& image, size_t index, uint32_t ground, uint32_t square) {
		for (uint32_t y = 0; y < image.height; ++y) {
			for (uint32_t x = 0; x < image.width; ++x) {
				const uint32_t full_x = x * WIDTH / image.width;
				const uint32_t full_y = y * HEIGHT / image.height;
				const bool     inside = full_x >= LEFT[index] && full_x < LEFT[index] + SIDE &&
				                    full_y >= TOP && full_y < TOP + SIDE;
				pixels[y * image.width + x] = inside ? square : ground;
			}
		}
		run([&](vk::CommandBuffer command) {
			to_general(command, image);
			const auto copy = region(image);
			command.copyBufferToImage(staging, image.image, vk::ImageLayout::eGeneral, 1, &copy);
		});
	};
	for (size_t i = 0; i < 2; ++i) {
		fill(colors[i], i, 0xc0000000u | 100u | 100u << 10u | 100u << 20u, 0xffffffffu);
		fill(depths[i], i, 0x3c23d70au, 0x3f000000u); // 0.01 and, nearer, 0.5.
		// To where the pixel was before, in parts of the picture: -160 / 2560 as a half float.
		fill(motions[i], i, 0u, i == 0 ? 0u : 0xac00u);
	}
	run([&](vk::CommandBuffer command) { to_general(command, output); });

	auto* context = FrameGeneration::CreateContext(
	    {.width             = WIDTH,
	     .height            = HEIGHT,
	     .format            = VK_FORMAT_A2B10G10R10_UNORM_PACK32,
	     .max_render_width  = RENDER_WIDTH,
	     .max_render_height = RENDER_HEIGHT});
	ASSERT_NE(context, nullptr);
	const auto picture = [&](uint64_t id, size_t index, bool reset) {
		const FrameGeneration::Inputs inputs {
		    .width        = RENDER_WIDTH,
		    .height       = RENDER_HEIGHT,
		    .motion_scale = {static_cast<float>(RENDER_WIDTH), static_cast<float>(RENDER_HEIGHT)},
		    .camera = {.near_plane = 0.1f, .far_plane = 1000.0f, .vertical_fov = 1.0f, .meters = 1.0f},
		    .cut    = reset};
		run([&](vk::CommandBuffer command) {
			command.resetQueryPool(queries, 0, 2);
			command.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, queries, 0);
			EXPECT_TRUE(FrameGeneration::Prepare(command, context, id, inputs,
			                                     depths[index].Describe(false),
			                                     motions[index].Describe(false), 33.0f));
			EXPECT_TRUE(FrameGeneration::Interpolate(command, context, id,
			                                         colors[index].Describe(false),
			                                         output.Describe(true), false, reset));
			command.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, queries, 1);
		});
		std::array<uint64_t, 2> times {};
		EXPECT_EQ(device.getQueryPoolResults(queries, 0, 2, sizeof(times), times.data(),
		                                     sizeof(uint64_t), vk::QueryResultFlagBits::e64),
		          vk::Result::eSuccess);
		return static_cast<double>(times[1] - times[0]) *
		       physical.getProperties().limits.timestampPeriod / 1e6;
	};
	(void)picture(1, 0, true);
	(void)picture(2, 1, false);
	run([&](vk::CommandBuffer command) {
		const auto copy = region(output);
		command.copyImageToBuffer(output.image, vk::ImageLayout::eGeneral, staging, 1, &copy);
	});
	const auto bright = [&](uint32_t x) {
		return (pixels[(TOP + SIDE / 2) * WIDTH + x] & 0x3ffu) > 600u;
	};
	constexpr uint32_t MIDDLE = (LEFT[0] + LEFT[1]) / 2;
	EXPECT_TRUE(bright(MIDDLE + 20)) << "left edge, only in the first picture";
	EXPECT_TRUE(bright(MIDDLE + SIDE - 20)) << "right edge, only in the second picture";
	EXPECT_FALSE(bright(MIDDLE - 40)) << "where the square has left";
	EXPECT_FALSE(bright(MIDDLE + SIDE + 40)) << "where the square has not arrived";

	// A panned scene behind a sign that stands still, as a game's UI does. Tells how far the generated
	// picture is from the right one in both, for motion vectors that are zero, right or not a number.
	constexpr uint32_t PAN = 32, SIGN_LEFT = 1000, SIGN_TOP = 300, SIGN_SIDE = 256;
	const auto         scene = [](uint32_t x, uint32_t y) {
		const uint32_t cell = ((x / 24u) * 2654435761u) ^ ((y / 24u) * 2246822519u);
		return 200u + ((cell >> 13u) & 0x1ffu);
	};
	const auto on_sign = [](uint32_t x, uint32_t y) {
		return x - SIGN_LEFT < SIGN_SIDE && y - SIGN_TOP < SIGN_SIDE;
	};
	const auto look = [&](uint32_t x, uint32_t y, uint32_t shift) {
		if (on_sign(x, y)) return ((x / 8u ^ y / 16u) & 1u) != 0 ? 1000u : 40u;
		return scene(x + shift, y);
	};
	uint64_t next_id = 3;
	for (const auto& [kind, vector]: {std::pair {"zero", 0u}, std::pair {"right", 0x2200u}, std::pair {"NaN", 0x7e007e00u}}) {
		for (uint32_t i = 0; i < 4; ++i) {
			const auto& color = colors[i % 2];
			for (uint32_t y = 0; y < HEIGHT; ++y) {
				for (uint32_t x = 0; x < WIDTH; ++x) {
					pixels[y * WIDTH + x] = 0xc0000000u | look(x, y, i * PAN) * 0x100401u;
				}
			}
			run([&](vk::CommandBuffer command) {
				to_general(command, color);
				const auto copy = region(color);
				command.copyBufferToImage(staging, color.image, vk::ImageLayout::eGeneral, 1, &copy);
			});
			fill(depths[i % 2], 0, 0x3c23d70au, 0x3c23d70au);
			fill(motions[i % 2], 0, vector, vector);
			(void)picture(next_id++, i % 2, i == 0);
		}
		run([&](vk::CommandBuffer command) {
			const auto copy = region(output);
			command.copyImageToBuffer(output.image, vk::ImageLayout::eGeneral, staging, 1, &copy);
		});
		double   errors_in[2] {};
		uint64_t count[2] {};
		for (uint32_t y = 200; y < 700; ++y) {
			for (uint32_t x = 700; x < 1600; ++x) {
				const auto is   = static_cast<int>(pixels[y * WIDTH + x] & 0x3ffu);
				const auto part = on_sign(x, y) ? 1 : 0;
				errors_in[part] += std::abs(is - static_cast<int>(look(x, y, 3 * PAN - PAN / 2)));
				count[part]++;
			}
		}
		std::printf("motion %s: mean error of 1023 in the scene %.1f, on the sign %.1f\n", kind,
		            errors_in[0] / static_cast<double>(count[0]), errors_in[1] / static_cast<double>(count[1]));
	}

	std::vector<double> costs;
	for (uint64_t id = next_id; id < next_id + 20; ++id) {
		costs.push_back(picture(id, id % 2, false));
	}
	std::ranges::sort(costs);
	std::printf("frame generation %ux%u from %ux%u on %s: median %.2f ms, longest %.2f ms, %llu MB\n",
	            WIDTH, HEIGHT, RENDER_WIDTH, RENDER_HEIGHT,
	            physical.getProperties().deviceName.data(), costs[costs.size() / 2], costs.back(),
	            static_cast<unsigned long long>(FrameGeneration::MemoryUsage(context) >> 20u));
	if (!validation) {
		std::printf("WARNING: no validation layer, so nothing was validated\n");
	}
	FrameGeneration::ReleaseContext(context);
	EXPECT_EQ(errors, 0);

	for (const auto& images: {colors, depths, motions}) {
		for (const auto& image: images) {
			device.destroyImage(image.image, nullptr);
			device.freeMemory(image.memory, nullptr);
		}
	}
	device.destroyImage(output.image, nullptr);
	device.freeMemory(output.memory, nullptr);
	device.destroyBuffer(staging, nullptr);
	device.freeMemory(staging_memory, nullptr);
	device.destroyQueryPool(queries, nullptr);
	device.destroyCommandPool(pool, nullptr);
	FrameGeneration::Shutdown();
	device.destroy(nullptr);
	if (messenger) {
		instance.destroyDebugUtilsMessengerEXT(messenger, nullptr);
	}
	instance.destroy(nullptr);
	Config::Shutdown();
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
