#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_FRAMEGENERATION_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_FRAMEGENERATION_H_

#include "graphics/host_gpu/renderer/upscaler/dlss.h"

#include <cstdint>
#include <optional>
#include <string_view>

// AMD's frame generation (optical flow and interpolation) from the FidelityFX DLLs, without AMD's
// swapchain: the presenter shows the pictures itself.
namespace Libs::Graphics::FrameGeneration {

struct Context;

struct Creation {
	uint32_t width; // Of the finished pictures.
	uint32_t height;
	VkFormat format;
	bool     pq; // HDR10 instead of SDR.
	uint32_t max_render_width;
	uint32_t max_render_height;
	bool     infinite_depth;

	bool operator==(const Creation&) const = default;
};

struct Camera {
	float near_plane;
	float far_plane; // 0 is infinite.
	float vertical_fov;
	float meters; // Per unit of view space.
};

// What the game's upscaler was given for a frame. Depth is inverted.
struct Inputs {
	uint32_t width;
	uint32_t height;
	float    jitter[2];
	float    motion_scale[2]; // To pixels.
	Camera   camera;
	bool     cut; // The history is discarded.
};

// From FSR3's constants; none if they are no camera.
[[nodiscard]] std::optional<Camera> ReadCamera(const float (&device_to_view_depth)[4],
                                               float meters);

// Call before the device.
void Load();
void Init(vk::PhysicalDevice physical_device, vk::Device device,
          PFN_vkGetDeviceProcAddr get_device_proc_addr);
// Call after every context is released and before the device is destroyed.
void               Shutdown();
[[nodiscard]] bool Enabled();

// True for the one validation error that AMD's shaders are known to cause: they write three of the
// output's four components. Only its alpha is undefined then, and presenting ignores that.
[[nodiscard]] bool IsKnownError(const char* vuid, std::string_view message);

// The images are in GENERAL. `id` counts the pictures given to Interpolate, from 1. AMD's backend
// destroys the image views of a call (Prepare or Interpolate) at the end of the third one after it,
// so the GPU must be done with that call by then. False or null means that it failed.
[[nodiscard]] Context* CreateContext(const Creation& creation);
[[nodiscard]] bool     Prepare(vk::CommandBuffer command, Context* context, uint64_t id,
                               const Inputs& inputs, const Dlss::Resource& depth,
                               const Dlss::Resource& motion, float frame_ms);
// Writes the middle between the picture given before and this one; after a reset, this one.
[[nodiscard]] bool     Interpolate(vk::CommandBuffer command, Context* context, uint64_t id,
                                   const Dlss::Resource& color, const Dlss::Resource& output,
                                   bool pq, bool reset);
[[nodiscard]] uint64_t MemoryUsage(Context* context); // Bytes; 0 if unknown.
void                   ReleaseContext(Context* context);

} // namespace Libs::Graphics::FrameGeneration

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_FRAMEGENERATION_H_
