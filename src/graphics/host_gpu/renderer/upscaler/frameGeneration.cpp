#include "graphics/host_gpu/renderer/upscaler/frameGeneration.h"

#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "graphics/host_gpu/renderer/upscaler/fsr.h"

#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_loadso.h>
#include <cmath>
#include <filesystem>
#include <limits>
#include <string_view>

// AMD's headers declare the DLL exports for Windows only.
#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
#define __declspec(attribute)
#endif
#include <api/include/vk/ffx_api_vk.h>
#include <framegeneration/include/ffx_framegeneration.h>
#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
#undef __declspec
#endif

namespace Libs::Graphics::FrameGeneration {
namespace {

struct Api {
	PfnFfxCreateContext  create;
	PfnFfxDestroyContext destroy;
	PfnFfxConfigure      configure;
	PfnFfxQuery          query;
	PfnFfxDispatch       dispatch;
};

SDL_SharedObject*      g_module = nullptr;
Api                    g_api {};
ffxCreateBackendVKDesc g_backend {};

void Warn(std::string_view text) {
	Log::WriteToConsoleAndLog(
	    fmt::format("WARNING: frame generation: {}; only real frames are shown.\n", text));
}

template <typename Function>
bool Bind(Function& function, const char* name) {
	function = reinterpret_cast<Function>(SDL_LoadFunction(g_module, name));
	return function != nullptr;
}

// --fsr-folder, or the folder "fsr" next to the executable.
std::filesystem::path Folder() {
	if (const auto& configured = Config::GetFsrFolder(); !configured.empty()) {
		return configured;
	}
	const char* base = SDL_GetBasePath();
	return base != nullptr ? std::filesystem::path(base) / "fsr" : std::filesystem::path("fsr");
}

} // namespace

std::optional<Camera> ReadCamera(const float (&device_to_view_depth)[4], float meters) {
	// view depth = [1] / (device depth - [0]), and [3] is the tangent of half the vertical angle.
	const float offset  = device_to_view_depth[0];
	const float scale   = device_to_view_depth[1];
	const float tangent = device_to_view_depth[3];
	const float near_plane = scale / (1.0f - offset);
	if (!std::isfinite(near_plane) || near_plane <= 0.0f || !std::isfinite(tangent) ||
	    tangent <= 0.0f) {
		return std::nullopt;
	}
	// An infinite far plane leaves an offset of one float epsilon.
	const float far_plane = offset < -1e-6f ? -scale / offset : 0.0f;
	return Camera {.near_plane   = near_plane,
	               .far_plane    = far_plane > near_plane ? far_plane : 0.0f,
	               .vertical_fov = 2.0f * std::atan(tangent),
	               .meters       = std::isfinite(meters) && meters > 0.0f ? meters : 1.0f};
}

void Load() {
	if (!Config::FrameGenerationEnabled()) {
		return;
	}
	const auto folder = Folder();
	g_module =
	    SDL_LoadObject(Common::PathToString(folder / "amd_fidelityfx_loader_vk.dll").c_str());
	if (g_module == nullptr) {
		Warn(fmt::format("{} has no amd_fidelityfx_loader_vk.dll for this system",
		                 Common::PathToString(folder)));
		return;
	}
	if (!Bind(g_api.create, "ffxCreateContext") || !Bind(g_api.destroy, "ffxDestroyContext") ||
	    !Bind(g_api.configure, "ffxConfigure") || !Bind(g_api.query, "ffxQuery") ||
	    !Bind(g_api.dispatch, "ffxDispatch")) {
		Warn("the FidelityFX loader lacks an entry point");
		Shutdown();
	}
}

void Init(vk::PhysicalDevice physical_device, vk::Device device,
          PFN_vkGetDeviceProcAddr get_device_proc_addr) {
	if (g_module == nullptr) {
		return;
	}
	g_backend = {{FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK, nullptr},
	             {static_cast<VkDevice>(device), static_cast<VkPhysicalDevice>(physical_device),
	              get_device_proc_addr}};
	// The first version is the one contexts get.
	uint64_t                count   = 1;
	const char*             version = nullptr;
	ffxQueryDescGetVersions versions {{FFX_API_QUERY_DESC_TYPE_GET_VERSIONS, nullptr},
	                                  FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION,
	                                  &g_backend.deviceContext,
	                                  &count,
	                                  nullptr,
	                                  &version};
	if (g_api.query(nullptr, &versions.header) != FFX_API_RETURN_OK || count == 0 ||
	    version == nullptr) {
		Warn("amd_fidelityfx_framegeneration_vk.dll is missing or does not support this GPU");
		Shutdown();
		return;
	}
	Log::WriteToConsoleAndLog(
	    fmt::format("Frame generation: AMD FSR {}, at most {} % more frames\n", version,
	                Config::GetFrameGenerationMax()));
}

void Shutdown() {
	SDL_UnloadObject(g_module);
	g_module  = nullptr;
	g_backend = {};
}

bool Enabled() {
	return g_module != nullptr;
}

bool IsKnownError(const char* vuid, std::string_view message) {
	return Enabled() && vuid != nullptr &&
	       std::string_view(vuid) == "VUID-vkCmdDispatch-OpImageWrite-08795" &&
	       message.find("\"rw_output\"") != std::string_view::npos;
}

Context* CreateContext(const Creation& creation) {
	if (ffxApiGetSurfaceFormatVK(creation.format) == FFX_API_SURFACE_FORMAT_UNKNOWN) {
		Warn(fmt::format("unknown picture format {}", static_cast<int>(creation.format)));
		return nullptr;
	}
	ffxCreateContextDescFrameGenerationVersion version {
	    {FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_VERSION, &g_backend.header},
	    FFX_FRAMEGENERATION_VERSION};
	ffxCreateContextDescFrameGeneration desc {
	    {FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION, &version.header}};
	desc.flags = FFX_FRAMEGENERATION_ENABLE_DEPTH_INVERTED;
	if (creation.infinite_depth) {
		desc.flags |= FFX_FRAMEGENERATION_ENABLE_DEPTH_INFINITE;
	}
	if (creation.pq) {
		desc.flags |= FFX_FRAMEGENERATION_ENABLE_HIGH_DYNAMIC_RANGE;
	}
	desc.displaySize      = {creation.width, creation.height};
	desc.maxRenderSize    = {creation.max_render_width, creation.max_render_height};
	desc.backBufferFormat = ffxApiGetSurfaceFormatVK(creation.format);
	ffxContext context    = nullptr;
	if (const auto result = g_api.create(&context, &desc.header, nullptr);
	    result != FFX_API_RETURN_OK) {
		Warn(fmt::format("creating a {}x{} context failed ({})", creation.width, creation.height,
		                 result));
		return nullptr;
	}
	return static_cast<Context*>(context);
}

bool Prepare(vk::CommandBuffer command, Context* context, uint64_t id, const Inputs& inputs,
             const Dlss::Resource& depth, const Dlss::Resource& motion, float frame_ms) {
	if (ffxApiGetSurfaceFormatVK(depth.format) == FFX_API_SURFACE_FORMAT_UNKNOWN ||
	    ffxApiGetSurfaceFormatVK(motion.format) == FFX_API_SURFACE_FORMAT_UNKNOWN) {
		Warn(fmt::format("unknown depth or motion format {}, {}", static_cast<int>(depth.format),
		                 static_cast<int>(motion.format)));
		return false;
	}
	ffxContext                      ffx = context;
	ffxConfigureDescFrameGeneration config {
	    {FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION, nullptr}};
	config.frameGenerationEnabled = true;
	config.flags                  = FFX_FRAMEGENERATION_FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY;
	config.frameID                = id;
	auto result                   = g_api.configure(&ffx, &config.header);
	if (result == FFX_API_RETURN_OK) {
		// FSR 3.1 does not read the camera's position and axes.
		ffxDispatchDescFrameGenerationPrepareV2 desc {
		    {FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_V2, nullptr}};
		desc.frameID                 = id;
		desc.flags                   = config.flags;
		desc.commandList             = static_cast<VkCommandBuffer>(command);
		desc.renderSize              = {inputs.width, inputs.height};
		desc.jitterOffset            = {inputs.jitter[0], inputs.jitter[1]};
		desc.motionVectorScale       = {inputs.motion_scale[0], inputs.motion_scale[1]};
		desc.frameTimeDelta          = frame_ms;
		desc.reset                   = inputs.cut;
		desc.cameraNear              = inputs.camera.near_plane;
		desc.cameraFar               = inputs.camera.far_plane > 0.0f
		                                   ? inputs.camera.far_plane
		                                   : std::numeric_limits<float>::max();
		desc.cameraFovAngleVertical  = inputs.camera.vertical_fov;
		desc.viewSpaceToMetersFactor = inputs.camera.meters;
		desc.depth                   = Fsr::Describe(&depth);
		desc.motionVectors           = Fsr::Describe(&motion);
		result                       = g_api.dispatch(&ffx, &desc.header);
	}
	if (result != FFX_API_RETURN_OK) {
		Warn(fmt::format("preparing a frame failed ({})", result));
		return false;
	}
	return true;
}

bool Interpolate(vk::CommandBuffer command, Context* context, uint64_t id,
                 const Dlss::Resource& color, const Dlss::Resource& output, bool pq, bool reset) {
	ffxDispatchDescFrameGeneration desc {
	    {FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION, nullptr}};
	desc.commandList                = static_cast<VkCommandBuffer>(command);
	desc.presentColor               = Fsr::Describe(&color);
	desc.outputs[0]                 = Fsr::Describe(&output);
	desc.numGeneratedFrames         = 1;
	desc.reset                      = reset;
	desc.backbufferTransferFunction = pq ? FFX_API_BACKBUFFER_TRANSFER_FUNCTION_PQ
	                                     : FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SRGB;
	desc.minMaxLuminance[1]         = 1000.0f; // For PQ.
	desc.frameID                    = id;
	ffxContext ffx                  = context;
	if (const auto result = g_api.dispatch(&ffx, &desc.header); result != FFX_API_RETURN_OK) {
		Warn(fmt::format("interpolating failed ({})", result));
		return false;
	}
	return true;
}

uint64_t MemoryUsage(Context* context) {
	FfxApiEffectMemoryUsage                     usage {};
	ffxQueryDescFrameGenerationGetGPUMemoryUsage query {
	    {FFX_API_QUERY_DESC_TYPE_FRAMEGENERATION_GPU_MEMORY_USAGE, nullptr}, &usage};
	ffxContext ffx = context;
	return g_api.query(&ffx, &query.header) == FFX_API_RETURN_OK ? usage.totalUsageInBytes : 0;
}

void ReleaseContext(Context* context) {
	ffxContext ffx = context;
	g_api.destroy(&ffx, nullptr);
}

} // namespace Libs::Graphics::FrameGeneration
