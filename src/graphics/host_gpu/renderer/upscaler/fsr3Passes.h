#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_FSR3PASSES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_FSR3PASSES_H_

#include "graphics/guest_gpu/pssr.h"

#include <cmath>
#include <cstdint>

// The FSR 3.1 upscaler that a game carries in its own executable, seen as compute dispatches.
// A hash stands for one compiled shader, so it also fixes the order of its bindings.
namespace Libs::Graphics::Fsr3 {

// In dispatch order. Ghost of Yotei 1.512; its context has HDR color, inverted depth, motion
// vectors at render size without jitter, no exposure input and no sharpening.
inline constexpr uint64_t PREPARE_INPUTS     = 0x0c058a34924bd568;
inline constexpr uint64_t PYRAMIDS           = 0xa364bf76dfa8a45e; // luma, then shading change
inline constexpr uint64_t SHADING_CHANGE     = 0x7b7968e13e2ac77f;
inline constexpr uint64_t PREPARE_REACTIVITY = 0x76540e9e1249b53f;
inline constexpr uint64_t LUMA_INSTABILITY   = 0x5acd6dff30aed170;
inline constexpr uint64_t ACCUMULATE         = 0x287e3361f0763e54;

// The start of cbFSR3Upscaler (ffx_fsr3upscaler_callbacks_hlsl.h).
struct Constants {
	int32_t render_size[2];
	int32_t previous_render_size[2];
	int32_t upscale_size[2];
	int32_t previous_upscale_size[2];
	int32_t max_render_size[2];
	int32_t max_upscale_size[2];
	float   device_to_view_depth[4];
	float   jitter[2];
	float   previous_jitter[2];
	float   motion_scale[2]; // to UV
	float   downscale_factor[2];
	float   motion_jitter_cancellation[2];
	float   tan_half_fov;
	float   jitter_sequence_length;
	float   delta_time;
	float   delta_pre_exposure; // this frame's pre-exposure over the last one's
	float   view_space_to_meters;
	float   frame_index; // 0 when the history is discarded
};
static_assert(sizeof(Constants) == 128);

// Fills all but the images and the context. pre_exposure carries over from frame to frame: only
// its changes are known, and they are all the history needs.
inline bool Translate(const Constants& constants, float& pre_exposure, Pssr::Request& request) {
	constexpr int32_t MAX_SIZE = 16384;
	for (int i = 0; i < 2; ++i) {
		if (constants.render_size[i] <= 0 || constants.render_size[i] > MAX_SIZE ||
		    constants.upscale_size[i] < constants.render_size[i] ||
		    constants.upscale_size[i] > MAX_SIZE || !(std::abs(constants.jitter[i]) <= 1.0f) ||
		    !std::isfinite(constants.motion_scale[i]) || constants.motion_scale[i] == 0.0f) {
			return false;
		}
		request.jitter[i]       = constants.jitter[i];
		request.motion_scale[i] =
		    constants.motion_scale[i] * static_cast<float>(constants.render_size[i]);
	}
	const bool reset = constants.frame_index == 0.0f;
	pre_exposure     = reset ? 1.0f : pre_exposure * constants.delta_pre_exposure;
	if (!std::isfinite(pre_exposure) || pre_exposure <= 0.0f) {
		pre_exposure = 1.0f;
	}
	request.width        = static_cast<uint32_t>(constants.render_size[0]);
	request.height       = static_cast<uint32_t>(constants.render_size[1]);
	request.pre_exposure = pre_exposure;
	request.flags = Pssr::kReverseDepth | Pssr::kAutoExposure | (reset ? Pssr::kReset : 0u);
	return true;
}

} // namespace Libs::Graphics::Fsr3

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_FSR3PASSES_H_
