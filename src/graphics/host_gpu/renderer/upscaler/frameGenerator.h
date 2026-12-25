#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_FRAMEGENERATOR_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_FRAMEGENERATOR_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/upscaler/frameGeneration.h"
#include "graphics/presentation/framePacing.h"

#include <array>
#include <cstdint>
#include <optional>

namespace Libs::Graphics {

class CommandScheduler;

// Records the interpolation into the render scheduler's commands: Begin and Prepare at the game's
// upscaler, Flip and Generate at its flip. The renderer's mutex guards it.
class FrameGenerator {
public:
	struct Output {
		uint32_t width  = 0;
		uint32_t height = 0;
		VkFormat format = VK_FORMAT_UNDEFINED;
		bool     pq     = false;

		bool operator==(const Output&) const = default;
	};
	struct Frame {
		FrameGenerationLimit::Step step;
		bool                       inputs; // The frame has motion vectors.
	};

	explicit FrameGenerator(uint32_t percent): m_limit(percent) {}
	KYTY_CLASS_NO_COPY(FrameGenerator);

	// True if the frame needs Prepare.
	[[nodiscard]] bool Begin(const FrameGeneration::Inputs& inputs);
	// The images are in GENERAL.
	void Prepare(CommandScheduler& scheduler, const Dlss::Resource& depth,
	             const Dlss::Resource& motion);
	// What to do with the finished frame. Generate must follow unless the step is None.
	[[nodiscard]] Frame Flip(const Output& output);
	// Both images are in GENERAL. False if the output holds no picture between the frames.
	[[nodiscard]] bool Generate(CommandScheduler& scheduler, const Dlss::Resource& color,
	                            const Dlss::Resource& output);
	// Once the GPU is done.
	void Release();

private:
	[[nodiscard]] bool EnsureContext(CommandScheduler& scheduler);
	// Records one call of AMD's library, ordered and timed.
	template <typename Call>
	[[nodiscard]] bool Record(CommandScheduler& scheduler, Call&& call);

	FrameGenerationLimit                   m_limit;
	FrameGeneration::Context*              m_context = nullptr;
	FrameGeneration::Creation              m_creation {};
	bool                                   m_failed = false;
	std::optional<FrameGeneration::Inputs> m_inputs; // Of the frame being recorded.
	bool                                   m_prepared = false;
	Output                                 m_output;                // Of the last flip.
	uint32_t                               m_last_width      = 0;   // Render size at the last flip.
	uint32_t                               m_last_height     = 0;
	uint64_t                               m_last_flip_ns    = 0;
	uint64_t                               m_last_guest_ns   = 0;   // Stands still in a pause.
	float                                  m_frame_ms        = 33.0f;
	FrameGenerationLimit::Step             m_step            = FrameGenerationLimit::Step::None;
	bool                                   m_reset           = true;
	uint64_t                               m_id              = 1;
	uint64_t                               m_calls           = 0;
	std::array<uint64_t, 3>                m_ticks {}; // Of the last three calls.
};

// Null while frame generation is off.
[[nodiscard]] FrameGenerator* GetFrameGenerator();

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_FRAMEGENERATOR_H_
