#include "graphics/host_gpu/renderer/upscaler/frameGenerator.h"

#include "common/emulatorConfig.h"
#include "common/guestPause.h"
#include "common/logging/log.h"
#include "common/timer.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/render.h"

#include <algorithm>
#include <chrono>
#include <utility>

namespace Libs::Graphics {
namespace {

// The name of the interpolation in the GPU profile.
constexpr uint64_t PROFILE_ID = 0xf5f3000000000001ull;

void MemoryBarrier(vk::CommandBuffer command) {
	const vk::MemoryBarrier2 barrier {.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
	                                  .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
	                                  .dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
	                                  .dstAccessMask = vk::AccessFlagBits2::eMemoryRead |
	                                                   vk::AccessFlagBits2::eMemoryWrite};
	command.pipelineBarrier2(
	    vk::DependencyInfo {.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
}

} // namespace

bool FrameGenerator::Begin(const FrameGeneration::Inputs& inputs) {
	m_inputs   = inputs;
	m_prepared = false;
	return !m_failed && m_output.width != 0 &&
	       m_limit.Plan(true) != FrameGenerationLimit::Step::None;
}

void FrameGenerator::Prepare(CommandScheduler& scheduler, const Dlss::Resource& depth,
                             const Dlss::Resource& motion) {
	if (!EnsureContext(scheduler)) {
		return;
	}
	m_prepared = Record(scheduler, [&](vk::CommandBuffer command) {
		return FrameGeneration::Prepare(command, m_context, m_id, *m_inputs, depth, motion,
		                                m_frame_ms);
	});
}

FrameGenerator::Frame FrameGenerator::Flip(const Output& output) {
	const auto now   = Common::SteadyNs();
	const auto guest = Common::GuestPause::GuestNs();
	const auto gap   = now - std::exchange(m_last_flip_ns, now);
	const bool paused =
	    gap > guest - std::exchange(m_last_guest_ns, guest) + 1'000'000 ||
	    Common::GuestPause::PausedForNs() != 0;
	const bool same_output = output == std::exchange(m_output, output);
	const bool inputs      = m_inputs.has_value();
	const auto width       = inputs ? m_inputs->width : 0;
	const auto height      = inputs ? m_inputs->height : 0;
	const bool same_size   = width == std::exchange(m_last_width, width) &&
	                       height == std::exchange(m_last_height, height);
	const bool cut         = inputs && m_inputs->cut;
	m_step = m_limit.Next(m_prepared && same_output && !m_failed,
	                      same_size && !cut && !paused &&
	                          std::chrono::nanoseconds(gap) <= MAX_GENERATION_GAP);
	m_reset    = cut;
	m_frame_ms = std::clamp(static_cast<float>(gap) / 1e6f, 1.0f, 100.0f);
	m_inputs.reset();
	m_prepared = false;
	return {m_step, inputs && !m_failed};
}

bool FrameGenerator::Generate(CommandScheduler& scheduler, const Dlss::Resource& color,
                              const Dlss::Resource& output) {
	const bool done = Record(scheduler, [&](vk::CommandBuffer command) {
		return FrameGeneration::Interpolate(command, m_context, m_id, color, output, m_output.pq,
		                                    m_reset);
	});
	m_id++;
	return done && m_step == FrameGenerationLimit::Step::Generate;
}

void FrameGenerator::Release() {
	if (m_context != nullptr) {
		FrameGeneration::ReleaseContext(std::exchange(m_context, nullptr));
	}
}

bool FrameGenerator::EnsureContext(CommandScheduler& scheduler) {
	// shortcut: a render size that keeps growing makes a new context each time; take the largest
	// possible size if a game with a dynamic one is seen to stutter.
	const bool grown = m_inputs->width > m_creation.max_render_width ||
	                   m_inputs->height > m_creation.max_render_height;
	const FrameGeneration::Creation creation {
	    .width             = m_output.width,
	    .height            = m_output.height,
	    .format            = m_output.format,
	    .pq                = m_output.pq,
	    .max_render_width  = grown ? m_inputs->width : m_creation.max_render_width,
	    .max_render_height = grown ? m_inputs->height : m_creation.max_render_height,
	    .infinite_depth    = m_inputs->camera.far_plane == 0.0f};
	if (m_context != nullptr && creation == m_creation) [[likely]] {
		return true;
	}
	if (m_context != nullptr) {
		scheduler.DeferOperation([context = std::exchange(m_context, nullptr)] {
			FrameGeneration::ReleaseContext(context);
		});
	}
	m_creation = creation;
	m_context  = FrameGeneration::CreateContext(creation);
	m_failed   = m_context == nullptr;
	if (!m_failed) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "Frame generation: {}x{} from {}x{} motion vectors, {} MB of video memory\n",
		    creation.width, creation.height, creation.max_render_width, creation.max_render_height,
		    FrameGeneration::MemoryUsage(m_context) / (1024 * 1024)));
	}
	return !m_failed;
}

template <typename Call>
bool FrameGenerator::Record(CommandScheduler& scheduler, Call&& call) {
	// At the end of this call AMD's backend destroys the image views of the third one before it.
	auto& tick = m_ticks[m_calls++ % m_ticks.size()];
	scheduler.Wait(tick);
	tick = scheduler.CurrentTick();

	auto& buffer = scheduler.Current();
	buffer.EndRendering();
	const auto command = buffer.Handle();
	auto&      timer   = scheduler.GetGpuTimer();
	const auto span    = timer.BeginSpan(PROFILE_ID, true);
	MemoryBarrier(command);
	CommandRecorder::DrainForDirect(command);
	const bool done = call(command);
	MemoryBarrier(command);
	timer.EndSpan(span);
	m_failed |= !done;
	return done;
}

FrameGenerator* GetFrameGenerator() {
	if (!FrameGeneration::Enabled()) [[likely]] {
		return nullptr;
	}
	static FrameGenerator generator(Config::GetFrameGenerationMax());
	return &generator;
}

} // namespace Libs::Graphics
