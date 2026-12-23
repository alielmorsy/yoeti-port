#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_SYSTEMOVERLAY_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_SYSTEMOVERLAY_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

union SDL_Event;
struct SDL_Window;

namespace Libs::Graphics {

struct GraphicContext;

struct SystemOverlayVisualState {
	bool     active;
	uint64_t revision;
};

enum class ShaderWarmUpPhase : uint8_t {
	Idle,
	ReadingCache,
	LoadingModules,
	// Counts shaders in the pipeline counters.
	RebuildingShaders,
	CompilingPipelines,
	SavingCache,
};

struct ShaderWarmUpSnapshot {
	bool              active          = false;
	ShaderWarmUpPhase phase           = ShaderWarmUpPhase::Idle;
	uint32_t          loaded_programs = 0;
	uint32_t          loaded_modules  = 0;
	uint32_t          done_pipelines  = 0;
	uint32_t          total_pipelines = 0;
	uint32_t          threads         = 0;
	uint64_t          elapsed_ms      = 0;
	uint64_t          file_bytes      = 0;
};

struct ShaderCompileHudSnapshot {
	uint64_t compiled_count         = 0;
	uint32_t active_compiles        = 0;
	uint32_t last_pipeline_ms       = 0;
	int64_t  last_compile_steady_ms = 0;
	uint64_t current_shader_id      = 0;
	bool     upscaler               = false;
};

void                                   SetShaderWarmUpActive(bool active, uint32_t threads) noexcept;
void                                   SetShaderWarmUpPhase(ShaderWarmUpPhase phase) noexcept;
void                                   SetShaderWarmUpFileBytes(uint64_t file_bytes) noexcept;
void                                   SetShaderWarmUpLoadedCounts(uint32_t programs,
                                                                   uint32_t modules) noexcept;
void                                   SetShaderWarmUpPipelineCounts(uint32_t done,
                                                                     uint32_t total) noexcept;
void                                   IncrementShaderWarmUpPipelinesDone() noexcept;
[[nodiscard]] bool                     IsShaderWarmUpActive() noexcept;
[[nodiscard]] ShaderWarmUpSnapshot     GetShaderWarmUpSnapshot() noexcept;

void                                   BeginLiveShaderCompile(uint64_t shader_id = 0,
                                                              bool     upscaler  = false) noexcept;
void                                   EndLiveShaderCompile(uint32_t duration_ms,
                                                            bool     count_as_compiled) noexcept;
[[nodiscard]] ShaderCompileHudSnapshot GetShaderCompileHudSnapshot() noexcept;

void                     InitializeSplashScreen(const std::filesystem::path& sce_sys);
void                     HideSplashScreen();
void                     InitializeSystemOverlayInput(SDL_Window* window);
void                     ShutdownSystemOverlayInput();
bool                     ProcessSystemOverlayInput(const SDL_Event& event);
SystemOverlayVisualState GetSystemOverlayVisualState() noexcept;
void                     NotifyTrophyUnlocked(std::string_view name, int32_t grade,
                                              std::span<const std::byte> icon_png);

class SystemOverlay final {
public:
	explicit SystemOverlay(GraphicContext& graphics);
	~SystemOverlay();
	KYTY_CLASS_NO_COPY(SystemOverlay);

	[[nodiscard]] bool PrepareFrame(vk::Extent2D extent, vk::Format format, uint32_t image_count);
	void               Record(vk::CommandBuffer command, vk::ImageView target);
	void               ReleaseVulkan();

private:
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_SYSTEMOVERLAY_H_
