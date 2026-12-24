#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <compare>
#include <memory>
#include <vector>

namespace Libs::Graphics {

class CommandScheduler;
class Image;
struct GraphicContext;
struct VulkanImage;

class BlitHelper final {
public:
	inline static constexpr auto ColorToMsDepthLayout =
	    vk::ImageLayout::eDepthStencilAttachmentOptimal;

	BlitHelper(GraphicContext& graphics, CommandScheduler& scheduler);
	~BlitHelper();
	KYTY_CLASS_NO_COPY(BlitHelper);

	void ReinterpretColorAsMsDepth(Image& source, Image& destination);
	// An R32F storage image in GENERAL layout for a compute shader that writes depths, which are
	// never negative, into some texels. ApplyDepthWrites stores those into the depth image.
	[[nodiscard]] vk::ImageView BeginDepthWrites(uint32_t width, uint32_t height);
	void                        ApplyDepthWrites(Image& destination);

private:
	struct PipelineKey {
		uint32_t   samples = 1;
		vk::Format format  = vk::Format::eUndefined;
		bool       writes  = false; // Of ApplyDepthWrites.

		auto operator<=>(const PipelineKey&) const = default;
	};

	struct Pipeline {
		PipelineKey  key;
		vk::Pipeline handle = nullptr;
	};

	[[nodiscard]] vk::Pipeline GetPipeline(PipelineKey key);
	// Fills the depth of the destination, already in ColorToMsDepthLayout, from a full-screen draw.
	void DrawDepth(vk::ImageView source, vk::ImageLayout source_layout, Image& destination,
	               vk::AttachmentLoadOp load, vk::Pipeline pipeline);
	void ReleaseDepthWrites();

	GraphicContext&         m_graphics;
	CommandScheduler&       m_scheduler;
	vk::DescriptorSetLayout m_descriptor_layout = nullptr;
	vk::PipelineLayout      m_pipeline_layout   = nullptr;
	vk::ShaderModule        m_vertex_shader     = nullptr;
	vk::ShaderModule        m_fragment_shader   = nullptr;
	vk::ShaderModule        m_writes_shader     = nullptr;
	std::vector<Pipeline>   m_pipelines;
	std::unique_ptr<VulkanImage> m_depth_writes;
	vk::ImageView                m_depth_writes_view = nullptr;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_
