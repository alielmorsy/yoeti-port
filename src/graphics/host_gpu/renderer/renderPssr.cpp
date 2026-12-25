#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/threads.h"
#include "gpu_blit_shaders/gpu_pssr_linear_spv.h"
#include "graphics/guest_gpu/pssr.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/upscaler/frameGenerator.h"
#include "graphics/host_gpu/renderer/upscaler/fsr.h"
#include "graphics/host_gpu/renderer/upscaler/fsr3Passes.h"
#include "graphics/shader/shaderBindings.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <optional>
#include <utility>

namespace Libs::Graphics {
namespace {

struct PssrParameters {
	uint32_t input_size[2];
	uint32_t output_size[2];
	uint32_t output_channels[4];
};

// Upscalers read and write with stages and accesses of their own.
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

RenderExecutor::~RenderExecutor() {
	const auto device = m_context.GetGraphics().device;
	device.destroyPipeline(m_thread_counts_pipeline, nullptr);
	device.destroyPipelineLayout(m_thread_counts_layout, nullptr);
	device.destroyPipeline(m_pssr_pipeline, nullptr);
	device.destroyPipelineLayout(m_pssr_pipeline_layout, nullptr);
	device.destroyDescriptorSetLayout(m_pssr_descriptor_layout, nullptr);
}

bool RenderExecutor::Upscale(vk::CommandBuffer command, const Pssr::Request& request,
                             Dlss::Inputs& inputs) {
	const auto release = [&](std::unique_ptr<Upscaler::Feature>& feature) {
		if (feature != nullptr) {
			m_context.GetCommandScheduler().DeferOperation(
			    [feature = std::move(feature)]() mutable { feature.reset(); });
		}
	};
	auto context =
	    std::ranges::find(m_upscaler_contexts, request.context, &UpscalerContext::context);
	bool reset = (request.flags & Pssr::kReset) != 0;
	if (context == m_upscaler_contexts.end() || !Dlss::Takes(context->creation, request, inputs)) {
		// A render size the upscaler can't take scales linearly.
		const auto creation = Upscaler::Choose(request, inputs);
		if (!creation) {
			return false;
		}
		if (context != m_upscaler_contexts.end()) {
			release(context->feature);
		} else {
			// A library has at most four contexts.
			if (m_upscaler_contexts.size() == 4) {
				release(m_upscaler_contexts.front().feature);
				m_upscaler_contexts.erase(m_upscaler_contexts.begin());
			}
			context = m_upscaler_contexts.insert(m_upscaler_contexts.end(),
			                                     {request.context, {}, nullptr});
		}
		context->creation = *creation;
		CommandRecorder::DrainForDirect(command);
		context->feature  = Upscaler::Create(command, *creation);
		reset             = true;
	}
	if (context->feature == nullptr) {
		return false;
	}
	MemoryBarrier(command);
	CommandRecorder::DrainForDirect(command);
	if (!context->feature->Evaluate(command, request, inputs, reset)) {
		release(context->feature);
		return false;
	}
	MemoryBarrier(command);
	return true;
}

void RenderExecutor::ProcessPssr(CommandBuffer& buffer, const Pssr::Request& request) {
	m_context.GetCommandScheduler().PopPendingOperations();
	Common::LockGuard lock(m_context.GetMutex());
	ShaderTextureResource input_descriptor {}, output_descriptor {};
	std::copy_n(request.input, 8, input_descriptor.fields);
	std::copy_n(request.output, 8, output_descriptor.fields);
	const auto is_2d = [](const ShaderTextureResource& descriptor) {
		return !descriptor.IsNull() &&
		       (descriptor.Type() == Prospero::ImageType::kColor2D ||
		        descriptor.Type() == Prospero::ImageType::kColor2DArray) &&
		       descriptor.TileMode() != Prospero::TileMode::kDepth;
	};
	EXIT_IF(!is_2d(input_descriptor) || !is_2d(output_descriptor) ||
	        !Pssr::IsColorFormat(input_descriptor.Format()) ||
	        output_descriptor.Format() != Prospero::BufferFormat::k11_11_10Float ||
	        output_descriptor.TileMode() != Prospero::TileMode::kStandard256B ||
	        output_descriptor.BaseLevel() != 0 || output_descriptor.LastLevel() != 0 ||
	        output_descriptor.MaxMip() != 0 || output_descriptor.BaseArray5() != 0 ||
	        output_descriptor.Depth() != 0 || request.width == 0 || request.height == 0);
	(void)RecordUpscale(buffer, request, true);
}

bool RenderExecutor::RecordUpscale(CommandBuffer& buffer, const Pssr::Request& request,
                                   bool pssr) {
	ShaderTextureResource input_descriptor {}, output_descriptor {};
	std::copy_n(request.input, 8, input_descriptor.fields);
	std::copy_n(request.output, 8, output_descriptor.fields);
	const auto input_width = std::max(1u, (input_descriptor.Width5() + 1u) >>
	                                         input_descriptor.BaseLevel());
	const auto input_height = std::max(1u, (input_descriptor.Height5() + 1u) >>
	                                          input_descriptor.BaseLevel());
	// PSSR's requests come from our library. A game's own FSR3 may bring anything.
	const auto refused = [&](bool unusable) {
		EXIT_IF(pssr && unusable);
		if (unusable) {
			ResetBindings();
		}
		return unusable;
	};
	if (refused(request.width > input_width || request.height > input_height)) return false;
	PssrParameters parameters {{request.width, request.height},
	                           {output_descriptor.Width5() + 1u, output_descriptor.Height5() + 1u},
	                           {4, 4, 4, 4}};
	for (uint32_t component = 0; component < 3; ++component) {
		for (uint32_t source = 0; source < 4; ++source) {
			if (GetDstSel(output_descriptor.DstSelXYZW(), source) == 4u + component) {
				parameters.output_channels[component] = source;
				break;
			}
		}
	}
	const auto resolve = [&](const uint32_t* words, bool output) {
		ShaderRecompiler::IR::ImageResource resource {};
		resource.resource_class = output ? ShaderRecompiler::IR::ImageResourceClass::Storage
		                                 : ShaderRecompiler::IR::ImageResourceClass::Sampled;
		resource.numeric_class = Prospero::TextureNumericClass::Float;
		resource.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		resource.read = !output;
		resource.written = output;
		ShaderRecompiler::IR::DescriptorValue value {};
		std::copy_n(words, 8, value.dwords.begin());
		value.dword_count = 8;
		auto binding = ResolveTexture(resource, value);
		binding.desc.view_info.level_count = 1;
		binding.desc.view_info.min_lod = 0;
		return binding;
	};
	auto& cache = m_context.GetTextureCache();
	auto input = resolve(request.input, false);
	BindImage(input.image_id, false);
	auto output = resolve(request.output, true);
	BindImage(output.image_id, true);
	if (!input.image_id || !output.image_id) {
		ResetBindings();
		return false;
	}
	if (refused(input.desc.info.data.address < output.desc.info.data.End() &&
	            output.desc.info.data.address < input.desc.info.data.End())) {
		return false;
	}
	// Depth, motion vectors and exposure for DLSS or FSR, which write the output unswizzled.
	const std::array<const uint32_t*, 3>         dlss_words {request.depth, request.motion,
	                                                         request.exposure};
	std::array<std::optional<TextureBinding>, 3> dlss_bindings;
	if (Upscaler::Enabled() && Dlss::Accepts(request) && parameters.output_channels[0] == 0 &&
	    parameters.output_channels[1] == 1 && parameters.output_channels[2] == 2) {
		for (size_t i = 0; i < dlss_words.size(); ++i) {
			ShaderTextureResource descriptor {};
			std::copy_n(dlss_words[i], 8, descriptor.fields);
			if (!descriptor.IsNull()) {
				dlss_bindings[i] = resolve(dlss_words[i], false);
				BindImage(dlss_bindings[i]->image_id, false);
			}
		}
	}
	const auto acquire = [&](TextureBinding& binding, const uint32_t* words, bool storage) {
		auto& previous = cache.GetImage(binding.image_id);
		if (!previous.registered || previous.binding.needs_rebind) {
			previous.binding = {};
			binding = resolve(words, storage);
			BindImage(binding.image_id, storage);
			if (!binding.image_id) {
				return false;
			}
		}
		binding.image_view = cache.FindTexture(binding.image_id, binding.desc);
		return true;
	};
	for (size_t i = 0; i < dlss_words.size(); ++i) {
		// An upscaler needs them all.
		if (dlss_bindings[i] && (!dlss_bindings[i]->image_id ||
		                         !acquire(*dlss_bindings[i], dlss_words[i], false))) {
			dlss_bindings = {};
		}
	}
	if (!acquire(input, request.input, false) || !acquire(output, request.output, true)) {
		ResetBindings();
		return false;
	}
	auto& source = cache.GetImage(input.image_id);
	auto& destination = cache.GetImage(output.image_id);
	const auto& source_view = input.desc.view_info;
	const auto& destination_view = output.desc.view_info;
	if (refused(source.info.IsDepth() || destination.info.IsDepth() ||
	            source.backing.samples != 1 || destination.backing.samples != 1 ||
	            (input.image_id == output.image_id &&
	             source_view.base_level == destination_view.base_level &&
	             source_view.base_layer == destination_view.base_layer))) {
		return false;
	}

	buffer.EndRendering();
	const auto command = buffer.Handle();
	const auto range   = [](const ImageViewInfo& view) {
		return ImageSubresourceRange {view.base_level, 1, view.base_layer, 1};
	};
	source.Transit(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderRead, range(source_view),
	               command);
	destination.Transit(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderWrite,
	                    range(destination_view), command);
	if (dlss_bindings[0]) {
		// Whether a binding is a whole one-level, one-layer image, unswizzled in its channels.
		const auto raw = [&](const TextureBinding& binding, uint32_t channels) {
			const auto&      image  = cache.GetImage(binding.image_id);
			const auto&      view   = binding.desc.view_info;
			const auto       extent = binding.desc.info.MipExtent(view.base_level);
			const std::array swizzles {view.mapping.r, view.mapping.g, view.mapping.b};
			for (uint32_t i = 0; i < channels; ++i) {
				if (swizzles[i] != vk::ComponentSwizzle::eIdentity &&
				    swizzles[i] != static_cast<vk::ComponentSwizzle>(VK_COMPONENT_SWIZZLE_R + i)) {
					return false;
				}
			}
			return view.base_level == 0 && view.base_layer == 0 && image.backing.layers == 1 &&
			       image.backing.mip_levels == 1 && image.backing.samples == 1 &&
			       image.backing.extent.width == extent.width &&
			       image.backing.extent.height == extent.height;
		};
		const auto resource = [&](const TextureBinding& binding, bool write) {
			const auto& image  = cache.GetImage(binding.image_id);
			const auto& view   = binding.desc.view_info;
			const auto  extent = binding.desc.info.MipExtent(view.base_level);
			// Upscalers take a depth image in its backing format and depth aspect.
			const bool depth  = image.info.IsDepth();
			const auto aspect = depth ? vk::ImageAspectFlagBits::eDepth : view.aspect;
			return Dlss::Resource {
			    .view       = static_cast<VkImageView>(binding.image_view),
			    .image      = static_cast<VkImage>(image.backing.image),
			    .range      = {static_cast<VkImageAspectFlags>(aspect), view.base_level, 1,
			                   view.base_layer, 1},
			    .format     = static_cast<VkFormat>(depth ? image.backing.format : view.format),
			    .width      = extent.width,
			    .height     = extent.height,
			    .read_write = write};
		};
		for (const auto& binding: dlss_bindings) {
			if (binding) {
				cache.GetImage(binding->image_id)
				    .Transit(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderRead,
					         range(binding->desc.view_info), command);
			}
		}
		auto exposure = dlss_bindings[2] ? resource(*dlss_bindings[2], false) : Dlss::Resource {};
		Dlss::Inputs inputs {resource(input, false), resource(*dlss_bindings[0], false),
		                     resource(*dlss_bindings[1], false),
		                     dlss_bindings[2] ? &exposure : nullptr, resource(output, true)};
		const bool   readable =
		    !Fsr::Enabled() || (Fsr::Reads(request, inputs) && raw(input, 3) &&
		                        raw(*dlss_bindings[0], 1) && raw(*dlss_bindings[1], 2) &&
		                        (!dlss_bindings[2] || raw(*dlss_bindings[2], 1)) && raw(output, 3));
		if (readable && Upscale(command, request, inputs)) {
			ResetBindings();
			return true;
		}
	}
	if (!pssr) {
		ResetBindings();
		return false;
	}
	auto& graphics = m_context.GetGraphics();
	if (m_pssr_pipeline == nullptr) {
		const std::array bindings {
		    vk::DescriptorSetLayoutBinding {0, vk::DescriptorType::eSampledImage, 1,
		                                    vk::ShaderStageFlagBits::eCompute},
		    vk::DescriptorSetLayoutBinding {1, vk::DescriptorType::eStorageImage, 1,
		                                    vk::ShaderStageFlagBits::eCompute}};
		vk::DescriptorSetLayoutCreateInfo descriptor_info {};
		descriptor_info.flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
		descriptor_info.bindingCount = bindings.size();
		descriptor_info.pBindings = bindings.data();
		RequireVulkanSuccess(graphics.device.createDescriptorSetLayout(
		                         &descriptor_info, nullptr, &m_pssr_descriptor_layout),
		                     "create upscaling descriptor layout");
		const vk::PushConstantRange push {vk::ShaderStageFlagBits::eCompute, 0,
		                                  sizeof(PssrParameters)};
		vk::PipelineLayoutCreateInfo layout_info {};
		layout_info.setLayoutCount = 1;
		layout_info.pSetLayouts = &m_pssr_descriptor_layout;
		layout_info.pushConstantRangeCount = 1;
		layout_info.pPushConstantRanges = &push;
		RequireVulkanSuccess(graphics.device.createPipelineLayout(
		                         &layout_info, nullptr, &m_pssr_pipeline_layout),
		                     "create upscaling pipeline layout");
		m_pssr_pipeline =
		    CreateComputePipeline(graphics.device, GPU_PSSR_LINEAR_SPV, m_pssr_pipeline_layout,
			                      "create upscaling pipeline");
	}
	const std::array images {
	    vk::DescriptorImageInfo {nullptr, input.image_view, vk::ImageLayout::eGeneral},
	    vk::DescriptorImageInfo {nullptr, output.image_view, vk::ImageLayout::eGeneral}};
	std::array<vk::WriteDescriptorSet, 2> writes {};
	for (uint32_t i = 0; i < writes.size(); ++i) {
		writes[i].dstBinding = i;
		writes[i].descriptorCount = 1;
		writes[i].descriptorType = i == 0 ? vk::DescriptorType::eSampledImage
		                                 : vk::DescriptorType::eStorageImage;
		writes[i].pImageInfo = &images[i];
	}
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_pssr_pipeline_layout,
	                             0, writes.size(), writes.data());
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_pssr_pipeline);
	command.pushConstants(m_pssr_pipeline_layout, vk::ShaderStageFlagBits::eCompute,
	                      0, sizeof(parameters), &parameters);
	command.dispatch((parameters.output_size[0] + 7) / 8,
	                 (parameters.output_size[1] + 7) / 8, 1);
	ShaderAccessBarrier(command, vk::PipelineStageFlagBits::eComputeShader);
	ResetBindings();
	return true;
}

void RenderExecutor::PrepareFrameGeneration(CommandBuffer& buffer, const Pssr::Request& request,
                                            const float (&device_to_view_depth)[4], float meters) {
	auto*      generator = GetFrameGenerator();
	const auto camera    = FrameGeneration::ReadCamera(device_to_view_depth, meters);
	if (generator == nullptr || !camera ||
	    !generator->Begin({.width        = request.width,
	                       .height       = request.height,
	                       .jitter       = {request.jitter[0], request.jitter[1]},
	                       .motion_scale = {request.motion_scale[0], request.motion_scale[1]},
	                       .camera       = *camera,
	                       .cut          = (request.flags & Pssr::kReset) != 0})) {
		return;
	}
	auto&      cache   = m_context.GetTextureCache();
	const auto resolve = [&](const uint32_t* words) {
		ShaderRecompiler::IR::ImageResource resource {};
		resource.resource_class = ShaderRecompiler::IR::ImageResourceClass::Sampled;
		resource.numeric_class  = Prospero::TextureNumericClass::Float;
		resource.dimension      = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		resource.read           = true;
		ShaderRecompiler::IR::DescriptorValue value {};
		std::copy_n(words, 8, value.dwords.begin());
		value.dword_count                  = 8;
		auto binding                       = ResolveTexture(resource, value);
		binding.desc.view_info.level_count = 1;
		binding.desc.view_info.min_lod     = 0;
		BindImage(binding.image_id, false);
		return binding;
	};
	const std::array<const uint32_t*, 2> words {request.depth, request.motion};
	std::array<TextureBinding, 2>        bindings {resolve(words[0]), resolve(words[1])};
	std::array<Dlss::Resource, 2>        resources {};
	bool                                 whole = true;
	for (size_t i = 0; i < bindings.size(); ++i) {
		auto& binding = bindings[i];
		if (binding.image_id) {
			auto& previous = cache.GetImage(binding.image_id);
			if (!previous.registered || previous.binding.needs_rebind) {
				previous.binding = {};
				binding          = resolve(words[i]);
			}
		}
		if (!binding.image_id) {
			ResetBindings();
			return; // No generated frame this time.
		}
		binding.image_view = cache.FindTexture(binding.image_id, binding.desc);
	}
	buffer.EndRendering();
	for (size_t i = 0; i < bindings.size(); ++i) {
		auto&       image  = cache.GetImage(bindings[i].image_id);
		const auto& view   = bindings[i].desc.view_info;
		const auto  extent = bindings[i].desc.info.MipExtent(view.base_level);
		// AMD's library views images from their origin.
		whole &= view.base_level == 0 && view.base_layer == 0 && image.backing.layers == 1 &&
		         image.backing.mip_levels == 1 && image.backing.samples == 1 &&
		         extent.width >= request.width && extent.height >= request.height;
		image.Transit(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderRead,
		              ImageSubresourceRange {view.base_level, 1, view.base_layer, 1},
		              buffer.Handle());
		const bool depth = image.info.IsDepth();
		resources[i]     = {
		        .image  = static_cast<VkImage>(image.backing.image),
		        .format = static_cast<VkFormat>(depth ? image.backing.format : view.format),
		        .width  = extent.width,
		        .height = extent.height};
	}
	if (whole) {
		generator->Prepare(m_context.GetCommandScheduler(), resources[0], resources[1]);
	}
	ResetBindings();
}

bool RenderExecutor::ReplaceFsr3(const ShaderComputeInputInfo& input, CommandBuffer& buffer) {
	const bool dlss =
	    Config::Fsr3ToDlssEnabled() && Dlss::Capabilities() != nullptr && !Fsr::Enabled();
	const auto& info = input.stage.module->info;
	if (!dlss && (info.shader_hash != Fsr3::PREPARE_INPUTS || !FrameGeneration::Enabled())) {
		return false;
	}
	const auto& resources = *input.stage.resources;
	const auto  image     = [&](size_t index) { return resources.images[index].dwords.data(); };
	switch (info.shader_hash) {
		case Fsr3::PREPARE_INPUTS: {
			// A request still here met no accumulate pass that DLSS replaces, such as the sharpening
			// one, so FSR3 needs all of its passes again.
			m_fsr3_replaced &= !m_fsr3_request.has_value();
			m_fsr3_request.reset();
			Fsr3::Constants constants;
			const auto      address =
			    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[0]).Base48();
			Pssr::Request request {};
			if (!m_context.GetBufferCache().HasGpuDirtyBytes(address, sizeof(constants)) &&
			    LibKernel::Memory::TryReadBacking(address, &constants, sizeof(constants)) &&
			    Fsr3::Translate(constants, m_fsr3_pre_exposure, request)) {
				std::copy_n(image(0), 8, request.depth);
				std::copy_n(image(1), 8, request.motion);
				std::copy_n(image(3), 8, request.input);
				request.context = info.shader_hash;
				m_fsr3_request  = request;
				if (FrameGeneration::Enabled()) {
					PrepareFrameGeneration(buffer, request, constants.device_to_view_depth,
					                       constants.view_space_to_meters);
				}
			}
			break;
		}
		case Fsr3::PYRAMIDS:
		case Fsr3::SHADING_CHANGE:
		case Fsr3::PREPARE_REACTIVITY:
		case Fsr3::LUMA_INSTABILITY: break;
		case Fsr3::ACCUMULATE: {
			auto request = std::exchange(m_fsr3_request, std::nullopt);
			// Both passes read the color image, so their bindings are in the expected order.
			if (request && std::equal(request->input, request->input + 8, image(6))) {
				std::copy_n(image(9), 8, request->output);
				if (!m_fsr3_replaced) {
					request->flags |= Pssr::kReset; // DLSS missed at least the last frame.
				}
				buffer.EndRendering();
				auto&      timer = m_context.GetCommandScheduler().GetGpuTimer();
				const auto span  = timer.BeginSpan(info.shader_hash, true);
				m_fsr3_replaced = RecordUpscale(buffer, *request, false);
				timer.EndSpan(span);
			} else {
				m_fsr3_replaced = false;
			}
			static bool warned = false;
			if (!m_fsr3_replaced && !std::exchange(warned, true)) {
				Log::WriteToConsoleAndLog(
				    "WARNING: DLSS did not take the game's FSR3 pass; FSR3 runs.\n");
			}
			return m_fsr3_replaced;
		}
		default: return false;
	}
	// What these passes write is read by FSR3 alone. They run until DLSS has upscaled a frame.
	// shortcut: when DLSS fails later, FSR3 blends stale history for some frames; reset it if seen.
	return m_fsr3_request && m_fsr3_replaced;
}

} // namespace Libs::Graphics
