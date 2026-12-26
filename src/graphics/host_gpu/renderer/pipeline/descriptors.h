#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORS_H_

#include "common/assert.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shader.h"
#include "graphics/shader/shaderBindings.h"

#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
struct ShaderStageRuntime;

struct TextureBinding {
	ImageId                    image_id;
	vk::ImageView              image_view = nullptr;
	TextureCache::ImageDesc    desc;
	vk::ImageLayout            layout = vk::ImageLayout::eUndefined;
	std::vector<vk::ImageView> mip_views;
};

// The guest ranges of a stage's buffers, by their index in the descriptor binding. `stages` are all
// that are bound with it. Reads only the arguments and the memory map, so any thread may call it.
void DescribeBuffers(const GraphicContext&                      graphics,
                     std::span<const ShaderStageRuntime* const> stages,
                     const ShaderStageRuntime& stage, std::vector<ShaderBufferRange>& ranges);

// The bytes of a written buffer, from its start, that the shader can reach; 0 if that is not known to be
// less than the whole.
[[nodiscard]] uint32_t StoredEnd(uint64_t shader, const ShaderRecompiler::IR::BufferResource& resource,
                                 const ShaderBufferResource& descriptor, uint64_t size);

// Copies all of a binding but its mip_views. Where the levels lie in guest memory is left out as well, see
// CopyKept.
void CopyBinding(TextureBinding& to, const TextureBinding& from);

struct PreparedBindings {
	struct BufferSource {
		uint64_t address = 0;
		uint64_t size    = 0;
		BufferId id;
	};
	// What an image was resolved from; the module id fixes its resource.
	struct ImageSource {
		ShaderRecompiler::IR::DescriptorValue value;
		uint64_t                              module = 0;
	};

	// The draw owns the immutable compiled-program/runtime-snapshot association through commit.
	const ShaderStageRuntime* runtime = nullptr;
	// Keep the resolved guest range through cache preparation; only the host buffer ID may
	// become stale and need resolving again when bindings are rebound.
	std::vector<BufferSource>             buffer_sources;
	std::vector<ShaderBufferRange>        buffer_ranges; // Scratch.
	std::vector<vk::DescriptorBufferInfo> buffers;
	std::vector<TextureBinding>           images;
	std::vector<ImageSource>              image_sources;
	// Whole-array cache for images: valid when module, descriptor words, ResolveCache epoch,
	// and (when any bound image uses clear_keys) draw window / scheduler tick all match.
	std::vector<ShaderRecompiler::IR::DescriptorValue> image_values;
	uint64_t                                           images_module         = 0;
	uint64_t                                           images_resolve_epoch  = 0;
	uint64_t                                           images_window         = 0;
	uint64_t                                           images_tick           = 0;
	bool                                               images_cache_valid    = false;
	bool                                               images_has_clear_keys = false;
	std::vector<vk::Sampler>              samplers;
	// What the samplers were made from, as for an image.
	std::vector<ShaderRecompiler::IR::DescriptorValue> sampler_values;
	uint64_t                                           sampler_module = 0;
	vk::DescriptorBufferInfo              gds {nullptr, 0, VK_WHOLE_SIZE};
	bool                                  gds_ordered = true; // After earlier GDS uses.
	vk::DescriptorBufferInfo              flattened_srt;
	vk::DescriptorBufferInfo              flattened_srt_uniform;
	vk::DescriptorBufferInfo              shader_data_buffer;
	vk::DescriptorBufferInfo              shared_memory;
	std::vector<uint32_t>                 shader_data;
	// BufferCache::PageTableChanges for which LookUpAhead found buffer_sources; 0: it did not.
	uint64_t                              buffers_table = 0;
};

// The shader with which Ghost of Yotei compresses the levels of cube faces: each thread writes the
// texel of its own number. Not constant for the tests, which name one of their own.
extern uint64_t g_full_writer;
extern uint64_t g_fill_shader; // The clear shader, see ResolveImageFill.
// Additional unconditional full-image writer (Ghost of Yotei R32Sfloat target after buffer write).
// Not constant for the tests.
extern uint64_t g_extra_full_writer;
// The shader of Ghost of Yotei that moves some depths of the main depth image and keeps the rest.
// Not constant for the tests, which name one of their own.
extern uint64_t g_depth_writer;

[[nodiscard]] bool DescriptorStatsEnabled() noexcept;
[[nodiscard]] bool PushDescriptorsAllowed() noexcept;
void RecordPipelineDescriptorLayout(uint64_t descriptor_count, uint32_t max_push_descriptors,
                                    bool uses_push_descriptors);

[[nodiscard]] vk::DescriptorType
NativeDescriptorType(ShaderRecompiler::IR::DescriptorBindingKind kind);
[[nodiscard]] vk::DescriptorImageInfo MakeImageInfo(const TextureBinding& texture,
                                                    uint32_t              element = 0);

template <typename T>
[[nodiscard]] T DecodeNativeDescriptor(const ShaderRecompiler::IR::DescriptorValue& value) {
	static_assert(std::is_trivially_copyable_v<T>);
	static_assert(sizeof(T) % sizeof(uint32_t) == 0);
	T result {};
	EXIT_IF(value.dword_count < sizeof(result) / sizeof(uint32_t));
	std::memcpy(&result, value.dwords.data(), sizeof(result));
	return result;
}

// Reports a descriptor that ResolveTexture refused. now is what guest memory holds in its place, if known.
void ReportBadTexture(uint64_t shader, std::string_view place, std::string_view reader,
                      const ShaderRecompiler::IR::DescriptorValue& used, const Common::CheckFailed& check,
                      bool unsupported, const ShaderRecompiler::IR::DescriptorValue* now);

// Reports a color or depth target outside guest memory, once per address. kind must be a literal.
void ReportBadTarget(std::string_view kind, uint32_t slot, GuestRange range,
                     std::span<const std::byte> registers);
[[nodiscard]] bool IsSupportedDepthTextureEncoding(const ShaderTextureResource& descriptor,
                                                   bool r128 = false);
void ValidateStorageTexture(const ShaderRecompiler::IR::ImageResource& resource,
                            const ShaderTextureResource& descriptor, uint64_t size);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORS_H_
