#include "graphics/host_gpu/renderer/pipeline/descriptors.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/drawRuns.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"

#include <algorithm>
#include <format>
#include <atomic>
#include <bit>
#include <cinttypes>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <limits>
#include <mutex>
#include <span>
#include <vector>
#include <variant>
#include <xxhash.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

namespace {

using BindingKind = ShaderRecompiler::IR::DescriptorBindingKind;

struct DescriptorStats {
	std::atomic<uint64_t> pipelines_push {0};
	std::atomic<uint64_t> pipelines_fallback {0};
	std::atomic<uint64_t> descriptor_count_sum {0};
	std::atomic<uint64_t> descriptor_count_max {0};
	std::atomic<uint64_t> commit_calls {0};
	std::atomic<uint64_t> commit_empty {0};
	std::atomic<uint64_t> draws_push {0};
	std::atomic<uint64_t> draws_fallback {0};
	std::atomic<uint64_t> update_descriptor_writes {0};
	std::atomic<uint64_t> transit_barriers {0};
	std::atomic<uint32_t> max_push_descriptors {0};
	std::once_flag        init_once;
};

DescriptorStats& GetDescriptorStats() noexcept {
	static DescriptorStats stats;
	return stats;
}

void DumpDescriptorStats() {
	const auto&    stats     = GetDescriptorStats();
	const uint64_t p_push    = stats.pipelines_push.load(std::memory_order_relaxed);
	const uint64_t p_fb      = stats.pipelines_fallback.load(std::memory_order_relaxed);
	const uint64_t p_total   = p_push + p_fb;
	const uint64_t desc_sum  = stats.descriptor_count_sum.load(std::memory_order_relaxed);
	const uint64_t desc_max  = stats.descriptor_count_max.load(std::memory_order_relaxed);
	const double   desc_avg  = p_total != 0 ? static_cast<double>(desc_sum) / static_cast<double>(p_total) : 0.0;
	const uint64_t commits   = stats.commit_calls.load(std::memory_order_relaxed);
	const uint64_t empty     = stats.commit_empty.load(std::memory_order_relaxed);
	const uint64_t d_push    = stats.draws_push.load(std::memory_order_relaxed);
	const uint64_t d_fb      = stats.draws_fallback.load(std::memory_order_relaxed);
	const uint64_t upd_wr    = stats.update_descriptor_writes.load(std::memory_order_relaxed);
	const uint64_t transits  = stats.transit_barriers.load(std::memory_order_relaxed);
	LOGF("[DescStats] pipelines=%" PRIu64 " (push=%" PRIu64 " fallback=%" PRIu64
	     ") desc_count avg=%.1f max=%" PRIu64 " | commits=%" PRIu64 " (empty=%" PRIu64
	     " push=%" PRIu64 " fallback=%" PRIu64 ") update_writes=%" PRIu64 " transits=%" PRIu64 "\n",
	     p_total, p_push, p_fb, desc_avg, desc_max, commits, empty, d_push, d_fb, upd_wr, transits);
}

void UpdateMax(std::atomic<uint64_t>& target, uint64_t value) noexcept {
	uint64_t cur = target.load(std::memory_order_relaxed);
	while (value > cur &&
	       !target.compare_exchange_weak(cur, value, std::memory_order_relaxed,
	                                     std::memory_order_relaxed)) {
	}
}

} // namespace

bool DescriptorStatsEnabled() noexcept {
	static const bool enabled = []() {
		const char* env = std::getenv("KYTY_DESC_STATS");
		return env != nullptr && std::strcmp(env, "1") == 0;
	}();
	return enabled;
}

// A/B measurement kill-switch ONLY (not a performance feature).
// Default (unset or anything other than "0") keeps push descriptors enabled.
bool PushDescriptorsAllowed() noexcept {
	static const bool allowed = []() {
		const char* env = std::getenv("KYTY_PUSH_DESCRIPTORS");
		return env == nullptr || std::strcmp(env, "0") != 0;
	}();
	return allowed;
}

void RecordPipelineDescriptorLayout(uint64_t descriptor_count, uint32_t max_push_descriptors,
                                    bool uses_push_descriptors) {
	auto& stats = GetDescriptorStats();
	std::call_once(stats.init_once, [max_push_descriptors, &stats]() {
		stats.max_push_descriptors.store(max_push_descriptors, std::memory_order_relaxed);
		LOGF("[DescStats] init max_push_descriptors=%u push_allowed=%d\n", max_push_descriptors,
		     PushDescriptorsAllowed() ? 1 : 0);
		std::atexit(DumpDescriptorStats);
	});
	if (uses_push_descriptors) {
		stats.pipelines_push.fetch_add(1, std::memory_order_relaxed);
	} else {
		stats.pipelines_fallback.fetch_add(1, std::memory_order_relaxed);
	}
	stats.descriptor_count_sum.fetch_add(descriptor_count, std::memory_order_relaxed);
	UpdateMax(stats.descriptor_count_max, descriptor_count);
}

vk::DescriptorType NativeDescriptorType(BindingKind kind) {
	const auto image_class = ShaderRecompiler::IR::ImageBindingResourceClass(kind);
	if (image_class == ShaderRecompiler::IR::ImageResourceClass::Sampled) {
		return vk::DescriptorType::eSampledImage;
	}
	if (image_class == ShaderRecompiler::IR::ImageResourceClass::Storage) {
		return vk::DescriptorType::eStorageImage;
	}
	switch (kind) {
		case BindingKind::Samplers: return vk::DescriptorType::eSampler;
		case BindingKind::Buffers:
		case BindingKind::Gds:
		case BindingKind::BdaPagetable:
		case BindingKind::FaultBuffer:
		case BindingKind::FlattenedSrt:
		case BindingKind::ShaderData:
		case BindingKind::SharedMemory: return vk::DescriptorType::eStorageBuffer;
		case BindingKind::FlattenedSrtUniform: return vk::DescriptorType::eUniformBuffer;
		case BindingKind::Count: EXIT("invalid native descriptor binding kind");
	}
	EXIT("invalid native descriptor binding kind");
}

vk::DescriptorImageInfo MakeImageInfo(const TextureBinding& texture, uint32_t element) {
	if (!texture.image_id) {
		EXIT_IF(!texture.mip_views.empty());
		return {nullptr, texture.image_view, vk::ImageLayout::eGeneral}; // Null, or BindDepthWrites.
	}
	vk::ImageView view = nullptr;
	if (texture.mip_views.empty()) {
		if (element == 0u) {
			view = texture.image_view;
		}
	} else if (element < texture.mip_views.size()) {
		view = texture.mip_views[element];
	}
	EXIT_IF(view == nullptr || texture.layout == vk::ImageLayout::eUndefined);
	return {nullptr, view, texture.layout};
}

static Prospero::ImageType TextureType(const ShaderTextureResource& descriptor) {
	const auto type = descriptor.Type();
	return type == Prospero::ImageType::kCube ? Prospero::ImageType::kColor2DArray : type;
}

// 1D textures are 2D images one texel high, so they share 2D surfaces at their address.
static Prospero::ImageType TextureBaseType(Prospero::ImageType type) {
	switch (type) {
		case Prospero::ImageType::kColor1D:
		case Prospero::ImageType::kColor1DArray:
		case Prospero::ImageType::kColor2DArray:
		case Prospero::ImageType::kColor2DMsaa:
		case Prospero::ImageType::kColor2DMsaaArray: return Prospero::ImageType::kColor2D;
		default: return type;
	}
}

static bool IsMultisampledTexture(Prospero::ImageType type) {
	return type == Prospero::ImageType::kColor2DMsaa ||
	       type == Prospero::ImageType::kColor2DMsaaArray;
}

// Ghost of Yotei builds trees on the GPU. Their shaders bind the whole header of a tree, one record of
// this size, to store a few of its words at constant offsets. Noted as written, the pointers beside
// them, which only the CPU writes, had the GPU thread wait for the card some 27 times per frame.
// From the guest's code: every store of the shader through such a descriptor is listed here.
// KYTY_WRITTEN_PARTS=0 at start notes the whole header again. 2 does so as well, but compares the bytes
// that should be left alone whenever they are read back (BufferCache::ExpectUnwritten).
static int WrittenPartsMode() {
	static const int mode = [] {
		const char* value = std::getenv("KYTY_WRITTEN_PARTS");
		return value == nullptr ? 1 : std::atoi(value);
	}();
	return mode;
}

static bool WrittenPartsEnabled() {
	return WrittenPartsMode() != 0;
}

// This shader appends vertices of 52 bytes. It binds each attribute as an array of its own that begins
// at the attribute, so the arrays reach past the vertices by the attribute's offset, into an image
// table that follows. Its stores have no offset within a record, and a record past the last one is
// dropped, so of the last record it only reaches as much as it stores. A game run with
// KYTY_WRITTEN_PARTS=2 has shown no wrong part.
uint32_t StoredEnd(uint64_t shader, const ShaderRecompiler::IR::BufferResource& resource,
                   const ShaderBufferResource& descriptor, uint64_t size) {
	constexpr uint32_t Vertex = 52;
	if (shader != 0xd930a34f06ae16cfull || descriptor.Stride() != Vertex || size < Vertex ||
	    size > UINT32_MAX || size != descriptor.GetSize() || resource.atomic) [[likely]] {
		return 0;
	}
	const auto bytes = resource.formatted ? Prospero::NumBytesPerElement(descriptor.Format())
	                                      : resource.max_byte_extent;
	return bytes == 0 || bytes > Vertex ? 0u : static_cast<uint32_t>(size) - Vertex + bytes;
}

static std::span<const BufferCache::Part> WrittenParts(uint64_t shader, uint64_t size) {
	using Part = BufferCache::Part;
	static constexpr std::array bounds {Part {152, 24}};
	static constexpr std::array counts {Part {16, 8}, Part {104, 4}, Part {120, 8}};
	static constexpr std::array parent {Part {132, 4}, Part {192, 16}};
	static constexpr std::array nodes {Part {124, 8}};
	static constexpr std::array flags {Part {24, 8}};
	if (size != 0x100u && size != 0x118u && size != 0xe0u) [[likely]] {
		return {};
	}
	if (!WrittenPartsEnabled()) {
		return {};
	}
	switch (shader) {
		case 0xd8f318ab0fa4bb9full:
		case 0xdbfe2d78e6143839ull:
		case 0x980b280761ddee24ull: return size == 0x100u ? std::span<const Part> {bounds} : std::span<const Part> {};
		case 0xb46a2e5cad0b6753ull:
			return size == 0x100u   ? std::span<const Part> {counts}
			       : size == 0x118u ? std::span<const Part> {parent}
			                        : std::span<const Part> {};
		case 0x3bd89d7409e3497bull: return size == 0xe0u ? std::span<const Part> {nodes} : std::span<const Part> {};
		case 0xc5d1ad4c1b4f1362ull: return size == 0x100u ? std::span<const Part> {flags} : std::span<const Part> {};
		default: return {};
	}
}

// The same shader also binds the 64-byte nodes of a tree from the header's address on. The first four
// records are the header, which no store of a node reaches: it would destroy the pointers.
static bool IsTreeWithHeader(uint64_t shader, uint32_t stride, uint64_t address, uint64_t size) {
	if (shader != 0xd8f318ab0fa4bb9full || stride != 0x40u || size <= 0x100u) [[likely]] {
		return false;
	}
	constexpr std::array<uint32_t, 2> magic {0x5f525350u, 0x4c485642u}; // "PSR_BVHL"
	std::array<uint32_t, 2>           words {};
	return LibKernel::Memory::TryReadBacking(address, words.data(), sizeof(words)) && words == magic;
}

static vk::DescriptorBufferInfo
NativeStorageBuffer(RenderContext& context, const PreparedBindings::BufferSource& source,
                    const ShaderRecompiler::IR::BufferResource& resource, uint32_t& buffer_offset,
                    std::span<const BufferCache::Part> written_parts) {
	buffer_offset = 0;

	const auto& [address, size, id] = source;
	if (address == 0 || size == 0) {
		// Null descriptors read zero and drop writes, with or without shader bounds checks.
		return {nullptr, 0, vk::WholeSize};
	}
	const auto& graphics  = context.GetGraphics();
	const auto  alignment = graphics.StorageMinAlignment();
	if (size > graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange) {
		EXIT("storage buffer range is unsupported\n");
	}
	auto [buffer, offset] = context.GetBufferCache().ObtainBuffer(
	    address, size, resource.written,
	    resource.formatted || (resource.read && Config::SyncRawImageBuffersEnabled()), id, written_parts);
	const auto aligned_offset = Common::AlignDown(offset, alignment);
	const auto adjustment     = offset - aligned_offset;
	const auto max_range      = graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange;
	if (adjustment >= 256 || size > max_range - adjustment) {
		EXIT("storage buffer offset adjustment is unsupported\n");
	}
	buffer_offset = static_cast<uint32_t>(adjustment);
	const vk::DescriptorBufferInfo result {buffer->Handle(), aligned_offset, size + adjustment};
	if (resource.written) {
		context.GetTextureCache().InvalidateMemoryFromGPU(address, size);
	}
	return result;
}

// Reserved and unsupported T# fields must be zero; perf_mod only scales sampler state and the
// mip-stats counter only counts sampling.
static bool IsCanonicalTextureEncoding(const ShaderTextureResource& descriptor, bool r128) {
	constexpr uint32_t field1_reserved_mask = 1u << 29u;
	constexpr uint32_t field2_reserved_mask = 0xf0003000u;
	const uint32_t     field3_expected = descriptor.DstSelXYZW() |
	                                     (static_cast<uint32_t>(descriptor.BaseLevel()) << 12u) |
	                                     (static_cast<uint32_t>(descriptor.LastLevel()) << 16u) |
	                                     (static_cast<uint32_t>(descriptor.TileMode()) << 20u) |
	                                     (static_cast<uint32_t>(descriptor.Type()) << 28u);
	const uint32_t     field4_expected = descriptor.Depth() | (descriptor.BaseArray5() << 16u);
	const uint32_t     field5_expected = (static_cast<uint32_t>(descriptor.PerfMod5()) << 20u) |
	                                     (uint32_t {descriptor.MipStatsCntEn()} << 25u) |
	                                     (static_cast<uint32_t>(descriptor.MaxMip()) << 4u);
	if ((descriptor.fields[1] & field1_reserved_mask) != 0 ||
	    (descriptor.fields[2] & field2_reserved_mask) != 0 || descriptor.fields[3] != field3_expected) {
		return false;
	}
	if (r128) {
		return descriptor.fields[4] == 0 && descriptor.fields[5] == 0 && descriptor.fields[6] == 0 &&
		       descriptor.fields[7] == 0;
	}
	return descriptor.fields[4] == field4_expected && descriptor.fields[5] == field5_expected;
}

bool IsSupportedDepthTextureEncoding(const ShaderTextureResource& descriptor, bool r128) {
	if (!IsCanonicalTextureEncoding(descriptor, r128)) {
		return false;
	}
	if (r128) {
		return true;
	}
	if (descriptor.MsaaDepth() && !IsMultisampledTexture(descriptor.Type())) {
		return false;
	}
	// Bits 0-7 name the mip-stats counter. A clear COMPRESSION_EN disables the metadata and its
	// settings.
	const auto         metadata_control = descriptor.fields[6] & 0x00ffff00u;
	constexpr uint32_t pipe_aligned     = 1u << 19u;
	if (!descriptor.MetaCompress()) {
		return true;
	}
	constexpr uint32_t htile_control = pipe_aligned | 1u << 21u;
	const uint32_t expected_control  = htile_control | (descriptor.MsaaDepth() ? (1u << 10u) : 0u);
	const auto     metadata_addr     = descriptor.MetaAddr() << 8u;
	return metadata_control == expected_control && GuestRange {metadata_addr, 1}.Valid() &&
	       (metadata_addr & 0x7fffu) == 0 &&
	       descriptor.TileMode() == Prospero::TileMode::kDepth;
}

static void ValidateSampledDepthBinding(const ShaderRecompiler::IR::ImageResource& resource,
                                        const ShaderTextureResource& descriptor, const Image& image,
                                        vk::Format view_format, uint64_t size) {
	const bool resource_ok = IsSupportedSampledDepthResource(resource);
	// Comparison sampling changes the host format, not the guest metadata encoding.
	const bool encoding_ok = descriptor.TileMode() != Prospero::TileMode::kDepth ||
	                         IsSupportedDepthTextureEncoding(descriptor, resource.r128);
	const bool view_ok = IsSupportedSampledDepthView(image.info.pixel_format, view_format,
	                                                 descriptor.DstSelXYZW(), resource.depth_compare);
	if (resource_ok && encoding_ok && view_ok) {
		return;
	}
	const auto descriptor_pitch =
	    TileGetTexturePitch(descriptor.Format(), static_cast<uint32_t>(descriptor.Width5()) + 1u,
	                        descriptor.TileMode());
	EXIT("unsupported sampled depth image: resource=%d encoding=%d view=%d "
	     "class=%u numeric=%u dimension=%u mip_mode=%u read=%d written=%d atomic=%d compare=%d "
	     "guest_format=%u swizzle=0x%03x image_format=%d view_format=%d image_layers=%u "
	     "descriptor_type=%u base_array=%u depth=%u descriptor_pitch=%u target_pitch=%u "
	     "addr=0x%016" PRIx64 " size=0x%016" PRIx64
	     " dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
	     resource_ok, encoding_ok, view_ok,
	     static_cast<uint32_t>(resource.resource_class),
	     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(resource.dimension),
	     static_cast<uint32_t>(resource.mip_mode), resource.read, resource.written, resource.atomic,
	     resource.depth_compare, static_cast<uint32_t>(descriptor.Format()),
	     descriptor.DstSelXYZW(), static_cast<int>(image.info.pixel_format),
	     static_cast<int>(view_format), image.info.resources.layers,
	     static_cast<uint32_t>(descriptor.Type()), descriptor.BaseArray5(), descriptor.Depth(),
	     descriptor_pitch, image.info.pitch, descriptor.Base40(), size, descriptor.fields[0],
	     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3], descriptor.fields[4],
	     descriptor.fields[5], descriptor.fields[6], descriptor.fields[7]);
}

static bool IsSupportedStorageTextureDescriptor(const ShaderRecompiler::IR::ImageResource& resource,
                                                const ShaderTextureResource& descriptor) {
	const auto tile              = descriptor.TileMode();
	const bool is_color_1d       = descriptor.Type() == Prospero::ImageType::kColor1D;
	const bool is_color_1d_array = descriptor.Type() == Prospero::ImageType::kColor1DArray;
	const bool valid_1d_slice =
	    (is_color_1d && descriptor.Depth() == 0 && descriptor.BaseArray5() == 0) ||
	    (is_color_1d_array && descriptor.BaseArray5() <= descriptor.Depth());
	const bool is_1d = resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1D &&
	                   descriptor.Height5() == 0 && valid_1d_slice;
	const bool is_1d_array =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1DArray &&
	    is_color_1d_array && descriptor.Height5() == 0 &&
	    descriptor.BaseArray5() <= descriptor.Depth();
	const bool is_color_2d       = descriptor.Type() == Prospero::ImageType::kColor2D;
	const bool is_color_2d_array = descriptor.Type() == Prospero::ImageType::kColor2DArray;
	const bool valid_2d_slice =
	    (is_color_2d && descriptor.Depth() == 0 && descriptor.BaseArray5() == 0) ||
	    (is_color_2d_array && descriptor.BaseArray5() <= descriptor.Depth());
	const bool is_2d =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2D && valid_2d_slice;
	// Storage cube coordinates address individual faces, including partial cube views.
	const bool is_cube = resource.cube && descriptor.Type() == Prospero::ImageType::kCube &&
	                     descriptor.Width5() == descriptor.Height5() &&
	                     descriptor.BaseArray5() <= descriptor.Depth();
	const bool is_2d_array =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DArray &&
	    ((!resource.cube && is_color_2d_array && descriptor.BaseArray5() <= descriptor.Depth()) ||
	     is_cube);
	const bool is_3d = resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim3D &&
	                   descriptor.Type() == Prospero::ImageType::kColor3D &&
	                   descriptor.BaseArray5() == 0;
	const bool is_2d_msaa =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaa &&
	    descriptor.Type() == Prospero::ImageType::kColor2DMsaa && descriptor.Depth() == 0 &&
	    descriptor.BaseArray5() == 0;
	TileTextureBlockLayout tile_layout {};
	bool                   supported_tile = false;
	switch (tile) {
		case Prospero::TileMode::kLinear: supported_tile = true; break;
		case Prospero::TileMode::kDepth:
			supported_tile =
			    !resource.read && !Prospero::IsFmaskTextureFormat(descriptor.Format()) &&
			    (is_2d || is_2d_array) &&
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		case Prospero::TileMode::kStandard256B:
			supported_tile =
			    (is_2d || is_2d_array) &&
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		case Prospero::TileMode::kStandard4KB:
		case Prospero::TileMode::kStandard64KB:
			supported_tile =
			    TileGetTextureBlockLayout(descriptor.Format(), tile, is_3d, tile_layout);
			break;
		case Prospero::TileMode::kRenderTarget:
			supported_tile =
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		default: break;
	}
	const auto swizzle = descriptor.DstSelXYZW();
	const bool supported_swizzle =
	    IsValidImageSwizzle(swizzle) &&
	    (swizzle == DstSel(4, 5, 6, 7) || !resource.read || resource.atomic);
	// A 4.8 fixed-point MIN_LOD at or below BASE_LEVEL clamps no level of the view.
	return (is_1d || is_1d_array || is_2d || is_2d_array || is_3d || is_2d_msaa) &&
	       supported_tile && descriptor.BaseLevel() <= descriptor.LastLevel() &&
	       descriptor.MinLod() <= descriptor.BaseLevel() * 256u && supported_swizzle &&
	       descriptor.BCSwizzle() == 0 && !descriptor.MsaaDepth();
}

void ValidateStorageTexture(const ShaderRecompiler::IR::ImageResource& resource,
                            const ShaderTextureResource& descriptor, uint64_t size) {
	const auto format        = descriptor.Format();
	const bool resource_ok   = IsSupportedStorageImageResource(resource);
	const bool descriptor_ok = IsSupportedStorageTextureDescriptor(resource, descriptor);
	const bool encoding_ok   = IsCanonicalTextureEncoding(descriptor, resource.r128);
	const bool uint_resource    = resource.numeric_class == Prospero::TextureNumericClass::Uint;
	const bool raw_sint_storage = uint_resource &&
	    ShaderRecompiler::IR::RawSignedStorageFormat(resource, format) != Prospero::BufferFormat::kInvalid;
	const auto numeric_class =
	    Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	const bool format_ok = resource.atomic
	    ? ShaderRecompiler::IR::IsSupportedAtomicImageFormat(format, resource.atomic64)
	    : raw_sint_storage || (numeric_class != Prospero::TextureNumericClass::Unsupported &&
	                           numeric_class != Prospero::TextureNumericClass::Sint &&
	                           uint_resource == (numeric_class == Prospero::TextureNumericClass::Uint));
	if (resource_ok && descriptor_ok && encoding_ok && format_ok && size != 0) {
		return;
	}
	EXIT("unsupported storage texture: resource=%d descriptor=%d encoding=%d format=%d "
	     "class=%u numeric=%u dimension=%u mip_mode=%u atomic=%d compare=%d "
	     "base_level=%u last_level=%u max_mip=%u min_lod=%u base_array=%u bc=%u msaa=%d "
	     "depth_tile_bpe=%u swizzle_ok=%d "
	     "addr=0x%016" PRIx64 " size=0x%016" PRIx64
	     " extent=%ux%ux%u type=%u format=%u tile=%u swizzle=0x%03x read=%d written=%d "
	     "dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
	     resource_ok, descriptor_ok, encoding_ok, format_ok,
	     static_cast<uint32_t>(resource.resource_class),
	     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(resource.dimension),
	     static_cast<uint32_t>(resource.mip_mode), resource.atomic, resource.depth_compare,
	     descriptor.BaseLevel(), descriptor.LastLevel(), descriptor.MaxMip(), descriptor.MinLod(),
	     descriptor.BaseArray5(), descriptor.BCSwizzle(), descriptor.MsaaDepth(),
	     Prospero::RenderTargetBytesPerElement(format),
	     IsValidImageSwizzle(descriptor.DstSelXYZW()), descriptor.Base40(), size,
	     static_cast<uint32_t>(descriptor.Width5()) + 1u,
	     static_cast<uint32_t>(descriptor.Height5()) + 1u,
	     static_cast<uint32_t>(descriptor.Depth()) + 1u, static_cast<uint32_t>(descriptor.Type()),
	     static_cast<uint32_t>(format), static_cast<uint32_t>(descriptor.TileMode()),
	     descriptor.DstSelXYZW(), resource.read, resource.written, descriptor.fields[0],
	     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3], descriptor.fields[4],
	     descriptor.fields[5], descriptor.fields[6], descriptor.fields[7]);
}

// sRGB views decode before filtering; a sampler that skips degamma reads through a UNorm view.
static vk::Format SampledViewFormat(const GraphicContext& graphics, Prospero::BufferFormat format,
                                    vk::Format pixel_format, bool skip_degamma) {
	if (skip_degamma) return SrgbUnormViewFormat(pixel_format);
	switch (format) {
		case Prospero::BufferFormat::k8Srgb:
			return graphics.r8_srgb_views ? vk::Format::eR8Srgb : pixel_format;
		case Prospero::BufferFormat::k8_8Srgb:
			return graphics.r8g8_srgb_views ? vk::Format::eR8G8Srgb : pixel_format;
		default: return pixel_format;
	}
}

// Atomics and raw signed stores use unsigned integer views; sRGB images store through UNorm.
static vk::Format StorageViewFormat(const ShaderRecompiler::IR::ImageResource& resource,
                                    Prospero::BufferFormat format, vk::Format pixel_format) {
	if (resource.atomic64) return vk::Format::eR64Uint;
	if (resource.atomic) return vk::Format::eR32Uint;
	const auto raw_sint_format = ShaderRecompiler::IR::RawSignedStorageFormat(resource, format);
	if (raw_sint_format != Prospero::BufferFormat::kInvalid) return VulkanFormat(raw_sint_format);
	return SrgbUnormViewFormat(pixel_format);
}

static ImageViewInfo TextureViewInfo(const ShaderRecompiler::IR::ImageResource& resource,
                                     const ShaderTextureResource& descriptor, vk::Format format,
                                     const SurfaceFormatInfo& surface_format, bool storage,
                                     uint32_t view_levels, uint32_t image_layers) {
	ImageViewInfo view {};
	view.format      = format;
	view.aspect      = vk::ImageAspectFlagBits::eColor;
	view.base_level  = descriptor.BaseLevel();
	view.level_count = view_levels;
	if (descriptor.MinLod() > descriptor.LastLevel() * 256u) {
		EXIT("texture minimum LOD exceeds last mip level: min_lod=%u last_level=%u\n",
		     descriptor.MinLod(), descriptor.LastLevel());
	}
	const auto base_lod = view.base_level * 256u;
	if (descriptor.MinLod() > base_lod) {
		view.min_lod = descriptor.MinLod() - base_lod;
	}
	view.usage = storage ? vk::ImageUsageFlagBits::eStorage : vk::ImageUsageFlagBits::eSampled;
	view.mapping =
	    storage || resource.conversion_format != Prospero::BufferFormat::kInvalid
	        ? vk::ComponentMapping {}
	        : TextureGetComponentMapping(descriptor.DstSelXYZW(), surface_format.host_to_storage);
	switch (resource.dimension) {
		case ShaderRecompiler::Decoder::ImageDimension::Dim3D:
			view.type        = vk::ImageViewType::e3D;
			view.base_layer  = 0;
			view.layer_count = 1;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim1DArray:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DArray:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaaArray:
			view.type       = vk::ImageViewType::e2DArray;
			view.base_layer = descriptor.BaseArray5();
			if (view.base_layer >= image_layers) {
				EXIT("texture array base layer is out of bounds\n");
			}
			view.layer_count = image_layers - view.base_layer;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim1D:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2D:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaa:
			view.type       = vk::ImageViewType::e2D;
			view.base_layer = descriptor.BaseArray5();
			if (view.base_layer >= image_layers) {
				EXIT("texture base layer is out of bounds\n");
			}
			view.layer_count = 1;
			break;
		default: EXIT("unsupported texture view dimension\n");
	}
	return view;
}

static bool ResolveTextureMipView(ImageInfo& info, uint32_t physical_levels, bool metadata,
                                  uint32_t view_levels, uint32_t& base_level) {
	if (!info.IsTiled()) {
		return false;
	}
	ImageInfo physical = info;
	// A view entirely past MAX_MIP addresses its own chain starting at its base mip (PPSA02110
	// compresses mip 1 through a T# that declares one level).
	if (base_level >= physical_levels) {
		const auto mip  = info.MipExtent(base_level);
		physical.extent = {mip.width, mip.height, info.IsVolume() ? mip.depth : 1u};
		physical_levels = view_levels;
	}
	physical.resources.levels = physical_levels;
	physical.UpdateSize();
	info.UpdateSize();
	const auto same_mip = [&](uint32_t target, uint32_t source) {
		return physical.mip_layout[target] == info.mip_layout[source] &&
		       physical.MipExtent(target) == info.MipExtent(source);
	};
	if (physical.first_tail_level == info.first_tail_level &&
	    physical.tiled_slice_stride == info.tiled_slice_stride &&
	    physical.data.size == info.data.size) {
		bool matches = true;
		for (uint32_t level = 0; level < physical_levels; ++level) {
			matches &= same_mip(level, level);
		}
		if (matches) {
			return true;
		}
	}
	if (metadata ||
	    (info.TransferLayers() > 1 && physical.tiled_slice_stride != info.tiled_slice_stride)) {
		return false;
	}
	// T# addresses the last mip. A view can select the same stored subresources
	// with different mip indices; inaccessible mips need no host representation.
	for (uint32_t base = 0; base + view_levels <= physical_levels; ++base) {
		bool matches = true;
		for (uint32_t i = 0; i < view_levels; ++i) {
			const auto source = base_level + i;
			const auto target = base + i;
			if (!same_mip(target, source) ||
			    (target >= physical.first_tail_level) != (source >= info.first_tail_level)) {
				matches = false;
				break;
			}
		}
		if (matches) {
			info       = std::move(physical);
			base_level = base;
			return true;
		}
	}
	return false;
}

namespace {

struct TextureDescription {
	TextureCache::ImageDesc desc;
	Prospero::BufferFormat  format      = Prospero::BufferFormat::kInvalid;
	vk::Format              view_format = vk::Format::eUndefined; // Of a storage image.
};

} // namespace

// What a descriptor that is not null describes; false if nothing samples it. Changes nothing else, so
// its checks may fail for a descriptor that describes no texture, see ResolveTexture.
static bool DescribeTexture(const RenderContext&                       context,
                            const ShaderRecompiler::IR::ImageResource& resource,
                            const ShaderTextureResource& descriptor, bool stencil_clear,
                            TextureDescription& texture) {
	const bool storage         = resource.written;
	const auto address         = descriptor.Base40();
	const auto width           = static_cast<uint32_t>(descriptor.Width5()) + 1u;
	const auto height          = static_cast<uint32_t>(descriptor.Height5()) + 1u;
	const auto base_level      = descriptor.BaseLevel();
	const auto last_level      = descriptor.LastLevel();
	const auto type            = TextureType(descriptor);
	const bool multisampled    = IsMultisampledTexture(type);
	const auto max_mip         = resource.r128 ? last_level : descriptor.MaxMip();
	const auto physical_levels = multisampled ? 1u : static_cast<uint32_t>(max_mip) + 1u;
	// IMAGE_STORE addresses BASE_LEVEL; only IMAGE_STORE_MIP selects other view mips.
	const bool single_storage_mip =
	    storage && resource.mip_mode != ShaderRecompiler::IR::ImageMipMode::Dynamic;
	auto view_levels = multisampled || single_storage_mip
	                       ? 1u
	                       : static_cast<uint32_t>(last_level - base_level) + 1u;
	auto levels =
	    multisampled ? 1u : std::max(physical_levels, base_level + view_levels);
	const auto tile       = descriptor.TileMode();
	const bool depth_tile = tile == Prospero::TileMode::kDepth;
	const bool msaa_tile  = depth_tile || tile == Prospero::TileMode::kRenderTarget;
	const bool msaa_array = type == Prospero::ImageType::kColor2DMsaaArray;
	if ((!multisampled && base_level > last_level) ||
	    (multisampled &&
	     (base_level != 0 || last_level == 0 || last_level > 3 || max_mip != last_level ||
	      !msaa_tile || (descriptor.MsaaDepth() && !depth_tile) ||
	      (!msaa_array && (descriptor.Depth() != 0 || descriptor.BaseArray5() != 0))))) {
		EXIT("unsupported texture mip view: base=%u last=%u levels=%u max=%u type=%u tile=%u "
		     "class=%u numeric=%u dimension=%u mip_mode=%u read=%d written=%d "
		     "dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
		     base_level, last_level, levels, descriptor.MaxMip(),
		     static_cast<uint32_t>(descriptor.Type()), static_cast<uint32_t>(tile),
		     static_cast<uint32_t>(resource.resource_class),
		     static_cast<uint32_t>(resource.numeric_class),
		     static_cast<uint32_t>(resource.dimension), static_cast<uint32_t>(resource.mip_mode),
		     resource.read, resource.written, descriptor.fields[0], descriptor.fields[1],
		     descriptor.fields[2], descriptor.fields[3], descriptor.fields[4], descriptor.fields[5],
		     descriptor.fields[6], descriptor.fields[7]);
	}
	const auto samples = multisampled ? 1u << last_level : 1u;
	const auto depth          = static_cast<uint32_t>(descriptor.Depth()) + 1u;
	const auto format         = ShaderRecompiler::IR::ReadsDepthBits(resource)
	                                ? Prospero::BufferFormat::k16UNorm
	                                : descriptor.Format();
	const auto surface_format = TextureGetSurfaceFormatInfo(format);
	const bool sampled_numeric_class =
	    storage || resource.numeric_class ==
	                   Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	if (!storage && resource.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled &&
	    !sampled_numeric_class) {
		EXIT("sampled image numeric class mismatch: numeric=%u format=%u addr=0x%016" PRIx64 "\n",
		     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(format), address);
	}

	const bool    volume       = type == Prospero::ImageType::kColor3D;
	const bool    layered      = type == Prospero::ImageType::kColor1DArray ||
	                             type == Prospero::ImageType::kColor2DArray ||
	                             type == Prospero::ImageType::kColor2DMsaaArray;
	auto          image_layers = layered ? depth : 1u;
	// A cube holds six faces even when DEPTH, its last face slice, ends before them (Teardown's
	// sky cube has DEPTH 0).
	if (descriptor.Type() == Prospero::ImageType::kCube) {
		image_layers = std::max(image_layers, 6u);
	}
	auto          view_base    = static_cast<uint32_t>(base_level);
	auto depth_compare_format = SampledDepthCompareFormat(format, resource.depth_compare);
	// A depth-comparison sampler bound to a non-depth guest format (the game samples its
	// D32_SFLOAT_S8_UINT shadow map through an R8G8B8A8 T#) must still read the depth surface through
	// a depth-comparison-capable format and aspect, or the sampled view fails VUID-06479. The policy
	// table only maps the canonical depth guest formats, so fall back by element size here.
	if (resource.depth_compare && !depth_compare_format) {
		switch (Prospero::NumBytesPerElement(format)) {
			case 2: depth_compare_format = vk::Format::eD16Unorm; break;
			case 4: depth_compare_format = vk::Format::eD32Sfloat; break;
			default: break;
		}
	}
	const auto pixel_format = depth_compare_format.value_or(surface_format.vk_format);
	const auto view_format =
	    storage ? StorageViewFormat(resource, format, pixel_format) : pixel_format;
	const auto              block_bytes = Prospero::BlockCompressedBytesPerBlock(format);
	auto&                   desc        = texture.desc;
	texture.format                      = format;
	texture.view_format                 = view_format;
	desc.info.data         = {address, 0};
	desc.info.pixel_format = pixel_format;
	desc.info.guest_format = format;
	desc.info.type         = TextureBaseType(type);
	desc.info.extent       = {width, height, volume ? depth : 1u};
	desc.info.resources    = {levels, image_layers};
	desc.info.bytes_per_block =
	    block_bytes != 0 ? block_bytes : Prospero::NumBytesPerElement(format);
	desc.info.samples   = samples;
	desc.info.tile_mode = tile;
	if (!resource.r128 && descriptor.MetaCompress() && tile != Prospero::TileMode::kDepth) {
		desc.info.metadata.kind = ImageMetadataKind::Dcc;
	}
	if (levels > physical_levels) {
		if (!ResolveTextureMipView(desc.info, physical_levels,
		                           !resource.r128 && descriptor.MetaCompress(), view_levels,
		                           view_base)) {
			// The layout stores no mip past MAX_MIP here, so a view starting in the chain ends at
			// MAX_MIP; dynamic-mip shaders still count mips up to LAST_LEVEL.
			if (base_level >= physical_levels ||
			    resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic) {
				EXIT("unsupported texture mip view changes physical layout: base=%u last=%u "
				     "max=%u extent=%ux%ux%u tile=%u\n",
				     base_level, last_level, max_mip, width, height, depth,
				     static_cast<uint32_t>(tile));
			}
			view_levels                = physical_levels - base_level;
			desc.info.resources.levels = physical_levels;
			desc.info.data.size        = 0;
			desc.info.UpdateSize();
		}
	} else {
		desc.info.UpdateSize();
	}
	// Image heaps keep the descriptors of unmapped textures, which PS5 never samples, whatever
	// their layout.
	if (resource.heap && !context.IsMapped(address, desc.info.data.size)) {
		return false;
	}
	const auto alignment = desc.info.DataAlignment();
	EXIT_NOT_IMPLEMENTED(desc.info.data.size == 0 || alignment == 0 ||
	                     (address & (static_cast<uint64_t>(alignment) - 1u)) != 0);
	if (storage) {
		ValidateStorageTexture(resource, descriptor, desc.info.data.size);
	}
	if (!resource.r128 && descriptor.MetaCompress() && tile != Prospero::TileMode::kDepth) {
		TileSizeAlign metadata_size {};
		(void)TileGetDccSize(width, height, volume ? depth : image_layers,
		                     desc.info.bytes_per_block, physical_levels, tile, metadata_size,
		                     std::countr_zero(samples));
		desc.info.metadata.range         = {descriptor.MetaAddr() << 8u, metadata_size.size};
		desc.info.metadata.dcc_alpha_msb = descriptor.DccAlphaPos();
	}
	desc.view_info = TextureViewInfo(resource, descriptor, view_format, surface_format, storage,
	                                 view_levels, desc.info.resources.layers);
	desc.view_info.base_level = view_base;
	desc.type = storage ? TextureCache::BindingType::Storage : TextureCache::BindingType::Texture;
	desc.heap = resource.heap;
	// Fetches and gathers take texels as they are; table textures are only sampled by known games.
	desc.info.all_levels = !resource.heap && !resource.sample_access_only;
	desc.stencil_clear = stencil_clear;
	return true;
}

TextureBinding RenderExecutor::ResolveTexture(const ShaderRecompiler::IR::ImageResource&   resource,
                                              const ShaderRecompiler::IR::DescriptorValue& value,
                                              bool stencil_clear) {
	m_refused.reset();
	if (resource.atomic64 && !m_context.GetGraphics().shader_image_int64_atomics_enabled) {
		EXIT("64-bit image atomics require shaderImageInt64Atomics\n");
	}
	auto descriptor = DecodeNativeDescriptor<ShaderTextureResource>(value);
	const bool storage = resource.written;
	if (storage) {
		ValidateStorageImageResource(resource);
	}

	auto& texture_cache = m_context.GetTextureCache();
	if (descriptor.IsNull() || ShaderRecompiler::IR::DropsAtomicUpdates(resource, descriptor.Format())) {
		return {.layout = vk::ImageLayout::eGeneral};
	}
	// Image heap resolves do not follow the draws that sample them and storage access is not
	// sampling: neither reports samples.
	if (m_lod_stats && descriptor.MipStatsCntEn() && !resource.heap && !storage) {
		auto&         counter = m_mip_stats[descriptor.MipStatsCntId()];
		const uint8_t base    = descriptor.BaseLevel();
		counter.finest_level  = std::min(counter.finest_level, base);
		if (descriptor.MinLod() > base << 8u) {
			counter.clamped = true;
		} else {
			counter.unclamped = true;
		}
	}

	// Shaders load whole descriptors, also those they do not use, and the guest rewrites tables while
	// they are read. What describes no texture binds null; the caller may report m_refused.
	const auto refuse = [&](const Common::CheckFailed& check, bool unsupported) {
		PerfDiag::GetStats().textures_refused.fetch_add(1, std::memory_order_relaxed);
		m_refused = {check, unsupported};
	};
	const auto hash = [&] {
		return XXH3_64bits_withSeed(value.dwords.data(), sizeof(value.dwords),
		                            resource.first_use_pc ^ (uint64_t {resource.source} << 32u));
	};
	if (!m_known_refusals.empty()) [[unlikely]] {
		if (const auto known = m_known_refusals.find(hash());
		    known != m_known_refusals.end() && known->second.value == value &&
		    known->second.resource == resource) {
			refuse(known->second.check, false);
			return {.layout = vk::ImageLayout::eGeneral};
		}
	}
	TextureDescription texture;
	bool               used   = false;
	const auto         failed = Common::FailedCheck([&] {
		if (DescribeTexture(m_context, resource, descriptor, stencil_clear, texture)) {
			texture_cache.ValidateImageDesc(texture.desc);
			used = true; // Only now: a failed check leaves the lambda.
		}
	});
	if (failed) [[unlikely]] {
		constexpr size_t MaxKnown = 4096;
		if (m_known_refusals.size() >= MaxKnown) m_known_refusals.clear();
		m_known_refusals.insert_or_assign(hash(), KnownRefusal {resource, value, *failed});
		refuse(*failed, false);
	}
	if (!used) {
		return {.layout = vk::ImageLayout::eGeneral};
	}
	auto& desc = texture.desc;

	// What still fails below is a fault of ours, or images at the address that cannot be told apart.
	const std::pair         described {&resource, &value};
	const Common::CheckNote note(
	    [](const void* data) {
		    const auto& [bound, words] = *static_cast<const decltype(described)*>(data);
		    return fmt::format("while binding a texture of shader 0x{:016x}: source={} first_use_pc=0x{:x} "
		                       "written={} heap={} descriptor={:08x}",
		                       PerfDiag::g_image_shader, bound->source, bound->first_use_pc, bound->written,
		                       bound->heap, fmt::join(words->dwords, ","));
	    },
	    &described);
	auto id = texture_cache.FindImage(desc);
	if (!id) {
		if (!texture_cache.CanCreate(desc.info, false)) [[unlikely]] {
			refuse({__FILE__, __LINE__}, true);
		}
		// Another extent at the address holds it; the heap retries once an image is created.
		return {.desc = std::move(desc), .layout = vk::ImageLayout::eGeneral};
	}
	const auto* image = &texture_cache.GetImage(id);
	if (image->depth_id) {
		return {image->depth_id, nullptr, std::move(desc)};
	}
	const auto mismatch = Common::FailedCheck([&] {
		const auto pixel_format = desc.info.pixel_format;
		if (image->info.IsDepth()) {
			if (storage) {
				EXIT("depth target cannot be bound as a storage image\n");
			}
			ValidateSampledDepthBinding(resource, descriptor, *image, pixel_format,
			                            desc.info.data.size);
		} else if (storage) {
			ValidateStorageColorView(image->info.pixel_format, texture.view_format,
			                         descriptor.DstSelXYZW());
		} else {
			// Set after FindImage, whose metadata clears need the attachment-capable format.
			desc.view_info.format = SampledViewFormat(m_context.GetGraphics(), texture.format,
			                                          pixel_format, resource.skip_degamma);
			(void)SelectSampledColorView(image->info.pixel_format, desc.view_info.format,
			                             descriptor.DstSelXYZW());
		}
	});
	if (mismatch) [[unlikely]] {
		refuse(*mismatch, true);
		// Once another image is there it may be right. The stamp is that of the image found.
		desc.stamp = {};
		return {.desc = std::move(desc), .layout = vk::ImageLayout::eGeneral};
	}
	return {id, nullptr, std::move(desc)};
}

void ReportBadTexture(uint64_t shader, std::string_view place, std::string_view reader,
                      const ShaderRecompiler::IR::DescriptorValue& used, const Common::CheckFailed& check,
                      bool unsupported, const ShaderRecompiler::IR::DescriptorValue* now) {
	const std::string_view file {check.file};
	std::string            state = "not known without a wait";
	if (now != nullptr) {
		state = now->dwords == used.dwords
		            ? "the same words"
		            : fmt::format("other words: {:08x}",
		                          fmt::join(now->dwords, ","));
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "GPU: shader 0x{:016x} has a {}, bound as null: {} descriptor={:08x}, failed {}:{}, read by {}, "
	    "guest memory now holds {}\n",
	    shader, unsupported ? "texture that is not supported" : "descriptor of no texture", place,
	    fmt::join(used.dwords, ","), file.substr(file.find_last_of("/\\") + 1u),
	    check.line, reader, state));
}

void ReportBadTarget(std::string_view kind, uint32_t slot, GuestRange range,
                     std::span<const std::byte> registers) {
	if (!ShaderRecompiler::IR::FirstBadDescriptor(range.address, slot, kind)) {
		return;
	}
	std::vector<uint32_t> words(registers.size() / sizeof(uint32_t));
	std::memcpy(words.data(), registers.data(), words.size() * sizeof(uint32_t));
	Log::WriteToConsoleAndLog(fmt::format(
	    "GPU: {} {} lies outside guest memory, bound as null: address=0x{:016x} size=0x{:x} registers={:08x}\n",
	    kind, slot, range.address, range.size, fmt::join(words, ",")));
}

static void ReportBadTexture(const ShaderStageRuntime& stage, uint32_t image,
                             const RenderExecutor::Refusal& refusal) {
	const auto& program = stage.module->info;
	const auto& check   = refusal.check;
	if (!ShaderRecompiler::IR::FirstBadDescriptor(program.shader_hash, image, check.file, check.line)) {
		return;
	}
	const auto& resource = program.info.images[image];
	const auto& used     = stage.resources->images[image];
	const auto  reader   = stage.reader == DescriptorReader::Helper       ? "the helper"
	                       : stage.reader == DescriptorReader::DrawThread ? "a draw thread"
	                                                                      : "the GPU thread";
	ShaderRecompiler::IR::ResourceSnapshot again;
	const ShaderRecompiler::IR::DescriptorValue* now = nullptr;
	if (PipelineCache::ReadAgain(stage, again)) {
		// The images may be in another order, as the module serves other tables too.
		const auto same = std::ranges::find(again.images, used);
		now = same != again.images.end()    ? &*same
		      : image < again.images.size() ? &again.images[image]
		                                    : nullptr;
	}
	ReportBadTexture(program.shader_hash,
	                 fmt::format("stage={} image={} source={} first_use_pc=0x{:x} written={}",
	                             static_cast<uint32_t>(program.stage), image, resource.source,
	                             resource.first_use_pc, resource.written),
	                 reader, used, check, refusal.unsupported, now);
}

static ShaderSamplerResource SamplerDescriptor(const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                               uint32_t index,
                                               const ShaderRecompiler::IR::DescriptorValue& value) {
	auto        descriptor = DecodeNativeDescriptor<ShaderSamplerResource>(value);
	const auto& sampler = program.info.samplers[index];
	if (!sampler.depth_compare) {
		descriptor.fields[0] &= ~(0x7u << 12u);
	}
	if (sampler.force_point_filtering) {
		descriptor.SetPointFiltering();
	}
	return descriptor;
}

static vk::Sampler NativeSampler(RenderContext&                       context,
                                 const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                 uint32_t index,
                                 const ShaderRecompiler::IR::DescriptorValue& value) {
	return context.GetSamplerCache().GetSampler(SamplerDescriptor(program, index, value),
	                                            program.info.samplers[index].integer_border);
}

static vk::DescriptorBufferInfo NativeUpload(RenderContext&            context,
                                             std::span<const uint32_t> data) {
	EXIT_IF(data.empty());
	auto&      buffer = context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
	const auto offset = buffer.Copy(data.data(), data.size_bytes(), 256);
	return {buffer.Handle(), offset, data.size_bytes()};
}

void RenderExecutor::BindImage(ImageId id, bool storage) {
	if (!id) {
		return;
	}
	auto& image = m_context.GetTextureCache().GetImage(id);
	if (image.binding.is_bound) {
		image.binding.force_general |= image.binding.shader_write != storage;
	}
	image.binding.is_bound = true;
	image.binding.shader_write |= storage;
	m_bound_images.push_back(id);
}

void RenderExecutor::BindRenderTarget(ImageId id) {
	auto& image             = m_context.GetTextureCache().GetImage(id);
	image.binding.is_target = true;
	m_bound_images.push_back(id);
}

// The images of a stage as they are bound. Whether a sampler skips degamma (S# bit 31), which selects
// the view of an sRGB image, changes from draw to draw without another module.
class StageImages {
public:
	explicit StageImages(const ShaderStageRuntime& runtime)
	    : m_info(runtime.module->info.info), m_snapshot(*runtime.resources), m_module(runtime.module->id),
	      m_key(m_module) {
		for (size_t i = 0; i < m_snapshot.samplers.size(); ++i) {
			if ((m_snapshot.samplers[i].dwords[0] >> 31u) == 0u) continue;
			m_any_skips = true;
			m_key       = (m_key ^ (i + 1u)) * 0x9e3779b97f4a7c15ull;
		}
	}
	// What the kept images of the whole stage hold for, besides the descriptors.
	[[nodiscard]] uint64_t Key() const { return m_key; }
	// The same of one image.
	[[nodiscard]] uint64_t Key(uint32_t image) const { return Skips(image) ? ~m_module : m_module; }
	// Valid until the next call.
	[[nodiscard]] const ShaderRecompiler::IR::ImageResource& Resource(uint32_t image) {
		if (!Skips(image)) [[likely]] {
			return m_info.images[image];
		}
		m_skipping              = m_info.images[image];
		m_skipping.skip_degamma = true;
		return m_skipping;
	}

private:
	[[nodiscard]] bool Skips(uint32_t image) const {
		using ShaderRecompiler::IR::ImageResource;
		if (!m_any_skips) [[likely]] {
			return false;
		}
		const auto& resource = m_info.images[image];
		const auto  format   = static_cast<Prospero::BufferFormat>(
		    (m_snapshot.images[image].dwords[1] >> 20u) & 0x1ffu);
		if (resource.heap || !Prospero::IsSrgbFormat(format)) return false;
		const auto root = resource.indirect_root != ImageResource::NoIndirectImage ? resource.indirect_root : image;
		return std::ranges::any_of(m_info.sampled_pairs, [&](const auto& pair) {
			const auto sampler = m_info.samplers[pair.sampler].snapshot_index;
			return pair.image == root && sampler < m_snapshot.samplers.size() &&
			       (m_snapshot.samplers[sampler].dwords[0] >> 31u) != 0u;
		});
	}

	const ShaderRecompiler::IR::ShaderInfo&       m_info;
	const ShaderRecompiler::IR::ResourceSnapshot& m_snapshot;
	uint64_t                                      m_module;
	uint64_t                                      m_key;
	bool                                          m_any_skips = false;
	ShaderRecompiler::IR::ImageResource           m_skipping;
};

void RenderExecutor::ResetBindings() {
	for (const auto id: m_bound_images) {
		m_context.GetTextureCache().m_slot_images[id].binding = {};
	}
	m_bound_images.clear();
}

uint64_t g_depth_writer = 0x925e196a1a265632ull;

vk::ImageView RenderExecutor::BindDepthWrites(const ShaderStageRuntime& runtime, uint32_t written) {
	const auto& images = runtime.module->info.info.images;
	const auto& values = runtime.resources->images;
	for (uint32_t i = 0; i < images.size(); i++) {
		if (images[i].written || images[i].heap || values[i] != values[written]) continue;
		const auto id = ResolveTexture(images[i], values[i]).image_id;
		const auto view = id ? m_context.GetTextureCache().BeginDepthWrites(id) : vk::ImageView {};
		m_depth_writes  = view ? id : ImageId {};
		return view;
	}
	return nullptr;
}

void RenderExecutor::FinishDepthWrites() {
	if (m_depth_writes) [[unlikely]] {
		m_context.GetTextureCache().ApplyDepthWrites(std::exchange(m_depth_writes, ImageId {}));
	}
}

static bool SameDescriptorValues(
    const std::vector<ShaderRecompiler::IR::DescriptorValue>& a,
    const std::vector<ShaderRecompiler::IR::DescriptorValue>& b) noexcept {
	using Value = ShaderRecompiler::IR::DescriptorValue;
	static_assert(std::is_trivially_copyable_v<Value> &&
	              std::has_unique_object_representations_v<Value>);
	return a.size() == b.size() &&
	       (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(Value)) == 0);
}

void RenderExecutor::FetchAhead(const NotedDraw& draw) const {
#if defined(__x86_64__) || defined(_M_X64)
	constexpr size_t MaxLines = 8; // Of one array.
	const auto       fetch    = [](const auto&... arrays) {
		const auto one = [](const void* data, size_t bytes) {
			for (size_t at = 0; at < std::min(bytes, MaxLines * 64u); at += 64u) {
				_mm_prefetch(static_cast<const char*>(data) + at, _MM_HINT_T0);
			}
		};
		(one(arrays.data(), arrays.size() * sizeof(arrays[0])), ...);
	};
	const auto stage = [&](const PipelineCache::DrawTables::Stage& tables,
	                       const std::vector<ShaderBufferRange>& ranges, const PreparedBindings* ahead) {
		const auto& resources = tables.resources;
		fetch(tables.read.held, resources.buffers, resources.samplers, resources.flattened_srt,
		      resources.user_data);
		const auto& images = tables.module->info.info.images;
		if (ahead != nullptr && ahead->images_cache_valid) [[likely]] {
			fetch(ahead->image_values, ahead->buffer_sources, ahead->samplers);
			for (const auto& image: ahead->images) {
				if (image.image_id) m_context.GetTextureCache().FetchImage(image.image_id);
			}
		} else if (g_lookup_tables && !m_lod_stats && images.size() == resources.images.size()) {
			for (size_t i = 0; i < images.size(); ++i) {
				if (!images[i].heap) m_context.GetResolveCache().PrefetchTexture(images[i], resources.images[i]);
			}
		}
		for (const auto& range: ranges) m_context.GetBufferCache().FetchLookup(range.address);
	};
	const bool dispatch = std::holds_alternative<DispatchArgs>(draw.args);
	stage(draw.tables.vertex, draw.vertex_stage_buffers,
	      dispatch ? draw.compute.stage.ahead : draw.state.vertex_info[0].stage.ahead);
	if (!dispatch && draw.state.ps_active) {
		stage(draw.tables.pixel, draw.pixel_stage_buffers, draw.state.ps_input_info.stage.ahead);
	}
	PerfDiag::GetStats().fetched_ahead.fetch_add(1, std::memory_order_relaxed);
#endif
}

// A copy for one draw. Where the levels lie in guest memory is most of a binding and serves only
// FindImage, whose result is what was kept; RebindImages, which may call it, resolves anew.
static void CopyKept(TextureBinding& to, const TextureBinding& from) {
	if (!g_fetch_ahead) [[unlikely]] {
		to = from;
		return;
	}
	CopyBinding(to, from);
	to.mip_views = from.mip_views;
}

void CopyBinding(TextureBinding& to, const TextureBinding& from) {
	using Desc = TextureCache::ImageDesc;
	static_assert(std::is_trivially_copyable_v<Desc> && std::is_standard_layout_v<ImageInfo>);
	// Copy a field that is new to one of these below as well. The one of ImageInfo is copied anyway.
	static_assert(sizeof(Desc) - sizeof(ImageInfo) == 104u);
	static_assert(sizeof(TextureBinding) - sizeof(Desc) == 48u);
	constexpr size_t Levels = offsetof(ImageInfo, mip_layout);
	constexpr size_t After  = Levels + sizeof(ImageInfo::mip_layout);
	to.image_id   = from.image_id;
	to.image_view = from.image_view;
	to.layout     = from.layout;
	auto*       target = reinterpret_cast<char*>(&to.desc.info);
	const auto* source = reinterpret_cast<const char*>(&from.desc.info);
	std::memcpy(target, source, Levels);
	std::memcpy(target + After, source + After, sizeof(ImageInfo) - After);
	to.desc.view_info     = from.desc.view_info;
	to.desc.type          = from.desc.type;
	to.desc.heap          = from.desc.heap;
	to.desc.stencil_clear = from.desc.stencil_clear;
	to.desc.overwritten   = from.desc.overwritten;
	to.desc.stamp         = from.desc.stamp;
}

// Without the lock of fetch_add: nobody else counts there, and a count lost to a print does no harm.
static void CountOnGpuThread(std::atomic<uint64_t>& count) {
	count.store(count.load(std::memory_order_relaxed) + 1u, std::memory_order_relaxed);
}

void RenderExecutor::LookUpAhead(const ShaderStageRuntime& runtime, uint64_t window,
                                 PreparedBindings& prepared) const {
	KYTY_PROFILER_FUNCTION();
	const auto& program  = runtime.module->info;
	const auto& snapshot = *runtime.resources;
	const auto& images   = program.info.images;
	StageImages stage_images {runtime};
	prepared.images_cache_valid = false;
	prepared.buffers_table      = 0;
	// Before the lookups: they hold as long as the GPU thread still finds these.
	auto&      buffers = m_context.GetBufferCache();
	const auto table   = buffers.PageTableChanges();
	auto&      cache   = m_context.GetResolveCache();
	const auto epoch   = cache.Epoch();

	if (!m_lod_stats && !images.empty() && images.size() == snapshot.images.size() &&
	    program.shader_hash != g_depth_writer) [[likely]] {
		prepared.images.resize(images.size());
		prepared.image_sources.resize(images.size());
		bool     all        = true;
		bool     clear_keys = false;
		uint64_t tick       = 0;
		for (size_t i = 0; i < images.size(); i++) {
			auto&       image    = prepared.images[i];
			const auto& resource = images[i];
			const auto& value    = snapshot.images[i];
			if (resource.heap) {
				image = {};
				continue;
			}
			// The GPU thread looks up again what is not marked here.
			prepared.image_sources[i] = {};
			// As ResolveTexture, without what it checks of storage images.
			if (!resource.written && !resource.atomic64) {
				const auto descriptor = DecodeNativeDescriptor<ShaderTextureResource>(value);
				if (descriptor.IsNull() ||
				    ShaderRecompiler::IR::DropsAtomicUpdates(resource, descriptor.Format())) {
					image = {.layout = vk::ImageLayout::eGeneral};
					continue;
				}
			}
			bool whole = false;
			const auto place = static_cast<uint32_t>(i);
			if (!cache.PeekTexture(stage_images.Resource(place), value, image, whole)) {
				all = false;
				continue;
			}
			image.mip_views.clear();
			prepared.image_sources[i] = {value, stage_images.Key(place)};
			all &= whole;
			if (const auto& stamp = image.desc.stamp; stamp.clear_keys) {
				all &= stamp.window == window && (!clear_keys || stamp.tick == tick);
				clear_keys = true;
				tick       = stamp.tick;
			}
		}
		if (all) [[likely]] {
			prepared.image_values          = snapshot.images;
			prepared.images_module         = stage_images.Key();
			prepared.images_resolve_epoch  = epoch;
			prepared.images_window         = window;
			// A tick that a stamp was made in. If it is still the current one, it is DrawTick as well.
			prepared.images_tick           = tick;
			prepared.images_has_clear_keys = clear_keys;
			prepared.images_cache_valid    = true;
		}
	}

	if (prepared.sampler_module != runtime.module->id ||
	    !SameDescriptorValues(prepared.sampler_values, snapshot.samplers)) {
		prepared.sampler_module = 0;
		prepared.samplers.clear();
		for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
			const auto& sampler = program.info.samplers[i];
			prepared.samplers.push_back(m_context.GetSamplerCache().PeekSampler(
			    SamplerDescriptor(program, i, snapshot.samplers[sampler.snapshot_index]), sampler.integer_border));
		}
		if (std::ranges::all_of(prepared.samplers, [](vk::Sampler sampler) { return sampler != nullptr; }))
		    [[likely]] {
			prepared.sampler_module = runtime.module->id;
			prepared.sampler_values = snapshot.samplers;
		}
	}

	if (runtime.buffer_ranges != nullptr) [[likely]] {
		const auto& ranges = *runtime.buffer_ranges;
		prepared.buffer_sources.resize(ranges.size());
		bool all = std::ranges::all_of(snapshot.gpu_srt_words, [&](const auto& word) {
			return static_cast<bool>(buffers.PeekBuffer(word.second, sizeof(uint32_t)));
		});
		for (size_t i = 0; all && i < ranges.size(); ++i) {
			const auto [address, size] = ranges[i];
			auto& source               = prepared.buffer_sources[i];
			source                     = {};
			if (size != 0) {
				source = {address, size, buffers.PeekBuffer(address, size)};
				all    = static_cast<bool>(source.id);
			}
		}
		prepared.buffers_table = all ? table : 0u;
	}
}

PreparedBindings& RenderExecutor::BindingsOf(const ShaderStageRuntime& stage, PreparedBindings& own) const {
	if (stage.ahead == nullptr) {
		return own;
	}
	auto&       stats = PerfDiag::GetStats();
	const auto& ahead = *stage.ahead;
	const bool  holds = stage.module->info.info.images.empty() ||
	                    (ahead.images_cache_valid &&
	                     ahead.images_resolve_epoch == m_context.GetResolveCache().Epoch() &&
	                     (!ahead.images_has_clear_keys ||
	                      (ahead.images_window == m_context.GetBufferCache().DrawWindow() &&
	                       ahead.images_tick == m_context.GetCommandScheduler().CurrentTick())));
	CountOnGpuThread(holds ? stats.ahead_images : stats.ahead_images_checked);
	return holds ? *stage.ahead : own;
}

static void ReportAhead(uint64_t wrong, std::string_view what, uint64_t shader) {
	if (wrong != 0 && PerfDiag::GetStats().ahead_wrong.fetch_add(wrong, std::memory_order_relaxed) < 16) {
		Log::WriteToConsoleAndLog(
		    fmt::format("KYTY_LOOK_AHEAD: {} wrong {}, shader 0x{:016x}\n", wrong, what, shader));
	}
}

// ResolveTexture calls FindImage, which may apply a pending color clear that a kept lookup would not. So a
// run without a difference proves nothing about color clears.
void RenderExecutor::CheckAhead(const ShaderStageRuntime& runtime, const PreparedBindings& prepared) {
	const auto& program  = runtime.module->info;
	const auto& snapshot = *runtime.resources;
	StageImages stage_images {runtime};
	uint64_t    wrong    = 0;
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		if (program.info.images[i].heap) continue;
		const auto  again = ResolveTexture(stage_images.Resource(i), snapshot.images[i]);
		const auto& found = prepared.images[i];
		// The view that TextureCache::FindTexture would give: LookUpAhead leaves out images that lack a level
		// or have a view for each.
		const auto  has_view = [&] {
			auto& image = m_context.GetTextureCache().GetImage(again.image_id);
			return image.backing.first_level == 0 && image.FindView(again.desc.view_info) == found.image_view;
		};
		wrong += again.image_id != found.image_id ||
		                 (again.image_id && (again.desc.type != found.desc.type ||
		                                     again.desc.view_info != found.desc.view_info ||
		                                     (found.image_view != nullptr && !has_view())))
		             ? 1u
		             : 0u;
	}
	m_refused.reset();
	for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
		wrong += NativeSampler(m_context, program, i, snapshot.samplers[program.info.samplers[i].snapshot_index]) !=
		                 prepared.samplers[i]
		             ? 1u
		             : 0u;
	}
	ReportAhead(wrong, "images or samplers", program.shader_hash);
}

void RenderExecutor::PrepareBindings(const ShaderStageRuntime& runtime,
                                     PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(!runtime);
	const auto& program  = runtime.module->info;
	const auto& snapshot = *runtime.resources;
	if (program.has_address_writes) [[unlikely]] {
		m_context.GetTextureCache().ForgetImageFills();
	}
	prepared.runtime = &runtime;
	prepared.gds = {nullptr, 0, VK_WHOLE_SIZE};
	prepared.gds_ordered = true;
	prepared.flattened_srt = prepared.flattened_srt_uniform = {};
	prepared.shader_data_buffer = {};
	prepared.shared_memory = {};
	prepared.shader_data.clear();
	const auto image_count = program.info.images.size();
	if (image_count != 0) {
		StageImages stage_images {runtime};
		auto&       resolve_cache = m_context.GetResolveCache();
		auto&       texture_cache = m_context.GetTextureCache();
		const auto  resolve_epoch = resolve_cache.Epoch();
		const auto  window        = m_context.GetBufferCache().DrawWindow();
		const auto  tick          = m_context.GetCommandScheduler().CurrentTick();
		PerfDiag::g_image_shader  = program.shader_hash;

		const bool images_fast_hit =
		    !m_lod_stats && prepared.images_cache_valid &&
		    prepared.images_module == stage_images.Key() &&
		    prepared.images_resolve_epoch == resolve_epoch &&
		    prepared.images.size() == image_count &&
		    (!prepared.images_has_clear_keys ||
		     (prepared.images_window == window && prepared.images_tick == tick)) &&
		    SameDescriptorValues(prepared.image_values, snapshot.images);

		if (images_fast_hit) [[likely]] {
			m_bound_images.reserve(m_bound_images.size() + image_count);
			for (const auto& image: prepared.images) {
				if (image.image_id) {
					texture_cache.m_slot_images[image.image_id].tick_accessed_last =
					    texture_cache.m_gc_tick;
					BindImage(image.image_id,
					          image.desc.type == TextureCache::BindingType::Storage);
				}
			}
		} else {
			prepared.images.resize(image_count);
			prepared.image_sources.resize(image_count);
			bool all_cacheable  = !m_lod_stats && program.shader_hash != g_depth_writer &&
			                      snapshot.images.size() == image_count;
			bool has_clear_keys = false;
			uint32_t kept = 0, resolved = 0;
			if (g_lookup_tables && !m_lod_stats) {
				// They are far apart in memory, so fetch them together.
				for (uint32_t i = 0; i < image_count; i++) {
					const auto& source = prepared.image_sources[i];
					if (!program.info.images[i].heap && (source.module != runtime.module->id ||
					                                     source.value != snapshot.images[i])) {
						resolve_cache.PrefetchTexture(program.info.images[i], snapshot.images[i]);
					} else if (g_fetch_ahead && prepared.images[i].image_id) {
						texture_cache.FetchImage(prepared.images[i].image_id);
					}
				}
				// The images themselves, each a load after the one that names it.
				for (uint32_t i = 0; g_fetch_ahead && image_count > 1u && i < image_count; i++) {
					const auto& source = prepared.image_sources[i];
					if (!program.info.images[i].heap && (source.module != runtime.module->id ||
					                                     source.value != snapshot.images[i])) {
						resolve_cache.FetchKeptImage(program.info.images[i], snapshot.images[i]);
					}
				}
			}
			for (uint32_t i = 0; i < image_count; i++) {
				auto& image = prepared.images[i];
				if (program.info.images[i].heap) {
					image = {};
					continue;
				}
				auto& source = prepared.image_sources[i];
				if (program.shader_hash == g_depth_writer &&
				    program.info.images[i].written) [[unlikely]] {
					if (const auto view = BindDepthWrites(runtime, i)) {
						source           = {};
						image            = {};
						image.image_view = view;
						continue;
					}
				}
				// ResolveTexture counts mip stats.
				if (m_lod_stats || source.module != stage_images.Key(i) ||
				    source.value != snapshot.images[i] ||
				    !resolve_cache.Reuse(image.image_id, image.desc.stamp)) {
					const auto& resource = stage_images.Resource(i);
					source               = {snapshot.images[i], stage_images.Key(i)};
					const auto* known =
					    m_lod_stats ? nullptr
					                : resolve_cache.FindTexture(resource, snapshot.images[i]);
					if (known != nullptr) {
						CopyKept(image, *known);
						kept++;
					} else {
						resolved++;
						auto binding = ResolveTexture(resource, snapshot.images[i]);
						if (m_refused) [[unlikely]] {
							ReportBadTexture(runtime, i, *m_refused);
						}
						binding.mip_views.swap(image.mip_views);
						binding.mip_views.clear();
						image = std::move(binding);
						resolve_cache.SetTexture(resource, snapshot.images[i], image);
					}
				}
				if (all_cacheable) {
					if (image.image_id) {
						if (image.desc.stamp.epoch == 0 ||
						    texture_cache.m_slot_images[image.image_id].backing.first_level != 0) {
							all_cacheable = false;
						} else {
							has_clear_keys |= image.desc.stamp.clear_keys;
						}
					} else if (image.desc.info.data.size != 0) {
						// FindImage failed due to overlap; must retry next draw.
						all_cacheable = false;
					}
				}
				BindImage(image.image_id, image.desc.type == TextureCache::BindingType::Storage);
			}
			PerfDiag::GetStats().textures_kept.fetch_add(kept, std::memory_order_relaxed);
			PerfDiag::GetStats().textures_resolved.fetch_add(resolved, std::memory_order_relaxed);
			// Only mark the whole array cacheable if no invalidation occurred mid-loop.
			const bool clear_keys_stable =
			    !has_clear_keys || (m_context.GetBufferCache().DrawWindow() == window &&
			                        m_context.GetCommandScheduler().CurrentTick() == tick);
			if (all_cacheable && resolve_cache.Epoch() == resolve_epoch && clear_keys_stable) {
				prepared.image_values          = snapshot.images;
				prepared.images_module         = stage_images.Key();
				prepared.images_resolve_epoch  = resolve_epoch;
				prepared.images_window         = window;
				prepared.images_tick           = tick;
				prepared.images_has_clear_keys = has_clear_keys;
				prepared.images_cache_valid    = true;
			} else {
				prepared.images_cache_valid = false;
			}
		}
	} else {
		prepared.images.clear();
		prepared.image_sources.clear();
		prepared.images_cache_valid = false;
	}
	// The sampler cache keeps every sampler it made.
	if (prepared.sampler_module != runtime.module->id ||
	    !SameDescriptorValues(prepared.sampler_values, snapshot.samplers)) {
		prepared.sampler_module = runtime.module->id;
		prepared.sampler_values = snapshot.samplers;
		prepared.samplers.clear();
		prepared.samplers.reserve(program.info.samplers.size());
		for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
			prepared.samplers.push_back(NativeSampler(
			    m_context, program, i, snapshot.samplers[program.info.samplers[i].snapshot_index]));
		}
	}
	if (g_look_ahead == 2 && runtime.ahead == &prepared && program.shader_hash != g_depth_writer) [[unlikely]] {
		CheckAhead(runtime, prepared);
	}
	prepared.shader_data.reserve(program.bindings.ShaderDataDwords());
	for (const auto reg: program.info.user_data_registers) {
		prepared.shader_data.push_back(snapshot.user_data[reg - program.user_data_base]);
	}
	prepared.shader_data.resize(program.bindings.ShaderDataDwords());
	if (const auto dword = program.bindings.table_offset_dword;
	    dword != ShaderRecompiler::IR::PushData::NoStart) {
		EXIT_IF(dword + snapshot.table_offsets.size() > program.bindings.memory_offset_dword);
		std::ranges::copy(snapshot.table_offsets, prepared.shader_data.begin() + dword);
	}
	if (const auto dword = program.bindings.clip_space_dword;
	    dword != ShaderRecompiler::IR::PushData::NoStart) [[unlikely]] {
		const auto& viewport =
		    m_context.GetCommandScheduler().Buffer().GetRegisters().GetScreenViewport().viewports[0];
		// The host viewport that CLIP_DISABLE draws use, see UpdateGraphicsDynamicState.
		const auto&           limits = m_context.GetGraphics().GetPhysicalDeviceProperties().limits;
		const std::array      scale {viewport.xscale, viewport.yscale};
		const std::array      offset {viewport.xoffset, viewport.yoffset};
		for (uint32_t axis = 0; axis < 2u; ++axis) {
			const auto half_extent =
			    static_cast<float>(std::min(limits.maxViewportDimensions[axis], 16384u)) * 0.5f;
			prepared.shader_data[dword + axis * 2u]      = std::bit_cast<uint32_t>(scale[axis] / half_extent);
			prepared.shader_data[dword + axis * 2u + 1u] =
			    std::bit_cast<uint32_t>(offset[axis] / half_extent - 1.0f);
		}
	}
	if (program.bindings.descriptor_counts[static_cast<size_t>(BindingKind::Gds)] != 0) {
		prepared.gds.buffer = m_context.GetBufferCache().GetGdsBuffer()->Handle();
	}
}

// Shaders load whole descriptors, also those they do not use for this draw or dispatch, so a slot
// the game never filled may hold anything.
static void ReportBadBuffer(const ShaderStageRuntime& stage, uint32_t resource, uint64_t address,
                            uint64_t size) {
	static std::atomic<uint32_t> log_count {0};
	if (log_count.fetch_add(1, std::memory_order_relaxed) >= 32) {
		return;
	}
	const auto& program  = stage.module->info;
	const auto& metadata = program.info.buffers[resource];
	const auto& words    = stage.resources->buffers[resource].dwords;
	Log::WriteToConsoleAndLog(fmt::format(
	    "GPU: shader 0x{:016x} (stage {}) has a buffer outside guest memory, bound as null: buffer={} "
	    "source={} address=0x{:012x} size=0x{:x} written={} descriptor={:08x},{:08x},{:08x},{:08x} "
	    "user_data={:08x}\n",
	    program.shader_hash, static_cast<uint32_t>(program.stage), resource, metadata.source, address,
	    size, metadata.written, words[0], words[1], words[2], words[3],
	    fmt::join(stage.resources->user_data, ",")));
}

void DescribeBuffers(const GraphicContext&                      graphics,
                     std::span<const ShaderStageRuntime* const> stages,
                     const ShaderStageRuntime& stage, std::vector<ShaderBufferRange>& ranges) {
	const auto& program  = stage.module->info;
	const auto& snapshot = *stage.resources;
	ranges.assign(program.bindings.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)], {});
	if (ranges.empty()) {
		return;
	}
	for (uint32_t resource = 0; resource < program.info.buffers.size(); ++resource) {
		const auto& metadata = program.info.buffers[resource];
		if (metadata.descriptor_index == UINT32_MAX) continue;
		const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[resource]);
		const auto address = descriptor.Base48();
		auto size = BufferBindingSize(metadata, descriptor);
		if (address == 0 || size == 0) {
			continue;
		}
		const auto described_size = size;
		if (descriptor.NumRecords() == UINT32_MAX) {
			if (metadata.written) {
				// Sentinel write ranges end before tables captured by any bound stage.
				for (const auto* reader: stages) {
					for (const auto [read_address, read_size]: reader->resources->specialization_reads) {
						if (read_size == 0) continue;
						if (read_address > address) {
							size = std::min(size, read_address - address);
						} else if (address - read_address < read_size) {
							EXIT("scalar resource reads overlap a shader buffer write\n");
						}
					}
				}
			}
			//  PPSA15246
			const auto limit =
			    uint64_t {graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange} -
			    (graphics.StorageMinAlignment() - 1);
			size = Libs::LibKernel::Memory::ClampRangeSize(
			    address, std::min({size, uint64_t {256} * 1024 * 1024, limit}));
		} else if (size >= (uint64_t {1} << 30u)) {
			//  PPSA18026
			// Finite descriptors can span sparse PRT holes; oversized pool windows are mapped
			// in pieces, so they end at their last committed range.
			size = Libs::LibKernel::Memory::ClampRangeSize(address, size, true);
		}
		if (!GuestRange {address, size}.Valid()) [[unlikely]] {
			ReportBadBuffer(stage, resource, address, described_size);
			continue;
		}
		ranges[metadata.descriptor_index] = {address, size};
	}
}

void RenderExecutor::FindBuffers(std::span<PreparedBindings* const> stages) {
	KYTY_PROFILER_FUNCTION();
	auto& cache = m_context.GetBufferCache();
	std::array<const ShaderStageRuntime*, 4> runtimes {};
	EXIT_IF(stages.size() > runtimes.size());
	std::ranges::transform(stages, runtimes.begin(), [](const auto* stage) { return stage->runtime; });
	for (auto* stage: stages) {
		auto& prepared = *stage;
		if (auto* ahead = prepared.runtime->ahead; ahead != nullptr) {
			const bool holds = ahead->buffers_table != 0 && ahead->buffers_table == cache.PageTableChanges();
			auto&      stats = PerfDiag::GetStats();
			CountOnGpuThread(holds ? stats.ahead_buffers : stats.ahead_buffers_checked);
			if (holds && g_look_ahead == 2) [[unlikely]] {
				// Described anew, not the ranges of the draw thread. If the guest changes its memory map in
				// between, a range that was right may count as wrong, which is rare.
				DescribeBuffers(m_context.GetGraphics(), std::span {runtimes}.first(stages.size()),
				                *prepared.runtime, prepared.buffer_ranges);
				const auto& ranges = prepared.buffer_ranges;
				uint64_t    wrong  = ahead->buffer_sources.size() != ranges.size() ? 1u : 0u;
				for (size_t i = 0; wrong == 0 && i < ranges.size(); ++i) {
					const auto& [address, size, id] = ahead->buffer_sources[i];
					const auto range = size != 0 ? ShaderBufferRange {address, size} : ShaderBufferRange {};
					wrong += range != (ranges[i].size != 0 ? ranges[i] : ShaderBufferRange {}) ||
					                 (size != 0 && (cache.OwnerOf(address) != id ||
					                                (address != 0 && !cache.GetBuffer(id).IsInBounds(address, size))))
					             ? 1u
					             : 0u;
				}
				ReportAhead(wrong, "buffers", prepared.runtime->module->info.shader_hash);
			}
			if (holds) [[likely]] {
				if (ahead != stage) prepared.buffer_sources.swap(ahead->buffer_sources);
				continue;
			}
		}
		for (const auto& [index, address]: prepared.runtime->resources->gpu_srt_words) {
			(void)cache.FindBuffer(address, sizeof(uint32_t));
		}
		const auto* ranges = prepared.runtime->buffer_ranges;
		if (ranges == nullptr) {
			DescribeBuffers(m_context.GetGraphics(), std::span {runtimes}.first(stages.size()),
			                *prepared.runtime, prepared.buffer_ranges);
			ranges = &prepared.buffer_ranges;
		}
		prepared.buffer_sources.resize(ranges->size());
		for (size_t i = 0; i < ranges->size(); ++i) {
			const auto [address, size] = (*ranges)[i];
			if (size == 0) {
				prepared.buffer_sources[i] = {};
			} else {
				prepared.buffer_sources[i] = {address, size, cache.FindBuffer(address, size)};
			}
		}
	}
}

void RenderExecutor::RebindBuffers(PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	const auto& program  = prepared.runtime->module->info;
	const auto& snapshot = *prepared.runtime->resources;
	const auto& layout   = program.bindings;

	PerfDiag::ScopedWriter writer(PerfDiag::Writer::Shader, program.shader_hash);
	RangeSet               unwritten, written; // Only for the check mode of the written parts.
	prepared.buffers.resize(layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)]);
	std::fill(prepared.shader_data.begin() + layout.memory_offset_dword,
	          prepared.shader_data.end(), 0);
	auto pack_memory_offset = [&](uint32_t index, uint32_t offset) {
		const auto dword = layout.memory_offset_dword + index / 4u;
		const auto shift = (index % 4u) * 8u;
		prepared.shader_data[dword] |= offset << shift;
	};
	auto stride_dword = layout.MemoryStrideDword();
	for (const auto& resource: program.info.buffers) {
		const auto index = resource.descriptor_index;
		if (index == UINT32_MAX) continue;
		if (resource.packed_stride == ShaderRecompiler::IR::BufferResource::RuntimeStride) {
			const auto& descriptor = snapshot.buffers[static_cast<size_t>(&resource - program.info.buffers.data())];
			prepared.shader_data[stride_dword++] =
			    DecodeNativeDescriptor<ShaderBufferResource>(descriptor).Stride();
		}
		uint32_t buffer_offset = 0;
		std::span<const BufferCache::Part> written_parts;
		BufferCache::Part                  nodes;
		if (resource.written) {
			// One record of the size the shader gives its header, not an array that happens to be as
			// large.
			const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(
			    snapshot.buffers[static_cast<size_t>(&resource - program.info.buffers.data())]);
			if (descriptor.NumRecords() == 1u && descriptor.Stride() == prepared.buffer_sources[index].size) {
				written_parts = WrittenParts(program.shader_hash, descriptor.Stride());
			} else if (const auto& source = prepared.buffer_sources[index];
			           WrittenPartsEnabled() &&
			           IsTreeWithHeader(program.shader_hash, descriptor.Stride(), source.address, source.size))
			    [[unlikely]] {
				nodes         = {0x100u, static_cast<uint32_t>(source.size) - 0x100u};
				written_parts = {&nodes, 1};
			} else if (const auto end = WrittenPartsEnabled() ? StoredEnd(program.shader_hash, resource,
			                                                                 descriptor, source.size)
			                                                     : 0u;
			           end != 0u) [[unlikely]] {
				nodes         = {0u, end};
				written_parts = {&nodes, 1};
			}
		}
		if (WrittenPartsMode() == 2 && resource.written) [[unlikely]] {
			const auto& [address, size, id] = prepared.buffer_sources[index];
			if (size != 0) (written_parts.empty() ? written : unwritten).Add(address, size);
			for (const auto& part: written_parts) written.Add(address + part.offset, part.size);
			written_parts = {};
		}
		prepared.buffers[index] = NativeStorageBuffer(m_context, prepared.buffer_sources[index],
		                                              resource, buffer_offset, written_parts);
		pack_memory_offset(index, buffer_offset);
		// Null bindings allow 0 bytes, not the shared null buffer's 16, so no store reaches it.
		prepared.shader_data[layout.MemorySizeDword() + index] =
		    static_cast<uint32_t>(prepared.buffer_sources[index].size + buffer_offset);
	}
	if (!unwritten.Empty()) [[unlikely]] {
		// Buffers of one shader overlap, so what one leaves alone another may write.
		written.ForEach([&](uint64_t begin, uint64_t end) { unwritten.Subtract(begin, end - begin); });
		unwritten.ForEach([&](uint64_t begin, uint64_t end) {
			m_context.GetBufferCache().ExpectUnwritten(begin, end - begin);
		});
	}
	if (layout.descriptor_counts[static_cast<size_t>(BindingKind::FlattenedSrt)] != 0 ||
	    layout.descriptor_counts[static_cast<size_t>(BindingKind::FlattenedSrtUniform)] != 0) {
		prepared.flattened_srt = NativeUpload(m_context, snapshot.flattened_srt);
		m_context.GetBufferCache().CopyWordsToStream(snapshot.gpu_srt_words,
		                                             prepared.flattened_srt.offset);
		// The shader declares whole vec4s; the upload is aligned to 256 bytes, so they are in it.
		prepared.flattened_srt_uniform       = prepared.flattened_srt;
		prepared.flattened_srt_uniform.range = std::min<vk::DeviceSize>(
		    Common::AlignUp(prepared.flattened_srt.range, vk::DeviceSize {16}),
		    ShaderRecompiler::IR::UniformBufferBytes);
	}
	if (layout.descriptor_counts[static_cast<size_t>(BindingKind::ShaderData)] != 0) {
		prepared.shader_data_buffer = NativeUpload(m_context, prepared.shader_data);
	}
}

void RenderExecutor::RebindImages(PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	const auto& program       = prepared.runtime->module->info;
	const auto& snapshot      = *prepared.runtime->resources;
	auto&       images        = prepared.images;
	auto&       texture_cache = m_context.GetTextureCache();
	PerfDiag::g_image_shader  = program.shader_hash;
	// A binding that PrepareBindings kept has the views of its last use.
	if (texture_cache.AccessTextures(images)) {
		return;
	}
	StageImages stage_images {*prepared.runtime};
	// Acquire each view before a later overlapping descriptor can replace its image.
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		if (!images[i].image_id) continue;
		auto& old_image = texture_cache.m_slot_images[images[i].image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			old_image.binding           = {};
			prepared.images_cache_valid = false;
			images[i] = ResolveTexture(stage_images.Resource(i), snapshot.images[i]);
			BindImage(images[i].image_id,
			          images[i].desc.type == TextureCache::BindingType::Storage);
			if (!images[i].image_id) [[unlikely]] {
				continue; // What is there now does not fit the descriptor.
			}
		}
		auto& binding = images[i];
		binding.mip_views.clear();
		const auto& resource = program.info.images[i];
		if (resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic) {
			EXIT_IF(resource.mip_count == 0u ||
			        resource.mip_count != binding.desc.view_info.level_count);
			binding.mip_views.reserve(resource.mip_count);
			for (uint32_t mip = 0; mip < resource.mip_count; mip++) {
				auto desc = binding.desc;
				desc.view_info.base_level += mip;
				desc.view_info.level_count = 1;
				// The shader selects the mip after applying the guest minimum LOD.
				desc.view_info.min_lod = 0;
				binding.mip_views.push_back(texture_cache.FindTexture(binding.image_id, desc));
			}
			binding.image_view = binding.mip_views.front();
		} else {
			const bool unknown = binding.image_view == nullptr;
			binding.image_view = texture_cache.FindTexture(binding.image_id, binding.desc);
			if (unknown) {
				m_context.GetResolveCache().SetTextureView(stage_images.Resource(i), snapshot.images[i],
				                                           binding.image_id, binding.image_view);
			}
		}
	}
}

void RenderExecutor::PrepareGraphicsBindings(std::span<PreparedBindings* const> stages,
                                             DrawTargets&                       targets) {
	bool uses_dma        = false;
	bool uses_image_heap = false;
	FindBuffers(stages);
	for (auto* stage: stages) {
		uses_dma |= stage->runtime->module->info.info.uses_dma;
		uses_image_heap |= stage->runtime->module->info.info.uses_image_heap;
	}
	if (uses_dma) {
		const auto window = m_context.GetBufferCache().DrawWindow();
		const auto tick   = m_context.GetCommandScheduler().DrawTick();
		// Same rationale as CommandBuffer::PrepareComputeBda(): the guest wrote what draws read
		// before the draw window began, so re-draining m_bda_sync on every draw inside the same
		// window re-closes pages that another CPU thread is actively writing for the next frame.
		static thread_local const RenderContext* s_last_bda_context = nullptr;
		static thread_local uint64_t             s_last_bda_window  = UINT64_MAX;
		static thread_local uint64_t             s_last_bda_tick    = UINT64_MAX;
		// As there, a new buffer brings pages that were not uploaded.
		static thread_local uint64_t             s_last_bda_table   = UINT64_MAX;
		if (s_last_bda_context != &m_context || s_last_bda_window != window ||
		    s_last_bda_tick != tick || s_last_bda_table != m_context.GetBufferCache().PageTableChanges()) {
			m_context.PrepareBda();
			s_last_bda_table   = m_context.GetBufferCache().PageTableChanges();
			s_last_bda_context = &m_context;
			s_last_bda_window  = window;
			s_last_bda_tick    = tick;
		}
	}
	if (uses_image_heap) {
		m_context.GetImageHeap().Rebind(*this);
	}
	for (auto* stage: stages) {
		RebindImages(*stage);
	}
	auto& cache = m_context.GetTextureCache();
	for (auto& target: std::span {targets.colors, targets.color_count}) {
		EXIT_IF(!target.image_id);
		auto& old_image = cache.m_slot_images[target.image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			old_image.binding = {};
			target.desc.view_info.base_level = target.guest_mip_level;
			target.desc.view_info.base_layer = target.guest_array_layer;
			target.image_id = cache.FindImage(target.desc);
			BindRenderTarget(target.image_id);
			m_target_registers.known = false;
			m_pass.number            = 0;
		}
	}
	// A sampled view can grow the depth image into a larger one at the same address.
	if (auto& depth = targets.depth; depth.image_id) {
		auto& old_image = cache.m_slot_images[depth.image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			old_image.binding = {};
			depth.image_id    = cache.FindImage(depth.desc);
			BindRenderTarget(depth.image_id);
			m_target_registers.known = false;
			m_pass.number            = 0;
			// Depth found again from a color copy frees the image a binding of this draw holds.
			for (auto* stage: stages) {
				for (const auto& binding: stage->images) {
					const auto* bound = cache.m_slot_images.try_get(binding.image_id);
					if (binding.image_id &&
					    (bound == nullptr || !bound->registered || bound->binding.needs_rebind)) {
						EXIT("TextureCache: depth target rediscovery replaced a bound image\n");
					}
				}
			}
		}
	}
	// Discovery can read back PS5 metadata and submit the scheduler. Reserve draw buffers only
	// after image identities are final; attachment layout transitions follow buffer alias copies.
	for (auto* stage: stages) {
		RebindBuffers(*stage);
	}
}

void RenderExecutor::CommitBindings(CommandBuffer&                     buffer,
                                    vk::PipelineBindPoint              pipeline_bind_point,
                                    const PipelineCache::Pipeline&     pipeline,
                                    std::span<PreparedBindings* const> prepared_bindings) {
	KYTY_PROFILER_FUNCTION();
	auto                           vk_buffer              = buffer.Native();
	size_t                         image_descriptor_count = 0;
	ShaderRecompiler::IR::PushData push_data;
	bool                           has_push_data = false;
	for (const auto* prepared: prepared_bindings) {
		const auto& program = prepared->runtime->module->info;
		if (program.has_address_writes) [[unlikely]] {
			m_context.GetCommandScheduler().NoteAddressWrites();
		}
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto index = std::countr_zero(mask);
			const auto count = program.bindings.descriptor_counts[index];
			if (index >= ShaderRecompiler::IR::FirstImageBinding &&
			    index <= static_cast<size_t>(BindingKind::Samplers)) {
				image_descriptor_count += count;
			}
		}
		EXIT_IF(!(pipeline.push_stages & NativeShaderStage(program.stage)));
	}
	if (pipeline.uses_image_heap) {
		m_context.GetImageHeap().Commit(buffer, pipeline_bind_point, pipeline.pipeline_layout);
	}
	m_descriptor_images.resize(image_descriptor_count);
	m_descriptor_writes.clear();
	size_t image_cursor = 0;
	std::array<vk::DescriptorBufferInfo, 2> address_buffers;

	static thread_local std::vector<vk::ImageMemoryBarrier2> s_image_barriers;
	s_image_barriers.clear();
	const auto image_dst_stage = vk::PipelineStageFlagBits2::eAllGraphics |
	                             vk::PipelineStageFlagBits2::eComputeShader;
	const bool is_current_cmd  = vk_buffer == m_context.GetCommandScheduler().Current().Native();
	const auto flush_barriers  = [&]() {
		if (s_image_barriers.empty()) {
			return;
		}
		buffer.EndRendering();
		vk::DependencyInfo dependency {};
		dependency.imageMemoryBarrierCount = static_cast<uint32_t>(s_image_barriers.size());
		dependency.pImageMemoryBarriers    = s_image_barriers.data();
		vk_buffer.pipelineBarrier2(dependency);
		if (DescriptorStatsEnabled()) {
			GetDescriptorStats().transit_barriers.fetch_add(1, std::memory_order_relaxed);
		}
		if (buffer.ComputePending()) {
			PerfDiag::GetStats().compute_image_barriers.fetch_add(1, std::memory_order_relaxed);
		}
		if (GpuTimer::TimesGroups()) [[unlikely]] {
			GpuTimer::NoteImageBarrier();
		}
		s_image_barriers.clear();
	};
	const auto queue_image_barriers = [&](Image& image, vk::ImageLayout layout,
	                                      vk::AccessFlags2                     access,
	                                      std::optional<ImageSubresourceRange> range) {
		const auto barriers = image.GetBarriers(
		    layout, access, image_dst_stage, range,
		    pipeline_bind_point == vk::PipelineBindPoint::eCompute);
		if (barriers.empty()) {
			return;
		}
		if (is_current_cmd && std::ranges::all_of(barriers, [](const auto& barrier) {
			    return barrier.oldLayout == vk::ImageLayout::eUndefined;
		    })) {
			buffer.EndRendering();
			for (const auto& barrier: barriers) {
				m_context.GetCommandScheduler().BarrierFirst(barrier);
			}
			return;
		}
		// Barriers inside one vkCmdPipelineBarrier2 do not order against each other; if the same
		// image appears twice in one draw/dispatch with distinct transitions, flush first.
		if (!s_image_barriers.empty() &&
		    std::ranges::any_of(s_image_barriers, [&](const vk::ImageMemoryBarrier2& queued) {
			    return queued.image == image.backing.image;
		    })) {
			flush_barriers();
		}
		if (GpuTimer::TimesGroups()) [[unlikely]] {
			GpuTimer::Describe(std::format(" bind:{:x}:{}/{:x}>{}/{:x}", image.info.data.address,
			                               vk::to_string(barriers[0].oldLayout),
			                               static_cast<uint64_t>(static_cast<VkAccessFlags2>(barriers[0].srcAccessMask)),
			                               vk::to_string(barriers[0].newLayout),
			                               static_cast<uint64_t>(static_cast<VkAccessFlags2>(barriers[0].dstAccessMask))));
		}
		s_image_barriers.insert(s_image_barriers.end(), barriers.begin(), barriers.end());
	};

	for (auto* prepared: prepared_bindings) {
		const auto& program     = prepared->runtime->module->info;
		auto&       descriptors = *prepared;
		if (descriptors.gds.buffer != nullptr && descriptors.gds_ordered) {
			flush_barriers();
			buffer.EndRendering();
			const auto barrier       = MakeGdsDependency(descriptors.gds.buffer);
			const auto shader_stages = ShaderPipelineStages(NativeShaderStage(program.stage));
			vk_buffer.pipelineBarrier(
			    vk::PipelineStageFlagBits::eHost | vk::PipelineStageFlagBits::eTransfer |
			        vk::PipelineStageFlagBits::eAllGraphics |
			        vk::PipelineStageFlagBits::eComputeShader,
			    shader_stages, vk::DependencyFlags {}, 0, nullptr, 1, &barrier, 0, nullptr);
		}

		for (uint32_t i = 0; i < program.info.images.size(); i++) {
			auto& binding = descriptors.images[i];
			if (!binding.image_id) continue;
			auto& image = m_context.GetTextureCache().GetImage(binding.image_id);
			const auto&                 view = binding.desc.view_info;
			const ImageSubresourceRange range {view.base_level, view.level_count, view.base_layer,
			                                   view.layer_count};
			const bool storage = binding.desc.type == TextureCache::BindingType::Storage;
			if (image.binding.is_target) {
				const auto layout = image.binding.attachment_layout;
				EXIT_IF(layout == vk::ImageLayout::eUndefined);
				if (image.info.IsDepth()) {
					const auto host_view =
					    std::ranges::find(image.views, binding.image_view, &CachedImageView::view);
					EXIT_IF(storage || host_view == image.views.end());
					const auto aspect = host_view->info.aspect;
					if (aspect & ~DepthReadableAspects(layout)) {
						EXIT("sampling a writable depth/stencil attachment aspect\n");
					}
				}
				queue_image_barriers(
				    image, layout,
				    image.binding.attachment_access | vk::AccessFlagBits2::eShaderRead |
				        (image.binding.shader_write ? vk::AccessFlagBits2::eShaderWrite
				                                    : vk::AccessFlags2 {}),
				    {});
			} else if (image.binding.force_general && !image.info.IsDepth()) {
				const vk::AccessFlags2 storage_access = image.binding.shader_write
				                                            ? vk::AccessFlagBits2::eShaderWrite
				                                            : vk::AccessFlags2 {};
				queue_image_barriers(image, vk::ImageLayout::eGeneral,
				                     vk::AccessFlagBits2::eShaderRead | storage_access, {});
			} else if (storage) {
				queue_image_barriers(
				    image, vk::ImageLayout::eGeneral,
				    vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite, range);
			} else {
				const auto  read_layout = image.ReadLayout();
				const auto& state       = image.backing.state;
				if (image.backing.image != nullptr && image.backing.subresource_states.empty() &&
				    state.layout == read_layout &&
				    state.access_mask == vk::AccessFlagBits2::eShaderRead) [[likely]] {
					binding.layout = read_layout;
					continue;
				}
				queue_image_barriers(image, read_layout, vk::AccessFlagBits2::eShaderRead, range);
			}
			binding.layout = image.backing.state.layout;
		}

		std::array<size_t, ShaderRecompiler::IR::ImageBindingCount> image_starts {};
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto index = std::countr_zero(mask);
			const auto kind = static_cast<BindingKind>(index);
			vk::WriteDescriptorSet write {};
			write.dstBinding = ShaderRecompiler::IR::NativeBinding(program.stage, kind);
			write.descriptorType = NativeDescriptorType(kind);
			write.descriptorCount = program.bindings.descriptor_counts[index];
			const auto image_start = image_cursor;
			if (ShaderRecompiler::IR::ImageBindingResourceClass(kind) !=
			    ShaderRecompiler::IR::ImageResourceClass::None) {
				image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] = image_start;
				image_cursor += write.descriptorCount;
			} else {
				switch (kind) {
					case BindingKind::Buffers:
						write.pBufferInfo = descriptors.buffers.data();
						break;
					case BindingKind::BdaPagetable:
					case BindingKind::FaultBuffer: {
						auto& cache = m_context.GetBufferCache();
						const auto* bda_buffer = kind == BindingKind::BdaPagetable
						                             ? cache.GetBdaPageTableBuffer()
						                             : cache.GetFaultBuffer();
						auto& view = address_buffers[kind == BindingKind::FaultBuffer];
						view = {bda_buffer->Handle(), 0, bda_buffer->Size()};
						write.pBufferInfo = &view;
						break;
					}
					case BindingKind::FlattenedSrt:
					case BindingKind::FlattenedSrtUniform:
					case BindingKind::ShaderData:
					case BindingKind::SharedMemory:
					case BindingKind::Gds: {
						const vk::DescriptorBufferInfo* view = &descriptors.gds;
						if (kind == BindingKind::FlattenedSrt) {
							view = &descriptors.flattened_srt;
						} else if (kind == BindingKind::FlattenedSrtUniform) {
							view = &descriptors.flattened_srt_uniform;
						} else if (kind == BindingKind::ShaderData) {
							view = &descriptors.shader_data_buffer;
						} else if (kind == BindingKind::SharedMemory) {
							view = &descriptors.shared_memory;
						}
						EXIT_IF(view->buffer == nullptr);
						write.pBufferInfo = view;
						break;
					}
					case BindingKind::Samplers:
						for (const auto sampler: descriptors.samplers) {
							m_descriptor_images[image_cursor++] = {sampler, nullptr, vk::ImageLayout::eUndefined};
						}
						break;
					case BindingKind::Count: EXIT("invalid descriptor binding kind");
				}
			}
			if (image_cursor != image_start) {
				write.pImageInfo = m_descriptor_images.data() + image_start;
			}
			m_descriptor_writes.push_back(write);
		}
		for (uint32_t i = 0; i < program.info.images.size(); ++i) {
			const auto& resource = program.info.images[i];
			const auto& texture = descriptors.images[i];
			if (resource.heap) continue;
			const auto kind = *ShaderRecompiler::IR::DescriptorBindingForImage(resource);
			const auto start = image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] +
			                   resource.descriptor_index;
			if (resource.mip_count == 1u && texture.image_id && texture.mip_views.empty())
			    [[likely]] {
				EXIT_IF(texture.image_view == nullptr ||
				        texture.layout == vk::ImageLayout::eUndefined);
				m_descriptor_images[start] = {nullptr, texture.image_view, texture.layout};
			} else {
				for (uint32_t mip = 0; mip < resource.mip_count; ++mip) {
					m_descriptor_images[start + mip] = MakeImageInfo(texture, mip);
				}
			}
		}

		if (program.bindings.UsesPushData()) {
			std::ranges::copy(prepared->shader_data,
			                  push_data.dwords.begin() + program.bindings.push_data_start_dword);
			has_push_data = true;
		}
	}

	flush_barriers();

	if (has_push_data) {
		vk_buffer.pushConstants(pipeline.pipeline_layout, pipeline.push_stages, 0,
		                        sizeof(push_data), push_data.dwords.data());
	}

	if (DescriptorStatsEnabled()) {
		auto&          stats = GetDescriptorStats();
		const uint64_t calls = stats.commit_calls.fetch_add(1, std::memory_order_relaxed) + 1;
		if (m_descriptor_writes.empty()) {
			stats.commit_empty.fetch_add(1, std::memory_order_relaxed);
		}
		if ((calls & 4095u) == 0u) {
			DumpDescriptorStats();
		}
	}

	if (!m_descriptor_writes.empty()) {
		if (pipeline.uses_push_descriptors) {
			if (DescriptorStatsEnabled()) {
				GetDescriptorStats().draws_push.fetch_add(1, std::memory_order_relaxed);
			}
			vk_buffer.pushDescriptorSetKHR(pipeline_bind_point, pipeline.pipeline_layout, 0,
			                               static_cast<uint32_t>(m_descriptor_writes.size()),
			                               m_descriptor_writes.data());
		} else {
			if (DescriptorStatsEnabled()) {
				auto& stats = GetDescriptorStats();
				stats.draws_fallback.fetch_add(1, std::memory_order_relaxed);
				stats.update_descriptor_writes.fetch_add(m_descriptor_writes.size(),
				                                         std::memory_order_relaxed);
			}
			const auto set = m_context.GetDescriptorHeap().Commit(pipeline.descriptor_set_layout);
			for (auto& write: m_descriptor_writes) {
				write.dstSet = set;
			}
			CommandRecorder::WriteAndBindSet(m_context.GetGraphics().device, vk_buffer, pipeline_bind_point,
			                                 pipeline.pipeline_layout, set, m_descriptor_writes);
		}
	}
}

} // namespace Libs::Graphics
