#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include "common/assert.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shaderBindings.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>
#define XXH_INLINE_ALL
#include <xxhash.h>

namespace Libs::Graphics::ShaderRecompiler::IR {

FullRowStats* FullRows(uint64_t shader) {
	const auto found = std::ranges::find(g_full_row_shaders, shader);
	return found != g_full_row_shaders.end() ? &g_full_rows[found - g_full_row_shaders.begin()] : nullptr;
}

void NoteFullRowFault(uint64_t page, uint64_t size) {
	for (auto& stats: g_full_rows) {
		for (const auto& range: stats.ranges) {
			if (range.begin.load(std::memory_order_relaxed) < page + size &&
			    page < range.end.load(std::memory_order_relaxed)) [[unlikely]] {
				stats.faults.fetch_add(1, std::memory_order_relaxed);
				break;
			}
		}
	}
}

uint64_t BufferBindingSize(const BufferResource& resource, const ShaderBufferResource& descriptor) {
	const auto size = descriptor.GetSize();
	// OOB_SELECT=2 tests only NumRecords != 0. A zero-stride vector access still spans its payload.
	if (!resource.scalar && size != 0u && descriptor.Stride() == 0u && descriptor.OutOfBounds() == 2u)
		return std::max(size, uint64_t {resource.max_byte_extent});
	return size;
}

bool FirstBadDescriptor(uint64_t shader_hash, uint64_t place, std::string_view reason, int line) {
	static std::mutex mutex;
	static std::map<std::pair<std::string_view, int>, std::set<std::pair<uint64_t, uint64_t>>> seen;
	constexpr size_t       MaxReports = 16;
	const std::scoped_lock lock {mutex};
	auto&                  places = seen[{reason, line}];
	return places.size() < MaxReports && places.emplace(shader_hash, place).second;
}

namespace {

constexpr uint64_t AddressMask            = 0x0000ffffffffffffull;

// Set while every key of a table is offered; where that fails, the selectors are read.
thread_local bool        t_offers_all_keys = false;
thread_local std::string t_offer_failure; // Why it failed last.
thread_local auto        t_refusal = FullRowStats::Other;

bool SpecializationFail(std::string_view message) {
	if (t_offers_all_keys) {
		t_offer_failure = message;
		return false;
	}
	if (t_srt_readbacks.missing != nullptr) return false; // A probe's zeros may make no sense.
	std::fprintf(stderr, "shader resource specialization failed: %.*s\n",
	             static_cast<int>(message.size()), message.data());
	return false;
}

// A probe can take a size from words that are not valid yet; it must not allocate for them.
bool ProbeTooLarge(uint64_t words) {
	return t_srt_readbacks.missing != nullptr && words > (uint64_t {1} << 20u);
}

Decoder::ImageDimension DescriptorDimension(const DescriptorValue&  descriptor,
                                            Decoder::ImageDimension requested) {
	const bool is_array = requested == Decoder::ImageDimension::Dim1DArray ||
	                      requested == Decoder::ImageDimension::Dim2DArray ||
	                      requested == Decoder::ImageDimension::Dim2DMsaaArray;
	switch (static_cast<Prospero::ImageType>((descriptor.dwords[3] >> 28u) & 0xfu)) {
		case Prospero::ImageType::kColor1D: return Decoder::ImageDimension::Dim1D;
		case Prospero::ImageType::kColor1DArray:
			if (is_array) {
				return Decoder::ImageDimension::Dim1DArray;
			}
			return Decoder::ImageDimension::Dim1D;
		case Prospero::ImageType::kColor3D: return Decoder::ImageDimension::Dim3D;
		case Prospero::ImageType::kCube: return Decoder::ImageDimension::Dim2DArray;
		case Prospero::ImageType::kColor2DArray:
			if (is_array) {
				return Decoder::ImageDimension::Dim2DArray;
			}
			return Decoder::ImageDimension::Dim2D;
		case Prospero::ImageType::kColor2DMsaaArray:
			if (is_array) {
				return Decoder::ImageDimension::Dim2DMsaaArray;
			}
			return Decoder::ImageDimension::Dim2DMsaa;
		case Prospero::ImageType::kColor2D: return Decoder::ImageDimension::Dim2D;
		case Prospero::ImageType::kColor2DMsaa: return Decoder::ImageDimension::Dim2DMsaa;
		default: return Decoder::ImageDimension::Unknown;
	}
}

bool NullImageDescriptor(const DescriptorValue& descriptor) {
	return descriptor.dwords[0] == 0 && (descriptor.dwords[1] & 0xffu) == 0;
}

bool NullBufferDescriptor(Value value) {
	const auto* handle = value.Resolve().TryInstruction();
	if (handle == nullptr || handle->GetOpcode() != ValueOpcode::GetBufferResource ||
	    handle->NumArgs() != 4u) return false;
	for (size_t index = 0; index < 4u; ++index)
		if (handle->Arg(index).Resolve() != Value(0u)) return false;
	return true;
}

bool ValidImageDescriptor(const DescriptorValue& descriptor, bool r128 = false) {
	const auto& words = descriptor.dwords;
	// Reject texture descriptors with nonzero reserved bits.
	if ((words[1] & 0x20000000u) != 0u || (words[2] & 0x70003000u) != 0u ||
	    (!r128 && ((words[4] & 0xe000e000u) != 0u || (words[5] & 0xf9000000u) != 0u ||
	               (words[6] & 0x00007b00u) != 0u))) {
		return false;
	}
	const auto type   = static_cast<Prospero::ImageType>((descriptor.dwords[3] >> 28u) & 0xfu);
	const auto format = static_cast<Prospero::BufferFormat>((descriptor.dwords[1] >> 20u) & 0x1ffu);
	if (type < Prospero::ImageType::kColor1D || format == Prospero::BufferFormat::kInvalid ||
	    format > Prospero::BufferFormat::kBc7Srgb) {
		return false;
	}
	if (r128 && type != Prospero::ImageType::kColor1D && type != Prospero::ImageType::kColor2D &&
	    type != Prospero::ImageType::kColor2DMsaa) {
		return false;
	}
	if (!IsValidImageSwizzle(words[3] & 0xfffu)) return false;
	const bool array = type == Prospero::ImageType::kColor1DArray ||
	                   type == Prospero::ImageType::kColor2DArray ||
	                   type == Prospero::ImageType::kColor2DMsaaArray ||
	                   type == Prospero::ImageType::kCube;
	if (array && ((words[4] >> 16u) & 0x1fffu) > (words[4] & 0x1fffu)) {
		return false;
	}
	const auto base_level = (words[3] >> 12u) & 0xfu;
	const auto last_level = (words[3] >> 16u) & 0xfu;
	if (type == Prospero::ImageType::kColor2DMsaa ||
	    type == Prospero::ImageType::kColor2DMsaaArray) {
		const auto max_mip    = (descriptor.dwords[5] >> 4u) & 0xfu;
		return base_level == 0 && last_level >= 1 && last_level <= 3 &&
		       (r128 || max_mip == last_level);
	}
	return base_level <= last_level;
}

// Whether no instruction of the image can use the format, which BuildResourceSpecialization would
// reject. Some formats can be used, but not from a table.
bool UnusableImageFormat(const ImageResource& image, const DescriptorValue& descriptor, bool table) {
	const auto format =
	    static_cast<Prospero::BufferFormat>((descriptor.dwords[1] >> 20u) & 0x1ffu);
	const auto numeric_class =
	    Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	if (Prospero::IsFmaskTextureFormat(format)) return table;
	if (image.atomic) {
		return !IsSupportedAtomicImageFormat(format, image.atomic64) &&
		       !DropsAtomicUpdates(image, format);
	}
	if (image.resource_class == ImageResourceClass::Storage) {
		return RawSignedStorageFormat(image, format) == Prospero::BufferFormat::kInvalid &&
		       (numeric_class == Prospero::TextureNumericClass::Sint ||
		        numeric_class == Prospero::TextureNumericClass::Unsupported);
	}
	return numeric_class == Prospero::TextureNumericClass::Unsupported ||
	       (table && format == Prospero::BufferFormat::k11_11_10UNorm) ||
	       (image.depth_compare && numeric_class != Prospero::TextureNumericClass::Float);
}

// What a shader loads but does not use may be anything, so its words are not worth ending the game.
// A probe, as on other threads, keeps them and fails later, which leaves the stage to the GPU thread.
bool CanReplace(const ResourcePlan& program, std::string_view kind, uint32_t index,
                const DescriptorValue& descriptor, std::string_view reason) {
	if (t_srt_readbacks.missing != nullptr) return false;
	if (FirstBadDescriptor(program.shader_hash, index, reason)) {
		const auto message = fmt::format(
		    "GPU: shader 0x{:016x} (stage {}) has a {} that is not supported, {}: {}={} descriptor={:08x}, "
		    "read directly\n",
		    program.shader_hash, static_cast<uint32_t>(program.stage), kind, reason, kind, index,
		    fmt::join(descriptor.dwords, ","));
		std::fputs(message.c_str(), stderr);
	}
	return true;
}

void ReplaceBadTexture(const ResourcePlan& program, uint32_t index, DescriptorValue& descriptor,
                       std::string_view reason) {
	if (CanReplace(program, "texture", index, descriptor, reason)) descriptor.dwords.fill(0u);
}

constexpr std::string_view UnusableFormat = "bound as null for its format";

uint32_t DescriptorImageSwizzle(const DescriptorValue& descriptor) {
	return descriptor.dwords[3] & 0xfffu;
}

// Reads the format's channels in order, a missing Y or Z as 0 and a missing W as 1.
uint32_t FormatFillSwizzle(Prospero::BufferFormat format) {
	switch (Format::GetFormatInfo(format).component_count) {
		case 1: return DstSel(4, 0, 0, 1);
		case 2: return DstSel(4, 5, 0, 1);
		case 3: return DstSel(4, 5, 6, 1);
		default: return ShaderImageIdentitySwizzle;
	}
}

Prospero::BufferFormat ImageConversionFormat(Prospero::BufferFormat format) {
	return Prospero::RemapTextureFormat(format) != format ? format
	                                                      : Prospero::BufferFormat::kInvalid;
}

// Whether bilinear filtering of the packed texels, which the shader does, gives what the guest samples.
bool CanSamplePackedUnorm(const ResourcePlan& program, const ResourceSnapshot& snapshot,
                          uint32_t image_index) {
	ShaderTextureResource texture;
	std::copy_n(snapshot.images[image_index].dwords.begin(), std::size(texture.fields),
	            texture.fields);
	if (texture.Type() != Prospero::ImageType::kColor2D ||
	    texture.BaseLevel() != texture.LastLevel() || texture.MinLod() != 0u ||
	    texture.CornerSample()) {
		return false;
	}
	for (const auto& pair: program.info.sampled_pairs) {
		if (pair.image != image_index) continue;
		if (pair.sampler >= snapshot.samplers.size() ||
		    program.descriptor_sources[program.info.samplers[pair.sampler].source].indirect_descriptor) {
			return false;
		}
		ShaderSamplerResource sampler;
		std::copy_n(snapshot.samplers[pair.sampler].dwords.begin(), std::size(sampler.fields),
		            sampler.fields);
		const auto linear = static_cast<uint32_t>(Prospero::SamplerFilter::kBilinear);
		const auto clamp = static_cast<uint32_t>(Prospero::SamplerClampMode::kClampLastTexel);
		if (sampler.XyMagFilter() != linear || sampler.XyMinFilter() != linear ||
		    sampler.ClampX() != clamp || sampler.ClampY() != clamp ||
		    sampler.ForceUnormCoords() || sampler.MaxAnisoRatio() != 0u ||
		    sampler.FilterMode() != 0u || sampler.MinLod() != 0u || sampler.ForceSrgb() ||
		    sampler.TruncCoord() || (sampler.fields[0] & (1u << 19u)) != 0u) { // MC_COORD_TRUNC
			return false;
		}
	}
	return true;
}

enum class SamplerClass : uint8_t { Float, Integer };

SamplerClass ClassifySampler(const ImageResource& image) {
	return image.numeric_class == Prospero::TextureNumericClass::Uint ||
	               image.numeric_class == Prospero::TextureNumericClass::Sint
	           ? SamplerClass::Integer : SamplerClass::Float;
}

bool DescriptorIsCube(const DescriptorValue& descriptor) {
	return static_cast<Prospero::ImageType>((descriptor.dwords[3] >> 28u) & 0xfu) ==
	       Prospero::ImageType::kCube;
}

uint32_t ImageMipCount(const ImageResource& image, const DescriptorValue& descriptor) {
	if (image.mip_mode != ImageMipMode::Dynamic || NullImageDescriptor(descriptor)) {
		return 1;
	}
	const auto base = (descriptor.dwords[3] >> 12u) & 0xfu;
	const auto last = (descriptor.dwords[3] >> 16u) & 0xfu;
	return last - base + 1u;
}

bool DecodeBufferDescriptor(const DescriptorValue& descriptor, ShaderBufferResource& result) {
	if (descriptor.dword_count != std::size(result.fields)) {
		return false;
	}
	std::copy_n(descriptor.dwords.begin(), std::size(result.fields), result.fields);
	return true;
}

const DescriptorSource* Source(const ResourcePlan& program, uint32_t source) {
	if (source >= program.descriptor_sources.size()) {
		return nullptr;
	}
	return &program.descriptor_sources[source];
}

bool ReadTable(uint64_t base, uint64_t size, uint64_t offset,
               const SrtRuntime& runtime, std::span<uint32_t> words) {
	const auto count = std::min<uint64_t>(words.size(), offset < size ? (size - offset) / 4u : 0u);
	std::ranges::fill(words.subspan(count), 0u);
	if (count == 0u) {
		return true;
	}
	if (base > AddressMask || offset > AddressMask - base) {
		return false;
	}
	const auto address = base + offset;
	const auto prefix = words.first(count);
	return prefix.size_bytes() - 1u <= AddressMask - address &&
	       runtime.read_specialization_memory != nullptr &&
	       runtime.read_specialization_memory(runtime.userdata, address, prefix);
}

bool ReadScalarTable(uint64_t base, uint64_t size, uint64_t offset,
                     const SrtRuntime& runtime, std::span<uint32_t> words) {
	return ReadTable(base & AddressMask & ~uint64_t {3}, size, offset & ~uint64_t {3}, runtime, words);
}

bool BufferWriteOverlaps(const BufferResource& resource, const DescriptorValue& value,
                         std::span<const std::pair<uint64_t, uint64_t>> reads) {
	ShaderBufferResource descriptor;
	if (!DecodeBufferDescriptor(value, descriptor)) return true;
	const auto begin = descriptor.Base48();
	const auto size = BufferBindingSize(resource, descriptor);
	return begin != 0u && size != 0u && std::ranges::any_of(reads, [&](const auto& read) {
		return read.second != 0u && read.first < begin + size && begin < read.first + read.second;
	});
}

// KYTY_FULL_SELECTOR: 0 reads the GPU-written selectors of every table, 1 offers all entries where that is
// known to be right, 2 reads the selectors as well and compares what they select.
// KYTY_FULL_ROWS is the same for the shaders that select rows.
int ReadMode(const char* name) {
	const auto* value = std::getenv(name);
	return value == nullptr ? 1 : std::atoi(value);
}

int FullSelectorMode(uint64_t shader) {
	static const int mode = ReadMode("KYTY_FULL_SELECTOR");
	return FullRows(shader) != nullptr ? g_full_row_mode : mode;
}

// Two shaders of Ghost of Yotei light tiles of the picture. Bits 16 to 20 of a tile's entry select its
// material's descriptors, and other shaders have only just written the entries and their number, so
// reading them back stops the queues for the GPU's work of most of a frame. The tables lie in the shaders'
// own constants and have room for exactly the 32 keys: in 0xb3d44f44c92a0005 images at 0x10, 0x410, 0x830
// and 0xc30 and buffers at 0x1030, up to matrices at 0x1230; in 0x12c40decbd5c454c buffers at 0x30, up to
// a constant at 0x230.
bool HasFullSelectors(const ResourcePlan& program) {
	return std::ranges::find(g_full_selector_shaders, program.shader_hash) != g_full_selector_shaders.end() ||
	       FullRows(program.shader_hash) != nullptr;
}

// How many keys the entries of a table are offered for, from 0 on. None if the selectors have to tell.
std::optional<uint32_t> OfferedKeys(const ResourcePlan& program, const DescriptorSource::IndirectDescriptor& indirect) {
	constexpr uint32_t MaxKeys = 32;
	if (!t_offers_all_keys || !indirect.selector || indirect.workgroup_axis == UINT32_MAX) return {};
	const auto& selector = *indirect.selector;
	if (!selector.byte_ranges.empty() || selector.bitset || selector.rows || selector.ranks ||
	    indirect.pointer_table || !indirect.sources.empty()) return {};
	const auto highest = std::min(selector.bit_mask, selector.maximum);
	if (highest < MaxKeys) return highest + 1u;
	// The first word of a tile of the row shaders is the row of a table of 196-byte records, whose
	// descriptor tells how many there are. The shader that writes the tiles reads the same rows.
	DescriptorValue      value;
	ShaderBufferResource table;
	if (FullRows(program.shader_hash) == nullptr || highest != UINT32_MAX || selector.bit_offset != 0u ||
	    !WalkedDescriptor(program, indirect.table_source, value) || !DecodeBufferDescriptor(value, table)) return {};
	if (table.GetSize() == 0u) return 0u; // Whatever row a tile names, it reads zeros.
	if (table.Stride() != indirect.table_stride || table.NumRecords() > MaxKeys) return {};
	return table.NumRecords();
}

// Prepares an entry that no key may select: the game leaves old bytes in those it does not use, which can
// still look like a buffer. Unmapped ones bind null. One for writing where a texture lies might replace
// that with the bytes of the memory, so then the selectors have to tell.
bool OfferBuffer(DescriptorValue& value, const BufferResource& resource, const SrtRuntime& runtime) {
	ShaderBufferResource descriptor;
	if (!DecodeBufferDescriptor(value, descriptor)) return false;
	const auto address = descriptor.Base48();
	const auto size    = BufferBindingSize(resource, descriptor);
	if (address == 0u || size == 0u) return true;
	if (!runtime.can_bind_unreached(address, size, false)) {
		if (runtime.can_bind_unreached(address, 1u, false)) {
			t_refusal = FullRowStats::Unmapped;
			return SpecializationFail("an entry reaches past mapped memory");
		}
		value.dwords.fill(0u);
		return true;
	}
	if (!(resource.written || resource.atomic) || runtime.can_bind_unreached(address, size, true)) return true;
	t_refusal = FullRowStats::Texture;
	return SpecializationFail("an entry for writing lies on a texture");
}

// shortcut: keeps one range of a row, for the count of faults only. Another member for writing takes its place.
void NoteWrittenRow(FullRowStats& stats, uint32_t row, const BufferResource& resource,
                    const DescriptorValue& value) {
	ShaderBufferResource descriptor;
	if (!(resource.written || resource.atomic) || !DecodeBufferDescriptor(value, descriptor) ||
	    descriptor.Base48() == 0u) return;
	stats.written.fetch_add(1, std::memory_order_relaxed);
	auto& range = stats.ranges[row % stats.ranges.size()];
	range.begin.store(descriptor.Base48(), std::memory_order_relaxed);
	range.end.store(descriptor.Base48() + BufferBindingSize(resource, descriptor), std::memory_order_relaxed);
}

void OfferImage(DescriptorValue& value, const SrtRuntime& runtime) {
	const auto address = (uint64_t {value.dwords[1] & 0xffu} << 40u) | (uint64_t {value.dwords[0]} << 8u);
	if (address != 0u && !runtime.can_bind_unreached(address, 1u, false)) value.dwords.fill(0u);
}

bool NormalizeIndirectBuffer(DescriptorValue& value, bool indexed, const BufferResource& resource) {
	ShaderBufferResource descriptor;
	if (!DecodeBufferDescriptor(value, descriptor)) return false;
	const bool formatted_read = resource.formatted && resource.read && !resource.written;
	if (descriptor.Type() != 0u || descriptor.Format() == Prospero::BufferFormat::kInvalid ||
	    (!formatted_read && (descriptor.Base48() == 0u || descriptor.GetSize() == 0u))) {
		value.dwords.fill(0u);
		return true;
	}
	if (descriptor.SwizzleEnabled() || descriptor.AddTid() ||
	    descriptor.OutOfBounds() != (indexed ? 0u : 3u)) {
		return SpecializationFail(fmt::format(
		    "indirect buffers require exact linear index or byte bounds: "
		    "descriptor={:08x},{:08x},{:08x},{:08x} swizzle={} add_tid={} oob={} "
		    "indexed={} formatted={} read={} written={} max_extent={}",
		    value.dwords[0], value.dwords[1], value.dwords[2], value.dwords[3],
		    descriptor.SwizzleEnabled(), descriptor.AddTid(), descriptor.OutOfBounds(), indexed,
		    resource.formatted, resource.read, resource.written, resource.max_byte_extent));
	}
	if (resource.formatted) {
		const auto format = Format::GetFormatInfo(descriptor.Format());
		if (!indexed || format.type == Format::ComponentType::Unknown)
			return SpecializationFail("indirect formatted buffers require a supported indexed format");
		if (!formatted_read) {
			const bool scalar = resource.max_byte_extent == 4u &&
			    (descriptor.Format() == Prospero::BufferFormat::k32UInt ||
			     descriptor.Format() == Prospero::BufferFormat::k8SInt);
			const bool rgba16 = resource.max_byte_extent == 16u &&
			    descriptor.Format() == Prospero::BufferFormat::k16_16_16_16Float;
			// Constant channels do not address memory in a single-component store.
			const auto swizzle = descriptor.DstSelXYZW();
			const bool identity = rgba16 ? swizzle == DstSel(4, 5, 6, 7)
			                             : (swizzle & ~DstSel(0, 1, 1, 1)) == DstSel(4);
			if ((!scalar && !rgba16) || descriptor.Stride() != format.byte_size || !identity)
				return SpecializationFail("indirect formatted stores require tight identity SInt8, UInt32 or RGBA16Float records");
		}
		if (formatted_read &&
		    (descriptor.Base48() == 0u || descriptor.Stride() == 0u || descriptor.NumRecords() == 0u)) {
			// Every index is out of bounds. Preserve the format and swizzle constants.
			value.dwords[1] &= ~(0x3fffu << 16u);
			value.dwords[2] = 0u;
			return true;
		}
		const auto alignment = std::min(4u, format.byte_size);
		if (descriptor.Stride() < format.byte_size ||
		    (descriptor.Stride() & (alignment - 1u)) != 0u ||
		    (descriptor.Base48() & (alignment - 1u)) != 0u)
			return SpecializationFail("indirect formatted buffers require aligned full-format records");
	} else if ((!indexed && descriptor.Stride() != 1u) ||
	           (indexed && resource.max_byte_extent != 1u &&
	            (descriptor.Stride() < resource.max_byte_extent || (descriptor.Stride() & 3u) != 0u))) {
		return SpecializationFail("indirect buffer stores require byte addressing or aligned records covering the write");
	}
	return true;
}

bool IsBoundedDescriptorTable(const ResourcePlan& program,
                              const DescriptorSource::IndirectDescriptor& indirect) {
	const auto* table = Source(program, indirect.table_source);
	return indirect.sources.empty() && (!indirect.selector || indirect.table_scalar) &&
	       (indirect.key_count.IsEmpty() || indirect.table_maximum) && indirect.workgroup_axis == UINT32_MAX &&
	       table != nullptr && (table->dword_count == 4u || indirect.table_scalar);
}

bool CanReadIndexedSelector(const ShaderBufferResource& material, uint32_t offset) {
	if (material.Type() != 0u || material.SwizzleEnabled() || material.AddTid() ||
	    material.OutOfBounds() != 0u) return false;
	if (material.Format() == Prospero::BufferFormat::kInvalid || material.NumRecords() == 0u ||
	    offset >= material.Stride()) return true;
	return material.Base48() != 0u &&
	       ((material.Base48() | material.Stride() | offset) & 3u) == 0u &&
	       material.NumRecords() <= MaxIndirectDescriptorProbes &&
	       uint64_t {material.NumRecords() - 1u} * material.Stride() + offset + 4u <=
	           uint64_t {UINT32_MAX} + 1u;
}

bool EvaluateIndirectCount(const ResourcePlan& program, const DescriptorSource::IndirectDescriptor& indirect,
                           const SrtRuntime& runtime, uint32_t& count) {
	count = UINT32_MAX;
	if (indirect.workgroup_axis != UINT32_MAX) {
		if (runtime.workgroup_counts.size() != 3u || indirect.workgroup_axis >= 3u) return false;
		count = std::ranges::find(runtime.workgroup_counts, 0u) != runtime.workgroup_counts.end()
		    ? 0u : runtime.workgroup_counts[indirect.workgroup_axis];
		if (indirect.key_count.IsEmpty()) return true;
	}
	uint32_t bound;
	if (!WalkedValue(program, indirect.key_count, bound)) return false;
	count = indirect.signed_count && std::bit_cast<int32_t>(bound) < 0 ? 0u : std::min(count, bound);
	return true;
}

bool ResolveSelectorKeys(const ResourcePlan& program, const DescriptorSource::IndirectDescriptor& indirect,
                         const DescriptorValue& material_value, const SrtRuntime& runtime,
                         std::vector<uint32_t>& keys, std::optional<uint32_t> offered = {}) {
	const auto* selector = &*indirect.selector;
	keys.clear();
	const auto read_selector = [&](uint64_t base, uint64_t size, uint64_t offset,
	                               std::span<uint32_t> words) {
		return selector->global ? ReadTable(base, size, offset, runtime, words)
		                        : ReadScalarTable(base, size, offset, runtime, words);
	};
	const auto read_keys = [&](uint64_t base, uint64_t size, uint64_t first,
	                           uint64_t step, uint64_t count) {
		if (ProbeTooLarge(count)) return false;
		keys.resize(count);
		if (count == 0u) return true;
		if (step == 4u) {
			return read_selector(base, size, first, keys);
		}
		if (step < 4u) return false;
		for (uint64_t copied = 0; copied < count;) {
			const auto offset = first + copied * step;
			// Scalar reads align each strided offset independently.
			const auto bias = selector->global ? 0u : offset & 3u;
			const auto length = std::min(count - copied,
			    1u + (uint64_t {MaxIndirectDescriptorProbes - 1u} * 4u - bias) / step);
			keys.resize(count + (bias + (length - 1u) * step) / 4u + 1u);
			const auto batch = std::span(keys).subspan(count);
			if (!read_selector(base, size, offset, batch)) {
				keys.resize(count);
				return false;
			}
			for (uint64_t index = 0; index < length; ++index)
				keys[copied + index] = batch[(bias + index * step) / 4u];
			copied += length;
		}
		keys.resize(count);
		return true;
	};
	// Reads the key of each record whose rank is set.
	const auto read_ranks = [&](uint64_t base, uint64_t size, uint64_t first, uint64_t step,
	                            uint32_t ranks) {
		keys.reserve(std::popcount(ranks));
		for (; ranks != 0u; ranks &= ranks - 1u) {
			const auto offset = first + std::countr_zero(ranks) * step;
			uint32_t key = 0;
			if (offset > UINT32_MAX || !read_selector(base, size, offset, {&key, 1})) return false;
			keys.push_back(key);
		}
		return true;
	};
	if (offered) {
		// Those the selectors can hold, before they are limited below.
		for (uint32_t field = 0; field < *offered; ++field) keys.push_back(field << selector->bit_offset);
	} else if (selector->rows) {
		const auto& rows = *selector->rows;
		DescriptorValue count_value;
		ShaderBufferResource counts, material;
		if (!WalkedDescriptor(program, rows.source, count_value) ||
		    !DecodeBufferDescriptor(count_value, counts) ||
		    !DecodeBufferDescriptor(material_value, material) || selector->stride != 4u ||
		    selector->offset != 0u || rows.stride == 0u || (rows.stride & 3u) != 0u ||
		    counts.GetSize() / 4u > MaxIndirectDescriptorProbes) return false;
		std::vector<uint32_t> lengths(counts.GetSize() / 4u);
		if (!ReadScalarTable(counts.Base48(), counts.GetSize(), 0u, runtime, lengths)) return false;
		uint32_t total = 0;
		for (size_t row = 0; row < lengths.size(); ++row) {
			const auto length = lengths[row];
			if (length > MaxIndirectDescriptorProbes - total ||
			    (length != 0u && uint64_t {row} * rows.stride + uint64_t {length} * 4u >
			                         UINT32_MAX + 1ull)) return false;
			total += length;
		}
		keys.reserve(total);
		std::vector<uint32_t> batch;
		for (size_t row = 0; row < lengths.size();) {
			if (lengths[row] == 0u) { ++row; continue; }
			const auto first = uint64_t {row} * rows.stride / 4u;
			auto end = first + lengths[row];
			size_t next = row + 1u;
			for (; next < lengths.size(); ++next) {
				if (lengths[next] == 0u) continue;
				const auto candidate_end =
				    std::max(end, uint64_t {next} * rows.stride / 4u + lengths[next]);
				if (candidate_end - first > MaxIndirectDescriptorProbes) break;
				end = candidate_end;
			}
			// Coalesce small gaps, but interpret only selected prefixes. The specialization
			// reader captures the entire fetched span for writable-alias rejection.
			batch.resize(end - first);
			if (!ReadScalarTable(material.Base48(), material.GetSize(), first * 4u, runtime, batch))
				return false;
			for (; row < next; ++row) {
				if (lengths[row] == 0u) continue;
				const auto begin = batch.begin() + (uint64_t {row} * rows.stride / 4u - first);
				keys.insert(keys.end(), begin, begin + lengths[row]);
			}
		}
	} else if (selector->bitset) {
		ShaderBufferResource material;
		std::array<uint32_t, 8> storage {};
		const auto record_words = std::min<size_t>(selector->stride / 4u, storage.size());
		const auto masks = std::span(storage).first(record_words);
		uint32_t first = 0, count = 0;
		if (!DecodeBufferDescriptor(material_value, material) ||
		    !WalkedValue(program, indirect.selector_first, first) ||
		    !EvaluateIndirectCount(program, indirect, runtime, count) || count != masks.size() * 32u ||
		    selector->stride != masks.size_bytes() || selector->offset != 0u ||
		    material.Type() != 0u || material.Stride() != selector->stride ||
		    material.SwizzleEnabled() || material.AddTid() || material.OutOfBounds() != 0u ||
		    (material.Base48() & 3u) != 0u) return false;
		if (material.Format() != Prospero::BufferFormat::kInvalid) {
			const auto words = material.GetSize() / sizeof(uint32_t);
			// Bitmap storage can grow with resolution while its candidate domain stays at 32 keys
			// per record word. Bound scratch memory, preserving each coherent read's capture.
			for (uint64_t first_word = 0; first_word < words; first_word += keys.size()) {
				keys.resize(std::min<uint64_t>(words - first_word, MaxIndirectDescriptorProbes));
				if (!ReadScalarTable(material.Base48(), material.GetSize(), first_word * 4u,
				                     runtime, keys)) return false;
				for (size_t word = 0; word < keys.size(); ++word) masks[word % masks.size()] |= keys[word];
				if (std::ranges::all_of(masks, [](uint32_t mask) { return mask == UINT32_MAX; })) break;
			}
			keys.clear();
			for (uint32_t word = 0; word < masks.size(); ++word) {
				auto mask = masks[word];
				while (mask != 0u) {
					const auto rank = word * 32u + std::countr_zero(mask);
					keys.push_back(first + count - 1u - rank);
					mask &= mask - 1u;
				}
			}
		}
	} else if (!selector->byte_ranges.empty()) {
		if (material_value.dword_count != 2u) return false;
		const auto base = (uint64_t {material_value.dwords[1]} << 32u) | material_value.dwords[0];
		std::array<bool, 256> selected {};
		for (const auto [offset, size]: selector->byte_ranges) {
			if (size > MaxIndirectDescriptorProbes || ((offset | size) & 3u) != 0u) return false;
			keys.resize(size / 4u);
			if (!ReadScalarTable(base, UINT64_MAX, offset, runtime, keys)) return false;
			for (const auto word: keys)
				for (uint32_t shift = 0; shift < 32u; shift += 8u)
					selected[(word >> shift) & 255u] = true;
		}
		keys.clear();
		for (uint32_t key = 0; key < selected.size(); ++key)
			if (selected[key]) keys.push_back(key);
	} else if (!indirect.selector_first.IsEmpty()) {
		ShaderBufferResource material;
		uint64_t             base = 0, size = UINT64_MAX;
		uint32_t             first = 0, count = 0;
		if (material_value.dword_count == 2u) {
			if (selector->stride == 0u) return false;
			base = (uint64_t {material_value.dwords[1]} << 32u) | material_value.dwords[0];
		} else {
			if (!DecodeBufferDescriptor(material_value, material)) return false;
			base = material.Base48();
			size = material.GetSize();
		}
		if (!WalkedValue(program, indirect.selector_first, first) ||
		    !EvaluateIndirectCount(program, indirect, runtime, count) || count > MaxIndirectDescriptorProbes)
			return false;
		// SMEM uses its instruction's byte stride; V# stride only supplies its bounds.
		const auto step = selector->stride != 0u ? selector->stride : material.Stride();
		if (selector->stride == 0u &&
		    (material.Type() != 0u || material.SwizzleEnabled() || material.AddTid() ||
		     material.OutOfBounds() != 0u || uint64_t {selector->offset} + 4u > step ||
		     uint64_t {first} + count > material.NumRecords())) return false;
		const auto last = count != 0u ? uint64_t {first} + count - 1u : 0u;
		if (last > UINT32_MAX) return false;
		// Out-of-bounds scalar reads return zero.
		const auto end = count != 0u ? last * step + selector->offset + 4u : 0u;
		if (end > uint64_t {UINT32_MAX} + 1u) return false;
		const auto start = uint64_t {first} * step + selector->offset;
		if (selector->ranks) {
			// A scan selects the ranks some word of its mask's address class sets.
			const auto& mask = *selector->ranks;
			DescriptorValue mask_value;
			ShaderBufferResource masks;
			if (count > 32u || !WalkedDescriptor(program, mask.source, mask_value) ||
			    !DecodeBufferDescriptor(mask_value, masks)) return false;
			// Each chunk holds whole strides of the power-of-two class, or one of its words.
			const auto words = mask.stride / 4u;
			const auto chunk =
			    words <= MaxIndirectDescriptorProbes ? MaxIndirectDescriptorProbes : 1u;
			uint32_t ranks = 0;
			for (auto at = uint64_t {mask.offset}; at + 4u <= masks.GetSize();
			     at += uint64_t {std::max(chunk, words)} * 4u) {
				keys.resize(std::min<uint64_t>((masks.GetSize() - at) / 4u, chunk));
				if (!ReadScalarTable(masks.Base48(), masks.GetSize(), at, runtime, keys))
					return false;
				for (size_t word = 0; word < keys.size(); word += words) ranks |= keys[word];
			}
			keys.clear();
			if (count < 32u) ranks &= (1u << count) - 1u;
			if (!read_ranks(base, size, start, step, ranks)) return false;
		} else if (!read_keys(base, size, start, step, count)) {
			return false;
		}
	} else if (!indirect.selector_mask.IsEmpty()) {
		uint32_t mask = 0;
		uint32_t count = 0;
		if (material_value.dword_count != 2u ||
		    !WalkedValue(program, indirect.selector_mask, mask) ||
		    !EvaluateIndirectCount(program, indirect, runtime, count) || count == 0u || count > 32u) {
			return false;
		}
		if (count < 32u) mask &= (1u << count) - 1u;
		const auto material_base =
		    (static_cast<uint64_t>(material_value.dwords[1]) << 32u) | material_value.dwords[0];
		if (!read_ranks(material_base, UINT64_MAX, selector->offset, selector->stride, mask))
			return false;
	} else if (selector->stride == 0u) {
		ShaderBufferResource material;
		if (!DecodeBufferDescriptor(material_value, material) ||
		    !CanReadIndexedSelector(material, selector->offset)) return false;
		const auto records = material.NumRecords();
		if (material.Format() != Prospero::BufferFormat::kInvalid && records > selector->first_record &&
		    selector->offset < material.Stride() &&
		    !read_keys(material.Base48(), material.GetSize(),
		               uint64_t {selector->first_record} * material.Stride() + selector->offset,
		               uint64_t {selector->record_step} * material.Stride(),
		               (records - selector->first_record - 1u) / selector->record_step + 1u)) return false;
		keys.push_back(0u); // Every out-of-bounds indexed load returns zero.
	} else {
		ShaderBufferResource material;
		if (!DecodeBufferDescriptor(material_value, material) || selector->stride < 4u ||
		    !std::has_single_bit(selector->stride) || (selector->offset & 3u) != 0u)
			return false;
		// Empty selector bounds denote the complete U32 congruence class. SMEM
		// adds its aligned immediate after the dynamic offset, without U32 wrap.
		const auto domain_count = (uint64_t {1} << 32u) / selector->stride;
		const auto available = material.GetSize() > selector->offset
		    ? material.GetSize() - selector->offset : 0u;
		const auto count = std::min(domain_count,
		    available < 4u ? 0u : (available - 4u) / selector->stride + 1u);
		if (count > MaxIndirectDescriptorProbes ||
		    !read_keys(material.Base48(), material.GetSize(), selector->offset, selector->stride, count)) return false;
		if (count < domain_count) keys.push_back(0u); // An out-of-bounds scalar read returns zero.
	}
	if (selector->byte_ranges.empty()) {
		for (auto& key: keys) {
			auto field = (key >> selector->bit_offset) & selector->bit_mask;
			if (field > selector->zero_above) field = 0u;
			key = std::min(field, selector->maximum);
		}
		if (selector->excluded) std::erase(keys, *selector->excluded);
		std::ranges::sort(keys);
		keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
	}
	return true;
}

// Finds an equal descriptor among those from `begin` on. A table can hold thousands of different
// ones, too many to compare each with all.
class DescriptorIndex {
public:
	DescriptorIndex(const std::vector<DescriptorValue>& descriptors, size_t begin)
	    : m_descriptors(descriptors), m_begin(begin) {}

	// Its position from `begin` on, or the number of descriptors there, to which the caller then
	// appends it.
	uint32_t Find(const DescriptorValue& value) {
		constexpr uint32_t Few = 16;
		const auto count = static_cast<uint32_t>(m_descriptors.size() - m_begin);
		if (count < Few) {
			return static_cast<uint32_t>(
			    std::find(m_descriptors.begin() + m_begin, m_descriptors.end(), value) -
			    m_descriptors.begin() - m_begin);
		}
		if (size_t {count} * 2u >= m_slots.size()) {
			m_slots.assign(std::bit_ceil(size_t {count} * 4u), UINT32_MAX);
			m_known = 0;
		}
		for (; m_known < count; ++m_known) Slot(m_descriptors[m_begin + m_known]) = m_known;
		const auto found = Slot(value);
		return found != UINT32_MAX ? found : count;
	}

private:
	uint32_t& Slot(const DescriptorValue& value) {
		uint64_t hash = value.dword_count;
		for (const auto word: value.dwords) hash = (hash ^ word) * 0x9e3779b97f4a7c15ull;
		auto slot = (hash ^ (hash >> 32u)) & (m_slots.size() - 1u);
		while (m_slots[slot] != UINT32_MAX && m_descriptors[m_begin + m_slots[slot]] != value)
			slot = (slot + 1u) & (m_slots.size() - 1u);
		return m_slots[slot];
	}

	const std::vector<DescriptorValue>& m_descriptors;
	const size_t                        m_begin;
	std::vector<uint32_t>               m_slots; // Positions; a power of two, at most half full.
	uint32_t                            m_known = 0;
};

template <typename Specialization, typename Normalize>
bool MaterializeIndirectDescriptor(const ResourcePlan&                         program,
                                   uint32_t source_index,
                                   uint32_t resource_index, uint32_t dword_count, uint32_t read_dwords,
                                   const SrtRuntime& runtime, ResourceSnapshot& snapshot,
                                   std::vector<DescriptorValue>& descriptors,
                                   std::vector<Specialization>&  specializations,
                                   Normalize&& normalize, bool* validate_buffer_keys = nullptr) {
	const auto& indirect = *program.descriptor_sources[source_index].indirect_descriptor;
	const auto  descriptor_bytes = read_dwords * sizeof(uint32_t);
	const auto& sources = indirect.sources;
	const auto* selector = indirect.selector ? &*indirect.selector : nullptr;
	const bool byte_keys = IsBoundedDescriptorTable(program, indirect);
	const bool buffer_selector = validate_buffer_keys != nullptr && byte_keys && selector != nullptr;
	const bool absolute_offsets = byte_keys && !buffer_selector;
	const auto offered    = OfferedKeys(program, indirect);
	const bool offers_all = offered.has_value();
	auto*      full_rows  = offers_all ? FullRows(program.shader_hash) : nullptr;
	// A tile may name a row past the table. The shader then takes the root, or without children always
	// does, so that stays null. There is no null sampler.
	const bool null_root =
	    full_rows != nullptr && !std::is_same_v<Specialization, ResourceSpecialization::Sampler>;
	auto* selector_keys = selector != nullptr
	    ? &PlanScratch(program).selector_keys[program.selector_groups[source_index]] : nullptr;
	auto& keys = selector_keys != nullptr ? selector_keys->values : PlanScratch(program).material_keys;
	auto& byte_offsets = PlanScratch(program).material_keys;
	const auto children_begin = descriptors.size();
	const auto root_resource = specializations[resource_index];
	DescriptorIndex children {descriptors, children_begin};
	const auto intern_candidate = [&](const DescriptorValue& candidate) {
		if (candidate == descriptors[resource_index]) return 0u;
		const auto ordinal = children.Find(candidate) + 1u;
		if (ordinal > descriptors.size() - children_begin) {
			descriptors.push_back(candidate);
			auto child = root_resource;
			child.indirect_root = resource_index;
			specializations.push_back(child);
		}
		return ordinal;
	};
	uint64_t table_base = 0;
	uint64_t table_size = UINT64_MAX; // Scalar addresses have no buffer descriptor bounds.
	DescriptorValue table_value;
	ShaderBufferResource table;
	const auto failed = [&](std::string_view reason, std::string_view details = {}) {
		const auto* pointer = indirect.pointer_table ? &*indirect.pointer_table : nullptr;
		return SpecializationFail(fmt::format(
		    "indirect {} resource={} source={} table_source={} words={:08x},{:08x},{:08x},{:08x} "
		    "base={:#x} size={} type={} runtime_stride={} records={} swizzle={} addtid={} oob={} "
		    "maximum={} offset={} immediate={} record_bytes={} child_count={} child_stride={} "
		    "child_offset={} indexed_pointer={} candidates={} {}",
		    reason, resource_index, source_index, indirect.table_source,
		    table_value.dwords[0], table_value.dwords[1], table_value.dwords[2], table_value.dwords[3],
		    table_base, table_size, table.Type(), table.Stride(), table.NumRecords(),
		    table.SwizzleEnabled(), table.AddTid(), table.OutOfBounds(),
		    indirect.table_maximum ? fmt::format("{}", *indirect.table_maximum) : "none",
		    indirect.table_offset, indirect.table_immediate, indirect.table_record_bytes,
		    pointer != nullptr ? pointer->count : 1u, pointer != nullptr ? pointer->stride : 0u,
		    pointer != nullptr ? pointer->offset : 0u, pointer != nullptr && pointer->indexed,
		    descriptors.size(), details));
	};
	const auto read_failed = [&](std::string_view reason, uint32_t row, uint32_t child,
	                             uint64_t base, uint64_t offset, size_t bytes) {
		return failed(reason, fmt::format("row={} child={} read_base={:#x} read_offset={:#x} "
		                                 "read_address={:#x} requested_bytes={}", row, child, base, offset,
		    (base & AddressMask & ~uint64_t {3}) + (offset & ~uint64_t {3}), bytes));
	};
	const auto normalization_failed = [&](uint64_t offset, uint32_t key, uint64_t step,
	                                      std::string_view key_kind) {
		return failed("candidate", fmt::format("candidate_offset={:#x} {}={} stride={} step={}",
		    offset & ~uint64_t {3}, key_kind, key, indirect.table_stride, step));
	};
	if (sources.empty()) {
		if (selector == nullptr) keys.clear();
		DescriptorValue material_value;
		if ((selector != nullptr && (byte_keys || !selector_keys->resolved) &&
		     !WalkedDescriptor(program, selector->source, material_value)) ||
		    !WalkedDescriptor(program, indirect.table_source, table_value)) {
			return false;
		}
		if (table_value.dword_count == 2u) {
			table_base = (static_cast<uint64_t>(table_value.dwords[1]) << 32u) | table_value.dwords[0];
			// A bounded address table's heap spans the slots of keys 0 through its maximum.
			if (byte_keys) {
				table_base += uint64_t {indirect.table_offset} + (indirect.table_immediate & ~3u);
				table_size = (uint64_t {*indirect.table_maximum} + 1u) * indirect.table_stride;
			}
		} else if (DecodeBufferDescriptor(table_value, table)) {
			table_base = table.Base48();
			table_size = table.GetSize();
		} else {
			return false;
		}
		if (byte_keys && table_size > UINT32_MAX) return failed("table geometry");
		bool use_selector = selector != nullptr;
		if (absolute_offsets && selector != nullptr) {
			ShaderBufferResource material;
			if (!DecodeBufferDescriptor(material_value, material)) return false;
			use_selector = CanReadIndexedSelector(material, selector->offset);
			if (use_selector && material.Format() != Prospero::BufferFormat::kInvalid &&
			    material.NumRecords() != 0u && selector->offset < material.Stride()) {
				const auto begin = material.Base48() + selector->offset;
				const std::array reads {std::pair {begin, uint64_t {material.NumRecords() - 1u} * material.Stride() + 4u}};
				for (uint32_t i = 0; i < program.info.buffers.size(); ++i) {
					const auto& buffer = program.info.buffers[i];
					if (!buffer.written) continue;
					if (program.descriptor_sources[buffer.source].indirect_descriptor ||
					    BufferWriteOverlaps(buffer, snapshot.buffers[i], reads)) {
						use_selector = false;
						break;
					}
				}
			}
		}
		const auto* pointer = indirect.pointer_table ? &*indirect.pointer_table : nullptr;
		const bool indexed_pointer = pointer != nullptr && pointer->indexed;
		const auto child_count = pointer != nullptr ? pointer->count : 1u;
		const bool affine = indirect.table_stride != 0u || indexed_pointer;
		const bool image_heap = dword_count == 8u && pointer == nullptr;
		uint64_t step = 0u, first = 0u, count = 0u;
		if (byte_keys && (!use_selector || buffer_selector)) {
			if (!indirect.table_scalar && table.Format() == Prospero::BufferFormat::kInvalid) {
				descriptors[resource_index] = {.dword_count = dword_count};
				return true;
			}
			if (indirect.table_record_bytes != 0u &&
			     (table.Type() != 0u || table.SwizzleEnabled() || table.AddTid() ||
			      table.OutOfBounds() != 0u || (table_base & 3u) != 0u ||
			      (table.Stride() & 3u) != 0u || table.Stride() < indirect.table_record_bytes))
				return failed("table geometry");
			uint64_t domain = indirect.table_maximum ? uint64_t {*indirect.table_maximum} + 1u
			                                       : uint64_t {1} << 32u;
			if (!indirect.key_count.IsEmpty()) {
				uint32_t key_count = 0u;
				if (!EvaluateIndirectCount(program, indirect, runtime, key_count)) return false;
				domain = std::min(domain, uint64_t {key_count});
			}
			if (indexed_pointer &&
			    (!indirect.table_maximum || table.Type() != 0u || table.SwizzleEnabled() || table.AddTid() ||
			     table.OutOfBounds() != 0u || (table_base & 3u) != 0u || (table.Stride() & 3u) != 0u ||
			     uint64_t {indirect.table_immediate} + 8u > table.Stride() ||
			     domain > table.NumRecords()))
				return failed("indexed pointer geometry", fmt::format("rows={}", domain));
			step = indexed_pointer ? table.Stride()
			    : indirect.table_maximum ? indirect.table_stride
			    : affine ? std::max(uint64_t {1} << std::countr_zero(indirect.table_stride), uint64_t {4})
			             : 4u;
			if (table_value.dword_count != 2u)
				first = ((indirect.table_maximum ? indirect.table_offset : indirect.table_offset % step) &
				         ~uint64_t {3}) + (indirect.table_immediate & ~3u);
			if (!indirect.table_maximum) domain /= step;
			count = table_size >= first + 4u
			    ? std::min((table_size - first - 4u) / step + 1u, domain)
			    : 0u;
			const bool too_many = count * child_count > MaxIndirectDescriptorProbes;
			// Keep a bounded buffer's complete GPU-selectable table whenever it fits.
			use_selector = buffer_selector && too_many;
			if (use_selector) *validate_buffer_keys = true;
			else if (child_count == 0u || (!image_heap && too_many))
				return failed("candidate count", fmt::format("rows={} limit={}", count, MaxIndirectDescriptorProbes));
		}
		if (byte_keys && !use_selector) {
			descriptors[resource_index] = {.dword_count = dword_count};
			if constexpr (std::is_same_v<Specialization, ResourceSpecialization::Image>) {
				const auto& image = program.info.images[resource_index];
				// A resident heap maps slot words instead of materializing its entries.
				ImageHeapView view;
				if (image_heap && runtime.image_heap != nullptr &&
				    image.resource_class == ImageResourceClass::Sampled &&
				    image.mip_mode != ImageMipMode::Dynamic &&
				    runtime.image_heap->Acquire({table_base, table_size, step, first, count, &image},
				                                view)) {
					snapshot.specialization_reads.emplace_back(table_base, table_size);
					if (view.kinds.empty()) return true;
					auto root = root_resource;
					root.indirect_root = resource_index;
					root.indirect_mapping_offset = static_cast<uint32_t>(snapshot.flattened_srt.size());
					root.heap = true;
					specializations[resource_index] = root;
					snapshot.flattened_srt.insert(snapshot.flattened_srt.end(),
					    {view.slot_count, static_cast<uint32_t>(view.slots), static_cast<uint32_t>(view.slots >> 32u)});
					for (const auto& kind: view.kinds) {
						descriptors.push_back(kind);
						specializations.push_back(root);
					}
					return true;
				}
			}
			// Affine SMEM offsets wrap in U32 before adding the aligned immediate.
			// Image heaps retain one bulk snapshot and their absolute byte-offset mapping.
			auto& heap_words = PlanScratch(program).material_keys;
			if (image_heap) {
				if (ProbeTooLarge(table_size / 4u)) return false;
				heap_words.resize(table_size / 4u);
				if (!ReadScalarTable(table_base, table_size, 0u, runtime, heap_words))
					return read_failed("image heap read", 0u, 0u, table_base, 0u, heap_words.size() * sizeof(uint32_t));
			}
			const auto mapping_offset = snapshot.flattened_srt.size();
			snapshot.flattened_srt.resize(mapping_offset + 2u, 0u);
			for (uint32_t word = 0; word < count; ++word) {
				const auto table_offset = affine ? first + word * step : uint64_t {word} * 4u;
				uint64_t pointer_base = 0u;
				if (pointer != nullptr) {
					std::array<uint32_t, 2> address {};
					if (!ReadScalarTable(table_base, table_size, table_offset, runtime, address))
						return read_failed("parent pointer read", word, 0u, table_base, table_offset, sizeof(address));
					pointer_base = (uint64_t {address[1]} << 32u) | address[0];
				}
				for (uint32_t child = 0; child < child_count; ++child) {
					DescriptorValue candidate {.dword_count = dword_count};
					if (pointer != nullptr) {
						if (!ReadScalarTable(pointer_base, UINT64_MAX,
						        uint64_t {child} * pointer->stride + pointer->offset, runtime,
						        std::span(candidate.dwords).first(read_dwords)))
							return read_failed("child descriptor read", word, child, pointer_base,
							    uint64_t {child} * pointer->stride + pointer->offset, descriptor_bytes);
					} else if (!image_heap) {
						if (!ReadScalarTable(table_base, table_size, table_offset, runtime,
						                     std::span(candidate.dwords).first(read_dwords))) return false;
					} else {
						const auto table_word = table_offset / 4u;
						std::copy_n(heap_words.begin() + table_word,
						            std::min<size_t>(read_dwords, heap_words.size() - table_word),
						            candidate.dwords.begin());
					}
					if (!normalize(candidate))
						return normalization_failed(table_offset, word, step,
						                            indirect.table_maximum ? "key" : "probe");
					const auto ordinal = intern_candidate(candidate);
					if (ordinal == 0u) continue;
					const auto mapping_word = image_heap ? table_offset / 4u : word * child_count + child;
					snapshot.flattened_srt.resize(mapping_offset + 2u + mapping_word, 0u);
					snapshot.flattened_srt[mapping_offset + 1u + mapping_word] = ordinal;
				}
			}

			if (descriptors.size() == children_begin) {
				snapshot.flattened_srt.resize(mapping_offset);
			} else {
				snapshot.flattened_srt[mapping_offset] =
				    static_cast<uint32_t>(snapshot.flattened_srt.size() - mapping_offset - 1u);
				auto& root = specializations[resource_index];
				root.indirect_root = resource_index;
				root.indirect_mapping_offset = static_cast<uint32_t>(mapping_offset);
				root.indirect_search_iterations = 0u;
			}
			return true;
		}
		if (selector == nullptr) {
			uint32_t key_count = 0;
			uint32_t first_key = 0;
			if (!EvaluateIndirectCount(program, indirect, runtime, key_count)) return false;
			if (!indirect.selector_first.IsEmpty() && !WalkedValue(program, indirect.selector_first, first_key))
				return false;
			if (indirect.table_stride == 0u || key_count > MaxIndirectDescriptorProbes ||
			    (indirect.selector_first.IsEmpty() && key_count != 0u &&
			         uint64_t {indirect.table_offset} + indirect.table_immediate +
			         uint64_t {key_count - 1u} * indirect.table_stride + descriptor_bytes >
			             UINT32_MAX + 1ull)) {
				return false;
			}
			keys.resize(key_count);
			std::iota(keys.begin(), keys.end(), first_key);
			if (!keys.empty() && keys.back() < keys.front())
				std::rotate(keys.begin(), keys.begin() + (UINT32_MAX - first_key + 1ull), keys.end());
			if (indirect.workgroup_shift != 0u) {
				for (auto& key: keys)
					key = static_cast<uint32_t>(uint64_t {key} * indirect.workgroup_multiplier >>
					                            indirect.workgroup_shift);
				keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
			}
		} else {
			if (!indirect.selector_mask.IsEmpty() && table_value.dword_count != 2u) return false;
			if (!selector_keys->resolved) {
				auto& selected = selector_keys->selected;
				selected.clear();
				if (offers_all && FullSelectorMode(program.shader_hash) == 2 &&
				    !ResolveSelectorKeys(program, indirect, material_value, runtime, selected)) return false;
				if (!ResolveSelectorKeys(program, indirect, material_value, runtime, keys, offered)) return false;
				if (!selected.empty() && selected.back() >= *offered) [[unlikely]] {
					g_full_selector.wrong++;
					std::fprintf(stderr, "KYTY_FULL_SELECTOR: shader 0x%016llx selects entry %u of %u\n",
					             static_cast<unsigned long long>(program.shader_hash), selected.back(), *offered);
				}
				selector_keys->resolved = true;
			}
		}
		if (absolute_offsets) {
			// Keep cached selector values independent of each destination table's
			// U32 arithmetic, and use the same byte keys as the full-heap GPU path.
			byte_offsets.clear();
			byte_offsets.reserve(keys.size());
			for (const auto key: keys) {
				const auto offset = uint64_t {(key * indirect.table_stride + indirect.table_offset) & ~3u} +
				                    (indirect.table_immediate & ~3u);
				byte_offsets.push_back(offset <= UINT32_MAX ? static_cast<uint32_t>(offset) : UINT32_MAX);
			}
			std::ranges::sort(byte_offsets);
			byte_offsets.erase(std::unique(byte_offsets.begin(), byte_offsets.end()), byte_offsets.end());
		}
	}

	const auto mapping_offset = snapshot.flattened_srt.size();
	const auto selected_keys = absolute_offsets ? std::span<const uint32_t>(byte_offsets)
	                                           : std::span<const uint32_t>(keys);
	const auto key_count = sources.empty() ? selected_keys.size() : sources.size();
	snapshot.flattened_srt.resize(mapping_offset + 1u + key_count * 2u);
	snapshot.flattened_srt[mapping_offset] = static_cast<uint32_t>(key_count);
	for (uint32_t entry = 0; entry < key_count; ++entry) {
		const auto key = sources.empty() ? selected_keys[entry] : entry;
		uint64_t table_offset = 0;
		DescriptorValue candidate;
		candidate.dword_count = dword_count;
		if (sources.empty()) {
			table_offset = absolute_offsets ? key
			    : uint64_t {(key * indirect.table_stride + indirect.table_offset) & ~3u} +
			          (indirect.table_immediate & ~3u);
			if (!(absolute_offsets && key == UINT32_MAX) &&
			    !ReadScalarTable(table_base, table_size, table_offset, runtime,
			                     std::span(candidate.dwords).first(read_dwords))) {
				return read_failed("table descriptor read", key, 0u, table_base, table_offset, descriptor_bytes);
			}
		} else if (!WalkedDescriptor(program, sources[entry], candidate)) {
			return false;
		}
		const auto read = candidate;
		if (!normalize(candidate)) {
			if (!offers_all) return normalization_failed(table_offset, key, indirect.table_stride, "key");
			candidate.dwords.fill(0u); // A selected one would fail without the offer too.
		}
		if (offers_all) [[unlikely]] {
			if constexpr (std::is_same_v<Specialization, ResourceSpecialization::Buffer>) {
				if (!OfferBuffer(candidate, program.info.buffers[resource_index], runtime)) return false;
			} else if constexpr (std::is_same_v<Specialization, ResourceSpecialization::Image>) {
				OfferImage(candidate, runtime);
			}
			auto& stats = g_full_selector;
			stats.entries++;
			stats.nulls += candidate.dwords[0] == 0u && (candidate.dwords[1] & 0xffffu) == 0u ? 1u : 0u;
			if (std::ranges::binary_search(selector_keys->selected, key)) {
				// What the shader gets when only the selected entries are read.
				auto wanted = read;
				stats.compared++;
				if (!normalize(wanted) || wanted != candidate) {
					stats.wrong++;
					std::fprintf(stderr, "KYTY_FULL_SELECTOR: wrong entry %u of resource %u, shader 0x%016llx: "
					             "%08x,%08x,%08x,%08x instead of %08x,%08x,%08x,%08x\n", key, resource_index,
					             static_cast<unsigned long long>(program.shader_hash), candidate.dwords[0],
					             candidate.dwords[1], candidate.dwords[2], candidate.dwords[3], read.dwords[0],
					             read.dwords[1], read.dwords[2], read.dwords[3]);
				}
			}
		}
		uint32_t ordinal = 0;
		if (entry == 0 && !byte_keys && !null_root) {
			descriptors[resource_index] = candidate;
		} else {
			[[maybe_unused]] const auto known = descriptors.size();
			ordinal = intern_candidate(candidate);
			if constexpr (std::is_same_v<Specialization, ResourceSpecialization::Buffer>) {
				if (full_rows != nullptr && descriptors.size() != known) [[unlikely]]
					NoteWrittenRow(*full_rows, key, program.info.buffers[resource_index], candidate);
			}
		}
		// Bounded buffer selections use a DWORD offset in both dense and sparse mappings.
		snapshot.flattened_srt[mapping_offset + 1u + entry * 2u] = buffer_selector ? key * 4u : key;
		snapshot.flattened_srt[mapping_offset + 2u + entry * 2u] = ordinal;
	}
	if (descriptors.size() == children_begin) {
		snapshot.flattened_srt.resize(mapping_offset);
	} else {
		auto& root                      = specializations[resource_index];
		root.indirect_root              = resource_index;
		root.indirect_mapping_offset = static_cast<uint32_t>(mapping_offset);
		root.indirect_search_iterations = std::bit_width(key_count);
	}
	return true;
}

} // namespace

struct SamplerPlan {
	struct Binding {
		uint32_t     source;
		SamplerClass type;
	};
	std::vector<std::array<uint32_t, 2>> mapping;
	std::vector<Binding>                bindings;
};

template <typename T, typename Keep>
void CompactImages(std::vector<T>& images, Keep&& keep) {
	size_t count = 0;
	for (size_t index = 0; index < images.size(); ++index) {
		if (!keep(index)) continue;
		if (count != index) images[count] = std::move(images[index]);
		++count;
	}
	images.resize(count);
}

struct ImageRemap {
	explicit ImageRemap(const ResourceSpecialization& specialization)
	    : indices(specialization.images.size()),
	      source_count(static_cast<uint32_t>(specialization.images.size())) {
		for (uint32_t index = 0; index < source_count; index++) {
			indices[index] = specialization.images[index].fmask ? UINT32_MAX : count++;
		}
	}

	uint32_t operator[](uint32_t index) const {
		EXIT_IF(index >= source_count);
		return indices[index];
	}

	template <typename T>
	void Apply(std::vector<T>& images) const {
		EXIT_IF(images.size() != source_count);
		if (count == source_count) {
			return;
		}
		CompactImages(images, [&](size_t index) { return indices[index] != UINT32_MAX; });
	}

private:
	std::vector<uint32_t> indices;
	uint32_t                                    source_count;
	uint32_t                                    count = 0;
};

// Whether no access of an image has an operand whose place follows from the dimension.
static bool OnlyCoordinates(const ResourcePlan& program, uint32_t resource) {
	if (resource < program.only_coordinates.size()) [[likely]] {
		return program.only_coordinates[resource] != 0u;
	}
	return std::ranges::none_of(program.memory_info, [&](const MemoryInfo& memory) {
		return memory.kind == ResourceKind::Image && memory.resource == resource &&
		       (memory.image_has_mip ||
		        (memory.image_sample_flags &
		         (Decoder::ImageSampleFlagLod | Decoder::ImageSampleFlagDerivative |
		          Decoder::ImageSampleFlagLodClamp)) != 0u);
	});
}

static bool BuildResourceSpecialization(const ResourcePlan& program, ResourceSnapshot& snapshot,
                                        ResourceSpecialization& specialization) {
	for (uint32_t i = 0; i < specialization.images.size(); i++) {
		const auto& descriptor = snapshot.images[i];
		auto&       image      = specialization.images[i];
		const auto  base_index = i < program.info.images.size() ? i : image.indirect_root;
		if (base_index >= program.info.images.size()) {
			return SpecializationFail(fmt::format("image resource {} has an invalid root", i));
		}
		const auto& base = program.info.images[base_index];
		if (base.resource_class == ImageResourceClass::None ||
		    (base.atomic && base.resource_class != ImageResourceClass::Storage)) {
			return SpecializationFail(fmt::format("image resource {} has an invalid class", i));
		}
		const auto is_sampled = [&] {
			return std::ranges::any_of(program.info.sampled_pairs,
			                           [&](const auto& pair) { return pair.image == i; });
		};
		const bool storage = base.resource_class == ImageResourceClass::Storage;
		const bool direct  = image.indirect_root == ImageResource::NoIndirectImage;
		const auto format =
		    static_cast<Prospero::BufferFormat>((descriptor.dwords[1] >> 20u) & 0x1ffu);
		const bool packed = !storage && format == Prospero::BufferFormat::k11_11_10UNorm;
		const bool bound  = !NullImageDescriptor(descriptor);
		if (bound && Prospero::IsFmaskTextureFormat(format) &&
		    (storage || base.depth_compare || !direct || is_sampled())) [[unlikely]] {
			ReplaceBadTexture(program, i, snapshot.images[i], "bound as null, only a load reads FMASK");
		} else if (bound && packed && direct && is_sampled() && !CanSamplePackedUnorm(program, snapshot, i))
		    [[unlikely]] {
			ReplaceBadTexture(program, i, snapshot.images[i],
			                  "bound as null, packed UNorm needs one level and bilinear clamp sampling");
		}
		image.mip_count = ImageMipCount(base, descriptor);
		// A null T# reads zero; it keeps the dimension and cube its instructions declare.
		if (NullImageDescriptor(descriptor)) {
			image.numeric_class = base.atomic ? Prospero::TextureNumericClass::Uint
			                                  : Prospero::TextureNumericClass::Float;
			continue;
		}
		const auto descriptor_dimension = DescriptorDimension(descriptor, base.dimension);
		if (descriptor_dimension == Decoder::ImageDimension::Unknown) {
			return SpecializationFail(fmt::format(
			    "image descriptor {} has unsupported type {}: {:08x},{:08x},{:08x},{:08x},"
			    "{:08x},{:08x},{:08x},{:08x}",
			    i, (descriptor.dwords[3] >> 28u) & 0xfu, descriptor.dwords[0], descriptor.dwords[1],
			    descriptor.dwords[2], descriptor.dwords[3], descriptor.dwords[4],
			    descriptor.dwords[5], descriptor.dwords[6], descriptor.dwords[7]));
		}
		image.dimension = descriptor_dimension;
		image.cube      = DescriptorIsCube(descriptor);
		if (base.atomic && !IsSupportedAtomicImageFormat(format, base.atomic64) &&
		    !DropsAtomicUpdates(base, format)) {
			return SpecializationFail(
			    fmt::format("atomic image descriptor {} uses unsupported format {}", i,
			                static_cast<uint32_t>(format)));
		}
		image.fmask = Prospero::IsFmaskTextureFormat(format);
		if (image.fmask) {
			if (storage || base.depth_compare || !direct || is_sampled()) {
				return SpecializationFail("FMASK requires a direct image load");
			}
		}
		// See ReadsDepthBits; raw loads only, since filtering would blend the codes.
		const bool depth_bits =
		    !storage && base.unfiltered_access_only && format == Prospero::BufferFormat::k16UInt &&
		    static_cast<Prospero::TileMode>((descriptor.dwords[3] >> 20u) & 0x1fu) ==
		        Prospero::TileMode::kDepth;
		image.conversion_format = depth_bits ? format : ImageConversionFormat(format);
		// SKIP_DEGAMMA (S# bit 31) reads sRGB texels as stored.
		image.skip_degamma = Prospero::IsSrgbFormat(format) &&
		    std::ranges::any_of(program.info.sampled_pairs, [&](const auto& pair) {
			    return pair.image == base_index && pair.sampler < snapshot.samplers.size() &&
			           (snapshot.samplers[pair.sampler].dwords[0] >> 31u) != 0u;
		    });
		// The shader decodes direct 8 and 8_8 sRGB textures where the device has no sRGB view.
		if (!storage && !base.depth_compare && !image.skip_degamma &&
		    image.indirect_root == ImageResource::NoIndirectImage &&
		    (format == Prospero::BufferFormat::k8Srgb || format == Prospero::BufferFormat::k8_8Srgb)) {
			image.srgb_decode = format;
		}
		const auto raw_sint_format = RawSignedStorageFormat(base, format);
		const bool raw_sint_storage = raw_sint_format != Prospero::BufferFormat::kInvalid;
		if (raw_sint_format == Prospero::BufferFormat::k16UInt) image.conversion_format = format;
		// An unconverted storage view applies its swizzle only to stores, which drop the channels
		// its format lacks, so a swizzle that only fills those is the identity. Indirect table
		// candidates keep theirs: a table with filtered accesses requires equal swizzles.
		const auto swizzle = DescriptorImageSwizzle(descriptor);
		if (image.conversion_format != Prospero::BufferFormat::kInvalid ||
		    (storage && (image.indirect_root != ImageResource::NoIndirectImage ||
		                 swizzle != FormatFillSwizzle(format)))) {
			image.shader_swizzle = swizzle;
		}
		image.numeric_class = Prospero::SampledTextureNumericClass(
		    depth_bits ? Prospero::BufferFormat::k16UNorm : Prospero::RemapTextureFormat(format));
		if (packed) {
			if (!direct) {
				return SpecializationFail("packed UNorm sampling requires a direct image");
			}
			if (is_sampled() && !CanSamplePackedUnorm(program, snapshot, i)) {
				return SpecializationFail("packed UNorm sampling requires a centered, single-mip 2D "
				                          "image and a direct, normalized bilinear clamp sampler");
			}
		}
		if (storage) {
			if (raw_sint_storage || base.atomic) {
				image.numeric_class = Prospero::TextureNumericClass::Uint;
			} else if (image.numeric_class == Prospero::TextureNumericClass::Sint ||
			           image.numeric_class == Prospero::TextureNumericClass::Unsupported) {
				return SpecializationFail(
				    fmt::format("storage image descriptor {} uses unsupported format {}", i,
				                static_cast<uint32_t>(format)));
			}
		} else if (image.numeric_class == Prospero::TextureNumericClass::Unsupported ||
		           (base.depth_compare &&
		            image.numeric_class != Prospero::TextureNumericClass::Float)) {
			auto message = fmt::format(
			    "sampled image descriptor {} uses unsupported format {}: root={} source={} "
			    "first_use_pc={:#x} r128={} words={:08x},{:08x},{:08x},{:08x},"
			    "{:08x},{:08x},{:08x},{:08x}",
			    i, static_cast<uint32_t>(format), base_index, base.source, base.first_use_pc,
			    base.r128, descriptor.dwords[0], descriptor.dwords[1], descriptor.dwords[2],
			    descriptor.dwords[3], descriptor.dwords[4], descriptor.dwords[5],
			    descriptor.dwords[6], descriptor.dwords[7]);
			const auto* source = Source(program, base.source);
			if (i >= program.info.images.size() && source != nullptr &&
			    source->indirect_descriptor &&
			    IsBoundedDescriptorTable(program, *source->indirect_descriptor) &&
			    specialization.images[base_index].indirect_search_iterations == 0u &&
			    !source->indirect_descriptor->pointer_table) {
				const auto& indirect = *source->indirect_descriptor;
				const size_t mapping = specialization.images[base_index].indirect_mapping_offset;
				const auto& flat = snapshot.flattened_srt;
				if (mapping < flat.size() && flat[mapping] <= flat.size() - mapping - 1u) {
					uint32_t ordinal = 0;
					for (size_t child = program.info.images.size(); child <= i; ++child)
						ordinal += specialization.images[child].indirect_root == base_index;
					uint32_t matches = 0;
					uint64_t first_offset = 0;
					for (uint32_t probe = 0; probe < flat[mapping]; ++probe) {
						if (flat[mapping + 1u + probe] != ordinal) continue;
						if (matches++ == 0u) first_offset = uint64_t {probe} * 4u;
					}
					message += fmt::format(" table_source={} ordinal={} dense_matches={} "
					                       "first_candidate_offset={:#x}",
					                       indirect.table_source, ordinal, matches, first_offset);
				}
			}
			return SpecializationFail(message);
		}
	}
	for (uint32_t root_index = 0; root_index < specialization.images.size(); root_index++) {
		auto& root = specialization.images[root_index];
		if (root.indirect_root != root_index) {
			continue;
		}
		const auto key_count = root.indirect_mapping_offset < snapshot.flattened_srt.size()
		                           ? snapshot.flattened_srt[root.indirect_mapping_offset]
		                           : 0u;
		// A heap maps its slot count and slot address; tables map each key.
		size_t mapping_words = 3u;
		if (!root.heap)
			mapping_words = 1u + size_t {key_count} * (root.indirect_search_iterations == 0u ? 1u : 2u);
		if (key_count == 0u ||
		    root.indirect_mapping_offset + mapping_words > snapshot.flattened_srt.size()) {
			return SpecializationFail("indirect image specialization has an invalid key mapping");
		}
		uint32_t exemplar       = ImageResource::NoIndirectImage;
		uint32_t resource_count = 0;
		for (uint32_t resource = 0; resource < specialization.images.size(); resource++) {
			if (specialization.images[resource].indirect_root != root_index) {
				continue;
			}
			resource_count++;
			if (exemplar == ImageResource::NoIndirectImage &&
			    !NullImageDescriptor(snapshot.images[resource])) {
				exemplar = resource;
			}
		}
		if (resource_count < 2u || exemplar == ImageResource::NoIndirectImage) {
			return SpecializationFail("indirect image specialization has no typed candidate");
		}
		const auto& base = program.info.images[root_index];
		const bool storage_swizzle = base.unfiltered_access_only &&
		    base.resource_class == ImageResourceClass::Storage;
		const auto is_2d = [](Decoder::ImageDimension dimension) {
			return dimension == Decoder::ImageDimension::Dim2D ||
			       dimension == Decoder::ImageDimension::Dim2DArray;
		};
		const auto is_1d_or_2d = [](Decoder::ImageDimension dimension) {
			return dimension == Decoder::ImageDimension::Dim1D ||
			       dimension == Decoder::ImageDimension::Dim2D;
		};
		// The descriptor's type selects the address layout. A 2D or 3D candidate reads the leading
		// coordinates of an equal or larger dimension, but an array with more than one slice reads
		// the next as its slice. Derivative, LOD, clamp and mip operands shift with the dimension.
		const auto leading = [&](Decoder::ImageDimension dimension, const DescriptorValue& value) {
			const bool sliced =
			    static_cast<Prospero::ImageType>((value.dwords[3] >> 28u) & 0xfu) ==
			        Prospero::ImageType::kColor2DArray &&
			    (value.dwords[4] & 0x1fffu) != ((value.dwords[4] >> 16u) & 0x1fffu);
			return !sliced &&
			       (dimension == Decoder::ImageDimension::Dim2D || dimension == base.dimension);
		};
		const bool only_coordinates = (base.dimension == Decoder::ImageDimension::Dim2D ||
		                               base.dimension == Decoder::ImageDimension::Dim3D) &&
		    OnlyCoordinates(program, root_index);
		// Whether the shader can take the place of the candidate for the one its code is made for.
		const auto fits = [&](uint32_t made_for, uint32_t candidate) {
			const auto& image_class = specialization.images[made_for];
			const auto& image       = specialization.images[candidate];
			const bool same_coordinates = image.dimension == image_class.dimension &&
			                              image.cube == image_class.cube;
			const bool unfiltered_coordinates = base.unfiltered_access_only &&
			    base.dimension == Decoder::ImageDimension::Dim2D &&
			    !image.cube && !image_class.cube && is_1d_or_2d(image.dimension) &&
			    is_1d_or_2d(image_class.dimension);
			const bool prefix_coordinates =
			    only_coordinates && leading(image_class.dimension, snapshot.images[made_for]) &&
			    leading(image.dimension, snapshot.images[candidate]);
			return (same_coordinates || (is_2d(image.dimension) && is_2d(image_class.dimension)) ||
			        unfiltered_coordinates || prefix_coordinates) &&
			       image.conversion_format == image_class.conversion_format &&
			       (storage_swizzle || image.shader_swizzle == image_class.shader_swizzle);
		};
		const auto is_candidate = [&](uint32_t index) {
			return specialization.images[index].indirect_root == root_index &&
			       !NullImageDescriptor(snapshot.images[index]);
		};
		const auto all = std::views::iota(0u, static_cast<uint32_t>(specialization.images.size()));
		const auto is_misfit = [&](uint32_t index) {
			return is_candidate(index) && !fits(exemplar, index);
		};
		if (std::ranges::any_of(all, is_misfit)) [[unlikely]] {
			if (t_srt_readbacks.missing != nullptr) return false;
			// The few that do not fit the others are what the game left in unused entries. The first may be
			// one of them.
			constexpr int MaxTried = 16;
			int           tried    = 0;
			ptrdiff_t     most     = 0;
			for (const auto index: all) {
				if (!is_candidate(index) || tried++ >= MaxTried) continue;
				const auto fitting = std::ranges::count_if(
				    all, [&](uint32_t other) { return is_candidate(other) && fits(index, other); });
				if (fitting > most) {
					most     = fitting;
					exemplar = index;
				}
			}
			for (const auto index: all) {
				if (is_misfit(index)) {
					ReplaceBadTexture(program, index, snapshot.images[index],
					                  "bound as null, it does not fit the others of its table");
				}
			}
		}
		const auto image_class = specialization.images[exemplar];
		for (const auto index: all) {
			auto& image = specialization.images[index];
			if (image.indirect_root != root_index || !NullImageDescriptor(snapshot.images[index])) continue;
			image.numeric_class     = image_class.numeric_class;
			image.dimension         = image_class.dimension;
			image.mip_count         = image_class.mip_count;
			image.conversion_format = image_class.conversion_format;
			image.shader_swizzle    = image_class.shader_swizzle;
			image.cube              = image_class.cube;
			image.skip_degamma      = false;
		}
	}
	CompactImages(snapshot.images, [&](size_t index) { return !specialization.images[index].fmask; });
	// S# bit 15 FORCE_UNNORMALIZED selects an unnormalizedCoordinates sampler; pin it per variant so
	// the emitter can keep OpImageSample* Vulkan-legal (no LOD bias or texel offset, VUID-08611).
	for (uint32_t i = 0; i < specialization.samplers.size(); i++) {
		specialization.samplers[i].force_unnormalized =
		    i < snapshot.samplers.size() && snapshot.samplers[i].dword_count != 0u &&
		    ((snapshot.samplers[i].dwords[0] >> 15u) & 1u) != 0u;
	}
	return true;
}

bool BuildSamplerPlan(const ShaderInfo& base, SamplerPlan& plan) {
	plan.mapping.resize(base.samplers.size());
	plan.bindings.resize(base.samplers.size());
	std::vector<uint8_t> usage(base.samplers.size());
	for (const auto& pair: base.sampled_pairs) {
		if (pair.image >= base.images.size() || pair.sampler >= base.samplers.size()) {
			return false;
		}
		usage[pair.sampler] |= 1u << static_cast<uint32_t>(ClassifySampler(base.images[pair.image]));
		for (const auto candidate: base.images[pair.image].indirect_resources) {
			if (candidate >= base.images.size()) return false;
			usage[pair.sampler] |= 1u << static_cast<uint32_t>(ClassifySampler(base.images[candidate]));
		}
		for (const auto candidate: base.samplers[pair.sampler].indirect_resources) {
			if (candidate >= base.samplers.size()) return false;
			usage[candidate] |= usage[pair.sampler];
		}
	}
	for (uint32_t index = 0; index < base.samplers.size(); index++) {
		auto& mapping = plan.mapping[index];
		mapping.fill(UINT32_MAX);
		const auto classes = usage[index] == 0u ? 1u : usage[index];
		bool       first   = true;
		for (uint32_t type = 0; type < mapping.size(); type++) {
			if ((classes & (1u << type)) == 0u) continue;
			const auto target = first ? index : static_cast<uint32_t>(plan.bindings.size());
			if (!first) plan.bindings.emplace_back();
			mapping[type]         = target;
			plan.bindings[target] = {index, static_cast<SamplerClass>(type)};
			first                = false;
		}
	}
	return true;
}

template <typename Predicate>
static std::vector<ResourceBlock> ResourceControlFlow(const Program& program, const Predicate& predicate) {
	// Address writes can change the values control flow reads.
	if (program.has_address_writes) {
		return {};
	}
	std::unordered_map<const Block*, uint32_t> indices;
	for (uint32_t i = 0; i < program.blocks.size(); i++) {
		if (!indices.emplace(program.blocks[i], i).second) {
			return {};
		}
	}
	std::vector<ResourceBlock> blocks(program.blocks.size());
	for (uint32_t i = 0; i < blocks.size(); i++) {
		auto&                 block      = blocks[i];
		const auto&             info       = *program.blocks[i];
		const auto&           terminator = info.terminator;
		const std::array        targets {terminator.true_block, terminator.false_block};
		std::span<Block* const> successors;
		switch (terminator.kind) {
			case CFG::TerminatorKind::Branch: successors = std::span(targets).first(1); break;
			case CFG::TerminatorKind::ConditionalBranch:
				successors      = targets;
				block.condition = info.Condition();
				break;
			case CFG::TerminatorKind::IndirectBranch: successors = info.ImmSuccessors(); break;
			case CFG::TerminatorKind::Return: break;
			default: return {};
		}
		for (const auto successor: successors) {
			const auto found = indices.find(successor);
			if (found == indices.end()) {
				return {};
			}
			block.successors.push_back(found->second);
		}
		for (const auto& inst: *program.blocks[i]) {
			const auto op     = inst.GetOpcode();
			if (op == ValueOpcode::ReadConst) {
				block.srt_reads.push_back(inst.Arg(1).Resolve().U32());
				continue;
			}
			const auto buffer = BufferAccessOf(op);
			const auto image  = ImageOpcodeInfoOf(op);
			if (buffer == BufferAccess::None && image.access == ImageAccess::None) {
				continue;
			}
			const auto& memory = program.memory_info.at(inst.Flags<MemoryFlags>().index);
			if (memory.planning_only || memory.kind == ResourceKind::IndirectBuffer) {
				continue;
			}
			if (buffer != BufferAccess::None) {
				block.sources.push_back(program.info.buffers.at(memory.resource).source);
			} else {
				block.sources.push_back(program.info.images.at(memory.resource).source);
				block.images.push_back(memory.resource);
				if (image.needs_sampler) {
					block.sources.push_back(program.info.samplers.at(memory.sampler).source);
				}
			}
		}
		for (auto* list: {&block.sources, &block.images}) {
			std::ranges::sort(*list);
			list->erase(std::unique(list->begin(), list->end()), list->end());
		}
	}
	for (auto& block: blocks) block.condition = predicate(block.condition);
	if (std::ranges::none_of(
	        blocks, [](const ResourceBlock& block) { return !block.condition.IsEmpty(); })) {
		return {};
	}
	return blocks;
}

// ResolveComputeBufferFill proves complete workgroups and matching requested extents, so every
// dispatch-bound predicate accepted here is true for every invocation covered by the fill.
static bool IsFullDispatchPredicate(Value value, uint32_t depth = 0) {
	value = value.Resolve();
	if (value == Value(true)) return true;
	const auto* inst = value.TryInstruction();
	if (inst == nullptr || depth > 32) return false;
	if (inst->GetOpcode() == ValueOpcode::LogicalAnd) {
		return IsFullDispatchPredicate(inst->Arg(0), depth + 1) &&
		       IsFullDispatchPredicate(inst->Arg(1), depth + 1);
	}
	if (inst->GetOpcode() != ValueOpcode::ULessThan32) return false;
	const auto* global = inst->Arg(0).Resolve().TryInstruction();
	const auto* extent = inst->Arg(1).Resolve().TryInstruction();
	if (global == nullptr || global->GetOpcode() != ValueOpcode::GetBuiltin ||
	    global->Arg(0).Resolve() != Value(static_cast<uint32_t>(StageInputKind::GlobalInvocationId)) ||
	    extent == nullptr || extent->GetOpcode() != ValueOpcode::GetDispatchThreadExtent)
		return false;
	const auto axis = global->Arg(1).Resolve();
	return axis.IsImmediate() && axis.U32() < 3 && extent->Arg(0).Resolve() == axis;
}

static std::optional<std::array<uint64_t, 3>> FillIndex(Value value, uint32_t axis, Value guard) {
	return AffineIndex<3>(value, [&](Value at) { return ResolveActiveU32(at, guard); },
	    [&](Value at) -> std::optional<size_t> {
		    const auto* inst = at.TryInstruction();
		    if (inst == nullptr || inst->GetOpcode() != ValueOpcode::GetBuiltin ||
		        inst->Arg(1) != Value(axis)) return {};
		    if (inst->Arg(0) == Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId))) return 1u;
		    if (inst->Arg(0) == Value(static_cast<uint32_t>(StageInputKind::WorkgroupId))) return 2u;
		    return {};
	    });
}

static UniformFillPlan AnalyzeUniformFill(const Program& program) {
	if (program.stage != ShaderType::Compute || program.blocks.empty() ||
	    !program.info.samplers.empty()) {
		return {};
	}
	std::unordered_set<const Block*> visited;
	const auto*                      block = program.blocks.front();
	const Inst*                      store = nullptr;
	for (;;) {
		if (block == nullptr || !visited.insert(block).second) return {};
		for (const auto& inst: *block) {
			if (AddressOpcodeInfoOf(inst.GetOpcode()).access != AddressAccess::None) return {};
			if (!inst.MayHaveSideEffects()) continue;
			if (store != nullptr || (BufferAccessOf(inst.GetOpcode()) != BufferAccess::Write &&
			                         inst.GetOpcode() != ValueOpcode::ImageWrite))
				return {};
			store = &inst;
		}
		const auto& term = block->terminator;
		if (term.kind == CFG::TerminatorKind::Return) break;
		if (term.kind != CFG::TerminatorKind::Branch) return {};
		block = term.true_block;
	}
	if (store == nullptr || visited.size() != program.blocks.size()) return {};
	for (const auto& buffer: program.info.buffers) {
		if (buffer.read && (!buffer.scalar || buffer.written)) return {};
	}
	const auto& memory = program.memory_info.at(store->Flags<MemoryFlags>().index);
	UniformFillPlan result;
	result.fill.resource = memory.resource;
	Value data;
	Value guard(true);
	if (store->GetOpcode() == ValueOpcode::ImageWrite) {
		if (program.info.images.size() != 1 || memory.dmask != 1 || memory.data_bits != 32 ||
		    memory.image_has_mip || memory.image_sample_flags != 0 || memory.image_r128 ||
		    memory.image_dimension != Decoder::ImageDimension::Dim2DArray ||
		    store->Arg(3).Resolve() != Value(true)) return {};
		const auto& image = program.info.images[memory.resource];
		if (image.read || image.atomic || image.mip_mode != ImageMipMode::None) return {};
		const auto* address = store->Arg(1).ResolveInstruction();
		if (address == nullptr || address->GetOpcode() != ValueOpcode::MakeImageAddress) return {};
		for (uint32_t axis = 0; axis < 3; ++axis) {
			const auto index = FillIndex(address->Arg(axis), axis, guard);
			if (!index || (*index)[0] != 0) return {};
			if (axis < 2) {
				if ((*index)[1] != 1 || (*index)[2] == 0) return {};
			} else if ((*index)[1] != 0 || (*index)[2] != 1) {
				return {};
			}
			result.fill.group_stride[axis] = static_cast<uint32_t>((*index)[2]);
		}
		const auto* values = store->Arg(2).ResolveInstruction();
		if (values == nullptr || values->GetOpcode() != ValueOpcode::CompositeConstructU32x4)
			return {};
		result.fill.kind  = UniformFillKind::Image;
		result.fill.words = 1;
		data = values->Arg(0);
	} else {
		if (!program.info.images.empty()) return {};
		const auto           op = store->GetOpcode();
		constexpr std::array stores {ValueOpcode::StoreBufferU32, ValueOpcode::StoreBufferU32x2,
		                             ValueOpcode::StoreBufferU32x3, ValueOpcode::StoreBufferU32x4};
		const auto           store_op = std::ranges::find(stores, op);
		if (store_op == stores.end() || store->Arg(2).Resolve() != Value(0u) ||
		    store->Arg(3).Resolve() != Value(0u))
			return {};
		guard = store->Arg(5).Resolve();
		if (!IsFullDispatchPredicate(guard)) return {};
		if (!memory.formatted || memory.typed || !memory.idxen || memory.offen || memory.offset != 0 ||
		    memory.data_bits != 32 ||
		    memory.data_dwords != static_cast<uint32_t>(store_op - stores.begin() + 1))
			return {};
		const auto address = FillIndex(store->Arg(1), 0, guard);
		if (!address || (*address)[0] != 0 || (*address)[1] != 1 || (*address)[2] == 0) return {};
		result.fill.kind = UniformFillKind::Buffer;
		result.fill.group_stride[0] = static_cast<uint32_t>((*address)[2]);
		result.fill.words = memory.data_dwords;
		data = store->Arg(4);
	}
	data = ResolveActiveU32(data, guard);
	const auto*          vector = data.TryInstruction();
	constexpr std::array composites {ValueOpcode::CompositeConstructU32x2,
	                                 ValueOpcode::CompositeConstructU32x3,
	                                 ValueOpcode::CompositeConstructU32x4};
	if (result.fill.words > 1 &&
	    (vector == nullptr || vector->GetOpcode() != composites[result.fill.words - 2]))
		return {};
	for (uint32_t i = 0; i < result.fill.words; ++i) {
		const auto word = ResolveActiveU32(result.fill.words == 1 ? data : vector->Arg(i), guard);
		if (word.GetType() != Type::U32 ||
		    !ValidateRuntimeValue(program, word, RuntimeValueType::Integer))
			return {};
		result.values[i] = word;
	}
	return result;
}

// State an extracted or loaded plan derives from its fields: one key set per selector group, which
// extraction numbers densely in order of first use (false when they are not), what the accesses of each
// image have in common, and the walker.
static bool DerivePlanState(ResourcePlan& plan) {
	for (const auto group: plan.selector_groups) {
		if (group == plan.selector_keys.size()) plan.selector_keys.emplace_back();
		if (group != UINT32_MAX && group >= plan.selector_keys.size()) return false;
	}
	std::vector<uint8_t> only_coordinates(plan.info.images.size());
	for (uint32_t i = 0; i < only_coordinates.size(); ++i) only_coordinates[i] = OnlyCoordinates(plan, i) ? 1u : 0u;
	plan.only_coordinates = std::move(only_coordinates);
	if (plan.srt_plan_complete && plan.resource_tracking_complete) CompileSrtWalker(plan);
	return true;
}

ResourcePlan ExtractResourcePlan(const Program& program) {
	ResourcePlan plan;
	plan.stage                      = program.stage;
	plan.shader_hash                = program.shader_hash;
	plan.user_data_base             = program.user_data_base;
	plan.user_data_count            = program.user_data_count;
	plan.info                       = program.info;
	plan.memory_info                = program.memory_info;
	plan.source_reads               = program.source_reads;
	plan.srt_plan_complete          = program.srt_plan_complete;
	plan.resource_tracking_complete = program.resource_tracking_complete;

	std::unordered_map<const Inst*, Inst*> cloned;
	std::unordered_map<const Inst*, Value> forwarded; // The clone of an operation that has none.
	std::function<Value(Value)>            Clone = [&](Value value) -> Value {
		value              = value.Resolve();
		const auto* source = value.TryInstruction();
		if (source == nullptr) {
			return value;
		}
		if (source->GetOpcode() == ValueOpcode::ReadConst) {
			const auto slot = source->Arg(1).Resolve();
			EXIT_IF(!slot.IsImmediate() || slot.GetType() != Type::U32 ||
			        slot.U32() >= program.srt_reads.size());
			return Clone(program.srt_reads[slot.U32()].value);
		}
		if (const auto found = cloned.find(source); found != cloned.end()) {
			return Value(found->second);
		}
		if (const auto found = forwarded.find(source); found != forwarded.end()) {
			return found->second;
		}
		if (source->GetOpcode() == ValueOpcode::ReadFirstLane &&
		    ValidateRuntimeValue(program, source->Arg(0))) {
			// Uniform values need no new EXEC context; preserve their shared evaluation memo.
			return forwarded[source] = Clone(source->Arg(0));
		}
		if (source->GetOpcode() == ValueOpcode::Phi) {
			const auto invariant = ResolveInvariantPhi(program, value);
			if (!invariant.IsEmpty() && invariant != value) {
				return forwarded[source] = Clone(invariant);
			}
		}
		if (source->GetOpcode() == ValueOpcode::LoadBufferU32) plan.capture_specialization_reads = true;
		auto& target =
		    plan.value_storage.emplace_back(source->GetOpcode(), source->Flags<uint64_t>());
		if (source->GetOpcode() == ValueOpcode::LoadAddressU32 ||
		    source->GetOpcode() == ValueOpcode::ReadConstBuffer ||
		    source->GetOpcode() == ValueOpcode::LoadBufferU32) {
			target.SetFlags(MemoryFlags {.index = source->Flags<MemoryFlags>().index});
		}
		cloned.emplace(source, &target);
		if (source->GetOpcode() == ValueOpcode::Phi) {
			for (size_t index = 0; index < source->NumArgs(); index++) {
				target.AddPhiOperand(nullptr, Clone(source->Arg(index)));
			}
		} else {
			for (size_t index = 0; index < source->NumArgs(); index++) {
				target.SetArg(index, Clone(source->Arg(index)));
			}
		}
		return Value(&target);
	};

	bool capture_indirect_reads = false;
	plan.descriptor_sources.reserve(program.descriptor_sources.size());
	for (const auto& source: program.descriptor_sources) {
		auto& target          = plan.descriptor_sources.emplace_back();
		target.dword_count    = source.dword_count;
		target.indirect_descriptor = source.indirect_descriptor;
		if (target.indirect_descriptor.has_value()) {
			capture_indirect_reads = true;
			target.indirect_descriptor->key_count = Clone(target.indirect_descriptor->key_count);
			target.indirect_descriptor->selector_first =
			    Clone(target.indirect_descriptor->selector_first);
			target.indirect_descriptor->selector_mask =
			    Clone(target.indirect_descriptor->selector_mask);
		}
		for (uint32_t dword = 0; dword < source.dword_count; dword++) {
			target.dwords[dword] = Clone(source.dwords[dword]);
		}
	}
	// Destination tables share keys when their complete selector domains agree.
	// Resolve those domains lazily at dispatch time, without repeated guest reads.
	std::vector<uint32_t> group_sources; // The first source of each group.
	plan.selector_groups.resize(plan.descriptor_sources.size(), UINT32_MAX);
	for (uint32_t source = 0; source < plan.descriptor_sources.size(); ++source) {
		const auto& descriptor = program.descriptor_sources[source].indirect_descriptor;
		if (!descriptor || !descriptor->selector) continue;
		const auto& a = *descriptor;
		uint32_t group = 0;
		for (; group < group_sources.size(); ++group) {
			const auto& b = *program.descriptor_sources[group_sources[group]].indirect_descriptor;
			if (EquivalentSelectorDomain(program, a, b)) break;
		}
		if (group == group_sources.size()) group_sources.push_back(source);
		plan.selector_groups[source] = group;
	}
	plan.srt_reads.reserve(program.srt_reads.size());
	for (const auto& read: program.srt_reads) {
		plan.srt_reads.push_back({Clone(read.value), read.flat_offset});
	}
	// Retain integer control expressions with opaque varying leaves. Their identities
	// matter when an EXEC factor also guards a selected value; never clone float work.
	bool capture_control_reads = false;
	bool uniform_control = false;
	const auto control_value_count = plan.value_storage.size();
	struct ControlValue {
		Value value;
		bool complete = false;
	};
	std::unordered_map<const Inst*, ControlValue> predicates;
	std::unordered_map<const Block*, uint32_t> block_indices;
	for (uint32_t index = 0; index < program.blocks.size(); ++index) {
		block_indices.emplace(program.blocks[index], index);
	}
	std::function<Value(Value)> ClonePredicate = [&](Value value) -> Value {
		value = value.Resolve();
		if (value.IsEmpty()) return {};
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) {
			uniform_control |= value.GetType() == Type::U1;
			return ValidateRuntimeValue(program, value, RuntimeValueType::Integer) ? value : Value {};
		}
		const auto [found, inserted] = predicates.try_emplace(inst);
		auto& entry = found->second;
		auto& result = entry.value;
		const auto opaque = [&]() -> Value {
			if (value.GetType() != Type::U1 && value.GetType() != Type::U32) return {};
			return result = Value(&plan.value_storage.emplace_back(
			    value.GetType() == Type::U1 ? ValueOpcode::UndefU1 : ValueOpcode::UndefU32));
		};
		// A recursive projection remains opaque, including unstructured loop Phis.
		if (!inserted) return entry.complete || !result.IsEmpty() ? result : opaque();
		const auto finish = [&](Value projected) {
			entry.complete = true;
			return result = projected;
		};
		if (ValidateRuntimeValue(program, value, RuntimeValueType::Integer)) {
			uniform_control = true;
			capture_control_reads = capture_control_reads ||
			    !ValidateRuntimeValue(program, value, RuntimeValueType::ImmutableInteger);
			return finish(Clone(value));
		}
		const auto op = inst->GetOpcode();
		if (op == ValueOpcode::ConditionRef) return finish(ClonePredicate(inst->Arg(0)));
		if (op == ValueOpcode::Phi) {
			if (inst->Parent() == nullptr || inst->Parent()->terminator.loop_header ||
			    inst->NumPhiBlocks() != inst->NumArgs() || inst->NumArgs() == 0u ||
			    (value.GetType() != Type::U1 && value.GetType() != Type::U32)) return finish(opaque());
			std::vector<uint32_t> predecessors;
			for (size_t index = 0; index < inst->NumArgs(); ++index) {
				const auto predecessor = block_indices.find(inst->PhiBlock(index));
				if (predecessor == block_indices.end()) return finish(opaque());
				predecessors.push_back(predecessor->second);
			}
			auto& node = plan.value_storage.emplace_back(op, inst->Flags<uint64_t>());
			plan.control_phi_predecessors.emplace(&node, std::move(predecessors));
			for (size_t index = 0; index < inst->NumArgs(); ++index)
				node.AddPhiOperand(nullptr, ClonePredicate(inst->Arg(index)));
			return finish(Value(&node));
		}
		if (op != ValueOpcode::LogicalAnd && op != ValueOpcode::LogicalOr &&
		    op != ValueOpcode::LogicalNot && op != ValueOpcode::IEqual32 &&
		    op != ValueOpcode::INotEqual32 && op != ValueOpcode::ULessThan32 &&
		    op != ValueOpcode::ULessThanEqual32 &&
		    op != ValueOpcode::SelectU1 && op != ValueOpcode::SelectU32) return finish(opaque());
		auto& node = plan.value_storage.emplace_back(op);
		for (size_t index = 0; index < inst->NumArgs(); ++index)
			node.SetArg(index, ClonePredicate(inst->Arg(index)));
		return finish(Value(&node));
	};
	plan.control_flow = ResourceControlFlow(program, ClonePredicate);
	if (!uniform_control) {
		plan.control_flow.clear();
		plan.control_phi_predecessors.clear();
		auto first = std::next(plan.value_storage.begin(), control_value_count);
		for (auto it = first; it != plan.value_storage.end(); ++it) it->Invalidate();
		plan.value_storage.erase(first, plan.value_storage.end());
	}
	plan.uniform_fill = program.uniform_fill.fill.kind != UniformFillKind::None
	    ? program.uniform_fill : AnalyzeUniformFill(program);
	for (auto& value: plan.uniform_fill.values) value = Clone(value);
	plan.uniform_fill.pattern_size = Clone(plan.uniform_fill.pattern_size);
	plan.uniform_fill.element_count = Clone(plan.uniform_fill.element_count);
	plan.capture_specialization_reads |=
	    capture_indirect_reads || capture_control_reads || !plan.source_reads.empty();
	if (capture_indirect_reads || !plan.source_reads.empty())
		plan.resource_tracking_complete &= !program.has_address_writes;
	DerivePlanState(plan);
	return plan;
}

bool ProbeResources(const ResourcePlan& program, SrtRuntime runtime,
                    std::vector<std::pair<uint64_t, uint64_t>>& missing, ResourceSnapshot& snapshot,
                    ResourceSpecialization& specialization) {
	struct NoHeap final: ImageHeapSource {
		bool Acquire(const ImageHeapRequest&, ImageHeapView&) override { return asked = true; }
		bool asked = false;
	} heap;
	if (runtime.image_heap != nullptr) runtime.image_heap = &heap;
	t_srt_readbacks.missing = &missing;
	t_srt_readbacks.uses    = 0;
	const bool good         = MaterializeResources(program, runtime, snapshot, specialization);
	t_srt_readbacks.missing = nullptr;
	return good && !heap.asked && missing.empty();
}

int g_full_row_mode = ReadMode("KYTY_FULL_ROWS");

static bool Materialize(const ResourcePlan& program, const SrtRuntime& runtime,
                        ResourceSnapshot& snapshot, ResourceSpecialization& specialization);

bool MaterializeResources(const ResourcePlan& program, const SrtRuntime& runtime,
                          ResourceSnapshot& snapshot, ResourceSpecialization& specialization) {
	// Without can_bind_unreached, as for the reads ahead, only the selected entries can be told apart.
	if (HasFullSelectors(program) && runtime.can_bind_unreached != nullptr &&
	    FullSelectorMode(program.shader_hash) != 0)
	    [[unlikely]] {
		t_offers_all_keys = true;
		t_refusal         = FullRowStats::Other;
		const bool good   = Materialize(program, runtime, snapshot, specialization);
		t_offers_all_keys = false;
		const auto* missing = t_srt_readbacks.missing;
		if (missing != nullptr && !missing->empty()) return false; // The caller waits and comes again.
		(good ? g_full_selector.offered : g_full_selector.refused)++;
		if (auto* stats = FullRows(program.shader_hash)) {
			(good ? stats->offered : stats->refused[t_refusal]).fetch_add(1, std::memory_order_relaxed);
			for (const auto& keys: PlanScratch(program).selector_keys) {
				if (!good || !keys.offered) continue;
				stats->rows.fetch_add(*keys.offered, std::memory_order_relaxed);
				stats->empty.fetch_add(*keys.offered == 0u ? 1u : 0u, std::memory_order_relaxed);
			}
		}
		if (good) return true;
		static std::atomic<uint32_t> reports {0};
		if (reports.fetch_add(1, std::memory_order_relaxed) < 8u) {
			std::fprintf(stderr, "KYTY_FULL_SELECTOR: shader 0x%016llx waits for its selectors: %s\n",
			             static_cast<unsigned long long>(program.shader_hash), t_offer_failure.c_str());
		}
	}
	return Materialize(program, runtime, snapshot, specialization);
}

void PrintFullSelectors(std::FILE* out, uint64_t frames) {
	const auto per_frame = [&](std::atomic<uint64_t>& count) {
		return static_cast<double>(count.exchange(0, std::memory_order_relaxed)) /
		       static_cast<double>(std::max<uint64_t>(frames, 1u));
	};
	auto&      stats    = g_full_selector;
	const auto compared = stats.compared.exchange(0, std::memory_order_relaxed);
	const auto offered  = per_frame(stats.offered), refused = per_frame(stats.refused);
	const auto entries = per_frame(stats.entries), nulls = per_frame(stats.nulls);
	std::fprintf(out,
	             "  FULL_SELECTOR per frame: %.2f materialized without the GPU's selectors, %.2f had to read them | "
	             "entries offered %.1f, null %.1f | compared %llu, wrong %llu in all\n",
	             offered, refused, entries, nulls, static_cast<unsigned long long>(compared),
	             static_cast<unsigned long long>(stats.wrong.load(std::memory_order_relaxed)));
	for (size_t i = 0; i < g_full_rows.size(); ++i) {
		auto&                                          rows = g_full_rows[i];
		std::array<double, FullRowStats::RefusalCount> refusals {};
		std::ranges::transform(rows.refused, refusals.begin(), per_frame);
		std::fprintf(out,
		             "  FULL_ROWS 0x%016llx per frame: %.2f without reading, %.2f had to read (table %.2f, group "
		             "%.2f, unmapped %.2f, texture %.2f, other %.2f) | rows %.1f, tables of 0 rows %.2f | cost: "
		             "ranges for writing %.1f, own barriers for them %.2f, guest faults in them %.2f\n",
		             static_cast<unsigned long long>(g_full_row_shaders[i]), per_frame(rows.offered),
		             std::accumulate(refusals.begin(), refusals.end(), 0.0), refusals[FullRowStats::Table],
		             refusals[FullRowStats::Group], refusals[FullRowStats::Unmapped],
		             refusals[FullRowStats::Texture], refusals[FullRowStats::Other], per_frame(rows.rows),
		             per_frame(rows.empty), per_frame(rows.written), per_frame(rows.barriers),
		             per_frame(rows.faults));
	}
}

static bool Materialize(const ResourcePlan& program, const SrtRuntime& runtime,
                        ResourceSnapshot& snapshot, ResourceSpecialization& specialization) {
	for (auto& keys: PlanScratch(program).selector_keys) {
		keys.resolved = false;
		keys.offered.reset();
	}
	if (!program.resource_tracking_complete) return false;
	const auto uses_workgroup_count = [](const DescriptorSource& source) {
		return source.indirect_descriptor && source.indirect_descriptor->workgroup_axis != UINT32_MAX;
	};
	const bool capture_reads = program.capture_specialization_reads || !program.source_reads.empty() ||
	    (runtime.indirect_args_address != 0u &&
	     std::ranges::any_of(program.descriptor_sources, uses_workgroup_count));
	auto& reads = snapshot.specialization_reads;
	reads = program.source_reads;
	static const bool gpu_words = [] {
		const auto* value = std::getenv("KYTY_GPU_SRT");
		return value == nullptr || value[0] != '0';
	}();
	snapshot.gpu_srt_words.clear();
	if (!WalkSrt(program, runtime, snapshot.flattened_srt, capture_reads ? &reads : nullptr,
	             gpu_words ? &snapshot.gpu_srt_words : nullptr)) {
		return SpecializationFail(fmt::format("SRT refresh complete={} reads={} user_data={}",
		    program.srt_plan_complete, program.srt_reads.size(), runtime.user_data.size()));
	}
	SrtReadCapture capture {runtime, reads};
	auto observed = capture_reads ? capture.ObservedRuntime() : runtime;
	if (t_offers_all_keys && FullRows(program.shader_hash) != nullptr) [[unlikely]] {
		for (uint32_t source = 0; source < program.descriptor_sources.size(); ++source) {
			const auto& descriptor = program.descriptor_sources[source];
			if (!WalkedActive(program, source) || !uses_workgroup_count(descriptor)) continue;
			const auto offered = OfferedKeys(program, *descriptor.indirect_descriptor);
			if (offered) {
				// The tables of a group share their keys.
				auto& known = PlanScratch(program).selector_keys[program.selector_groups[source]].offered;
				if (!known) known = offered;
				if (known == offered) continue;
			}
			t_refusal = offered ? FullRowStats::Group : FullRowStats::Table;
			DescriptorValue table;
			(void)WalkedDescriptor(program, descriptor.indirect_descriptor->table_source, table);
			return SpecializationFail(fmt::format("the table {:08x},{:08x},{:08x},{:08x} has {}",
			    table.dwords[0], table.dwords[1], table.dwords[2], table.dwords[3],
			    offered ? "other rows than one with the same keys" : "rows that cannot be offered"));
		}
	}
	std::array<uint32_t, 3> workgroup_counts {};
	if (runtime.indirect_args_address != 0u) {
		for (uint32_t source = 0; source < program.descriptor_sources.size(); ++source) {
			if (!WalkedActive(program, source) ||
			    !uses_workgroup_count(program.descriptor_sources[source]) ||
			    (FullSelectorMode(program.shader_hash) != 2 &&
			     OfferedKeys(program, *program.descriptor_sources[source].indirect_descriptor))) continue;
			if ((runtime.indirect_args_address & 3u) != 0u ||
			    !ReadTable(runtime.indirect_args_address, sizeof(workgroup_counts), 0u,
			               observed, workgroup_counts)) return false;
			for (uint32_t axis = 0; axis < 3u; ++axis) {
				const auto size = runtime.indirect_group_size[axis];
				workgroup_counts[axis] = workgroup_counts[axis] / size + (workgroup_counts[axis] % size != 0u);
			}
			observed.workgroup_counts = workgroup_counts;
			break;
		}
	}
	snapshot.uniform_fill = {};
	const auto& fill = program.uniform_fill;
	auto words = fill.fill.words;
	std::array<uint32_t, 4> stored {};
	// A fill whose value or size the GPU wrote runs as an ordinary dispatch.
	const bool fill_known = std::erase_if(snapshot.gpu_srt_words, [](const auto& word) {
		return word.first == UINT32_MAX;
	}) == 0u;
	bool uniform_fill = words != 0 && fill_known;
	if (uniform_fill && !fill.pattern_size.IsEmpty())
		uniform_fill = WalkedValue(program, fill.pattern_size, words) && words >= 1 && words <= 4;
	uint32_t elements = 0;
	if (uniform_fill && !fill.element_count.IsEmpty())
		uniform_fill = WalkedValue(program, fill.element_count, elements) && elements != 0;
	for (uint32_t i = 0; i < words && uniform_fill; ++i) {
		uniform_fill = WalkedValue(program, fill.values[i], stored[i]) && stored[i] == stored[0];
	}
	if (uniform_fill) {
		snapshot.uniform_fill = fill.fill;
		snapshot.uniform_fill.value = stored[0];
		snapshot.uniform_fill.bounded_elements = elements;
	}
	const auto evaluate = [&](uint32_t source, DescriptorValue& value) {
		if (source >= program.descriptor_sources.size()) {
			return false;
		}
		if (WalkedActive(program, source)) {
			return WalkedDescriptor(program, source, value) ||
			    SpecializationFail(fmt::format("descriptor evaluation source={}", source));
		}
		value = {};
		value.dword_count = program.descriptor_sources[source].dword_count;
		return true;
	};
	const auto resource_failed = [&](std::string_view kind, uint32_t resource, uint32_t source,
	                                 size_t candidates) {
		return SpecializationFail(fmt::format("indirect {} resource={} source={} candidates={}",
		    kind, resource, source, candidates));
	};
	bool validate_buffer_keys = false;
	snapshot.buffers.resize(program.info.buffers.size());
	specialization.buffers.assign(program.info.buffers.size(), {});
	for (uint32_t i = 0; i < snapshot.buffers.size(); ++i) {
		const auto base_index =
		    i < program.info.buffers.size() ? i : specialization.buffers[i].indirect_root;
		if (base_index >= program.info.buffers.size()) return false;
		const auto& base = program.info.buffers[base_index];
		if (i < program.info.buffers.size()) {
			const auto* source = Source(program, base.source);
			if (source == nullptr) return false;
			if (source->indirect_descriptor.has_value()) {
				snapshot.buffers[i] = {.dword_count = 4u};
				if (WalkedActive(program, base.source)) {
					if (!MaterializeIndirectDescriptor(
					        program, base.source, i, 4u, 4u, observed, snapshot,
					        snapshot.buffers, specialization.buffers,
					        [&](DescriptorValue& value) {
						        return NormalizeIndirectBuffer(
						            value, source->indirect_descriptor->indexed, base);
					        }, &validate_buffer_keys))
						return resource_failed("buffer", i, base.source, snapshot.buffers.size());
				}
			} else if (!evaluate(base.source, snapshot.buffers[i])) {
				return false;
			}
		}
		auto&                descriptor_value = snapshot.buffers[i];
		ShaderBufferResource descriptor;
		if (!DecodeBufferDescriptor(descriptor_value, descriptor)) {
			return SpecializationFail(fmt::format("buffer descriptor {} has invalid width", i));
		}
		if (descriptor.Type() != 0) {
			descriptor_value.dwords.fill(0);
			descriptor = {};
		}
		auto       packed_stride = descriptor.PackedStride();
		const auto stride        = packed_stride & 0x3fffu;
		const bool swizzle       = stride != 0u && ((packed_stride >> 14u) & 1u) != 0u;
		if (stride == 0u) {
			packed_stride &= ~((1u << 14u) | (3u << 16u));
		} else if (!swizzle) {
			packed_stride &= ~(3u << 16u);
		}
		auto& buffer         = specialization.buffers[i];
		buffer.packed_stride = packed_stride;
		buffer.descriptor_format =
		    base.formatted ? descriptor.Format() : Prospero::BufferFormat::kInvalid;
		buffer.descriptor_swizzle = base.formatted ? descriptor.DstSelXYZW() : DstSel(4, 5, 6, 7);
		buffer.zero_stride_oob    = descriptor.OutOfBounds() == 0u && stride == 0u;
		buffer.scalar_empty       = base.scalar && descriptor.GetSize() == 0u;
	}
	if (validate_buffer_keys) {
		// Only the resolved destinations can write. Check after all indirect children exist.
		for (uint32_t i = 0; i < snapshot.buffers.size(); ++i) {
			const auto root = i < program.info.buffers.size() ? i : specialization.buffers[i].indirect_root;
			const auto& resource = program.info.buffers[root];
			if (resource.written && BufferWriteOverlaps(resource, snapshot.buffers[i], reads))
				return SpecializationFail("buffer write overlaps its descriptor selection");
		}
	}
	snapshot.images.resize(program.info.images.size());
	specialization.images.resize(program.info.images.size());
	for (uint32_t i = 0; i < program.info.images.size(); ++i) {
		const auto& image = program.info.images[i];
		specialization.images[i] = {
		    .numeric_class = image.numeric_class,
		    .dimension = image.dimension,
		    .mip_count = image.mip_count,
		    .conversion_format = image.conversion_format,
		    .shader_swizzle = image.shader_swizzle,
		    .indirect_root = image.indirect_root,
		    .indirect_mapping_offset = image.indirect_mapping_offset,
		    .indirect_search_iterations = image.indirect_search_iterations,
		    .cube = image.cube,
		};
		const auto* source = Source(program, image.source);
		if (source == nullptr) {
			return false;
		}
		if (source->indirect_descriptor.has_value()) {
			snapshot.images[i] = {.dword_count = 8u};
			if (!WalkedActive(program, image.source) || !WalkedImageActive(program, i)) {
				continue;
			}
			const auto& indirect = *source->indirect_descriptor;
			const bool bounded_table = IsBoundedDescriptorTable(program, indirect);
			if (!MaterializeIndirectDescriptor(
			        program, image.source, i, 8u, image.r128 ? 4u : 8u, observed, snapshot, snapshot.images,
			        specialization.images, [&](DescriptorValue& value) {
				        // A broad heap also contains resources for other typed image operations.
				        // A sample of a T# whose channels all select 0 reads 0 at any address.
				        if (NullImageDescriptor(value) || !ValidImageDescriptor(value, image.r128) ||
				            (image.sample_access_only && !image.depth_compare &&
				             DescriptorImageSwizzle(value) == 0u) ||
				            (bounded_table && DescriptorDimension(value, image.dimension) != image.dimension))
					        value.dwords.fill(0u);
				        else if (UnusableImageFormat(image, value, true)) [[unlikely]]
					        ReplaceBadTexture(program, i, value, UnusableFormat);
				        return true;
			        })) {
				return resource_failed("image", i, image.source, snapshot.images.size());
			}
		} else {
			if (!evaluate(image.source, snapshot.images[i])) {
				return false;
			}
			// An image listed only by unreached blocks reads zero, not its source's descriptor.
			if (!WalkedImageActive(program, i) ||
			    !ValidImageDescriptor(snapshot.images[i], image.r128)) {
				snapshot.images[i].dwords.fill(0);
			}
			if (!NullImageDescriptor(snapshot.images[i]) &&
			    UnusableImageFormat(image, snapshot.images[i], false)) [[unlikely]] {
				ReplaceBadTexture(program, i, snapshot.images[i], UnusableFormat);
			}
		}
	}
	snapshot.samplers.resize(program.info.samplers.size());
	specialization.samplers.assign(program.info.samplers.size(), {});
	for (uint32_t i = 0; i < snapshot.samplers.size(); ++i) {
		const auto base_index =
		    i < program.info.samplers.size() ? i : specialization.samplers[i].indirect_root;
		if (base_index >= program.info.samplers.size()) return false;
		if (i < program.info.samplers.size()) {
			auto source = program.info.samplers[i].source;
			const auto* descriptor = Source(program, source);
			if (descriptor == nullptr) return false;
			const auto* indirect = descriptor->indirect_descriptor ? &*descriptor->indirect_descriptor : nullptr;
			if (indirect != nullptr && indirect->sources.empty()) {
				snapshot.samplers[i] = {.dword_count = 4u};
				if (WalkedActive(program, source) && !MaterializeIndirectDescriptor(
				        program, source, i, 4u, 4u, observed, snapshot, snapshot.samplers,
				        specialization.samplers,
				        [](DescriptorValue&) { return true; }))
					return resource_failed("sampler", i, source, snapshot.samplers.size());
			} else {
				if (indirect != nullptr) source = indirect->sources[0];
				if (!evaluate(source, snapshot.samplers[i])) return false;
			}
		}
		if (program.info.samplers[base_index].gather_lod) {
			const auto control = snapshot.samplers[i].dwords[2];
			const auto filter = (control >> 26u) & 3u;
			const auto perf_mip = (snapshot.samplers[i].dwords[1] >> 24u) & 15u;
			// MipNone always selects the base level. Point/linear selection requires zero
			// primary/secondary bias; linear mip snapping is not implemented.
			if (filter > 2u || (filter != 0u && (control & 0xfffffu) != 0u) ||
			    (filter == 2u && perf_mip != 0u)) {
				auto& words = snapshot.samplers[i].dwords;
				if (!CanReplace(program, "sampler", i, snapshot.samplers[i],
				                "the gather takes the base level")) return false;
				words[1] &= ~(15u << 24u);
				words[2] &= ~(3u << 26u | 0xfffffu);
			}
		}
	}
	snapshot.user_data.assign(runtime.user_data.begin(), runtime.user_data.end());
	return BuildResourceSpecialization(program, snapshot, specialization);
}

namespace {

constexpr auto NoRoot = BufferResource::NoIndirectBuffer;
static_assert(NoRoot == ImageResource::NoIndirectImage && NoRoot == SamplerResource::NoIndirectSampler);

// What a formatted load reads out of bounds: 1 in the channels the swizzle sets to 1, else 0.
uint32_t OutOfBoundsComponent(const ResourceSpecialization::Buffer& buffer, uint32_t component) {
	const auto info = Format::GetFormatInfo(buffer.descriptor_format);
	if (info.type == Format::ComponentType::Unknown ||
	    GetDstSel(buffer.descriptor_swizzle, component) != 1u) {
		return 0u;
	}
	return Format::FormattedConstantBits(info, Format::FormattedSourceKind::One);
}

// Whether two direct shapes of one buffer give the same results while its descriptor is empty. The
// host binds a null descriptor of 0 bytes then, which drops writes and reads 0 except in those
// constant channels.
bool SameWhenEmpty(const ResourcePlan& program, uint32_t resource,
                   const ResourceSpecialization::Buffer& lhs, const ResourceSpecialization::Buffer& rhs) {
	if (lhs.indirect_root != NoRoot || rhs.indirect_root != NoRoot) return false;
	return std::ranges::none_of(program.memory_info, [&](const MemoryInfo& memory) {
		if (memory.kind != ResourceKind::Buffer || memory.resource != resource || !memory.formatted ||
		    memory.typed) {
			return false;
		}
		const auto count = memory.data_bits == 16u ? memory.component_count : memory.data_dwords;
		for (uint32_t component = 0; component < std::min(count, 4u); ++component) {
			if (OutOfBoundsComponent(lhs, component) != OutOfBoundsComponent(rhs, component)) return true;
		}
		return false;
	});
}

// Whether only descriptors that the shader cannot tell from an empty one have this shape. With
// bounds mode 0, every vector access at zero stride is out of bounds.
bool EmptyShape(const BufferResource& resource, const ResourceSpecialization::Buffer& buffer) {
	return buffer.scalar_empty || (buffer.zero_stride_oob && !resource.scalar && !resource.written);
}

bool EmptyDescriptor(const ResourcePlan& program, uint32_t resource,
                     const ResourceSnapshot& snapshot) {
	ShaderBufferResource descriptor;
	return DecodeBufferDescriptor(snapshot.buffers[resource], descriptor) &&
	       (descriptor.Base48() == 0u ||
	        BufferBindingSize(program.info.buffers[resource], descriptor) == 0u);
}

bool EmptyBuffer(const ResourcePlan& program, uint32_t resource,
                 const ResourceSpecialization::Buffer& shape, const ResourceSnapshot* snapshot) {
	return EmptyShape(program.info.buffers[resource], shape) ||
	       (snapshot != nullptr && EmptyDescriptor(program, resource, *snapshot));
}

// Whether the stride is nothing but the factor of the index: no swizzle, no thread id, and no
// check against the records of an indexed table.
bool PlainStride(const ResourcePlan& program, uint32_t resource,
                 const ResourceSpecialization::Buffer& buffer) {
	const auto* source = Source(program, program.info.buffers[resource].source);
	return source != nullptr && !source->indirect_descriptor && buffer.indirect_root == NoRoot &&
	       !buffer.zero_stride_oob && !buffer.scalar_empty &&
	       ((buffer.packed_stride & ~0x3fffu) == 0u || buffer.packed_stride == BufferResource::RuntimeStride);
}

bool EqualExceptStride(ResourceSpecialization::Buffer lhs, const ResourceSpecialization::Buffer& rhs) {
	lhs.packed_stride = rhs.packed_stride;
	return lhs == rhs;
}

// Whether a module reads the same from a table whose keys lie elsewhere. A key search that is done
// no longer changes its bounds, so more steps than a table needs find the same entry.
template <typename T> bool ServesShape(T compiled, const T& wanted) {
	compiled.indirect_mapping_offset = wanted.indirect_mapping_offset;
	if (wanted.indirect_search_iterations != 0u &&
	    compiled.indirect_search_iterations > wanted.indirect_search_iterations)
		compiled.indirect_search_iterations = wanted.indirect_search_iterations;
	return compiled == wanted;
}

// The stride of the buffer that Ghost of Yotei binds in place of a missing one.
constexpr uint32_t StandInStride = 8u;

bool EitherDimension(const ResourceSpecialization::Image& image) {
	return image.indirect_search_iterations == ImageResource::EitherDimension;
}

// Whether a vertex program's image can be bound as both 2D and 3D: a direct one that the program
// samples as 3D, whose first two coordinates a 2D image reads.
bool TakesEitherDimension(const ResourcePlan& program, uint32_t resource,
                          const ResourceSpecialization::Image& image) {
	using Dimension  = Decoder::ImageDimension;
	const auto& base = program.info.images[resource];
	const auto* source = Source(program, base.source);
	return program.stage == ShaderType::Vertex && source != nullptr && !source->indirect_descriptor &&
	       image.indirect_root == NoRoot && base.dimension == Dimension::Dim3D &&
	       base.resource_class == ImageResourceClass::Sampled && base.mip_mode != ImageMipMode::Dynamic &&
	       (image.dimension == Dimension::Dim2D || image.dimension == Dimension::Dim3D) && !image.cube &&
	       !image.fmask && OnlyCoordinates(program, resource);
}

// Whether a module that selects from an image table serves a descriptor that needs none: without
// keys, every selection takes the root. An image bound as either dimension serves both.
bool ServesDirectImage(const ResourceSpecialization::Image& compiled,
                       const ResourceSpecialization::Image& wanted, uint32_t root,
                       const ResourceSnapshot* snapshot) {
	if (compiled.indirect_root != root || compiled.heap || wanted.indirect_root != NoRoot) return false;
	auto shape = compiled;
	if (EitherDimension(compiled) && wanted.dimension == Decoder::ImageDimension::Dim3D)
		shape.dimension = wanted.dimension;
	shape.indirect_root = NoRoot;
	shape.indirect_mapping_offset = shape.indirect_search_iterations = 0u;
	// A direct image omits a swizzle that only fills the channels its format lacks.
	if (snapshot != nullptr && !NullImageDescriptor(snapshot->images[root]) &&
	    shape.shader_swizzle == DescriptorImageSwizzle(snapshot->images[root]))
		shape.shader_swizzle = wanted.shader_swizzle;
	return shape == wanted;
}

// The children of each root, in the order their ordinals count them.
class Children {
public:
	[[nodiscard]] size_t                    size() const noexcept { return m_ends.size(); }
	[[nodiscard]] std::span<const uint32_t> operator[](size_t root) const noexcept {
		const auto begin = root == 0u ? 0u : m_ends[root - 1u];
		return std::span {m_children}.subspan(begin, m_ends[root] - begin);
	}

	std::vector<uint32_t> m_ends; // Of each root's part of the children.
	std::vector<uint32_t> m_children;
};

template <typename T>
Children TableChildren(const std::vector<T>& resources, size_t roots) {
	Children children;
	auto&    ends = children.m_ends;
	ends.resize(roots);
	children.m_children.resize(resources.size() - std::min(roots, resources.size()));
	for (size_t i = roots; i < resources.size(); ++i) ends[resources[i].indirect_root]++;
	std::exclusive_scan(ends.begin(), ends.end(), ends.begin(), 0u);
	for (auto i = static_cast<uint32_t>(roots); i < resources.size(); ++i) {
		children.m_children[ends[resources[i].indirect_root]++] = i;
	}
	return children;
}

// Whether null entries may follow a table's own.
bool CanPad(const ResourceSpecialization::Buffer&) {
	return true;
}
bool CanPad(const ResourceSpecialization::Sampler&) {
	return true;
}
// A heap's entries are its kinds, and either dimension has one.
bool CanPad(const ResourceSpecialization::Image& root) {
	return !root.heap && !EitherDimension(root);
}

// The entries of a table that one access of the shader serves alike.
template <typename T> struct ChildKind {
	const T* shape;
	size_t   count;
};

template <typename T> ChildKind<T>& KindOf(std::vector<ChildKind<T>>& kinds, const T& shape) {
	const auto found = std::ranges::find_if(
	    kinds, [&](const ChildKind<T>& kind) { return ServesShape(*kind.shape, shape); });
	return found != kinds.end() ? *found : kinds.emplace_back(&shape, 0u);
}

// Finds an entry of the compiled tables for each wanted one. Which textures a table holds changes
// all the time, and with it the order of their kinds, so a module needs enough entries of each kind
// in any order. For each root, places gets the ordinals that take the place of 1, 2 and so on.
template <typename T>
bool PlaceChildren(const std::vector<T>& compiled, const std::vector<T>& wanted, size_t roots,
                   std::vector<std::vector<uint32_t>>* places = nullptr) {
	if (places != nullptr) places->assign(roots, {});
	if (compiled.size() == roots && wanted.size() == roots) return true;
	const auto ours = TableChildren(compiled, roots), needed = TableChildren(wanted, roots);
	std::vector<ChildKind<T>> kinds;
	for (uint32_t root = 0; root < roots; ++root) {
		const bool any_order = CanPad(wanted[root]);
		if (ours[root].size() < needed[root].size() ||
		    (ours[root].size() != needed[root].size() && !any_order)) return false;
		kinds.clear();
		size_t next = 0;
		for (const auto child: needed[root]) {
			// Entries of its kind before this one are taken.
			auto& at = any_order ? KindOf(kinds, wanted[child]).count : next;
			while (any_order && at < ours[root].size() && !ServesShape(compiled[ours[root][at]], wanted[child])) ++at;
			if (at == ours[root].size() || !ServesShape(compiled[ours[root][at]], wanted[child])) return false;
			++at;
			if (places != nullptr) (*places)[root].push_back(static_cast<uint32_t>(at));
		}
	}
	return true;
}

// An indirect table's keys in the flattened words.
struct TableKeys {
	uint32_t kind; // 0 buffer, 1 image, 2 sampler.
	uint32_t root;
	uint32_t offset;
	uint32_t length; // NoRoot if unknown.
};

// The tables in the order materialization appends their keys. Without the size of the flattened
// words, the last one's length follows from its search steps.
std::vector<TableKeys> Tables(const ResourcePlan& program, const ResourceSpecialization& specialization,
                              uint32_t flat_size) {
	std::vector<TableKeys> tables;
	uint32_t               last_bound = NoRoot;
	const auto             add = [&](uint32_t kind, const auto& resources, size_t roots) {
		for (uint32_t i = 0; i < roots; ++i) {
			const auto& root = resources[i];
			if (root.indirect_root != i) continue;
			if (!tables.empty()) tables.back().length = root.indirect_mapping_offset - tables.back().offset;
			tables.push_back({kind, i, root.indirect_mapping_offset, NoRoot});
			const auto steps = root.indirect_search_iterations;
			last_bound       = steps == 0u || steps >= 31u ? NoRoot : (2u << steps) - 1u;
			if constexpr (requires { root.heap; }) {
				if (root.heap) last_bound = 3u;
				if (EitherDimension(root)) last_bound = 1u;
			}
		}
	};
	add(0u, specialization.buffers, program.info.buffers.size());
	add(1u, specialization.images, program.info.images.size());
	add(2u, specialization.samplers, program.info.samplers.size());
	if (!tables.empty()) {
		tables.back().length = flat_size != NoRoot ? flat_size - tables.back().offset : last_bound;
	}
	return tables;
}

const TableKeys* FindTable(const std::vector<TableKeys>& tables, const TableKeys& table) {
	const auto found = std::ranges::find_if(
	    tables, [&](const TableKeys& other) { return other.kind == table.kind && other.root == table.root; });
	return found == tables.end() ? nullptr : &*found;
}

uint32_t FlatSize(const ResourceSnapshot* snapshot) {
	return snapshot == nullptr ? NoRoot : static_cast<uint32_t>(snapshot->flattened_srt.size());
}

// Steps of a quarter power of two, from 16 on: a table that grows one entry at a time needs few
// modules and binds at most 15 or a quarter more descriptors than it has.
uint32_t TableCapacity(size_t count) {
	const auto step = std::max(std::bit_floor(count) / 4u, size_t {16});
	return static_cast<uint32_t>((count + step - 1u) / step * step);
}

// The same with steps of a power of two, for tables that grow all the time.
uint32_t RoomyCapacity(size_t count) {
	return static_cast<uint32_t>(std::bit_ceil(std::max(count, size_t {16})));
}

// How many words a table's keys get. The materials that a view selects from change with every place
// and are few words each, so with roomy the tables of more than a few start at 256.
uint32_t KeyCapacity(const TableKeys* table, bool roomy) {
	if (table == nullptr || table->length == NoRoot) return TableCapacity(1u);
	return roomy && table->length > 16u ? std::bit_ceil(std::max(table->length, 256u))
	                                    : TableCapacity(table->length);
}

// The group of tables that a source's table has its keys in common with, or NoRoot.
uint32_t SelectorGroup(const ResourcePlan& program, uint32_t source) {
	return source < program.selector_groups.size() ? program.selector_groups[source] : NoRoot;
}

// Image tables of one size that a program reads alike, such as those that its materials index, hold
// each other's kinds sooner or later. Gives every one of them all the kinds that fit it and the
// largest count of each. False, and nothing changes, if that binds too much. shapes keeps the new kinds.
bool ShareKinds(const ResourcePlan& program, const ResourceSpecialization& merged,
                const std::vector<TableKeys>&                             keys,
                std::vector<std::vector<ChildKind<ResourceSpecialization::Image>>>& kinds,
                std::deque<ResourceSpecialization::Image>&                shapes) {
	constexpr size_t MaxShared = 2048;
	const auto       words     = [&](uint32_t root) {
		return KeyCapacity(FindTable(keys, {.kind = 1u, .root = root}), true);
	};
	const auto alike = [&](uint32_t lhs, uint32_t rhs) {
		const auto &a = program.info.images[lhs], &b = program.info.images[rhs];
		return a.resource_class == b.resource_class && a.dimension == b.dimension &&
		       a.mip_mode == b.mip_mode && a.r128 == b.r128 && a.depth_compare == b.depth_compare &&
		       a.unfiltered_access_only == b.unfiltered_access_only && words(lhs) == words(rhs);
	};
	// What BuildResourceSpecialization asks of the entries of one table: they may differ in their
	// numeric class, but not in how a texel is unpacked or in the layout of the coordinates.
	const auto fits = [&](const ResourceSpecialization::Image& kind, uint32_t root) {
		const auto& own   = merged.images[root];
		const auto  is_2d = [](const ResourceSpecialization::Image& image) {
			return !image.cube && (image.dimension == Decoder::ImageDimension::Dim2D ||
			                       image.dimension == Decoder::ImageDimension::Dim2DArray);
		};
		return kind.conversion_format == own.conversion_format && kind.shader_swizzle == own.shader_swizzle &&
		       kind.srgb_decode == own.srgb_decode && kind.mip_count == own.mip_count && !kind.fmask &&
		       !kind.heap && ((kind.dimension == own.dimension && kind.cube == own.cube) ||
		                      (is_2d(kind) && is_2d(own)));
	};
	const auto is_table = [&](uint32_t root) {
		return merged.images[root].indirect_root == root && CanPad(merged.images[root]) &&
		       program.info.images[root].resource_class == ImageResourceClass::Sampled;
	};
	auto   shared = kinds;
	size_t total  = 0;
	for (uint32_t root = 0; root < kinds.size(); ++root) {
		for (uint32_t other = 0; other < kinds.size(); ++other) {
			if (other == root || !is_table(root) || !is_table(other) || !alike(root, other)) continue;
			for (const auto& kind: kinds[other]) {
				if (!fits(*kind.shape, root)) continue;
				auto& shape         = shapes.emplace_back(*kind.shape);
				shape.indirect_root = root;
				auto& mine          = KindOf(shared[root], shape);
				mine.count          = std::max(mine.count, kind.count);
			}
		}
		for (const auto& kind: shared[root]) total += RoomyCapacity(kind.count);
	}
	if (total > MaxShared) return false;
	kinds = std::move(shared);
	return true;
}

// An image or sampler that a program selects by material is a direct one where all materials in view
// have the same, or none. Makes it a table like the others that are searched for the same keys, which
// serves both. The null or shared descriptor stays the root, and a table without keys reads that.
void AddMaterialTables(const ResourcePlan& program, std::span<const ResourceSpecialization* const> known,
                       ResourceSpecialization&                                   merged,
                       std::vector<TableKeys>&                                   keys,
                       std::vector<std::vector<ChildKind<ResourceSpecialization::Image>>>& kinds,
                       std::deque<ResourceSpecialization::Image>&                shapes) {
	const auto& info = program.info;
	struct Searched {
		uint32_t  group;
		uint32_t  steps;
		TableKeys keys;
	};
	std::vector<Searched> searched;
	for (uint32_t i = 0; i < info.images.size(); ++i) {
		const auto& image = merged.images[i];
		const auto* table = FindTable(keys, {.kind = 1u, .root = i});
		const auto  group = SelectorGroup(program, info.images[i].source);
		if (image.indirect_root == i && CanPad(image) && image.indirect_search_iterations != 0u &&
		    table != nullptr && group != NoRoot &&
		    std::ranges::find(searched, group, &Searched::group) == searched.end())
			searched.push_back({group, image.indirect_search_iterations, *table});
	}
	const auto find = [&](uint32_t source) -> const Searched* {
		const auto group = SelectorGroup(program, source);
		const auto found = std::ranges::find(searched, group, &Searched::group);
		return group == NoRoot || found == searched.end() ? nullptr : &*found;
	};
	const auto add_keys = [&](uint32_t kind, uint32_t root, const Searched& like) {
		if (FindTable(keys, {.kind = kind, .root = root}) == nullptr)
			keys.push_back({kind, root, like.keys.offset, like.keys.length});
	};
	for (uint32_t i = 0; i < info.images.size(); ++i) {
		auto&       image = merged.images[i];
		const auto& base  = info.images[i];
		const auto* like  = find(base.source);
		// Only samples select, and packed UNorm textures are sampled directly.
		if (like == nullptr || image.indirect_root != NoRoot || image.heap || image.fmask ||
		    base.resource_class != ImageResourceClass::Sampled || !base.sample_access_only ||
		    base.mip_mode == ImageMipMode::Dynamic ||
		    image.conversion_format != Prospero::BufferFormat::kInvalid)
			continue;
		image.indirect_root = i;
		kinds[i].push_back({&shapes.emplace_back(image), 1u});
		image.indirect_search_iterations = like->steps;
		add_keys(1u, i, *like);
	}
	// A table holds one kind of sampler. Its spare entries repeat the root, see FitSnapshot.
	constexpr size_t MinSamplers = 4;
	const auto       roots       = info.samplers.size();
	auto             samplers    = std::vector(merged.samplers.begin(), merged.samplers.begin() + roots);
	const auto       children    = TableChildren(merged.samplers, roots);
	for (uint32_t i = 0; i < roots; ++i) {
		auto&       sampler = samplers[i];
		const auto* like    = find(info.samplers[i].source);
		const bool  one_kind = std::ranges::all_of(children[i], [&](uint32_t child) {
			return merged.samplers[child].force_unnormalized == sampler.force_unnormalized;
		});
		if (like != nullptr && one_kind && (sampler.indirect_root == NoRoot || sampler.indirect_search_iterations != 0u)) {
			auto entry          = sampler;
			entry.indirect_root = i;
			entry.indirect_mapping_offset = entry.indirect_search_iterations = 0u;
			sampler.indirect_root              = i;
			sampler.indirect_search_iterations = std::max(sampler.indirect_search_iterations, like->steps);
			add_keys(2u, i, *like);
			size_t count = std::max(children[i].size(), MinSamplers);
			for (const auto* other: known) {
				if (other->samplers.size() >= roots)
					count = std::max(count, TableChildren(other->samplers, roots)[i].size());
			}
			samplers.insert(samplers.end(), std::bit_ceil(count), entry);
		} else {
			for (const auto child: children[i]) samplers.push_back(merged.samplers[child]);
		}
	}
	merged.samplers = std::move(samplers);
}

// Whether a module that selects from a sampler table serves a program's sampler that needs none.
bool ServesDirectSampler(const ResourceSpecialization::Sampler& compiled,
                         const ResourceSpecialization::Sampler& wanted, uint32_t root) {
	return compiled.indirect_root == root && wanted.indirect_root == NoRoot &&
	       compiled.force_unnormalized == wanted.force_unnormalized;
}

} // namespace

uint64_t HashSpecialization(const ResourceSpecialization& specialization) {
	const auto& [buffers, images, samplers] = specialization;
	constexpr size_t BufferWords = 8, ImageWords = 10, SamplerWords = 4;

	static thread_local std::vector<uint32_t> words;
	words.resize(3u + buffers.size() * BufferWords + images.size() * ImageWords +
	             samplers.size() * SamplerWords);
	auto*      next = words.data();
	const auto put  = [&](auto... values) { ((*next++ = static_cast<uint32_t>(values)), ...); };
	put(buffers.size(), images.size(), samplers.size());
	// Field by field: padding differs, and a new field does not compile here.
	for (const auto& [stride, format, swizzle, zero_stride, empty, root, offset, iterations]: buffers) {
		put(stride, format, swizzle, zero_stride, empty, root, offset, iterations);
	}
	for (const auto& [numeric_class, dimension, mips, conversion, swizzle, srgb, root, offset, iterations,
	                  cube, skip_degamma, fmask, heap]: images) {
		put(numeric_class, dimension, mips, conversion, swizzle, srgb, root, offset, iterations,
		    uint32_t {cube} | uint32_t {skip_degamma} << 1u | uint32_t {fmask} << 2u |
		        uint32_t {heap} << 3u);
	}
	for (const auto& [root, offset, iterations, unnormalized]: samplers) {
		put(root, offset, iterations, unnormalized);
	}
	EXIT_IF(next != words.data() + words.size());
	return XXH3_64bits(words.data(), words.size() * sizeof(uint32_t));
}

bool ServesSpecialization(const ResourcePlan& program, const ResourceSpecialization& compiled,
                          const ResourceSpecialization& wanted, const ResourceSnapshot* snapshot) {
	const auto& info = program.info;
	if (compiled.buffers.size() < wanted.buffers.size() || compiled.images.size() < wanted.images.size() ||
	    wanted.buffers.size() < info.buffers.size() || wanted.images.size() < info.images.size() ||
	    compiled.samplers.size() < wanted.samplers.size() || wanted.samplers.size() < info.samplers.size()) {
		return false;
	}
	for (uint32_t i = 0; i < info.samplers.size(); ++i) {
		if (!ServesShape(compiled.samplers[i], wanted.samplers[i]) &&
		    !ServesDirectSampler(compiled.samplers[i], wanted.samplers[i], i)) return false;
	}
	for (uint32_t i = 0; i < info.buffers.size(); ++i) {
		const auto &ours = compiled.buffers[i], &needed = wanted.buffers[i];
		if (!ServesShape(ours, needed) &&
		    !(ours.packed_stride == BufferResource::RuntimeStride && PlainStride(program, i, needed) &&
		      EqualExceptStride(ours, needed)) &&
		    !(EmptyBuffer(program, i, needed, snapshot) && SameWhenEmpty(program, i, ours, needed))) return false;
	}
	for (uint32_t i = 0; i < info.images.size(); ++i) {
		if (!ServesShape(compiled.images[i], wanted.images[i]) &&
		    !ServesDirectImage(compiled.images[i], wanted.images[i], i, snapshot)) return false;
	}
	if (!PlaceChildren(compiled.buffers, wanted.buffers, info.buffers.size()) ||
	    !PlaceChildren(compiled.images, wanted.images, info.images.size()) ||
	    !PlaceChildren(compiled.samplers, wanted.samplers, info.samplers.size())) return false;
	// FMASK images leave the snapshot, whose entries then no longer match the specialization's.
	if (std::ranges::any_of(wanted.images, &ResourceSpecialization::Image::fmask) &&
	    !std::ranges::equal(compiled.images, wanted.images, ServesShape<ResourceSpecialization::Image>)) return false;
	// Each table's keys must fit before the next table's, and none may reach the words before them.
	const auto ours   = Tables(program, compiled, NoRoot);
	const auto needed = Tables(program, wanted, FlatSize(snapshot));
	const auto fixed  = needed.empty() ? FlatSize(snapshot) : needed.front().offset;
	for (size_t i = 0; i < ours.size(); ++i) {
		const auto room = i + 1u < ours.size() ? ours[i + 1u].offset - ours[i].offset : NoRoot;
		if (i + 1u < ours.size() && ours[i + 1u].offset < ours[i].offset) return false;
		if (fixed != NoRoot && ours[i].offset < fixed) return false;
		const auto* table = FindTable(needed, ours[i]);
		if (table != nullptr && room != NoRoot && table->length > room) return false;
	}
	return true;
}

void ServingInputs(const ResourcePlan& program, const ResourceSnapshot& snapshot,
                   std::vector<uint32_t>& inputs) {
	inputs.clear();
	inputs.push_back(FlatSize(&snapshot));
	for (uint32_t i = 0; i < program.info.buffers.size(); ++i) {
		inputs.push_back(EmptyDescriptor(program, i, snapshot) ? 1u : 0u);
	}
	// FMASK images leave the snapshot.
	const auto images = std::min(program.info.images.size(), snapshot.images.size());
	for (const auto& image: std::span(snapshot.images).first(images)) {
		inputs.push_back(NullImageDescriptor(image) ? NoRoot : DescriptorImageSwizzle(image));
	}
}

void FitSnapshot(const ResourcePlan& program, const ResourceSpecialization& compiled,
                 const ResourceSpecialization& wanted, ResourceSnapshot& snapshot) {
	// A zero stride would leave the buffer bound, but reads through another shape must miss it.
	for (uint32_t i = 0; i < program.info.buffers.size(); ++i) {
		if (compiled.buffers[i] != wanted.buffers[i] && EmptyShape(program.info.buffers[i], wanted.buffers[i]))
			snapshot.buffers[i] = {.dword_count = 4u};
	}
	// Ordinals index a root's own children. The entries left over are null, and no key maps to them.
	const auto place = [](const auto& ours, const auto& needed, size_t roots, uint32_t dwords,
	                      std::vector<DescriptorValue>& descriptors) {
		std::vector<std::vector<uint32_t>> places;
		EXIT_IF(!PlaceChildren(ours, needed, roots, &places));
		bool moved = false;
		for (const auto& ordinals: places) {
			for (size_t i = 0; i < ordinals.size(); ++i) moved |= ordinals[i] != i + 1u;
		}
		if (!moved) places.clear();
		if (!moved && ours.size() == needed.size()) return places;
		const auto to = TableChildren(ours, roots), from = TableChildren(needed, roots);
		std::vector<DescriptorValue> placed(ours.size(), DescriptorValue {.dword_count = dwords});
		std::copy_n(descriptors.begin(), roots, placed.begin());
		// There is no null sampler, so those repeat their root.
		if constexpr (std::is_same_v<decltype(ours), const std::vector<ResourceSpecialization::Sampler>&>) {
			for (size_t i = roots; i < ours.size(); ++i) placed[i] = descriptors[ours[i].indirect_root];
		}
		for (size_t root = 0; root < roots; ++root) {
			for (size_t i = 0; i < from[root].size(); ++i)
				placed[to[root][moved ? places[root][i] - 1u : i]] = descriptors[from[root][i]];
		}
		descriptors = std::move(placed);
		return places;
	};
	const std::array places {
	    place(compiled.buffers, wanted.buffers, program.info.buffers.size(), 4u, snapshot.buffers),
	    place(compiled.images, wanted.images, program.info.images.size(), 8u, snapshot.images),
	    place(compiled.samplers, wanted.samplers, program.info.samplers.size(), 4u, snapshot.samplers)};
	auto&      flat   = snapshot.flattened_srt;
	const auto ours   = Tables(program, compiled, NoRoot);
	const auto needed = Tables(program, wanted, FlatSize(&snapshot));
	if (places[0].empty() && places[1].empty() && places[2].empty() &&
	    std::ranges::equal(ours, needed, [](const TableKeys& lhs, const TableKeys& rhs) {
		    return lhs.kind == rhs.kind && lhs.root == rhs.root && lhs.offset == rhs.offset;
	    })) return;
	// Zeros fill the gaps, so a table without keys counts none.
	const auto old = flat;
	if (!needed.empty()) flat.resize(needed.front().offset);
	for (const auto& table: ours) {
		const auto* keys = FindTable(needed, table);
		flat.resize(std::max<size_t>(flat.size(), table.offset + (keys != nullptr ? keys->length : 2u)), 0u);
		if (keys == nullptr) continue;
		std::copy_n(old.begin() + keys->offset, keys->length, flat.begin() + table.offset);
		// The words of an image heap are its slot count and slot address.
		if ((table.kind == 1u && wanted.images[table.root].heap) ||
		    places[table.kind].empty() || places[table.kind][table.root].empty()) continue;
		// A searched table maps each key to an ordinal, a dense one holds only the ordinals.
		const bool dense = (table.kind == 0u   ? wanted.buffers[table.root].indirect_search_iterations
		                    : table.kind == 1u ? wanted.images[table.root].indirect_search_iterations
		                                       : wanted.samplers[table.root].indirect_search_iterations) == 0u;
		const uint32_t step = dense ? 1u : 2u;
		for (uint32_t key = 0; key < flat[table.offset]; ++key) {
			auto& ordinal = flat[table.offset + (key + 1u) * step];
			if (ordinal != 0u) ordinal = places[table.kind][table.root][ordinal - 1u];
		}
	}
	for (uint32_t i = 0; i < program.info.images.size(); ++i) {
		if (!EitherDimension(compiled.images[i]) || EitherDimension(wanted.images[i])) continue;
		// The dimension that is not read stays null.
		const bool volume = wanted.images[i].dimension == Decoder::ImageDimension::Dim3D;
		flat[compiled.images[i].indirect_mapping_offset] = volume ? 1u : 0u;
		if (volume) {
			const auto child = TableChildren(compiled.images, program.info.images.size())[i].front();
			std::swap(snapshot.images[i], snapshot.images[child]);
		}
	}
}

void MergeSpecializations(const ResourcePlan& program,
                          std::span<const ResourceSpecialization* const> known,
                          const ResourceSnapshot* snapshot, ResourceSpecialization& specialization,
                          bool stand_ins) {
	const auto& info   = program.info;
	auto        merged = specialization;
	auto        keys   = Tables(program, specialization, FlatSize(snapshot));
	const auto  count_kinds = []<typename T>(const std::vector<T>& resources, size_t roots) {
		std::vector<std::vector<ChildKind<T>>> kinds(roots);
		for (auto i = roots; i < resources.size(); ++i) KindOf(kinds[resources[i].indirect_root], resources[i]).count++;
		return kinds;
	};
	auto buffer_kinds = count_kinds(specialization.buffers, info.buffers.size());
	auto image_kinds  = count_kinds(specialization.images, info.images.size());
	// A table takes as many entries of each kind as any of the known ones has. Every access selects
	// among the kinds, so buffers, whose tables rarely mix them, take no new ones.
	const auto grow = [&]<typename T>(std::vector<T>& ours, std::vector<std::vector<ChildKind<T>>>& kinds,
	                                  const std::vector<T>& theirs) {
		constexpr bool images = std::is_same_v<T, ResourceSpecialization::Image>;
		const auto     more   = count_kinds(theirs, kinds.size());
		for (uint32_t root = 0; root < kinds.size(); ++root) {
			auto& table = ours[root];
			if constexpr (images) {
				if (kinds[root].empty() && ServesDirectImage(theirs[root], table, root, snapshot)) table = theirs[root];
			}
			const auto steps = std::max(table.indirect_search_iterations, theirs[root].indirect_search_iterations);
			auto       other = theirs[root];
			other.indirect_search_iterations = steps;
			if (table.indirect_root != root || !CanPad(table) || !ServesShape(other, table)) continue;
			if (table.indirect_search_iterations != 0u) table.indirect_search_iterations = steps;
			for (const auto& kind: more[root]) {
				if (!images && std::ranges::none_of(kinds[root], [&](const ChildKind<T>& mine) {
					    return ServesShape(*mine.shape, *kind.shape);
				    })) continue;
				auto& mine = KindOf(kinds[root], *kind.shape);
				mine.count = std::max(mine.count, kind.count);
			}
		}
	};
	for (const auto* other: known) {
		for (uint32_t i = 0; i < info.buffers.size(); ++i) {
			auto&       shape = merged.buffers[i];
			const auto& theirs = other->buffers[i];
			if (EmptyBuffer(program, i, shape, snapshot)) {
				if (!EmptyShape(info.buffers[i], theirs) && !theirs.zero_stride_oob &&
				    SameWhenEmpty(program, i, theirs, shape)) shape = theirs;
			} else if (shape.packed_stride != theirs.packed_stride && EqualExceptStride(shape, theirs) &&
			           PlainStride(program, i, shape) && PlainStride(program, i, theirs)) {
				shape.packed_stride = BufferResource::RuntimeStride;
			}
		}
		grow(merged.buffers, buffer_kinds, other->buffers);
		grow(merged.images, image_kinds, other->images);
		for (const auto& table: Tables(program, *other, NoRoot)) {
			const auto found = std::ranges::find_if(keys, [&](const TableKeys& mine) {
				return mine.kind == table.kind && mine.root == table.root;
			});
			if (found == keys.end()) keys.push_back(table);
			else if (found->length == NoRoot) found->length = table.length;
			else if (table.length != NoRoot) found->length = std::max(found->length, table.length);
		}
	}
	if (stand_ins) {
		for (uint32_t i = 0; i < info.buffers.size(); ++i) {
			auto& buffer = merged.buffers[i];
			if (buffer.packed_stride == StandInStride && PlainStride(program, i, buffer))
				buffer.packed_stride = BufferResource::RuntimeStride;
		}
	}
	for (uint32_t i = 0; i < info.images.size(); ++i) {
		auto& image = merged.images[i];
		if (!TakesEitherDimension(program, i, image)) continue;
		auto other      = image;
		other.dimension = image.dimension == Decoder::ImageDimension::Dim2D ? Decoder::ImageDimension::Dim3D
		                                                                    : Decoder::ImageDimension::Dim2D;
		if (!stand_ins && std::ranges::none_of(known, [&](const auto* variant) { return variant->images[i] == other; }))
			continue;
		image.dimension                  = Decoder::ImageDimension::Dim2D;
		image.indirect_root              = i;
		image.indirect_search_iterations = ImageResource::EitherDimension;
	}
	if (known.empty() && merged == specialization) return;
	std::deque<ResourceSpecialization::Image> shapes;
	if (stand_ins) AddMaterialTables(program, known, merged, keys, image_kinds, shapes);
	const bool roomy = stand_ins && ShareKinds(program, merged, keys, image_kinds, shapes);
	const auto pad = [&](auto& ours, const auto& kinds) {
		constexpr bool images = std::is_same_v<decltype(ours), std::vector<ResourceSpecialization::Image>&>;
		ours.resize(kinds.size());
		for (uint32_t root = 0; root < kinds.size(); ++root) {
			if constexpr (requires { ours[root].heap; }) {
				if (EitherDimension(ours[root])) {
					auto volume      = ours[root];
					volume.dimension = Decoder::ImageDimension::Dim3D;
					volume.indirect_mapping_offset = volume.indirect_search_iterations = 0u;
					ours.push_back(volume);
					continue;
				}
			}
			for (const auto& kind: kinds[root]) {
				const auto room = images && roomy ? RoomyCapacity(kind.count) : TableCapacity(kind.count);
				ours.insert(ours.end(), CanPad(ours[root]) ? room : kind.count, *kind.shape);
			}
		}
	};
	pad(merged.buffers, buffer_kinds);
	if (std::ranges::none_of(merged.images, &ResourceSpecialization::Image::fmask)) pad(merged.images, image_kinds);
	// The keys need the same room, and a search enough steps for it.
	// Tables follow the words that the program reads itself.
	uint32_t next = keys.empty() ? static_cast<uint32_t>(program.srt_reads.size()) : NoRoot;
	for (const auto& table: keys) next = std::min(next, table.offset);
	const auto place = [&](uint32_t kind, auto& resources, size_t roots) {
		for (uint32_t i = 0; i < roots; ++i) {
			auto& root = resources[i];
			if (root.indirect_root != i) continue;
			const auto* table = FindTable(keys, {.kind = kind, .root = i});
			const auto  words = KeyCapacity(table, stand_ins && kind != 0u);
			root.indirect_mapping_offset = next;
			if (root.indirect_search_iterations != 0u)
				root.indirect_search_iterations = std::max<uint32_t>(root.indirect_search_iterations,
				                                                     std::bit_width((words - 1u) / 2u));
			next += words;
		}
	};
	place(0u, merged.buffers, info.buffers.size());
	place(1u, merged.images, info.images.size());
	place(2u, merged.samplers, info.samplers.size());
	// The entries of an image heap repeat their root's offset.
	for (auto& image: merged.images) {
		if (image.heap && image.indirect_root != NoRoot)
			image.indirect_mapping_offset = merged.images[image.indirect_root].indirect_mapping_offset;
	}
	if (ServesSpecialization(program, merged, specialization, snapshot)) specialization = std::move(merged);
}

uint32_t ImageHeapKind(const ImageResource& root, DescriptorValue& value) {
	// Mirrors BuildResourceSpecialization for sampled roots: entries it would reject, entries of
	// another dimension and entries that need shader-side conversion read as null instead of
	// failing the draw.
	const auto format = static_cast<Prospero::BufferFormat>((value.dwords[1] >> 20u) & 0x1ffu);
	const auto tile = static_cast<Prospero::TileMode>((value.dwords[3] >> 20u) & 0x1fu);
	const auto numeric_class =
	    Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	if (NullImageDescriptor(value) || !ValidImageDescriptor(value, root.r128) ||
	    DescriptorDimension(value, root.dimension) != root.dimension ||
	    Prospero::IsFmaskTextureFormat(format) || format == Prospero::BufferFormat::k11_11_10UNorm ||
	    ImageConversionFormat(format) != Prospero::BufferFormat::kInvalid ||
	    (root.unfiltered_access_only && format == Prospero::BufferFormat::k16UInt &&
	     tile == Prospero::TileMode::kDepth) ||
	    numeric_class == Prospero::TextureNumericClass::Unsupported ||
	    (root.depth_compare && numeric_class != Prospero::TextureNumericClass::Float)) {
		value.dwords.fill(0u);
		return 0u;
	}
	return 1u + static_cast<uint32_t>(numeric_class) * 2u + (DescriptorIsCube(value) ? 1u : 0u);
}

ImageResource ImageHeapResource(const ImageResource& root, uint32_t kind) {
	ImageResource resource;
	resource.resource_class         = ImageResourceClass::Sampled;
	resource.read                   = true;
	resource.heap                   = true;
	resource.dimension              = root.dimension;
	resource.unfiltered_access_only = root.unfiltered_access_only;
	resource.depth_compare          = root.depth_compare;
	resource.r128                   = root.r128;
	if (kind != 0u) {
		resource.numeric_class = static_cast<Prospero::TextureNumericClass>((kind - 1u) / 2u);
		resource.cube          = ((kind - 1u) & 1u) != 0u;
	}
	return resource;
}

void ApplyResourceSpecialization(Program& program, const ResourceSpecialization& specialization) {
	EXIT_IF(!program.resource_tracking_complete || program.shader_info_complete);
	EXIT_IF(program.info.buffers.size() > specialization.buffers.size() ||
	        program.info.images.size() > specialization.images.size() ||
	        program.info.samplers.size() > specialization.samplers.size());

	auto& buffers = program.info.buffers;
	const auto original_buffer_count = buffers.size();
	buffers.reserve(specialization.buffers.size());
	for (uint32_t index = 0; index < specialization.buffers.size(); ++index) {
		const auto& source = specialization.buffers[index];
		if (index >= buffers.size()) {
			EXIT_IF(source.indirect_root >= original_buffer_count);
			buffers.push_back(buffers[source.indirect_root]);
		}
		auto& buffer                      = buffers[index];
		buffer.packed_stride              = source.packed_stride;
		buffer.descriptor_format          = source.descriptor_format;
		buffer.descriptor_swizzle         = source.descriptor_swizzle;
		buffer.indirect_root              = source.indirect_root;
		buffer.indirect_mapping_offset    = source.indirect_mapping_offset;
		buffer.indirect_search_iterations = source.indirect_search_iterations;
		buffer.indirect_resources.clear();
	}
	for (uint32_t index = 0; index < buffers.size(); ++index) {
		const auto root = buffers[index].indirect_root;
		if (root != BufferResource::NoIndirectBuffer) {
			EXIT_IF(root >= buffers.size());
			buffers[root].indirect_resources.push_back(index);
		}
	}
	auto& images = program.info.images;
	const auto original_image_count = images.size();
	images.reserve(specialization.images.size());
	for (uint32_t index = 0; index < specialization.images.size(); index++) {
		const auto& source = specialization.images[index];
		if (index >= images.size()) {
			EXIT_IF(source.indirect_root >= original_image_count);
			images.push_back(images[source.indirect_root]);
		}
		auto& image                      = images[index];
		image.numeric_class              = source.numeric_class;
		image.dimension                  = source.dimension;
		image.mip_count                  = source.mip_count;
		image.conversion_format          = source.conversion_format;
		image.shader_swizzle             = source.shader_swizzle;
		image.srgb_decode                = source.srgb_decode;
		image.indirect_root              = source.indirect_root;
		image.indirect_mapping_offset    = source.indirect_mapping_offset;
		image.indirect_search_iterations = source.indirect_search_iterations;
		image.cube                       = source.cube;
		image.skip_degamma               = source.skip_degamma;
		image.heap                       = source.heap;
		image.indirect_resources.clear();
	}
	for (uint32_t index = 0; index < images.size(); index++) {
		const auto root = images[index].indirect_root;
		if (root != ImageResource::NoIndirectImage) {
			EXIT_IF(root >= images.size());
			images[root].indirect_resources.push_back(index);
		}
	}

	auto& samplers      = program.info.samplers;
	auto& sampled_pairs = program.info.sampled_pairs;
	const auto base_sampler_count = samplers.size();
	samplers.reserve(specialization.samplers.size());
	for (uint32_t index = 0; index < specialization.samplers.size(); ++index) {
		const auto& source = specialization.samplers[index];
		if (index >= samplers.size()) {
			EXIT_IF(source.indirect_root >= base_sampler_count);
			samplers.push_back(samplers[source.indirect_root]);
			samplers.back().indirect_resources.clear();
		}
		samplers[index].indirect_root = source.indirect_root;
		samplers[index].indirect_mapping_offset = source.indirect_mapping_offset;
		samplers[index].indirect_search_iterations = source.indirect_search_iterations;
		samplers[index].force_unnormalized = source.force_unnormalized;
	}
	for (uint32_t index = 0; index < samplers.size(); ++index) {
		const auto root = samplers[index].indirect_root;
		if (root != SamplerResource::NoIndirectSampler) {
			EXIT_IF(root >= samplers.size());
			samplers[root].indirect_resources.push_back(index);
		}
	}
	SamplerPlan sampler_plan;
	EXIT_IF(!BuildSamplerPlan(program.info, sampler_plan));
	const auto original_sampler_count = samplers.size();
	samplers.reserve(sampler_plan.bindings.size());
	for (uint32_t index = 0; index < sampler_plan.bindings.size(); index++) {
		const auto& binding = sampler_plan.bindings[index];
		if (index >= original_sampler_count) {
			samplers.push_back(samplers[binding.source]);
		}
		samplers[index].snapshot_index = binding.source;
		samplers[index].force_point_filtering = binding.type == SamplerClass::Integer;
		samplers[index].integer_border        = binding.type != SamplerClass::Float;
	}
	for (uint32_t index = 0; index < sampler_plan.bindings.size(); index++) {
		const auto& binding = sampler_plan.bindings[index];
		for (auto& candidate: samplers[index].indirect_resources) {
			candidate = sampler_plan.mapping[candidate][static_cast<uint32_t>(binding.type)];
			EXIT_IF(candidate == UINT32_MAX);
		}
	}
	for (auto& pair: sampled_pairs) {
		const auto type = static_cast<uint32_t>(ClassifySampler(images[pair.image]));
		pair.sampler = sampler_plan.mapping[pair.sampler][type];
		EXIT_IF(pair.sampler == UINT32_MAX);
		samplers[pair.sampler].depth_compare |= images[pair.image].depth_compare;
		for (const auto candidate: samplers[pair.sampler].indirect_resources)
			samplers[candidate].depth_compare |= images[pair.image].depth_compare;
	}

	auto& memory_info = program.memory_info;
	// Resolve empty scalar-table words before folding the indirect descriptors that use them.
	for (auto* block: program.blocks) {
		for (auto& inst: *block) {
			if (inst.GetOpcode() != ValueOpcode::ReadConstBuffer) continue;
			const auto& memory = memory_info[inst.Flags<MemoryFlags>().index];
			// A planning-only read has no resource: it still names its scalar register.
			if (memory.kind != ResourceKind::ScalarBuffer || memory.planning_only) continue;
			EXIT_IF(memory.resource >= buffers.size());
			if (specialization.buffers[memory.resource].scalar_empty &&
			    buffers[memory.resource].indirect_root == BufferResource::NoIndirectBuffer)
				inst.ReplaceUsesWith(Value(0u));
		}
	}
	const ImageRemap image_remap(specialization);
	for (auto* block: program.blocks) {
		for (auto it = block->begin(); it != block->end(); ++it) {
			auto& inst = *it;
			if (inst.GetOpcode() == ValueOpcode::GetImageResource) {
				inst.SetFlags(image_remap[inst.Flags<uint32_t>()]);
				continue;
			}
			if (BufferAccessOf(inst.GetOpcode()) == BufferAccess::Read) {
				const auto& memory = memory_info[inst.Flags<MemoryFlags>().index];
				const bool native_oob = memory.kind == ResourceKind::Buffer &&
				    specialization.buffers[memory.resource].zero_stride_oob &&
				    buffers[memory.resource].indirect_root == BufferResource::NoIndirectBuffer;
				const bool null_indirect = memory.kind == ResourceKind::IndirectBuffer &&
				    NullBufferDescriptor(inst.Arg(0));
				if (native_oob || null_indirect) {
					// Bounds mode 0 checks offset >= stride, so zero stride
					// makes every vector read out of bounds. An all-zero V# is unbound.
					const auto count = BufferComponentCount(inst.GetOpcode());
					std::array<Value, 4> values {Value(0u), Value(0u), Value(0u), Value(0u)};
					if (native_oob && memory.formatted && !memory.typed) {
						const auto& buffer = buffers[memory.resource];
						const auto format = Format::GetFormatInfo(buffer.descriptor_format);
						const bool d16 = memory.data_bits == 16u;
						const auto components = d16 ? memory.component_count : count;
						std::array<uint32_t, 4> constants {};
						for (uint32_t component = 0; component < components; component++) {
							if (format.type == Format::ComponentType::Unknown ||
							    GetDstSel(buffer.descriptor_swizzle, component) != 1u) continue;
							auto one = Format::FormattedConstantBits(
							    format, Format::FormattedSourceKind::One);
							if (d16 && one == 0x3f800000u) one = 0x3c00u;
							constants[d16 ? component / 2u : component] |=
							    one << (d16 ? (component % 2u) * 16u : 0u);
						}
						for (uint32_t component = 0; component < count; component++) {
							if (constants[component] == 0u) continue;
							values[component] = Value(&*block->PrependNewInst(
							    it, ValueOpcode::SelectU32,
							    {inst.Arg(inst.NumArgs() - 1), Value(constants[component]), Value(0u)}));
						}
					}
					Value result = values[0];
					switch (inst.GetType()) {
						case Type::U8: result = Value(uint8_t {0}); break;
						case Type::U16: result = Value(uint16_t {0}); break;
						case Type::U32x2:
							result = Value(&*block->PrependNewInst(it, ValueOpcode::CompositeConstructU32x2,
							                                      {values[0], values[1]}));
							break;
						case Type::U32x3:
							result = Value(&*block->PrependNewInst(it, ValueOpcode::CompositeConstructU32x3,
							                                      {values[0], values[1], values[2]}));
							break;
						case Type::U32x4:
							result = Value(&*block->PrependNewInst(it, ValueOpcode::CompositeConstructU32x4,
							                                      {values[0], values[1], values[2], values[3]}));
							break;
						default: break;
					}
					inst.ReplaceUsesWith(result);
				}
				continue;
			}
			const auto image_opcode = ImageOpcodeInfoOf(inst.GetOpcode());
			if (image_opcode.access == ImageAccess::None) {
				continue;
			}
			const auto index = inst.Flags<MemoryFlags>().index;
			EXIT_IF(index >= memory_info.size());
			auto& memory = memory_info[index];
			EXIT_IF(memory.resource >= images.size());
			const auto& image = images[memory.resource];
			if (specialization.images[memory.resource].fmask) {
				EXIT_IF(inst.GetOpcode() != ValueOpcode::ImageRead || memory.data_bits != 32u);
				// Vulkan MSAA stores each sample directly; FMASK's four-bit fragment indices
				// therefore map each coverage sample to the same host sample.
				constexpr uint32_t indices[] = {0x76543210u, 0xfedcba98u};
				std::array<Value, 2> fragments;
				for (uint32_t component = 0; component < fragments.size(); component++) {
					const auto selected = block->PrependNewInst(
					    it, ValueOpcode::SelectU32, {inst.Arg(2), Value(indices[component]), Value(0u)});
					fragments[component] = Value(&*selected);
				}
				const auto result = block->PrependNewInst(
				    it, ValueOpcode::CompositeConstructU32x4,
				    {fragments[0], fragments[1], Value(0u), Value(0u)});
				inst.ReplaceUsesWith(Value(&*result));
				continue;
			}
			if (image_opcode.needs_sampler &&
			    memory.sampler < original_sampler_count) {
				const auto type = static_cast<uint32_t>(ClassifySampler(image));
				memory.sampler = sampler_plan.mapping[memory.sampler][type];
				EXIT_IF(memory.sampler == UINT32_MAX);
			}
			EXIT_IF(image.indirect_root == memory.resource &&
			        inst.GetOpcode() != ValueOpcode::ImageSampleRaw &&
			        inst.GetOpcode() != ValueOpcode::ImageGatherRaw &&
			        inst.GetOpcode() != ValueOpcode::ImageQueryDimensions &&
			        inst.GetOpcode() != ValueOpcode::ImageRead &&
			        inst.GetOpcode() != ValueOpcode::ImageWrite);
			memory.resource = image_remap[memory.resource];
		}
	}
	for (auto& pair: sampled_pairs) {
		pair.image = image_remap[pair.image];
	}
	for (auto& image: images) {
		if (image.indirect_root != ImageResource::NoIndirectImage) {
			image.indirect_root = image_remap[image.indirect_root];
		}
		for (auto& resource: image.indirect_resources) {
			resource = image_remap[resource];
		}
	}
	image_remap.Apply(images);
}

namespace {

using ControlPhis = decltype(ResourcePlan::control_phi_predecessors);

// Instructions come first, so that any value can refer to them by index, then their arguments.
// Plan Phis have no blocks; a control Phi lists the plan blocks of its arguments after them.
void IoValues(Writer& writer, const std::list<Inst>& values, const ControlPhis& phis) {
	IoAll(writer, static_cast<uint32_t>(values.size()));
	for (const auto& inst: values) {
		writer.index.emplace(&inst, static_cast<uint32_t>(writer.index.size()));
		IoAll(writer, inst.GetOpcode(), inst.Flags<uint64_t>());
	}
	for (const auto& inst: values) {
		if (inst.GetOpcode() != ValueOpcode::Phi) {
			for (size_t index = 0; index < inst.NumArgs(); ++index) IoAll(writer, inst.Arg(index));
			continue;
		}
		std::vector<Value> args;
		for (size_t index = 0; index < inst.NumArgs(); ++index) {
			EXIT_IF(inst.PhiBlock(index) != nullptr);
			args.push_back(inst.Arg(index));
		}
		const auto found = phis.find(&inst);
		IoAll(writer, args, found != phis.end() ? found->second : std::vector<uint32_t> {});
	}
}

void IoValues(Reader& reader, std::list<Inst>& values, ControlPhis& phis) {
	uint32_t count = 0;
	Io(reader, count);
	count = reader.Count(count);
	for (uint32_t index = 0; index < count && reader.ok; ++index) {
		ValueOpcode opcode {};
		uint64_t    flags = 0;
		IoAll(reader, opcode, flags);
		reader.ok = reader.ok && opcode < ValueOpcode::Count;
		if (reader.ok) reader.insts.push_back(&values.emplace_back(opcode, flags));
	}
	for (auto* inst: reader.insts) {
		if (inst->GetOpcode() != ValueOpcode::Phi) {
			for (size_t index = 0; index < inst->NumArgs(); ++index) {
				Value arg;
				Io(reader, arg);
				inst->SetArg(index, arg);
			}
			continue;
		}
		std::vector<Value>    args;
		std::vector<uint32_t> predecessors;
		IoAll(reader, args, predecessors);
		for (const auto arg: args) inst->AddPhiOperand(nullptr, arg);
		if (!predecessors.empty()) phis.emplace(inst, std::move(predecessors));
	}
}

// Binds every plan field: one added later fails to compile here until it is stored or derived.
template <class S, class P> void IoPlan(S& io, P& plan) {
	auto& [stage, shader_hash, user_data_base, user_data_count, values, memory_info, descriptor_sources,
	       selector_groups, control_flow, control_phis, srt_reads, source_reads, capture_specialization_reads,
	       srt_plan_complete, resource_tracking_complete, info, uniform_fill,
	       // Derived on load.
	       srt_code, srt_user_data, srt_captures, srt_flat_loads, srt_host_loads, only_coordinates, srt_scratch, material_keys, selector_keys] = plan;
	IoValues(io, values, control_phis);
	IoAll(io, stage, shader_hash, user_data_base, user_data_count, memory_info, descriptor_sources,
	      selector_groups, control_flow, srt_reads, source_reads, capture_specialization_reads,
	      srt_plan_complete, resource_tracking_complete, info, uniform_fill);
}

} // namespace

std::vector<uint8_t> SaveResourcePlan(const ResourcePlan& plan) {
	Writer writer;
	IoPlan(writer, plan);
	return std::move(writer.bytes);
}

bool LoadResourcePlan(std::span<const uint8_t> bytes, ResourcePlan& plan) {
	Reader reader {bytes};
	IoPlan(reader, plan);
	return reader.ok && reader.bytes.empty() && DerivePlanState(plan);
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
