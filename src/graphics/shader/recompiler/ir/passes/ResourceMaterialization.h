#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_RESOURCEMATERIALIZATION_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_RESOURCEMATERIALIZATION_H_

#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <optional>
#include <string_view>

namespace Libs::Graphics::ShaderRecompiler::IR {

// Canonical module-affecting resource state. Runtime addresses and descriptor payloads remain in
// ResourceSnapshot and therefore do not create shader permutations.
struct ResourceSpecialization {
	struct Buffer {
		uint32_t               packed_stride                   = 0;
		Prospero::BufferFormat descriptor_format               = Prospero::BufferFormat::kInvalid;
		uint32_t               descriptor_swizzle              = DstSel(4, 5, 6, 7);
		bool                   zero_stride_oob                 = false;
		bool                   scalar_empty                    = false;
		uint32_t               indirect_root                   = BufferResource::NoIndirectBuffer;
		uint32_t               indirect_mapping_offset         = 0;
		uint32_t               indirect_search_iterations      = 0;
		bool                   operator==(const Buffer&) const = default;
	};

	struct Image {
		Prospero::TextureNumericClass numeric_class = Prospero::TextureNumericClass::Unsupported;
		Decoder::ImageDimension       dimension     = Decoder::ImageDimension::Unknown;
		uint32_t                      mip_count     = 1;
		Prospero::BufferFormat        conversion_format          = Prospero::BufferFormat::kInvalid;
		uint32_t                      shader_swizzle             = ShaderImageIdentitySwizzle;
		Prospero::BufferFormat        srgb_decode                = Prospero::BufferFormat::kInvalid;
		uint32_t                      indirect_root              = ImageResource::NoIndirectImage;
		uint32_t                      indirect_mapping_offset    = 0;
		uint32_t                      indirect_search_iterations = 0;
		bool                          cube                       = false;
		// Always false: the sampler decides when the image is bound. Records of shader lists hold it.
		bool                          skip_degamma               = false;
		bool                          fmask                      = false;
		bool                          heap                       = false;
		bool                          operator==(const Image&) const = default;
	};

	struct Sampler {
		uint32_t indirect_root = SamplerResource::NoIndirectSampler;
		uint32_t indirect_mapping_offset = 0;
		uint32_t indirect_search_iterations = 0;
		// FORCE_UNNORMALIZED builds a VK_TRUE unnormalizedCoordinates sampler, which Vulkan forbids
		// from any OpImageSample* that carries a LOD bias or texel offset (VUID-08611). Pin it so the
		// emitter can drop the bias and fold the offset for those sites.
		bool     force_unnormalized = false;
		bool operator==(const Sampler&) const = default;
	};

	std::vector<Buffer> buffers;
	std::vector<Image>  images;
	std::vector<Sampler> samplers;

	bool operator==(const ResourceSpecialization&) const = default;
};

// Formats the device filters through views of its own, so that shaders need no variant that decodes
// them. Set once, before any resource is materialized: variants made before and after differ.
struct NativeSrgbViews {
	bool r8 = false, r8g8 = false;
};
inline NativeSrgbViews g_native_srgb_views;

// Tables whose entries are all offered instead of reading which of them the GPU selected, see
// KYTY_FULL_SELECTOR. Counts since the last print, except wrong.
struct FullSelectorStats {
	std::atomic<uint64_t> offered {0}, refused {0}, entries {0}, nulls {0}, compared {0}, wrong {0};
};
inline FullSelectorStats g_full_selector;
// Not constant for the tests, which name shaders of their own.
inline std::array<uint64_t, 2> g_full_selector_shaders {0xb3d44f44c92a0005ull, 0x12c40decbd5c454cull};
// These select a row of a table instead of a key of few bits, see KYTY_FULL_ROWS.
inline std::array<uint64_t, 4> g_full_row_shaders {0x0423b08f1295468bull, 0x1a9daa944616ca81ull,
                                                   0x3fa6eac263262a6aull, 0x7c32a755aa5f7c52ull};
extern int                     g_full_row_mode;

// What offering all rows gains and costs, for each of those shaders. Counts since the last print.
struct FullRowStats {
	enum Refusal { Table, Group, Unmapped, Texture, Other, RefusalCount };
	std::atomic<uint64_t> offered {0}, empty {0}, rows {0}, written {0}, barriers {0}, faults {0};
	std::array<std::atomic<uint64_t>, RefusalCount> refused {};
	// The memory that each row was last offered for writing.
	struct Range {
		std::atomic<uint64_t> begin {0}, end {0};
	};
	std::array<Range, 32> ranges;
};
inline std::array<FullRowStats, 4> g_full_rows;
// None for other shaders.
FullRowStats* FullRows(uint64_t shader);
// Counts a CPU fault on data of the GPU if a row was offered for writing there, selected or not. Any thread.
void NoteFullRowFault(uint64_t page, uint64_t size);
void                     PrintFullSelectors(std::FILE* out, uint64_t frames);

// Equal for equal specializations, and for no others that ever meet except those that differ only in
// where the keys of their tables start, which the module reads at run time.
uint64_t HashSpecialization(const ResourceSpecialization& specialization);

uint64_t BufferBindingSize(const BufferResource& resource, const ShaderBufferResource& descriptor);

// For reports of descriptors that cannot be bound: true once per shader, place and reason, and only for
// the first few of a reason, so that what is known does not hide something new. The reason is a file and
// line, or a text, and has to stay. Any thread.
bool FirstBadDescriptor(uint64_t shader_hash, uint64_t place, std::string_view reason, int line = 0);

// Extracts the descriptor/SRT value graph before resource specialization. The returned plan owns
// its values and is independent of the translated shader CFG.
ResourcePlan ExtractResourcePlan(const Program& program);

// Shader cache record of a plan; loading it into a default-constructed plan rebuilds the walker
// and scratch state like extraction. A failed load leaves a plan that must not be used.
std::vector<uint8_t> SaveResourcePlan(const ResourcePlan& plan);
bool                 LoadResourcePlan(std::span<const uint8_t> bytes, ResourcePlan& plan);

// Lists the GPU-written ranges MaterializeResources would wait for, without waiting or using the
// image heap. Reads that depend on a missing word show up once that word is there. True if nothing is
// missing and no image heap was asked for: the result is what MaterializeResources would give. Else
// it must not be used.
bool ProbeResources(const ResourcePlan& program, SrtRuntime runtime,
                    std::vector<std::pair<uint64_t, uint64_t>>& missing, ResourceSnapshot& snapshot,
                    ResourceSpecialization& specialization);
// Refreshes cached resources and specialization in place. A failed refresh must not be used.
bool MaterializeResources(const ResourcePlan& program, const SrtRuntime& runtime,
                          ResourceSnapshot& snapshot, ResourceSpecialization& specialization);

// Whether a module compiled for one specialization gives what another asks for. It may differ in
// the shape of a buffer whose descriptor is empty, since any shape reads and writes such a buffer
// alike, in strides it takes at runtime, in where the keys of indirect tables start, and may have room
// for more entries in those tables, whose entries of different kinds may come in another order. Without a snapshot, only shapes that are always empty count as such.
bool ServesSpecialization(const ResourcePlan& program, const ResourceSpecialization& compiled,
                          const ResourceSpecialization& wanted, const ResourceSnapshot* snapshot);

// What ServesSpecialization reads of a snapshot. The same words, with the same specializations, give
// the same answer.
void ServingInputs(const ResourcePlan& program, const ResourceSnapshot& snapshot,
                   std::vector<uint32_t>& inputs);

// Changes a snapshot to the layout of the module that serves its specialization.
void FitSnapshot(const ResourcePlan& program, const ResourceSpecialization& compiled,
                 const ResourceSpecialization& wanted, ResourceSnapshot& snapshot);

// Changes a specialization that needs a new module so that the module also serves the known ones as
// far as it can: an empty buffer takes the shape they have for it, strides that differ are taken at
// runtime, and indirect tables get room to grow. A vertex program's image that is 2D here and 3D there
// is bound as both. The module serves the original either way.
// With stand_ins, the game is known to bind something else in place of what a draw lacks, so images
// that the program samples as 3D are bound as both before a second variant asks, and the stride of a
// stand-in buffer is taken at runtime. Its materials index tables of the textures that are near, so
// tables that are read alike get the same kinds of images, and more room to grow. What it selects by
// material but finds the same for all materials in view becomes a table, too.
void MergeSpecializations(const ResourcePlan& program,
                          std::span<const ResourceSpecialization* const> known,
                          const ResourceSnapshot* snapshot, ResourceSpecialization& specialization,
                          bool stand_ins = false);

// Applies an already-derived specialization to native IR before layout and emission.
void ApplyResourceSpecialization(Program& program, const ResourceSpecialization& specialization);

// Kind of an image heap entry as root sees it, or 0 (and a zeroed value) when root reads it as
// null. Entries of one kind specialize identically.
uint32_t ImageHeapKind(const ImageResource& root, DescriptorValue& value);
// The sampled resource that root resolves entries of kind as; kind 0 gives the identity of
// root's view of a heap.
ImageResource ImageHeapResource(const ImageResource& root, uint32_t kind);

} // namespace Libs::Graphics::ShaderRecompiler::IR

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_RESOURCEMATERIALIZATION_H_ */
