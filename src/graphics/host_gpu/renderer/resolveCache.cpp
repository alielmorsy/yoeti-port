#include "graphics/host_gpu/renderer/resolveCache.h"

#include "graphics/host_gpu/renderer/renderContext.h"

#include <cstring>
#include <type_traits>

namespace Libs::Graphics {

// Registers are compared and copied as bytes: a struct copy need not keep padding, and padding
// can only make unchanged registers miss.
template <typename T>
static bool SameRegisters(const T& a, const T& b) {
	static_assert(std::is_trivially_copyable_v<T>);
	return std::memcmp(&a, &b, sizeof(T)) == 0;
}

ResolveStamp ResolveCache::Stamp(const ImageInfo& info, size_t candidates, ImageId found) const {
	// A match only reads the images over the range, so it stays the same until one of them comes or
	// goes. Without one, FindImage may change them. Textures bind a stencil plane record's depth
	// owner, so a reuse would not access the record.
	if (!found) {
		return {};
	}
	const auto& image = m_context.GetTextureCache().m_slot_images[found];
	// A texture without its finest levels is replaced once the GPU wrote to any image over it, which
	// Reuse cannot see for the others.
	if (image.depth_id || (candidates != 1 && image.backing.first_level != 0)) {
		return {};
	}
	const auto kind = info.metadata.kind;
	return {info.data, m_epoch, m_context.GetBufferCache().DrawWindow(),
	        m_context.GetCommandScheduler().CurrentTick(),
	        kind == ImageMetadataKind::Dcc || kind == ImageMetadataKind::Cmask};
}

void ResolveCache::Invalidate(GuestRange range) noexcept {
	++m_epoch;
	for (auto page = range.address >> PageBits; page <= (range.End() - 1u) >> PageBits; ++page) {
		m_pages[page % PageSlots] = m_epoch;
	}
}

bool ResolveCache::Reuse(ImageId id, const ResolveStamp& stamp) {
	if (stamp.epoch == 0 ||
	    (stamp.clear_keys && (stamp.epoch < m_metadata_epoch ||
	                          stamp.window != m_context.GetBufferCache().DrawWindow() ||
	                          stamp.tick != m_context.GetCommandScheduler().CurrentTick()))) {
		return false;
	}
	const auto& range = stamp.range;
	for (auto page = range.address >> PageBits; page <= (range.End() - 1u) >> PageBits; ++page) {
		if (m_pages[page % PageSlots] > stamp.epoch) {
			return false;
		}
	}
	auto& cache = m_context.GetTextureCache();
	auto& image = cache.m_slot_images[id];
	// GPU writes to the image or one of its aliases ask for the levels it was created without.
	if (image.backing.first_level != 0 && (image.block_alias || image.IsGpuModified())) {
		return false;
	}
	image.tick_accessed_last = cache.m_gc_tick;
	return true;
}

bool ResolveCache::FindColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
                             RenderColorInfo& r) {
	const auto& last = m_colors[slot];
	if (last.exact_format != exact_format || !SameRegisters(last.registers, rt) ||
	    !Reuse(last.target.image_id, last.target.desc.stamp)) {
		return false;
	}
	r = last.target;
	return true;
}

void ResolveCache::SetColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
                            const RenderColorInfo& r) {
	auto& last = m_colors[slot];
	std::memcpy(&last.registers, &rt, sizeof(rt));
	last.exact_format = exact_format;
	last.target       = r;
}

bool ResolveCache::FindDepth(const HW::DepthRenderTarget& z, TextureCache::ImageDesc& desc,
                             ImageId& id) {
	if (!SameRegisters(m_depth.registers, z) || !Reuse(m_depth.image_id, m_depth.desc.stamp)) {
		return false;
	}
	desc = m_depth.desc;
	id   = m_depth.image_id;
	return true;
}

void ResolveCache::SetDepth(const HW::DepthRenderTarget& z, const TextureCache::ImageDesc& desc,
                            ImageId id) {
	std::memcpy(&m_depth.registers, &z, sizeof(z));
	m_depth.desc     = desc;
	m_depth.image_id = id;
}

size_t ResolveCache::TextureSlot(const ShaderRecompiler::IR::ImageResource&   resource,
                                 const ShaderRecompiler::IR::DescriptorValue& value) {
	const auto& words = value.dwords;
	const auto  low   = words[0] | (uint64_t {words[1]} << 32u);
	const auto  high  = (words[2] ^ words[3]) | (uint64_t {resource.first_use_pc ^ (resource.source << 16u)} << 32u);
	return ((low * 0x9e3779b97f4a7c15ull) ^ (high * 0xc2b2ae3d27d4eb4full)) >> (64u - TextureBits);
}

const TextureBinding* ResolveCache::FindTexture(const ShaderRecompiler::IR::ImageResource&   resource,
                                                const ShaderRecompiler::IR::DescriptorValue& value) {
	const auto& last = m_textures[TextureSlot(resource, value)];
	return last.value == value && last.resource == resource &&
	               Reuse(last.binding.image_id, last.binding.desc.stamp)
	           ? &last.binding
	           : nullptr;
}

void ResolveCache::SetTexture(const ShaderRecompiler::IR::ImageResource&   resource,
                              const ShaderRecompiler::IR::DescriptorValue& value,
                              const TextureBinding&                        binding) {
	// Without a stamp the result is never reusable.
	if (binding.desc.stamp.epoch != 0) {
		m_textures[TextureSlot(resource, value)] = {resource, value, binding};
	}
}

void ResolveCache::SetTextureView(const ShaderRecompiler::IR::ImageResource&   resource,
                                  const ShaderRecompiler::IR::DescriptorValue& value, ImageId id,
                                  vk::ImageView view) {
	auto& last = m_textures[TextureSlot(resource, value)];
	if (last.binding.image_id == id && last.value == value && last.resource == resource) {
		last.binding.image_view = view;
	}
}

} // namespace Libs::Graphics
