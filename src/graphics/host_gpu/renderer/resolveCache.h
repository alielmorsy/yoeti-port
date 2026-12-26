#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RESOLVECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RESOLVECACHE_H_

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/renderer/cache/resolveStamp.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace Libs::Graphics {

class RenderContext;

// PS5: checks kept FindImage results and keeps the last resolve of render targets and textures.
class ResolveCache {
public:
	explicit ResolveCache(RenderContext& context) noexcept: m_context(context) {}

	// The images or stencil plane records over the range changed.
	void Invalidate(GuestRange range) noexcept;
	// Surface metadata appeared, which color metadata at its address replaces when it is resolved.
	void InvalidateMetadata() noexcept {
		m_metadata_epoch.store(Epoch() + 1u, std::memory_order_relaxed);
		NoteClears();
	}
	// A pending HTile clear appeared or went away. No lookup depends on it, but a bound target does.
	void NoteClears() noexcept { m_epoch.store(Epoch() + 1u, std::memory_order_release); }
	// Changes with all of the above, and last: who reads it on another thread sees what led to it.
	[[nodiscard]] uint64_t Epoch() const noexcept { return m_epoch.load(std::memory_order_acquire); }
	// The stamp of a FindImage whose first loop matched `found` among `candidates` images, block
	// aliases aside.
	[[nodiscard]] ResolveStamp Stamp(const ImageInfo& info, size_t candidates, ImageId found) const;
	// Whether FindImage, given the same inputs, would find `id` again; if so, accesses it as
	// FindImage does.
	[[nodiscard]] bool Reuse(ImageId id, const ResolveStamp& stamp);

	// The last target resolved from the same arguments, while Reuse holds.
	[[nodiscard]] bool FindColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
	                             RenderColorInfo& r);
	void               SetColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
	                            const RenderColorInfo& r);
	[[nodiscard]] bool FindDepth(const HW::DepthRenderTarget& z, TextureCache::ImageDesc& desc,
	                             ImageId& id);
	void SetDepth(const HW::DepthRenderTarget& z, const TextureCache::ImageDesc& desc, ImageId id);
	// What ResolveTexture last found for the same shader image and descriptor, while Reuse holds;
	// null if unknown.
	[[nodiscard]] const TextureBinding* FindTexture(const ShaderRecompiler::IR::ImageResource&   resource,
	                                                const ShaderRecompiler::IR::DescriptorValue& value);
	void SetTexture(const ShaderRecompiler::IR::ImageResource&   resource,
	                const ShaderRecompiler::IR::DescriptorValue& value, const TextureBinding& binding);
	// Any thread, while the GPU thread changes what is kept: copies what FindTexture would find, or
	// returns false. It holds while Epoch stays the one read before the call and, with clear keys in its
	// stamp, in the draw window and tick of the stamp. whole: the image has all its levels.
	[[nodiscard]] bool PeekTexture(const ShaderRecompiler::IR::ImageResource&   resource,
	                               const ShaderRecompiler::IR::DescriptorValue& value,
	                               TextureBinding& binding, bool& whole);
	// Fetches what FindTexture will look at.
	void PrefetchTexture(const ShaderRecompiler::IR::ImageResource&   resource,
	                     const ShaderRecompiler::IR::DescriptorValue& value) const;
	// Fetches the image that FindTexture will find, if it is likely to find one.
	void FetchKeptImage(const ShaderRecompiler::IR::ImageResource&   resource,
	                    const ShaderRecompiler::IR::DescriptorValue& value) {
		if (const auto* kept = KeptTexture(resource, value); kept != nullptr && kept->binding.image_id) {
			FetchImage(kept->binding.image_id);
		}
	}
	// Adds the view that FindTexture gave for a kept texture.
	void SetTextureView(const ShaderRecompiler::IR::ImageResource&   resource,
	                    const ShaderRecompiler::IR::DescriptorValue& value, ImageId id,
	                    vk::ImageView view);

private:
	void FetchImage(ImageId id) const noexcept;
	// Whether no image came or went over the stamp's range since. Any thread.
	[[nodiscard]] bool     Unchanged(const ResolveStamp& stamp) noexcept;
	[[nodiscard]] uint64_t NextUse() noexcept;

	struct Color {
		HW::RenderTarget registers {};
		bool             exact_format = false;
		RenderColorInfo  target;
	};
	struct Depth {
		HW::DepthRenderTarget   registers {};
		TextureCache::ImageDesc desc;
		ImageId                 image_id;
	};

	struct Texture {
		// For PeekTexture: odd while the GPU thread changes the entry.
		std::atomic<uint32_t>                 version {0};
		bool                                  plain = false; // Holds no list that another thread could lose.
		bool                                  whole = false; // See PeekTexture.
		ShaderRecompiler::IR::ImageResource   resource;
		ShaderRecompiler::IR::DescriptorValue value;
		TextureBinding                        binding;
		std::atomic<uint64_t>                 used {0}; // m_texture_uses at about its last use.
	};
	// Each place holds TextureWays textures. A scene binds several thousand per frame.
	static constexpr uint32_t TextureBits = 14;
	static constexpr uint32_t TextureWays = 2;

	[[nodiscard]] size_t   TexturePlace(const ShaderRecompiler::IR::ImageResource&   resource,
	                                    const ShaderRecompiler::IR::DescriptorValue& value) const;
	// The kept texture, whether it is still right or not, or null.
	[[nodiscard]] Texture* KeptTexture(const ShaderRecompiler::IR::ImageResource&   resource,
	                                   const ShaderRecompiler::IR::DescriptorValue& value);

	RenderContext&                                  m_context;
	// The GPU thread writes all of these. PeekTexture reads them on others.
	std::atomic<uint64_t>                           m_epoch {1};
	std::atomic<uint64_t>                           m_metadata_epoch {0};
	// The epoch of the last change over each page. Pages this many apart share an entry, which only
	// drops results too early.
	static constexpr uint32_t PageBits  = 20;
	static constexpr size_t   PageSlots = size_t {1} << 14u;
	std::vector<uint64_t>                           m_pages = std::vector<uint64_t>(PageSlots);
	std::array<Color, RENDER_COLOR_ATTACHMENTS_MAX> m_colors;
	Depth                                           m_depth;
	const uint32_t       m_texture_bits = g_lookup_tables ? TextureBits : 12u;
	const uint32_t       m_texture_ways = g_lookup_tables ? TextureWays : 1u;
	std::atomic<uint64_t> m_texture_uses {0};
	std::vector<Texture> m_textures = std::vector<Texture>(m_texture_ways * (size_t {1} << m_texture_bits));
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RESOLVECACHE_H_
