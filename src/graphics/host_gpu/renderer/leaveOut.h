#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_LEAVEOUT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_LEAVEOUT_H_

#include "common/guestPause.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>

// --auto-pause-on-compile: whether a draw may be left out while its pipeline is built. Only an object
// drawn into the scene that the game draws anew in every frame may, as it then is a few frames late
// and nothing else changes. Every other draw waits for its pipeline, except that more draws are left
// out if that wait would not pause the game: what they miss is also drawn anew in the next frame.
namespace Libs::Graphics::LeaveOut {

// In which of the last frames something happened to a render target.
class History {
public:
	void Note(uint64_t frame) {
		m_frames = Shifted(frame) | 1u;
		m_last   = frame;
	}
	[[nodiscard]] bool In(uint64_t frame) const { return (Shifted(frame) & 1u) != 0; }
	// In at least half of the eight frames before this one: a game may take turns with two targets.
	[[nodiscard]] bool Usual(uint64_t frame) const {
		return std::popcount((Shifted(frame) >> 1u) & 0xffu) >= 4;
	}

private:
	[[nodiscard]] uint32_t Shifted(uint64_t frame) const {
		return frame - m_last < 32 ? m_frames << (frame - m_last) : 0;
	}

	uint32_t m_frames = 0; // Bit n: n frames before m_last.
	uint64_t m_last   = 0;
};

struct Draw {
	uint64_t      words         = 0; // Of the pipeline's shaders; 0 if unknown.
	bool          counted       = false; // In an occlusion query.
	bool          writes_memory = false; // Buffers or images, from any stage.
	bool          has_color     = false;
	bool          depth_test    = false;
	bool          depth_write   = false;
	bool          clears_depth  = false;
	vk::CompareOp compare       = vk::CompareOp::eNever;
	bool          blends        = false; // Into every color target.
	bool          adds          = false; // Blends, and every color target keeps some of what it had.
	bool          after_depth_pass = false; // One without color wrote their depth in this frame.
	uint32_t      vertices      = 0; // 0 if only the GPU knows.
	uint32_t      max_vertices  = 0; // The same, but the size of the index buffer if there is one.
	bool          reads_target  = false;
	bool          read_back     = false; // By the CPU.
	uint32_t      layers        = 1; // Of the targets' images.
	vk::Extent2D  target;
	vk::Extent2D  drawable; // What viewport and scissor leave of it.
	bool          redrawn = false; // The targets are drawn to and their depth is cleared in every frame.
};

enum class Wait : uint8_t {
	None,
	Size,
	Query,
	Memory,
	DepthOnly,
	NoDepthTest,
	EarlierDepth,
	FewVertices,
	OwnTarget,
	ReadBack,
	SmallTarget,
	PartOfTarget,
	NotEveryFrame,
	TooLong,
	Count
};
inline constexpr std::array<const char*, static_cast<size_t>(Wait::Count)> WaitNames {
    "left out",      "large",        "query",      "memory writes",
    "depth only",    "no depth test", "earlier depth", "few vertices",
    "reads its target", "read back", "small target", "part of target",
    "target not redrawn", "left out for too long"};

// Then a draw waits after all. 90 % of the pipelines of up to 60,000 words are there after 420 ms,
// which is 9 frames at 22 FPS.
inline constexpr uint64_t MaxFrames = 15;

// Why the draw has to wait for its pipeline, or None if it may be left out. Pipelines of up to
// skip_words are compiled without a pause, and the wait for them would be a hitch.
[[nodiscard]] inline Wait WhyWait(const Draw& draw, uint64_t max_words, uint64_t skip_words = 0) {
	if (draw.words == 0 || draw.words > max_words) {
		return Wait::Size;
	}
	const bool skips = draw.words <= skip_words;
	// The game reads the count, and what a shader writes stays.
	if (draw.counted) {
		return Wait::Query;
	}
	if (draw.writes_memory) {
		return Wait::Memory;
	}
	// Shadow maps, which may be kept, and a depth pass that later draws test against. The depth of the
	// scene is cleared in every frame, and without this object more passes the test, not less.
	if (!draw.has_color && !skips) {
		return Wait::DepthOnly;
	}
	// Full-screen passes, the interface and everything drawn into maps and atlases. One that replaces
	// what was there can be the clear of its target, or all that later passes and frames build on.
	const bool adds = skips && draw.has_color && draw.adds;
	if (draw.clears_depth ||
	    (!adds && (!draw.depth_test || draw.compare == vk::CompareOp::eAlways ||
	               draw.compare == vk::CompareOp::eNever))) {
		return Wait::NoDepthTest;
	}
	// An earlier pass has drawn the object's depth, so without this draw the target keeps something
	// wrong where the object is, also where the draw writes the same depth again. Blended, it adds to
	// what is there. Most draws of a scene are such ones, so skips accepts it for these few frames.
	if (!skips && (draw.after_depth_pass || draw.compare == vk::CompareOp::eEqual ||
	               draw.compare == vk::CompareOp::eNotEqual || (!draw.depth_write && !draw.blends))) {
		return Wait::EarlierDepth;
	}
	// A rectangle over the screen or over a tile of it, with any number of instances.
	if (draw.vertices <= 6 && !adds && !(skips && draw.max_vertices > 6)) {
		return Wait::FewVertices;
	}
	if (draw.reads_target && !skips) {
		return Wait::OwnTarget;
	}
	if (draw.read_back) {
		return Wait::ReadBack;
	}
	// Probes, portraits and other pictures that are drawn once and kept are small or square, or the
	// layers of a larger one. shortcut: a kept picture as large as the scene passes unless it fails
	// the test for every frame; name such targets if one shows up.
	if (draw.layers != 1 || draw.target.width < 960 || draw.target.width <= draw.target.height) {
		return Wait::SmallTarget;
	}
	// The scene can be smaller than its target, but an atlas has at least two in a row.
	if (draw.drawable.width * 2 <= draw.target.width ||
	    draw.drawable.height * 2 <= draw.target.height) {
		return Wait::PartOfTarget;
	}
	return draw.redrawn ? Wait::None : Wait::NotEveryFrame;
}

struct Stats {
	uint64_t draws_left_out = 0;
	// Draw pipelines with draws left out in place 0, the others by why their first draw waited.
	std::array<uint32_t, static_cast<size_t>(Wait::Count)> pipelines {};
};

// GPU thread. Prints what happened since the last call.
inline void Print(FILE* out, Stats& stats) {
	const auto counts = Common::GuestPause::TakeCounts();
	std::fprintf(out,
	             "  AUTO_PAUSE: compiles without a pause %llu (%.0f ms), pauses %llu (%.0f ms) | draws "
	             "left out %llu | draw pipelines:",
	             static_cast<unsigned long long>(counts.unpaused),
	             static_cast<double>(counts.unpaused_ns) / 1e6,
	             static_cast<unsigned long long>(counts.pauses),
	             static_cast<double>(counts.paused_ns) / 1e6,
	             static_cast<unsigned long long>(stats.draws_left_out));
	for (size_t i = 0; i < stats.pipelines.size(); i++) {
		if (stats.pipelines[i] != 0) {
			std::fprintf(out, " %s %u", WaitNames[i], stats.pipelines[i]);
		}
	}
	std::fprintf(out, "\n");
	stats = {};
}

} // namespace Libs::Graphics::LeaveOut

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_LEAVEOUT_H_
