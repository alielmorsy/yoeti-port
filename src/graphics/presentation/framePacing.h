#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_FRAMEPACING_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_FRAMEPACING_H_

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>

// The timing rules of --frame-generation, without a GPU.
namespace Libs::Graphics {

// Nothing is generated between two real frames that lie further apart.
inline constexpr std::chrono::steady_clock::duration MAX_GENERATION_GAP =
    std::chrono::milliseconds(100);

// Which real frames get a generated one before them: at most `percent` of all, evenly spread.
class FrameGenerationLimit {
public:
	// Record only gives the interpolation the picture that the next frame's gap starts with.
	enum class Step { None, Record, Generate };

	explicit FrameGenerationLimit(uint32_t percent): m_percent(percent) {}

	// What Next would return for a frame with inputs.
	[[nodiscard]] Step Plan(bool fillable) const {
		const uint32_t credit = Credit();
		if (credit >= 100 && m_history && fillable) {
			return Step::Generate;
		}
		return credit + m_percent >= 100 ? Step::Record : Step::None;
	}
	// For each real frame. inputs: it brought motion vectors; fillable: so can the gap before it.
	Step Next(bool inputs, bool fillable) {
		const auto step = inputs ? Plan(fillable) : Step::None;
		m_credit        = Credit() - (step == Step::Generate ? 100 : 0);
		m_history       = step != Step::None;
		return step;
	}

private:
	// Capped, so that gaps left empty are not made up for by a burst.
	[[nodiscard]] uint32_t Credit() const {
		return std::min(m_credit + m_percent, 99 + m_percent);
	}

	uint32_t m_percent;
	uint32_t m_credit  = 0; // In hundredths of a generated frame.
	bool     m_history = false;
};

// When to show the frames. A generated picture shows the middle of a gap, but exists only once the
// gap is over. So every real frame waits half an average gap, also those without a generated one
// before them: then each picture is shown a constant time after the moment it depicts, motion keeps
// its speed, and only the rate of pictures changes.
class FrameSchedule {
public:
	using Clock = std::chrono::steady_clock;
	struct Times {
		std::optional<Clock::time_point> generated; // None if it is not worth showing.
		Clock::time_point                real;
	};

	// A real frame arrived. paced: its scene has motion vectors; without, it is shown at once.
	Times Arrive(Clock::time_point now, bool paced, bool generated) {
		const auto gap = now - m_arrival;
		const bool steady =
		    m_arrival != Clock::time_point {} && gap > Clock::duration::zero() &&
		    gap <= MAX_GENERATION_GAP;
		m_arrival = now;
		if (!paced) {
			m_average = {};
			m_shown   = now;
			return {std::nullopt, now};
		}
		if (steady) {
			m_average = m_average == Clock::duration::zero() ? gap
			                                                 : m_average + (gap - m_average) / 8;
		}
		Times times {std::nullopt, std::max(now + m_average / 2, m_shown)};
		if (generated && steady) {
			const auto middle = std::max(now, m_shown + (times.real - m_shown) / 2);
			if (middle < times.real) {
				times.generated = middle;
			}
		}
		m_shown = times.real;
		return times;
	}

private:
	Clock::time_point m_arrival {};
	Clock::time_point m_shown {}; // Of the last real frame, as planned.
	Clock::duration   m_average {};
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_FRAMEPACING_H_
