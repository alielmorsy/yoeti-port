#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SUBMITTRIAL_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SUBMITTRIAL_H_

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>

namespace Libs::Graphics {

// KYTY_SUBMIT_IN_PASS=3: cuts render passes for 10 s, leaves them whole for 10 s and so on, and adds up
// what the frames took either way. GPU thread only.
class SubmitTrial {
public:
	using Clock = std::chrono::steady_clock;
	// All since the start.
	struct Totals {
		double   card_busy_ms = 0;
		double   bda_ms       = 0;
		uint64_t write_faults = 0;
		uint64_t submits      = 0;
		uint64_t paused_ns    = 0; // For shader compilation.
	};
	struct Sum {
		uint64_t frames = 0, write_faults = 0, submits = 0;
		double   ms = 0, card_busy_ms = 0, bda_ms = 0;
	};
	static constexpr std::chrono::seconds Period {10}; // Of one state.
	static constexpr std::chrono::seconds Settle {1};  // After a switch, not counted.
	static constexpr std::chrono::seconds Block {1};   // Not counted if the game was paused in it.

	// After every frame. Returns whether passes are cut from here on.
	bool EndFrame(Clock::time_point now, const Totals& totals) {
		if (m_switched == Clock::time_point {}) {
			Switch(now, totals);
			return m_cuts;
		}
		m_frames++;
		m_paused |= totals.paused_ns > m_begin_totals.paused_ns + 1'000'000u;
		const bool over = now - m_switched >= Period;
		if (over || now - m_begin >= Block) {
			if (m_begin - m_switched >= Settle) {
				if (m_paused) {
					m_left_out++;
				} else {
					Add(m_sums[m_cuts ? 1 : 0], now, totals);
				}
			}
			Begin(now, totals);
		}
		if (over) {
			m_cuts = !m_cuts;
			Switch(now, totals);
		}
		return m_cuts;
	}

	[[nodiscard]] const Sum& Whole() const { return m_sums[0]; }
	[[nodiscard]] const Sum& Cut() const { return m_sums[1]; }
	[[nodiscard]] uint64_t   LeftOut() const { return m_left_out; }

	void Print(std::FILE* out) const {
		for (const bool cuts: {false, true}) {
			const auto& sum = m_sums[cuts ? 1 : 0];
			const auto  per = static_cast<double>(std::max<uint64_t>(sum.frames, 1));
			std::fprintf(out,
			             "  SUBMIT_TRIAL passes %s since the start: %llu frames, %.2f ms per frame | card busy "
			             "%.2f, idle %.2f ms | BDA sync %.2f ms | write faults %.0f | submits %.1f\n",
			             cuts ? "cut  " : "whole", static_cast<unsigned long long>(sum.frames), sum.ms / per,
			             sum.card_busy_ms / per, (sum.ms - sum.card_busy_ms) / per, sum.bda_ms / per,
			             static_cast<double>(sum.write_faults) / per, static_cast<double>(sum.submits) / per);
		}
		std::fprintf(out, "  SUBMIT_TRIAL now %s, seconds left out for a pause: %llu\n", m_cuts ? "cut" : "whole",
		             static_cast<unsigned long long>(m_left_out));
	}

private:
	void Switch(Clock::time_point now, const Totals& totals) {
		m_switched = now;
		Begin(now, totals);
	}
	void Begin(Clock::time_point now, const Totals& totals) {
		m_begin        = now;
		m_begin_totals = totals;
		m_frames       = 0;
		m_paused       = false;
	}
	void Add(Sum& sum, Clock::time_point now, const Totals& totals) const {
		sum.frames += m_frames;
		sum.ms += std::chrono::duration<double, std::milli>(now - m_begin).count();
		sum.card_busy_ms += totals.card_busy_ms - m_begin_totals.card_busy_ms;
		sum.bda_ms += totals.bda_ms - m_begin_totals.bda_ms;
		sum.write_faults += totals.write_faults - m_begin_totals.write_faults;
		sum.submits += totals.submits - m_begin_totals.submits;
	}

	std::array<Sum, 2> m_sums; // Whole, cut.
	Clock::time_point  m_switched, m_begin;
	Totals             m_begin_totals;
	uint64_t           m_frames   = 0;
	uint64_t           m_left_out = 0;
	bool               m_paused   = false;
	bool               m_cuts     = false;
};

} // namespace Libs::Graphics

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SUBMITTRIAL_H_ */
