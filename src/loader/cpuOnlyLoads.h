#ifndef KYTY_LOADER_CPU_ONLY_LOADS_H_
#define KYTY_LOADER_CPU_ONLY_LOADS_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace Loader {

// Loads of a game that only ever read bytes the CPU wrote, though the GPU writes others beside them.
// A page with GPU-written bytes is closed, so such a load faults and then waits for the GPU and a
// copy that cannot change its bytes. Guest memory holds them already: the CPU's stores reach it at
// once, in place or on the open page.
//
// Ghost of Yotei 1.512 gives each particle emitter a 64-byte record the GPU counts in. +0x30 is
// the number of slots the emitter took from a shared table and +8 the first of them. The game stores
// both when it sets the record up (0x11dc03e, 0x11dc04a). It reads +0x30 back to size a dispatch, at
// the first two places below, and +8 to draw, at the third. No collected shader writes either through
// the record's descriptor, which has a stride of 64 and one element.
// Proven for +0x30: 287,496 values, most of them read after the GPU's bytes had landed, all were the
// size the game computes. +8 has not been compared yet, so it still waits by default.
class CpuOnlyLoads final {
public:
	static constexpr size_t LoadLength = 3; // mov edx, [rax+0x30] twice, mov eax, [rax+8].
	static constexpr size_t Count      = 3;
	static constexpr std::array<uint64_t, Count> Offsets {0x11ddb62, 0x11ddf07, 0x11f00b1};

	// KYTY_EMITTER_LOADS. Check waits as without this class and compares, at all three places.
	enum class Mode { Off, Proven, Check, All };
	[[nodiscard]] static Mode ParseMode(const char* text) noexcept {
		switch (text != nullptr ? text[0] : '1') {
			case '0': return Mode::Off;
			case '2': return Mode::Check;
			case '3': return Mode::All;
			default: return Mode::Proven;
		}
	}

	// `memory` is the main program as loaded, from its address 0. All code must match. Returns
	// whether the loads were found.
	bool Find(std::string_view title_id, std::string_view version, const uint8_t* memory,
	          uint64_t size, Mode mode) noexcept {
		const auto matches = [&](const auto& code, uint64_t address) {
			return address + code.size() <= size &&
			       std::memcmp(memory + address, code.data(), code.size()) == 0;
		};
		if (mode == Mode::Off || title_id != "PPSA26344" || version != "01.512.000" ||
		    !matches(StoreFirst, 0x11dc03e) || !matches(Store, 0x11dc04a) ||
		    !matches(Load0, 0x11ddb3c) || !matches(Load1, 0x11ddeef) || !matches(Load2, 0x11f00aa)) {
			return false;
		}
		m_checks.store(mode == Mode::Check, std::memory_order_relaxed);
		for (size_t i = 0; i < (mode == Mode::Proven ? 2 : Count); ++i) {
			m_loads[i].store(reinterpret_cast<uint64_t>(memory) + Offsets[i],
			                 std::memory_order_relaxed);
		}
		return true;
	}

	// The place in Offsets, or Count.
	[[nodiscard]] size_t Place(uint64_t pc) const noexcept {
		return static_cast<size_t>(std::ranges::find_if(m_loads, [pc](const auto& load) {
			                           return load.load(std::memory_order_relaxed) == pc;
		                           }) -
		                           m_loads.begin());
	}
	[[nodiscard]] bool Checks() const noexcept { return m_checks.load(std::memory_order_relaxed); }
	// The register the load at the place writes: edx, edx, eax.
	[[nodiscard]] static uint8_t Register(size_t place) noexcept { return place == 2 ? 0 : 2; }

	// mov dword ptr [rax+8], ecx
	static constexpr std::array<uint8_t, 3> StoreFirst {0x89, 0x48, 0x08};
	// mov dword ptr [rax+0x30], r14d
	static constexpr std::array<uint8_t, 4> Store {0x44, 0x89, 0x70, 0x30};
	// mov rax, [r14+0x120], the other arguments of the call, mov edx, [rax+0x30]
	static constexpr std::array<uint8_t, 41> Load0 {
	    0x49, 0x8b, 0x86, 0x20, 0x01, 0x00, 0x00, 0x44, 0x01, 0xfb, 0x48, 0x8b, 0xbd, 0x38,
	    0xff, 0xff, 0xff, 0xb9, 0x01, 0x00, 0x00, 0x00, 0x41, 0xb8, 0x01, 0x00, 0x00, 0x00,
	    0x49, 0x89, 0xdf, 0x48, 0x8b, 0x9d, 0x40, 0xff, 0xff, 0xff, 0x8b, 0x50, 0x30};
	static constexpr std::array<uint8_t, 27> Load1 {
	    0x49, 0x8b, 0x86, 0x20, 0x01, 0x00, 0x00, 0x4c, 0x89, 0xe7, 0x48, 0x89, 0xde, 0xb9,
	    0x01, 0x00, 0x00, 0x00, 0x41, 0xb8, 0x01, 0x00, 0x00, 0x00, 0x8b, 0x50, 0x30};
	// mov rax, [rcx+0x120], mov eax, [rax+8], mov [rdx+0x20], eax
	static constexpr std::array<uint8_t, 13> Load2 {0x48, 0x8b, 0x81, 0x20, 0x01, 0x00, 0x00,
	                                                0x8b, 0x40, 0x08, 0x89, 0x42, 0x20};

private:
	std::array<std::atomic<uint64_t>, Count> m_loads {};
	std::atomic<bool>                        m_checks {false};
};

} // namespace Loader

#endif // KYTY_LOADER_CPU_ONLY_LOADS_H_
