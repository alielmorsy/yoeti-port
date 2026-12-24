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
// the number of slots the emitter took from a shared table. The game stores it when it sets the
// record up (0x11dc04a) and reads it back to size a dispatch, at the two places below. No collected
// shader writes +0x30 through the record's descriptor, which has a stride of 64 and one element.
class CpuOnlyLoads final {
public:
	static constexpr size_t LoadLength = 3; // Each is mov edx, [rax+0x30].

	// `memory` is the main program as loaded, from its address 0. All code must match. Returns
	// whether the loads were found.
	bool Find(std::string_view title_id, std::string_view version, const uint8_t* memory,
	          uint64_t size) noexcept {
		const auto matches = [&](const auto& code, uint64_t address) {
			return address + code.size() <= size &&
			       std::memcmp(memory + address, code.data(), code.size()) == 0;
		};
		if (title_id != "PPSA26344" || version != "01.512.000" || !matches(Store, 0x11dc04a) ||
		    !matches(Load0, 0x11ddb3c) || !matches(Load1, 0x11ddeef)) {
			return false;
		}
		const auto base = reinterpret_cast<uint64_t>(memory);
		m_loads[0].store(base + 0x11ddb62, std::memory_order_relaxed);
		m_loads[1].store(base + 0x11ddf07, std::memory_order_relaxed);
		return true;
	}

	[[nodiscard]] bool Contains(uint64_t pc) const noexcept {
		return std::ranges::any_of(m_loads, [pc](const auto& load) {
			return load.load(std::memory_order_relaxed) == pc;
		});
	}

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

private:
	std::array<std::atomic<uint64_t>, 2> m_loads {};
};

} // namespace Loader

#endif // KYTY_LOADER_CPU_ONLY_LOADS_H_
