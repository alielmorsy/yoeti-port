#ifndef KYTY_LOADER_SKIN_MATRIX_WRITES_H_
#define KYTY_LOADER_SKIN_MATRIX_WRITES_H_

#include "common/abi.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

namespace Loader {

// A function of Ghost of Yotei 1.512 computes the bone matrices of a character, 48 bytes each and
// often 664 of them, straight into memory of the frame that also holds GPU-written bytes. Each of its
// three stores per matrix can fault, and after 512 of them the readback of up to 512 KB begins that
// StoreLimit falls back to. Here it computes into a buffer of the thread, which is then written at once.
class SkinMatrixWrites final {
public:
	// Bones have 64 bytes each, bind matrices and results 48, flags one.
	using Function = void(KYTY_SYSV_ABI*)(const void* world, int32_t count, const void* bones,
	                                      const void* bind, const void* flags, void* out);
	struct Code {
		uint64_t offset;
		uint64_t length;
		uint64_t hash; // FNV-1a.
	};
	static constexpr Code Game {0x12efc00, 0x2be, 0x3998d14d8e755c86};

	static constexpr size_t   MatrixSize = 48;
	static constexpr int32_t  MaxCount   = 4096;
	static constexpr uint64_t ThunkSize  = 18;

	struct Host {
		bool (*watched)(uint64_t vaddr, uint64_t size); // Whether a store there would fault.
		void (*write)(void* out, const void* data, size_t size);
		void (*refused)(); // A call whose target is watched, but which the function has to store itself.
	};

	[[nodiscard]] static uint64_t Hash(const uint8_t* code, uint64_t length) noexcept {
		uint64_t hash = 0xcbf29ce484222325;
		for (uint64_t i = 0; i < length; ++i) {
			hash = (hash ^ code[i]) * 0x100000001b3;
		}
		return hash;
	}

	// `memory` is the main program as loaded, from its address 0.
	[[nodiscard]] static bool Matches(std::string_view title_id, std::string_view version,
	                                  const uint8_t* memory, uint64_t size,
	                                  const Code& code = Game) noexcept {
		return title_id == "PPSA26344" && version == "01.512.000" && code.offset <= size &&
		       code.length <= size - code.offset && code.length > Start.size() &&
		       std::memcmp(memory + code.offset, Start.data(), Start.size()) == 0 &&
		       Hash(memory + code.offset, code.length) == code.hash;
	}

	// Only for code that Matches(), before it can run. `thunk` is executable memory of ThunkSize bytes.
	static void Install(uint8_t* function, uint8_t* thunk, const Host& host) noexcept {
		// What Start does beyond the check of the count, which Run() makes, then on behind it.
		constexpr size_t load = 8;
		const auto       rest = reinterpret_cast<uint64_t>(function + Start.size());
		std::memcpy(thunk, Start.data() + load, Start.size() - load);
		std::memcpy(thunk + 4, JumpBehind.data(), JumpBehind.size());
		std::memcpy(thunk + 10, &rest, sizeof(rest));
		s_target     = host;
		s_original = reinterpret_cast<Function>(thunk);
		// mov rax, Run; jmp rax. A caller expects nothing of rax.
		const auto run = reinterpret_cast<uint64_t>(&Run);
		function[0]    = 0x48;
		function[1]    = 0xb8;
		std::memcpy(function + 2, &run, sizeof(run));
		function[10] = 0xff;
		function[11] = 0xe0;
	}

	// test esi, esi; jle to the ret; vmovups xmm0, [rdx]
	static constexpr std::array<uint8_t, 12> Start {0x85, 0xf6, 0x0f, 0x8e, 0xb5, 0x02,
	                                                0x00, 0x00, 0xc5, 0xf8, 0x10, 0x02};

private:
	// jmp [rip], with the address behind it.
	static constexpr std::array<uint8_t, 6> JumpBehind {0xff, 0x25, 0, 0, 0, 0};

	static void KYTY_SYSV_ABI Run(const void* world, int32_t count, const void* bones,
	                              const void* bind, const void* flags, void* out) {
		if (count <= 0) {
			return;
		}
		const auto target   = reinterpret_cast<uint64_t>(out);
		const auto matrices = static_cast<uint64_t>(count);
		const auto size     = matrices * MatrixSize;
		const auto overlaps = [&](const void* input, uint64_t bytes) {
			const auto begin = reinterpret_cast<uint64_t>(input);
			return begin < target + size && target < begin + bytes;
		};
		if (!s_target.watched(target, size)) {
			s_original(world, count, bones, bind, flags, out);
			return;
		}
		// With an overlap, later rounds could read what earlier ones stored.
		if (count > MaxCount || overlaps(world, 64) || overlaps(bones, matrices * 64) ||
		    overlaps(bind, size) || overlaps(flags, matrices)) [[unlikely]] {
			s_target.refused();
			s_original(world, count, bones, bind, flags, out);
			return;
		}
		thread_local std::vector<uint8_t> results;
		if (results.size() < size) [[unlikely]] {
			results.resize(size);
		}
		s_original(world, count, bones, bind, flags, results.data());
		s_target.write(out, results.data(), size);
	}

	inline static Host     s_target {};
	inline static Function s_original = nullptr;
};

} // namespace Loader

#endif // KYTY_LOADER_SKIN_MATRIX_WRITES_H_
