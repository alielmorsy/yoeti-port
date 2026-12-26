#ifndef KYTY_TESTS_SKIN_MATRIX_FIXTURE_H_
#define KYTY_TESTS_SKIN_MATRIX_FIXTURE_H_

#include "loader/skinMatrixWrites.h"

#include <xbyak/xbyak.h>

// A function with the arguments, the start, the length and the stores of the game's, but with a
// simpler sum in place of its products: result[i][k] = bones[0] + bones[i] + bind[i][k] + world.
struct SkinMatrixFixture final: Xbyak::CodeGenerator {
	using Writes = Loader::SkinMatrixWrites;

	SkinMatrixFixture(): Xbyak::CodeGenerator(4096) {
		for (const auto byte: Writes::Start) {
			db(byte);
		}
		Xbyak::Label round;
		mov(eax, esi);
		L(round);
		vaddps(xmm1, xmm0, ptr[rdx]);
		vaddps(xmm1, xmm1, ptr[rdi]);
		for (int k = 0; k < 3; ++k) {
			vaddps(xmm2, xmm1, ptr[rcx + 16 * k]);
			vmovups(ptr[r9 + 16 * k], xmm2);
		}
		add(rdx, 64);
		add(rcx, 48);
		add(r9, 48);
		dec(eax);
		jnz(round);
		// The branch in the start leads to the last byte.
		while (getSize() < Writes::Game.length) {
			ret();
		}
	}

	[[nodiscard]] uint8_t*         Bytes() { return const_cast<uint8_t*>(getCode()); }
	[[nodiscard]] Writes::Function Get() const { return getCode<Writes::Function>(); }
	[[nodiscard]] Writes::Code     Code() const {
        return {0, Writes::Game.length, Writes::Hash(getCode(), Writes::Game.length)};
	}
};

#endif // KYTY_TESTS_SKIN_MATRIX_FIXTURE_H_
