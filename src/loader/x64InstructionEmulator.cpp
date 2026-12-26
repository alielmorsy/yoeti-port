#include "loader/x64InstructionEmulator.h"

#include "common/common.h"
#include "common/logging/log.h"

#include <Zydis/Zydis.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstring>
#include <emmintrin.h>
#include <xmmintrin.h>
#include <cpuid.h>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
#elif defined(__APPLE__)
#include <sched.h>
#include <sys/ucontext.h>
#else
#include <sched.h>
#include <ucontext.h>
#endif

namespace Loader::X64InstructionEmulator {

static CounterReader g_counter_reader = nullptr; // Set before guest code runs.

void SetCounterReader(CounterReader reader) {
	g_counter_reader = reader;
}

static uint64_t ExtractBitField(uint64_t value, uint32_t length, uint32_t index) {
	length &= 0x3fu;
	index &= 0x3fu;

	if (length == 0) {
		length = 64;
	}

	if (index >= 64) {
		return 0;
	}

	auto available = 64u - index;
	if (length > available) {
		length = available;
	}

	const uint64_t mask = (length == 64 ? UINT64_MAX : ((uint64_t {1} << length) - 1u));
	return (value >> index) & mask;
}

static uint64_t InsertBitField(uint64_t dst, uint64_t src, uint32_t length, uint32_t index) {
	length &= 0x3fu;
	index &= 0x3fu;

	if (length == 0) {
		length = 64;
	}

	if (index >= 64) {
		return dst;
	}

	auto available = 64u - index;
	if (length > available) {
		length = available;
	}

	const uint64_t mask        = (length == 64 ? UINT64_MAX : ((uint64_t {1} << length) - 1u));
	const uint64_t shifted     = (index == 0 ? mask : (mask << index));
	const uint64_t src_shifted = (src & mask) << index;

	return (dst & ~shifted) | src_shifted;
}

struct XmmWords {
	uint32_t w[4];
};

static void Sha1Msg1(XmmWords& dest, const XmmWords& src2) {
	const uint32_t w0 = dest.w[3];
	const uint32_t w1 = dest.w[2];
	const uint32_t w2 = dest.w[1];
	const uint32_t w3 = dest.w[0];
	const uint32_t w4 = src2.w[3];
	const uint32_t w5 = src2.w[2];
	dest.w[3]         = w2 ^ w0;
	dest.w[2]         = w3 ^ w1;
	dest.w[1]         = w4 ^ w2;
	dest.w[0]         = w5 ^ w3;
}

static void Sha1Msg2(XmmWords& dest, const XmmWords& src2) {
	const uint32_t w13 = src2.w[2];
	const uint32_t w14 = src2.w[1];
	const uint32_t w15 = src2.w[0];
	const uint32_t w16 = std::rotl(dest.w[3] ^ w13, 1);
	const uint32_t w17 = std::rotl(dest.w[2] ^ w14, 1);
	const uint32_t w18 = std::rotl(dest.w[1] ^ w15, 1);
	const uint32_t w19 = std::rotl(dest.w[0] ^ w16, 1);
	dest.w[3]          = w16;
	dest.w[2]          = w17;
	dest.w[1]          = w18;
	dest.w[0]          = w19;
}

static void Sha1Nexte(XmmWords& dest, const XmmWords& src2) {
	const uint32_t tmp = std::rotl(dest.w[3], 30);
	dest.w[3]          = src2.w[3] + tmp;
	dest.w[2]          = src2.w[2];
	dest.w[1]          = src2.w[1];
	dest.w[0]          = src2.w[0];
}

static uint32_t Sha1RoundFunc(uint8_t group, uint32_t b, uint32_t c, uint32_t d) {
	switch (group & 3u) {
		case 0: return (b & c) ^ ((~b) & d);
		case 1: return b ^ c ^ d;
		case 2: return (b & c) ^ (b & d) ^ (c & d);
		default: return b ^ c ^ d;
	}
}

static uint32_t Sha1RoundConstant(uint8_t group) {
	switch (group & 3u) {
		case 0: return 0x5a827999u;
		case 1: return 0x6ed9eba1u;
		case 2: return 0x8f1bbcdcu;
		default: return 0xca62c1d6u;
	}
}

static void Sha1Rnds4(XmmWords& dest, const XmmWords& src2, uint8_t imm8) {
	const uint8_t  group = imm8 & 3u;
	const uint32_t k     = Sha1RoundConstant(group);
	const uint32_t w[4]  = {src2.w[3], src2.w[2], src2.w[1], src2.w[0]};

	uint32_t a = dest.w[3];
	uint32_t b = dest.w[2];
	uint32_t c = dest.w[1];
	uint32_t d = dest.w[0];
	uint32_t e = 0;

	for (unsigned int round = 0; round < 4u; round++) {
		uint32_t term = Sha1RoundFunc(group, b, c, d) + std::rotl(a, 5) + w[round] + k;
		if (round > 0u) {
			term += e;
		}
		const uint32_t a1 = term;
		e                 = d;
		d                 = c;
		c                 = std::rotl(b, 30);
		b                 = a;
		a                 = a1;
	}

	dest.w[3] = a;
	dest.w[2] = b;
	dest.w[1] = c;
	dest.w[0] = d;
}

static uint32_t Sha256Sigma0(uint32_t x) {
	return std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3u);
}

static uint32_t Sha256Sigma1(uint32_t x) {
	return std::rotr(x, 17) ^ std::rotr(x, 19) ^ (x >> 10u);
}

static uint32_t Sha256Sum0(uint32_t x) {
	return std::rotr(x, 2) ^ std::rotr(x, 13) ^ std::rotr(x, 22);
}

static uint32_t Sha256Sum1(uint32_t x) {
	return std::rotr(x, 6) ^ std::rotr(x, 11) ^ std::rotr(x, 25);
}

static uint32_t Sha256Ch(uint32_t e, uint32_t f, uint32_t g) {
	return (e & f) ^ ((~e) & g);
}

static uint32_t Sha256Maj(uint32_t a, uint32_t b, uint32_t c) {
	return (a & b) ^ (a & c) ^ (b & c);
}

static void Sha256Msg1(XmmWords& dest, const XmmWords& src2) {
	const uint32_t w4 = src2.w[0];
	const uint32_t w3 = dest.w[3];
	const uint32_t w2 = dest.w[2];
	const uint32_t w1 = dest.w[1];
	const uint32_t w0 = dest.w[0];
	dest.w[3]         = w3 + Sha256Sigma0(w4);
	dest.w[2]         = w2 + Sha256Sigma0(w3);
	dest.w[1]         = w1 + Sha256Sigma0(w2);
	dest.w[0]         = w0 + Sha256Sigma0(w1);
}

static void Sha256Msg2(XmmWords& dest, const XmmWords& src2) {
	const uint32_t w14 = src2.w[2];
	const uint32_t w15 = src2.w[3];
	const uint32_t w16 = dest.w[0] + Sha256Sigma1(w14);
	const uint32_t w17 = dest.w[1] + Sha256Sigma1(w15);
	const uint32_t w18 = dest.w[2] + Sha256Sigma1(w16);
	const uint32_t w19 = dest.w[3] + Sha256Sigma1(w17);
	dest.w[3]          = w19;
	dest.w[2]          = w18;
	dest.w[1]          = w17;
	dest.w[0]          = w16;
}

static void Sha256Rnds2(XmmWords& dest, const XmmWords& src2, const XmmWords& xmm0) {
	uint32_t a = src2.w[3];
	uint32_t b = src2.w[2];
	uint32_t c = dest.w[3];
	uint32_t d = dest.w[2];
	uint32_t e = src2.w[1];
	uint32_t f = src2.w[0];
	uint32_t g = dest.w[1];
	uint32_t h = dest.w[0];

	for (unsigned int round = 0; round < 2u; round++) {
		const uint32_t wk = xmm0.w[round];
		const uint32_t t1 = Sha256Ch(e, f, g) + Sha256Sum1(e) + wk + h;
		const uint32_t t2 = Sha256Maj(a, b, c) + Sha256Sum0(a);
		const uint32_t a1 = t1 + t2;
		const uint32_t e1 = t1 + d;
		const uint32_t b1 = a;
		const uint32_t c1 = b;
		const uint32_t d1 = c;
		const uint32_t f1 = e;
		const uint32_t g1 = f;
		const uint32_t h1 = g;
		a                 = a1;
		b                 = b1;
		c                 = c1;
		d                 = d1;
		e                 = e1;
		f                 = f1;
		g                 = g1;
		h                 = h1;
	}

	dest.w[3] = a;
	dest.w[2] = b;
	dest.w[1] = e;
	dest.w[0] = f;
}

struct ShaNiInsn {
	uint8_t escape;
	uint8_t opcode;
	uint8_t imm8;
	uint8_t rex;
	size_t  modrm_offset;
	size_t  length;
};

static bool DecodeShaNiInsn(const uint8_t* rip, ShaNiInsn& insn) {
	size_t  offset = 0;
	uint8_t rex    = 0;
	if ((rip[0] & 0xf0u) == 0x40u) {
		rex    = rip[0];
		offset = 1;
	}

	if (rip[offset] != 0x0f) {
		return false;
	}

	if (rip[offset + 1] == 0x38) {
		const uint8_t op = rip[offset + 2];
		if (op != 0xc8 && op != 0xc9 && op != 0xca && op != 0xcb && op != 0xcc && op != 0xcd) {
			return false;
		}
		insn.escape       = 0x38;
		insn.opcode       = op;
		insn.imm8         = 0;
		insn.rex          = rex;
		insn.modrm_offset = offset + 3;
	} else if (rip[offset + 1] == 0x3a && rip[offset + 2] == 0xcc) {
		insn.escape       = 0x3a;
		insn.opcode       = 0xcc;
		insn.rex          = rex;
		insn.modrm_offset = offset + 3;
	} else {
		return false;
	}

	const uint8_t modrm = rip[insn.modrm_offset];
	const uint8_t mod   = modrm >> 6u;
	const uint8_t rm    = modrm & 0x07u;
	size_t        end   = insn.modrm_offset + 1;

	if (mod != 3u) {
		uint8_t sib_base = 0xffu;
		if (rm == 4u) {
			sib_base = rip[end] & 0x07u;
			end++;
		}

		if (mod == 0u && (rm == 5u || (rm == 4u && sib_base == 5u))) {
			end += 4;
		} else if (mod == 1u) {
			end++;
		} else if (mod == 2u) {
			end += 4;
		}
	}

	if (insn.escape == 0x3a) {
		insn.imm8 = rip[end];
		end++;
	}

	insn.length = end;
	return true;
}

static bool ShaNiModrmIsRegister(uint8_t modrm) {
	return (modrm & 0xc0u) == 0xc0u;
}

static uint8_t ShaNiRegIndex(uint8_t modrm, uint8_t rex, bool reg_field) {
	if (reg_field) {
		return ((modrm >> 3u) & 0x07u) | ((rex & 0x04u) << 1u);
	}
	return (modrm & 0x07u) | ((rex & 0x01u) << 3u);
}

static bool ResolveShaNiMemoryAddress(const uint8_t* rip, const ShaNiInsn&    insn,
                                      const uint64_t (&gpr)[16], const void*& address) {
	const uint8_t modrm = rip[insn.modrm_offset];
	const uint8_t mod   = modrm >> 6u;
	const uint8_t rm    = modrm & 0x07u;
	if (mod == 3u) {
		return false;
	}

	size_t   offset = insn.modrm_offset + 1;
	uint64_t result = 0;

	if (rm == 4u) {
		const uint8_t sib       = rip[offset++];
		const uint8_t scale     = sib >> 6u;
		const uint8_t index_low = (sib >> 3u) & 0x07u;
		const uint8_t base_low  = sib & 0x07u;
		const bool    has_index = index_low != 4u || (insn.rex & 0x02u) != 0;
		const bool    has_base  = mod != 0u || base_low != 5u;

		if (has_base) {
			const uint8_t base = base_low | ((insn.rex & 0x01u) << 3u);
			result += gpr[base];
		}
		if (has_index) {
			const uint8_t index = index_low | ((insn.rex & 0x02u) << 2u);
			result += gpr[index] << scale;
		}

		if (!has_base) {
			int32_t displacement = 0;
			std::memcpy(&displacement, rip + offset, sizeof(displacement));
			result += static_cast<uint64_t>(static_cast<int64_t>(displacement));
			offset += sizeof(displacement);
		}
	} else if (mod == 0u && rm == 5u) {
		int32_t displacement = 0;
		std::memcpy(&displacement, rip + offset, sizeof(displacement));
		result = reinterpret_cast<uint64_t>(rip + insn.length) +
		         static_cast<uint64_t>(static_cast<int64_t>(displacement));
		offset += sizeof(displacement);
	} else {
		const uint8_t base = rm | ((insn.rex & 0x01u) << 3u);
		result             = gpr[base];
	}

	if (mod == 1u) {
		const auto displacement = static_cast<int8_t>(rip[offset]);
		result += static_cast<uint64_t>(static_cast<int64_t>(displacement));
	} else if (mod == 2u) {
		int32_t displacement = 0;
		std::memcpy(&displacement, rip + offset, sizeof(displacement));
		result += static_cast<uint64_t>(static_cast<int64_t>(displacement));
	}

	address = reinterpret_cast<const void*>(result);
	return true;
}

static ZydisMnemonic ExecuteShaNiInsn(const ShaNiInsn& insn, const XmmWords& src2,
                                      const XmmWords& xmm0, XmmWords& dest) {
	if (insn.escape == 0x3a && insn.opcode == 0xcc) {
		Sha1Rnds4(dest, src2, insn.imm8);
		return ZYDIS_MNEMONIC_SHA1RNDS4;
	}

	// DecodeShaNiInsn accepts only opcodes 0xc8-0xcd.
	switch (insn.opcode) {
		case 0xc8: Sha1Nexte(dest, src2); return ZYDIS_MNEMONIC_SHA1NEXTE;
		case 0xc9: Sha1Msg1(dest, src2); return ZYDIS_MNEMONIC_SHA1MSG1;
		case 0xca: Sha1Msg2(dest, src2); return ZYDIS_MNEMONIC_SHA1MSG2;
		case 0xcb: Sha256Rnds2(dest, src2, xmm0); return ZYDIS_MNEMONIC_SHA256RNDS2;
		case 0xcc: Sha256Msg1(dest, src2); return ZYDIS_MNEMONIC_SHA256MSG1;
		default: Sha256Msg2(dest, src2); return ZYDIS_MNEMONIC_SHA256MSG2;
	}
}

// Keep instruction semantics shared; only access to the saved host context differs.
struct Context {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	PCONTEXT native;

	[[nodiscard]] uint64_t Rip() const { return native->Rip; }
	void                   Advance(size_t length) { native->Rip += length; }
	[[nodiscard]] void*    Xmm(uint8_t index) const { return &native->Xmm0 + index; }

	[[nodiscard]] auto& Gpr(uint8_t index) const {
		DWORD64* registers[] = {&native->Rax, &native->Rcx, &native->Rdx, &native->Rbx,
		                        &native->Rsp, &native->Rbp, &native->Rsi, &native->Rdi,
		                        &native->R8,  &native->R9,  &native->R10, &native->R11,
		                        &native->R12, &native->R13, &native->R14, &native->R15};
		return *registers[index];
	}

	// The upper half of a YMM register, or null while the saved context lacks it: it is zero then.
	[[nodiscard]] void* UpperYmm(uint8_t index) const {
		if ((native->ContextFlags & CONTEXT_XSTATE) != CONTEXT_XSTATE) {
			return nullptr;
		}
		DWORD64 features = 0;
		if (!GetXStateFeaturesMask(native, &features) || (features & XSTATE_MASK_AVX) == 0) {
			return nullptr; // An absent AVX component restores zeroes.
		}
		DWORD size = 0;
		auto* ymm = static_cast<M128A*>(LocateXStateFeature(native, XSTATE_AVX, &size));
		return ymm != nullptr && size >= (index + 1u) * sizeof(M128A) ? &ymm[index] : nullptr;
	}
#elif defined(__APPLE__)
	ucontext_t* native;

	[[nodiscard]] uint64_t Rip() const {
		return static_cast<uint64_t>(native->uc_mcontext->__ss.__rip);
	}
	void Advance(size_t length) {
		native->uc_mcontext->__ss.__rip += static_cast<uint64_t>(length);
	}
	[[nodiscard]] auto& Gpr(uint8_t index) const {
		auto*     state       = &native->uc_mcontext->__ss;
		uint64_t* registers[] = {&state->__rax, &state->__rcx, &state->__rdx, &state->__rbx,
		                         &state->__rsp, &state->__rbp, &state->__rsi, &state->__rdi,
		                         &state->__r8,  &state->__r9,  &state->__r10, &state->__r11,
		                         &state->__r12, &state->__r13, &state->__r14, &state->__r15};
		return *registers[index];
	}
	// Darwin names the XMM file __fpu_xmm0..__fpu_xmm15 instead of exposing an array.
	[[nodiscard]] void* Xmm(uint8_t index) const {
		auto* fs = &native->uc_mcontext->__fs;
		switch (index) {
			case 0: return &fs->__fpu_xmm0;
			case 1: return &fs->__fpu_xmm1;
			case 2: return &fs->__fpu_xmm2;
			case 3: return &fs->__fpu_xmm3;
			case 4: return &fs->__fpu_xmm4;
			case 5: return &fs->__fpu_xmm5;
			case 6: return &fs->__fpu_xmm6;
			case 7: return &fs->__fpu_xmm7;
			case 8: return &fs->__fpu_xmm8;
			case 9: return &fs->__fpu_xmm9;
			case 10: return &fs->__fpu_xmm10;
			case 11: return &fs->__fpu_xmm11;
			case 12: return &fs->__fpu_xmm12;
			case 13: return &fs->__fpu_xmm13;
			case 14: return &fs->__fpu_xmm14;
			case 15: return &fs->__fpu_xmm15;
			default: return nullptr;
		}
	}
	// The kernel hands AVX threads the longer context that carries YMM[255:128]; a plain SSE
	// context has no such state to clear.
	[[nodiscard]] void* UpperYmm(uint8_t index) const {
		if (index >= 16 || native->uc_mcsize < sizeof(_STRUCT_MCONTEXT_AVX64)) {
			return nullptr;
		}
		auto* avx = reinterpret_cast<_STRUCT_MCONTEXT_AVX64*>(native->uc_mcontext);
		return &avx->__fs.__fpu_ymmh0 + index;
	}
#else
	ucontext_t* native;

	[[nodiscard]] uint64_t Rip() const {
		return static_cast<uint64_t>(native->uc_mcontext.gregs[REG_RIP]);
	}
	void Advance(size_t length) {
		native->uc_mcontext.gregs[REG_RIP] += static_cast<greg_t>(length);
	}
	[[nodiscard]] void* Xmm(uint8_t index) const {
		if (native->uc_mcontext.fpregs == nullptr) {
			return nullptr;
		}
		return native->uc_mcontext.fpregs->_xmm[index].element;
	}

	[[nodiscard]] auto& Gpr(uint8_t index) const {
		constexpr int registers[] = {REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP,
		                             REG_RSI, REG_RDI, REG_R8,  REG_R9,  REG_R10, REG_R11,
		                             REG_R12, REG_R13, REG_R14, REG_R15};
		return native->uc_mcontext.gregs[registers[index]];
	}

	[[nodiscard]] void* UpperYmm(uint8_t index) const {
		// Linux signal frames use the standard XSAVE layout. An absent AVX component
		// already restores the architectural initial value (all zeroes).
		auto*    state    = reinterpret_cast<uint8_t*>(native->uc_mcontext.fpregs);
		uint32_t magic    = 0;
		uint32_t size     = 0;
		uint64_t features = 0;
		std::memcpy(&magic, state + 464, sizeof(magic));
		if (magic != 0x46505853) {
			return nullptr;
		}
		std::memcpy(&size, state + 480, sizeof(size));
		if (size < 832) {
			return nullptr;
		}
		std::memcpy(&features, state + 512, sizeof(features));
		return (features & 4) != 0 ? state + 576 + index * 16 : nullptr;
	}
#endif

	void ClearUpperYmm(uint8_t index) const {
		if (auto* upper = UpperYmm(index); upper != nullptr) {
			std::memset(upper, 0, 16);
		}
	}

	[[nodiscard]] uint64_t GetFlags() const {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		return native->EFlags;
#elif defined(__APPLE__)
		return static_cast<uint64_t>(native->uc_mcontext->__ss.__rflags);
#else
		return static_cast<uint64_t>(native->uc_mcontext.gregs[REG_EFL]);
#endif
	}

	void SetFlags(uint64_t flags) const {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		native->EFlags = static_cast<DWORD>(flags);
#elif defined(__APPLE__)
		native->uc_mcontext->__ss.__rflags = flags;
#else
		native->uc_mcontext.gregs[REG_EFL] = static_cast<greg_t>(flags);
#endif
	}

	void LoadGprs(uint64_t (&gpr)[16]) const {
		for (uint8_t i = 0; i < 16; ++i) {
			gpr[i] = static_cast<uint64_t>(Gpr(i));
		}
	}
};

// Names each trap-emulated instruction once, at its first guest address. Reading the flag before
// the exchange keeps repeated traps from writing its cache line.
static void LogFirstTrap(const Context& context, ZydisMnemonic mnemonic) {
	static std::atomic_bool logged_traps[ZYDIS_MNEMONIC_MAX_VALUE + 1];
	auto&                   logged = logged_traps[mnemonic];
	if (!logged.load(std::memory_order_relaxed) &&
	    !logged.exchange(true, std::memory_order_relaxed)) {
		Log::WriteToConsoleAndLog(
		    fmt::format("AMD CPU compatibility: trapping {} (first at 0x{:x})\n",
			            ZydisMnemonicGetString(mnemonic), context.Rip()));
	}
}

#if !defined(__APPLE__)

static bool TryEmulateShaNi(Context& context) {
	const auto* rip = reinterpret_cast<const uint8_t*>(context.Rip());
	ShaNiInsn   insn {};
	if (!DecodeShaNiInsn(rip, insn)) {
		return false;
	}

	const uint8_t modrm_byte = rip[insn.modrm_offset];
	const uint8_t dest_index = ShaNiRegIndex(modrm_byte, insn.rex, true);
	auto*         dest_xmm   = context.Xmm(dest_index);
	auto*         xmm0       = context.Xmm(0);
	if (dest_xmm == nullptr || xmm0 == nullptr) {
		return false;
	}

	XmmWords dest {};
	XmmWords src2 {};
	XmmWords xmm0_words {};
	std::memcpy(&dest, dest_xmm, sizeof(dest));
	std::memcpy(&xmm0_words, xmm0, sizeof(xmm0_words));

	if (ShaNiModrmIsRegister(modrm_byte)) {
		const uint8_t src_index = ShaNiRegIndex(modrm_byte, insn.rex, false);
		auto*         src_xmm   = context.Xmm(src_index);
		if (src_xmm == nullptr) {
			return false;
		}
		std::memcpy(&src2, src_xmm, sizeof(src2));
	} else {
		uint64_t    gpr[16] {};
		const void* source = nullptr;
		context.LoadGprs(gpr);
		if (!ResolveShaNiMemoryAddress(rip, insn, gpr, source)) {
			return false;
		}
		std::memcpy(&src2, source, sizeof(src2));
	}

	const auto mnemonic = ExecuteShaNiInsn(insn, src2, xmm0_words, dest);
	std::memcpy(dest_xmm, &dest, sizeof(dest));
	LogFirstTrap(context, mnemonic);
	context.Advance(insn.length);
	return true;
}

#endif

static bool TryEmulateSse4a(Context& context) {
	const auto*   rip    = reinterpret_cast<const uint8_t*>(context.Rip());
	const uint8_t prefix = rip[0];
	if (prefix != 0x66 && prefix != 0xf2) {
		return false;
	}

	size_t  offset = 1;
	uint8_t rex    = 0;
	if ((rip[offset] & 0xf0u) == 0x40u) {
		rex = rip[offset++];
	}
	if (rip[offset] != 0x0f) {
		return false;
	}
	const bool register_form = rip[offset + 1] == 0x79;
	if (rip[offset + 1] != 0x78 && !register_form) {
		return false;
	}

	const uint8_t modrm = rip[offset + 2];
	if ((modrm & 0xc0u) != 0xc0u) {
		return false;
	}

	const uint8_t reg = ((modrm >> 3u) & 0x07u) | ((rex & 0x04u) << 1u);
	const uint8_t rm  = (modrm & 0x07u) | ((rex & 0x01u) << 3u);

	// Immediate EXTRQ encodes its destination in r/m; the two-register form uses reg.
	uint8_t dest_index = reg;
	if (prefix == 0x66 && !register_form) {
		dest_index = rm;
	}
	auto* dest_xmm = context.Xmm(dest_index);
	auto* src_xmm  = context.Xmm(rm);
	if (dest_xmm == nullptr || src_xmm == nullptr) {
		return false;
	}
	uint64_t dest[2] {};
	uint64_t source[2] {};
	std::memcpy(dest, dest_xmm, sizeof(dest));
	std::memcpy(source, src_xmm, sizeof(source));
	uint8_t length             = 0;
	uint8_t index              = 0;
	size_t  instruction_length = offset + 3;
	if (register_form) {
		// EXTRQ controls occupy the low quadword; INSERTQ uses the upper quadword.
		const uint64_t controls = source[prefix == 0x66 ? 0 : 1];
		length                  = static_cast<uint8_t>(controls);
		index                   = static_cast<uint8_t>(controls >> 8u);
	} else {
		length = rip[offset + 3];
		index  = rip[offset + 4];
		instruction_length += 2;
	}
	if (prefix == 0x66) {
		dest[0] = ExtractBitField(dest[0], length, index);
		dest[1] = 0;
	} else {
		dest[0] = InsertBitField(dest[0], source[0], length, index);
	}
	std::memcpy(dest_xmm, dest, sizeof(dest));
	LogFirstTrap(context, prefix == 0x66 ? ZYDIS_MNEMONIC_EXTRQ : ZYDIS_MNEMONIC_INSERTQ);
	context.Advance(instruction_length);
	return true;
}

static bool ReadTscAux(uint32_t& auxiliary) {
	uint32_t eax = 0;
	uint32_t ebx = 0;
	uint32_t ecx = 0;
	uint32_t edx = 0;
	if (!__get_cpuid(0x80000001u, &eax, &ebx, &ecx, &edx) || (edx & (1u << 27u)) == 0) {
		return false;
	}
	asm volatile("rdtscp" : "=a"(eax), "=d"(edx), "=c"(auxiliary));
	return true;
}

static void FlushCacheLine(uint64_t address, ZydisRegister segment) {
	// Preserve FS/GS addressing rather than treating a segment-relative offset as a pointer.
	if (segment == ZYDIS_REGISTER_FS) {
		asm volatile("clflush %%fs:(%0)" : : "r"(address) : "memory");
	} else if (segment == ZYDIS_REGISTER_GS) {
		asm volatile("clflush %%gs:(%0)" : : "r"(address) : "memory");
	} else {
		_mm_clflush(reinterpret_cast<const void*>(address));
	}
}

static bool TryEmulateCpuExtensions(Context& context) {
	ZydisDecoder            decoder {};
	ZydisDecodedInstruction instruction {};
	ZydisDecodedOperand     operands[ZYDIS_MAX_OPERAND_COUNT] {};
	if (!ZYAN_SUCCESS(
	        ZydisDecoderInit(&decoder, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64)) ||
	    !ZYAN_SUCCESS(ZydisDecoderDecodeFull(&decoder, reinterpret_cast<const void*>(context.Rip()),
	                                         ZYDIS_MAX_INSTRUCTION_LENGTH, &instruction,
	                                         operands))) {
		return false;
	}
	if (instruction.mnemonic == ZYDIS_MNEMONIC_RDPID &&
	    operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER) {
		const auto reg_class = ZydisRegisterGetClass(operands[0].reg.value);
		const auto index     = ZydisRegisterGetId(operands[0].reg.value);
		uint32_t   auxiliary = 0;
		if ((reg_class != ZYDIS_REGCLASS_GPR32 && reg_class != ZYDIS_REGCLASS_GPR64) || index < 0 ||
		    index >= 16 || !ReadTscAux(auxiliary)) {
			return false;
		}
		// RDPID and guest RDTSCP observe the same host TSC_AUX; only RDPID's destination changes.
		context.Gpr(static_cast<uint8_t>(index)) = auxiliary;
	} else if (instruction.mnemonic == ZYDIS_MNEMONIC_CLZERO) {
		// Zydis exposes rAX as a register, so a segment base cannot be recovered from the operand.
		for (unsigned i = 0; i < instruction.raw.prefix_count; ++i) {
			const auto prefix = instruction.raw.prefixes[i].value;
			if (prefix == 0x64 || prefix == 0x65) return false;
		}
		constexpr uintptr_t line_size = 64;
		const auto rax = static_cast<uintptr_t>(context.Gpr(0));
		const auto address = instruction.address_width == 32 ? static_cast<uint32_t>(rax) : rax;
		auto* line = reinterpret_cast<__m128i*>(address & ~(line_size - 1));
		for (size_t i = 0; i < line_size / sizeof(*line); ++i) {
			_mm_stream_si128(line + i, _mm_setzero_si128());
		}
	} else if (instruction.mnemonic == ZYDIS_MNEMONIC_CLWB &&
	           operands[0].type == ZYDIS_OPERAND_TYPE_MEMORY) {
		ZydisRegisterContext registers {};
		for (uint8_t i = 0; i < 16; ++i) {
			const auto value                         = static_cast<uint64_t>(context.Gpr(i));
			registers.values[ZYDIS_REGISTER_RAX + i] = value;
			registers.values[ZYDIS_REGISTER_EAX + i] = static_cast<uint32_t>(value);
		}
		uint64_t address = 0;
		if (!ZYAN_SUCCESS(ZydisCalcAbsoluteAddressEx(&instruction, &operands[0], context.Rip(),
		                                             &registers, &address))) {
			return false;
		}
		FlushCacheLine(address, operands[0].mem.segment);
	} else {
		return false;
	}
	LogFirstTrap(context, instruction.mnemonic);
	context.Advance(instruction.length);
	return true;
}

static bool TryEmulateCounterTrap(Context& context) {
	if (g_counter_reader == nullptr ||
	    std::memcmp(reinterpret_cast<const void*>(context.Rip()), CounterTrap.data(),
	                CounterTrap.size()) != 0) {
		return false;
	}
	const uint64_t counter = g_counter_reader();
	context.Gpr(0)         = static_cast<uint32_t>(counter);
	context.Gpr(2)         = counter >> 32u;
	LogFirstTrap(context, ZYDIS_MNEMONIC_RDTSC);
	context.Advance(CounterTrap.size());
	return true;
}

static bool TryEmulateMonitorxMwaitx(Context& context) {
	const auto* rip = reinterpret_cast<const uint8_t*>(context.Rip());
	if (rip[0] != 0x0f || rip[1] != 0x01 || (rip[2] != 0xfa && rip[2] != 0xfb)) {
		return false;
	}

	// Approximate AMD MONITORX/MWAITX as no-op/yield.
	if (rip[2] == 0xfb) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		SwitchToThread();
#else
		::sched_yield();
#endif
	}
	LogFirstTrap(context, rip[2] == 0xfb ? ZYDIS_MNEMONIC_MWAITX : ZYDIS_MNEMONIC_MONITORX);
	context.Advance(3);
	return true;
}

static uint32_t ReciprocalSquareRoot(uint32_t bits) {
	const uint32_t magnitude = bits & 0x7fffffffu;
	const uint32_t exponent  = magnitude & 0x7f800000u;
	if (exponent == 0) {
		// RSQRT treats denormals as signed zero regardless of MXCSR.DAZ.
		return (bits & 0x80000000u) | 0x7f800000u;
	}
	if (magnitude > 0x7f800000u) {
		return bits | 0x00400000u; // Quiet NaNs without raising an exception.
	}
	if ((bits & 0x80000000u) != 0) {
		return 0xffc00000u;
	}
	if (magnitude == 0x7f800000u) {
		return 0;
	}

	// A deterministic accurate estimate meets the instruction's relative-error
	// bound without relying on the host vendor's approximation table.
	const __m128d input  = _mm_set_sd(static_cast<double>(std::bit_cast<float>(bits)));
	const __m128d result = _mm_div_sd(_mm_set_sd(1.0), _mm_sqrt_sd(input, input));
	return std::bit_cast<uint32_t>(_mm_cvtss_f32(_mm_cvtsd_ss(_mm_setzero_ps(), result)));
}

static bool TryEmulateReciprocalSquareRoot(Context& context) {
	const auto* rip            = reinterpret_cast<const uint8_t*>(context.Rip());
	size_t      prefix_size    = 0;
	uint8_t     dest_extension = 0;
	uint8_t     src_extension  = 0;
	if (rip[0] == 0xc5 && (rip[1] & 0x7fu) == 0x70u) {
		prefix_size    = 2;
		dest_extension = (~rip[1] & 0x80u) >> 4u;
	} else if (rip[0] == 0xc4 && (rip[1] & 0x1fu) == 1 && (rip[2] & 0x7fu) == 0x70u) {
		prefix_size    = 3;
		dest_extension = (~rip[1] & 0x80u) >> 4u;
		src_extension  = (~rip[1] & 0x20u) >> 2u;
	} else {
		return false;
	}
	if (rip[prefix_size] != 0x52 || (rip[prefix_size + 1] & 0xc0u) != 0xc0u) {
		return false;
	}

	const uint8_t modrm    = rip[prefix_size + 1];
	const uint8_t dest     = ((modrm >> 3u) & 7u) | dest_extension;
	const uint8_t source   = (modrm & 7u) | src_extension;
	auto*         dest_xmm = context.Xmm(dest);
	auto*         src_xmm  = context.Xmm(source);
	if (dest_xmm == nullptr || src_xmm == nullptr) {
		return false;
	}
	XmmWords result {};
	std::memcpy(&result, src_xmm, sizeof(result));
	// RSQRT ignores the rounding mode and never changes guest exception flags.
	// Mask host exceptions while calculating, then restore the handler's state.
	const uint32_t mxcsr = _mm_getcsr();
	_mm_setcsr(0x1f80);
	for (auto& word: result.w) {
		word = ReciprocalSquareRoot(word);
	}
	_mm_setcsr(mxcsr);
	std::memcpy(dest_xmm, &result, sizeof(result));
	context.ClearUpperYmm(dest);
	LogFirstTrap(context, ZYDIS_MNEMONIC_VRSQRTPS);
	context.Advance(prefix_size + 2);
	return true;
}

namespace {

// Whether the instruction stores its whole register operand; the high forms store bytes 8 to 15.
bool IsVectorStore(ZydisMnemonic mnemonic, bool& high) {
	high = false;
	switch (mnemonic) {
		case ZYDIS_MNEMONIC_MOVHPS:
		case ZYDIS_MNEMONIC_MOVHPD:
		case ZYDIS_MNEMONIC_VMOVHPS:
		case ZYDIS_MNEMONIC_VMOVHPD: high = true; return true;
		case ZYDIS_MNEMONIC_MOVUPS:
		case ZYDIS_MNEMONIC_MOVAPS:
		case ZYDIS_MNEMONIC_MOVUPD:
		case ZYDIS_MNEMONIC_MOVAPD:
		case ZYDIS_MNEMONIC_MOVDQU:
		case ZYDIS_MNEMONIC_MOVDQA:
		case ZYDIS_MNEMONIC_MOVNTPS:
		case ZYDIS_MNEMONIC_MOVNTPD:
		case ZYDIS_MNEMONIC_MOVNTDQ:
		case ZYDIS_MNEMONIC_MOVSS:
		case ZYDIS_MNEMONIC_MOVSD:
		case ZYDIS_MNEMONIC_MOVQ:
		case ZYDIS_MNEMONIC_MOVD:
		case ZYDIS_MNEMONIC_MOVLPS:
		case ZYDIS_MNEMONIC_MOVLPD:
		case ZYDIS_MNEMONIC_VMOVUPS:
		case ZYDIS_MNEMONIC_VMOVAPS:
		case ZYDIS_MNEMONIC_VMOVUPD:
		case ZYDIS_MNEMONIC_VMOVAPD:
		case ZYDIS_MNEMONIC_VMOVDQU:
		case ZYDIS_MNEMONIC_VMOVDQA:
		case ZYDIS_MNEMONIC_VMOVNTPS:
		case ZYDIS_MNEMONIC_VMOVNTPD:
		case ZYDIS_MNEMONIC_VMOVNTDQ:
		case ZYDIS_MNEMONIC_VMOVSS:
		case ZYDIS_MNEMONIC_VMOVSD:
		case ZYDIS_MNEMONIC_VMOVQ:
		case ZYDIS_MNEMONIC_VMOVD:
		case ZYDIS_MNEMONIC_VMOVLPS:
		case ZYDIS_MNEMONIC_VMOVLPD: return true;
		default: return false;
	}
}

// Reads a register operand's low 32 bytes; false for register kinds stores do not use here.
bool ReadRegister(const Context& context, ZydisRegister reg, uint8_t (&value)[32]) {
	switch (ZydisRegisterGetClass(reg)) {
		case ZYDIS_REGCLASS_GPR8:
		case ZYDIS_REGCLASS_GPR16:
		case ZYDIS_REGCLASS_GPR32:
		case ZYDIS_REGCLASS_GPR64: {
			// Byte register ids are not register numbers: SIL, for one, is 10.
			const auto index = ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, reg) -
			                   ZYDIS_REGISTER_RAX;
			auto whole = static_cast<uint64_t>(context.Gpr(static_cast<uint8_t>(index)));
			if (reg >= ZYDIS_REGISTER_AH && reg <= ZYDIS_REGISTER_BH) {
				whole >>= 8u;
			}
			std::memcpy(value, &whole, sizeof(whole));
			return true;
		}
		case ZYDIS_REGCLASS_XMM:
		case ZYDIS_REGCLASS_YMM: {
			const auto  index = static_cast<uint8_t>(ZydisRegisterGetId(reg));
			const auto* low   = index < 16 ? context.Xmm(index) : nullptr;
			if (low == nullptr) {
				return false;
			}
			std::memcpy(value, low, 16);
			if (const auto* upper = context.UpperYmm(index); upper != nullptr) {
				std::memcpy(value + 16, upper, 16);
			}
			return true;
		}
		default: return false;
	}
}

// STOS and MOVS, with or without REP. The registers tell how far the instruction got, so it goes on
// from the first element past the bytes stored here.
bool TryEmulateStringStore(Context& context, const ZydisDecodedInstruction& instruction,
                           uint32_t bytes, uint64_t fault_vaddr, StoreWriter write) {
	constexpr uint64_t PageSize      = 4096;
	constexpr uint64_t DirectionFlag = 1u << 10u;
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	const uint64_t flags = context.native->EFlags;
#elif defined(__APPLE__)
	const uint64_t flags = context.native->uc_mcontext->__ss.__rflags;
#else
	const auto flags = static_cast<uint64_t>(context.native->uc_mcontext.gregs[REG_EFL]);
#endif
	auto&      rax         = context.Gpr(0);
	auto&      rcx         = context.Gpr(1);
	auto&      rsi         = context.Gpr(6);
	auto&      rdi         = context.Gpr(7);
	const auto destination = static_cast<uint64_t>(rdi);
	const bool repeat      = (instruction.attributes & ZYDIS_ATTRIB_HAS_REP) != 0;
	const auto left        = repeat ? static_cast<uint64_t>(rcx) : 1u;
	const bool copy        = instruction.mnemonic == ZYDIS_MNEMONIC_MOVSB ||
	                         instruction.mnemonic == ZYDIS_MNEMONIC_MOVSW ||
	                         instruction.mnemonic == ZYDIS_MNEMONIC_MOVSD ||
	                         instruction.mnemonic == ZYDIS_MNEMONIC_MOVSQ;
	const bool fill        = instruction.mnemonic == ZYDIS_MNEMONIC_STOSB ||
	                         instruction.mnemonic == ZYDIS_MNEMONIC_STOSW ||
	                         instruction.mnemonic == ZYDIS_MNEMONIC_STOSD ||
	                         instruction.mnemonic == ZYDIS_MNEMONIC_STOSQ;
	if ((!copy && !fill) || instruction.address_width != 64 || (flags & DirectionFlag) != 0 ||
	    (instruction.attributes & ZYDIS_ATTRIB_HAS_SEGMENT) != 0 || left == 0 ||
	    std::ranges::any_of(instruction.raw.prefixes, [](const auto& p) { return p.value == 0xf2; }) ||
	    fault_vaddr < destination || fault_vaddr - destination >= bytes) {
		return false;
	}
	// At least one element, which can cross into the next page.
	const auto page_left = PageSize - destination % PageSize;
	const auto count     = std::min(left, std::max<uint64_t>(page_left / bytes, 1u));
	const auto size      = count * bytes;
	uint8_t    data[PageSize];
	if (copy) {
		const auto source = static_cast<uint64_t>(rsi);
		if (source < destination + size && destination < source + size) {
			return false; // Later elements would read earlier ones.
		}
		std::memcpy(data, reinterpret_cast<const void*>(source), size);
	} else {
		for (uint64_t at = 0; at < size; at += bytes) {
			std::memcpy(data + at, &rax, bytes);
		}
	}
	if (!write(destination, data, size)) {
		return false;
	}
	rdi += size;
	if (copy) {
		rsi += size;
	}
	if (repeat) {
		rcx -= count;
	}
	if (count == left) {
		context.Advance(instruction.length);
	}
	return true;
}

bool EmulateExtractStoresEnabled() noexcept {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_EMULATE_EXTRACT_STORES");
		return value == nullptr || value[0] != '0';
	}();
	return enabled;
}

bool IsExtractStore(ZydisMnemonic mnemonic, uint32_t& expected_bytes) noexcept {
	switch (mnemonic) {
		case ZYDIS_MNEMONIC_EXTRACTPS:
		case ZYDIS_MNEMONIC_VEXTRACTPS:
		case ZYDIS_MNEMONIC_PEXTRD:
		case ZYDIS_MNEMONIC_VPEXTRD: expected_bytes = 4; return true;
		case ZYDIS_MNEMONIC_PEXTRB:
		case ZYDIS_MNEMONIC_VPEXTRB: expected_bytes = 1; return true;
		case ZYDIS_MNEMONIC_PEXTRW:
		case ZYDIS_MNEMONIC_VPEXTRW: expected_bytes = 2; return true;
		case ZYDIS_MNEMONIC_PEXTRQ:
		case ZYDIS_MNEMONIC_VPEXTRQ: expected_bytes = 8; return true;
		default: return false;
	}
}

bool EmulateStore(Context& context, const ZydisDecodedInstruction& instruction,
                  const ZydisDecodedOperand* operands, uint64_t fault_vaddr, StoreWriter write,
                  bool& decoded) {
	const auto&    target = operands[0];
	const uint32_t bytes  = target.size / 8u;
	if (target.type != ZYDIS_OPERAND_TYPE_MEMORY || bytes == 0 || bytes > 32) {
		return false;
	}
	if (instruction.meta.category == ZYDIS_CATEGORY_STRINGOP) {
		decoded = true;
		return TryEmulateStringStore(context, instruction, bytes, fault_vaddr, write);
	}
	if (target.mem.type != ZYDIS_MEMOP_TYPE_MEM || target.mem.segment == ZYDIS_REGISTER_FS ||
	    target.mem.segment == ZYDIS_REGISTER_GS || instruction.encoding == ZYDIS_INSTRUCTION_ENCODING_EVEX) {
		return false;
	}
	const auto& source        = operands[1];
	uint8_t     value[32] {};
	uint32_t    offset        = 0;
	bool        high          = false;
	uint32_t    extract_bytes = 0;
	if (IsExtractStore(instruction.mnemonic, extract_bytes)) {
		if (!EmulateExtractStoresEnabled() || instruction.operand_count_visible != 3 ||
		    bytes != extract_bytes || source.type != ZYDIS_OPERAND_TYPE_REGISTER ||
		    ZydisRegisterGetClass(source.reg.value) != ZYDIS_REGCLASS_XMM ||
		    operands[2].type != ZYDIS_OPERAND_TYPE_IMMEDIATE ||
		    !ReadRegister(context, source.reg.value, value)) {
			return false;
		}
		const uint32_t lanes = 16u / bytes;
		offset = (static_cast<uint32_t>(operands[2].imm.value.u) & (lanes - 1u)) * bytes;
	} else if (instruction.mnemonic == ZYDIS_MNEMONIC_MOV && source.type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
		std::memcpy(value, &source.imm.value.u, sizeof(source.imm.value.u)); // Sign-extended.
	} else if (source.type != ZYDIS_OPERAND_TYPE_REGISTER ||
	           !ReadRegister(context, source.reg.value, value)) {
		return false;
	} else if (instruction.mnemonic == ZYDIS_MNEMONIC_VEXTRACTF128 ||
	           instruction.mnemonic == ZYDIS_MNEMONIC_VEXTRACTI128) {
		offset = (operands[2].imm.value.u & 1u) != 0 ? 16u : 0u;
	} else if (IsVectorStore(instruction.mnemonic, high)) {
		offset = high ? 8u : 0u;
	} else if (instruction.mnemonic != ZYDIS_MNEMONIC_MOV &&
	           instruction.mnemonic != ZYDIS_MNEMONIC_MOVNTI) {
		return false;
	}

	ZydisRegisterContext registers {};
	for (uint8_t i = 0; i < 16; ++i) {
		const auto gpr                           = static_cast<uint64_t>(context.Gpr(i));
		registers.values[ZYDIS_REGISTER_RAX + i] = gpr;
		registers.values[ZYDIS_REGISTER_EAX + i] = static_cast<uint32_t>(gpr);
	}
	uint64_t address = 0;
	if (!ZYAN_SUCCESS(ZydisCalcAbsoluteAddressEx(&instruction, &target, context.Rip(), &registers,
	                                             &address)) ||
	    fault_vaddr < address || fault_vaddr - address >= bytes) {
		return false;
	}
	decoded = true;
	if (!write(address, value + offset, bytes)) {
		return false;
	}
	context.Advance(instruction.length);
	return true;
}

bool DecodeInstruction(const Context& context, ZydisDecodedInstruction& instruction,
                       ZydisDecodedOperand (&operands)[ZYDIS_MAX_OPERAND_COUNT]) {
	ZydisDecoder decoder {};
	return ZYAN_SUCCESS(
	           ZydisDecoderInit(&decoder, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64)) &&
	       ZYAN_SUCCESS(ZydisDecoderDecodeFull(&decoder,
	                                           reinterpret_cast<const void*>(context.Rip()),
	                                           ZYDIS_MAX_INSTRUCTION_LENGTH, &instruction, operands));
}

// The address of a memory operand; false if the access did not fault in it or its kind is not
// handled here (including EVEX).
bool FindMemoryAccess(const Context& context, const ZydisDecodedInstruction& instruction,
                      const ZydisDecodedOperand& operand, uint64_t fault_vaddr, uint64_t& address) {
	if (operand.mem.type != ZYDIS_MEMOP_TYPE_MEM || operand.mem.segment == ZYDIS_REGISTER_FS ||
	    operand.mem.segment == ZYDIS_REGISTER_GS ||
	    instruction.encoding == ZYDIS_INSTRUCTION_ENCODING_EVEX) {
		return false;
	}
	ZydisRegisterContext registers {};
	for (uint8_t i = 0; i < 16; ++i) {
		const auto gpr                           = static_cast<uint64_t>(context.Gpr(i));
		registers.values[ZYDIS_REGISTER_RAX + i] = gpr;
		registers.values[ZYDIS_REGISTER_EAX + i] = static_cast<uint32_t>(gpr);
	}
	return ZYAN_SUCCESS(ZydisCalcAbsoluteAddressEx(&instruction, &operand, context.Rip(), &registers,
	                                               &address)) &&
	       fault_vaddr >= address && fault_vaddr - address < operand.size / 8u;
}

uint64_t ComputeCmpFlags(uint64_t lhs, uint64_t rhs, uint32_t bits) {
	const uint64_t mask     = bits == 64 ? ~0ull : ((1ull << bits) - 1ull);
	lhs &= mask;
	rhs &= mask;
	const uint64_t res      = (lhs - rhs) & mask;
	const uint32_t sign_bit = bits - 1u;
	uint64_t       flags    = 0;
	if (lhs < rhs) flags |= 1u << 0;                                   // CF
	if ((std::popcount(static_cast<uint8_t>(res)) & 1) == 0) flags |= 1u << 2; // PF
	if ((((lhs ^ rhs ^ res) >> 4u) & 1u) != 0) flags |= 1u << 4;       // AF
	if (res == 0) flags |= 1u << 6;                                    // ZF
	if (((res >> sign_bit) & 1u) != 0) flags |= 1u << 7;               // SF
	if (((((lhs ^ rhs) & (lhs ^ res)) >> sign_bit) & 1u) != 0) flags |= 1u << 11; // OF
	return flags;
}

} // namespace

// The approach and the list of moves follow TryEmulateStore by Jetsku, KytyPS5 25ff9635 (GPL-2.0),
// from KytyPS5-GT7 21246d78a by usa-ratt.
bool TryEmulateStore(void* native_context, uint64_t fault_vaddr, StoreWriter write) {
	Context                 context {static_cast<decltype(Context::native)>(native_context)};
	ZydisDecodedInstruction instruction {};
	ZydisDecodedOperand     operands[ZYDIS_MAX_OPERAND_COUNT] {};
	if (!DecodeInstruction(context, instruction, operands)) {
		return false;
	}
	bool decoded = false;
	if (EmulateStore(context, instruction, operands, fault_vaddr, write, decoded)) {
		return true;
	}
	if (static std::atomic_bool logged[ZYDIS_MNEMONIC_MAX_VALUE + 1];
	    !decoded && !logged[instruction.mnemonic].exchange(true, std::memory_order_relaxed)) {
		std::fprintf(stderr, "[PERF_DIAG] store on GPU data waits: %s at 0x%llx\n",
		             ZydisMnemonicGetString(instruction.mnemonic),
		             static_cast<unsigned long long>(context.Rip()));
	}
	return false;
}

bool TryEmulateLoad(void* native_context, uint64_t fault_vaddr, LoadReader read) {
	Context                 context {static_cast<decltype(Context::native)>(native_context)};
	ZydisDecodedInstruction instruction {};
	ZydisDecodedOperand     operands[ZYDIS_MAX_OPERAND_COUNT] {};
	if (!DecodeInstruction(context, instruction, operands) ||
	    instruction.operand_count_visible != 2) {
		return false;
	}
	const auto& op0 = operands[0];
	const auto& op1 = operands[1];
	if (instruction.mnemonic == ZYDIS_MNEMONIC_CMP) {
		const uint32_t bytes = op0.size / 8u;
		if (op0.type != ZYDIS_OPERAND_TYPE_MEMORY || op1.type != ZYDIS_OPERAND_TYPE_IMMEDIATE ||
		    (bytes != 4 && bytes != 8)) {
			return false;
		}
		uint64_t address = 0;
		if (!FindMemoryAccess(context, instruction, op0, fault_vaddr, address)) {
			return false;
		}
		uint64_t lhs = 0;
		if (!read(address, &lhs, bytes)) {
			return false;
		}
		int64_t rhs_signed = 0;
		switch (op1.size) {
			case 8: rhs_signed = static_cast<int8_t>(op1.imm.value.u); break;
			case 16: rhs_signed = static_cast<int16_t>(op1.imm.value.u); break;
			case 32: rhs_signed = static_cast<int32_t>(op1.imm.value.u); break;
			default: rhs_signed = op1.imm.value.s; break;
		}
		constexpr uint64_t StatusMask = 0x8d5u; // CF, PF, AF, ZF, SF, OF.
		const auto         new_flags  = ComputeCmpFlags(lhs, static_cast<uint64_t>(rhs_signed),
		                                                bytes * 8u);
		context.SetFlags((context.GetFlags() & ~StatusMask) | new_flags);
		context.Advance(instruction.length);
		return true;
	}
	if (op0.type != ZYDIS_OPERAND_TYPE_REGISTER || op1.type != ZYDIS_OPERAND_TYPE_MEMORY) {
		return false;
	}
	bool vector = false;
	bool sign   = false;
	switch (instruction.mnemonic) {
		case ZYDIS_MNEMONIC_MOV:
		case ZYDIS_MNEMONIC_MOVZX: break;
		case ZYDIS_MNEMONIC_MOVSX:
		case ZYDIS_MNEMONIC_MOVSXD: sign = true; break;
		case ZYDIS_MNEMONIC_VMOVSS:
		case ZYDIS_MNEMONIC_VMOVSD:
		case ZYDIS_MNEMONIC_VMOVUPS:
		case ZYDIS_MNEMONIC_VMOVDQU: vector = true; break;
		default: return false;
	}
	const auto     kind  = ZydisRegisterGetClass(op0.reg.value);
	const uint32_t bytes = op1.size / 8u;
	const auto     index = static_cast<uint8_t>(ZydisRegisterGetId(op0.reg.value));
	uint64_t       value[2] {};
	uint64_t       address = 0;
	if ((vector ? kind != ZYDIS_REGCLASS_XMM
	            : kind != ZYDIS_REGCLASS_GPR32 && kind != ZYDIS_REGCLASS_GPR64) ||
	    index >= 16 || bytes == 0 || bytes > (vector ? 16u : 8u) ||
	    !FindMemoryAccess(context, instruction, op1, fault_vaddr, address) ||
	    (vector && context.Xmm(index) == nullptr) || !read(address, value, bytes)) {
		return false;
	}
	if (vector) {
		std::memcpy(context.Xmm(index), value, sizeof(value));
		context.ClearUpperYmm(index);
	} else {
		if (sign) {
			const auto shift = 64u - op1.size;
			value[0] = static_cast<uint64_t>(static_cast<int64_t>(value[0] << shift) >> shift);
		}
		context.Gpr(index) = kind == ZYDIS_REGCLASS_GPR32 ? static_cast<uint32_t>(value[0]) : value[0];
	}
	context.Advance(instruction.length);
	return true;
}

namespace {

// A loop that stores 16 bytes at a time to RDI, from RSI or, for a fill, XMM0. Each round ends with
// the pointers moved and RCX counted down. What follows it needs no register but these.
struct StoreLoop {
	uint32_t length; // Of its code, the branch back included.
	uint32_t first;  // Offset of the first store.
	uint32_t stores;
	bool     copy;
	uint64_t hash; // FNV-1a of its code.

	[[nodiscard]] uint64_t RoundBytes() const { return uint64_t {stores} * 16u; }
};
constexpr std::array StoreLoops {
    StoreLoop {0xe5, 0x67, 16, true, 0xcb7de90afedf4d56},   // memcpy
    StoreLoop {0x111, 0x93, 16, true, 0xa65e0a2f510779ad},  // memcpy, large and aligned
    StoreLoop {0xe5, 0x67, 16, true, 0x29475aede6ea6f86},   // memcpy, large
    StoreLoop {0x1c, 0x00, 4, false, 0x5e2bfd49585beeaa},   // memset
    StoreLoop {0x0d, 0x00, 1, false, 0x53ece4ece65d4ce9},   // memset, large
};
// The stores grow with their displacement and with the register's number.
constexpr std::array<uint8_t, 16> StoreOffsets {0x00, 0x04, 0x09, 0x0e, 0x13, 0x18, 0x1d, 0x22,
                                                0x27, 0x2f, 0x37, 0x3f, 0x47, 0x4f, 0x57, 0x5f};

struct FoundLoop {
	const StoreLoop* loop = nullptr;
	uint64_t         head = 0;
};

FoundLoop FindStoreLoop(uint64_t pc, RangeCheck readable) {
	// VMOVDQA or VMOVNTDQ of an XMM register to [RDI + displacement].
	const auto* code = reinterpret_cast<const uint8_t*>(pc);
	if (code[0] != 0xc5 || (code[2] != 0x7f && code[2] != 0xe7) || (code[3] & 7u) != 7u) [[likely]] {
		return {};
	}
	uint32_t   displacement = 0;
	const auto mode         = code[3] >> 6u;
	if (mode == 1) {
		displacement = code[4];
	} else if (mode == 2) {
		std::memcpy(&displacement, code + 4, sizeof(displacement));
	}
	const auto index = displacement / 16u;
	if (mode == 3 || displacement % 16u != 0 || index >= StoreOffsets.size()) {
		return {};
	}
	const auto hash_code = [](uint64_t head, uint32_t length) {
		uint64_t hash = 0xcbf29ce484222325;
		for (uint32_t i = 0; i < length; ++i) {
			hash = (hash ^ reinterpret_cast<const uint8_t*>(head)[i]) * 0x100000001b3;
		}
		return hash;
	};
	// Lock-free hit/miss cache: packs (pc[47:0] << 16) | (loop_idx[3:0] << 12) | delta[11:0].
	// loop_idx == 0xF marks a known miss. Avoids VirtualQuery on repeated hits.
	static constexpr uint64_t                       kMissIdx = 0xfu;
	static std::array<std::atomic<uint64_t>, 512>   cache {};
	const bool                                      cacheable = (pc >> 48u) == 0;
	auto& slot = cache[(pc ^ (pc >> 9u)) % cache.size()];
	if (cacheable) [[likely]] {
		const auto entry = slot.load(std::memory_order_relaxed);
		if ((entry >> 16u) == pc) [[likely]] {
			const auto loop_idx = (entry >> 12u) & 0xfu;
			if (loop_idx == kMissIdx) {
				return {};
			}
			const auto& loop = StoreLoops[loop_idx];
			const auto  head = pc - (entry & 0xfffu);
			// If the entire loop lies on the faulting instruction's 4 KiB page, re-verify its
			// hash without VirtualQuery (catches code buffers reused at the same address).
			if (((head ^ (head + loop.length - 1u)) >> 12u) != 0 ||
			    hash_code(head, loop.length) == loop.hash) [[likely]] {
				return {&loop, head};
			}
		}
	}
	for (size_t loop_idx = 0; loop_idx < StoreLoops.size(); ++loop_idx) {
		const auto& loop = StoreLoops[loop_idx];
		const auto  head = pc - loop.first - StoreOffsets[index];
		if (index >= loop.stores || !readable(head, loop.length)) {
			continue;
		}
		if (hash_code(head, loop.length) == loop.hash) {
			const auto delta = pc - head;
			if (cacheable && delta <= 0xfffu) {
				slot.store((pc << 16u) | (static_cast<uint64_t>(loop_idx) << 12u) | delta,
				           std::memory_order_relaxed);
			}
			return {&loop, head};
		}
	}
	if (cacheable) {
		slot.store((pc << 16u) | (kMissIdx << 12u), std::memory_order_relaxed);
	}
	return {};
}

} // namespace

uint64_t LoopStoreEnd(void* native_context, uint64_t fault_vaddr, RangeCheck readable) {
	Context    context {static_cast<decltype(Context::native)>(native_context)};
	const auto found = FindStoreLoop(context.Rip(), readable);
	if (found.loop == nullptr) [[likely]] {
		return 0;
	}
	const auto         target    = static_cast<uint64_t>(context.Gpr(7));
	const auto         rounds    = static_cast<uint64_t>(context.Gpr(1));
	constexpr uint64_t MaxRounds = 1u << 26u;
	if (rounds == 0 || rounds > MaxRounds || fault_vaddr < target ||
	    fault_vaddr - target >= found.loop->RoundBytes()) {
		return 0;
	}
	return target + rounds * found.loop->RoundBytes();
}

bool TryEmulateLoop(void* native_context, uint64_t end, RangeCheck readable, StoreWriter write) {
	Context    context {static_cast<decltype(Context::native)>(native_context)};
	const auto pc    = context.Rip();
	const auto found = FindStoreLoop(pc, readable);
	if (found.loop == nullptr) {
		return false;
	}
	auto&          rcx         = context.Gpr(1);
	auto&          rsi         = context.Gpr(6);
	auto&          rdi         = context.Gpr(7);
	const auto     target      = static_cast<uint64_t>(rdi);
	const auto     source      = static_cast<uint64_t>(rsi);
	const auto     rounds      = static_cast<uint64_t>(rcx);
	const uint64_t round_bytes = found.loop->RoundBytes();
	const auto     total       = rounds * round_bytes;
	if (end <= target ||
	    (found.loop->copy && source < target + total && target < source + total)) {
		return false; // With an overlap, later rounds would read what earlier ones stored.
	}
	// The round at hand starts over, which stores the same bytes again.
	const auto          wanted = std::min(rounds, (end - target + round_bytes - 1u) / round_bytes);
	alignas(16) uint8_t data[4096];
	if (!found.loop->copy) {
		for (size_t at = 0; at < sizeof(data); at += 16) {
			std::memcpy(data + at, context.Xmm(0), 16);
		}
	}
	uint64_t done = 0;
	while (done < wanted) {
		const auto count = std::min<uint64_t>(wanted - done, sizeof(data) / round_bytes);
		const auto at    = done * round_bytes;
		if (found.loop->copy) {
			std::memcpy(data, reinterpret_cast<const void*>(source + at), count * round_bytes);
		}
		if (!write(target + at, data, count * round_bytes)) {
			break;
		}
		done += count;
	}
	if (done == 0) {
		return false;
	}
	rdi += done * round_bytes;
	if (found.loop->copy) {
		rsi += done * round_bytes;
	}
	rcx -= done;
	// Back to the start of a round, which loads its registers again, or past the loop.
	context.Advance(found.head + (done == rounds ? found.loop->length : 0u) - pc);
	return true;
}

bool TryEmulate(void* native_context) {
	if (native_context == nullptr) {
		return false;
	}
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	Context context {static_cast<PCONTEXT>(native_context)};
#elif defined(__APPLE__)
	auto* saved_context = static_cast<ucontext_t*>(native_context);
	if (saved_context->uc_mcontext == nullptr) {
		return false;
	}
	Context context {saved_context};
#else
	Context context {static_cast<ucontext_t*>(native_context)};
#endif
	return TryEmulateCounterTrap(context) || TryEmulateReciprocalSquareRoot(context) ||
	       TryEmulateMonitorxMwaitx(context) ||
	       TryEmulateSse4a(context) ||
#if !defined(__APPLE__)
	       TryEmulateShaNi(context) ||
#endif
	       TryEmulateCpuExtensions(context);
}

void CompleteLoad(void* native_context, size_t length, uint32_t value, uint8_t gpr) {
	Context context {static_cast<decltype(Context::native)>(native_context)};
	context.Gpr(gpr) = value;
	context.Advance(length);
}

} // namespace Loader::X64InstructionEmulator
