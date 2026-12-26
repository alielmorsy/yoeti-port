#ifndef KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_
#define KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_

#include <array>
#include <cstddef>
#include <cstdint>

namespace Loader::X64InstructionEmulator {

[[nodiscard]] bool TryEmulate(void* native_context);

// UD1: takes the place of an RDTSC the loader cannot relocate. TryEmulate() then returns what the
// reader does.
inline constexpr std::array<uint8_t, 2> CounterTrap {0x0f, 0xb9};
using CounterReader = uint64_t (*)();
void SetCounterReader(CounterReader reader);
// Completes a faulting load into EAX, or the 32-bit register with that number, with `value` and
// resumes after it.
void CompleteLoad(void* native_context, size_t length, uint32_t value, uint8_t gpr = 0);

using StoreWriter = bool (*)(uint64_t vaddr, const void* data, uint64_t size) noexcept;
// Completes a store that faulted at fault_vaddr by giving its bytes to `write`. Covers MOV, vector
// moves and string stores up to the end of the faulting page. False, with nothing changed, for
// other instructions or if `write` returns false.
[[nodiscard]] bool TryEmulateStore(void* native_context, uint64_t fault_vaddr, StoreWriter write);

using LoadReader = bool (*)(uint64_t vaddr, void* data, uint64_t size) noexcept;
// Completes a load or memory-vs-immediate CMP that faulted at fault_vaddr with the bytes `read`
// gives. Covers MOV, MOVZX and MOVSX(D) to 32/64-bit registers, VEX moves to XMM0..15, and
// CMP m32/m64, imm. False, with nothing changed, for other instructions or if `read` returns false.
[[nodiscard]] bool TryEmulateLoad(void* native_context, uint64_t fault_vaddr, LoadReader read);

// The copy and fill loops of the guest's libc, known by their code. The loop at the faulting store
// still writes from there to the address returned; 0 if there is none. `readable` tells whether
// code can be read.
using RangeCheck = bool (*)(uint64_t vaddr, uint64_t size);
[[nodiscard]] uint64_t LoopStoreEnd(void* native_context, uint64_t fault_vaddr, RangeCheck readable);
// Runs that loop for the caller until it is over or has stored up to `end`, by giving its bytes to
// `write`. The guest goes on with the round after. False, with nothing changed, if it stored nothing.
[[nodiscard]] bool TryEmulateLoop(void* native_context, uint64_t end, RangeCheck readable,
                                  StoreWriter write);

} // namespace Loader::X64InstructionEmulator

#endif /* KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_ */
