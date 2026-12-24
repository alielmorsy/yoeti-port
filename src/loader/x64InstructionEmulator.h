#ifndef KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_
#define KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_

#include <cstddef>
#include <cstdint>

namespace Loader::X64InstructionEmulator {

[[nodiscard]] bool TryEmulate(void* native_context);
// Completes a faulting load into EAX, or the 32-bit register with that number, with `value` and
// resumes after it.
void CompleteLoad(void* native_context, size_t length, uint32_t value, uint8_t gpr = 0);

using StoreWriter = bool (*)(uint64_t vaddr, const void* data, uint64_t size) noexcept;
// Completes a store that faulted at fault_vaddr by giving its bytes to `write`. Covers MOV, vector
// moves and string stores up to the end of the faulting page. False, with nothing changed, for
// other instructions or if `write` returns false.
[[nodiscard]] bool TryEmulateStore(void* native_context, uint64_t fault_vaddr, StoreWriter write);

} // namespace Loader::X64InstructionEmulator

#endif /* KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_ */
