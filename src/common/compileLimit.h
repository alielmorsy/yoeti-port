#ifndef KYTY_COMMON_COMPILE_LIMIT_H_
#define KYTY_COMMON_COMPILE_LIMIT_H_

#include <cstdint>

namespace Common {

// Bytes this process can still commit, or UINT64_MAX where that is unknown.
uint64_t FreeCommitBytes();

// Which driver compiles may run side by side. The driver takes memory by the size of the shader:
// over 1 GB for the larger ones, and more than 10 GB for a few giants together. The caller holds
// its own lock around every call.
class CompileLimit final {
public:
	static constexpr uint64_t KeepFree   = 6ull << 30u;
	static constexpr uint64_t SmallWords = 32 * 1024;

	explicit CompileLimit(bool enabled, uint64_t (*free_commit)() = FreeCommitBytes) noexcept
	    : m_enabled(enabled), m_free_commit(free_commit) {}

	// A rough estimate, from a few large shaders.
	[[nodiscard]] static constexpr uint64_t Bytes(uint64_t words) noexcept {
		return (uint64_t {256} << 20u) + words * 6 * 1024;
	}

	// words: SPIR-V words of all stages; a job of 0 words is not limited. Small shaders do not wait
	// for a large one, which can take minutes. One of each kind may always run.
	[[nodiscard]] bool TryStart(uint64_t words) noexcept {
		if (!m_enabled || words == 0) {
			return true;
		}
		auto& running = words <= SmallWords ? m_small : m_large;
		if (running != 0 && m_free_commit() < KeepFree + m_reserved + Bytes(words)) {
			return false;
		}
		running++;
		m_reserved += Bytes(words);
		return true;
	}
	void Finish(uint64_t words) noexcept {
		if (m_enabled && words != 0) {
			(words <= SmallWords ? m_small : m_large)--;
			m_reserved -= Bytes(words);
		}
	}

private:
	const bool m_enabled;
	uint64_t (*const m_free_commit)();
	uint32_t m_small    = 0;
	uint32_t m_large    = 0;
	uint64_t m_reserved = 0; // What the running ones may still take.
};

} // namespace Common

#endif // KYTY_COMMON_COMPILE_LIMIT_H_
