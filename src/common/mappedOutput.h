#ifndef KYTY_COMMON_MAPPED_OUTPUT_H_
#define KYTY_COMMON_MAPPED_OUTPUT_H_

#include "common/common.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

namespace Common {

// A new file to write through memory. Its pages belong to the file, so even a very large one takes
// no commit, unlike a buffer that is written out afterwards.
class MappedOutput final {
public:
	MappedOutput() = default;
	~MappedOutput() { Close(); }
	KYTY_CLASS_NO_COPY(MappedOutput);

	// Replaces the file by one of `size` bytes. False if that failed, as without room on the disk.
	[[nodiscard]] bool Create(const std::filesystem::path& path, uint64_t size);
	[[nodiscard]] std::span<uint8_t> Bytes() const noexcept {
		return {m_data, static_cast<size_t>(m_size)};
	}
	// Brings the first `size` bytes to the disk and closes the file at that size. False if that
	// failed: the file is not complete then.
	[[nodiscard]] bool Finish(uint64_t size);

private:
	void Unmap() noexcept;
	void Close() noexcept;

	uint8_t* m_data = nullptr;
	uint64_t m_size = 0;
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	void* m_file = nullptr;
#else
	int m_file = -1;
#endif
};

} // namespace Common

#endif // KYTY_COMMON_MAPPED_OUTPUT_H_
