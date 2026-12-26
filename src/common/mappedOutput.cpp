#include "common/mappedOutput.h"

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace Common {

void MappedOutput::Close() noexcept {
	Unmap();
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	if (m_file != nullptr) {
		CloseHandle(m_file);
		m_file = nullptr;
	}
#else
	if (m_file >= 0) {
		close(m_file);
		m_file = -1;
	}
#endif
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS

bool MappedOutput::Create(const std::filesystem::path& path, uint64_t size) {
	Close();
	if (size == 0) {
		return false;
	}
	auto* const file = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
	                               CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
	if (file == INVALID_HANDLE_VALUE) {
		return false;
	}
	m_file = file;
	// Extends the file and takes its room on the disk, so that no later store can miss it.
	auto* const mapping =
	    CreateFileMappingW(file, nullptr, PAGE_READWRITE, static_cast<DWORD>(size >> 32u),
	                       static_cast<DWORD>(size), nullptr);
	if (mapping != nullptr) {
		m_data = static_cast<uint8_t*>(MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, 0));
		CloseHandle(mapping); // The view keeps it.
	}
	if (m_data == nullptr) {
		Close();
		return false;
	}
	m_size = size;
	return true;
}

bool MappedOutput::Finish(uint64_t size) {
	if (m_data == nullptr || size > m_size) {
		return false;
	}
	bool done = FlushViewOfFile(m_data, 0) != 0;
	Unmap();
	LARGE_INTEGER end {};
	end.QuadPart = static_cast<LONGLONG>(size);
	done         = done && SetFilePointerEx(m_file, end, nullptr, FILE_BEGIN) != 0 &&
	       SetEndOfFile(m_file) != 0 && FlushFileBuffers(m_file) != 0;
	Close();
	return done;
}

void MappedOutput::Unmap() noexcept {
	if (m_data != nullptr) {
		UnmapViewOfFile(m_data);
	}
	m_data = nullptr;
	m_size = 0;
}

bool MappedInput::Open(const std::filesystem::path& path) {
	Close();
	auto* const file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
	                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
	                               nullptr);
	if (file == INVALID_HANDLE_VALUE) {
		return false;
	}
	LARGE_INTEGER file_size {};
	if (GetFileSizeEx(file, &file_size) == 0 || file_size.QuadPart <= 0) {
		CloseHandle(file);
		return false;
	}
	m_file = file;
	auto* const mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
	if (mapping != nullptr) {
		m_data = static_cast<const uint8_t*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
		CloseHandle(mapping);
	}
	if (m_data == nullptr) {
		Close();
		return false;
	}
	m_size = static_cast<uint64_t>(file_size.QuadPart);
	return true;
}

void MappedInput::Close() noexcept {
	if (m_data != nullptr) {
		UnmapViewOfFile(m_data);
		m_data = nullptr;
	}
	m_size = 0;
	if (m_file != nullptr) {
		CloseHandle(m_file);
		m_file = nullptr;
	}
}

#else

bool MappedOutput::Create(const std::filesystem::path& path, uint64_t size) {
	Close();
	if (size == 0) {
		return false;
	}
	m_file = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
	if (m_file < 0 || ftruncate(m_file, static_cast<off_t>(size)) != 0) {
		Close();
		return false;
	}
#if defined(__linux__)
	// Without the room, a store to the mapping would end the process.
	if (posix_fallocate(m_file, 0, static_cast<off_t>(size)) != 0) {
		Close();
		return false;
	}
#endif
	auto* const data = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, m_file, 0);
	if (data == MAP_FAILED) {
		Close();
		return false;
	}
	m_data = static_cast<uint8_t*>(data);
	m_size = size;
	return true;
}

bool MappedOutput::Finish(uint64_t size) {
	if (m_data == nullptr || size > m_size) {
		return false;
	}
	bool done = msync(m_data, m_size, MS_SYNC) == 0;
	Unmap();
	done = done && ftruncate(m_file, static_cast<off_t>(size)) == 0 && fsync(m_file) == 0;
	Close();
	return done;
}

void MappedOutput::Unmap() noexcept {
	if (m_data != nullptr) {
		munmap(m_data, m_size);
	}
	m_data = nullptr;
	m_size = 0;
}

bool MappedInput::Open(const std::filesystem::path& path) {
	Close();
	m_file = open(path.c_str(), O_RDONLY);
	if (m_file < 0) {
		return false;
	}
	struct stat st {};
	if (fstat(m_file, &st) != 0 || st.st_size <= 0) {
		Close();
		return false;
	}
	auto* const data = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE,
	                        m_file, 0);
	if (data == MAP_FAILED) {
		Close();
		return false;
	}
	m_data = static_cast<const uint8_t*>(data);
	m_size = static_cast<uint64_t>(st.st_size);
	return true;
}

void MappedInput::Close() noexcept {
	if (m_data != nullptr) {
		munmap(const_cast<uint8_t*>(m_data), m_size);
		m_data = nullptr;
	}
	m_size = 0;
	if (m_file >= 0) {
		close(m_file);
		m_file = -1;
	}
}

#endif

} // namespace Common
