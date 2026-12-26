#ifndef EMULATOR_INCLUDE_EMULATOR_KERNEL_MEMORY_H_
#define EMULATOR_INCLUDE_EMULATOR_KERNEL_MEMORY_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/virtualMemory.h"

#include <cstdint>
#include <cstring>
#include <span>

namespace Libs::Graphics {
class RenderContext;
enum class PageFaultAccess;
} // namespace Libs::Graphics

namespace Libs::LibKernel::Memory {

void Initialize();
// Idempotent entry point kept for startup ordering; all regions are now reserved up front in
// Initialize() before host subsystems can claim HOST_USER_MIN (0x1000000000).
void ReserveGuestAddressSpace();
void Shutdown();

// Guest memory usage for the performance panel. Takes only bookkeeping locks, so it never
// waits on the GPU; call it only while the memory subsystem is initialized.
struct DebugStats {
	uint64_t direct_total        = 0;
	uint64_t direct_allocated    = 0; // sceKernelAllocateDirectMemory.
	uint64_t pooled_allocated    = 0; // Memory pool expansions.
	uint64_t automatic_allocated = 0; // Extended memory.
	uint64_t direct_mapped       = 0;
	uint64_t flexible_total      = 0;
	uint64_t flexible_used       = 0;
	uint64_t pool_committed      = 0;
	uint64_t cpu_page_entries       = 0; // 2 MiB page-table entries in use.
	uint64_t gpu_page_entries       = 0;
	uint64_t cpu_page_entries_total = 0;
	uint64_t gpu_page_entries_total = 0;
};
[[nodiscard]] DebugStats GetDebugStats();

struct Lifecycle {
	static constexpr const char* name       = "Memory";
	static constexpr auto        initialize = Libs::LibKernel::Memory::Initialize;
	static constexpr auto        shutdown   = Libs::LibKernel::Memory::Shutdown;
};

using callback_func_t = void (*)(uintptr_t addr, size_t size);

constexpr uint32_t KERNEL_MAXIMUM_NAME_LENGTH = 32;
constexpr uint64_t kExtendedMemoryBase       = 0x080000000000ull;
constexpr uint64_t kExtendedMemorySize       = 512ull * 1024 * 1024 * 1024;
constexpr int      AMM_ERROR_OUT_OF_PA_PAGES = static_cast<int>(0x8191200a);
constexpr int      AMM_ERROR_REGION_NOT_FULLY_MAPPED = static_cast<int>(0x81912011);

struct VirtualQueryInfo {
	uintptr_t start;
	uintptr_t end;
	uint64_t  offset;
	int32_t   protection;
	int32_t   memory_type;
	uint32_t  is_flexible  : 1;
	uint32_t  is_direct    : 1;
	uint32_t  is_stack     : 1;
	uint32_t  is_pooled    : 1;
	uint32_t  is_committed : 1;
	uint32_t  is_gpu_prt   : 1;
	uint32_t  amm_usage    : 1;
	uint32_t  reserved     : 1;
	char      name[KERNEL_MAXIMUM_NAME_LENGTH];
	uint8_t   gpu_mask_id;
	uint8_t   reserved2;
};

static_assert(sizeof(VirtualQueryInfo) == 72, "VirtualQueryInfo struct size is incorrect");

struct KernelBatchMapEntry {
	void*         start;
	uint64_t      offset;
	uint64_t      length;
	unsigned char protection;
	unsigned char type;
	int16_t       reserved;
	int32_t       operation;
};

static_assert(sizeof(KernelBatchMapEntry) == 32, "KernelBatchMapEntry struct size is incorrect");

struct KernelMemoryPoolBatchEntry {
	uint32_t op;
	uint32_t flags;
	union {
		struct {
			void*    addr;
			uint64_t len;
			uint8_t  prot;
			uint8_t  type;
		} commit;
		struct {
			void*    addr;
			uint64_t len;
		} decommit;
		struct {
			void*    addr;
			uint64_t len;
			uint8_t  prot;
		} protect;
		struct {
			void*    addr;
			uint64_t len;
			uint8_t  prot;
			uint8_t  type;
		} type_protect;
		struct {
			void*    dst;
			void*    src;
			uint64_t len;
		} move;
		uintptr_t padding[3];
	};
};

static_assert(sizeof(KernelMemoryPoolBatchEntry) == 32,
              "KernelMemoryPoolBatchEntry struct size is incorrect");

struct KernelMemoryPoolBlockStats {
	int32_t available_flushed_blocks;
	int32_t available_cached_blocks;
	int32_t allocated_flushed_blocks;
	int32_t allocated_cached_blocks;
};

static_assert(sizeof(KernelMemoryPoolBlockStats) == 16,
              "KernelMemoryPoolBlockStats struct size is incorrect");

void                   RegisterCallbacks(callback_func_t alloc_func, callback_func_t free_func);
int AllocateDirectMemory(int64_t search_start, int64_t search_end, size_t size, size_t alignment,
                         int memory_type, int64_t* phys_addr_out, bool automatic = false);
bool IsAmmMemoryRange(uint64_t vaddr, size_t size);
int MapAutomaticMemory(uint64_t vaddr, size_t size, int type, int prot, bool require_prt = false);
int MapPrtMemory(uint64_t vaddr, size_t size);
int RemapIntoPrtMemory(uint64_t prt_vaddr, uint64_t old_vaddr, size_t size, int prot);
int UnmapAmmMemory(uint64_t vaddr, size_t size);
bool                   TryWriteBacking(uint64_t vaddr, const void* data, uint64_t size);
bool                   TryFillBacking(uint64_t vaddr, uint8_t value, uint64_t size);
[[nodiscard]] bool     IsGuestBacked(uint64_t vaddr, uint64_t size);
enum class GuestWriteSource : uint8_t { Libc, Agc };
enum class WatchKind : uint8_t { Unwatched = 0, WriteOnly = 1, Access = 2, Outside = 3 };
[[nodiscard]] WatchKind PageWatchState(uint64_t vaddr, uint64_t size) noexcept;
[[nodiscard]] int       FastWritesMode() noexcept;
// Writes or fills through the backing alias when pages are watched. Returns the number of bytes
// completed from `vaddr` (0 if the caller should execute its plain store, `size` if fully done).
[[nodiscard]] size_t    TryStoreGuest(uint64_t vaddr, const void* data, uint64_t size,
                                      GuestWriteSource source) noexcept;
[[nodiscard]] size_t    TryFillGuest(uint64_t vaddr, uint8_t value, uint64_t size,
                                     GuestWriteSource source) noexcept;
// Copies aligned 4 and 8 bytes in a single access: a guest thread can reset a label as soon as it
// sees it, and a memcpy may write its target twice.
inline void StoreOnce(void* target, const void* data, uint64_t size) {
	const auto address = reinterpret_cast<uintptr_t>(target);
	if (size == sizeof(uint32_t) && address % sizeof(uint32_t) == 0) {
		uint32_t value = 0;
		std::memcpy(&value, data, sizeof(value));
		*static_cast<volatile uint32_t*>(target) = value;
	} else if (size == sizeof(uint64_t) && address % sizeof(uint64_t) == 0) {
		uint64_t value = 0;
		std::memcpy(&value, data, sizeof(value));
		*static_cast<volatile uint64_t*>(target) = value;
	} else {
		std::memcpy(target, data, size);
	}
}
bool                   TryReadBacking(uint64_t vaddr, void* data, uint64_t size);
// Copies memory that has no backing here, such as the game's own image. Never faults: false if any of
// it cannot be read.
bool                   TryReadHost(uint64_t vaddr, void* data, uint64_t size);
bool                   TryReadBufferBacking(uint64_t vaddr, void* data, uint64_t size);
// The GPU thread reads through the backing on GPU-dirty pages when no image write-back is pending.
// A buffer readback is needed only for GPU-written bytes in the requested range.
// Whether reading the range on this thread needs bytes the GPU wrote.
bool                   NeedsGpuReadback(uint64_t vaddr, uint64_t size);
// The same for less, but sure only if false: no page of the range traps reads, as one with
// GPU-written bytes does. For the GPU thread.
bool                   MayNeedGpuReadback(uint64_t vaddr, uint64_t size);
// The page watchers SRT walkers ask before they load, or null.
const void*            PageWatchers();
// An SrtLoadServer. The backing serves the load, so false sharing with GPU-written bytes needs no
// readback; GPU-written bytes are left to the GPU where the walker allows it, else read back.
uint64_t KYTY_SYSV_ABI ServeSrtWalkerLoad(uint64_t rip, uint64_t vaddr);
enum class TableWords { Same, Changed, GpuWritten };
// How the words an SRT walker would load at the address now compare with those another thread read
// there with TryReadBacking. Only the GPU thread can tell which bytes of a page the GPU wrote; for
// others the whole page is GpuWritten.
TableWords CompareTableWords(uint64_t vaddr, std::span<const uint32_t> words);
// Any thread. A number that lasts as long as nothing changes the page at the address, or 0 when a
// change could go unnoticed: stores do not trap, the GPU wrote to it, or another address maps the same
// memory. Take it before reading the page. Mapping and unmapping change MappingEpoch instead.
uint32_t               WatchedPageStamp(uint64_t vaddr);
bool                   HasPageStamp(uint64_t vaddr, uint32_t stamp);
void                   CloseWrittenPages();
uint32_t               MappingEpoch();
// Whether binding the range to a shader that may not touch it changes nothing the guest can see:
// it is mapped, and a written range holds no image or metadata.
bool                   CanBindUnreachedBuffer(uint64_t vaddr, uint64_t size, bool written);
void                   ReadGuestMemory(uint64_t vaddr, void* data, uint64_t size);
// Set on a thread the GPU thread may wait for: ReadGuestMemory then neither faults nor waits there,
// and a check fails if the range is not mapped or may hold bytes the GPU wrote.
inline thread_local bool t_reads_backing_only = false;
// Whether stores to the whole range succeed, also where the page tracker first has to open a page. The
// address comes from the guest and may be anything, host memory included.
[[nodiscard]] bool     CanGuestWrite(uint64_t vaddr, uint64_t size);
bool                   TryReadSparseBacking(uint64_t vaddr, void* data, uint64_t size);
// Whether TryReadSparseBacking can read the range: it lies in the guest's address space, and what is
// mapped there is backed.
[[nodiscard]] bool     CanReadSparseBacking(uint64_t vaddr, uint64_t size);
bool                   CopySparseMemory(uint64_t vaddr, void* data, uint64_t size);
// Stops at the first hole, or with span_holes at the end of the last committed range. 0 if vaddr
// is not committed.
[[nodiscard]] uint64_t ClampRangeSize(uint64_t vaddr, uint64_t size, bool span_holes = false);
void                   WriteBacking(uint64_t vaddr, const void* data, uint64_t size) noexcept;
void                   InvalidateMemory(uint64_t vaddr, uint64_t size);
void                   InstallGpuResources(Graphics::RenderContext* renderer) noexcept;
[[nodiscard]] bool HandleGpuFault(Graphics::PageFaultAccess access, uint64_t fault_vaddr) noexcept;
// See RenderContext.
[[nodiscard]] bool CanStoreInPlace(uint64_t pc, uint64_t fault_vaddr) noexcept;
[[nodiscard]] bool StoreInPlace(uint64_t vaddr, const void* data, uint64_t size) noexcept;
[[nodiscard]] bool CanLoadInPlace(uint64_t pc, uint64_t fault_vaddr) noexcept;
[[nodiscard]] bool LoadInPlace(uint64_t vaddr, void* data, uint64_t size) noexcept;
[[nodiscard]] bool IsClosedForGpu(uint64_t vaddr, uint64_t size) noexcept; // For EmitterCount.
// The shader that wrote to the range last, or 0. Asks the GPU thread, so only for messages.
[[nodiscard]] uint64_t LatestGpuWriter(uint64_t vaddr, uint64_t size);
enum class LoopStore { None, Opened, InPlace };
[[nodiscard]] LoopStore PrepareLoopStore(uint64_t vaddr, uint64_t& end) noexcept;

int KYTY_SYSV_ABI KernelMapNamedFlexibleMemory(void** addr_in_out, size_t len, int prot, int flags,
                                               const char* name);
int KYTY_SYSV_ABI KernelMapFlexibleMemory(void** addr_in_out, size_t len, int prot, int flags);
int KYTY_SYSV_ABI KernelSetVirtualRangeName(const void* addr, uint64_t len, const char* name);
int KYTY_SYSV_ABI KernelClearVirtualRangeName(const void* addr, uint64_t len);
int KYTY_SYSV_ABI KernelMunmap(uint64_t vaddr, size_t len);
size_t KYTY_SYSV_ABI KernelGetDirectMemorySize();
int KYTY_SYSV_ABI    KernelAvailableDirectMemorySize(int64_t search_start, int64_t search_end,
                                                     size_t alignment, int64_t* phys_addr_out,
                                                     size_t* size_out);
int KYTY_SYSV_ABI    KernelGetPageTableStats(int* cpu_total, int* cpu_available, int* gpu_total,
                                             int* gpu_available);
int KYTY_SYSV_ABI KernelAllocateDirectMemory(int64_t search_start, int64_t search_end, size_t len,
                                             size_t alignment, int memory_type,
                                             int64_t* phys_addr_out);
int KYTY_SYSV_ABI KernelAllocateMainDirectMemory(size_t len, size_t alignment, int memory_type,
                                                 int64_t* phys_addr_out);
int KYTY_SYSV_ABI KernelCheckedReleaseDirectMemory(int64_t start, size_t len);
int KYTY_SYSV_ABI KernelReleaseDirectMemory(int64_t start, size_t len);
int KYTY_SYSV_ABI KernelMapDirectMemory(void** addr, size_t len, int prot, int flags,
                                        int64_t direct_memory_start, size_t alignment);
int KYTY_SYSV_ABI KernelMapDirectMemory2(void** addr, size_t len, int type, int prot, int flags,
                                         int64_t direct_memory_start, size_t alignment);
int KYTY_SYSV_ABI KernelMapNamedDirectMemory(void** addr, size_t len, int prot, int flags,
                                             int64_t direct_memory_start, size_t alignment,
                                             const char* name);
int KYTY_SYSV_ABI KernelSetPrtAperture(int index, void* addr, size_t len);
int KYTY_SYSV_ABI KernelGetPrtAperture(int index, void** addr, size_t* len);
int KYTY_SYSV_ABI KernelIsAddressSanitizerEnabled();
int KYTY_SYSV_ABI KernelQueryMemoryProtection(void* addr, void** start, void** end, int* prot);
int KYTY_SYSV_ABI KernelDirectMemoryQuery(int64_t offset, int flags, void* info, size_t info_size);
int KYTY_SYSV_ABI KernelVirtualQuery(const void* addr, int flags, VirtualQueryInfo* info,
                                     uint64_t info_size);
int KYTY_SYSV_ABI KernelIsStack(void* addr, void** start, void** end);
int KYTY_SYSV_ABI KernelReserveVirtualRange(void** addr, size_t len, int flags, size_t alignment);
int KYTY_SYSV_ABI KernelAvailableFlexibleMemorySize(size_t* size);
int KYTY_SYSV_ABI KernelConfiguredFlexibleMemorySize(size_t* size);
int KYTY_SYSV_ABI KernelMprotect(const void* addr, size_t len, int prot);
int KYTY_SYSV_ABI KernelMtypeprotect(const void* addr, size_t len, int type, int prot);
int KYTY_SYSV_ABI KernelWriteRemapIntoPrtCommand(uint32_t* record, uint64_t prt_vaddr,
                                                 uint64_t old_vaddr, uint64_t size, int prot,
                                                 int prot_mask, uint64_t* record_size);
int KYTY_SYSV_ABI KernelWriteUnmapToPrtCommand(uint32_t* record, uint64_t vaddr, uint64_t size,
                                               uint64_t* record_size);
int KYTY_SYSV_ABI KernelBatchMap(KernelBatchMapEntry* entries, int num_entries,
                                 int* num_entries_out);
int KYTY_SYSV_ABI KernelBatchMap2(KernelBatchMapEntry* entries, int num_entries,
                                  int* num_entries_out, int flags);
int KYTY_SYSV_ABI KernelMemoryPoolExpand(int64_t search_start, int64_t search_end, size_t len,
                                         size_t alignment, int64_t* phys_addr_out);
int KYTY_SYSV_ABI KernelMemoryPoolReserve(void* addr_in, size_t len, size_t alignment, int flags,
                                          void** addr_out);
int KYTY_SYSV_ABI KernelMemoryPoolCommit(void* addr, size_t len, int type, int prot, int flags);
int KYTY_SYSV_ABI KernelMemoryPoolDecommit(void* addr, size_t len, int flags);
int KYTY_SYSV_ABI KernelMemoryPoolBatch(const KernelMemoryPoolBatchEntry* entries, int num_entries,
                                        int* num_entries_out, int flags);
int KYTY_SYSV_ABI KernelMemoryPoolGetBlockStats(KernelMemoryPoolBlockStats* output,
                                                size_t                      output_size);

uint64_t AllocateProgramMemory(uint64_t search_addr, uint64_t size,
                               Common::VirtualMemory::Mode mode, const char* name);
// Loaded modules' segments use flexible memory without taking its backing.
void ChargeFlexibleMemory(uint64_t size);
void ReleaseFlexibleMemory(uint64_t size);
void SetProgramMemoryProtection(uint64_t vaddr, uint64_t size, Common::VirtualMemory::Mode mode);
uint64_t AllocateRuntimeMemory(uint64_t search_addr, uint64_t size,
                               Common::VirtualMemory::Mode mode, const char* name,
                               bool fixed = false);
uint64_t AllocateGuestStackMemory(uint64_t search_addr, uint64_t size,
                                  Common::VirtualMemory::Mode mode, const char* name);
bool     ProtectGuestMemory(uint64_t vaddr, uint64_t size, Common::VirtualMemory::Mode mode,
                            Common::VirtualMemory::Mode* old_mode = nullptr);
// Transient PageManager watch state; does not change the guest mapping's semantic protection.
bool ProtectGuestHostMemory(uint64_t vaddr, uint64_t size, Common::VirtualMemory::Mode mode);
bool FreeGuestMemory(uint64_t vaddr, uint64_t size);

#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
void     TestSetJoinMaps(int mode);
void     TestSetGpuRangeCallback(void (*callback)(bool mapped, uint64_t addr, size_t size));
void     TestBeforeNextBackingMap(callback_func_t callback);
void     TestSetBackingReadCallback(callback_func_t callback);
bool     TestPlaceholderRangeIsFree(uint64_t vaddr, uint64_t size);
bool     TestGuestAddressRangeIsOwned(uint64_t vaddr, uint64_t size);
bool     TestGuestBackingOutsideAddressSpace();
uint64_t TestGuestBackingSize();
bool     TestIsBackedOnce(uint64_t vaddr);
uint64_t TestFlexibleBackingHighWater();
uint64_t TestGuestFreeRangeVisits();
uint64_t TestDirectMappingCount();
uint64_t TestFlexibleMappingCount();
uint64_t TestBackingBytesZeroed();
bool     TestGuestFreeRangeBounds();
#endif

} // namespace Libs::LibKernel::Memory

#endif /* EMULATOR_INCLUDE_EMULATOR_KERNEL_MEMORY_H_ */
