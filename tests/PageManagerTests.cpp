#include "common/virtualMemory.h"
#include "graphics/host_gpu/hotPages.h"
#include "graphics/host_gpu/pageManager.h"

#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#elif defined(__APPLE__)
#include <limits.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach-o/dyld.h>
#include <map>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#else
#include <map>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using Libs::Graphics::PageManager;
using Libs::Graphics::RegionBits;
using Libs::Graphics::TRACKER_PAGE_SIZE;
using Libs::Graphics::TRACKER_REGION_SIZE;

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "PageManagerTests: failed: %s\n", text);
    std::abort();
  }
}

#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
using DWORD = uint32_t;
constexpr uint32_t PAGE_NOACCESS = 1;
constexpr uint32_t PAGE_READONLY = 2;
constexpr uint32_t PAGE_READWRITE = 3;
constexpr uint32_t MEM_RELEASE = 0;

int ToHostProt(uint32_t protection) {
  switch (protection) {
  case PAGE_NOACCESS:
    return PROT_NONE;
  case PAGE_READONLY:
    return PROT_READ;
  default:
    return PROT_READ | PROT_WRITE;
  }
}

uint32_t Protection(const void *address) {
#if defined(__APPLE__)
  mach_vm_address_t region_address =
      reinterpret_cast<mach_vm_address_t>(address);
  mach_vm_size_t region_size = 0;
  vm_region_basic_info_data_64_t info{};
  mach_msg_type_number_t info_count = VM_REGION_BASIC_INFO_COUNT_64;
  mach_port_t object_name = MACH_PORT_NULL;
  Check(mach_vm_region(mach_task_self(), &region_address, &region_size,
                       VM_REGION_BASIC_INFO_64,
                       reinterpret_cast<vm_region_info_t>(&info), &info_count,
                       &object_name) == KERN_SUCCESS,
        "mach_vm_region failed");
  if (object_name != MACH_PORT_NULL) {
    mach_port_deallocate(mach_task_self(), object_name);
  }
  return (info.protection & VM_PROT_WRITE) != 0
             ? PAGE_READWRITE
             : (info.protection & VM_PROT_READ) != 0 ? PAGE_READONLY
                                                     : PAGE_NOACCESS;
#else
  const auto addr = reinterpret_cast<uintptr_t>(address);
  std::FILE *maps = std::fopen("/proc/self/maps", "r");
  Check(maps != nullptr, "open /proc/self/maps failed");
  char line[512];
  uint32_t result = 0;
  while (std::fgets(line, sizeof(line), maps) != nullptr) {
    unsigned long start = 0;
    unsigned long end = 0;
    char perms[8]{};
    if (std::sscanf(line, "%lx-%lx %7s", &start, &end, perms) != 3) {
      continue;
    }
    if (addr >= start && addr < end) {
      result = perms[1] == 'w'   ? PAGE_READWRITE
               : perms[0] == 'r' ? PAGE_READONLY
                                 : PAGE_NOACCESS;
      break;
    }
  }
  std::fclose(maps);
  return result;
#endif
}

std::map<void *, size_t> &AllocationSizes() {
  static std::map<void *, size_t> sizes;
  return sizes;
}

int VirtualFree(void *address, size_t, DWORD) {
  auto &sizes = AllocationSizes();
  auto it = sizes.find(address);
  if (it == sizes.end()) {
    return 0;
  }
#if defined(__APPLE__)
  const int ok = mach_vm_deallocate(mach_task_self(),
                                    reinterpret_cast<mach_vm_address_t>(address),
                                    it->second) == KERN_SUCCESS
                     ? 1
                     : 0;
#else
  const int ok = ::munmap(address, it->second) == 0 ? 1 : 0;
#endif
  sizes.erase(it);
  return ok;
}

int VirtualProtect(void *address, size_t size, uint32_t protection,
                   DWORD *old_protection) {
  if (old_protection != nullptr) {
    *old_protection = Protection(address);
  }
#if defined(__APPLE__)
  return mach_vm_protect(mach_task_self(),
                         reinterpret_cast<mach_vm_address_t>(address), size,
                         false, static_cast<vm_prot_t>(ToHostProt(protection))) ==
                 KERN_SUCCESS
             ? 1
             : 0;
#else
  return ::mprotect(address, size, ToHostProt(protection)) == 0 ? 1 : 0;
#endif
}
#else
uint32_t Protection(const void *address) {
  MEMORY_BASIC_INFORMATION info{};
  Check(VirtualQuery(address, &info, sizeof(info)) != 0, "VirtualQuery failed");
  return info.Protect;
}
#endif

bool IsWritable(const void *address) {
  return Protection(address) == PAGE_READWRITE;
}

uint64_t g_protection_calls = 0;
struct ProtectionCall {
  uint64_t address;
  uint64_t size;
};
std::vector<ProtectionCall> g_protection_ranges;
std::mutex g_protection_log_mutex;
const PageManager *g_stamped = nullptr; // Its stamps while a protection changes.
std::vector<uint32_t> g_stamps_seen;

bool ProtectAddressSpace(uint64_t vaddr, uint64_t size,
                         Common::VirtualMemory::Mode mode) {
  uint32_t protection = PAGE_NOACCESS;
  if (mode == Common::VirtualMemory::Mode::Read) {
    protection = PAGE_READONLY;
  } else if (mode == Common::VirtualMemory::Mode::ReadWrite) {
    protection = PAGE_READWRITE;
  }
  DWORD old_protection = 0;
  {
    std::lock_guard lock(g_protection_log_mutex);
    g_protection_calls++;
    g_protection_ranges.push_back({vaddr, size});
    if (g_stamped != nullptr) {
      g_stamps_seen.push_back(g_stamped->Stamp(vaddr));
    }
  }
  return VirtualProtect(reinterpret_cast<void *>(vaddr), size, protection,
                        &old_protection) != 0;
}

uint8_t *Allocate(uint64_t size, uint32_t protection = PAGE_READWRITE,
                  uintptr_t test_address = 0x0000000200010000ull) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
  auto *memory = static_cast<uint8_t *>(
      VirtualAlloc(reinterpret_cast<void *>(test_address), size,
                   MEM_RESERVE | MEM_COMMIT, protection));
  Check(memory == reinterpret_cast<void *>(test_address),
        "fixed low VirtualAlloc failed");
#elif defined(__APPLE__)
  mach_vm_address_t raw = 0;
  bool allocated = false;
  constexpr uintptr_t stride = 0x0000000100000000ull;
  for (uintptr_t candidate = test_address;
       Libs::Graphics::GuestRange{candidate, size}.Valid(); candidate += stride) {
    raw = candidate;
    if (mach_vm_allocate(mach_task_self(), &raw, size, VM_FLAGS_FIXED) !=
        KERN_SUCCESS) {
      continue;
    }
    if (mach_vm_protect(mach_task_self(), raw, size, false,
                        static_cast<vm_prot_t>(ToHostProt(protection))) ==
        KERN_SUCCESS) {
      allocated = true;
      break;
    }
    mach_vm_deallocate(mach_task_self(), raw, size);
  }
  Check(allocated, "no free fixed guest address found");
  auto *memory = reinterpret_cast<uint8_t *>(raw);
  AllocationSizes()[memory] = static_cast<size_t>(size);
#else
  void *raw = ::mmap(reinterpret_cast<void *>(test_address), size,
                     ToHostProt(protection),
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
  Check(raw == reinterpret_cast<void *>(test_address), "fixed low mmap failed");
  auto *memory = static_cast<uint8_t *>(raw);
  AllocationSizes()[raw] = static_cast<size_t>(size);
#endif
  return memory;
}

void TestWatchAndUnwatch(uint64_t base = 0x0000000200010000ull) {
  g_protection_calls = 0;
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  auto *memory = Allocate(page_size * 2, PAGE_READWRITE, base);
  const auto address = reinterpret_cast<uint64_t>(memory);

  manager.UpdatePageWatchers<true>(address, page_size);
  Check(Protection(memory) == PAGE_READONLY && IsWritable(memory + page_size),
        "write watch installed incorrect protections");
  Check(g_protection_calls != 0,
        "watch protection bypassed the address-space owner callback");
  manager.UpdatePageWatchers<false>(address, page_size);
  Check(IsWritable(memory), "write unwatch did not restore access");
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void TestHotPages() {
  constexpr uint64_t page = TRACKER_PAGE_SIZE;
  Libs::Graphics::HotPages hot;
  std::vector<std::pair<uint64_t, uint64_t>> copied;
  const auto copy = [&](uint64_t tick, uint64_t frame, size_t limit = 100) {
    copied.clear();
    hot.ForEachSubmitted(tick, frame, [&](uint64_t address, uint64_t written) {
      if (copied.size() == limit) {
        return false;
      }
      copied.emplace_back(address, written);
      return true;
    });
    return copied.size();
  };
  hot.NoteWait(page * 4, 1);
  hot.NoteWait(page * 4, 1);
  hot.NoteWrite(page * 4, 8, 10);
  Check(!hot.AnyWritten(), "a page read in one frame only was hot");
  hot.NoteWait(page * 4, 2);
  hot.NoteWait(page * 6, 2);
  hot.NoteWait(page * 6, 3);
  hot.NoteWrite(page * 4 + 100, 8, 11);
  hot.NoteWrite(page * 5, page, 11);
  Check(hot.AnyWritten() && copy(11, 3) == 0, "unsubmitted writes were copied");
  hot.NoteWrite(page * 3, page * 8, 12);
  Check(copy(12, 3) == 0 && copy(13, 3) == 2 && copied.front() == std::pair {page * 4, uint64_t {12}} &&
            copied.back() == std::pair {page * 6, uint64_t {12}} && !hot.AnyWritten() &&
            copy(14, 3) == 0,
        "submitted writes were not copied once, at their latest tick");
  hot.NoteWrite(page * 3, page * 8, 14);
  Check(copy(15, 3, 1) == 1 && hot.AnyWritten() && copy(15, 3) == 1 && copied[0].first == page * 6,
        "a page left out was forgotten");
  for (uint32_t tick = 20; tick < 30; ++tick) {
    hot.NoteWrite(page * 4, 8, tick);
    (void)copy(tick + 1, 3);
  }
  Check(copied.empty() && !hot.AnyWritten(), "a page was copied without a limit in one frame");
  hot.NoteWrite(page * 4, 8, 30);
  Check(copy(31, 4) == 1, "the limit outlived its frame");
  hot.NoteWrite(page * 4, page * 3, 40);
  hot.Forget(3 + Libs::Graphics::HotPages::IdleFrames);
  Check(hot.Size() == 1 && copy(41, 5) == 1 && copied[0].first == page * 6,
        "the wrong page was forgotten");
  hot.NoteWrite(page * 6, 8, 50);
  hot.Forget(4 + Libs::Graphics::HotPages::IdleFrames);
  Check(hot.Size() == 0 && !hot.AnyWritten(), "an idle page stayed hot");

  // A page still being written neither holds up a finished one nor gets lost.
  for (const uint64_t address : {page * 4, page * 6})
    for (uint64_t frame = 1; frame <= 2; ++frame) hot.NoteWait(address, frame);
  hot.NoteWrite(page * 4, 8, 61);
  hot.NoteWrite(page * 6, 8, 60);
  Check(copy(61, 6) == 1 && copied[0] == std::pair {page * 6, uint64_t {60}} && hot.AnyWritten() &&
            copy(62, 6) == 1 && copied[0] == std::pair {page * 4, uint64_t {61}} && !hot.AnyWritten(),
        "an unfinished page held up a finished one or was forgotten");

  // Pages found in any order are copied in address order, also after a stop and after some left.
  constexpr uint64_t count = Libs::Graphics::HotPages::MaxPages;
  constexpr uint64_t step = 613; // Has no common factor with count, so every page comes up once.
  Libs::Graphics::HotPages many;
  std::vector<std::pair<uint64_t, uint64_t>> pages;
  const auto copy_many = [&](uint64_t tick, uint64_t frame, size_t limit) {
    pages.clear();
    many.ForEachSubmitted(tick, frame, [&](uint64_t address, uint64_t written) {
      if (pages.size() == limit) return false;
      pages.emplace_back(address, written);
      return true;
    });
  };
  // The pages [first, count), of which only the even ones are left if asked for, in order.
  const auto copied_from = [&](uint64_t first, uint64_t limit, bool even, uint64_t tick) {
    size_t at = 0;
    for (uint64_t i = first; i < count && at < limit; ++i) {
      if (even && i % 2 != 0) continue;
      if (at == pages.size() || pages[at++] != std::pair{page * 2 * i, tick}) return false;
    }
    return at == pages.size();
  };
  for (uint64_t frame = 1; frame <= 2; ++frame)
    for (uint64_t i = 0; i < count; ++i) many.NoteWait(page * 2 * (i * step % count), frame);
  // One page more takes the place of the oldest, here the one at address 0.
  many.NoteWait(page, 2);
  many.NoteWait(page, 3);
  Check(many.Size() == count, "the page limit was not kept");
  for (uint64_t i = 0; i < count; ++i) many.NoteWrite(page * 2 * (i * step % count) + 8, 8, 70);
  many.NoteWrite(page, page, 71);
  copy_many(72, 3, 100);
  Check(!pages.empty() && pages.front() == std::pair{page, uint64_t{71}}, "a new page did not replace the oldest");
  pages.erase(pages.begin());
  Check(copied_from(1, 99, false, 70), "hot pages were not copied in address order");
  copy_many(72, 3, count);
  Check(copied_from(100, count, false, 70) && !many.AnyWritten(),
        "a stop lost or repeated hot pages");
  constexpr uint64_t later = 4 + Libs::Graphics::HotPages::IdleFrames;
  many.NoteWait(0, later - 1);
  for (uint64_t i = 0; i < count; i += 2) many.NoteWait(page * 2 * i, later);
  many.NoteWrite(0, page * 2 * count, 80);
  many.Forget(later);
  copy_many(81, later, count);
  Check(many.Size() == count / 2 && copied_from(0, count, true, 80) && !many.AnyWritten(),
        "forgetting idle pages mixed up the ones left");
}

void TestSharedWatcherCounts() {
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  auto *memory = Allocate(page_size);
  const auto address = reinterpret_cast<uint64_t>(memory);

  manager.UpdatePageWatchers<true>(address + 8, 32);
  manager.UpdatePageWatchers<true>(address + 128, 64);
  manager.UpdatePageWatchers<false>(address + 8, 32);
  Check(Protection(memory) == PAGE_READONLY,
        "first unwatch released a shared watcher");
  manager.UpdatePageWatchers<false>(address + 128, 64);
  Check(IsWritable(memory), "last unwatch did not restore access");
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void TestWatcherTable() {
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  auto *memory = Allocate(page_size * 2);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const auto traps_reads = [&](uint64_t vaddr) {
    const auto *pages = static_cast<const uint8_t *const *>(
        manager.Watchers())[vaddr / TRACKER_REGION_SIZE];
    return pages != nullptr &&
           pages[vaddr % TRACKER_REGION_SIZE / page_size * Libs::Graphics::TRACKER_PAGE_STATE_SIZE +
                 Libs::Graphics::TRACKER_PAGE_ACCESS_OFFSET] != 0;
  };
  Check(!traps_reads(address), "the table knows a page nobody watched");
  manager.UpdatePageWatchers<true>(address, page_size * 2);
  Check(!traps_reads(address), "a write watcher looks like a read watcher");
  manager.UpdatePageWatchers<true, true>(address, page_size);
  Check(traps_reads(address) && !traps_reads(address + page_size),
        "the table does not show which page traps reads");
  manager.UpdatePageWatchers<false, true>(address, page_size);
  Check(!traps_reads(address), "the table kept a released read watcher");
  manager.UpdatePageWatchers<false>(address, page_size * 2);
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

// A stamp is odd only while every store traps, and never comes back once a store could get through.
void TestStamps() {
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  auto *memory = Allocate(page_size * 3);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const auto odd = [&](uint64_t page = 0) {
    return manager.Stamp(address + page * page_size) % 2 != 0;
  };
  Check(!odd(), "a page nobody watches has an odd stamp");
  g_stamps_seen.clear();
  g_stamped = &manager;
  manager.UpdatePageWatchers<true>(address, page_size * 2);
  Check(g_stamps_seen.size() == 1 && g_stamps_seen[0] % 2 == 0 && odd() && odd(1) && !odd(2),
        "a stamp was odd before stores trapped, or not afterwards");
  auto stamp = manager.Stamp(address);
  manager.UpdatePageWatchers<true>(address, page_size);
  manager.UpdatePageWatchers<false>(address, page_size);
  Check(manager.Stamp(address + 100) == stamp, "a second watcher changed the stamp");

  manager.UpdatePageWatchers<false>(address, page_size);
  Check(g_stamps_seen.size() == 2 && g_stamps_seen[1] % 2 == 0 && !odd() && odd(1),
        "a stamp was still odd when stores got through");
  manager.UpdatePageWatchers<true>(address, page_size);
  Check(odd() && manager.Stamp(address) != stamp, "a page that was open got its old stamp back");

  // A page that traps reads may hold GPU-written bytes.
  stamp = manager.Stamp(address);
  manager.UpdatePageWatchers<true, true>(address, page_size);
  Check(!odd(), "a page that traps reads has an odd stamp");
  manager.UpdatePageWatchers<false, true>(address, page_size);
  Check(odd() && manager.Stamp(address) != stamp, "a page the GPU wrote got its old stamp back");

  stamp = manager.Stamp(address);
  const auto next = manager.Stamp(address + page_size);
  manager.NoteWrite(address + page_size - 4, 8);
  Check(odd() && odd(1) && manager.Stamp(address) != stamp && manager.Stamp(address + page_size) != next,
        "a write past the protection kept a stamp");
  manager.ForgetStamps(address, page_size);
  Check(!odd() && odd(1), "a page that may be open has an odd stamp, or its neighbour has none");
  manager.NoteWrite(address, 4);
  Check(!odd(), "a write made a forgotten stamp odd");
  manager.UpdatePageWatchers<false>(address, page_size);
  Check(!odd(), "a stamp turned odd when stores got through");
  manager.UpdatePageWatchers<true>(address, page_size);
  Check(odd(), "a page watched again has no stamp");
  g_stamped = nullptr;
  manager.UpdatePageWatchers<false>(address, page_size * 2);
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void TestCrossRegionRange() {
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  constexpr uint64_t region_size = 4ull * 1024ull * 1024ull;
  auto *memory = Allocate(region_size * 2);
  const auto base = reinterpret_cast<uint64_t>(memory);
  const auto boundary = (base + region_size - 1) & ~(region_size - 1);
  Check(boundary >= base + page_size &&
            boundary + page_size <= base + region_size * 2,
        "test allocation does not contain a region boundary");

  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchers<true>(boundary - page_size, page_size * 2);
  Check(g_protection_calls == 2 && g_protection_ranges.size() == 2 &&
            g_protection_ranges[0].address == boundary - page_size &&
            g_protection_ranges[0].size == page_size &&
            g_protection_ranges[1].address == boundary &&
            g_protection_ranges[1].size == page_size,
        "cross-region watch was not split only at the region boundary");
  Check(!IsWritable(reinterpret_cast<void *>(boundary - page_size)) &&
            !IsWritable(reinterpret_cast<void *>(boundary)),
        "cross-region watch did not protect both pages");
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchers<false>(boundary - page_size, page_size * 2);
  Check(g_protection_calls == 2 && g_protection_ranges.size() == 2 &&
            g_protection_ranges[0].address == boundary - page_size &&
            g_protection_ranges[0].size == page_size &&
            g_protection_ranges[1].address == boundary &&
            g_protection_ranges[1].size == page_size,
        "cross-region unwatch was not split only at the region boundary");
  Check(IsWritable(reinterpret_cast<void *>(boundary - page_size)) &&
            IsWritable(reinterpret_cast<void *>(boundary)),
        "cross-region unwatch did not restore both pages");
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void TestBatchedWatcherRanges() {
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  constexpr uint64_t region_size = 4ull * 1024ull * 1024ull;
  constexpr uint64_t allocation_size = region_size * 3;
  auto *memory = Allocate(allocation_size);
  const auto address = reinterpret_cast<uint64_t>(memory);

  manager.UpdatePageWatchers<true>(address + page_size, page_size);
  manager.UpdatePageWatchers<true>(address + page_size * 3, page_size);
  manager.UpdatePageWatchers<true>(address, page_size * 5);
  manager.UpdatePageWatchers<false>(address, page_size * 5);
  Check(IsWritable(memory) && Protection(memory + page_size) == PAGE_READONLY &&
            IsWritable(memory + page_size * 2) &&
            Protection(memory + page_size * 3) == PAGE_READONLY &&
            IsWritable(memory + page_size * 4),
        "fragmented unwatch lost overlapping watcher counts");
  manager.UpdatePageWatchers<false>(address + page_size, page_size);
  manager.UpdatePageWatchers<false>(address + page_size * 3, page_size);

  g_protection_calls = 0;
  manager.UpdatePageWatchers<true>(address, allocation_size);
  Check(g_protection_calls == 4 && Protection(memory) == PAGE_READONLY &&
            Protection(memory + region_size) == PAGE_READONLY &&
            Protection(memory + region_size * 2) == PAGE_READONLY &&
            Protection(memory + allocation_size - page_size) == PAGE_READONLY,
        "large watch was not batched and protected by tracking region");
  manager.UpdatePageWatchers<false>(address, allocation_size);
  Check(IsWritable(memory) && IsWritable(memory + region_size) &&
            IsWritable(memory + region_size * 2) &&
            IsWritable(memory + allocation_size - page_size),
        "large cross-region unwatch did not restore the full range");

  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void TestRegionMaskWatcherRanges() {
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  constexpr auto region_size = TRACKER_REGION_SIZE;
  auto *memory = Allocate(region_size * 2);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto region_base =
      (allocation_base + region_size - 1) & ~(region_size - 1);
  Check(region_base + region_size <= allocation_base + region_size * 2,
        "test allocation does not contain a complete tracking region");

  RegionBits full_mask;
  full_mask.Fill();
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<true>(region_base, full_mask);
  Check(g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
            g_protection_ranges[0].address == region_base &&
            g_protection_ranges[0].size == region_size,
        "full region mask did not use one protection span");
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<false>(region_base, full_mask);
  Check(g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
            g_protection_ranges[0].address == region_base &&
            g_protection_ranges[0].size == region_size,
        "full region unmask did not use one protection span");

  RegionBits sparse_mask;
  sparse_mask.Set(1);
  sparse_mask.Set(3);
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<true>(region_base, sparse_mask);
  Check(g_protection_calls == 2 &&
            Protection(reinterpret_cast<void *>(region_base + page_size)) ==
                PAGE_READONLY &&
            IsWritable(reinterpret_cast<void *>(region_base + page_size * 2)) &&
            Protection(reinterpret_cast<void *>(region_base + page_size * 3)) ==
                PAGE_READONLY,
        "sparse region mask installed incorrect write watchers");
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<false>(region_base, sparse_mask);
  Check(g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
            g_protection_ranges[0].address == region_base + page_size &&
            g_protection_ranges[0].size == page_size * 3,
        "sparse unmask did not bridge a compatible gap");

  manager.UpdatePageWatchersForRegion<true>(region_base, sparse_mask);
  g_protection_calls = 0;
  manager.UpdatePageWatchersForRegion<true>(region_base, sparse_mask);
  Check(g_protection_calls == 0,
        "duplicate sparse watch changed an already protected range");
  manager.UpdatePageWatchersForRegion<false>(region_base, sparse_mask);
  Check(g_protection_calls == 0,
        "first sparse unwatch released a duplicate watcher");
  manager.UpdatePageWatchersForRegion<false>(region_base, sparse_mask);

  manager.UpdatePageWatchers<true>(region_base + page_size * 2, page_size);
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<true>(region_base, sparse_mask);
  Check(g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
            g_protection_ranges[0].address == region_base + page_size &&
            g_protection_ranges[0].size == page_size * 3,
        "sparse mask did not bridge a compatible protected gap");
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<false>(region_base, sparse_mask);
  Check(g_protection_calls == 2 && g_protection_ranges.size() == 2 &&
            g_protection_ranges[0].address == region_base + page_size &&
            g_protection_ranges[0].size == page_size &&
            g_protection_ranges[1].address == region_base + page_size * 3 &&
            g_protection_ranges[1].size == page_size,
        "sparse unmask crossed an incompatible protected gap");
  manager.UpdatePageWatchers<false>(region_base + page_size * 2, page_size);

  g_protection_calls = 0;
  manager.UpdatePageWatchersForRegion<true, true>(region_base, sparse_mask);
  Check(g_protection_calls == 2 &&
            Protection(reinterpret_cast<void *>(region_base + page_size)) ==
                PAGE_NOACCESS &&
            Protection(reinterpret_cast<void *>(region_base + page_size * 3)) ==
                PAGE_NOACCESS,
        "sparse read mask did not deny access");
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<false, true>(region_base, sparse_mask);
  Check(g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
            g_protection_ranges[0].size == page_size * 3,
        "sparse read unmask did not bridge a compatible gap");

  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void TestRegionEndpointBatching() {
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  constexpr auto region_size = TRACKER_REGION_SIZE;
  constexpr auto last_page = region_size / page_size - 1;
  auto *memory = Allocate(region_size * 2);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto region_base =
      (allocation_base + region_size - 1) & ~(region_size - 1);
  Check(region_base + region_size <= allocation_base + region_size * 2,
        "test allocation does not contain a complete tracking region");

  RegionBits endpoints;
  endpoints.Set(0);
  endpoints.Set(last_page);
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<true>(region_base, endpoints);
  Check(g_protection_calls == 2 && g_protection_ranges.size() == 2 &&
            g_protection_ranges[0].address == region_base &&
            g_protection_ranges[0].size == page_size &&
            g_protection_ranges[1].address ==
                region_base + region_size - page_size &&
            g_protection_ranges[1].size == page_size,
        "endpoint watch did not protect only the selected pages");

  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<false>(region_base, endpoints);
  Check(g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
            g_protection_ranges[0].address == region_base &&
            g_protection_ranges[0].size == region_size,
        "endpoint unwatch did not coalesce the compatible 4 MiB span");

  RegionBits full_mask;
  full_mask.Fill();
  manager.UpdatePageWatchersForRegion<true>(region_base, full_mask);
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<true>(region_base, full_mask);
  Check(g_protection_calls == 0,
        "duplicate full-region watch issued a redundant protection call");
  manager.UpdatePageWatchersForRegion<false>(region_base, full_mask);
  Check(g_protection_calls == 0,
        "first full-region unwatch released overlapping watcher counts");
  manager.UpdatePageWatchersForRegion<false>(region_base, full_mask);
  Check(g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
            g_protection_ranges[0].address == region_base &&
            g_protection_ranges[0].size == region_size,
        "last full-region unwatch did not use one 4 MiB protection call");

  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void TestReadWriteWatcherInteractions() {
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  constexpr auto region_size = TRACKER_REGION_SIZE;
  auto *memory = Allocate(region_size * 2);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto region_base =
      (allocation_base + region_size - 1) & ~(region_size - 1);
  Check(region_base + region_size <= allocation_base + region_size * 2,
        "test allocation does not contain a complete tracking region");

  RegionBits write_mask;
  write_mask.SetRange(10, 15);
  RegionBits read_mask;
  read_mask.Set(11);
  read_mask.Set(13);

  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<true>(region_base, write_mask);
  Check(g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
            g_protection_ranges[0].address == region_base + page_size * 10 &&
            g_protection_ranges[0].size == page_size * 5,
        "contiguous write watch was not batched");

  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<true, true>(region_base, read_mask);
  Check(
      g_protection_calls == 2 &&
          Protection(reinterpret_cast<void *>(region_base + page_size * 11)) ==
              PAGE_NOACCESS &&
          Protection(reinterpret_cast<void *>(region_base + page_size * 12)) ==
              PAGE_READONLY &&
          Protection(reinterpret_cast<void *>(region_base + page_size * 13)) ==
              PAGE_NOACCESS,
      "read watchers did not compose with write-only watchers");

  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<false>(region_base, write_mask);
  Check(
      g_protection_calls == 3 &&
          IsWritable(reinterpret_cast<void *>(region_base + page_size * 10)) &&
          Protection(reinterpret_cast<void *>(region_base + page_size * 11)) ==
              PAGE_NOACCESS &&
          IsWritable(reinterpret_cast<void *>(region_base + page_size * 12)) &&
          Protection(reinterpret_cast<void *>(region_base + page_size * 13)) ==
              PAGE_NOACCESS &&
          IsWritable(reinterpret_cast<void *>(region_base + page_size * 14)),
      "write unwatch changed pages still owned by read watchers");

  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<false, true>(region_base, read_mask);
  Check(
      g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
          g_protection_ranges[0].address == region_base + page_size * 11 &&
          g_protection_ranges[0].size == page_size * 3 &&
          IsWritable(reinterpret_cast<void *>(region_base + page_size * 11)) &&
          IsWritable(reinterpret_cast<void *>(region_base + page_size * 13)),
      "read unwatch did not coalesce through compatible writable state");

  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

// Pages whose read access another thread takes away later. That thread is held back here, so each
// check sees what holds before the closes are finished.
void TestLateCloses() {
  constexpr uint64_t page = TRACKER_PAGE_SIZE;
  PageManager manager;
  auto *memory = Allocate(page * 32);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const auto region = address & ~(TRACKER_REGION_SIZE - 1);
  const auto first = static_cast<size_t>((address - region) / page);
  const auto at = [&](size_t index) { return memory + index * page; };
  const auto written = [&](bool track, size_t from, size_t to) {
    RegionBits mask;
    mask.SetRange(first + from, first + to);
    track ? manager.UpdatePageWatchersForRegion<true, true>(region, mask)
          : manager.UpdatePageWatchersForRegion<false, true>(region, mask);
  };
  const auto awaits = [&](size_t index) { return manager.AwaitsClose(address + index * page, page); };

  manager.CloseLateHere(true);
  manager.UpdatePageWatchers<true>(address, page * 20);
  written(true, 0, 1);
  Check(Protection(at(0)) == PAGE_NOACCESS && !awaits(0), "a page closed late before that was started");

  manager.StartLateCloses();
  manager.CloseLateHere(true);
  manager.HoldLateCloses(true);
  (void)manager.TakeLateCloseCounts();
  auto calls = g_protection_calls;
  for (size_t index = 1; index < 4; ++index) written(true, index, index + 1);
  written(true, 5, 6);
  Check(g_protection_calls == calls && Protection(at(1)) == PAGE_READONLY && awaits(1) && awaits(5) &&
            !awaits(4),
        "a page was not left for later");
  Check((manager.Stamp(address + page) & 1u) == 0, "a page to be closed still had its stamp");
  std::thread([&] { manager.FinishCloses(manager.Closes()); }).join();
  Check(g_protection_calls == calls + 2 && Protection(at(1)) == PAGE_NOACCESS &&
            Protection(at(3)) == PAGE_NOACCESS && Protection(at(4)) == PAGE_READONLY &&
            Protection(at(5)) == PAGE_NOACCESS && !awaits(1) && !awaits(5),
        "neighbours were not closed together, or a page not at all");

  // Closed pages between late ones do not split the call.
  calls = g_protection_calls;
  written(true, 6, 7);
  manager.FinishCloses();
  written(true, 4, 5);
  written(true, 7, 8);
  manager.FinishCloses();
  Check(g_protection_calls == calls + 2 && Protection(at(4)) == PAGE_NOACCESS &&
            Protection(at(7)) == PAGE_NOACCESS,
        "closed pages split a call");

  // A page that opens again before its close came stays open.
  written(true, 9, 11);
  written(false, 9, 10);
  Check(Protection(at(9)) == PAGE_READONLY && !awaits(9) && awaits(10), "an opened page was not open");
  manager.FinishCloses();
  Check(Protection(at(9)) == PAGE_READONLY && Protection(at(10)) == PAGE_NOACCESS,
        "a late close hit a page that was open again");
  written(true, 9, 10);
  written(false, 9, 10);
  written(true, 9, 10);
  manager.FinishCloses();
  Check(Protection(at(9)) == PAGE_NOACCESS, "a page closed twice stayed open");

  // A second watcher that closes at once, as that of an image on its way back to guest memory.
  written(true, 13, 16);
  manager.UpdatePageWatchers<true, true>(address + page * 14, page);
  Check(Protection(at(14)) == PAGE_NOACCESS && !awaits(14) && Protection(at(13)) == PAGE_READONLY &&
            awaits(13) && awaits(15),
        "a page that had to close at once still waited");
  manager.UpdatePageWatchers<false, true>(address + page * 14, page);
  manager.FinishCloses();
  Check(Protection(at(13)) == PAGE_NOACCESS && Protection(at(14)) == PAGE_NOACCESS &&
            Protection(at(15)) == PAGE_NOACCESS,
        "a page with two watchers opened after the first left");
  written(false, 13, 16);

  // Stores to a page without a write watcher would get lost, so it closes at once.
  written(true, 24, 25);
  Check(Protection(at(24)) == PAGE_NOACCESS && !awaits(24), "a writable page was closed late");
  std::thread([&] { written(true, 12, 13); }).join();
  Check(Protection(at(12)) == PAGE_NOACCESS, "another thread's page was closed late");

  // While a close is made, others of the region can be asked for, but nothing else about it is done.
  (void)manager.TakeLateCloseCounts();
  written(true, 17, 18);
  manager.HoldCloseCall(true);
  std::thread closer([&] { manager.FinishCloses(manager.Closes()); });
  manager.AwaitHeldCall();
  std::atomic<bool> finished = false, opened = false;
  const char *unlocked = std::getenv("KYTY_CLOSE_UNLOCKED");
  if (unlocked == nullptr || unlocked[0] != '0') written(true, 19, 20); // Else it would wait for ever.
  const bool asked = awaits(19);
  std::thread waiter([&] {
    manager.FinishCloses(manager.Closes());
    finished = true;
  });
  std::thread opener([&] {
    written(false, 17, 18);
    opened = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  const bool early = finished || opened || !awaits(17) || Protection(at(17)) != PAGE_READONLY;
  manager.HoldCloseCall(false);
  closer.join();
  waiter.join();
  opener.join();
  Check(!early, "somebody relied on a close that was not made yet");
  Check(Protection(at(17)) == PAGE_READONLY && !awaits(17), "a page opened during its close stayed closed");
  if (unlocked == nullptr || unlocked[0] != '0') {
    Check(asked && Protection(at(19)) == PAGE_NOACCESS && !awaits(19), "a close asked for during another was lost");
    Check(manager.TakeLateCloseCounts().passed != 0, "a close waited for another one");
    written(false, 19, 20);
  }

  manager.HoldLateCloses(false);
  written(false, 0, 8);
  written(false, 9, 11);
  written(false, 12, 13);
  written(false, 24, 25);

  // Against the thread and against others that finish closes, as before a submission.
  std::atomic<bool> done = false;
  std::jthread other([&] {
    while (!done.load()) manager.FinishCloses(manager.Closes());
  });
  uint32_t random = 1, closed = 0;
  for (int round = 0; round < 3000; ++round) {
    for (int step = 0; step < 12; ++step) {
      random = random * 1664525u + 1013904223u;
      const auto index = (random >> 8u) % 20u;
      written((closed & 1u << index) == 0, index, index + 1);
      closed ^= 1u << index;
    }
    manager.FinishCloses();
    for (size_t index = 0; index < 20; ++index) {
      Check(Protection(at(index)) == ((closed & 1u << index) != 0 ? PAGE_NOACCESS : PAGE_READONLY),
            "a page's protection does not fit its watchers");
    }
  }
  done = true;
  other.join();
  for (size_t index = 0; index < 20; ++index) {
    if ((closed & 1u << index) != 0) written(false, index, index + 1);
  }
  const auto counts = manager.TakeLateCloseCounts();
  Check(counts.wrong == 0 && counts.made != 0 && counts.made <= counts.asked, "late closes went wrong");
  std::printf("late closes: %llu asked for, %llu calls, %llu on their own thread\n",
              static_cast<unsigned long long>(counts.asked), static_cast<unsigned long long>(counts.made),
              static_cast<unsigned long long>(counts.made_by_thread));
  manager.CloseLateHere(false);
  manager.UpdatePageWatchers<false>(address, page * 20);
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void TestConcurrentSharedWatchers() {
  constexpr size_t worker_count = 8;
  PageManager manager;
  auto *memory = Allocate(TRACKER_PAGE_SIZE);
  const auto address = reinterpret_cast<uint64_t>(memory);
  bool watched = false;
  std::barrier phase(worker_count, [&]() noexcept {
    watched = !watched;
    Check(Protection(memory) == (watched ? PAGE_READONLY : PAGE_READWRITE),
          "concurrent watchers lost protection or failed to restore writes");
  });
  std::vector<std::jthread> workers;
  for (size_t i = 0; i < worker_count; i++) {
    workers.emplace_back([&] {
      for (size_t round = 0; round < 100; round++) {
        manager.UpdatePageWatchers<true>(address, TRACKER_PAGE_SIZE);
        phase.arrive_and_wait();
        manager.UpdatePageWatchers<false>(address, TRACKER_PAGE_SIZE);
        phase.arrive_and_wait();
      }
    });
  }
  for (auto &worker : workers) {
    worker.join();
  }
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

[[noreturn]] void RunDeathCase(const char *name) {
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  if (std::strcmp(name, "invalid-range") == 0) {
    manager.UpdatePageWatchers<true>((1ull << 40u) - 1, 2);
  } else if (std::strcmp(name, "unknown-untrack") == 0) {
    manager.UpdatePageWatchers<false>(0x1000, page_size);
  } else if (std::strcmp(name, "destructor-watch") == 0) {
    auto doomed = std::make_unique<PageManager>();
    auto *memory = Allocate(page_size);
    const auto address = reinterpret_cast<uint64_t>(memory);
    doomed->UpdatePageWatchers<true>(address, page_size);
    doomed.reset();
  } else if (std::strcmp(name, "known-write-underflow") == 0) {
    auto *memory = Allocate(page_size);
    const auto address = reinterpret_cast<uint64_t>(memory);
    manager.UpdatePageWatchers<true>(address, page_size);
    manager.UpdatePageWatchers<false>(address, page_size);
    manager.UpdatePageWatchers<false>(address, page_size);
  } else if (std::strcmp(name, "read-overflow") == 0) {
    auto *memory = Allocate(page_size);
    const auto address = reinterpret_cast<uint64_t>(memory);
    RegionBits mask;
    const auto region_base = address & ~(TRACKER_REGION_SIZE - 1);
    const auto page = static_cast<size_t>((address - region_base) / page_size);
    mask.Set(page);
    for (uint32_t count = 0; count < 256; count++) {
      manager.UpdatePageWatchersForRegion<true, true>(region_base, mask);
    }
  } else if (std::strcmp(name, "write-overflow") == 0) {
    auto *memory = Allocate(page_size);
    const auto address = reinterpret_cast<uint64_t>(memory);
    for (uint32_t count = 0; count < 256; count++) {
      manager.UpdatePageWatchers<true>(address, page_size);
    }
  }
  std::_Exit(0x7f);
}

void CheckDeathCase(const char *name) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
  char path[MAX_PATH]{};
  Check(GetModuleFileNameA(nullptr, path, MAX_PATH) != 0,
        "GetModuleFileName failed");
  std::string command = std::string("\"") + path + "\" --death " + name;
  std::vector<char> mutable_command(command.begin(), command.end());
  mutable_command.push_back('\0');
  STARTUPINFOA startup{sizeof(startup)};
  PROCESS_INFORMATION process{};
  Check(CreateProcessA(nullptr, mutable_command.data(), nullptr, nullptr, FALSE,
                       CREATE_NO_WINDOW, nullptr, nullptr, &startup,
                       &process) != 0,
        "CreateProcess failed");
  Check(WaitForSingleObject(process.hProcess, 10000) == WAIT_OBJECT_0,
        "death test timed out");
  DWORD exit_code = 0;
  Check(
      GetExitCodeProcess(process.hProcess, &exit_code) != 0 &&
          (exit_code == 322 || exit_code == EXCEPTION_NONCONTINUABLE_EXCEPTION),
      "death case did not use the PageManager fatal exit");
  CloseHandle(process.hThread);
  CloseHandle(process.hProcess);
#else
#if defined(__APPLE__)
  std::vector<char> path(PATH_MAX);
  uint32_t path_size = static_cast<uint32_t>(path.size());
  if (_NSGetExecutablePath(path.data(), &path_size) != 0) {
    path.resize(path_size);
    Check(_NSGetExecutablePath(path.data(), &path_size) == 0,
          "_NSGetExecutablePath failed");
  }
#endif
  const pid_t pid = ::fork();
  Check(pid >= 0, "fork failed");
  if (pid == 0) {
#if defined(__APPLE__)
    ::execl(path.data(), "PageManagerTests", "--death", name, nullptr);
#else
    ::execl("/proc/self/exe", "PageManagerTests", "--death", name, nullptr);
#endif
    std::_Exit(0x7e);
  }
  int status = 0;
  Check(::waitpid(pid, &status, 0) == pid, "waitpid failed");
  const bool fatal_exit =
      WIFEXITED(status) && WEXITSTATUS(status) == (322 & 0xff);
  const bool fatal_signal = WIFSIGNALED(status);
  Check(fatal_exit || fatal_signal,
        "death case did not use the PageManager fatal exit");
#endif
}

void TestFatalPaths() {
  for (const char *name :
       {"invalid-range", "unknown-untrack", "destructor-watch",
        "known-write-underflow", "read-overflow", "write-overflow"}) {
    CheckDeathCase(name);
  }
}

} // namespace

namespace Libs::LibKernel::Memory {

bool ProtectGuestHostMemory(uint64_t vaddr, uint64_t size,
                            Common::VirtualMemory::Mode mode) {
  return ProtectAddressSpace(vaddr, size, mode);
}

} // namespace Libs::LibKernel::Memory

int main(int argc, char **argv) {
  if (argc == 3 && std::strcmp(argv[1], "--death") == 0) {
    RunDeathCase(argv[2]);
  }
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
  _putenv_s("KYTY_LATE_CLOSES", "2");
#else
  setenv("KYTY_LATE_CLOSES", "2", 1);
#endif
  TestWatchAndUnwatch();
  TestWatchAndUnwatch(Libs::LibKernel::Memory::kExtendedMemoryBase);
  TestSharedWatcherCounts();
  TestWatcherTable();
  TestStamps();
  TestCrossRegionRange();
  TestHotPages();
  TestBatchedWatcherRanges();
  TestRegionMaskWatcherRanges();
  TestRegionEndpointBatching();
  TestReadWriteWatcherInteractions();
  TestConcurrentSharedWatchers();
  TestLateCloses();
  TestFatalPaths();
  std::puts("PageManagerTests: all cases passed");
  return 0;
}
