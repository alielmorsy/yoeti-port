#include "common/hostException.h"
#include "common/virtualMemory.h"
#include "graphics/host_gpu/gpuRanges.h"
#include "graphics/host_gpu/hostStores.h"
#include "graphics/host_gpu/memoryTracker.h"
#include "graphics/host_gpu/rangeSet.h"
#include "loader/x64InstructionEmulator.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <semaphore>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach-o/dyld.h>
#include <csignal>
#include <limits.h>
#include <map>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#else
#include <csignal>
#include <map>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using Libs::Graphics::GuestRange;
using Libs::Graphics::MemoryTracker;
using Libs::Graphics::PageManager;
using Libs::Graphics::RangeSet;
using Libs::Graphics::TRACKER_ADDRESS_SIZE;

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "MemoryTrackerTests: failed: %s\n", text);
    std::abort();
  }
}

#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
using DWORD = uint32_t;
constexpr uint32_t PAGE_NOACCESS = 1;
constexpr uint32_t PAGE_READONLY = 2;
constexpr uint32_t PAGE_READWRITE = 3;
constexpr uint32_t MEM_RESERVE = 0;
constexpr uint32_t MEM_COMMIT = 0;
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

void *VirtualAlloc(void *address, size_t size, DWORD, uint32_t protection) {
#if defined(__APPLE__)
  mach_vm_address_t raw_address = reinterpret_cast<mach_vm_address_t>(address);
  const auto flags = address != nullptr ? VM_FLAGS_FIXED : VM_FLAGS_ANYWHERE;
  if (mach_vm_allocate(mach_task_self(), &raw_address, size, flags) !=
      KERN_SUCCESS) {
    return nullptr;
  }
  if (mach_vm_protect(mach_task_self(), raw_address, size, false,
                      static_cast<vm_prot_t>(ToHostProt(protection))) !=
      KERN_SUCCESS) {
    mach_vm_deallocate(mach_task_self(), raw_address, size);
    return nullptr;
  }
  void *raw = reinterpret_cast<void *>(raw_address);
  AllocationSizes()[raw] = size;
  return raw;
#else
  const int extra = address != nullptr ? MAP_FIXED_NOREPLACE : 0;
  void *raw = ::mmap(address, size, ToHostProt(protection),
                     MAP_PRIVATE | MAP_ANONYMOUS | extra, -1, 0);
  if (raw == MAP_FAILED) {
    return nullptr;
  }
  AllocationSizes()[raw] = size;
  return raw;
#endif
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
  Common::VirtualMemory::Mode mode;
};

std::vector<ProtectionCall> g_protection_log;
std::mutex g_protection_log_mutex;

void ResetProtectionLog() {
  g_protection_calls = 0;
  g_protection_log.clear();
}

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
    g_protection_log.push_back({vaddr, size, mode});
  }
  return VirtualProtect(reinterpret_cast<void *>(vaddr), size, protection,
                        &old_protection) != 0;
}

struct TrackerHarness {
  TrackerHarness() : tracker(page_manager) {}

  PageManager page_manager;
  MemoryTracker tracker;
};

uint8_t *AllocateFixedGuestRange(uint64_t size, uintptr_t offset) {
  // Keep the mapping inside the tracker's guest address space and preserve the
  // requested region alignment. A fixed address can be occupied by the host
  // process (notably by the macOS runner's ASLR layout).
  constexpr uintptr_t first_base = 0x0000000200000000ull;
  constexpr uintptr_t stride = 0x0000000100000000ull;
  for (uintptr_t attempt = 0; attempt < 256; attempt++) {
    auto *wanted = reinterpret_cast<void *>(first_base + offset + attempt * stride);
    auto *memory = static_cast<uint8_t *>(
        VirtualAlloc(wanted, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (memory == wanted) {
      return memory;
    }
    if (memory != nullptr) {
      Check(VirtualFree(memory, 0, MEM_RELEASE) != 0,
            "release unexpected fixed allocation failed");
    }
  }
  Check(false, "no free fixed guest address found");
  return nullptr;
}

uint8_t *Allocate(uint64_t pages) {
  const auto size = Libs::Graphics::TRACKER_PAGE_SIZE * pages;
  return AllocateFixedGuestRange(size, 0x10000);
}

void Release(uint8_t *memory) {
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void MarkGpuModified(MemoryTracker &tracker, uint64_t address, uint64_t size) {
  tracker.ForEachUploadRange(
      address, size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
}

void TestRangeSet() {
  RangeSet ranges;
  ranges.Add(0x1000, 0x80);
  ranges.Add(0x1080, 0x80);
  ranges.Add(0x1200, 0x40);
  Check(ranges.Contains(0x1010, 0xe0) && !ranges.Contains(0x1010, 0x200),
        "range set containment did not require full coverage");
  Check(ranges.Intersects(0x0fff, 2) && ranges.Intersects(0x11ff, 2) &&
            !ranges.Intersects(0x1100, 0x100) &&
            !ranges.Intersects(0x1240, 1),
        "range set intersection did not preserve half-open boundaries");
  std::vector<std::pair<uint64_t, uint64_t>> intersections;
  ranges.ForEachInRange(0x1070, 0x1b0, [&](uint64_t start, uint64_t end) {
    intersections.emplace_back(start, end);
  });
  Check(intersections.size() == 2 && intersections[0].first == 0x1070 &&
            intersections[0].second == 0x1100 &&
            intersections[1].first == 0x1200 && intersections[1].second == 0x1220,
        "range set did not merge and intersect exact byte ranges");
  ranges.Subtract(0x1040, 0x1e0);
  intersections.clear();
  ranges.ForEachInRange(0x1000, 0x300, [&](uint64_t start, uint64_t end) {
    intersections.emplace_back(start, end);
  });
  Check(intersections.size() == 2 && intersections[0].first == 0x1000 &&
            intersections[0].second == 0x1040 &&
            intersections[1].first == 0x1220 && intersections[1].second == 0x1240,
        "range set subtraction did not preserve both exact tails");
}

// A RangeSet, and the same set as one flag per address of a small window.
struct RangeSetModel {
  static constexpr uint64_t Window = 4096;
  using Ranges = std::vector<std::pair<uint64_t, uint64_t>>;

  uint64_t base = 0;
  RangeSet set;
  std::vector<uint8_t> flags = std::vector<uint8_t>(Window);

  void Change(bool add, uint64_t begin, uint64_t end) {
    if (add) {
      set.Add(base + begin, end - begin);
    } else {
      set.Subtract(base + begin, end - begin);
    }
    std::fill(flags.begin() + begin, flags.begin() + end, static_cast<uint8_t>(add));
  }

  Ranges Runs(uint64_t begin, uint64_t end) const {
    Ranges runs;
    for (auto at = begin; at < end; ++at) {
      if (flags[at] == 0) {
        continue;
      }
      if (at == begin || flags[at - 1] == 0) {
        runs.emplace_back(base + at, base + at);
      }
      runs.back().second = base + at + 1;
    }
    return runs;
  }

  // Compares the whole set and every query of [begin, end). Returns the number of intervals.
  size_t Compare(uint64_t begin, uint64_t end) const {
    Ranges all;
    Ranges part;
    set.ForEach([&](uint64_t first, uint64_t last) { all.emplace_back(first, last); });
    set.ForEachInRange(base + begin, end - begin, [&](uint64_t first, uint64_t last) {
      part.emplace_back(first, last);
    });
    const auto runs = Runs(begin, end);
    Check(all == Runs(0, Window), "range set differs from its model");
    Check(set.Empty() == all.empty(), "range set emptiness differs from its model");
    Check(part == runs, "range set iteration differs from its model");
    Check(set.Intersects(base + begin, end - begin) == !runs.empty(),
          "range set intersection differs from its model");
    Check(set.Contains(base + begin, end - begin) ==
              (runs == Ranges{{base + begin, base + end}}),
          "range set containment differs from its model");
    return all.size();
  }
};

void TestRangeSetModel() {
  constexpr uint64_t Window = RangeSetModel::Window;
  // The last base puts the end of the window at the largest address a range can end at.
  for (const uint64_t base : {uint64_t{0}, uint64_t{0x1234567000}, UINT64_MAX - Window}) {
    // Changes at every interval of sets whose sizes lie around those of the inline storage (8), a
    // split (128) and a join (64).
    for (const uint64_t count : {0, 1, 2, 7, 8, 9, 63, 64, 65, 127, 128, 129, 130, 193, 300}) {
      RangeSetModel model{.base = base};
      for (uint64_t i = 0; i < count; ++i) {
        model.Change(true, 3 + 6 * i, 6 + 6 * i);
      }
      Check(model.Compare(0, Window) == count, "range set lost intervals while it grew");
      for (uint64_t i = 0; i <= count; ++i) {
        const auto begin = 3 + 6 * i;
        for (const auto &[first, last] : RangeSetModel::Ranges{
                 {begin, begin + 3}, {begin, begin + 1}, {begin + 1, begin + 2},
                 {begin + 2, begin + 3}, {begin - 1, begin}, {begin + 3, begin + 4},
                 {begin + 3, begin + 6}, {begin - 3, begin + 6}, {begin + 1, begin + 6 * 70},
                 {begin, begin + 6 * 128}, {0, begin + 2}, {begin + 1, Window}}) {
          for (const bool add : {true, false}) {
            auto changed = model;
            changed.Change(add, first, last);
            changed.Compare(first, last);
          }
        }
      }
      // Taken as the buffer cache takes its sets: inline and in blocks, then used again.
      const RangeSetModel taken{base, std::exchange(model.set, {}), model.flags};
      taken.Compare(0, Window);
      std::ranges::fill(model.flags, uint8_t{0});
      model.Compare(0, Window);
      model.Change(true, 1, 2);
      model.Compare(0, Window);
      // Cleared, which keeps memory, and grown past its old size.
      for (uint32_t round = 0; round < 2; ++round) {
        model.set.Clear();
        std::ranges::fill(model.flags, uint8_t{0});
        model.Compare(0, Window);
        for (uint64_t i = 0; i < count + 10; ++i) {
          model.Change(true, 4 + 6 * i, 6 + 6 * i);
        }
        Check(model.Compare(0, Window) == count + 10, "a cleared range set kept or lost intervals");
      }
    }

    // Mostly adding and mostly subtracting in turn takes the set through all sizes.
    std::mt19937_64 random(base + 1);
    RangeSetModel model{.base = base};
    size_t most = 0;
    for (uint32_t step = 0; step < 40000; ++step) {
      const auto pick = [&](uint64_t longest) {
        const auto begin = random() % Window;
        return std::pair{begin, std::min(begin + 1 + random() % longest, Window)};
      };
      const bool filling = step / 4000 % 2 == 0;
      const bool wide = random() % 256 == 0;
      const auto [begin, end] = pick(wide ? Window / 4 : 3);
      model.Change(wide ? random() % 2 == 0 : (random() % 8 != 0) == filling, begin, end);
      const auto [first, last] = pick(random() % 2 == 0 ? 4 : Window);
      most = std::max(most, model.Compare(first, last));
      if (random() % 4096 == 0) {
        // As the buffer cache takes its sets.
        const RangeSetModel taken{base, std::exchange(model.set, {}), model.flags};
        taken.Compare(first, last);
        std::ranges::fill(model.flags, uint8_t{0});
        model.Compare(first, last);
      } else if (random() % 4096 == 0) {
        model.set.Clear();
        std::ranges::fill(model.flags, uint8_t{0});
        model.Compare(first, last);
      }
    }
    Check(most > 200, "range set model never needed several blocks");
  }
}

void TestGuestRange() {
  constexpr GuestRange empty{};
  constexpr GuestRange first_byte{1, 1};
  constexpr uint64_t extended_end = Libs::LibKernel::Memory::kExtendedMemoryBase +
                                    Libs::LibKernel::Memory::kExtendedMemorySize;
  constexpr GuestRange last_byte{extended_end - 1, 1};

  static_assert(empty.Empty() && !empty.Valid() && empty.ValidOrEmpty());
  static_assert(!first_byte.Empty() && first_byte.Valid() &&
                first_byte.ValidOrEmpty() && first_byte.End() == 2);
  static_assert(last_byte.Valid() && last_byte.End() == extended_end);

  Check(!GuestRange{0, 1}.Empty() && !GuestRange{0, 1}.ValidOrEmpty(),
        "zero-address nonempty guest range is rejected");
  Check(!GuestRange{1, 0}.Empty() && !GuestRange{1, 0}.ValidOrEmpty(),
        "nonzero-address empty guest range is rejected");
  Check(GuestRange{Libs::LibKernel::Memory::kExtendedMemoryBase, 1}.Valid() &&
            !GuestRange{Libs::Graphics::LOWER_ADDRESS_SIZE, 1}.Valid() &&
            !GuestRange{Libs::LibKernel::Memory::kExtendedMemoryBase - 1, 2}.Valid() &&
            !GuestRange{extended_end - 1, 2}.Valid(),
        "extended range and gap boundaries are enforced");
  Check(!GuestRange{TRACKER_ADDRESS_SIZE, 1}.Valid(),
        "first address beyond the guest range is rejected");
  Check(!GuestRange{TRACKER_ADDRESS_SIZE - 1, 2}.Valid(),
        "guest range crossing the address-space end is rejected");
  Check(!GuestRange{UINT64_MAX, 2}.Valid(), "wrapping guest range is rejected");
}

void TestQueriesDoNotRequireMappedOwnership() {
  constexpr uint64_t address = 0x0000000203000000ull;
  TrackerHarness harness;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  Check(harness.tracker.IsRegionCpuModified(address, page_size) &&
            !harness.tracker.IsRegionGpuModified(address, page_size),
        "unowned tracker range did not expose its initial CPU-dirty state");
}

void TestConcurrentRegionPublication() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(1);
  const auto address = reinterpret_cast<uint64_t>(memory);

  std::binary_semaphore start_first{0};
  std::binary_semaphore start_second{0};
  std::atomic_uint32_t cpu_dirty_results{0};
  std::jthread first([&] {
    start_first.acquire();
    if (tracker.IsRegionCpuModified(address, page_size)) {
      cpu_dirty_results.fetch_add(1, std::memory_order_relaxed);
    }
  });
  std::jthread second([&] {
    start_second.acquire();
    if (tracker.IsRegionCpuModified(address, page_size)) {
      cpu_dirty_results.fetch_add(1, std::memory_order_relaxed);
    }
  });
  start_first.release();
  start_second.release();
  first.join();
  second.join();

  tracker.MarkRegionAsCpuModified(address, page_size);
  Release(memory);
  Check(cpu_dirty_results.load(std::memory_order_relaxed) == 2,
        "concurrent region publication lost initial CPU ownership");
}

void TestCpuDirtyUpload() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(2);
  const auto address = reinterpret_cast<uint64_t>(memory);
  Check(tracker.IsRegionCpuModified(address + 16, 32),
        "new region was not CPU dirty");

  uint32_t ranges = 0;
  bool uploaded = false;
  tracker.ForEachUploadRange(
      address + 16, 32, false,
      [&](uint64_t upload_address, uint64_t upload_size) noexcept {
        Check(upload_address == address && upload_size == page_size,
              "upload range was not page aligned");
        ranges++;
      },
      [&]() noexcept { uploaded = true; });
  Check(ranges == 1 && uploaded &&
            !tracker.IsRegionCpuModified(address, page_size) &&
            Protection(memory) == PAGE_READONLY,
        "upload did not clear CPU dirty state and arm protection");

  tracker.MarkRegionAsCpuModified(address + 16, 32);
  Check(tracker.IsRegionCpuModified(address, page_size) && IsWritable(memory),
        "explicit CPU dirtiness did not release write protection");
  tracker.MarkRegionAsCpuModified(address, page_size * 2);
  Release(memory);
}

void TestCleanUploadPreservesOwnership() {
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = AllocateFixedGuestRange(region_size * 2, region_size);
  const auto address = reinterpret_cast<uint64_t>(memory);
  tracker.ForEachUploadRange(address, region_size * 2, false,
                             [](uint64_t, uint64_t) noexcept {},
                             []() noexcept {});

  for (const auto start : {address + 63 * page_size,
                           address + region_size - page_size}) {
    const auto before = start - page_size;
    const auto after = start + 2 * page_size;
    tracker.MarkRegionAsCpuModified(before, page_size);
    tracker.MarkRegionAsCpuModified(after, page_size);
    uint32_t ranges = 0;
    uint32_t completions = 0;
    ResetProtectionLog();
    tracker.ForEachUploadRange(
        start, 2 * page_size, false,
        [&](uint64_t, uint64_t) noexcept { ranges++; },
        [&]() noexcept { completions++; });
    Check(ranges == 0 && completions == 1 && g_protection_calls == 0 &&
              !tracker.IsRegionCpuModified(start, 2 * page_size),
          "clean read-only upload changed dirty state or protection");

    tracker.ForEachUploadRange(
        start, 2 * page_size, true,
        [&](uint64_t, uint64_t) noexcept { ranges++; },
        [&]() noexcept { completions++; });
    Check(ranges == 0 && completions == 2 &&
              tracker.IsRegionGpuModified(start, page_size) &&
              tracker.IsRegionGpuModified(start + page_size, page_size) &&
              Protection(reinterpret_cast<void *>(start)) == PAGE_NOACCESS &&
              Protection(reinterpret_cast<void *>(start + page_size)) ==
                  PAGE_NOACCESS &&
              tracker.IsRegionCpuModified(before, page_size) &&
              tracker.IsRegionCpuModified(after, page_size) &&
              !tracker.IsRegionGpuModified(before, page_size) &&
              !tracker.IsRegionGpuModified(after, page_size) &&
              IsWritable(reinterpret_cast<void *>(before)) &&
              IsWritable(reinterpret_cast<void *>(after)),
          "clean written upload lost GPU ownership or changed dirty neighbors");
    tracker.UnmarkRegionAsGpuModified(start, 2 * page_size);
  }
  tracker.MarkRegionAsCpuModified(address, region_size * 2);
  Release(memory);
}

void BenchmarkCleanUploads() {
  constexpr uint64_t size = 256ull * 1024 * 1024;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = AllocateFixedGuestRange(size, 0);
  const auto address = reinterpret_cast<uint64_t>(memory);
  tracker.ForEachUploadRange(address, size, false,
                             [](uint64_t, uint64_t) noexcept {},
                             []() noexcept {});
  std::puts("chunk_bytes,sweeps,calls,elapsed_ns,ns_per_sweep,ns_per_call");
  for (const uint64_t chunk : {size, Libs::Graphics::TRACKER_REGION_SIZE,
                               uint64_t{64 * 1024}}) {
    uint64_t ranges = 0;
    uint64_t completions = 0;
    uint64_t sweeps = 0;
    ResetProtectionLog();
    const auto start = std::chrono::steady_clock::now();
    std::chrono::nanoseconds elapsed{};
    do {
      for (uint64_t offset = 0; offset < size; offset += chunk) {
        tracker.ForEachUploadRange(
            address + offset, chunk, false,
            [&](uint64_t, uint64_t) noexcept { ranges++; },
            [&]() noexcept { completions++; });
      }
      sweeps++;
      elapsed = std::chrono::steady_clock::now() - start;
    } while (elapsed < std::chrono::milliseconds(250));
    Check(ranges == 0 && completions == sweeps * (size / chunk) &&
              g_protection_calls == 0,
          "clean upload benchmark changed ranges, completion, or protection");
    std::printf("%llu,%llu,%llu,%lld,%.2f,%.2f\n",
                static_cast<unsigned long long>(chunk),
                static_cast<unsigned long long>(sweeps),
                static_cast<unsigned long long>(completions),
                static_cast<long long>(elapsed.count()),
                static_cast<double>(elapsed.count()) / sweeps,
                static_cast<double>(elapsed.count()) / completions);
  }
  tracker.MarkRegionAsCpuModified(address, size);
  Release(memory);
}

void TestRangeInvalidation() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr uint64_t size = Libs::Graphics::TRACKER_REGION_SIZE * 2;
  auto *memory = AllocateFixedGuestRange(size, 0x1000000);
  const auto address = reinterpret_cast<uint64_t>(memory);

  tracker.ForEachUploadRange(
      address, size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  Check(tracker.IsRegionGpuModified(address, size) && !IsWritable(memory),
        "range invalidation setup did not establish GPU ownership");
  uint32_t flushes = 0;
  tracker.InvalidateRegion(address + 16, size - 32, [&] {
    flushes++;
    tracker.ForEachDownloadRange<true>(address + 16, size - 32,
                                       [](uint64_t, uint64_t) noexcept {});
    tracker.MarkRegionAsCpuModified(address + 16, size - 32);
  });
  Check(flushes == 1 && !tracker.IsRegionGpuModified(address, size) &&
            tracker.IsRegionCpuModified(address, size) && IsWritable(memory) &&
            IsWritable(memory + size - 1),
        "range invalidation did not batch ownership transfer across regions");
  tracker.InvalidateRegion(address + 16, size - 32, [&] { flushes++; });
  Check(flushes == 1,
        "clean range invalidation unnecessarily requested a GPU flush");
  tracker.MarkRegionAsCpuModified(address, size);
  Release(memory);
}

void TestDirtyPagesAreNotedBeforeTheyOpen() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(2);
  const auto address = reinterpret_cast<uint64_t>(memory);
  tracker.ForEachUploadRange(
      address, page_size * 2, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  uint32_t notes = 0;
  bool was_watched = false;
  const auto invalidate = [&] {
    tracker.InvalidateRegion(
        address, 1, [] { Check(false, "a clean page had GPU-written bytes"); },
        [&](bool watched) {
          was_watched = watched;
          // A thread that finds the page noted must find it dirty, and nobody can have stored yet.
          Check(tracker.IsRegionCpuModified(address, 1), "a page was noted before it was dirty");
          Check(notes++ != 0 || !IsWritable(memory), "a page was open before it was noted");
        });
  };
  invalidate();
  Check(notes == 1 && was_watched && IsWritable(memory) && !IsWritable(memory + page_size),
        "invalidating a page did not note or open it");
  invalidate();
  Check(notes == 2 && !was_watched, "a page that was open already was not noted, or as a watched one");
  // Closed only by an image: no buffer holds it, so nobody should close it ahead.
  harness.page_manager.UpdatePageWatchers<true>(address, page_size);
  invalidate();
  Check(notes == 3 && !was_watched && !IsWritable(memory), "an image's watch counted as the region's");
  harness.page_manager.UpdatePageWatchers<false>(address, page_size);
  tracker.CloseCpuModified(address, page_size);
  invalidate();
  Check(notes == 4 && was_watched && IsWritable(memory), "a page closed ahead did not count as watched");
  tracker.MarkRegionAsCpuModified(address, page_size * 2);
  Release(memory);
}

void TestGpuReacquisitionAfterInvalidation() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(1);
  const auto address = reinterpret_cast<uint64_t>(memory);

  tracker.ForEachUploadRange(
      address, page_size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  Check(tracker.IsRegionGpuModified(address, page_size) &&
            !tracker.IsRegionCpuModified(address, page_size),
        "reacquisition setup did not establish GPU ownership");

  uint32_t flushes = 0;
  uint32_t uploads = 0;
  std::binary_semaphore reacquire{0};
  std::binary_semaphore reacquired{0};
  std::jthread publisher([&] {
    reacquire.acquire();
    tracker.ForEachUploadRange(
        address + 16, 32, true,
        [&](uint64_t, uint64_t) noexcept { uploads++; }, []() noexcept {});
    reacquired.release();
  });
  tracker.InvalidateRegion(address + 16, 32, [&] {
    flushes++;
    tracker.ForEachDownloadRange<true>(address + 16, 32,
                                       [](uint64_t, uint64_t) noexcept {});
    tracker.MarkRegionAsCpuModified(address + 16, 32);
    reacquire.release();
    reacquired.acquire();
  });
  publisher.join();
  Check(flushes == 1 && uploads == 1 &&
            tracker.IsRegionGpuModified(address, page_size) &&
            !tracker.IsRegionCpuModified(address, page_size) &&
            !IsWritable(memory),
        "invalidation rejected a new generation of GPU ownership");

  tracker.UnmarkRegionAsGpuModified(address, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size);
  Release(memory);
}

void TestGpuDirtyBits() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(2);
  const auto address = reinterpret_cast<uint64_t>(memory);

  tracker.ForEachUploadRange(
      address, page_size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  Check(tracker.IsRegionGpuModified(address, page_size) &&
            !tracker.IsRegionGpuModified(address + page_size, page_size) &&
            Protection(memory) == PAGE_NOACCESS,
        "GPU dirty state escaped the requested range");
  // CPU-dirtying the next page does not conflict with the GPU-dirty one.
  tracker.MarkRegionAsCpuModified(address + page_size, page_size);
  tracker.UnmarkRegionAsGpuModified(address, page_size);
  Check(!tracker.IsRegionGpuModified(address, page_size) &&
            Protection(memory) == PAGE_READONLY,
        "GPU dirty state did not restore write-only tracking");
  // Nor does CPU-dirtying the previous page.
  MarkGpuModified(tracker, address + page_size, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size);
  tracker.UnmarkRegionAsGpuModified(address + page_size, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size * 2);
  Release(memory);
}

void TestRepeatedGpuWrites() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(3);
  const auto address = reinterpret_cast<uint64_t>(memory);
  uint32_t uploaded = 0, done = 0;
  const auto write = [&](uint64_t first, uint64_t pages) {
    ResetProtectionLog();
    uploaded = done = 0;
    tracker.ForEachUploadRange(
        address + first * page_size + 16, pages * page_size - 32, true,
        [&](uint64_t, uint64_t bytes) noexcept {
          uploaded += static_cast<uint32_t>(bytes / page_size);
        },
        [&]() noexcept { ++done; });
    Check(done == 1 && tracker.IsRegionGpuModified(address + first * page_size, page_size) &&
              Protection(memory + first * page_size) == PAGE_NOACCESS,
          "a GPU write left its page open or lost its upload step");
  };
  write(0, 2);
  Check(uploaded == 2 && g_protection_calls != 0, "a first GPU write uploaded nothing");
  write(0, 2);
  Check(uploaded == 0 && g_protection_calls == 0, "a repeated GPU write closed its pages again");
  write(1, 2);
  Check(uploaded == 1 && Protection(memory + 2 * page_size) == PAGE_NOACCESS,
        "a page beside a written one was skipped");
  // A readback and a store open the first page; the next write has to upload and close it.
  tracker.UnmarkRegionAsGpuModified(address, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size);
  Check(Protection(memory) == PAGE_READWRITE, "a store left its page closed");
  write(0, 3);
  Check(uploaded == 1, "a store before a repeated GPU write was not uploaded");
  tracker.UnmarkRegionAsGpuModified(address, page_size * 3);
  tracker.MarkRegionAsCpuModified(address, page_size * 3);
  Release(memory);
}

void TestExactDirtyIntervalsSharingTrackerPage() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(1);
  const auto address = reinterpret_cast<uint64_t>(memory);

  tracker.ForEachUploadRange(
      address, page_size, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  RangeSet exact_dirty;
  exact_dirty.Add(address + 64, 16);
  exact_dirty.Add(address + 192, 32);

  ResetProtectionLog();
  MarkGpuModified(tracker, address + 64, 16);
  MarkGpuModified(tracker, address + 192, 32);
  Check(g_protection_calls == 1 &&
            tracker.IsRegionGpuModified(address, page_size) &&
            Protection(memory) == PAGE_NOACCESS,
        "disjoint byte dirtiness duplicated the page watcher");

  exact_dirty.Subtract(address + 64, 16);
  if (!exact_dirty.Intersects(address, page_size)) {
    tracker.UnmarkRegionAsGpuModified(address, page_size);
  }
  Check(g_protection_calls == 1 &&
            tracker.IsRegionGpuModified(address, page_size) &&
            Protection(memory) == PAGE_NOACCESS,
        "draining one exact interval prematurely released its shared page");

  exact_dirty.Subtract(address + 192, 32);
  if (!exact_dirty.Intersects(address, page_size)) {
    tracker.UnmarkRegionAsGpuModified(address, page_size);
  }
  Check(g_protection_calls == 2 &&
            !tracker.IsRegionGpuModified(address, page_size) &&
            Protection(memory) == PAGE_READONLY,
        "draining the final exact interval did not release its tracker page");

  tracker.MarkRegionAsCpuModified(address, page_size);
  Release(memory);
}

void TestGpuDownloadProtectionMirrors() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(4);
  const auto address = reinterpret_cast<uint64_t>(memory);

  tracker.ForEachUploadRange(
      address, page_size * 4, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  MarkGpuModified(tracker, address + 16, 32);
  MarkGpuModified(tracker, address + page_size * 2 + 16, 32);

  std::vector<std::pair<uint64_t, uint64_t>> visited;
  ResetProtectionLog();
  tracker.ForEachDownloadRange<false>(
      address, page_size * 3,
      [&](uint64_t range_address, uint64_t range_size) noexcept {
        visited.push_back({range_address, range_size});
      });
  Check(visited.size() == 2 && visited[0].first == address &&
            visited[0].second == page_size &&
            visited[1].first == address + page_size * 2 &&
            visited[1].second == page_size && g_protection_calls == 0 &&
            tracker.IsRegionGpuModified(address, page_size * 3),
        "non-clearing download changed protection or lost sparse ranges");

  visited.clear();
  bool protected_during_download = false;
  tracker.ForEachDownloadRange<true>(
      address + 16, 32,
      [&](uint64_t range_address, uint64_t range_size) noexcept {
        protected_during_download = Protection(memory) == PAGE_NOACCESS;
        visited.push_back({range_address, range_size});
      });
  Check(protected_during_download && visited.size() == 1 &&
            visited[0].first == address &&
            visited[0].second == page_size && g_protection_log.size() == 1 &&
            g_protection_log[0].address == address &&
            g_protection_log[0].size == page_size &&
            g_protection_log[0].mode == Common::VirtualMemory::Mode::Read &&
            !tracker.IsRegionGpuModified(address, page_size) &&
            tracker.IsRegionGpuModified(address + page_size * 2, page_size) &&
            Protection(memory) == PAGE_READONLY &&
            Protection(memory + page_size * 2) == PAGE_NOACCESS,
        "partial download did not preserve the CPU/GPU protection mirrors");

  visited.clear();
  ResetProtectionLog();
  tracker.ForEachDownloadRange<true>(
      address + 16, 32,
      [&](uint64_t range_address, uint64_t range_size) noexcept {
        visited.push_back({range_address, range_size});
      });
  Check(visited.empty() && g_protection_calls == 0 &&
            tracker.IsRegionGpuModified(address + page_size * 2, page_size),
        "idempotent partial download disturbed another GPU-owned page");

  tracker.UnmarkRegionAsGpuModified(address, page_size * 3);
  Check(!tracker.IsRegionGpuModified(address, page_size * 3) &&
            Protection(memory + page_size * 2) == PAGE_READONLY,
        "broad final unmark did not restore write-only tracking");
  ResetProtectionLog();
  tracker.MarkRegionAsCpuModified(address + 16, 32);
  Check(
      g_protection_log.size() == 1 && g_protection_log[0].address == address &&
          g_protection_log[0].size == page_size &&
          g_protection_log[0].mode == Common::VirtualMemory::Mode::ReadWrite &&
          IsWritable(memory) && !IsWritable(memory + page_size),
      "CPU-dirty transition did not release only its write watcher");

  tracker.MarkRegionAsCpuModified(address, page_size * 4);
  Release(memory);
}

void TestCrossRegionUpload() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = AllocateFixedGuestRange(region_size * 2, 0x10000);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const auto boundary = (address + region_size - 1) & ~(region_size - 1);
  for (const bool is_written : {false, true}) {
    TrackerHarness harness;
    auto &tracker = harness.tracker;
    uint32_t ranges = 0;
    tracker.ForEachUploadRange(
        boundary - page_size, page_size * 2, is_written,
        [&](uint64_t start, uint64_t size) noexcept {
          Check(start == boundary - page_size + ranges * page_size &&
                    size == page_size,
                "cold upload did not visit both region boundaries exactly");
          ranges++;
        },
        [&]() noexcept {
          Check(ranges == 2 &&
                    Protection(reinterpret_cast<void *>(boundary - page_size)) ==
                        PAGE_READONLY &&
                    Protection(reinterpret_cast<void *>(boundary)) == PAGE_READONLY,
                "cold upload completed before clearing and protecting both regions");
        });
    for (const auto page : {boundary - page_size, boundary}) {
      Check(!tracker.IsRegionCpuModified(page, page_size) &&
                tracker.IsRegionGpuModified(page, page_size) == is_written &&
                Protection(reinterpret_cast<void *>(page)) ==
                    (is_written ? PAGE_NOACCESS : PAGE_READONLY),
            "cross-region upload did not preserve final ownership and protection");
    }
    Check(IsWritable(reinterpret_cast<void *>(boundary - 2 * page_size)) &&
              IsWritable(reinterpret_cast<void *>(boundary + page_size)),
          "cross-region upload changed neighboring pages");
    tracker.UnmarkRegionAsGpuModified(boundary - page_size, 2 * page_size);
    tracker.MarkRegionAsCpuModified(address, region_size * 2);
  }
  Release(memory);
}

void TestConcurrentColdUploads() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = AllocateFixedGuestRange(region_size * 2, region_size);
  const auto address = reinterpret_cast<uint64_t>(memory);
  std::counting_semaphore<2> start{0};
  std::counting_semaphore<2> upload_entered{0};
  std::counting_semaphore<2> finish_upload{0};
  std::vector<std::jthread> workers;
  for (const auto page : {address, address + region_size}) {
    workers.emplace_back([&, page] {
      start.acquire();
      uint32_t ranges = 0;
      tracker.ForEachUploadRange(
          page, page_size, true,
          [&](uint64_t upload_address, uint64_t upload_size) noexcept {
            Check(upload_address == page && upload_size == page_size,
                  "concurrent cold upload lost its dirty page");
            ranges++;
          },
          [&]() noexcept {
            Check(ranges == 1, "concurrent cold upload skipped its dirty page");
            upload_entered.release();
            finish_upload.acquire();
          });
    });
  }
  start.release(2);
  const bool first_entered = upload_entered.try_acquire_for(std::chrono::seconds(5));
  const bool second_entered = upload_entered.try_acquire_for(std::chrono::seconds(5));
  finish_upload.release(2);
  for (auto &worker : workers) {
    worker.join();
  }
  Check(first_entered && second_entered,
        "cold writable uploads serialized disjoint regions");
  for (const auto page : {address, address + region_size}) {
    Check(!tracker.IsRegionCpuModified(page, page_size) &&
              tracker.IsRegionGpuModified(page, page_size) &&
              Protection(reinterpret_cast<void *>(page)) == PAGE_NOACCESS,
          "concurrent cold upload did not retain GPU ownership");
    tracker.UnmarkRegionAsGpuModified(page, page_size);
  }
  tracker.MarkRegionAsCpuModified(address, region_size * 2);
  Release(memory);
}

// Runs probe on a thread while an upload of the page at address is parked in
// its callback, holding that region's lock, and returns whether the probe
// finished within 5 s.
template <typename Probe>
bool RunDuringParkedUpload(MemoryTracker &tracker, uint64_t address,
                           Probe &&probe) {
  std::binary_semaphore upload_entered{0};
  std::binary_semaphore finish_upload{0};
  std::binary_semaphore probe_finished{0};
  std::jthread uploader([&] {
    tracker.ForEachUploadRange(
        address, Libs::Graphics::TRACKER_PAGE_SIZE, true,
        [](uint64_t, uint64_t) noexcept {},
        [&]() noexcept {
          upload_entered.release();
          finish_upload.acquire();
        });
  });
  upload_entered.acquire();
  std::jthread worker([&] {
    probe();
    probe_finished.release();
  });
  const bool finished = probe_finished.try_acquire_for(std::chrono::seconds(5));
  finish_upload.release();
  uploader.join();
  worker.join();
  return finished;
}

void TestUploadDoesNotSerializeDisjointRegion() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(region_size * 2 / page_size);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto second_region =
      (allocation_base & ~(region_size - 1)) + region_size;
  Check(second_region + page_size <= allocation_base + region_size * 2,
        "test allocation does not span two tracker regions");

  // Publish both managers before the concurrent section so this test measures
  // tracker access serialization rather than manager allocation.
  Check(tracker.IsRegionCpuModified(allocation_base, page_size) &&
            tracker.IsRegionCpuModified(second_region, page_size),
        "disjoint upload setup did not initialize both regions");

  const bool completed_while_upload_blocked =
      RunDuringParkedUpload(tracker, allocation_base, [&] {
        MarkGpuModified(tracker, second_region, page_size);
      });
  const bool second_marked =
      tracker.IsRegionGpuModified(second_region, page_size);

  tracker.UnmarkRegionAsGpuModified(allocation_base, page_size);
  tracker.UnmarkRegionAsGpuModified(second_region, page_size);
  tracker.MarkRegionAsCpuModified(allocation_base, region_size * 2);
  Release(memory);
  Check(completed_while_upload_blocked && second_marked,
        "upload callback serialized an unrelated tracker region");
}

void TestQueriesSkipRegionLock() {
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(1);
  const auto address = reinterpret_cast<uint64_t>(memory);

  bool cpu_modified = true;
  bool gpu_modified = true;
  // The upload holds the region lock until its writes are marked.
  const bool completed_while_upload_blocked =
      RunDuringParkedUpload(tracker, address, [&] {
        cpu_modified = tracker.IsRegionCpuModified(address, page_size);
        gpu_modified = tracker.IsRegionGpuModified(address, page_size);
        tracker.ForEachUploadRange(
            address, page_size, false, [](uint64_t, uint64_t) noexcept {},
            []() noexcept {});
      });

  const bool marked = tracker.IsRegionGpuModified(address, page_size);
  tracker.UnmarkRegionAsGpuModified(address, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size);
  Release(memory);
  Check(completed_while_upload_blocked && !cpu_modified && !gpu_modified &&
            marked,
        "dirty queries or a clean read-only upload waited for the region lock");
}

void TestDownloadDoesNotSerializeDisjointRegion() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(region_size * 2 / page_size);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto second_region =
      (allocation_base & ~(region_size - 1)) + region_size;
  Check(second_region + page_size <= allocation_base + region_size * 2,
        "test allocation does not span two tracker regions");

  tracker.ForEachUploadRange(
      allocation_base, page_size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  tracker.ForEachUploadRange(
      second_region, page_size, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});

  std::binary_semaphore download_entered{0};
  std::binary_semaphore finish_download{0};
  std::binary_semaphore mutation_finished{0};
  std::jthread downloader([&] {
    tracker.ForEachDownloadRange<false>(
        allocation_base, second_region + page_size - allocation_base,
        [&](uint64_t address, uint64_t) noexcept {
          if (address == allocation_base) {
            download_entered.release();
            finish_download.acquire();
          }
        });
  });
  download_entered.acquire();
  std::jthread mutation([&] {
    MarkGpuModified(tracker, second_region, page_size);
    mutation_finished.release();
  });

  const bool completed_while_download_blocked =
      mutation_finished.try_acquire_for(std::chrono::seconds(5));
  finish_download.release();
  downloader.join();
  mutation.join();

  const bool both_gpu_owned =
      tracker.IsRegionGpuModified(allocation_base, page_size) &&
      tracker.IsRegionGpuModified(second_region, page_size);
  tracker.UnmarkRegionAsGpuModified(allocation_base, page_size);
  tracker.UnmarkRegionAsGpuModified(second_region, page_size);
  tracker.MarkRegionAsCpuModified(allocation_base, region_size * 2);
  Release(memory);
  Check(completed_while_download_blocked && both_gpu_owned,
        "download callback serialized an unrelated tracker region");
}

void TestGpuUnmarkUsesRegionMask() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(region_size * 2 / page_size);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto region_base =
      (allocation_base + region_size - 1) & ~(region_size - 1);
  Check(region_base + region_size + page_size <=
            allocation_base + region_size * 2,
        "test allocation does not span two complete tracker regions");

  const auto sparse_begin = region_base + page_size;
  tracker.ForEachUploadRange(
      sparse_begin, page_size * 3, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  MarkGpuModified(tracker, sparse_begin, page_size);
  MarkGpuModified(tracker, sparse_begin + page_size * 2, page_size);
  ResetProtectionLog();
  tracker.UnmarkRegionAsGpuModified(sparse_begin, page_size * 3);
  Check(
      g_protection_calls == 1 && g_protection_log.size() == 1 &&
          g_protection_log[0].address == sparse_begin &&
          g_protection_log[0].size == page_size * 3 &&
          g_protection_log[0].mode == Common::VirtualMemory::Mode::Read &&
          !tracker.IsRegionGpuModified(sparse_begin, page_size * 3) &&
          Protection(reinterpret_cast<void *>(sparse_begin)) == PAGE_READONLY &&
          Protection(reinterpret_cast<void *>(sparse_begin + page_size)) ==
              PAGE_READONLY &&
          Protection(reinterpret_cast<void *>(sparse_begin + page_size * 2)) ==
              PAGE_READONLY,
      "GPU unmark did not coalesce a sparse 4 MiB region mask");
  ResetProtectionLog();
  tracker.UnmarkRegionAsGpuModified(sparse_begin, page_size * 3);
  Check(g_protection_calls == 0,
        "idempotent GPU unmark performed a protection call");

  const auto boundary = region_base + region_size;
  const auto cross_begin = boundary - page_size;
  tracker.ForEachUploadRange(
      cross_begin, page_size * 2, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  MarkGpuModified(tracker, cross_begin, page_size * 2);
  ResetProtectionLog();
  tracker.UnmarkRegionAsGpuModified(cross_begin, page_size * 2);
  Check(g_protection_calls == 2 && g_protection_log.size() == 2 &&
            g_protection_log[0].address == cross_begin &&
            g_protection_log[0].size == page_size &&
            g_protection_log[0].mode == Common::VirtualMemory::Mode::Read &&
            g_protection_log[1].address == boundary &&
            g_protection_log[1].size == page_size &&
            g_protection_log[1].mode == Common::VirtualMemory::Mode::Read &&
            !tracker.IsRegionGpuModified(cross_begin, page_size * 2),
        "cross-region GPU unmark did not use one update per 4 MiB region");

  tracker.MarkRegionAsCpuModified(allocation_base, region_size * 2);
  Release(memory);
}

void TestFullRegionGpuUnmarkBatching() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(region_size * 2 / page_size);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto region_base =
      (allocation_base + region_size - 1) & ~(region_size - 1);
  Check(region_base + region_size <= allocation_base + region_size * 2,
        "test allocation does not contain a complete tracker region");

  tracker.ForEachUploadRange(
      region_base, region_size, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  MarkGpuModified(tracker, region_base, region_size);
  Check(tracker.IsRegionGpuModified(region_base, region_size) &&
            Protection(reinterpret_cast<void *>(region_base)) ==
                PAGE_NOACCESS &&
            Protection(reinterpret_cast<void *>(region_base + region_size -
                                                page_size)) == PAGE_NOACCESS,
        "full-region setup did not establish GPU read protection");

  ResetProtectionLog();
  tracker.UnmarkRegionAsGpuModified(region_base, region_size);
  Check(
      g_protection_log.size() == 1 &&
          g_protection_log[0].address == region_base &&
          g_protection_log[0].size == region_size &&
          g_protection_log[0].mode == Common::VirtualMemory::Mode::Read &&
          !tracker.IsRegionGpuModified(region_base, region_size) &&
          Protection(reinterpret_cast<void *>(region_base)) == PAGE_READONLY &&
          Protection(reinterpret_cast<void *>(region_base + region_size -
                                              page_size)) == PAGE_READONLY,
      "full-region GPU unmark did not use one exact 4 MiB protection request");

  tracker.MarkRegionAsCpuModified(allocation_base, region_size * 2);
  Release(memory);
}

[[noreturn]] void RunDeathCase(const char *name) {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(1);
  const auto address = reinterpret_cast<uint64_t>(memory);
  if (std::strcmp(name, "gpu-dirty-explicit-cpu") == 0) {
    tracker.ForEachUploadRange(
        address, page_size, true, [](uint64_t, uint64_t) noexcept {},
        []() noexcept {});
    tracker.MarkRegionAsCpuModified(address, page_size);
  } else if (std::strcmp(name, "reentrant-upload") == 0) {
    tracker.ForEachUploadRange(
        address, page_size, true, [](uint64_t, uint64_t) noexcept {},
        [&]() noexcept {
          tracker.MarkRegionAsCpuModified(address, page_size);
        });
  } else if (std::strcmp(name, "recursive-tracking-lock") == 0) {
    Libs::Graphics::TrackingSpinLock lock;
    lock.lock();
    lock.lock();
  } else if (std::strcmp(name, "non-owner-tracking-unlock") == 0) {
    Libs::Graphics::TrackingSpinLock lock;
    lock.lock();
    std::thread worker([&] { lock.unlock(); });
    worker.join();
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
        "MemoryTracker death test timed out");
  DWORD exit_code = 0;
  Check(
      GetExitCodeProcess(process.hProcess, &exit_code) != 0 &&
          (exit_code == 321 || exit_code == EXCEPTION_NONCONTINUABLE_EXCEPTION),
      "MemoryTracker death path used the wrong exit");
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
    ::execl(path.data(), "MemoryTrackerTests", "--death", name, nullptr);
#else
    ::execl("/proc/self/exe", "MemoryTrackerTests", "--death", name, nullptr);
#endif
    std::_Exit(0x7e);
  }
  int status = 0;
  Check(::waitpid(pid, &status, 0) == pid, "waitpid failed");
  const bool fatal_exit =
      WIFEXITED(status) && WEXITSTATUS(status) == (321 & 0xff);
  Check(fatal_exit || WIFSIGNALED(status),
        "MemoryTracker death path used the wrong exit");
#endif
}

void TestFatalPaths() {
  for (const char *name : {"gpu-dirty-explicit-cpu", "reentrant-upload",
                           "recursive-tracking-lock", "non-owner-tracking-unlock"}) {
    CheckDeathCase(name);
  }
}

#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
void *g_fault_stack = nullptr;
constexpr size_t FAULT_STACK_SIZE = 64 * 1024;
volatile sig_atomic_t g_stack_faults = 0;

bool HandleStackFault(const Common::HostException::ExceptionInfo &info) {
  using namespace Common::HostException;
  stack_t active_stack{};
  const auto fault_address = reinterpret_cast<uintptr_t>(g_fault_stack) +
                             FAULT_STACK_SIZE - sizeof(uintptr_t);
  if (info.type != ExceptionType::AccessViolation ||
      info.access_violation_type != AccessViolationType::Write ||
      info.access_violation_vaddr != fault_address ||
      ::sigaltstack(nullptr, &active_stack) != 0 ||
      (active_stack.ss_flags & SS_ONSTACK) == 0) {
    std::_Exit(1);
  }
  g_stack_faults = 1;
  return ::mprotect(g_fault_stack, FAULT_STACK_SIZE,
                    PROT_READ | PROT_WRITE) == 0;
}

// A stack write must fault before any signal frame can use the protected stack.
__attribute__((naked)) void WriteProtectedStack(void *) {
  asm volatile("mov %rsp, %rax\n"
               "mov %rdi, %rsp\n"
               "push %rax\n"
               "pop %rsp\n"
               "ret\n");
}

void TestFaultOnProtectedStack() {
  const pid_t pid = ::fork();
  Check(pid >= 0, "stack fault fork failed");
  if (pid == 0) {
    std::thread worker([] {
      Check(Common::HostException::InitializeThreadSignalStack(),
            "initialize thread signal stack failed");
      Check(Common::HostException::InstallHandler(HandleStackFault),
            "install stack fault handler failed");
      g_fault_stack = ::mmap(nullptr, FAULT_STACK_SIZE, PROT_READ,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      Check(g_fault_stack != MAP_FAILED, "allocate protected stack failed");
      WriteProtectedStack(static_cast<char *>(g_fault_stack) + FAULT_STACK_SIZE);
      Check(g_stack_faults == 1, "protected stack write did not resume");
      struct sigaction action{};
      Check(::sigaction(SIGSEGV, nullptr, &action) == 0 &&
                action.sa_handler != SIG_DFL,
            "stack fault reset the process handler");
      Check(::munmap(g_fault_stack, FAULT_STACK_SIZE) == 0,
            "release protected stack failed");
    });
    worker.join();
    std::_Exit(0);
  }
  int status = 0;
  Check(::waitpid(pid, &status, 0) == pid && WIFEXITED(status) &&
            WEXITSTATUS(status) == 0,
        "fault on a protected stack did not recover");
}
#endif

void TestClosedDirtyPages() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(8);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const auto page = [&](uint64_t index) { return address + index * page_size; };
  std::vector<uint64_t> uploaded;
  const auto upload = [&](uint64_t first, uint64_t count, bool written = false) {
    uploaded.clear();
    g_protection_calls = 0;
    tracker.ForEachUploadRange(
        page(first), count * page_size, written,
        [&](uint64_t begin, uint64_t size) noexcept {
          for (auto at = begin; at < begin + size; at += page_size) {
            uploaded.push_back((at - address) / page_size);
          }
        },
        []() noexcept {});
    return uploaded.size();
  };
  const auto fault = [&](uint64_t index) {
    tracker.InvalidateRegion(page(index), 1, [] { Check(false, "a page had GPU-written bytes"); });
  };

  // A buffer's first look at its pages makes their region; without one, closing does nothing.
  tracker.CloseCpuModified(page(0), page_size * 4);
  Check(IsWritable(memory), "closing touched pages no buffer holds");
  Check(tracker.IsRegionCpuModified(page(0), page_size * 8), "new pages are not dirty");

  // Closed ahead, a page still owes its upload, which then needs no protection call.
  tracker.CloseCpuModified(page(0), page_size * 4);
  Check(!IsWritable(memory) && !IsWritable(memory + 3 * page_size) && IsWritable(memory + 4 * page_size) &&
            tracker.IsRegionCpuModified(page(0), 1),
        "closing dirty pages went wrong");
  g_protection_calls = 0;
  tracker.CloseCpuModified(page(0), page_size * 4);
  Check(g_protection_calls == 0, "closed pages were closed again");
  Check(upload(0, 4) == 4 && g_protection_calls == 0 && !IsWritable(memory) &&
            !tracker.IsRegionCpuModified(page(0), page_size * 4),
        "the upload of closed pages closed them again or skipped them");
  tracker.CloseCpuModified(page(0), page_size * 4);
  Check(g_protection_calls == 0 && !tracker.IsRegionCpuModified(page(0), page_size * 4),
        "closing touched clean pages");

  // A store after the closing opens the page and is uploaded, closed or not.
  fault(1);
  tracker.CloseCpuModified(page(0), page_size * 4);
  fault(1);
  Check(IsWritable(memory + page_size) && !IsWritable(memory), "a store did not open its closed page");
  Check(upload(0, 4) == 1 && uploaded[0] == 1 && g_protection_calls == 1 && !IsWritable(memory + page_size),
        "a store to a closed page was lost");

  // Stores past the protection leave the page closed, and an open one open.
  fault(2);
  g_protection_calls = 0;
  tracker.MarkRegionAsStored(page(1) + 8, page_size + 8);
  Check(g_protection_calls == 0 && !IsWritable(memory + page_size) && IsWritable(memory + 2 * page_size) &&
            tracker.IsRegionCpuModified(page(1), 1),
        "noting a store changed a protection");
  Check(upload(0, 8) == 6 && uploaded[0] == 1 && uploaded[1] == 2, "a noted store was not uploaded");

  // The GPU takes a closed page over, and the page opens completely afterwards.
  tracker.MarkRegionAsStored(page(3), 8);
  Check(upload(3, 1, true) == 1 && Protection(memory + 3 * page_size) == PAGE_NOACCESS &&
            !tracker.IsRegionCpuModified(page(3), 1),
        "a GPU write did not take a closed page over");
  tracker.UnmarkRegionAsGpuModified(page(3), page_size);
  Check(Protection(memory + 3 * page_size) == PAGE_READONLY, "a released page is not watched");
  tracker.MarkRegionAsStored(page(0), 8);
  tracker.MarkRegionAsCpuModified(address, page_size * 8);
  for (uint64_t index = 0; index < 8; ++index) {
    Check(IsWritable(memory + index * page_size), "a page stayed closed");
  }

  // While its region is busy, a page is left to its upload.
  tracker.ForEachUploadRange(
      page(7), page_size, true, [](uint64_t, uint64_t) noexcept {},
      [&]() noexcept { tracker.CloseCpuModified(page(0), page_size); });
  Check(IsWritable(memory) && tracker.IsRegionCpuModified(page(0), 1), "closing waited for a busy region");
  tracker.CloseCpuModified(page(0), page_size);
  Check(!IsWritable(memory), "a free region was not closed");
  tracker.UnmarkRegionAsGpuModified(page(7), page_size);
  tracker.MarkRegionAsCpuModified(address, page_size * 8);
  Release(memory);
}

// StorePast with nothing to store, as only the marks matter here.
template <typename OnMarked = void (*)(uint64_t, uint64_t)>
MemoryTracker::StorePastResult StorePast(MemoryTracker &tracker, uint64_t vaddr, uint64_t size,
                                         OnMarked &&on_marked = [](uint64_t, uint64_t) {}) {
  return tracker.StorePast(vaddr, size, [] { return true; }, on_marked);
}

void TestHostStores() {
  Libs::Graphics::HostStores stores;
  RangeSet written;
  const auto publish = [&](uint64_t address, uint64_t size) {
    written = {};
    stores.Publish(address, size, [&](uint64_t begin, uint64_t end) {
      written.Add(begin, end - begin);
    });
  };
  Check(!stores.Pending() && stores.Store(0x1010, 0x10, [] { return true; }) &&
            stores.Store(0x1040, 0x40, [] { return true; }) && stores.Pending(),
        "a store was not recorded");
  Check(!stores.Store(0x1000, 0x100, [] { return false; }),
        "a store that did not happen was recorded");
  publish(0x1000, 0x60);
  Check(written.Contains(0x1000, 0x10) && !written.Intersects(0x1010, 0x10) &&
            written.Contains(0x1020, 0x20) && !written.Intersects(0x1040, 0x20),
        "a download replaced stored bytes or lost its own");
  stores.Drop(0x1040, 0x40);
  const auto taken = stores.Take();
  Check(taken.Contains(0x1010, 0x10) && !taken.Intersects(0x1040, 0x40) && !stores.Pending(),
        "stores were not taken once");
  publish(0x1000, 0x60);
  Check(written.Contains(0x1000, 0x60), "a taken store still hid a download");
}

void TestRepeatedFaults() {
  using Libs::Graphics::RepeatedFaults;
  constexpr uint64_t Page = 0x2010243000;
  RepeatedFaults::Thread thread, other;
  auto now = RepeatedFaults::Clock::now();
  const auto past = [&](RepeatedFaults::Thread &who, uint64_t pc, uint64_t vaddr) {
    now += std::chrono::microseconds(5);
    return RepeatedFaults::StorePast(who, pc, vaddr, now);
  };
  // Stores that get through never fault twice, so nothing changes for them.
  for (uint64_t i = 0; i < 1000; ++i) {
    Check(!past(thread, 0x1000, Page + i * 0x1000), "a first fault did not open its page");
  }
  Check(!past(thread, 0x1000, Page) && !past(thread, 0x1004, Page) && !past(thread, 0x1000, Page + 8),
        "another store was taken for a repeated one");
  // The same store again: it and what follows on the page is stored, up to the limit.
  Check(!past(thread, 0x2000, Page + 0x1d0) && past(thread, 0x2000, Page + 0x1d0),
        "a store that does not get through still waits for its page");
  Check(!past(other, 0x2000, Page + 0x1d0), "one thread's fault counted for another");
  uint32_t stores = 1;
  while (past(thread, 0x3000 + stores, Page + stores * 8)) {
    ++stores;
  }
  Check(stores == RepeatedFaults::MaxStores, "a page is stored to past its protection without end");
  // Another page, or time that has passed, ends it as well.
  Check(!past(other, 0x2000, Page + 0x1d0) && past(other, 0x2000, Page + 0x1d0) &&
            past(other, 0x2004, Page + 0x1d8) && !past(other, 0x2004, Page + 0x1000),
        "a fresh page was not opened, or the known one was");
  now += std::chrono::milliseconds(2);
  Check(!past(other, 0x200c, Page + 16), "a page stays closed for good");
  now += std::chrono::milliseconds(2);
  Check(!past(other, 0x200c, Page + 16), "faults far apart counted as repeated");
}

// A store past the protection is uploaded, its page stays closed, and GPU-written pages refuse it.
void TestStoresPastPages() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(4);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const auto upload = [&](uint64_t page, bool written) {
    uint64_t bytes = 0;
    tracker.ForEachUploadRange(
        address + page * page_size, page_size, written,
        [&](uint64_t, uint64_t size) noexcept { bytes += size; }, []() noexcept {});
    return bytes;
  };
  Check(upload(0, false) == page_size && upload(0, false) == 0, "the page is not clean at first");
  g_protection_calls = 0;
  Check(StorePast(tracker, address + 0x1d0, 16) != MemoryTracker::StorePastResult::BlockedByGpu, "a closed page refused a store");
  Check(tracker.IsRegionCpuModified(address, 1), "the store would not be uploaded");
  Check(upload(0, false) == page_size && g_protection_calls == 0,
        "a store past the protection opened or closed its page");
  Check(upload(1, true) == page_size, "the second page is not uploaded before its GPU write");
  Check(StorePast(tracker, address + page_size, 16) == MemoryTracker::StorePastResult::BlockedByGpu, "a GPU-written page took a store");
  Check(!tracker.IsRegionCpuModified(address + page_size, 1),
        "a refused store left a GPU-written page dirty");
  tracker.UnmarkRegionAsGpuModified(address + page_size, page_size);
  Check(StorePast(tracker, address + page_size, 16) != MemoryTracker::StorePastResult::BlockedByGpu, "the page refuses stores for good");
  tracker.MarkRegionAsCpuModified(address, 4 * page_size);
  Release(memory);
}

// The GPU thread marks the page of a store, reads its old bytes back and unmarks it, as soon as it
// can once the bytes are stored. It must not get to it before the store is noted.
void TestStorePastIsOneStep() {
  using Result = MemoryTracker::StorePastResult;
  constexpr uint64_t page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(1);
  const auto page = reinterpret_cast<uint64_t>(memory);
  PageManager pages;
  MemoryTracker tracker(pages);
  std::atomic<int> bytes{1}, buffer{1};
  const auto upload = [&](bool written) {
    tracker.ForEachUploadRange(
        page, page_size, written, [&](uint64_t, uint64_t) noexcept { buffer = bytes.load(); },
        []() noexcept {});
  };
  upload(false);
  std::atomic<bool> read_back{false};
  std::thread gpu;
  const auto result = tracker.StorePast(
      page, 16,
      [&] {
        bytes = 2;
        gpu = std::thread([&] {
          upload(true);
          bytes = buffer.load();
          tracker.UnmarkRegionAsGpuModified(page, page_size);
          read_back = true;
        });
        const auto start = std::chrono::steady_clock::now();
        while (!read_back && std::chrono::steady_clock::now() - start < std::chrono::milliseconds(200)) {
          std::this_thread::yield();
        }
        return true;
      },
      [](uint64_t, uint64_t) {});
  gpu.join();
  Check(result == Result::MarkedDirty && bytes == 2 && buffer == 2,
        "a readback between a store and its mark put the old bytes back");
  Check(tracker.StorePast(page, 16, [] { return false; }, [](uint64_t, uint64_t) {}) == Result::NotStored &&
            !tracker.IsRegionCpuModified(page, 1),
        "a store that failed was noted");
  tracker.MarkRegionAsCpuModified(page, page_size);
  Release(memory);
}

void TestStorePastEx() {
  using Result = Libs::Graphics::MemoryTracker::StorePastResult;
  constexpr uint64_t page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(4 * page_size);
  const auto address = reinterpret_cast<uint64_t>(memory);
  Libs::Graphics::PageManager pages;
  Libs::Graphics::MemoryTracker tracker(pages);
  const auto upload = [&](uint64_t page, bool written) {
    uint64_t bytes = 0;
    tracker.ForEachUploadRange(
        address + page * page_size, page_size, written,
        [&](uint64_t, uint64_t size) noexcept { bytes += size; }, []() noexcept {});
    return bytes;
  };
  Check(upload(0, false) == page_size, "page 0 did not start dirty");
  Check(StorePast(tracker, address + 16, 32) == Result::MarkedDirty,
        "clean closed page did not return MarkedDirty");
  Check(StorePast(tracker, address + 64, 32) == Result::AlreadyDirty,
        "already-dirty closed page did not return AlreadyDirty");
  Check(pages.MaxWriteWatchers(address, page_size) == 1,
        "single-owner closed page should have 1 write watcher");
  pages.UpdatePageWatchers<true, false>(address, page_size);
  Check(pages.MaxWriteWatchers(address, page_size) == 2,
        "two write watchers were not reported as 2");
  pages.UpdatePageWatchers<false, false>(address, page_size);
  Check(upload(1, true) == page_size, "page 1 did not transition to GPU-dirty");
  Check(StorePast(tracker, address + page_size, 16) == Result::BlockedByGpu,
        "GPU-dirty page did not return BlockedByGpu");
  // Multi-thread stress: store + TryMarkRegionAsStoredEx racing ForEachUploadRange.
  std::atomic<uint64_t> data[4]{};
  std::atomic<bool> stop{false};
  std::thread writer([&] {
    for (uint64_t i = 1; i <= 2000; ++i) {
      data[0].store(i, std::memory_order_release);
      (void)StorePast(tracker, address + 2 * page_size, 16);
    }
    stop.store(true, std::memory_order_release);
  });
  uint64_t last_seen = 0;
  uint64_t uploaded_count = 0;
  while (!stop.load(std::memory_order_acquire)) {
    tracker.ForEachUploadRange(
        address + 2 * page_size, page_size, false,
        [&](uint64_t, uint64_t) noexcept {
          last_seen = data[0].load(std::memory_order_acquire);
          uploaded_count++;
        },
        []() noexcept {});
  }
  tracker.ForEachUploadRange(
      address + 2 * page_size, page_size, false,
      [&](uint64_t, uint64_t) noexcept {
        last_seen = data[0].load(std::memory_order_acquire);
        uploaded_count++;
      },
      []() noexcept {});
  writer.join();
  Check(last_seen == 2000 && uploaded_count != 0,
        "concurrent TryMarkRegionAsStoredEx lost the final write");
  tracker.UnmarkRegionAsGpuModified(address + page_size, page_size);
  tracker.MarkRegionAsCpuModified(address, 4 * page_size);
  Release(memory);
}

void TestStorePastExMissingAndOpen() {
  using Result = Libs::Graphics::MemoryTracker::StorePastResult;
  constexpr uint64_t page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  constexpr uint64_t region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  auto *memory = Allocate(region_size + 2 * page_size);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const auto border = Common::AlignUp(address + page_size, region_size);
  const auto page0 = border - page_size; // Region 0
  const auto page1 = border;             // Region 1
  Libs::Graphics::PageManager pages;
  Libs::Graphics::MemoryTracker tracker(pages);

  // Fix 1: missing RegionManager must count as MarkedDirty, never AlreadyDirty.
  Check(!tracker.HasRegion(page0), "fresh region should not exist yet");
  Check(StorePast(tracker, page0, page_size) == Result::MarkedDirty,
        "missing RegionManager must return MarkedDirty");

  // Fix 1: open CPU-dirty page (m_cpu_dirty=1, m_closed=0) must return MarkedDirty.
  Check(tracker.IsRegionCpuModified(page0, page_size) && tracker.HasRegion(page0),
        "page0 should create RegionManager as CPU-dirty and open");
  Check(StorePast(tracker, page0, page_size) == Result::MarkedDirty,
        "open CPU-dirty page must return MarkedDirty");

  // Fix 2b: a run crossing a 4 MiB region border that ends in BlockedByGpu must still queue
  // the dirtied pages in the earlier region under manager->lock.
  uint64_t uploaded0 = 0;
  tracker.ForEachUploadRange(
      page0, page_size, false,
      [&](uint64_t, uint64_t size) noexcept { uploaded0 += size; }, []() noexcept {});
  uint64_t uploaded1 = 0;
  tracker.ForEachUploadRange(
      page1, page_size, true,
      [&](uint64_t, uint64_t size) noexcept { uploaded1 += size; }, []() noexcept {});
  Check(uploaded0 == page_size && uploaded1 == page_size,
        "border setup failed to upload page0 clean and mark page1 GPU-dirty");

  Libs::Graphics::RangeSet queued;
  std::mutex queued_mutex;
  const auto result = StorePast(tracker,
      page0, 2 * page_size, [&](uint64_t addr, uint64_t bytes) {
        std::lock_guard lock(queued_mutex);
        queued.Add(addr, bytes);
      });
  Check(result == Result::BlockedByGpu, "border run ending in GPU-dirty must return BlockedByGpu");
  Check(!tracker.IsRegionCpuModified(page0, page_size) && queued.Empty(),
        "a refused store marked or queued a page");
  bool stored = false;
  const auto store = [&] { return stored = true; };
  Check(tracker.StorePast(page0, 2 * page_size, store, [](uint64_t, uint64_t) {}) == Result::BlockedByGpu &&
            !stored,
        "a store over a region border ran though one of its pages is GPU-written");

  tracker.UnmarkRegionAsGpuModified(page1, page_size);
  tracker.MarkRegionAsCpuModified(page0, 2 * page_size);
  Release(memory);
}

void TestStorePastExTwoWriterRace() {
  using Result = Libs::Graphics::MemoryTracker::StorePastResult;
  constexpr uint64_t page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(page_size);
  const auto page = reinterpret_cast<uint64_t>(memory);
  Libs::Graphics::PageManager pages;
  Libs::Graphics::MemoryTracker tracker(pages);
  uint64_t uploaded = 0;
  tracker.ForEachUploadRange(
      page, page_size, false,
      [&](uint64_t, uint64_t size) noexcept { uploaded += size; }, []() noexcept {});
  Check(uploaded == page_size, "two-writer setup failed to clean page");

  Libs::Graphics::RangeSet queued;
  std::mutex queued_mutex;
  std::binary_semaphore start_b{0};
  std::atomic<bool> b_saw_queued{false};
  std::thread writer_b([&] {
    start_b.acquire();
    (void)StorePast(tracker, page, page_size, [&](uint64_t addr, uint64_t bytes) {
      std::lock_guard lock(queued_mutex);
      queued.Add(addr, bytes);
    });
    std::lock_guard lock(queued_mutex);
    b_saw_queued.store(queued.Contains(page, page_size), std::memory_order_release);
  });
  (void)StorePast(tracker, page, page_size, [&](uint64_t addr, uint64_t bytes) {
    start_b.release();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    std::lock_guard lock(queued_mutex);
    queued.Add(addr, bytes);
  });
  writer_b.join();
  Check(b_saw_queued.load(std::memory_order_acquire),
        "second writer returned before the first writer queued BDA sync");
  tracker.MarkRegionAsCpuModified(page, page_size);
  Release(memory);
}

void TestGpuWriteTicks() {
  auto ticks = std::make_unique<Libs::Graphics::GpuWriteTicks>();
  constexpr uint64_t Block = 0x10000;
  Check(ticks->Latest(0x5000000000) == 0, "memory without GPU writes has a tick");
  ticks->Note(0x5000000000 + Block - 4, 8, 7);
  Check(ticks->Latest(0x5000000000) == 7 && ticks->Latest(0x5000000000 + Block) == 7 &&
            ticks->Latest(0x5000000000 + 2 * Block) == 0,
        "a write over two blocks was not noted in exactly these");
  ticks->Note(0x5000000000, 1, 9);
  Check(ticks->Latest(0x5000000000) == 9 && ticks->Latest(0x5000000000 + Block) == 7,
        "a later write did not replace the tick");
  ticks->Note(0x5000000000, 0x100000000, 11);
  Check(ticks->Latest(0x5000000000) == 11 && ticks->Latest(0x50ffff0000) == 11,
        "a write larger than the table was lost");
}

void TestStoreLimit() {
  using Libs::Graphics::StoreLimit;
  using Way = StoreLimit::Way;
  StoreLimit limit(4);
  StoreLimit::Thread thread, other;
  auto now = StoreLimit::Clock::now();
  bool finished = true;
  uint32_t asked = 0;
  const auto choose = [&](uint64_t pc, StoreLimit::Thread &who) {
    return limit.Choose(who, pc, now, [&] {
      asked++;
      return finished;
    });
  };
  for (uint32_t store = 0; store < 4; ++store) {
    Check(choose(0x1000, thread) == Way::InPlace, "a store under the limit was not made in place");
  }
  Check(asked == 0, "a store under the limit asked for the GPU");
  Check(choose(0x1000, thread) == Way::ReadFinished && choose(0x1000, other) == Way::ReadFinished,
        "a copy loop goes on faulting although the GPU is done");
  // The instruction is over the limit for two seconds. That must not make a store wait.
  finished = false;
  now += std::chrono::milliseconds(20);
  Check(choose(0x1000, thread) == Way::KeptInPlace, "a single store waits for the GPU");
  for (uint32_t store = 1; store < 4; ++store) {
    Check(choose(0x1000, thread) == Way::KeptInPlace, "a store waits before the second limit");
  }
  Check(choose(0x1000, thread) == Way::Wait, "a copy loop faults without end");
  Check(choose(0x2000, thread) == Way::InPlace, "the limit of one instruction hit another");
  now += std::chrono::milliseconds(20);
  Check(choose(0x1000, thread) == Way::KeptInPlace, "the second limit outlives its window");
  finished = true;
  Check(choose(0x1000, thread) == Way::ReadFinished, "a finished readback was not taken");
  now += std::chrono::seconds(3);
  Check(choose(0x1000, thread) == Way::InPlace, "an instruction rests for good");
}

// One guest store against one GPU write, the copy of the written bytes, its landing and the news
// that the GPU is done, in every possible order, for a store over the limit.
void TestStoreOrders() {
  using Libs::Graphics::StoreLimit;
  enum Event : uint32_t { Store, Write, Copy, Land, Finish };
  constexpr uint64_t Page = 0x7000;
  uint32_t orders = 0, kept = 0;
  for (const uint32_t stored : {8u, 0u, 2u}) { // Beside, over and across the GPU's bytes 0-3.
    std::array<Event, 5> order{Store, Write, Copy, Land, Finish};
    do {
      const auto at = [&](Event event) { return std::ranges::find(order, event); };
      if (at(Write) > at(Copy) || at(Copy) > at(Land) || at(Write) > at(Finish) ||
          at(Finish) > at(Land)) {
        continue; // A copy waits for the write, and lands after it.
      }
      std::array<uint8_t, 16> memory{}, gpu{}, copy{}, expected{};
      Libs::Graphics::HostStores stores;
      auto ticks = std::make_unique<Libs::Graphics::GpuWriteTicks>();
      RangeSet dirty;
      StoreLimit limit(1);
      StoreLimit::Thread thread;
      uint64_t gpu_tick = 0;
      const auto now = StoreLimit::Clock::now();
      const auto finished = [&] { return ticks->Latest(Page) <= gpu_tick; };
      (void)limit.Choose(thread, 0x1000, now, finished);
      (void)limit.Choose(thread, 0x1000, now, [] { return true; }); // Now the instruction rests.
      const auto land = [&](const std::array<uint8_t, 16> &bytes) {
        dirty.ForEachInRange(Page, 16, [&](uint64_t begin, uint64_t end) {
          stores.Publish(begin, end - begin, [&](uint64_t first, uint64_t last) {
            std::memcpy(&memory[first - Page], &bytes[first - Page], last - first);
          });
        });
        dirty = {};
      };
      const auto apply = [&] {
        stores.Take().ForEach([&](uint64_t begin, uint64_t end) {
          dirty.Subtract(begin, end - begin);
          std::memcpy(&gpu[begin - Page], &memory[begin - Page], end - begin);
        });
      };
      for (const auto event : order) {
        switch (event) {
        case Store: {
          const auto write = [&] { std::memset(&memory[stored], 0xaa, 4); return true; };
          if (dirty.Empty()) { // The page is open.
            (void)write();
            std::memcpy(&gpu[stored], &memory[stored], 4);
          } else if (const auto way = limit.Choose(thread, 0x1000, now, finished);
                     way == StoreLimit::Way::KeptInPlace) {
            Check(stores.Store(Page + stored, 4, write), "a store was refused");
            kept++;
          } else {
            Check(way == StoreLimit::Way::ReadFinished && finished(), "a store waits for the GPU");
            land(gpu);
            (void)write();
            std::memcpy(&gpu[stored], &memory[stored], 4);
          }
          std::memset(&expected[stored], 0xaa, 4);
          apply(); // The next packet.
          break;
        }
        case Write:
          std::memset(gpu.data(), 0xbb, 4);
          std::memset(expected.data(), 0xbb, 4);
          dirty.Add(Page, 4);
          ticks->Note(Page, 4, 1);
          break;
        case Copy: copy = gpu; break;
        case Land: land(copy); break;
        case Finish: gpu_tick = 1; break;
        }
      }
      Check(memory == expected && gpu == expected, "an order of store and GPU write lost bytes");
      orders++;
    } while (std::ranges::next_permutation(order).found);
  }
  Check(orders == 30 && kept == 9, "the order test did not see every order");
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
// Guest threads read and write pages the GPU keeps writing, through real faults and the emulated
// stores. The GPU's side follows BufferCache: `gpu` is the cached buffer, and downloads land some
// packets after their copy.
class StoreModel {
public:
  static constexpr uint64_t Pages = 6;
  static constexpr uint64_t PageBytes = Libs::Graphics::TRACKER_PAGE_SIZE;
  static constexpr uint64_t Size = Pages * PageBytes;
  static constexpr uint32_t Words = Size / 4;
  static constexpr uint32_t Guests = 4;

  static inline StoreModel *current = nullptr;

  StoreModel() {
    const auto mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0,
                                            0x10000, nullptr);
    backing = static_cast<uint8_t *>(MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, 0));
    for (uint64_t at = 0x210000000; guest == nullptr && at < 0x800000000; at += 0x10000000) {
      guest = static_cast<uint8_t *>(MapViewOfFileEx(mapping, FILE_MAP_ALL_ACCESS, 0, 0, 0,
                                                     reinterpret_cast<void *>(at)));
    }
    CloseHandle(mapping);
    Check(backing != nullptr && guest != nullptr, "map the guest view and its backing");
    base = reinterpret_cast<uint64_t>(guest);
    current = this;
    Check(Common::HostException::InstallHandler(HandleFault), "install the store test handler");
  }

  void Run() {
    queued.Add(base, Size); // As for a new buffer: its pages start open.
    std::jthread gpu_thread([this](std::stop_token stop) { Gpu(stop); });
    // Closes written pages at any moment, as the read-ahead helper does at a submission.
    std::jthread closing_thread([this](std::stop_token stop) {
      while (!stop.stop_requested()) {
        TakeRanges(faulted).ForEach([&](uint64_t begin, uint64_t end) {
          tracker.CloseCpuModified(begin, end - begin);
          closed++;
        });
        std::this_thread::yield();
      }
    });
    std::vector<std::jthread> guests;
    for (uint32_t thread = 0; thread < Guests; ++thread) {
      guests.emplace_back([this, thread] { Guest(thread); });
    }
    guests.clear();
    closing_thread.request_stop();
    closing_thread.join();
    gpu_thread.request_stop();
    gpu_thread.join();
    Check(std::memcmp(gpu.data(), backing, Size) == 0, "the GPU copy and guest memory differ");
    std::printf("MemoryTrackerTests: %u stores in place, %u pages published, %u opened, %u ranges closed ahead, "
                "%u own stores, %u stores kept in place, %u read back when finished\n",
                emulated.load(), published.load(), opened.load(), closed.load(), own_stores, kept.load(),
                read_finished.load());
    Check(own_stores > 0 && closed > 0, "the store test closed nothing or stored nothing of its own");
    Check(Covered(), "the store test did not reach every path");
    tracker.MarkRegionAsCpuModified(base, Size);
    UnmapViewOfFile(guest);
    UnmapViewOfFile(backing);
  }

private:
  [[nodiscard]] bool Covered() const {
    return emulated > 100 && published > 100 && opened > 10 && kept > 100 && read_finished > 10;
  }

  struct Packet {
    uint32_t word;
    uint32_t value;
  };
  struct Download {
    uint64_t first = 0;
    std::vector<uint8_t> bytes;
    RangeSet pages, rewritten;
  };

  // One word in four belongs to the GPU, the others to one guest thread each.
  static bool GpuWord(uint32_t word) { return word % 16 < 4; }
  static uint32_t GuestWord(uint32_t thread, uint32_t index) {
    return index % (Words / 16) * 16 + 4 + thread * 3 + index / (Words / 16) % 3;
  }

  static bool WriteStore(uint64_t address, const void *data, uint64_t size) noexcept {
    auto &model = *current;
    return model.stores.Store(address, size, [&] {
      if (address < model.base || address + size > model.base + Size) {
        return false;
      }
      std::memcpy(model.backing + (address - model.base), data, size);
      model.emulated++;
      return true;
    });
  }

  static bool HandleFault(const Common::HostException::ExceptionInfo &info) {
    using Access = Common::HostException::AccessViolationType;
    auto &model = *current;
    const auto address = info.access_violation_vaddr;
    if (info.type != Common::HostException::ExceptionType::AccessViolation ||
        address < model.base || address >= model.base + Size) {
      return false;
    }
    if (info.access_violation_type != Access::Write) {
      model.OnGpu([&] { model.PublishNow(address); });
      return true;
    }
    thread_local uint32_t faults = 0;
    // Now and then the page is opened by waiting, as for a store that cannot be emulated.
    if (++faults % 16 != 0 && model.tracker.IsRegionGpuModified(address, 1) &&
        model.InPlace(info.exception_address, address) &&
        Loader::X64InstructionEmulator::TryEmulateStore(info.native_context, address, WriteStore)) {
      return true;
    }
    const auto queue = [&](bool watched) {
      std::lock_guard lock(model.queue_mutex);
      model.queued.Add(address & ~(PageBytes - 1), PageBytes);
      if (watched) {
        model.faulted.Add(address & ~(PageBytes - 1), PageBytes);
      }
    };
    model.tracker.InvalidateRegion(
        address, 1,
        [&] {
          model.OnGpu([&] {
            model.PublishNow(address);
            model.tracker.MarkRegionAsCpuModified(address, 1);
            queue(true);
            model.opened++;
          });
        },
        queue);
    return true;
  }

  bool InPlace(uint64_t pc, uint64_t address) {
    using Way = Libs::Graphics::StoreLimit::Way;
    thread_local Libs::Graphics::StoreLimit::Thread thread;
    const auto way = limit.Choose(thread, pc, Libs::Graphics::StoreLimit::Clock::now(),
                                  [&] { return ticks.Latest(address) <= finished_tick; });
    kept += way == Way::KeptInPlace;
    read_finished += way == Way::ReadFinished;
    return way == Way::InPlace || way == Way::KeptInPlace;
  }

  void OnGpu(const std::function<void()> &work) {
    std::binary_semaphore done{0};
    {
      std::lock_guard lock(mutex);
      commands.push_back([&] {
        work();
        done.release();
      });
    }
    done.acquire();
  }

  void Guest(uint32_t thread) {
    auto *words = reinterpret_cast<volatile uint32_t *>(guest);
    std::mt19937 random(thread + 1);
    std::vector<uint32_t> own(Words / 16 * 3), seen(Words);
    // A busy host can starve the GPU's thread, so go on until every path ran.
    for (uint32_t count = 1; count <= 20000 || (!Covered() && count <= 20000000); ++count) {
      const auto index = random() % own.size();
      const auto word = GuestWord(thread, static_cast<uint32_t>(index));
      words[word] = count;
      own[index] = count;
      if (count % 8 == 0) {
        // The packet comes after the store, so the GPU must see it.
        std::lock_guard lock(mutex);
        packets.push_back({word, count});
      }
      if (count % 32 == 0) {
        const auto other = random() % own.size();
        Check(words[GuestWord(thread, static_cast<uint32_t>(other))] == own[other],
              "a guest thread lost its own store");
        const auto gpu_word = random() % (Words / 16) * 16 + random() % 4;
        const auto value = words[gpu_word];
        Check(value >= seen[gpu_word], "GPU-written bytes went back");
        seen[gpu_word] = value;
      }
    }
  }

  void ApplyStores() {
    stores.Take().ForEach([&](uint64_t begin, uint64_t end) {
      dirty.Subtract(begin, end - begin);
      for (auto page = begin & ~(PageBytes - 1); page < end; page += PageBytes) {
        if (!dirty.Intersects(page, PageBytes)) {
          tracker.UnmarkRegionAsGpuModified(page, PageBytes);
        }
      }
      std::memcpy(gpu.data() + (begin - base), backing + (begin - base), end - begin);
    });
  }

  void Upload(uint64_t address, uint64_t size, bool written) {
    std::vector<std::pair<uint64_t, uint64_t>> copies;
    tracker.ForEachUploadRange(
        address, size, written,
        [&](uint64_t begin, uint64_t bytes) noexcept { copies.emplace_back(begin - base, bytes); },
        [&]() noexcept {
          for (const auto &[offset, bytes] : copies) {
            std::memcpy(gpu.data() + offset, backing + offset, bytes);
          }
        });
  }

  RangeSet TakeRanges(RangeSet &ranges) {
    std::lock_guard lock(queue_mutex);
    return std::exchange(ranges, {});
  }

  void PublishRange(uint64_t begin, uint64_t end, const uint8_t *data) {
    stores.Publish(begin, end - begin, [&](uint64_t first, uint64_t last) {
      std::memcpy(backing + (first - base), data + (first - begin), last - first);
    });
  }

  void PublishNow(uint64_t address) {
    const auto page = address & ~(PageBytes - 1);
    if (!tracker.IsRegionGpuModified(page, PageBytes)) {
      return;
    }
    dirty.ForEachInRange(page, PageBytes, [&](uint64_t begin, uint64_t end) {
      PublishRange(begin, end, gpu.data() + (begin - base));
    });
    dirty.Subtract(page, PageBytes);
    tracker.UnmarkRegionAsGpuModified(page, PageBytes);
    published++;
  }

  void FinishDownload() {
    download.pages.ForEach([&](uint64_t first, uint64_t last) {
      for (auto page = first; page < last; page += PageBytes) {
        if (download.rewritten.Intersects(page, PageBytes)) {
          continue;
        }
        dirty.ForEachInRange(page, PageBytes, [&](uint64_t begin, uint64_t end) {
          PublishRange(begin, end, download.bytes.data() + (begin - base));
        });
        dirty.Subtract(page, PageBytes);
        tracker.UnmarkRegionAsGpuModified(page, PageBytes);
        published++;
      }
    });
    download = {};
  }

  void Gpu(std::stop_token stop) {
    std::mt19937 random(99);
    for (uint32_t packet = 1;; ++packet) {
      std::function<void()> command;
      Packet submitted{};
      bool idle = false;
      {
        std::lock_guard lock(mutex);
        if (!commands.empty()) {
          command = std::move(commands.front());
          commands.pop_front();
        } else if (!packets.empty()) {
          submitted = packets.front();
          packets.pop_front();
        } else {
          idle = true;
        }
      }
      if (command) {
        command();
        continue;
      }
      if (idle && stop.stop_requested()) {
        break;
      }
      ApplyStores();
      if (submitted.value != 0) {
        const auto offset = submitted.word * 4ull;
        // A bound buffer uploads its own range; shaders that read by address get the queued ones.
        if (packet % 2 == 0) {
          Upload(base + offset, 4, false);
        } else {
          TakeRanges(queued).ForEach([&](uint64_t begin, uint64_t end) { Upload(begin, end - begin, false); });
          for (const auto &[word, stored] : own) {
            uint32_t value = 0;
            std::memcpy(&value, gpu.data() + word * 4ull, 4);
            Check(value >= stored, "the GPU missed a store of its own thread");
          }
          own.clear();
        }
        uint32_t value = 0;
        std::memcpy(&value, gpu.data() + offset, 4);
        Check(value >= submitted.value, "the GPU missed a store made before its packet");
      }
      // Its thread stores to one of its words past the protection, if no download can follow.
      if (const auto word = static_cast<uint32_t>(random() % (Words / 16) * 16 + random() % 4);
          !tracker.IsRegionGpuModified(base + word * 4ull, 4)) {
        std::memcpy(backing + word * 4ull, &packet, 4);
        tracker.MarkRegionAsStored(base + word * 4ull, 4);
        std::lock_guard lock(queue_mutex);
        queued.Add((base + word * 4ull) & ~(PageBytes - 1), PageBytes);
        own.emplace_back(word, packet);
        own_stores++;
      }
      // The GPU writes four words among the guests' ones.
      const auto group = random() % (Words / 16) * 64ull;
      Upload(base + group, 16, true);
      const std::array<uint32_t, 4> values{packet, packet, packet, packet};
      std::memcpy(gpu.data() + group, values.data(), 16);
      dirty.Add(base + group, 16);
      download.rewritten.Add(base + group, 16);
      ticks.Note(base + group, 16, packet);
      if (packet % 32 == 0) {
        finished_tick = packet; // The GPU is behind most of the time.
      }
      if (packet % 64 == 0) {
        download = {.bytes = gpu};
        tracker.ForEachDownloadRange<false>(base, Size, [&](uint64_t begin, uint64_t bytes) noexcept {
          download.pages.Add(begin, bytes);
        });
      } else if (packet % 64 == 8) {
        FinishDownload();
      }
    }
    ApplyStores();
    for (uint64_t page = 0; page < Pages; ++page) {
      PublishNow(base + page * PageBytes);
    }
    Upload(base, Size, false);
  }

  uint8_t *guest = nullptr;
  uint8_t *backing = nullptr;
  uint64_t base = 0;
  std::vector<uint8_t> gpu = std::vector<uint8_t>(Size);
  PageManager page_manager;
  MemoryTracker tracker{page_manager};
  Libs::Graphics::HostStores stores;
  RangeSet dirty;
  Download download;
  std::mutex queue_mutex;
  RangeSet queued, faulted;
  std::vector<std::pair<uint32_t, uint32_t>> own; // Stores of the GPU's thread, not yet uploaded.
  uint32_t own_stores = 0;
  std::atomic<uint32_t> closed{0};
  std::mutex mutex;
  std::deque<std::function<void()>> commands;
  std::deque<Packet> packets;
  std::atomic<uint32_t> emulated{0};
  std::atomic<uint32_t> published{0};
  std::atomic<uint32_t> opened{0};
  std::atomic<uint32_t> kept{0};
  std::atomic<uint32_t> read_finished{0};
  std::atomic<uint64_t> finished_tick{0};
  Libs::Graphics::GpuWriteTicks ticks;
  Libs::Graphics::StoreLimit limit{4};
};
#endif

} // namespace

namespace Libs::LibKernel::Memory {

bool ProtectGuestHostMemory(uint64_t vaddr, uint64_t size,
                            Common::VirtualMemory::Mode mode) {
  return ProtectAddressSpace(vaddr, size, mode);
}

} // namespace Libs::LibKernel::Memory

void TestGpuRanges() {
  using Libs::Graphics::GpuRanges;
  using Libs::Graphics::TRACKER_PAGE_SIZE;
  constexpr uint64_t base = 0x100000;
  GpuRanges ranges;
  ranges.Add(base + 0x100, 16);
  bool read_called = false;
  // Clean bytes beside GPU-written bytes on the same closed page succeed.
  Check(ranges.Load(base + 0x200, 8, [](uint64_t) { return true; },
                    [&] { read_called = true; return true; }) && read_called,
        "GpuRanges: clean load beside GPU bytes failed");
  // Overlapping bytes are rejected.
  read_called = false;
  Check(!ranges.Load(base + 0x108, 8, [](uint64_t) { return true; },
                     [&] { read_called = true; return true; }) && !read_called,
        "GpuRanges: overlapping load was accepted");
  // Rule 2: a closed page with NO tracked range is rejected (download in progress).
  read_called = false;
  Check(!ranges.Load(base + TRACKER_PAGE_SIZE + 0x20, 4, [](uint64_t) { return true; },
                     [&] { read_called = true; return true; }) && !read_called,
        "GpuRanges: Rule 2 failed to reject closed page with no range");
  // Invalid address-space crossing is rejected without crashing.
  read_called = false;
  Check(!ranges.Load(UINT64_MAX - 2, 8, [](uint64_t) { return false; },
                     [&] { read_called = true; return true; }) && !read_called,
        "GpuRanges: overflow range was accepted");
  // Concurrent GPU Add/Subtract vs guest Load must never allow an overlapping or Rule-2-violating
  // load. Remove base+0x100 first so no unrelated range keeps the page non-empty during Rule 2.
  ranges.Subtract(base + 0x100, 16);
  std::atomic<bool> stop{false};
  std::atomic<bool> saw_bad{false};
  std::atomic<bool> page_closed{true};
  std::thread gpu([&] {
    for (uint32_t i = 0; i < 100000; ++i) {
      ranges.Add(base + 0x400, 32);
      ranges.Subtract(base + 0x400, 32);
    }
    stop.store(true, std::memory_order_release);
  });
  while (!stop.load(std::memory_order_acquire)) {
    const bool ok = ranges.Load(
        base + 0x400, 8, [&](uint64_t) { return page_closed.load(std::memory_order_relaxed); },
        [&] {
          // If page is closed and no range overlaps, Rule 2 should have rejected it.
          saw_bad.store(true, std::memory_order_relaxed);
          return true;
        });
    (void)ok;
  }
  gpu.join();
  Check(!saw_bad.load(), "GpuRanges: concurrent load violated Rule 2");
  std::puts("[host]    GpuRanges                                        ok");
}

int main(int argc, char **argv) {
  if (argc == 3 && std::strcmp(argv[1], "--death") == 0) {
    RunDeathCase(argv[2]);
  }
  if (argc == 2 && std::strcmp(argv[1], "--benchmark-clean-upload") == 0) {
    BenchmarkCleanUploads();
    return 0;
  }
  TestGuestRange();
  TestRangeSet();
  TestGpuRanges();
  TestRangeSetModel();
  TestQueriesDoNotRequireMappedOwnership();
  TestConcurrentRegionPublication();
  TestCpuDirtyUpload();
  TestCleanUploadPreservesOwnership();
  TestRangeInvalidation();
  TestDirtyPagesAreNotedBeforeTheyOpen();
  TestGpuReacquisitionAfterInvalidation();
  TestGpuDirtyBits();
  TestRepeatedGpuWrites();
  TestExactDirtyIntervalsSharingTrackerPage();
  TestGpuDownloadProtectionMirrors();
  TestCrossRegionUpload();
  TestConcurrentColdUploads();
  TestUploadDoesNotSerializeDisjointRegion();
  TestQueriesSkipRegionLock();
  TestDownloadDoesNotSerializeDisjointRegion();
  TestGpuUnmarkUsesRegionMask();
  TestFullRegionGpuUnmarkBatching();
  TestClosedDirtyPages();
  TestHostStores();
  TestRepeatedFaults();
  TestStoresPastPages();
  TestStorePastIsOneStep();
  TestStorePastEx();
  TestStorePastExMissingAndOpen();
  TestStorePastExTwoWriterRace();
  TestGpuWriteTicks();
  TestStoreLimit();
  TestStoreOrders();
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
  for (uint32_t round = 0; round < 4; ++round) {
    std::make_unique<StoreModel>()->Run();
  }
#endif
  TestFatalPaths();
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
  TestFaultOnProtectedStack();
#endif
  std::puts("MemoryTrackerTests: all cases passed");
  return 0;
}
