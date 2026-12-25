#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_DISPATCHFAST_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_DISPATCHFAST_H_

#include <cstdlib>

namespace Libs::Graphics {

// The short ways of dispatches. KYTY_DISPATCH_FAST=0 at start takes the long ones instead.
inline const bool g_dispatch_fast = [] {
	const char* value = std::getenv("KYTY_DISPATCH_FAST");
	return value == nullptr || value[0] != '0';
}();

// Indirect dispatches whose arguments are GPU-written thread counts get their group counts on the
// GPU. KYTY_GPU_THREAD_COUNTS=0 at start waits for the arguments and divides them on the CPU.
inline const bool g_gpu_thread_counts = [] {
	const char* value = std::getenv("KYTY_GPU_THREAD_COUNTS");
	return value == nullptr || value[0] != '0';
}();

// Reads of descriptor tables on the GPU thread look for GPU-written bytes only where a page traps
// reads. KYTY_PLAIN_TABLE_READS=0 always looks, 2 looks as well and counts the bytes missed.
inline const int g_plain_table_reads = [] {
	const char* value = std::getenv("KYTY_PLAIN_TABLE_READS");
	return value == nullptr ? 1 : std::atoi(value);
}();

// Tables that keep the last lookups of textures and compute programs hold all of a frame.
// KYTY_LOOKUP_TABLES=0 gives them the size of before. The results are the same.
inline const bool g_lookup_tables = [] {
	const char* value = std::getenv("KYTY_LOOKUP_TABLES");
	return value == nullptr || value[0] != '0';
}();

// The image table of a new frame takes over the copy of an older one, also if their sizes differ a
// little, with KYTY_HEAP_MOVES=1; 2 also compares every slot of a copy that moved with its table and
// counts those that are wrong. Off until a game run with 2 has shown none. Not constant for the tests.
inline int g_heap_moves = [] {
	const char* value = std::getenv("KYTY_HEAP_MOVES");
	return value == nullptr ? 0 : std::atoi(value);
}();

// Direct dispatches that follow each other are noted like draws (DrawRuns), and other threads find
// their shaders and tables. KYTY_DISPATCH_RUNS=0 turns that off, 2 finds them again on the GPU thread
// and counts the results that differ. Not constant for the tests, nor is the next one.
inline int g_dispatch_runs = [] {
	const char* value = std::getenv("KYTY_DISPATCH_RUNS");
	return value == nullptr ? 1 : std::atoi(value);
}();

// The draw threads read the tables of a stage themselves if the read-ahead helper has not.
// KYTY_WORKER_READS=0 leaves those stages to the GPU thread, 2 lets the GPU thread find the programs
// of every prepared draw again and counts the results that differ (for dispatches:
// KYTY_DISPATCH_RUNS=2).
inline int g_worker_reads = [] {
	const char* value = std::getenv("KYTY_WORKER_READS");
	return value == nullptr ? 1 : std::atoi(value);
}();

// Before a draw or dispatch that reads by address, the GPU thread closes and uploads the pages the
// guest wrote. A draw thread that prepares the first such one of a run closes them ahead.
// KYTY_CLOSE_FOR_READERS=0 leaves all of it to the GPU thread.
inline const bool g_close_for_readers = [] {
	const char* value = std::getenv("KYTY_CLOSE_FOR_READERS");
	return value == nullptr || value[0] != '0';
}();

// Uploads and copies of shader words put one full barrier before themselves that also orders the pending
// dispatches. KYTY_ONE_BARRIER=0 records the dispatches' own barrier first, and another before the next
// dispatch that writes. There is nothing to compare: the one barrier waits for all that the others do.
inline const bool g_one_barrier = [] {
	const char* value = std::getenv("KYTY_ONE_BARRIER");
	return value == nullptr || value[0] != '0';
}();

// With KYTY_KEEP_BDA_WINDOW=1, dispatches that read by address look for uploads once per draw window, also if
// copies or draws come in between, unless a buffer was made or freed since. Off by default, which looks again
// after every other command: suspected of leaving old data in the picture. 2 looks again too and counts how
// often pages waited that would have been left to the next window.
inline const int g_keep_bda_window = [] {
	const char* value = std::getenv("KYTY_KEEP_BDA_WINDOW");
	return value == nullptr ? 0 : std::atoi(value);
}();

// The group counts made on the GPU of thread counts (above) go to two places in turn, so making them only
// waits for dispatches that write the thread counts. KYTY_THREAD_COUNT_SLOTS=0 uses one place and waits for
// all dispatches before and after.
inline const bool g_thread_count_slots = [] {
	const char* value = std::getenv("KYTY_THREAD_COUNT_SLOTS");
	return value == nullptr || value[0] != '0';
}();

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_DISPATCHFAST_H_
