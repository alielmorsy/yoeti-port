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

// Direct dispatches that follow each other are noted like draws (DrawRuns), and other threads find
// their shaders and tables. KYTY_DISPATCH_RUNS=0 turns that off, 2 finds them again on the GPU thread
// and counts the results that differ.
inline const int g_dispatch_runs = [] {
	const char* value = std::getenv("KYTY_DISPATCH_RUNS");
	return value == nullptr ? 1 : std::atoi(value);
}();

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_DISPATCHFAST_H_
