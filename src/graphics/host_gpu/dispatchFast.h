#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_DISPATCHFAST_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_DISPATCHFAST_H_

#include <cstdint>
#include <cstdlib>
#include <vector>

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
// little, with KYTY_HEAP_MOVES=1; 2 also compares every slot of a copy that moved or changed with its
// table and counts those that are wrong. Off until a game run with 2 has shown none. Not constant for
// the tests.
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

// The draw threads also look up the images, samplers and buffers of the draws and dispatches they prepare
// (RenderExecutor::LookUpAhead). KYTY_LOOK_AHEAD=0 leaves that to the GPU thread, 2 lets it look all of
// them up again and counts the ones that differ. Not constant for the tests.
inline int g_look_ahead = [] {
	const char* value = std::getenv("KYTY_LOOK_AHEAD");
	return value == nullptr ? 1 : std::atoi(value);
}();

// Uploads go into a small command buffer ahead of the one being recorded, where they part no dispatches and
// end no render pass, as long as the guest got no signal since that one began: it could not know that
// anything in it is done, so it stored nothing that must stay unseen there. Bytes that a command in it
// writes are uploaded in place as before. KYTY_FRONT_COPIES=0 uploads everything in place, 2 also counts
// ranges of up to 16 KB that a draw or dispatch in it had bound and whose bytes changed. That none did proves
// little: it leaves out larger ranges, reads by address and pages with GPU-written bytes, and it does not
// look at the shader words. Not constant for the tests.
inline int g_front_copies = [] {
	const char* value = std::getenv("KYTY_FRONT_COPIES");
	return value == nullptr ? 1 : std::atoi(value);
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

// Additional unconditional full-image compute writers (0x79fc81df74070d1b) skip detile + upload
// when covering the entire single-mip single-sample image. KYTY_FULL_WRITERS=0 leaves only the
// original g_full_writer; 2 keeps uploads and logs unexpected shapes. Not constant for tests.
inline int g_full_writers = [] {
	const char* value = std::getenv("KYTY_FULL_WRITERS");
	return value == nullptr ? 1 : std::atoi(value);
}();

// Decode signed-normalized color formats for buffer-clear image clears (e.g. R16G16Snorm targets
// cleared by 444dcb1ad39517da). Default off; KYTY_SNORM_IMAGE_CLEARS=1 enables this (dword fills
// only, never DCC/CMASK register clears).
inline const bool g_snorm_image_clears = [] {
	const char* value = std::getenv("KYTY_SNORM_IMAGE_CLEARS");
	return value != nullptr && value[0] != '0';
}();

// An image whose memory a dispatch of the clear shader just filled is cleared at its next use instead
// of being detiled and loaded whole. KYTY_IMAGE_FILLS: 0 and unset load it, 1 clears, 2 also compares
// the memory with the fill and counts what differs. Off, as the UI of Ghost of Yotei flickers with it.
// Not constant for the tests.
inline int g_image_fills = [] {
	const char* value = std::getenv("KYTY_IMAGE_FILLS");
	return value == nullptr ? 0 : std::atoi(value);
}();

// Skip the pre-copy SyncAll barrier in CopyWordsToStream when the command buffer is already synced
// and no pending compute dispatch writes any of the source words. KYTY_SKIP_WORD_SYNC=0 restores
// the unconditional barrier. Not constant for the tests.
inline bool g_skip_word_sync = [] {
	const char* value = std::getenv("KYTY_SKIP_WORD_SYNC");
	return value == nullptr || value[0] != '0';
}();

// The GPU thread fetches what the next draw or dispatch of a run will look up while it records the one before,
// and copies of a kept texture binding only what binding it reads. KYTY_FETCH_AHEAD=0 does neither. Fetching
// changes nothing but the time, so there is nothing to compare.
inline const bool g_fetch_ahead = [] {
	const char* value = std::getenv("KYTY_FETCH_AHEAD");
	return value == nullptr || value[0] != '0';
}();

// Defer BufferFlush across guest queue switches (WAIT_REG_MEM / yield) when not awaiting a
// readback or interrupt, so ready queues share one submit. Default off;
// KYTY_COALESCE_QUEUE_SWITCH=1 enables this. Not constant for the tests.
inline bool g_coalesce_queue_switch = [] {
	const char* value = std::getenv("KYTY_COALESCE_QUEUE_SWITCH");
	return value != nullptr && value[0] != '0';
}();

// Submit recorded work from inside a render pass once the card has run dry. KYTY_SUBMIT_IN_PASS: 0 and
// unset never, 1 always, 3 for 10 s in turn, with a comparison in PERF_DIAG. Not constant for the tests.
inline int g_submit_in_pass = [] {
	const char* value = std::getenv("KYTY_SUBMIT_IN_PASS");
	return value == nullptr ? 0 : std::atoi(value);
}();

// Dispatches of the shaders below that the guest sends to its async compute queues run on a compute queue
// of the card, beside graphics work, with KYTY_ASYNC_COMPUTE=1. 0 and unset leave everything on the
// graphics queue. Read when the device is created. Neither is constant for the tests.
inline int g_async_compute = [] {
	const char* value = std::getenv("KYTY_ASYNC_COMPUTE");
	return value == nullptr ? 0 : std::atoi(value);
}();

// The cloth of Ghost of Yotei: a list of its own per frame, of about 7 ms on one of the card's 48 cores.
inline std::vector<uint64_t> g_async_compute_shaders {0x1e2d63c83d26e17cull, 0x41e54626019036bdull,
                                                      0x45901a54018384eaull, 0x666c48a90778606cull};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_DISPATCHFAST_H_
