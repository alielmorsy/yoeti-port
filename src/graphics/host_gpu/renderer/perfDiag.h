#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PERFDIAG_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PERFDIAG_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace Libs::Graphics::PerfDiag {

enum class WaitReason : uint8_t {
	Unknown = 0,
	PriorityThread,
	Finish,
	ReadbackSrt,
	ReadbackImageHeap,
	ReadbackLdsIndirect,
	ReadbackGuestFault,
	ReadbackGuestWrite,
	ReadbackMetadata,
	ReadbackOther,
	BufferGc,
	FaultManager,
	StreamWrap,
	WriteBackWait,
	ReadGuestMemory,
	SrtWalkerFault,
	GuestOffGpuThread,
	GuestCopyOffGpuThread,
	CommandProcessorRead,
	HotPageCopy,
	Count
};

inline constexpr const char* WaitReasonName(WaitReason r) noexcept {
	switch (r) {
		case WaitReason::Unknown: return "Unknown";
		case WaitReason::PriorityThread: return "PriorityThread";
		case WaitReason::Finish: return "Finish";
		case WaitReason::ReadbackSrt: return "ReadbackSrt";
		case WaitReason::ReadbackImageHeap: return "ReadbackImageHeap";
		case WaitReason::ReadbackLdsIndirect: return "ReadbackLdsIndirect";
		case WaitReason::ReadbackGuestFault: return "ReadbackGuestFault";
		case WaitReason::ReadbackGuestWrite: return "ReadbackGuestWrite";
		case WaitReason::ReadbackMetadata: return "ReadbackMetadata";
		case WaitReason::ReadbackOther: return "ReadbackOther";
		case WaitReason::BufferGc: return "BufferGc";
		case WaitReason::FaultManager: return "FaultManager";
		case WaitReason::StreamWrap: return "StreamWrap";
		case WaitReason::WriteBackWait: return "WriteBackWait";
		case WaitReason::ReadGuestMemory: return "ReadGuestMemory";
		case WaitReason::SrtWalkerFault: return "SrtWalkerFault";
		case WaitReason::GuestOffGpuThread: return "GuestOffGpuThread";
		case WaitReason::GuestCopyOffGpuThread: return "GuestCopyOffGpu";
		case WaitReason::CommandProcessorRead: return "CommandProcRead";
		case WaitReason::HotPageCopy: return "HotPageCopy";
		case WaitReason::Count: break;
	}
	return "?";
}

inline constexpr size_t kReasonCount = static_cast<size_t>(WaitReason::Count);

// How a buffer readback reached its bytes.
enum class ReadbackPath : uint8_t {
	TransferReady,   // The writes had finished: a copy-queue copy only.
	TransferPending, // The GPU thread waited for the submission that wrote them.
	Deferred,        // Another thread waited for that submission and its copy.
	GuestTransfer,   // Another thread waited for the copy of finished writes.
	Drain,           // Written by commands still being recorded: submit and wait for all of it.
	Count
};

inline constexpr size_t kPathCount = static_cast<size_t>(ReadbackPath::Count);

// Why the dispatches recorded so far got a barrier.
enum class ComputeBarrier : uint8_t {
	Access,  // The next dispatch's descriptors conflict with theirs.
	Address, // One side writes, the other reads guest memory by address.
	Gds,     // Both use GDS.
	Writer,  // The next one writes and needs the barrier from all stages first.
	Alone,   // One of the two never overlaps, see DescribeAccess.
	Upload,  // Bytes the CPU wrote are copied.
	Command, // A draw or another command follows.
	Submit,  // The command buffer ends.
	Count
};

inline constexpr std::array<const char*, static_cast<size_t>(ComputeBarrier::Count)>
    kComputeBarrierNames {"access", "address", "gds",     "writer",
                          "alone",  "upload",  "command", "submit"};

// Why the graphics queue waited for the compute queue (KYTY_ASYNC_COMPUTE).
enum class AsyncWait : uint8_t {
	Table, // A buffer enters or leaves the page table, or takes over another's bytes.
	Queue, // The same guest queue goes on with other GPU work.
	Copy,  // A copy back on the graphics queue.
	Count
};

// What the GPU thread does when it does not record.
enum class GpuThreadTime : uint8_t {
	NoList,
	Stopped, // All lists.
	Wait,    // Inside a packet, for the card or its callbacks.
	Request, // For other threads.
	Count
};

struct Stats {
	std::array<std::atomic<uint64_t>, static_cast<size_t>(AsyncWait::Count)> async_waits {};
	std::atomic<uint64_t>                           async_submits {0};
	std::atomic<uint64_t>                           async_dispatches {0};
	std::atomic<uint64_t>                           async_signals {0}; // Held back until the work is done.
	std::atomic<uint64_t>                           async_signal_ns {0};
	std::array<std::atomic<uint64_t>, kPathCount>   readback_paths {};
	std::array<std::atomic<uint64_t>, kReasonCount> wait_count {};
	std::array<std::atomic<uint64_t>, kReasonCount> wait_ns {};
	std::array<std::atomic<uint64_t>, kReasonCount> dl_count {};
	std::array<std::atomic<uint64_t>, kReasonCount> dl_bytes {};
	std::atomic<uint64_t>                           ordered_append_dispatches {0};
	// Ray tracing dispatches whose readback arrived: all instances traced, some left to the walk,
	// all walked; the instances left and why instances had no structure.
	std::atomic<uint64_t> rays_traced {0}, rays_partly {0}, rays_walked {0}, rays_left {0};
	std::atomic<uint64_t> rays_new {0}, rays_changed {0}, rays_other {0};
	std::atomic<uint64_t> rays_held {0}, rays_held_wrong {0}; // KYTY_RT_EARLY=2.
	std::atomic<uint64_t>                           ordered_append_groups {0};
	// Write faults on pages with GPU-written bytes, by what became of them.
	std::atomic<uint64_t>                           host_store_faults {0};
	std::atomic<uint64_t>                           host_stores {0};       // Stored in place.
	std::atomic<uint64_t>                           stores_past {0};       // See RepeatedFaults.
	std::atomic<uint64_t>                           loops_opened {0};      // See PrepareLoopStore.
	std::atomic<uint64_t>                           loops_in_place {0};
	std::atomic<uint64_t>                           waits_released {0};    // See FindsReadyCompute.
	// Never reset: the GPU thread's time without recording, and what SubmitTrial compares.
	std::array<std::atomic<uint64_t>, static_cast<size_t>(GpuThreadTime::Count)> gpu_thread_ns {};
	std::atomic<uint64_t>                           bda_sync_ns {0}, write_faults {0};
	// Sleeps of the GPU thread while every list waits for a label.
	std::atomic<uint64_t>                           label_sleeps {0}, label_sleep_ns {0};
	std::atomic<uint64_t>                           labels_seen {0}; // By watching instead.
	// Stores over the limit: read back without a wait, waited for the GPU, still made in place.
	std::atomic<uint64_t>                           host_store_finished {0};
	std::atomic<uint64_t>                           host_store_waits {0};
	std::atomic<uint64_t>                           host_store_kept {0};
	std::atomic<uint64_t>                           host_store_copies {0}; // Into cached buffers.
	std::atomic<uint64_t>                           host_store_reads {0};  // Later reads that wait.
	std::atomic<uint64_t>                           cpu_only_loads {0};    // See CpuOnlyLoads.
	// By place, never reset: loads compared before and after the wait, and those that differed.
	std::array<std::atomic<uint64_t>, 3>            cpu_only_checks {}, cpu_only_wrong {};
	// Clean-byte read faults on pages with GPU-written bytes.
	std::atomic<uint64_t>                           host_load_faults {0};
	std::atomic<uint64_t>                           host_loads {0};
	std::atomic<uint64_t>                           host_load_bulk {0};
	std::atomic<uint64_t>                           host_load_checks {0};
	std::atomic<uint64_t>                           host_load_wrong {0};
	// Host-mediated direct writes through the backing alias (KYTY_FAST_WRITES).
	std::atomic<uint64_t>                           fast_writes_libc_calls {0};
	std::atomic<uint64_t>                           fast_writes_libc_bytes {0};
	std::atomic<uint64_t>                           fast_writes_agc_calls {0};
	std::atomic<uint64_t>                           fast_writes_agc_bytes {0};
	std::atomic<uint64_t>                           fast_writes_ro {0};
	std::atomic<uint64_t>                           fast_writes_gpu {0};
	std::atomic<uint64_t>                           fast_writes_opened {0};
	std::atomic<uint64_t>                           fast_writes_invalidated {0};
	std::atomic<uint64_t>                           fast_writes_fallback {0};
	std::atomic<uint64_t>                           fast_writes_checked {0};
	std::atomic<uint64_t>                           fast_writes_wrong {0};
	// Bone matrices written at once, see SkinMatrixWrites. Those to open pages are left to the game.
	std::atomic<uint64_t>                           skin_writes {0};
	std::atomic<uint64_t>                           skin_bytes {0};
	std::atomic<uint64_t>                           skin_open {0};
	std::atomic<uint64_t>                           skin_fallback {0}; // The rest by plain stores.
	std::atomic<uint64_t>                           skin_refused {0};  // Overlap or too many.
	std::atomic<uint64_t>                           skin_checked {0};
	std::atomic<uint64_t>                           skin_wrong {0};
	std::atomic<uint64_t>                           texture_upload_bytes {0};
	std::atomic<uint64_t>                           gc_calls {0};
	std::atomic<uint64_t>                           idle_submits {0};
	std::atomic<uint64_t>                           pass_submits {0}; // Of these: inside a pass.
	std::atomic<uint64_t>                           readbacks_inside {0}; // Served within a packet.
	std::atomic<uint64_t>                           readbacks_joined {0}; // Shared a copy.
	std::atomic<uint64_t>                           readbacks_recorded {0}; // Of unsubmitted writes.
	std::atomic<uint64_t>                           readbacks_beside {0}; // Of other bytes' pages.
	std::atomic<uint64_t>                           hot_submits {0};
	std::atomic<uint64_t>                           gpu_srt_words {0}; // Copied on the GPU.
	std::atomic<uint64_t>                           srt_load_calls {0}; // Of ServeSrtWalkerLoad.
	std::atomic<uint64_t>                           srt_load_exceptions {0};
	std::atomic<uint64_t>                           gpu_draw_counts {0};
	std::atomic<uint64_t>                           gpu_instance_counts {0};
	std::atomic<uint64_t>                           hot_copies {0}; // Copied before a read.
	std::atomic<uint64_t>                           hot_pages {0};
	// Transfer-queue copies whose writes were finished at submission, and the others.
	std::atomic<uint64_t>                           finished_copies {0};
	std::atomic<uint64_t>                           unfinished_copies {0};
	std::atomic<uint64_t>                           requests {0}; // Of SendReadbackSync.
	std::atomic<uint64_t>                           requests_awake {0}; // Answered before the thread slept.
	std::atomic<uint64_t>                           held_up_copies {0}; // Not waited for: see IsHeldUp.
	std::atomic<uint64_t>                           transfer_thread_submits {0};
	std::atomic<uint64_t>                           transfer_thread_ns {0};
	std::atomic<uint64_t>                           transfer_wrong {0}; // Since the start.
	// What threads waited for a copy of finished writes.
	std::atomic<uint64_t>                           finished_waits {0};
	std::atomic<uint64_t>                           finished_wait_ns {0};
	std::atomic<uint64_t>                           finished_wait_peak {0}; // Since the last print.
	std::array<std::atomic<uint64_t>, kComputeBarrierNames.size()> compute_barriers {};
	std::atomic<uint64_t>                           compute_dispatches {0};
	std::atomic<uint64_t>                           compute_overlaps {0};
	std::atomic<uint64_t>                           compute_unordered {0}; // By the guest.
	std::atomic<uint64_t>                           compute_guest_overlaps {0}; // Only thanks to it.
	// Recorded while dispatches waited for a barrier; the next dispatch waits for them all the same.
	std::atomic<uint64_t>                           compute_image_barriers {0};
	// Uploads ahead of the command buffer (KYTY_FRONT_COPIES), and in place, by reason.
	std::atomic<uint64_t> uploads_first {0}, uploads_after_signal {0}, uploads_over_writes {0};
	std::atomic<uint64_t> words_first {0}; // Calls that copied shader words ahead.
	std::atomic<uint64_t> front_wrong {0}; // Since the start.
	std::atomic<uint64_t>                           compute_joint_barriers {0}; // CommandBuffer::SyncAll.
	std::atomic<uint64_t>                           compute_write_barriers {0}; // Before a writer.
	std::atomic<uint64_t>                           compute_bda_reused {0}; // Of the same window.
	std::atomic<uint64_t>                           compute_bda_kept {0}; // After another command.
	std::atomic<uint64_t>                           compute_bda_late {0}; // See KYTY_KEEP_BDA_WINDOW=2.
	std::atomic<uint64_t>                           dispatches_noted {0}; // See KYTY_DISPATCH_RUNS.
	std::atomic<uint64_t>                           dispatches_prepared {0};
	std::atomic<uint64_t>                           dispatches_wrong {0};
	// Stages whose images or buffers LookUpAhead found: used as they were, or checked one by one since
	// something had changed or was not known.
	std::atomic<uint64_t>                           ahead_images {0};
	std::atomic<uint64_t>                           ahead_images_checked {0};
	std::atomic<uint64_t>                           ahead_buffers {0};
	std::atomic<uint64_t>                           ahead_buffers_checked {0};
	std::atomic<uint64_t>                           ahead_wrong {0}; // See KYTY_LOOK_AHEAD=2.
	std::atomic<uint64_t>                           textures_kept {0}; // Found in ResolveCache's table.
	std::atomic<uint64_t>                           textures_resolved {0};
	std::atomic<uint64_t>                           textures_refused {0};
	std::atomic<uint64_t>                           image_fills_consumed {0}; // Without a dispatch.
	std::atomic<uint64_t>                           image_fills_cleared {0};  // See KYTY_IMAGE_FILLS.
	std::atomic<uint64_t>                           image_fills_dcc {0};
	std::atomic<uint64_t>                           image_fill_bytes {0};
	std::atomic<uint64_t>                           image_fills_loaded {0};
	std::atomic<uint64_t>                           image_fills_other {0};
	std::atomic<uint64_t>                           image_fills_checked {0};
	std::atomic<uint64_t>                           image_fills_wrong {0};
	std::atomic<uint64_t>                           fetched_ahead {0}; // Draws and dispatches, see FetchAhead.
	std::atomic<uint64_t>                           run_waits {0}; // For a thread that prepares one.
	std::atomic<uint64_t>                           run_wait_ns {0};
	std::atomic<uint64_t>                           run_wait_peak {0};
	std::atomic<uint64_t>                           draws_noted {0}; // See KYTY_WORKER_READS.
	std::atomic<uint64_t>                           draws_prepared {0};
	std::atomic<uint64_t>                           draws_wrong {0};
	// Draws whose own buffers replaced some of those bound already, and those whose targets did, which goes
	// unmended, see ExecutePreparedDraw.
	std::atomic<uint64_t>                           draws_rebound {0};
	std::atomic<uint64_t>                           draws_outdated {0};
	std::atomic<uint64_t>                           plain_reads {0}; // KYTY_PLAIN_TABLE_READS=2.
	std::atomic<uint64_t>                           plain_reads_wrong {0};
	std::atomic<uint64_t>                           gpu_closes {0}; // See RecordGpuClose.
	std::atomic<uint64_t>                           gpu_close_runs {0};
	std::atomic<uint64_t>                           upload_frame_peak {0};
	std::atomic<uint64_t>                           lds_peak {0};
	std::atomic<uint64_t>                           scratch_peak {0};
};

// What wrote GPU-modified buffer bytes.
enum class Writer : uint8_t { Unknown, Shader, Fill, Copy, Image, BufferMerge };

struct GpuWrite {
	uint64_t vaddr = 0;
	uint64_t size  = 0;
	uint64_t hash  = 0;
	Writer   writer = Writer::Unknown;
};

// The latest noted writes, and what the GPU thread read back. GPU thread only.
struct WriteHistory {
	struct Reads {
		uint32_t count     = 0;
		uint32_t unchanged = 0; // Guest memory already held the first dword read back.
		uint32_t repeated  = 0; // One of this reader's last four reads found the same dword.
		uint64_t vaddr     = 0;
		uint64_t size      = 0; // Of the write.
	};
	std::array<GpuWrite, 8192>                                       writes {};
	// Dispatches of a shader that reads memory by address, and the barriers after them by cause.
	struct AddressReader {
		uint32_t                                          count      = 0;
		uint32_t                                          overlapped = 0; // An earlier dispatch.
		std::array<uint32_t, kComputeBarrierNames.size()> barriers {};
	};
	std::map<uint64_t, AddressReader>                                address_readers;
	size_t                                                           next = 0;
	// By reason, writer and its shader, reading shader and its use of the value.
	std::map<std::tuple<WaitReason, Writer, uint64_t, uint64_t, uint32_t>, Reads> reads;
	std::map<uint32_t, std::pair<uint32_t, uint64_t>> cp_reads; // PM4 opcode: count, last address.
	// COND_EXEC packets whose predicate the GPU wrote.
	struct {
		uint32_t              count     = 0;
		uint32_t              no_effect = 0; // Not read: the block does nothing either way.
		uint32_t              skipped   = 0; // Read, and zero.
		std::set<std::string> blocks;        // Distinct packet lists already printed.
		uint64_t              suspended = 0; // The predicate a queue is suspended for.
		std::chrono::steady_clock::time_point start;
		std::chrono::steady_clock::duration   waited {}; // Queues suspended; others can run.
	} cond_exec;
	// Queues suspended until the host can read GPU-written words: graphics, then async compute.
	struct Suspended {
		uint32_t                            count   = 0;
		uint32_t                            starved = 0; // No other queue had work for a while.
		std::chrono::steady_clock::duration waited {}, idle {}; // Idle: with nothing else to do.
		uint32_t                            waiting  = 0; // Right now.
		bool                                starving = false;
	};
	std::array<Suspended, 2> suspended;
	// What suspended dispatches waited for: queue as above, reading shader, writer and its shader.
	struct SuspendedRead {
		uint32_t                            count      = 0;
		uint32_t                            unfinished = 0; // The GPU had not finished the write.
		std::chrono::steady_clock::duration waited {};
		uint64_t                            vaddr = 0, size = 0; // Of the latest.
		uint32_t                            uses = 0; // SrtLoadUse bits of the walker's loads.
	};
	std::map<std::tuple<bool, uint64_t, Writer, uint64_t>, SuspendedRead> suspended_reads;
	// Uploads for shaders that read by address, by the strongest thing the command stream passed
	// since the last one. After the first three the guest's stores are ordered before GPU work.
	enum BdaCause : uint8_t { Submission, Wait, Semaphore, Packet, Nothing, BdaCauseCount };
	struct BdaSyncs {
		uint32_t                            count  = 0;
		uint32_t                            filled = 0; // With pages to look at.
		std::chrono::steady_clock::duration time {};
	};
	BdaCause                            bda_cause  = Nothing;
	uint32_t                            bda_packet = 0; // The last one that ended a draw window.
	std::array<BdaSyncs, BdaCauseCount> bda_syncs {};
	std::map<uint32_t, BdaSyncs>        bda_packets; // Those of cause Packet, by opcode.
};

struct Reader {
	uint64_t shader = 0;
	uint32_t uses   = 0; // SrtLoadUse bits.
};
inline thread_local Reader   g_reader;
inline thread_local uint32_t g_cp_opcode = 0; // PM4 opcode being executed.

inline WriteHistory& GetWriteHistory() {
	static WriteHistory history;
	return history;
}

inline void NoteBdaCause(WriteHistory::BdaCause cause, uint32_t opcode = 0) {
	auto& history     = GetWriteHistory();
	history.bda_cause = std::min(history.bda_cause, cause);
	if (cause == WriteHistory::Packet) {
		history.bda_packet = opcode;
	}
}

inline Stats& GetStats() noexcept;
inline void RecordBdaSync(bool filled, std::chrono::steady_clock::duration time) {
	GetStats().bda_sync_ns.fetch_add(
	    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(time).count()),
	    std::memory_order_relaxed);
	auto&      history = GetWriteHistory();
	const auto cause   = std::exchange(history.bda_cause, WriteHistory::Nothing);
	const auto add     = [&](WriteHistory::BdaSyncs& syncs) {
		syncs.count++;
		syncs.filled += filled ? 1 : 0;
		syncs.time += time;
	};
	add(history.bda_syncs[cause]);
	if (cause == WriteHistory::Packet) {
		add(history.bda_packets[history.bda_packet]);
	}
}

inline void RecordCpRead(uint64_t vaddr) {
	auto& [count, last] = GetWriteHistory().cp_reads[g_cp_opcode];
	count++;
	last = vaddr;
}

inline thread_local Writer   g_writer      = Writer::Unknown;
inline thread_local uint64_t g_writer_hash = 0;

struct ScopedWriter {
	Writer   writer = g_writer;
	uint64_t hash   = g_writer_hash;
	explicit ScopedWriter(Writer w, uint64_t h = 0) noexcept {
		g_writer      = w;
		g_writer_hash = h;
	}
	~ScopedWriter() noexcept {
		g_writer      = writer;
		g_writer_hash = hash;
	}
};

inline void RecordGpuWrite(uint64_t vaddr, uint64_t size) noexcept {
	auto& history = GetWriteHistory();
	history.writes[history.next++ % history.writes.size()] = {vaddr, size, g_writer_hash, g_writer};
}

inline Stats& GetStats() noexcept {
	static Stats s;
	return s;
}

inline thread_local WaitReason g_current_reason = WaitReason::Unknown;

inline WaitReason CurrentWaitReason() noexcept {
	return g_current_reason;
}

struct ScopedWaitReason {
	WaitReason prev;
	explicit ScopedWaitReason(WaitReason r) noexcept: prev(g_current_reason) {
		g_current_reason = r;
	}
	~ScopedWaitReason() noexcept { g_current_reason = prev; }
};

struct ScopedWaitReasonIfUnknown {
	WaitReason prev;
	explicit ScopedWaitReasonIfUnknown(WaitReason r) noexcept: prev(g_current_reason) {
		if (g_current_reason == WaitReason::Unknown) {
			g_current_reason = r;
		}
	}
	~ScopedWaitReasonIfUnknown() noexcept { g_current_reason = prev; }
};

// Set on the GPU thread, except where the time already counts for something else.
inline thread_local bool t_counts_gpu_thread = false;

inline void AddGpuThreadTime(GpuThreadTime what, uint64_t ns) noexcept {
	if (t_counts_gpu_thread) {
		GetStats().gpu_thread_ns[static_cast<size_t>(what)].fetch_add(ns, std::memory_order_relaxed);
	}
}

// Counts its lifetime on the GPU thread, and nothing within it.
class GpuThreadScope {
public:
	explicit GpuThreadScope(GpuThreadTime what) noexcept
	    : m_what(what), m_counts(std::exchange(t_counts_gpu_thread, false)),
	      m_start(m_counts ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point {}) {}
	~GpuThreadScope() noexcept {
		t_counts_gpu_thread = m_counts;
		if (m_counts) {
			AddGpuThreadTime(m_what, static_cast<uint64_t>(
			                             std::chrono::duration_cast<std::chrono::nanoseconds>(
			                                 std::chrono::steady_clock::now() - m_start)
			                                 .count()));
		}
	}
	GpuThreadScope(const GpuThreadScope&)            = delete;
	GpuThreadScope& operator=(const GpuThreadScope&) = delete;

private:
	GpuThreadTime                         m_what;
	bool                                  m_counts;
	std::chrono::steady_clock::time_point m_start;
};

inline void RecordWait(WaitReason r, uint64_t ns) noexcept {
	AddGpuThreadTime(GpuThreadTime::Wait, ns);
	const auto idx = static_cast<size_t>(r);
	if (idx < kReasonCount) {
		auto& s = GetStats();
		s.wait_count[idx].fetch_add(1, std::memory_order_relaxed);
		s.wait_ns[idx].fetch_add(ns, std::memory_order_relaxed);
	}
}

inline void RecordDownload(WaitReason r, uint64_t bytes) noexcept {
	const auto idx = static_cast<size_t>(r);
	if (idx < kReasonCount) {
		auto& s = GetStats();
		s.dl_count[idx].fetch_add(1, std::memory_order_relaxed);
		s.dl_bytes[idx].fetch_add(bytes, std::memory_order_relaxed);
	}
}

inline void RecordReadback(ReadbackPath path) noexcept {
	GetStats().readback_paths[static_cast<size_t>(path)].fetch_add(1, std::memory_order_relaxed);
}

// Readbacks by reason and 64 KiB guest block since the last print. GPU thread only.
inline std::map<std::pair<uint64_t, WaitReason>, uint32_t>& ReadbackSites() {
	static std::map<std::pair<uint64_t, WaitReason>, uint32_t> sites;
	return sites;
}

// Ranges stored in place by 64 KiB guest block since the last print: next to GPU-written bytes, and
// over some. GPU-written means bound to a shader for writing. GPU thread only.
inline std::map<uint64_t, std::pair<uint32_t, uint32_t>>& HostStoreSites() {
	static std::map<uint64_t, std::pair<uint32_t, uint32_t>> sites;
	return sites;
}

inline void RecordHostStore(uint64_t vaddr, bool over_gpu_bytes) {
	auto& [beside, over] = HostStoreSites()[vaddr >> 16u];
	++(over_gpu_bytes ? over : beside);
}

inline void RecordReadbackSite(uint64_t vaddr) {
	++ReadbackSites()[{vaddr >> 16u, g_current_reason}];
}

inline GpuWrite LatestGpuWrite(uint64_t vaddr, uint64_t size) {
	const auto& history = GetWriteHistory();
	for (size_t i = 1; i <= std::min(history.next, history.writes.size()); ++i) {
		const auto& write = history.writes[(history.next - i) % history.writes.size()];
		if (write.vaddr < vaddr + size && vaddr < write.vaddr + write.size) {
			return write;
		}
	}
	return {};
}

inline void RecordGpuRead(uint64_t vaddr, uint64_t size, bool changed, uint32_t value) {
	auto&      history = GetWriteHistory();
	const auto found   = LatestGpuWrite(vaddr, size);
	const std::tuple key {g_current_reason, found.writer, found.hash, g_reader.shader, g_reader.uses};
	static std::map<std::tuple<WaitReason, Writer, uint64_t, uint64_t, uint32_t>, std::array<uint64_t, 4>> recent;
	auto& last = recent.try_emplace(key, std::array {UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX}).first->second;
	auto& reads = history.reads[key];
	reads.repeated += std::ranges::find(last, uint64_t {value}) != last.end() ? 1 : 0;
	std::ranges::rotate(last, last.begin() + 1);
	last.back() = value;
	reads.count++;
	reads.unchanged += changed ? 0 : 1;
	reads.vaddr = vaddr;
	reads.size  = found.size;
}

// Cached images freed, by the source line that freed them. Texture cache lock held.
struct ImageFrees {
	struct Site {
		uint32_t count      = 0;
		uint32_t heap       = 0; // Still selected by a resident image heap.
		uint32_t recreated  = 0; // The same guest range and format came back within 256 frames.
		uint32_t gpu_mod    = 0;
		uint64_t bytes      = 0;
		uint64_t gap_frames = 0; // Sum over the recreated.
	};
	std::map<uint32_t, Site> sites;
	// By guest address, size and format: the line and frame of the latest free.
	std::map<std::tuple<uint64_t, uint64_t, uint32_t>, std::pair<uint32_t, uint64_t>> freed;
	struct Pair {
		uint32_t           count = 0;
		uint64_t           bytes = 0;
		std::set<uint64_t> addresses; // Of the freed images.
		std::set<uint64_t> shaders;
	};
	// By line, freed image and the lookup that replaced it.
	std::map<std::string, Pair> pairs;
};

// The shader whose images are being bound.
inline thread_local uint64_t g_image_shader = 0;

inline ImageFrees& GetImageFrees() {
	static ImageFrees frees;
	return frees;
}

inline void PrintImageFrees(FILE* out, double seconds, uint64_t frame) {
	auto& frees = GetImageFrees();
	std::fprintf(out, "    image frees by textureCache.cpp line (uploads %.1f MB/s):",
	             GetStats().texture_upload_bytes.exchange(0, std::memory_order_relaxed) /
	                 (1024.0 * 1024.0) / seconds);
	for (const auto& [line, site]: frees.sites) {
		std::fprintf(out, " [%u: %.1f/s %.1f MB/s heap %u gpu_mod %u recreated %u after %.1f frames]",
		             line, site.count / seconds, site.bytes / (1024.0 * 1024.0) / seconds,
		             site.heap, site.gpu_mod, site.recreated,
		             site.recreated != 0 ? static_cast<double>(site.gap_frames) / site.recreated : 0.0);
	}
	std::fprintf(out, "\n");
	std::vector<std::pair<std::string, ImageFrees::Pair>> pairs(frees.pairs.begin(), frees.pairs.end());
	std::ranges::sort(pairs, [](const auto& a, const auto& b) {
		return std::pair {a.second.count, a.second.bytes} > std::pair {b.second.count, b.second.bytes};
	});
	pairs.resize(std::min<size_t>(pairs.size(), 40));
	for (const auto& [name, pair]: pairs) {
		std::fprintf(out, "      freed x%u %.2f MB %s | %zu addresses:", pair.count,
		             pair.bytes / (1024.0 * 1024.0), name.c_str(), pair.addresses.size());
		size_t shown = 0;
		for (const auto address: pair.addresses) {
			if (shown++ == 3) break;
			std::fprintf(out, " 0x%llx", static_cast<unsigned long long>(address));
		}
		std::fprintf(out, " | %zu shaders:", pair.shaders.size());
		shown = 0;
		for (const auto shader: pair.shaders) {
			if (shown++ == 3) break;
			std::fprintf(out, " %016llx", static_cast<unsigned long long>(shader));
		}
		std::fprintf(out, "\n");
	}
	frees.pairs.clear();
	frees.sites.clear();
	std::erase_if(frees.freed, [&](const auto& entry) { return frame - entry.second.second > 256; });
}

// Why an image was filled from guest memory or a buffer.
enum class UploadReason : uint8_t {
	New,      // Created or reused for another use, never filled before.
	CpuWrite, // The guest or the emulator wrote to its pages.
	GpuWrite, // A buffer over its memory was written.
	Count
};

// Since the last print, by guest address, size and format. Texture cache lock held, GPU thread only.
struct ImageUpload {
	std::string                                                    name;
	uint64_t                                                       bytes = 0;
	std::array<uint32_t, static_cast<size_t>(UploadReason::Count)> reasons {};
	uint64_t                                                       shader = 0; // Last to bind images.
	uint64_t                                                       writer = 0; // Of the latest GpuWrite.
};

inline std::map<std::tuple<uint64_t, uint64_t, uint32_t>, ImageUpload>& GetImageUploads() {
	static std::map<std::tuple<uint64_t, uint64_t, uint32_t>, ImageUpload> uploads;
	return uploads;
}

// Returns the image's name, empty the first time since the last print.
inline std::string& RecordImageUpload(uint64_t vaddr, uint64_t size, uint32_t format,
                                      UploadReason reason, uint64_t bytes) {
	auto& upload = GetImageUploads()[{vaddr, size, format}];
	upload.bytes += bytes;
	upload.reasons[static_cast<size_t>(reason)]++;
	upload.shader = g_image_shader;
	if (reason == UploadReason::GpuWrite) {
		upload.writer = LatestGpuWrite(vaddr, size).hash;
	}
	return upload.name;
}

inline void PrintImageUploads(FILE* out) {
	auto&                                         uploads = GetImageUploads();
	std::vector<std::pair<uint64_t, ImageUpload>> largest;
	for (auto& [key, upload]: uploads) {
		largest.emplace_back(std::get<0>(key), std::move(upload));
	}
	std::ranges::sort(largest, std::greater {}, [](const auto& entry) { return entry.second.bytes; });
	std::fprintf(out, "    image uploads: %zu images, the largest:\n", largest.size());
	largest.resize(std::min<size_t>(largest.size(), 10));
	for (const auto& [vaddr, upload]: largest) {
		std::fprintf(out,
		             "      %.2f MB 0x%llx %s | new x%u, CPU write x%u, GPU write x%u by %016llx | "
		             "images last bound by %016llx\n",
		             upload.bytes / (1024.0 * 1024.0), static_cast<unsigned long long>(vaddr),
		             upload.name.c_str(), upload.reasons[0], upload.reasons[1], upload.reasons[2],
		             static_cast<unsigned long long>(upload.writer),
		             static_cast<unsigned long long>(upload.shader));
	}
	uploads.clear();
}

inline void RecordPeak(std::atomic<uint64_t>& peak, uint64_t value) noexcept {
	auto known = peak.load(std::memory_order_relaxed);
	while (known < value && !peak.compare_exchange_weak(known, value, std::memory_order_relaxed)) {
	}
}

inline void RecordFinishedCopyWait(uint64_t ns) noexcept {
	auto& s = GetStats();
	s.finished_waits.fetch_add(1, std::memory_order_relaxed);
	s.finished_wait_ns.fetch_add(ns, std::memory_order_relaxed);
	RecordPeak(s.finished_wait_peak, ns);
}

inline void RecordOrderedAppend(uint64_t groups) noexcept {
	auto& s = GetStats();
	s.ordered_append_dispatches.fetch_add(1, std::memory_order_relaxed);
	s.ordered_append_groups.fetch_add(groups, std::memory_order_relaxed);
}

// KYTY_PERF_LOG=0: no statistics. They are still taken now and then, as that empties what they count.
inline FILE* PrintTarget() noexcept {
	static FILE* const target = [] {
		const char* env = std::getenv("KYTY_PERF_LOG");
		FILE*       off = env != nullptr && *env == '0' ? std::fopen("NUL", "w") : nullptr;
		return off != nullptr ? off : stderr;
	}();
	return target;
}

inline bool TakePrintInterval(double& out_seconds) noexcept {
	using Clock = std::chrono::steady_clock;
	static Clock::time_point last = Clock::now();
	const auto               now  = Clock::now();
	const double             sec  = std::chrono::duration<double>(now - last).count();
	if (sec < (PrintTarget() == stderr ? 2.0 : 60.0)) {
		return false;
	}
	last        = now;
	out_seconds = sec;
	return true;
}

inline void PrintWaitAndDownloadStats(FILE* out, double seconds) {
	auto& s       = GetStats();
	const auto gc = s.gc_calls.exchange(0, std::memory_order_relaxed);
	const auto oa_d = s.ordered_append_dispatches.exchange(0, std::memory_order_relaxed);
	const auto oa_g = s.ordered_append_groups.exchange(0, std::memory_order_relaxed);
	std::fprintf(out, "\n[PERF_DIAG %.2fs] gc_calls=%llu (%.1f/s) ordered_append=%llu dispatches (%llu groups)\n",
	             seconds, static_cast<unsigned long long>(gc), gc / seconds,
	             static_cast<unsigned long long>(oa_d), static_cast<unsigned long long>(oa_g));
	std::fprintf(out, "  WAITS:\n");
	for (size_t i = 0; i < kReasonCount; ++i) {
		const auto cnt = s.wait_count[i].exchange(0, std::memory_order_relaxed);
		const auto ns  = s.wait_ns[i].exchange(0, std::memory_order_relaxed);
		if (cnt == 0 && ns == 0) {
			continue;
		}
		const double ms_total = static_cast<double>(ns) / 1e6;
		const double ms_per_s = ms_total / seconds;
		const double avg_ms   = cnt > 0 ? ms_total / static_cast<double>(cnt) : 0.0;
		std::fprintf(out, "    %-20s: %6llu waits (%6.1f/s) | %7.1f ms/s (avg %.2f ms)\n",
		             WaitReasonName(static_cast<WaitReason>(i)),
		             static_cast<unsigned long long>(cnt), cnt / seconds, ms_per_s, avg_ms);
	}
	std::fprintf(out, "  BUFFER_DOWNLOADS:\n");
	for (size_t i = 0; i < kReasonCount; ++i) {
		const auto cnt   = s.dl_count[i].exchange(0, std::memory_order_relaxed);
		const auto bytes = s.dl_bytes[i].exchange(0, std::memory_order_relaxed);
		if (cnt == 0 && bytes == 0) {
			continue;
		}
		const double mb_s = static_cast<double>(bytes) / (1024.0 * 1024.0) / seconds;
		std::fprintf(out, "    %-20s: %6llu calls (%6.1f/s) | %7.2f MB/s\n",
		             WaitReasonName(static_cast<WaitReason>(i)),
		             static_cast<unsigned long long>(cnt), cnt / seconds, mb_s);
	}
	const auto path = [&](ReadbackPath p) {
		return s.readback_paths[static_cast<size_t>(p)].exchange(0, std::memory_order_relaxed) /
		       seconds;
	};
	std::fprintf(out,
	             "  READBACK_PATHS: transfer_ready=%.1f/s transfer_pending=%.1f/s deferred=%.1f/s "
	             "guest_transfer=%.1f/s drain=%.1f/s | early submits: idle=%.1f/s (inside a "
	             "pass %.1f/s) hot=%.1f/s | requests %.1f/s, answered before a sleep %.1f/s\n",
	             path(ReadbackPath::TransferReady), path(ReadbackPath::TransferPending),
	             path(ReadbackPath::Deferred), path(ReadbackPath::GuestTransfer),
	             path(ReadbackPath::Drain),
	             s.idle_submits.exchange(0, std::memory_order_relaxed) / seconds,
	             s.pass_submits.exchange(0, std::memory_order_relaxed) / seconds,
	             s.hot_submits.exchange(0, std::memory_order_relaxed) / seconds,
	             s.requests.exchange(0, std::memory_order_relaxed) / seconds,
	             s.requests_awake.exchange(0, std::memory_order_relaxed) / seconds);
	{
		const auto faults = s.host_store_faults.exchange(0, std::memory_order_relaxed);
		const auto stored = s.host_stores.exchange(0, std::memory_order_relaxed);
		const auto done   = s.host_store_finished.exchange(0, std::memory_order_relaxed);
		const auto waits  = s.host_store_waits.exchange(0, std::memory_order_relaxed);
		const auto bulk   = done + waits;
		std::fprintf(out,
		             "  STORES_IN_PLACE: %.1f/s of %.1f/s write faults on GPU data (bulk %.1f/s, other "
		             "%.1f/s) | buffer copies %.1f/s | same page read back later %.1f/s\n",
		             stored / seconds, faults / seconds, bulk / seconds,
		             static_cast<double>(faults - std::min(faults, stored + bulk)) / seconds,
		             s.host_store_copies.exchange(0, std::memory_order_relaxed) / seconds,
		             s.host_store_reads.exchange(0, std::memory_order_relaxed) / seconds);
		std::fprintf(out,
		             "    over the limit: GPU finished %.1f/s, waited for it %.1f/s, kept in place "
		             "%.1f/s | loads of CPU-written bytes without a wait %.1f/s\n",
		             done / seconds, waits / seconds,
		             s.host_store_kept.exchange(0, std::memory_order_relaxed) / seconds,
		             s.cpu_only_loads.exchange(0, std::memory_order_relaxed) / seconds);
		std::fprintf(out,
		             "  FAST_WRITES: libc=%.1f/s (%.1f KB/s) agc=%.1f/s (%.1f KB/s) | ro=%.1f/s "
		             "gpu=%.1f/s opened=%.1f/s inval=%.1f/s fallback=%.1f/s | checked %llu wrong "
		             "%llu\n",
		             s.fast_writes_libc_calls.exchange(0, std::memory_order_relaxed) / seconds,
		             s.fast_writes_libc_bytes.exchange(0, std::memory_order_relaxed) / 1024.0 / seconds,
		             s.fast_writes_agc_calls.exchange(0, std::memory_order_relaxed) / seconds,
		             s.fast_writes_agc_bytes.exchange(0, std::memory_order_relaxed) / 1024.0 / seconds,
		             s.fast_writes_ro.exchange(0, std::memory_order_relaxed) / seconds,
		             s.fast_writes_gpu.exchange(0, std::memory_order_relaxed) / seconds,
		             s.fast_writes_opened.exchange(0, std::memory_order_relaxed) / seconds,
		             s.fast_writes_invalidated.exchange(0, std::memory_order_relaxed) / seconds,
		             s.fast_writes_fallback.exchange(0, std::memory_order_relaxed) / seconds,
		             static_cast<unsigned long long>(s.fast_writes_checked.load()),
		             static_cast<unsigned long long>(s.fast_writes_wrong.load()));
		const auto skin_bytes = static_cast<double>(s.skin_bytes.exchange(0, std::memory_order_relaxed));
		std::fprintf(out,
		             "  SKIN_MATRICES: at once %.1f/s (%.1f KB/s, %.0f stores/s of the game), to open "
		             "pages %.1f/s, fallback %.1f/s, refused %.1f/s | checked %llu wrong %llu\n",
		             s.skin_writes.exchange(0, std::memory_order_relaxed) / seconds,
		             skin_bytes / 1024.0 / seconds, skin_bytes / 16.0 / seconds,
		             s.skin_open.exchange(0, std::memory_order_relaxed) / seconds,
		             s.skin_fallback.exchange(0, std::memory_order_relaxed) / seconds,
		             s.skin_refused.exchange(0, std::memory_order_relaxed) / seconds,
		             static_cast<unsigned long long>(s.skin_checked.load()),
		             static_cast<unsigned long long>(s.skin_wrong.load()));
		if (std::ranges::any_of(s.cpu_only_checks, [](const auto& count) { return count != 0; })) {
			std::fprintf(out,
			             "  EMITTER_LOADS so far, different of compared: 0x11ddb62 %llu of %llu | "
			             "0x11ddf07 %llu of %llu | 0x11f00b1 %llu of %llu\n",
			             static_cast<unsigned long long>(s.cpu_only_wrong[0].load()),
			             static_cast<unsigned long long>(s.cpu_only_checks[0].load()),
			             static_cast<unsigned long long>(s.cpu_only_wrong[1].load()),
			             static_cast<unsigned long long>(s.cpu_only_checks[1].load()),
			             static_cast<unsigned long long>(s.cpu_only_wrong[2].load()),
			             static_cast<unsigned long long>(s.cpu_only_checks[2].load()));
		}
		std::fprintf(out,
		             "  LOADS_IN_PLACE: %.1f/s of %.1f/s read faults on GPU data (bulk %.1f/s) | "
		             "checked %llu wrong %llu\n",
		             s.host_loads.exchange(0, std::memory_order_relaxed) / seconds,
		             s.host_load_faults.exchange(0, std::memory_order_relaxed) / seconds,
		             s.host_load_bulk.exchange(0, std::memory_order_relaxed) / seconds,
		             static_cast<unsigned long long>(s.host_load_checks.load()),
		             static_cast<unsigned long long>(s.host_load_wrong.load()));
		std::fprintf(out,
		             "    stores past closed pages after repeated faults: %.1f/s | copy loops: pages "
		             "opened together %.1f/s, stored in place %.1f/s | compute queues released during a "
		             "graphics list %.1f/s | GPU thread asleep for labels %.1f/s, %.1f ms/s, "
		             "labels seen by watching %.1f/s\n",
		             s.stores_past.exchange(0, std::memory_order_relaxed) / seconds,
		             s.loops_opened.exchange(0, std::memory_order_relaxed) / seconds,
		             s.loops_in_place.exchange(0, std::memory_order_relaxed) / seconds,
		             s.waits_released.exchange(0, std::memory_order_relaxed) / seconds,
		             s.label_sleeps.exchange(0, std::memory_order_relaxed) / seconds,
		             s.label_sleep_ns.exchange(0, std::memory_order_relaxed) / 1e6 / seconds,
		             s.labels_seen.exchange(0, std::memory_order_relaxed) / seconds);
		const auto traced = s.rays_traced.exchange(0, std::memory_order_relaxed);
		const auto partly = s.rays_partly.exchange(0, std::memory_order_relaxed);
		const auto walked = s.rays_walked.exchange(0, std::memory_order_relaxed);
		const auto left   = s.rays_left.exchange(0, std::memory_order_relaxed);
		const auto fresh  = s.rays_new.exchange(0, std::memory_order_relaxed);
		const auto change = s.rays_changed.exchange(0, std::memory_order_relaxed);
		const auto other  = s.rays_other.exchange(0, std::memory_order_relaxed);
		if (const auto calls = static_cast<double>(traced + partly + walked); calls != 0) {
			std::fprintf(out,
			             "  RAY_TRACING: %.0f dispatches read back: %.1f%% traced in hardware, %.1f%% but "
			             "for %.1f instances, %.1f%% walked in software | instances without a structure "
			             "per dispatch: new %.2f changed %.2f other %.2f\n",
			             calls, 100.0 * traced / calls, 100.0 * partly / calls,
			             partly != 0 ? static_cast<double>(left) / partly : 0.0, 100.0 * walked / calls,
			             fresh / calls, change / calls, other / calls);
			if (const auto held = s.rays_held.exchange(0, std::memory_order_relaxed); held != 0) {
				std::fprintf(out, "    structures checked: %llu, wrong %llu\n",
				             static_cast<unsigned long long>(held),
				             static_cast<unsigned long long>(s.rays_held_wrong.exchange(0)));
			}
		}
		std::vector<std::pair<uint32_t, uint64_t>> top;
		for (const auto& [block, count]: HostStoreSites()) {
			top.emplace_back(count.first + count.second, block);
		}
		std::ranges::sort(top, std::greater {});
		top.resize(std::min<size_t>(top.size(), 12));
		std::fprintf(out, "    by 64K block (beside GPU-written bytes / over them):");
		for (const auto& [count, block]: top) {
			const auto& [beside, over] = HostStoreSites()[block];
			std::fprintf(out, " 0x%llx %u/%u", static_cast<unsigned long long>(block << 16u), beside,
			             over);
		}
		std::fprintf(out, "\n");
		HostStoreSites().clear();
	}
	constexpr double MB = 1024.0 * 1024.0;
	std::fprintf(out,
	             "  GPU_SRT_WORDS: %.1f/s copied without a wait | peaks since start: upload %.1f "
	             "MB/frame, LDS %.1f MB, tiler scratch %.1f MB\n",
	             s.gpu_srt_words.exchange(0, std::memory_order_relaxed) / seconds,
	             s.upload_frame_peak.load(std::memory_order_relaxed) / MB,
	             s.lds_peak.load(std::memory_order_relaxed) / MB,
	             s.scratch_peak.load(std::memory_order_relaxed) / MB);
	const auto exceptions = s.srt_load_exceptions.exchange(0, std::memory_order_relaxed);
	const auto calls      = s.srt_load_calls.exchange(0, std::memory_order_relaxed);
	const auto frames     = static_cast<double>(std::max<uint64_t>(gc, 1));
	std::fprintf(out, "  SRT_LOADS of closed pages or null per frame: direct=%.1f exceptions=%.1f\n",
	             static_cast<double>(calls - std::min(calls, exceptions)) / frames,
	             static_cast<double>(exceptions) / frames);
	std::fprintf(out,
	             "  GUEST_READBACKS: of bytes only beside GPU-written ones %.1f/s, of writes not yet "
	             "submitted %.1f/s, served inside a packet %.1f/s, joined another copy %.1f/s\n",
	             s.readbacks_beside.exchange(0, std::memory_order_relaxed) / seconds,
	             s.readbacks_recorded.exchange(0, std::memory_order_relaxed) / seconds,
	             s.readbacks_inside.exchange(0, std::memory_order_relaxed) / seconds,
	             s.readbacks_joined.exchange(0, std::memory_order_relaxed) / seconds);
	auto&                                                            history = GetWriteHistory();
	std::vector<std::pair<uint32_t, decltype(history.reads)::const_iterator>> readers;
	for (auto it = history.reads.cbegin(); it != history.reads.cend(); ++it) {
		readers.emplace_back(it->second.count, it);
	}
	std::ranges::sort(readers, std::greater {}, &decltype(readers)::value_type::first);
	readers.resize(std::min<size_t>(readers.size(), 8));
	constexpr const char* writer_names[] {"unknown", "shader", "fill", "copy", "image", "merge"};
	std::fprintf(out, "  GPU_THREAD_READS by writer:\n");
	for (const auto& [count, it]: readers) {
		const auto& [reason, writer, hash, reader, uses] = it->first;
		std::fprintf(out,
		             "    %-16s <- %s 0x%016llx x%u (unchanged %u, repeated %u) last 0x%llx of a %.1f KB write | "
		             "read by 0x%016llx as%s%s%s%s%s%s%s\n",
		             WaitReasonName(reason), writer_names[static_cast<size_t>(writer)],
		             static_cast<unsigned long long>(hash), count, it->second.unchanged, it->second.repeated,
		             static_cast<unsigned long long>(it->second.vaddr), it->second.size / 1024.0,
		             static_cast<unsigned long long>(reader), (uses & 1u) != 0 ? " pointer" : "",
		             (uses & 2u) != 0 ? " condition" : "", (uses & 4u) != 0 ? " descriptor" : "",
		             (uses & 8u) != 0 ? " selector" : "", (uses & 16u) != 0 ? " computed" : "",
		             (uses & 32u) != 0 ? " zero test" : "",
		             uses == 0 ? " table or arguments" : "");
	}
	history.reads.clear();
	std::fprintf(out,
	             "  COND_EXEC on GPU data: x%u, without effect %u, skipped %u | queue suspended "
	             "%.1f ms/s\n",
	             history.cond_exec.count, history.cond_exec.no_effect, history.cond_exec.skipped,
	             std::chrono::duration<double, std::milli>(
	                 std::exchange(history.cond_exec.waited, {})).count() / seconds);
	history.cond_exec.count = history.cond_exec.no_effect = history.cond_exec.skipped = 0;
	std::fprintf(out, "  SUSPENDED_QUEUES for GPU-written words:");
	for (size_t i = 0; i < history.suspended.size(); ++i) {
		auto& queue = history.suspended[i];
		const auto ms = [&](auto& time) {
			return std::chrono::duration<double, std::milli>(std::exchange(time, {})).count() / seconds;
		};
		const auto waited = ms(queue.waited), idle = ms(queue.idle);
		std::fprintf(out, "%s x%u %.1f ms/s, nothing else to do x%u %.1f ms/s",
		             i == 0 ? " graphics" : " | async compute", std::exchange(queue.count, 0), waited,
		             std::exchange(queue.starved, 0), idle);
	}
	std::fprintf(out, "\n");
	std::vector<std::pair<std::chrono::steady_clock::duration, decltype(history.suspended_reads)::const_iterator>> waits;
	for (auto it = history.suspended_reads.cbegin(); it != history.suspended_reads.cend(); ++it) {
		waits.emplace_back(it->second.waited, it);
	}
	std::ranges::sort(waits, std::greater {}, &decltype(waits)::value_type::first);
	waits.resize(std::min<size_t>(waits.size(), 12));
	for (const auto& [waited, it]: waits) {
		const auto& [async, reader, writer, hash] = it->first;
		const auto& read                          = it->second;
		std::fprintf(out,
		             "    %s 0x%016llx <- %s 0x%016llx: x%u %.1f ms/s, unfinished x%u, last 0x%llx+%llu as%s%s%s%s%s%s%s\n",
		             async ? "async compute" : "graphics", static_cast<unsigned long long>(reader),
		             writer_names[static_cast<size_t>(writer)], static_cast<unsigned long long>(hash), read.count,
		             std::chrono::duration<double, std::milli>(waited).count() / seconds, read.unfinished,
		             static_cast<unsigned long long>(read.vaddr), static_cast<unsigned long long>(read.size),
		             (read.uses & 1u) != 0 ? " pointer" : "", (read.uses & 2u) != 0 ? " condition" : "",
		             (read.uses & 4u) != 0 ? " descriptor" : "", (read.uses & 8u) != 0 ? " selector" : "",
		             (read.uses & 16u) != 0 ? " computed" : "", (read.uses & 32u) != 0 ? " zero test" : "",
		             read.uses == 0 ? " table or arguments" : "");
	}
	history.suspended_reads.clear();
	std::fprintf(out, "  COMMAND_PROCESSOR_READS of GPU data:");
	for (const auto& [opcode, read]: history.cp_reads) {
		std::fprintf(out, " op 0x%02x x%u last 0x%llx", opcode, read.first,
		             static_cast<unsigned long long>(read.second));
	}
	history.cp_reads.clear();
	std::fprintf(out,
	             "\n  COMPUTE per frame: dispatches=%.1f (not ordered by the guest %.1f) overlapped=%.1f "
	             "(only the guest's order allowed %.1f), image barriers among them=%.1f | barriers by "
	             "cause:",
	             s.compute_dispatches.exchange(0, std::memory_order_relaxed) / frames,
	             s.compute_unordered.exchange(0, std::memory_order_relaxed) / frames,
	             s.compute_overlaps.exchange(0, std::memory_order_relaxed) / frames,
	             s.compute_guest_overlaps.exchange(0, std::memory_order_relaxed) / frames,
	             s.compute_image_barriers.exchange(0, std::memory_order_relaxed) / frames);
	for (size_t i = 0; i < kComputeBarrierNames.size(); ++i) {
		std::fprintf(out, " %s=%.1f", kComputeBarrierNames[i],
		             s.compute_barriers[i].exchange(0, std::memory_order_relaxed) / frames);
	}
	std::fprintf(out, " | of them one with that of a copy=%.1f, more before writers=%.1f",
	             s.compute_joint_barriers.exchange(0, std::memory_order_relaxed) / frames,
	             s.compute_write_barriers.exchange(0, std::memory_order_relaxed) / frames);
	std::fprintf(out,
	             "\n  FRONT_COPIES per frame: uploads ahead=%.1f, in place after a signal=%.1f, over GPU "
	             "writes=%.1f, word copies ahead=%.1f | changed under a binding %llu",
	             s.uploads_first.exchange(0, std::memory_order_relaxed) / frames,
	             s.uploads_after_signal.exchange(0, std::memory_order_relaxed) / frames,
	             s.uploads_over_writes.exchange(0, std::memory_order_relaxed) / frames,
	             s.words_first.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<unsigned long long>(s.front_wrong.load(std::memory_order_relaxed)));
	std::fprintf(out,
	             "\n  ADDRESS_READERS per frame, without looking for uploads again=%.1f (after another "
	             "command %.1f, pages waited then %.1f), and the barriers after them:",
	             s.compute_bda_reused.exchange(0, std::memory_order_relaxed) / frames,
	             s.compute_bda_kept.exchange(0, std::memory_order_relaxed) / frames,
	             s.compute_bda_late.exchange(0, std::memory_order_relaxed) / frames);
	for (const auto& [shader, reader]: history.address_readers) {
		std::fprintf(out, " [%016llx x%.1f overlapped %.1f;", static_cast<unsigned long long>(shader),
		             reader.count / frames, reader.overlapped / frames);
		for (size_t i = 0; i < kComputeBarrierNames.size(); ++i) {
			if (reader.barriers[i] != 0) {
				std::fprintf(out, " %s %.1f", kComputeBarrierNames[i], reader.barriers[i] / frames);
			}
		}
		std::fprintf(out, "]");
	}
	history.address_readers.clear();
	const auto print_syncs = [&](const WriteHistory::BdaSyncs& syncs) {
		std::fprintf(out, " x%.1f (with pages %.1f) %.2f ms", syncs.count / frames,
		             syncs.filled / frames,
		             std::chrono::duration<double, std::milli>(syncs.time).count() / frames);
	};
	std::fprintf(out, "\n  BDA_SYNCS per frame by what came before:");
	constexpr std::array bda_causes {"submission", "WAIT_REG_MEM", "semaphore", "other packet",
	                                 "nothing"};
	for (size_t i = 0; i < bda_causes.size(); ++i) {
		std::fprintf(out, "%s %s", i == 0 ? "" : " |", bda_causes[i]);
		print_syncs(history.bda_syncs[i]);
	}
	std::vector<std::pair<uint32_t, WriteHistory::BdaSyncs>> packets(history.bda_packets.begin(),
	                                                                 history.bda_packets.end());
	std::ranges::sort(packets, std::greater {}, [](const auto& entry) { return entry.second.count; });
	packets.resize(std::min<size_t>(packets.size(), 5));
	std::fprintf(out, "\n    other packets:");
	for (const auto& [opcode, syncs]: packets) {
		std::fprintf(out, " [op 0x%02x", opcode);
		print_syncs(syncs);
		std::fprintf(out, "]");
	}
	history.bda_syncs = {};
	history.bda_packets.clear();
	std::fprintf(out,
	             "\n  GPU_COUNTS: draw counts read by the GPU=%.1f/s instance counts=%.1f/s\n",
	             s.gpu_draw_counts.exchange(0, std::memory_order_relaxed) / seconds,
	             s.gpu_instance_counts.exchange(0, std::memory_order_relaxed) / seconds);
	std::fprintf(out,
	             "  DISPATCH_RUNS per frame: noted %.1f, prepared by other threads %.1f, wrong %llu\n",
	             s.dispatches_noted.exchange(0, std::memory_order_relaxed) / frames,
	             s.dispatches_prepared.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<unsigned long long>(s.dispatches_wrong.load(std::memory_order_relaxed)));
	std::fprintf(out,
	             "  LOOK_AHEAD stages per frame: images used %.1f, looked at one by one %.1f | buffers used %.1f, "
	             "searched again %.1f | wrong %llu\n",
	             s.ahead_images.exchange(0, std::memory_order_relaxed) / frames,
	             s.ahead_images_checked.exchange(0, std::memory_order_relaxed) / frames,
	             s.ahead_buffers.exchange(0, std::memory_order_relaxed) / frames,
	             s.ahead_buffers_checked.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<unsigned long long>(s.ahead_wrong.load(std::memory_order_relaxed)));
	std::fprintf(out, "  TEXTURE_LOOKUPS per frame: kept from an earlier draw %.1f, done %.1f, refused as no texture %.2f\n",
	             s.textures_kept.exchange(0, std::memory_order_relaxed) / frames,
	             s.textures_resolved.exchange(0, std::memory_order_relaxed) / frames,
	             s.textures_refused.exchange(0, std::memory_order_relaxed) / frames);
	std::fprintf(out,
	             "  IMAGE_FILLS per frame: cleared instead of a dispatch %.2f, instead of a load %.2f and by DCC "
	             "blocks %.2f, %.2f MB not loaded | missed: loaded after all %.2f, part of an image or other "
	             "layout %.2f | checked %llu, wrong %llu in all\n",
	             s.image_fills_consumed.exchange(0, std::memory_order_relaxed) / frames,
	             s.image_fills_cleared.exchange(0, std::memory_order_relaxed) / frames,
	             s.image_fills_dcc.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<double>(s.image_fill_bytes.exchange(0, std::memory_order_relaxed)) / 1048576.0 /
	                 frames,
	             s.image_fills_loaded.exchange(0, std::memory_order_relaxed) / frames,
	             s.image_fills_other.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<unsigned long long>(s.image_fills_checked.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(s.image_fills_wrong.load(std::memory_order_relaxed)));
	std::fprintf(out,
	             "  DRAW_RUNS per frame: noted %.1f, prepared by other threads %.1f, wrong %llu | with "
	             "dispatches: fetched ahead %.1f, waited for a thread %.1f times, %.3f ms, longest %.3f ms\n",
	             s.draws_noted.exchange(0, std::memory_order_relaxed) / frames,
	             s.draws_prepared.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<unsigned long long>(s.draws_wrong.load(std::memory_order_relaxed)),
	             s.fetched_ahead.exchange(0, std::memory_order_relaxed) / frames,
	             s.run_waits.exchange(0, std::memory_order_relaxed) / frames,
	             s.run_wait_ns.exchange(0, std::memory_order_relaxed) / 1e6 / frames,
	             static_cast<double>(s.run_wait_peak.exchange(0, std::memory_order_relaxed)) / 1e6);
	std::fprintf(out, "  DRAW_BUFFERS: draws bound again after a new buffer %llu, with one made for a target %llu\n",
	             static_cast<unsigned long long>(s.draws_rebound.exchange(0, std::memory_order_relaxed)),
	             static_cast<unsigned long long>(s.draws_outdated.exchange(0, std::memory_order_relaxed)));
	std::fprintf(out,
	             "  GPU_CLOSES per frame: %.1f ranges closed for GPU writes, %.1f if each submission "
	             "closed its own at once | PLAIN_READS: %.1f, wrong %llu\n",
	             s.gpu_closes.exchange(0, std::memory_order_relaxed) / frames,
	             s.gpu_close_runs.exchange(0, std::memory_order_relaxed) / frames,
	             s.plain_reads.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<unsigned long long>(s.plain_reads_wrong.load(std::memory_order_relaxed)));
	std::fprintf(out, "  HOT_PAGES: %llu pages, %.1f copies/s ahead of reads\n",
	             static_cast<unsigned long long>(s.hot_pages.load(std::memory_order_relaxed)),
	             s.hot_copies.exchange(0, std::memory_order_relaxed) / seconds);
	const auto copy_waits = s.finished_waits.exchange(0, std::memory_order_relaxed);
	std::fprintf(out,
	             "  TRANSFER_SUBMITS: of finished writes %.1f/s, waited for %.1f/s, avg %.3f ms, longest "
	             "%.2f ms | of unfinished writes %.1f/s, held up and passed by %.1f/s | on their own "
	             "thread %.1f/s, %.1f ms/s, wrong %llu\n",
	             s.finished_copies.exchange(0, std::memory_order_relaxed) / seconds, copy_waits / seconds,
	             s.finished_wait_ns.exchange(0, std::memory_order_relaxed) / 1e6 /
	                 static_cast<double>(std::max<uint64_t>(copy_waits, 1)),
	             s.finished_wait_peak.exchange(0, std::memory_order_relaxed) / 1e6,
	             s.unfinished_copies.exchange(0, std::memory_order_relaxed) / seconds,
	             s.held_up_copies.exchange(0, std::memory_order_relaxed) / seconds,
	             s.transfer_thread_submits.exchange(0, std::memory_order_relaxed) / seconds,
	             s.transfer_thread_ns.exchange(0, std::memory_order_relaxed) / 1e6 / seconds,
	             static_cast<unsigned long long>(s.transfer_wrong.load(std::memory_order_relaxed)));
	std::vector<std::pair<uint32_t, std::pair<uint64_t, WaitReason>>> top;
	for (const auto& [site, count]: ReadbackSites()) {
		top.emplace_back(count, site);
	}
	std::fprintf(out, "  READBACK_SITES (%zu 64K blocks):", top.size());
	std::ranges::sort(top, std::greater {});
	top.resize(std::min<size_t>(top.size(), 8));
	for (const auto& [count, site]: top) {
		std::fprintf(out, " 0x%llx/%s x%u", static_cast<unsigned long long>(site.first << 16u),
		             WaitReasonName(site.second), count);
	}
	std::fprintf(out, "\n");
	ReadbackSites().clear();
}

} // namespace Libs::Graphics::PerfDiag

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PERFDIAG_H_
