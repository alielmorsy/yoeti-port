#include "graphics/host_gpu/renderer/commandRecorder.h"

#include "common/assert.h"
#include "common/profiler.h"
#include "common/threads.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <new>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

// From Erlou93/KytyPS5-Yotei 68990911 (GPL-2.0), without its record packets and traces. See commandRecorder.h for the overview; this file holds the details.
//
// Which calls go where (the dispatcher members are replaced in Install):
// - Serialized (KYTY_RECORD_CUSTOM_HOOKS and KYTY_RECORD_POD_HOOKS): every command the renderer
//   records, into the routed command buffer, is copied into the ring and later made by the worker with
//   the real function pointer. Arguments are copied by value; arrays and structs they point to are
//   copied into the packet; a pNext chain, a descriptor type or a size nothing here knows is not
//   copied: that one call drains the ring and goes straight to the driver ("unsupported").
// - Into any other command buffer (the presentation scheduler's, the readback and upload helpers'),
//   every hook calls the driver directly: one relaxed load and a compare.
// - All other vkCmd* functions (KYTY_RECORD_FALLBACK_HOOKS, one per remaining dispatcher member) into
//   the routed buffer: drain the ring, then call the driver directly.
// - vkBeginCommandBuffer and vkEndCommandBuffer on the routed buffer are packets too, since the worker
//   uses the pool; the end stops routing. A failure ends the emulator on the worker.
// - Pool and destroy calls (KYTY_RECORD_POOL_HOOKS, KYTY_RECORD_DESTROY_HOOKS, and the VMA destroy
//   sites through DrainBeforeDestroy) drain what is published: the worker may be using the pool, and
//   an appended command may still name the object.
//
// The worker takes one lock, the queue mutex, to submit. So nothing that waits for the ring may hold
// it: not SyncQueue, and none of the pool and destroy calls. The worker waits for no other thread, so
// the waits end whenever the driver returns. A wait that lasts more than a few seconds prints a
// RECORD_THREAD warning with the ring positions.

namespace Libs::Graphics::CommandRecorder {

namespace detail {
bool g_active = false;
} // namespace detail

namespace {

using Clock = std::chrono::steady_clock;

// Why a thread waited for the ring (counted in the RECORD_THREAD line).
enum class Reason : uint8_t {
	Fallback,    // a command nothing serializes, or a reset of the routed buffer
	Destroy,     // a resource is destroyed
	Pool,        // a command pool call
	Space,       // the ring was full
	Unsupported, // a serialized command with a shape that is not copied
	Direct,      // a library records into the routed buffer
	Queue,       // another queue call needs the submissions made before it
	Count,
};

constexpr std::array<const char*, static_cast<size_t>(Reason::Count)> ReasonNames {
    "fallback", "destroy", "pool", "space", "unsupported", "direct", "queue"};

constexpr size_t   RingBytes    = size_t {32} << 20u;
constexpr size_t   MaxPacket    = RingBytes / 8u; // Larger calls are made directly.
constexpr size_t   Align        = 16;
constexpr size_t   ClosureMax   = 96;   // The largest closure (static_assert in Packet::Commit).
constexpr uint64_t PublishBytes = 4096; // Appended bytes that are published without a draw or dispatch.
constexpr auto     SpinTime     = std::chrono::microseconds(1500); // How long the worker busy-waits before it sleeps.
constexpr auto     StallWarning = std::chrono::seconds(3);

// A packet: this header, copies of the arrays and structs the call points to, then the closure that
// makes the call. All sizes are multiples of Align.
struct Header {
	void (*run)(const void* closure) = nullptr; // Null: the rest of the ring is skipped.
	uint32_t size                    = 0;       // The whole packet.
	uint32_t closure_offset          = 0;       // From the header.
};
static_assert(sizeof(Header) == 16);
constexpr size_t HeaderBytes = sizeof(Header);

template <typename T>
[[nodiscard]] constexpr size_t ArrayBytes(uint32_t count) noexcept {
	return (sizeof(T) * static_cast<size_t>(count) + Align - 1u) & ~(Align - 1u);
}

[[nodiscard]] constexpr bool Fits(size_t array_bytes) noexcept {
	return HeaderBytes + array_bytes + ClosureMax <= MaxPacket;
}

// Set while the calling thread only destroys what a finished tick released (FinishedWork).
thread_local bool t_finished_work = false;

class Recorder {
public:
	Recorder(): m_ring(static_cast<uint8_t*>(::operator new(RingBytes))) {}
	KYTY_CLASS_NO_COPY(Recorder);

	void Start() {
		m_stop.store(false, std::memory_order_relaxed);
		m_thread = std::thread([this] { ConsumerMain(); });
	}

	// ---- The recording side (the thread recording into the routed buffer; Vulkan requires that
	// recording into a command buffer is externally synchronized, which also orders these plain
	// variables between threads that take turns).

	// Room for a packet of up to `bytes`, waiting for the worker to free ring space if needed.
	[[nodiscard]] uint8_t* Reserve(size_t bytes) {
		size_t offset = static_cast<size_t>(m_pending % RingBytes);
		if (RingBytes - offset < bytes) {
			// The packet would cross the end of the ring: a skip header takes what is left of it.
			const size_t rest = RingBytes - offset;
			WaitForSpace(rest);
			::new (static_cast<void*>(m_ring + offset)) Header {};
			m_pending += rest;
			offset = 0;
		}
		WaitForSpace(bytes);
		return m_ring + offset;
	}

	// The packet at the last Reserve is complete and `used` bytes long.
	void Commit(size_t used) {
		m_pending += used;
		m_bytes += used;
		if (m_pending - m_published >= PublishBytes) {
			PublishPending();
		}
		if ((++m_commands & 63u) == 0) {
			m_max_ring = std::max(m_max_ring, m_pending - m_read.load(std::memory_order_relaxed));
		}
	}

	// Makes what was appended visible to the worker (a draw or dispatch ends a batch).
	void PublishPending() {
		if (m_pending == m_published) {
			return;
		}
		m_published = m_pending;
		// Sequentially consistent with the worker's "sleeping, then look at write", so a worker about
		// to sleep either sees this or is seen asleep.
		m_write.store(m_published, std::memory_order_seq_cst);
		if (m_sleeping.load(std::memory_order_seq_cst)) {
			Wake();
		}
	}

	// A submission was appended. It is published at once, since a thread may wait for its tick.
	void PublishSubmit() {
		m_submitted.store(m_pending, std::memory_order_release);
		PublishPending();
	}

	// Waits until everything appended is recorded.
	void Drain(Reason reason) {
		PublishPending();
		WaitForRead(m_published, reason);
	}

	// ---- Any thread.

	// Pool and destroy calls wait for what is published. Only the recording thread may publish, and
	// what it has not yet belongs to the open buffer: Vulkan forbids destroying what that names, and
	// the worker does not use its pool before it sees the commands.
	void DrainForObjects(Reason reason) {
		if (reason == Reason::Destroy && t_finished_work) {
			return;
		}
		WaitForRead(m_write.load(std::memory_order_acquire), reason);
	}

	// Waits until the worker made every submission appended so far.
	void SyncSubmits() { SyncSubmits(Submitted()); }
	void SyncSubmits(uint64_t submitted) { WaitForRead(submitted, Reason::Queue); }
	[[nodiscard]] uint64_t Submitted() const { return m_submitted.load(std::memory_order_acquire); }

	// On the recording side: a descriptor set is written by the worker.
	void NoteSetWritten() noexcept { m_sets_written++; }

	void ClearFallbacks() { m_fallbacks.clear(); }
	void NoteFallback(const char* name, std::atomic<uint64_t>* hits) {
		m_fallbacks.emplace_back(name, hits);
	}

	void Print(FILE* out, double seconds, uint64_t frames);

	void Stop() {
		Drain(Reason::Direct);
		m_stop.store(true, std::memory_order_seq_cst);
		Wake();
		m_thread.join();
	}

	// ---- The worker.

	// The packet being replayed waits for a pipeline that is still built.
	void NoteAwaitsPipeline(bool awaits) noexcept {
		m_awaits_pipeline.store(awaits, std::memory_order_relaxed);
	}

	// The packet being replayed is a submission: others may wait for just that, so the read position
	// is published after it.
	void NoteSubmitted() noexcept { m_submit_replayed = true; }

private:
	void ConsumerMain() {
		KYTY_PROFILER_THREAD("Thread_VkRecord");
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		// As the GPU thread: guest job threads that spin must not take its core.
		if (!Common::Thread::SetCurrentPriorityHighest()) {
			Log::WriteToConsoleAndLog("GPU: could not raise the recording thread priority\n");
		}
#endif
		uint64_t position = m_read.load(std::memory_order_relaxed);
		for (;;) {
			const uint64_t available = m_write.load(std::memory_order_acquire);
			if (position != available) {
				const auto start = Clock::now();
				position         = Replay(position, available);
				m_replay_ns.fetch_add(Nanoseconds(start), std::memory_order_relaxed);
				continue;
			}
			if (m_stop.load(std::memory_order_acquire)) {
				return;
			}
			if (SpinForWork(position)) {
				continue;
			}
			const uint32_t seen = m_signal.load(std::memory_order_acquire);
			m_sleeping.store(true, std::memory_order_seq_cst);
			if (m_write.load(std::memory_order_seq_cst) == position &&
			    !m_stop.load(std::memory_order_seq_cst)) {
				m_signal.wait(seen, std::memory_order_acquire);
			}
			m_sleeping.store(false, std::memory_order_seq_cst);
		}
	}

	// Busy-waits for a while: the recording thread appends a few commands per draw, so the gap to the
	// next batch is shorter than a wake-up.
	[[nodiscard]] bool SpinForWork(uint64_t position) {
		const auto deadline = Clock::now() + SpinTime;
		for (uint32_t i = 0;; ++i) {
			_mm_pause();
			if (m_write.load(std::memory_order_relaxed) != position) {
				return true;
			}
			if ((i & 127u) == 127u) {
				if (m_stop.load(std::memory_order_relaxed) || Clock::now() >= deadline) {
					return m_stop.load(std::memory_order_relaxed);
				}
			}
		}
	}

	// Makes the calls of the packets in [position, available) and publishes the read position (every
	// 64 KiB while it goes, after a submission, and when it is done). Returns the new position.
	uint64_t Replay(uint64_t position, uint64_t available) {
		uint64_t stored = position;
		while (position != available) {
			const uint8_t* start  = m_ring + position % RingBytes;
			const Header   header = *reinterpret_cast<const Header*>(start);
			if (header.run == nullptr) {
				position += RingBytes - position % RingBytes;
			} else {
				EXIT_IF(header.size < HeaderBytes || header.size > MaxPacket ||
				        position + header.size > available);
				header.run(start + header.closure_offset);
				position += header.size;
			}
			if (position - stored >= 65536u || m_submit_replayed) {
				m_submit_replayed = false;
				m_read.store(position, std::memory_order_release);
				stored = position;
			}
		}
		m_read.store(position, std::memory_order_release);
		return position;
	}

	void Wake() {
		m_wakes.fetch_add(1, std::memory_order_relaxed);
		m_signal.fetch_add(1, std::memory_order_release);
		m_signal.notify_one();
	}

	// ---- Waiting.

	void WaitForSpace(size_t bytes) {
		if (m_pending + bytes - m_cached_read <= RingBytes) {
			return;
		}
		m_cached_read = m_read.load(std::memory_order_acquire);
		if (m_pending + bytes - m_cached_read <= RingBytes) {
			return;
		}
		// The worker frees only what it can see.
		PublishPending();
		WaitUntil(
		    [&] {
			    m_cached_read = m_read.load(std::memory_order_acquire);
			    return m_pending + bytes - m_cached_read <= RingBytes;
		    },
		    Reason::Space);
	}

	void WaitForRead(uint64_t target, Reason reason) {
		const auto done = [&] { return m_read.load(std::memory_order_acquire) >= target; };
		if (!done()) {
			WaitUntil(done, reason);
		}
	}

	// Spins, then yields. A worker that went to sleep is woken again now and then; a wait that goes on
	// is reported.
	template <typename Done>
	void WaitUntil(Done&& done, Reason reason) {
		KYTY_PROFILER_BLOCK("RecordThread::Wait");
		m_drains[static_cast<size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
		const auto start        = Clock::now();
		auto       next_warning = start + StallWarning;
		uint32_t   spins        = 0;
		while (!done()) {
			if (++spins < 256u) {
				_mm_pause();
				continue;
			}
			std::this_thread::yield();
			if ((spins & 0x3ffu) == 0) {
				if (m_sleeping.load(std::memory_order_seq_cst)) {
					Wake();
				}
				if (const auto now = Clock::now(); now >= next_warning) {
					next_warning = now + StallWarning;
					if (m_awaits_pipeline.load(std::memory_order_relaxed)) {
						continue; // As long as the driver takes.
					}
					std::fprintf(stderr,
					             "RECORD_THREAD warning: still waiting for the recording thread (%s): "
					             "read=%" PRIu64 " published=%" PRIu64 " sleeping=%d\n",
					             ReasonNames[static_cast<size_t>(reason)],
					             m_read.load(std::memory_order_relaxed),
					             m_write.load(std::memory_order_relaxed),
					             m_sleeping.load(std::memory_order_relaxed) ? 1 : 0);
				}
			}
		}
		m_wait_ns.fetch_add(Nanoseconds(start), std::memory_order_relaxed);
	}

	[[nodiscard]] static uint64_t Nanoseconds(Clock::time_point start) {
		return static_cast<uint64_t>(
		    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
	}

	uint8_t* const m_ring;

	// Three groups, at least a cache line apart (the padding), by who writes them and how often:
	// 1. what the recording side changes for every packet and nobody else reads,
	uint64_t                 m_pending     = 0; // Bytes appended; the ring position of the next packet.
	uint64_t                 m_published   = 0; // The value last stored into m_write.
	uint64_t                 m_cached_read = 0; // The last m_read seen.
	uint64_t                 m_commands    = 0; // Since the last Print, as the two below.
	uint64_t                 m_bytes       = 0;
	uint64_t                 m_sets_written = 0;
	uint64_t                 m_max_ring    = 0; // The most the worker was behind, where it was looked at.
	uint8_t                  m_pad0[64] {};

	// 2. what the recording side changes once a batch and the worker polls while it waits,
	std::atomic<uint64_t> m_write {0};     // Bytes published.
	std::atomic<uint64_t> m_submitted {0}; // The end of the last submission appended.
	std::atomic<bool>     m_sleeping {false}; // The worker is about to wait on m_signal, or does.
	std::atomic<uint32_t> m_signal {0};
	std::atomic<bool>     m_stop {false};
	uint8_t               m_pad1[64] {};

	// 3. what the worker changes as it goes.
	std::atomic<uint64_t> m_read {0}; // Bytes recorded.
	bool                  m_submit_replayed = false;
	std::atomic<bool>     m_awaits_pipeline {false};
	uint8_t               m_pad2[64] {};

	std::thread m_thread;

	// Statistics since the last Print.
	std::atomic<uint64_t>                                                m_wakes {0};
	std::atomic<uint64_t>                                                m_wait_ns {0};
	std::atomic<uint64_t>                                                m_replay_ns {0};
	std::array<std::atomic<uint64_t>, static_cast<size_t>(Reason::Count)> m_drains {};
	std::vector<std::pair<const char*, std::atomic<uint64_t>*>>          m_fallbacks;
};

Recorder* g_recorder = nullptr;

// The command buffer the recorder serializes commands for (null: none).
// Two can be open at once: the scheduler's buffer and the one of its compute queue.
std::atomic<VkCommandBuffer> g_routed {nullptr};
std::atomic<VkCommandBuffer> g_routed_beside {nullptr};

[[nodiscard]] inline bool IsRouted(VkCommandBuffer buffer) noexcept {
	return buffer != nullptr && (buffer == g_routed.load(std::memory_order_relaxed) ||
	                             buffer == g_routed_beside.load(std::memory_order_relaxed));
}

void Recorder::Print(FILE* out, double seconds, uint64_t frames) {
	const double per_frame = 1.0 / static_cast<double>(std::max<uint64_t>(frames, 1));
	const auto   take      = [&](std::atomic<uint64_t>& counter) {
        return static_cast<double>(counter.exchange(0, std::memory_order_relaxed)) * per_frame;
	};
	const double replay_ms = take(m_replay_ns) / 1e6;
	std::fprintf(out,
	             "  RECORD_THREAD: %.0f commands and %.1f KB/frame, %.2f ms/frame busy (%.0f%%) | "
	             "waits %.2f ms/frame, per frame:",
	             static_cast<double>(m_commands) * per_frame,
	             static_cast<double>(m_bytes) * per_frame / 1024.0, replay_ms,
	             replay_ms / per_frame / seconds / 10.0, take(m_wait_ns) / 1e6);
	for (size_t i = 0; i < m_drains.size(); ++i) {
		std::fprintf(out, " %s=%.2f", ReasonNames[i], take(m_drains[i]));
	}
	std::fprintf(out, " | wakes=%.1f max_ring=%.1f KB | sets written there=%.1f\n", take(m_wakes),
	             static_cast<double>(m_max_ring) / 1024.0,
	             static_cast<double>(m_sets_written) * per_frame);
	m_commands = m_bytes = m_max_ring = m_sets_written = 0;
	// The unserialized commands: candidates for a hook.
	for (const auto& [name, hits]: m_fallbacks) {
		if (hits->load(std::memory_order_relaxed) != 0) {
			std::fprintf(out, "    fallback %s=%.2f/frame\n", name, take(*hits));
		}
	}
}

// ---- Packets.

class Packet {
public:
	// Room for `array_bytes` of copied arrays and structs (a sum of ArrayBytes) and the closure.
	explicit Packet(size_t array_bytes)
	    : m_start(g_recorder->Reserve(HeaderBytes + array_bytes + ClosureMax)),
	      m_next(m_start + HeaderBytes), m_end(m_start + HeaderBytes + array_bytes) {}
	KYTY_CLASS_NO_COPY(Packet);

	// Copies `count` items; null for an empty or null array.
	template <typename T>
	[[nodiscard]] T* Copy(const T* source, uint32_t count) {
		if (source == nullptr || count == 0) {
			return nullptr;
		}
		auto* target = reinterpret_cast<T*>(m_next);
		std::memcpy(static_cast<void*>(target), static_cast<const void*>(source),
		            sizeof(T) * static_cast<size_t>(count));
		m_next += ArrayBytes<T>(count);
		EXIT_IF(m_next > m_end);
		return target;
	}

	// The call to make: a lambda that captures plain values and pointers returned by Copy.
	template <typename Call>
	void Commit(const Call& call) {
		static_assert(std::is_trivially_destructible_v<Call>);
		static_assert(sizeof(Call) <= ClosureMax && alignof(Call) <= Align);
		// The closure follows the arrays that were copied; an array that was null or empty left its
		// share of the reservation unused.
		EXIT_IF(m_next > m_end);
		::new (static_cast<void*>(m_next)) Call(call);
		const auto offset = static_cast<uint32_t>(m_next - m_start);
		const auto size   = static_cast<uint32_t>((offset + sizeof(Call) + Align - 1u) & ~(Align - 1u));
		::new (static_cast<void*>(m_start)) Header {
		    +[](const void* closure) { (*static_cast<const Call*>(closure))(); }, size, offset};
		g_recorder->Commit(size);
	}

private:
	uint8_t* m_start;
	uint8_t* m_next;
	uint8_t* m_end;
};

// A draw or dispatch ends a batch the worker may start on.
void PublishBatch() {
	g_recorder->PublishPending();
}

// A serialized command whose shape is not copied: everything before it is recorded, then it is made
// directly by the caller.
void Unsupported() {
	g_recorder->Drain(Reason::Unsupported);
}

template <typename T>
[[nodiscard]] bool NoNext(const T* items, uint32_t count) noexcept {
	if (items == nullptr) {
		return true;
	}
	for (uint32_t i = 0; i < count; ++i) {
		if (items[i].pNext != nullptr) {
			return false;
		}
	}
	return true;
}

// ---- The functions that are replaced.

// Serialized with arrays or structs copied by a function of its own.
#define KYTY_RECORD_CUSTOM_HOOKS(X)                                                                \
	X(vkBeginCommandBuffer)                                                                        \
	X(vkEndCommandBuffer)                                                                          \
	X(vkResetCommandBuffer)                                                                        \
	X(vkCmdPipelineBarrier)                                                                        \
	X(vkCmdPipelineBarrier2)                                                                       \
	X(vkCmdBindDescriptorSets)                                                                     \
	X(vkCmdPushDescriptorSetKHR)                                                                   \
	X(vkCmdPushConstants)                                                                          \
	X(vkCmdUpdateBuffer)                                                                           \
	X(vkCmdBindVertexBuffers2)                                                                     \
	X(vkCmdBeginRendering)                                                                         \
	X(vkCmdCopyBuffer)                                                                             \
	X(vkCmdCopyImage)                                                                              \
	X(vkCmdCopyBufferToImage)                                                                      \
	X(vkCmdCopyImageToBuffer)                                                                      \
	X(vkCmdResolveImage)                                                                           \
	X(vkCmdBlitImage)                                                                              \
	X(vkCmdClearColorImage)                                                                        \
	X(vkCmdClearDepthStencilImage)                                                                 \
	X(vkCmdClearAttachments)                                                                       \
	X(vkCmdSetViewport)                                                                            \
	X(vkCmdSetViewportWithCount)                                                                   \
	X(vkCmdSetScissor)                                                                             \
	X(vkCmdSetScissorWithCount)                                                                    \
	X(vkCmdSetBlendConstants)                                                                      \
	X(vkCmdSetColorWriteEnableEXT)                                                                 \
	X(vkCmdBeginConditionalRenderingEXT)                                                           \
	X(vkCmdBeginDebugUtilsLabelEXT)

// Serialized by value only (the second argument: whether the command ends a batch). The checkpoint
// marker of vkCmdSetCheckpointNV is a value the driver never dereferences.
#define KYTY_RECORD_POD_HOOKS(X)                                                                   \
	X(vkCmdBindPipeline, false)                                                                    \
	X(vkCmdBindIndexBuffer, false)                                                                 \
	X(vkCmdEndRendering, true)                                                                     \
	X(vkCmdDraw, true)                                                                             \
	X(vkCmdDrawIndexed, true)                                                                      \
	X(vkCmdDrawIndirect, true)                                                                     \
	X(vkCmdDrawIndexedIndirect, true)                                                              \
	X(vkCmdDrawIndirectCount, true)                                                                \
	X(vkCmdDrawIndexedIndirectCount, true)                                                         \
	X(vkCmdDrawMeshTasksEXT, true)                                                                 \
	X(vkCmdDrawMeshTasksIndirectEXT, true)                                                         \
	X(vkCmdDispatch, true)                                                                         \
	X(vkCmdDispatchBase, true)                                                                     \
	X(vkCmdDispatchIndirect, true)                                                                 \
	X(vkCmdFillBuffer, false)                                                                      \
	X(vkCmdWriteTimestamp, false)                                                                  \
	X(vkCmdWriteTimestamp2, false)                                                                 \
	X(vkCmdResetQueryPool, false)                                                                  \
	X(vkCmdBeginQuery, false)                                                                      \
	X(vkCmdEndQuery, false)                                                                        \
	X(vkCmdEndConditionalRenderingEXT, false)                                                      \
	X(vkCmdSetCullMode, false)                                                                     \
	X(vkCmdSetFrontFace, false)                                                                    \
	X(vkCmdSetLineWidth, false)                                                                    \
	X(vkCmdSetDepthBias, false)                                                                    \
	X(vkCmdSetDepthBiasEnable, false)                                                              \
	X(vkCmdSetDepthBounds, false)                                                                  \
	X(vkCmdSetDepthBoundsTestEnable, false)                                                        \
	X(vkCmdSetDepthTestEnable, false)                                                              \
	X(vkCmdSetDepthWriteEnable, false)                                                             \
	X(vkCmdSetDepthCompareOp, false)                                                               \
	X(vkCmdSetStencilTestEnable, false)                                                            \
	X(vkCmdSetStencilOp, false)                                                                    \
	X(vkCmdSetStencilCompareMask, false)                                                           \
	X(vkCmdSetStencilWriteMask, false)                                                             \
	X(vkCmdSetStencilReference, false)                                                             \
	X(vkCmdSetAttachmentFeedbackLoopEnableEXT, false)                                              \
	X(vkCmdSetCheckpointNV, false)                                                                 \
	X(vkCmdEndDebugUtilsLabelEXT, false)

// Pool calls: the worker may be recording into a buffer of the pool.
#define KYTY_RECORD_POOL_HOOKS(X)                                                                  \
	X(vkAllocateCommandBuffers)                                                                    \
	X(vkFreeCommandBuffers)                                                                        \
	X(vkResetCommandPool)                                                                          \
	X(vkDestroyCommandPool)

// Objects a recorded command may still name.
#define KYTY_RECORD_DESTROY_HOOKS(X)                                                               \
	X(vkDestroyBuffer)                                                                             \
	X(vkDestroyImage)                                                                              \
	X(vkDestroyImageView)                                                                          \
	X(vkDestroyBufferView)                                                                         \
	X(vkDestroySampler)                                                                            \
	X(vkDestroyPipeline)                                                                           \
	X(vkDestroyPipelineLayout)                                                                     \
	X(vkDestroyDescriptorSetLayout)                                                                \
	X(vkDestroyDescriptorPool)                                                                     \
	X(vkResetDescriptorPool)                                                                       \
	X(vkFreeDescriptorSets)                                                                        \
	X(vkFreeMemory)                                                                                \
	X(vkDestroyQueryPool)                                                                          \
	X(vkDestroyAccelerationStructureKHR)

#include "graphics/host_gpu/renderer/commandRecorderFallbacks.inc"

// The driver's functions, as the dispatcher held them before Install.
struct RealFunctions {
#define KYTY_DECLARE_REAL(name) PFN_##name name = nullptr;
	KYTY_RECORD_CUSTOM_HOOKS(KYTY_DECLARE_REAL)
#undef KYTY_DECLARE_REAL
};
RealFunctions g_real;
// The hook of vkCmdBindPipeline has its own copy.
PFN_vkCmdBindPipeline g_real_bind_pipeline = nullptr;
// Real vkResetCommandPool before DrainHook wraps it, for in-order ring packets.
PFN_vkResetCommandPool g_real_reset_command_pool = nullptr;

// --- Commands of one call shape.

template <typename Tag, bool EndsBatch, typename Fn>
struct PodHook;

template <typename Tag, bool EndsBatch, typename... A>
struct PodHook<Tag, EndsBatch, void(VKAPI_PTR*)(VkCommandBuffer, A...)> {
	static inline void(VKAPI_PTR* real)(VkCommandBuffer, A...) = nullptr;

	static void VKAPI_PTR Call(VkCommandBuffer buffer, A... args) {
		if (IsRouted(buffer)) {
			Packet packet(0);
			packet.Commit([=] { real(buffer, args...); });
			if constexpr (EndsBatch) {
				PublishBatch();
			}
			return;
		}
		real(buffer, args...);
	}
};

// Any other vkCmd*: after what the ring holds.
template <typename Tag, typename Fn>
struct FallbackHook;

template <typename Tag, typename R, typename... A>
struct FallbackHook<Tag, R(VKAPI_PTR*)(VkCommandBuffer, A...)> {
	static inline R(VKAPI_PTR* real)(VkCommandBuffer, A...) = nullptr;
	static inline std::atomic<uint64_t> hits {0};

	static R VKAPI_PTR Call(VkCommandBuffer buffer, A... args) {
		if (IsRouted(buffer)) {
			hits.fetch_add(1, std::memory_order_relaxed);
			g_recorder->Drain(Reason::Fallback);
		}
		return real(buffer, args...);
	}
};

// Pool and destroy calls: after what the ring holds.
template <typename Tag, Reason Why, typename Fn>
struct DrainHook;

template <typename Tag, Reason Why, typename R, typename... A>
struct DrainHook<Tag, Why, R(VKAPI_PTR*)(A...)> {
	static inline R(VKAPI_PTR* real)(A...) = nullptr;

	static R VKAPI_PTR Call(A... args) {
		g_recorder->DrainForObjects(Why);
		return real(args...);
	}
};

// --- Command buffer life cycle.

VkResult VKAPI_PTR Hook_vkBeginCommandBuffer(VkCommandBuffer buffer, const VkCommandBufferBeginInfo* info) {
	if (IsRouted(buffer)) {
		// The buffer was routed before it was begun (the worker owns the pool while it records the previous buffers): the
		// begin is a packet. A primary buffer has no inheritance info.
		if (info != nullptr && info->pNext == nullptr && info->pInheritanceInfo == nullptr) {
			const VkCommandBufferBeginInfo copy = *info;
			Packet                         packet(0);
			packet.Commit([=] {
				const VkResult result = g_real.vkBeginCommandBuffer(buffer, &copy);
				EXIT_NOT_IMPLEMENTED(result != VK_SUCCESS);
			});
			return VK_SUCCESS;
		}
		g_recorder->Drain(Reason::Fallback);
	}
	return g_real.vkBeginCommandBuffer(buffer, info);
}

// Commands recorded after the end (invalid for Vulkan anyway) are not routed. The end is a packet (the worker ends the
// buffer and then submits it, see EnqueueSubmit); the caller does not wait, and a failure ends the emulator on the worker.
VkResult VKAPI_PTR Hook_vkEndCommandBuffer(VkCommandBuffer buffer) {
	if (IsRouted(buffer)) {
		Packet packet(0);
		packet.Commit([=] {
			const VkResult result = g_real.vkEndCommandBuffer(buffer);
			EXIT_NOT_IMPLEMENTED(result != VK_SUCCESS);
		});
		(buffer == g_routed.load(std::memory_order_relaxed) ? g_routed : g_routed_beside)
		    .store(nullptr, std::memory_order_release);
		return VK_SUCCESS;
	}
	return g_real.vkEndCommandBuffer(buffer);
}

VkResult VKAPI_PTR Hook_vkResetCommandBuffer(VkCommandBuffer buffer, VkCommandBufferResetFlags flags) {
	if (IsRouted(buffer)) {
		g_recorder->Drain(Reason::Fallback);
	}
	return g_real.vkResetCommandBuffer(buffer, flags);
}

// --- Barriers.

void VKAPI_PTR Hook_vkCmdPipelineBarrier(VkCommandBuffer buffer, VkPipelineStageFlags src,
                                         VkPipelineStageFlags dst, VkDependencyFlags flags,
                                         uint32_t memory_count, const VkMemoryBarrier* memory,
                                         uint32_t buffer_count, const VkBufferMemoryBarrier* buffers,
                                         uint32_t image_count, const VkImageMemoryBarrier* images) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<VkMemoryBarrier>(memory_count) +
		                     ArrayBytes<VkBufferMemoryBarrier>(buffer_count) +
		                     ArrayBytes<VkImageMemoryBarrier>(image_count);
		if (Fits(bytes) && NoNext(memory, memory_count) && NoNext(buffers, buffer_count) &&
		    NoNext(images, image_count)) {
			Packet      packet(bytes);
			const auto* m = packet.Copy(memory, memory_count);
			const auto* b = packet.Copy(buffers, buffer_count);
			const auto* i = packet.Copy(images, image_count);
			packet.Commit([=] {
				g_real.vkCmdPipelineBarrier(buffer, src, dst, flags, memory_count, m, buffer_count, b,
				                            image_count, i);
			});
			return;
		}
		Unsupported();
	}
	g_real.vkCmdPipelineBarrier(buffer, src, dst, flags, memory_count, memory, buffer_count, buffers,
	                            image_count, images);
}

void VKAPI_PTR Hook_vkCmdPipelineBarrier2(VkCommandBuffer buffer, const VkDependencyInfo* info) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<VkDependencyInfo>(1) +
		                     ArrayBytes<VkMemoryBarrier2>(info->memoryBarrierCount) +
		                     ArrayBytes<VkBufferMemoryBarrier2>(info->bufferMemoryBarrierCount) +
		                     ArrayBytes<VkImageMemoryBarrier2>(info->imageMemoryBarrierCount);
		if (info->pNext == nullptr && Fits(bytes) &&
		    NoNext(info->pMemoryBarriers, info->memoryBarrierCount) &&
		    NoNext(info->pBufferMemoryBarriers, info->bufferMemoryBarrierCount) &&
		    NoNext(info->pImageMemoryBarriers, info->imageMemoryBarrierCount)) {
			Packet packet(bytes);
			auto*  copy             = packet.Copy(info, 1);
			copy->pMemoryBarriers   = packet.Copy(info->pMemoryBarriers, info->memoryBarrierCount);
			copy->pBufferMemoryBarriers =
			    packet.Copy(info->pBufferMemoryBarriers, info->bufferMemoryBarrierCount);
			copy->pImageMemoryBarriers =
			    packet.Copy(info->pImageMemoryBarriers, info->imageMemoryBarrierCount);
			packet.Commit([=] { g_real.vkCmdPipelineBarrier2(buffer, copy); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdPipelineBarrier2(buffer, info);
}

// --- Bindings.

void VKAPI_PTR Hook_vkCmdBindDescriptorSets(VkCommandBuffer buffer, VkPipelineBindPoint point,
                                            VkPipelineLayout layout, uint32_t first, uint32_t count,
                                            const VkDescriptorSet* sets, uint32_t dynamic_count,
                                            const uint32_t* dynamic_offsets) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<VkDescriptorSet>(count) + ArrayBytes<uint32_t>(dynamic_count);
		if (Fits(bytes)) {
			Packet      packet(bytes);
			const auto* s = packet.Copy(sets, count);
			const auto* d = packet.Copy(dynamic_offsets, dynamic_count);
			packet.Commit([=] {
				g_real.vkCmdBindDescriptorSets(buffer, point, layout, first, count, s, dynamic_count, d);
			});
			return;
		}
		Unsupported();
	}
	g_real.vkCmdBindDescriptorSets(buffer, point, layout, first, count, sets, dynamic_count,
	                               dynamic_offsets);
}

// The array of a descriptor write that the descriptor type reads (Vulkan ignores the other two
// pointers, and they may hold anything). False: a type or a pNext chain that is not copied.
[[nodiscard]] bool WritesBytes(uint32_t count, const VkWriteDescriptorSet* writes, size_t& bytes) {
	bytes = ArrayBytes<VkWriteDescriptorSet>(count);
	for (uint32_t i = 0; i < count; ++i) {
		const auto& write = writes[i];
		if (write.pNext != nullptr) {
			return false;
		}
		switch (write.descriptorType) {
			case VK_DESCRIPTOR_TYPE_SAMPLER:
			case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
			case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
			case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
			case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
				bytes += ArrayBytes<VkDescriptorImageInfo>(write.descriptorCount);
				break;
			case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
			case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
				bytes += ArrayBytes<VkBufferView>(write.descriptorCount);
				break;
			case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
			case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
			case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
			case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
				bytes += ArrayBytes<VkDescriptorBufferInfo>(write.descriptorCount);
				break;
			default: return false;
		}
	}
	return true;
}

// Copies the writes and the arrays they read (sized by WritesBytes).
[[nodiscard]] VkWriteDescriptorSet* CopyWrites(Packet& packet, uint32_t count,
                                               const VkWriteDescriptorSet* writes) {
	auto* copies = packet.Copy(writes, count);
	for (uint32_t i = 0; i < count; ++i) {
		const auto& write        = writes[i];
		auto&       copy         = copies[i];
		copy.pImageInfo          = nullptr;
		copy.pBufferInfo         = nullptr;
		copy.pTexelBufferView    = nullptr;
		switch (write.descriptorType) {
			case VK_DESCRIPTOR_TYPE_SAMPLER:
			case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
			case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
			case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
			case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
				copy.pImageInfo = packet.Copy(write.pImageInfo, write.descriptorCount);
				break;
			case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
			case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
				copy.pTexelBufferView = packet.Copy(write.pTexelBufferView, write.descriptorCount);
				break;
			default: // WritesBytes accepted nothing else: the buffer types.
				copy.pBufferInfo = packet.Copy(write.pBufferInfo, write.descriptorCount);
				break;
		}
	}
	return copies;
}

void VKAPI_PTR Hook_vkCmdPushDescriptorSetKHR(VkCommandBuffer buffer, VkPipelineBindPoint point,
                                              VkPipelineLayout layout, uint32_t set, uint32_t count,
                                              const VkWriteDescriptorSet* writes) {
	if (IsRouted(buffer)) {
		size_t bytes = 0;
		if (WritesBytes(count, writes, bytes) && Fits(bytes)) {
			Packet packet(bytes);
			const auto* copies = CopyWrites(packet, count, writes);
			packet.Commit(
			    [=] { g_real.vkCmdPushDescriptorSetKHR(buffer, point, layout, set, count, copies); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdPushDescriptorSetKHR(buffer, point, layout, set, count, writes);
}

void VKAPI_PTR Hook_vkCmdPushConstants(VkCommandBuffer buffer, VkPipelineLayout layout,
                                       VkShaderStageFlags stages, uint32_t offset, uint32_t size,
                                       const void* values) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<uint8_t>(size);
		if (Fits(bytes)) {
			Packet      packet(bytes);
			const auto* data = packet.Copy(static_cast<const uint8_t*>(values), size);
			packet.Commit([=] { g_real.vkCmdPushConstants(buffer, layout, stages, offset, size, data); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdPushConstants(buffer, layout, stages, offset, size, values);
}

// vkCmdUpdateBuffer (at most 64 KiB of data, Vulkan) is copied into a packet like vkCmdPushConstants, instead of draining
// the ring and being made directly. The recording thread makes the same call with the same bytes in the same place of
// the buffer.
void VKAPI_PTR Hook_vkCmdUpdateBuffer(VkCommandBuffer buffer, VkBuffer destination, VkDeviceSize offset,
                                      VkDeviceSize size, const void* data) {
	if (IsRouted(buffer)) {
		if (size <= 65536u) {
			const size_t bytes = ArrayBytes<uint8_t>(static_cast<uint32_t>(size));
			if (Fits(bytes)) {
				Packet      packet(bytes);
				const auto* copy = packet.Copy(static_cast<const uint8_t*>(data), static_cast<uint32_t>(size));
				packet.Commit([=] { g_real.vkCmdUpdateBuffer(buffer, destination, offset, size, copy); });
				return;
			}
		}
		Unsupported();
	}
	g_real.vkCmdUpdateBuffer(buffer, destination, offset, size, data);
}

void VKAPI_PTR Hook_vkCmdBindVertexBuffers2(VkCommandBuffer buffer, uint32_t first, uint32_t count,
                                            const VkBuffer* buffers, const VkDeviceSize* offsets,
                                            const VkDeviceSize* sizes, const VkDeviceSize* strides) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<VkBuffer>(count) + 3u * ArrayBytes<VkDeviceSize>(count);
		if (Fits(bytes)) {
			Packet      packet(bytes);
			const auto* b  = packet.Copy(buffers, count);
			const auto* o  = packet.Copy(offsets, count);
			const auto* sz = packet.Copy(sizes, count); // Null: whole buffers.
			const auto* st = packet.Copy(strides, count); // Null: the pipeline's strides.
			packet.Commit([=] { g_real.vkCmdBindVertexBuffers2(buffer, first, count, b, o, sz, st); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdBindVertexBuffers2(buffer, first, count, buffers, offsets, sizes, strides);
}

// --- Rendering.

void VKAPI_PTR Hook_vkCmdBeginRendering(VkCommandBuffer buffer, const VkRenderingInfo* info) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<VkRenderingInfo>(1) +
		                     ArrayBytes<VkRenderingAttachmentInfo>(info->colorAttachmentCount) +
		                     2u * ArrayBytes<VkRenderingAttachmentInfo>(1);
		if (info->pNext == nullptr && Fits(bytes) &&
		    NoNext(info->pColorAttachments, info->colorAttachmentCount) &&
		    NoNext(info->pDepthAttachment, 1) && NoNext(info->pStencilAttachment, 1)) {
			Packet packet(bytes);
			auto*  copy              = packet.Copy(info, 1);
			copy->pColorAttachments  = packet.Copy(info->pColorAttachments, info->colorAttachmentCount);
			copy->pDepthAttachment   = packet.Copy(info->pDepthAttachment, 1);
			copy->pStencilAttachment = packet.Copy(info->pStencilAttachment, 1);
			packet.Commit([=] { g_real.vkCmdBeginRendering(buffer, copy); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdBeginRendering(buffer, info);
}

void VKAPI_PTR Hook_vkCmdBeginConditionalRenderingEXT(
    VkCommandBuffer buffer, const VkConditionalRenderingBeginInfoEXT* info) {
	if (IsRouted(buffer)) {
		if (info->pNext == nullptr) {
			Packet      packet(ArrayBytes<VkConditionalRenderingBeginInfoEXT>(1));
			const auto* copy = packet.Copy(info, 1);
			packet.Commit([=] { g_real.vkCmdBeginConditionalRenderingEXT(buffer, copy); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdBeginConditionalRenderingEXT(buffer, info);
}

// --- Copies, clears and blits.

void VKAPI_PTR Hook_vkCmdCopyBuffer(VkCommandBuffer buffer, VkBuffer source, VkBuffer target,
                                    uint32_t count, const VkBufferCopy* regions) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<VkBufferCopy>(count);
		if (Fits(bytes)) {
			Packet      packet(bytes);
			const auto* r = packet.Copy(regions, count);
			packet.Commit([=] { g_real.vkCmdCopyBuffer(buffer, source, target, count, r); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdCopyBuffer(buffer, source, target, count, regions);
}

void VKAPI_PTR Hook_vkCmdCopyImage(VkCommandBuffer buffer, VkImage source, VkImageLayout source_layout,
                                   VkImage target, VkImageLayout target_layout, uint32_t count,
                                   const VkImageCopy* regions) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<VkImageCopy>(count);
		if (Fits(bytes)) {
			Packet      packet(bytes);
			const auto* r = packet.Copy(regions, count);
			packet.Commit([=] {
				g_real.vkCmdCopyImage(buffer, source, source_layout, target, target_layout, count, r);
			});
			return;
		}
		Unsupported();
	}
	g_real.vkCmdCopyImage(buffer, source, source_layout, target, target_layout, count, regions);
}

void VKAPI_PTR Hook_vkCmdCopyBufferToImage(VkCommandBuffer buffer, VkBuffer source, VkImage target,
                                           VkImageLayout layout, uint32_t count,
                                           const VkBufferImageCopy* regions) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<VkBufferImageCopy>(count);
		if (Fits(bytes)) {
			Packet      packet(bytes);
			const auto* r = packet.Copy(regions, count);
			packet.Commit([=] { g_real.vkCmdCopyBufferToImage(buffer, source, target, layout, count, r); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdCopyBufferToImage(buffer, source, target, layout, count, regions);
}

void VKAPI_PTR Hook_vkCmdCopyImageToBuffer(VkCommandBuffer buffer, VkImage source, VkImageLayout layout,
                                           VkBuffer target, uint32_t count,
                                           const VkBufferImageCopy* regions) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<VkBufferImageCopy>(count);
		if (Fits(bytes)) {
			Packet      packet(bytes);
			const auto* r = packet.Copy(regions, count);
			packet.Commit([=] { g_real.vkCmdCopyImageToBuffer(buffer, source, layout, target, count, r); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdCopyImageToBuffer(buffer, source, layout, target, count, regions);
}

void VKAPI_PTR Hook_vkCmdResolveImage(VkCommandBuffer buffer, VkImage source,
                                      VkImageLayout source_layout, VkImage target,
                                      VkImageLayout target_layout, uint32_t count,
                                      const VkImageResolve* regions) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<VkImageResolve>(count);
		if (Fits(bytes)) {
			Packet      packet(bytes);
			const auto* r = packet.Copy(regions, count);
			packet.Commit([=] {
				g_real.vkCmdResolveImage(buffer, source, source_layout, target, target_layout, count, r);
			});
			return;
		}
		Unsupported();
	}
	g_real.vkCmdResolveImage(buffer, source, source_layout, target, target_layout, count, regions);
}

void VKAPI_PTR Hook_vkCmdBlitImage(VkCommandBuffer buffer, VkImage source, VkImageLayout source_layout,
                                   VkImage target, VkImageLayout target_layout, uint32_t count,
                                   const VkImageBlit* regions, VkFilter filter) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<VkImageBlit>(count);
		if (Fits(bytes)) {
			Packet      packet(bytes);
			const auto* r = packet.Copy(regions, count);
			packet.Commit([=] {
				g_real.vkCmdBlitImage(buffer, source, source_layout, target, target_layout, count, r,
				                      filter);
			});
			return;
		}
		Unsupported();
	}
	g_real.vkCmdBlitImage(buffer, source, source_layout, target, target_layout, count, regions, filter);
}

void VKAPI_PTR Hook_vkCmdClearColorImage(VkCommandBuffer buffer, VkImage image, VkImageLayout layout,
                                         const VkClearColorValue* color, uint32_t count,
                                         const VkImageSubresourceRange* ranges) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<VkClearColorValue>(1) + ArrayBytes<VkImageSubresourceRange>(count);
		if (Fits(bytes)) {
			Packet      packet(bytes);
			const auto* c = packet.Copy(color, 1);
			const auto* r = packet.Copy(ranges, count);
			packet.Commit([=] { g_real.vkCmdClearColorImage(buffer, image, layout, c, count, r); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdClearColorImage(buffer, image, layout, color, count, ranges);
}

void VKAPI_PTR Hook_vkCmdClearDepthStencilImage(VkCommandBuffer buffer, VkImage image,
                                                VkImageLayout layout,
                                                const VkClearDepthStencilValue* value,
                                                uint32_t count, const VkImageSubresourceRange* ranges) {
	if (IsRouted(buffer)) {
		const size_t bytes =
		    ArrayBytes<VkClearDepthStencilValue>(1) + ArrayBytes<VkImageSubresourceRange>(count);
		if (Fits(bytes)) {
			Packet      packet(bytes);
			const auto* v = packet.Copy(value, 1);
			const auto* r = packet.Copy(ranges, count);
			packet.Commit([=] { g_real.vkCmdClearDepthStencilImage(buffer, image, layout, v, count, r); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdClearDepthStencilImage(buffer, image, layout, value, count, ranges);
}

void VKAPI_PTR Hook_vkCmdClearAttachments(VkCommandBuffer buffer, uint32_t attachment_count,
                                          const VkClearAttachment* attachments, uint32_t rect_count,
                                          const VkClearRect* rects) {
	if (IsRouted(buffer)) {
		const size_t bytes =
		    ArrayBytes<VkClearAttachment>(attachment_count) + ArrayBytes<VkClearRect>(rect_count);
		if (Fits(bytes)) {
			Packet      packet(bytes);
			const auto* a = packet.Copy(attachments, attachment_count);
			const auto* r = packet.Copy(rects, rect_count);
			packet.Commit([=] { g_real.vkCmdClearAttachments(buffer, attachment_count, a, rect_count, r); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdClearAttachments(buffer, attachment_count, attachments, rect_count, rects);
}

// --- Dynamic state with arrays.

void VKAPI_PTR Hook_vkCmdSetViewport(VkCommandBuffer buffer, uint32_t first, uint32_t count,
                                     const VkViewport* viewports) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<VkViewport>(count);
		if (Fits(bytes)) {
			Packet      packet(bytes);
			const auto* v = packet.Copy(viewports, count);
			packet.Commit([=] { g_real.vkCmdSetViewport(buffer, first, count, v); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdSetViewport(buffer, first, count, viewports);
}

void VKAPI_PTR Hook_vkCmdSetViewportWithCount(VkCommandBuffer buffer, uint32_t count,
                                              const VkViewport* viewports) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<VkViewport>(count);
		if (Fits(bytes)) {
			Packet      packet(bytes);
			const auto* v = packet.Copy(viewports, count);
			packet.Commit([=] { g_real.vkCmdSetViewportWithCount(buffer, count, v); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdSetViewportWithCount(buffer, count, viewports);
}

void VKAPI_PTR Hook_vkCmdSetScissor(VkCommandBuffer buffer, uint32_t first, uint32_t count,
                                    const VkRect2D* scissors) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<VkRect2D>(count);
		if (Fits(bytes)) {
			Packet      packet(bytes);
			const auto* s = packet.Copy(scissors, count);
			packet.Commit([=] { g_real.vkCmdSetScissor(buffer, first, count, s); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdSetScissor(buffer, first, count, scissors);
}

void VKAPI_PTR Hook_vkCmdSetScissorWithCount(VkCommandBuffer buffer, uint32_t count,
                                             const VkRect2D* scissors) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<VkRect2D>(count);
		if (Fits(bytes)) {
			Packet      packet(bytes);
			const auto* s = packet.Copy(scissors, count);
			packet.Commit([=] { g_real.vkCmdSetScissorWithCount(buffer, count, s); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdSetScissorWithCount(buffer, count, scissors);
}

void VKAPI_PTR Hook_vkCmdSetBlendConstants(VkCommandBuffer buffer, const float constants[4]) {
	if (IsRouted(buffer)) {
		const float c0 = constants[0];
		const float c1 = constants[1];
		const float c2 = constants[2];
		const float c3 = constants[3];
		Packet      packet(0);
		packet.Commit([=] {
			const float values[4] = {c0, c1, c2, c3};
			g_real.vkCmdSetBlendConstants(buffer, values);
		});
		return;
	}
	g_real.vkCmdSetBlendConstants(buffer, constants);
}

void VKAPI_PTR Hook_vkCmdSetColorWriteEnableEXT(VkCommandBuffer buffer, uint32_t count,
                                                const VkBool32* enables) {
	if (IsRouted(buffer)) {
		const size_t bytes = ArrayBytes<VkBool32>(count);
		if (Fits(bytes)) {
			Packet      packet(bytes);
			const auto* e = packet.Copy(enables, count);
			packet.Commit([=] { g_real.vkCmdSetColorWriteEnableEXT(buffer, count, e); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdSetColorWriteEnableEXT(buffer, count, enables);
}

// --- Labels (KYTY_GPU_LABELS): one pair for each draw and dispatch.

void VKAPI_PTR Hook_vkCmdBeginDebugUtilsLabelEXT(VkCommandBuffer             buffer,
                                                 const VkDebugUtilsLabelEXT* label) {
	if (IsRouted(buffer)) {
		const auto   length = static_cast<uint32_t>(std::strlen(label->pLabelName) + 1u);
		const size_t bytes  = ArrayBytes<VkDebugUtilsLabelEXT>(1) + ArrayBytes<char>(length);
		if (label->pNext == nullptr && Fits(bytes)) {
			Packet packet(bytes);
			auto*  copy      = packet.Copy(label, 1);
			copy->pLabelName = packet.Copy(label->pLabelName, length);
			packet.Commit([=] { g_real.vkCmdBeginDebugUtilsLabelEXT(buffer, copy); });
			return;
		}
		Unsupported();
	}
	g_real.vkCmdBeginDebugUtilsLabelEXT(buffer, label);
}

// ---- Install.

} // namespace

namespace detail {

void DrainBeforeDestroySlow() {
	g_recorder->DrainForObjects(Reason::Destroy);
}

} // namespace detail

FinishedWork::FinishedWork(bool finished): m_outer(t_finished_work) {
	t_finished_work |= finished;
}

FinishedWork::~FinishedWork() {
	t_finished_work = m_outer;
}

void Install() {
	EXIT_IF(detail::g_active);
	if (g_recorder == nullptr) {
		g_recorder = new Recorder(); // Kept for the process, as the hooks are.
	}
	auto& d = VULKAN_HPP_DEFAULT_DISPATCHER;
	// Another device loads the dispatcher again, which removes the hooks.
	if (d.vkEndCommandBuffer != Hook_vkEndCommandBuffer) {
		g_recorder->ClearFallbacks();

#define KYTY_INSTALL_CUSTOM_HOOK(name)                                                             \
	g_real.name = d.name;                                                                          \
	if (d.name != nullptr) {                                                                       \
		d.name = Hook_##name;                                                                      \
	}
		KYTY_RECORD_CUSTOM_HOOKS(KYTY_INSTALL_CUSTOM_HOOK)
#undef KYTY_INSTALL_CUSTOM_HOOK

		g_real_bind_pipeline      = d.vkCmdBindPipeline;
		g_real_reset_command_pool = d.vkResetCommandPool;
#define KYTY_INSTALL_POD_HOOK(name, ends_batch)                                                    \
	if (d.name != nullptr) {                                                                       \
		struct Tag {};                                                                             \
		using Hook = PodHook<Tag, ends_batch, decltype(d.name)>;                                   \
		Hook::real = d.name;                                                                       \
		d.name     = Hook::Call;                                                                   \
	}
		KYTY_RECORD_POD_HOOKS(KYTY_INSTALL_POD_HOOK)
#undef KYTY_INSTALL_POD_HOOK

#define KYTY_INSTALL_DRAIN_HOOK(name, reason)                                                      \
	if (d.name != nullptr) {                                                                       \
		struct Tag {};                                                                             \
		using Hook = DrainHook<Tag, reason, decltype(d.name)>;                                     \
		Hook::real = d.name;                                                                       \
		d.name     = Hook::Call;                                                                   \
	}
#define KYTY_INSTALL_POOL_HOOK(name)    KYTY_INSTALL_DRAIN_HOOK(name, Reason::Pool)
#define KYTY_INSTALL_DESTROY_HOOK(name) KYTY_INSTALL_DRAIN_HOOK(name, Reason::Destroy)
		KYTY_RECORD_POOL_HOOKS(KYTY_INSTALL_POOL_HOOK)
		KYTY_RECORD_DESTROY_HOOKS(KYTY_INSTALL_DESTROY_HOOK)
#undef KYTY_INSTALL_POOL_HOOK
#undef KYTY_INSTALL_DESTROY_HOOK
#undef KYTY_INSTALL_DRAIN_HOOK

#define KYTY_INSTALL_FALLBACK_HOOK(name)                                                           \
	if (d.name != nullptr) {                                                                       \
		struct Tag {};                                                                             \
		using Hook = FallbackHook<Tag, decltype(d.name)>;                                          \
		Hook::real = d.name;                                                                       \
		d.name     = Hook::Call;                                                                   \
		g_recorder->NoteFallback(#name, &Hook::hits);                                              \
	}
		KYTY_RECORD_FALLBACK_HOOKS(KYTY_INSTALL_FALLBACK_HOOK)
#undef KYTY_INSTALL_FALLBACK_HOOK
	}

	g_recorder->Start();
	detail::g_active = true;
}

void Shutdown() {
	if (detail::g_active) {
		detail::g_active = false;
		g_recorder->Stop();
	}
}

void RouteBeside(vk::CommandBuffer buffer) {
	EXIT_IF(g_routed_beside.load(std::memory_order_relaxed) != nullptr);
	g_routed_beside.store(static_cast<VkCommandBuffer>(buffer), std::memory_order_release);
}

void Route(vk::CommandBuffer buffer) {
	if (g_routed.load(std::memory_order_relaxed) != nullptr) {
		// Another renderer's open buffer: its next commands go straight to the driver.
		g_recorder->Drain(Reason::Direct);
	}
	g_routed.store(static_cast<VkCommandBuffer>(buffer), std::memory_order_release);
}

void EnqueueSubmit(void (*submit)(const void* data), const void* data, size_t bytes) {
	const auto  size = static_cast<uint32_t>(bytes);
	Packet      packet(ArrayBytes<uint8_t>(size));
	const auto* copy = packet.Copy(static_cast<const uint8_t*>(data), size);
	packet.Commit([=] {
		submit(copy);
		g_recorder->NoteSubmitted();
	});
	g_recorder->PublishSubmit();
}

void EnqueueSubmit(void (*submit)(const void* data, const vk::CommandBuffer* buffers,
                                  uint32_t count),
                   const void* data, size_t bytes, std::span<const vk::CommandBuffer> buffers) {
	const auto   size       = static_cast<uint32_t>(bytes);
	const auto   count      = static_cast<uint32_t>(buffers.size());
	const size_t array_size = ArrayBytes<uint8_t>(size) + ArrayBytes<vk::CommandBuffer>(count);
	EXIT_IF(!Fits(array_size));
	Packet      packet(array_size);
	const auto* copy    = packet.Copy(static_cast<const uint8_t*>(data), size);
	const auto* cb_copy = packet.Copy(buffers.data(), count);
	packet.Commit([=] {
		submit(copy, cb_copy, count);
		g_recorder->NoteSubmitted();
	});
	g_recorder->PublishSubmit();
}

void ResetCommandPool(vk::Device device, vk::CommandPool pool, vk::CommandPoolResetFlags flags) {
	if (!detail::g_active) {
		const auto result = device.resetCommandPool(pool, flags);
		EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
		return;
	}
	Packet packet(0);
	packet.Commit([native_device = static_cast<VkDevice>(device),
	               native_pool   = static_cast<VkCommandPool>(pool),
	               native_flags  = static_cast<VkCommandPoolResetFlags>(flags)] {
		const VkResult result =
		    g_real_reset_command_pool(native_device, native_pool, native_flags);
		EXIT_NOT_IMPLEMENTED(result != VK_SUCCESS);
	});
}

void BindWhenReady(vk::CommandBuffer buffer, vk::PipelineBindPoint point,
                   VkPipeline (*wait)(const void* pipeline), const void* pipeline) {
	if (!IsRouted(buffer)) {
		buffer.bindPipeline(point, vk::Pipeline {wait(pipeline)});
		return;
	}
	Packet packet(0);
	packet.Commit([native = static_cast<VkCommandBuffer>(buffer),
	               native_point = static_cast<VkPipelineBindPoint>(point), wait, pipeline] {
		g_recorder->NoteAwaitsPipeline(true);
		const auto built = wait(pipeline);
		g_recorder->NoteAwaitsPipeline(false);
		g_real_bind_pipeline(native, native_point, built);
	});
}

// KYTY_RECORD_SET_WRITES, see WriteAndBindSet.
static const bool g_record_set_writes = [] {
	const char* value = std::getenv("KYTY_RECORD_SET_WRITES");
	return value == nullptr || value[0] != '0';
}();

void WriteAndBindSet(vk::Device device, vk::CommandBuffer buffer, vk::PipelineBindPoint point,
                     vk::PipelineLayout layout, vk::DescriptorSet set,
                     std::span<const vk::WriteDescriptorSet> writes) {
	const auto  count  = static_cast<uint32_t>(writes.size());
	const auto* native = reinterpret_cast<const VkWriteDescriptorSet*>(writes.data());
	size_t      bytes  = 0;
	if (g_record_set_writes && IsRouted(buffer) && WritesBytes(count, native, bytes) && Fits(bytes))
	    [[likely]] {
		Packet      packet(bytes);
		const auto* copies = CopyWrites(packet, count, native);
		packet.Commit([native_device = static_cast<VkDevice>(device),
		               native_buffer = static_cast<VkCommandBuffer>(buffer),
		               native_layout = static_cast<VkPipelineLayout>(layout),
		               native_set    = static_cast<VkDescriptorSet>(set),
		               native_point  = static_cast<VkPipelineBindPoint>(point), count, copies] {
			VULKAN_HPP_DEFAULT_DISPATCHER.vkUpdateDescriptorSets(native_device, count, copies, 0, nullptr);
			g_real.vkCmdBindDescriptorSets(native_buffer, native_point, native_layout, 0, 1, &native_set, 0,
			                               nullptr);
		});
		g_recorder->NoteSetWritten();
		return;
	}
	device.updateDescriptorSets(count, writes.data(), 0, nullptr);
	buffer.bindDescriptorSets(point, layout, 0, 1, &set, 0, nullptr);
}

void SyncQueue() {
	if (detail::g_active) {
		g_recorder->SyncSubmits();
	}
}

uint64_t Submits() {
	return detail::g_active ? g_recorder->Submitted() : 0u;
}

void SyncQueue(uint64_t submits) {
	if (detail::g_active) {
		g_recorder->SyncSubmits(submits);
	}
}

void DrainForDirect(vk::CommandBuffer buffer) {
	if (IsRouted(static_cast<VkCommandBuffer>(buffer))) {
		g_recorder->Drain(Reason::Direct);
	}
}

void Print(FILE* out, double seconds, uint64_t frames) {
	if (detail::g_active) {
		g_recorder->Print(out, seconds, frames);
	}
}

} // namespace Libs::Graphics::CommandRecorder
