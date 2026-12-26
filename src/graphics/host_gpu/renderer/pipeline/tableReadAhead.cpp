#include "graphics/host_gpu/renderer/pipeline/tableReadAhead.h"

#include "common/abi.h"
#include "common/assert.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <algorithm>
#include <bitset>
#include <chrono>
#include <cstdlib>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

namespace IR = ShaderRecompiler::IR;

namespace {

using Clock = std::chrono::steady_clock;

// Bounds what one stage, one buffer or one list can cost when the memory holds garbage.
constexpr size_t   MaxStageWords  = size_t {1} << 16u;
constexpr uint64_t MaxListDwords  = uint64_t {1} << 22u;
constexpr uint32_t MaxListBuffers = 4096;
constexpr uint32_t MaxCallDepth   = 8;
// In a list the GPU thread is working on, the helper leaves the next few draws alone: the GPU
// thread would reach them first.
constexpr uint32_t Lead = 4;
// A list the helper left again after fewer stages than this is resumed less and less often.
constexpr uint32_t UsefulResume = 64;
constexpr uint32_t MaxResumeGap = 1024;
// Shaders share the views of a table, of which a scene has a few dozen; tables move to new bases.
constexpr size_t MaxHeaps = 128;
// A shader with this many misses is only tried now and then. A useful result takes back four, so
// only shaders whose results are useless more than four times in five stay there.
constexpr uint32_t MaxMisses     = 32;
constexpr uint32_t MissesPerHit  = 4;
constexpr uint32_t RetryInterval = 16;
// Room a place for results keeps for the next stage.
constexpr size_t MaxKeptWords  = 1024;
constexpr size_t MaxKeptImages = 64;
constexpr size_t MaxKeptRanges = 256;

// KYTY_KEEP_RANGES=1 keeps the list of what was read at its largest size, as before.
bool FreesRanges() {
	static const bool frees = [] {
		const char* env = std::getenv("KYTY_KEEP_RANGES");
		return env == nullptr || env[0] != '1';
	}();
	return frees;
}

// Reading the clock costs about as much as a small comparison.
constexpr uint32_t TimedInterval = 16;

constexpr uint64_t Busy = 1; // A result's key while one thread owns it.

struct GiveUp {}; // Ends the work on a stage.

// Which words of a shader's tables the GPU writes stays the same from draw to draw. KYTY_ASSUME_GPU_WORDS=0:
// what another thread reads for a stage with such words is of no use, as before.
const bool g_assume_gpu_words = [] {
	const char* value = std::getenv("KYTY_ASSUME_GPU_WORDS");
	return value == nullptr || value[0] != '0';
}();

// KYTY_READ_AHEAD_RESUME=0 at start leaves a list for good once the helper left it.
const bool g_resume = [] {
	const char* value = std::getenv("KYTY_READ_AHEAD_RESUME");
	return value == nullptr || value[0] != '0';
}();

uint64_t ElapsedNs(Clock::time_point since) {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - since).count());
}

bool IsDraw(uint32_t opcode) {
	switch (opcode) {
		case Pm4::IT_DRAW_INDIRECT:
		case Pm4::IT_DRAW_INDEX_INDIRECT:
		case Pm4::IT_DRAW_INDIRECT_MULTI:
		case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI:
		case Pm4::IT_DRAW_INDEX_2:
		case Pm4::IT_DRAW_INDEX_OFFSET_2:
		case Pm4::IT_DRAW_INDEX_MULTI_INST:
		case Pm4::IT_DRAW_INDEX_AUTO: return true;
		default: return false;
	}
}

bool IsDispatch(uint32_t opcode) {
	return opcode == Pm4::IT_DISPATCH_DIRECT || opcode == Pm4::IT_DISPATCH_INDIRECT;
}

uint64_t Address(uint32_t low, uint32_t high) {
	return (low & ~3u) | (uint64_t {high} << 32u);
}

uint64_t Mix(uint64_t value) {
	value = (value ^ (value >> 31u)) * 0x9e3779b97f4a7c15ull;
	return value ^ (value >> 29u);
}

void Prefetch([[maybe_unused]] const void* data, [[maybe_unused]] size_t size) {
#if defined(__x86_64__) || defined(_M_X64)
	constexpr size_t MaxBytes = 1024;
	for (size_t offset = 0; offset < std::min(size, MaxBytes); offset += 64u) {
		_mm_prefetch(static_cast<const char*>(data) + offset, _MM_HINT_T0);
	}
#endif
}

// Two results with one key only cost a rejection, since Take compares everything.
uint64_t ResultKey(const uint32_t* packet, ShaderType stage, uint64_t list) {
	return Mix(reinterpret_cast<uint64_t>(packet) ^ (uint64_t {static_cast<uint32_t>(stage)} << 56u) ^
	           Mix(list)) |
	       2u;
}

} // namespace

class TableReadAhead::List: public std::enable_shared_from_this<List> {
public:
	uint32_t                  queue  = 0;
	uint64_t                  serial = 0;
	std::span<const uint32_t> commands;
	// Draw and dispatch packets the helper and the GPU thread have come to.
	std::atomic<uint32_t> seen {0};
	std::atomic<uint32_t> current {0};
	std::atomic_bool      done {false};
	const uint32_t*       packet = nullptr; // GPU thread.
	uint64_t              dwords = 0;       // Helper.
	uint32_t              buffers = 0;      // Helper.
	// Stored last by the helper, which then does not touch the list again until it is resumed.
	std::atomic_bool ended {false};
	// Written by the GPU thread while the helper is through with the list.
	std::vector<std::span<const uint32_t>>     rest;
	std::vector<std::pair<uint32_t, uint32_t>> rest_registers;
	uint64_t                                   rest_dispatch_base = 0;
	// GPU thread: where it was resumed last, and from where on it may be again.
	uint32_t resumed_at = 0, resume_from = 0, resume_gap = 1;
};

struct TableReadAhead::Shader {
	std::atomic<uint64_t>            base {0}; // Written last; a slot keeps its shader.
	std::atomic<const ResourcePlan*> plan {nullptr};
	std::atomic<uint32_t>            user_data_count {0};
	std::atomic_bool                 back_half {false}; // s0:s1 hold the GS user data address.
	std::atomic<uint32_t>            misses {0}; // Of the helper's results, up to MaxMisses.
	std::atomic<uint32_t>            own_misses {0}; // Of what other threads read themselves.
	std::atomic<uint32_t>            skips {0}; // Of the helpers.
	// Flattened words the last materialization of the GPU thread left to the GPU, sorted; see LearnGpuWords.
	std::atomic<const std::vector<uint32_t>*> gpu_words {nullptr};
	uint32_t                                  misfits = 0; // GPU thread: stages with other words, less results used.

	// Any thread. A count lost between two does no harm.
	static void Missed(std::atomic<uint32_t>& misses) {
		const auto now = misses.load(std::memory_order_relaxed);
		misses.store(std::min(now + 1u, MaxMisses), std::memory_order_relaxed);
	}
	static void Hit(std::atomic<uint32_t>& misses) {
		const auto now = misses.load(std::memory_order_relaxed);
		misses.store(now - std::min(now, MissesPerHit), std::memory_order_relaxed);
	}
	void Missed() { Missed(misses); }
	void Hit() { Hit(misses); }
	void Fits() { misfits -= misfits != 0u ? 1u : 0u; }
};

struct TableReadAhead::Result {
	// Helpers only, while they own the slot, which is free again once the list is done.
	std::shared_ptr<List> list;

	const ResourcePlan*      plan   = nullptr;
	Shader*                  shader = nullptr;
	std::array<uint32_t, 40> user_data {};
	uint32_t                 user_data_count = 0;
	uint64_t                 shader_base     = 0;
	std::array<uint32_t, 3>  workgroup_counts {};
	uint64_t                 indirect_args_address = 0;

	struct Heap {
		IR::ImageHeapRequest request;
		uint32_t             image = 0; // request.root in the plan.
		HeapView             view;      // As expected.
	};
	std::vector<Heap> heaps;

	std::vector<Range>    ranges; // In the order read.
	std::vector<uint32_t> words;
	std::vector<uint64_t> assumed; // As Origin's.
	uint32_t              mappings = 0; // From before the first word.
	Snapshot              resources;
	Specialization        specialization;
	uint64_t              specialization_hash = 0;
};

// The shader registers of a queue as its packets set them, and three context registers that tell
// whether a pixel shader runs. What no packet has set yet is not known.
struct TableReadAhead::Registers {
	std::array<uint32_t, Pm4::SH_NUM> value {};
	std::bitset<Pm4::SH_NUM>          known;
	uint64_t                          dispatch_base = 0;
	uint32_t                          target_mask = ~0u, shader_mask = ~0u, depth_control = ~0u;

	void ForgetContext() { target_mask = shader_mask = depth_control = ~0u; }
	void Forget() {
		known.reset();
		ForgetContext();
	}
	void SetShader(uint32_t offset, uint32_t data) {
		if (offset < value.size()) {
			value[offset] = data;
			known.set(offset);
		}
	}
	void SetContext(uint32_t offset, uint32_t data) {
		if (offset == Pm4::CB_TARGET_MASK) target_mask = data;
		if (offset == Pm4::CB_SHADER_MASK) shader_mask = data;
		if (offset == Pm4::DB_SHADER_CONTROL) depth_control = data;
	}
	[[nodiscard]] bool Knows(uint32_t offset, uint32_t count) const {
		for (uint32_t i = 0; i < count; ++i) {
			if (offset + i >= value.size() || !known.test(offset + i)) return false;
		}
		return true;
	}
};

// Reads for the stage at hand and writes down every word.
struct TableReadAhead::Log {
	explicit Log(const Memory& source): memory(source) {}

	const Memory&  memory;
	Result*        result = nullptr;
	const std::vector<uint32_t>* gpu_words = nullptr; // Of the shader at hand.
	bool           failed       = false;
	bool           check_failed = false; // Inside Serve, where nothing can be thrown.
	// Scratch of the walker and the materialization, for every plan.
	ResourcePlan   scratch;
	// Lets the materialization run as a probe, which reports nothing.
	std::vector<std::pair<uint64_t, uint64_t>> missing;

	bool Read(uint64_t address, std::span<uint32_t> values) {
		auto& words = result->words;
		if (failed || values.empty() || words.size() + values.size() > MaxStageWords) [[unlikely]] {
			failed = true;
			return false;
		}
		for (auto rest = values; !rest.empty();) {
			const auto part = rest.first(ReadPart(address, rest.size()));
			if (!memory.read(address, part.data(), part.size_bytes())) [[unlikely]] {
				failed = true;
				return false;
			}
			address += part.size_bytes();
			rest = rest.subspan(part.size());
		}
		words.insert(words.end(), values.begin(), values.end());
		return true;
	}
	// Notes the words up to the end of the page, or all if a word may cross it, and returns how many.
	size_t ReadPart(uint64_t address, size_t count) {
		auto&      ranges  = result->ranges;
		const auto page    = address / TRACKER_PAGE_SIZE;
		const bool aligned = address % 4u == 0;
		if (aligned) [[likely]] {
			count = std::min<uint64_t>(count, ((page + 1u) * TRACKER_PAGE_SIZE - address) / 4u);
		}
		// An older stamp of the page is as good as a new one.
		const bool same = !ranges.empty() && ranges.back().address / TRACKER_PAGE_SIZE == page;
		const auto stamp = !aligned ? 0u : same ? ranges.back().stamp : memory.stamp(address);
		if (same && ranges.back().stamp == stamp &&
		    ranges.back().address + uint64_t {ranges.back().count} * 4u == address) {
			ranges.back().count += static_cast<uint32_t>(count);
		} else {
			ranges.push_back({address, static_cast<uint32_t>(count), stamp});
		}
		return count;
	}

	static inline thread_local Log* t_current = nullptr;

	// An SrtLoadServer. The generated code that calls it cannot be unwound.
	static uint64_t KYTY_SYSV_ABI Serve(uint64_t rip, uint64_t address) {
		uint32_t word = 0;
		if (address < IR::SrtNullPageEnd) {
			return 0;
		}
		try {
			if (const auto* known = t_current->gpu_words;
			    known != nullptr && IR::DeferSrtWalkerLoad(rip, address, known)) {
				t_current->result->assumed.push_back(address);
				return 1; // As ServeSrtWalkerLoad.
			}
			return t_current->Read(address, {&word, 1}) ? word : 0u;
		} catch (const Common::CheckFailed&) {
			t_current->check_failed = true;
		} catch (...) {
		}
		t_current->failed = true;
		return 0;
	}
	// An SrtMemoryReader.
	static bool ReadTable(void*, uint64_t address, std::span<uint32_t> values) {
		return t_current->Read(address, values);
	}
};

struct TableReadAhead::Reader {
	explicit Reader(const Memory& memory): log(memory) {}

	Log    log;
	Result result;
};

struct TableReadAhead::Helper {
	explicit Helper(const Memory& memory): log(memory) {}

	// Its thread only.
	Log       log;
	Registers resumed; // For resumed lists.
	uint32_t  last_slot = 0;

	std::deque<std::shared_ptr<List>> lists; // Under m_mutex, as is the wait.
	std::condition_variable_any       ready;
	std::jthread                      thread;
};

uint32_t TableReadAhead::HelpersWanted() {
	const char* value = std::getenv("KYTY_READ_AHEAD_HELPERS");
	return value != nullptr && std::atoi(value) == 1 ? 1u : MaxHelpers;
}

TableReadAhead::TableReadAhead(const Memory& memory, bool check, std::shared_mutex* readers, uint32_t helpers)
    : m_memory(memory), m_check(check), m_shaders(std::make_unique<Shader[]>(ShaderSlots)),
      m_keys(std::make_unique<std::atomic<uint64_t>[]>(ResultSlots)),
      m_results(std::make_unique<Result[]>(ResultSlots)),
      m_next(std::make_unique<std::atomic<uint32_t>[]>(ResultSlots)), m_readers(readers),
      m_registers(std::make_unique<Registers[]>(QueueCount)) {
	EXIT_IF(helpers == 0 || helpers > MaxHelpers);
	for (uint32_t i = 0; i < helpers; ++i) {
		auto& helper  = *(m_helpers[i] = std::make_unique<Helper>(m_memory));
		helper.thread = std::jthread([this, &helper](const std::stop_token& stop) { Run(helper, stop); });
	}
}

TableReadAhead::~TableReadAhead() {
	Stop();
}

void TableReadAhead::Stop() {
	{
		std::scoped_lock lock(m_mutex);
		m_stopped = true;
		for (const auto& helper: m_helpers) {
			if (helper != nullptr) helper->lists.clear();
		}
	}
	// Told before either is waited for.
	for (const auto& helper: m_helpers) {
		if (helper != nullptr) helper->thread.request_stop();
	}
	for (const auto& helper: m_helpers) {
		if (helper != nullptr) helper->thread = {};
	}
}

// A queue's registers go on from list to list, so all its lists have the same helper.
TableReadAhead::Helper& TableReadAhead::HelperOf(uint32_t queue) const {
	return *m_helpers[queue != 0 && m_helpers[1] != nullptr ? 1u : 0u];
}

std::shared_ptr<TableReadAhead::List> TableReadAhead::Submit(uint32_t                  queue,
                                                             std::span<const uint32_t> commands) {
	auto list      = std::make_shared<List>();
	list->queue    = queue;
	list->commands = commands;
	{
		std::scoped_lock lock(m_mutex);
		if (m_stopped || queue >= QueueCount) {
			return nullptr;
		}
		list->serial = ++m_serial;
		HelperOf(queue).lists.push_back(list);
	}
	HelperOf(queue).ready.notify_one();
	return list;
}

// ---- GPU thread

// As ImageHeap::Acquire: views are shared by all requests that probe the same places, however large
// the table is.
TableReadAhead::HeapView::HeapView(const IR::ImageHeapRequest& request)
    : base(request.base), size(request.size & ~uint64_t {3}), step(request.step),
      root(IR::ImageHeapResource(*request.root, 0u)) {
	const auto probes = step != 0 && size >= request.first + 4u ? (size - request.first - 4u) / step + 1u : 0u;
	limit             = request.count < probes ? request.count : UINT64_MAX;
	first             = limit == UINT64_MAX && step != 0 ? request.first % step : request.first;
}

bool TableReadAhead::HeapView::SamePlaces(const HeapView& other) const {
	return step == other.step && first == other.first && limit == other.limit && root == other.root;
}

bool TableReadAhead::Observer::Acquire(const IR::ImageHeapRequest& request, IR::ImageHeapView& view) {
	if (!source->Acquire(request, view)) [[unlikely]] {
		return false;
	}
	HeapView now {request};
	auto&    heaps = owner.m_heaps;
	// Only this thread changes the list, so it may look without the lock.
	const auto known = std::ranges::find_if(
	    heaps, [&](const auto& heap) { return heap.base == now.base && heap.SamePlaces(now); });
	if (known != heaps.end() && known->size == now.size && std::ranges::equal(known->kinds, view.kinds)) [[likely]] {
		return true;
	}
	if (const std::unique_lock lock {owner.m_heap_mutex, std::try_to_lock}; lock) {
		now.kinds.assign(view.kinds.begin(), view.kinds.end());
		if (known != heaps.end()) {
			heaps.erase(known);
		} else if (heaps.size() == MaxHeaps) {
			heaps.erase(heaps.begin());
		}
		heaps.push_back(std::move(now));
	}
	return true;
}

// The heaps themselves stay the GPU thread's work: they follow GPU writes and keep what the draw
// needs. A result only holds if every view has the kinds the helper expected. Then nothing but three
// words of the shader's input depends on the view: how many slots there are, and where.
bool TableReadAhead::AcquireHeaps(Result& result, const ResourcePlan& plan, const SrtRuntime& runtime) {
	return std::ranges::all_of(result.heaps, [&](const Result::Heap& heap) {
		auto request = heap.request;
		request.root = &plan.info.images[heap.image];
		IR::ImageHeapView view;
		if (runtime.image_heap == nullptr || !runtime.image_heap->Acquire(request, view) ||
		    view.slot_count == 0u || !std::ranges::equal(view.kinds, heap.view.kinds)) [[unlikely]] {
			return false;
		}
		if (!view.kinds.empty()) [[likely]] {
			// As MaterializeResources stores them.
			const auto words = std::span(result.resources.flattened_srt)
			                       .subspan(result.specialization.images[heap.image].indirect_mapping_offset, 3u);
			words[0] = view.slot_count;
			words[1] = static_cast<uint32_t>(view.slots);
			words[2] = static_cast<uint32_t>(view.slots >> 32u);
		}
		return true;
	});
}

void TableReadAhead::End(bool complete) {
	if (m_list != nullptr && complete) {
		m_list->done.store(true, std::memory_order_release);
	}
	m_list = nullptr;
}

bool TableReadAhead::NextPacket(const uint32_t* packet, uint32_t opcode) {
	// A suspended packet runs again.
	if (m_list == nullptr || m_list->packet == packet || (!IsDraw(opcode) && !IsDispatch(opcode))) {
		return false;
	}
	m_list->packet     = packet;
	const auto current = m_list->current.fetch_add(1, std::memory_order_relaxed) + 1u;
	return g_resume && m_list->ended.load(std::memory_order_acquire) &&
	       m_list->seen.load(std::memory_order_relaxed) < current && current >= m_list->resume_from;
}

void TableReadAhead::Resume(std::vector<std::span<const uint32_t>>     rest,
                            std::vector<std::pair<uint32_t, uint32_t>> registers,
                            uint64_t                                   dispatch_base) {
	EXIT_IF(m_list == nullptr || !m_list->ended.load(std::memory_order_relaxed));
	auto&      list    = *m_list;
	const auto current = list.current.load(std::memory_order_relaxed);
	const auto read    = list.seen.load(std::memory_order_relaxed) - list.resumed_at;
	list.resume_gap    = read >= UsefulResume ? 1u : std::min(list.resume_gap * 2u, MaxResumeGap);
	list.resume_from   = current + list.resume_gap;
	list.resumed_at    = current - 1u;
	list.seen.store(current - 1u, std::memory_order_relaxed);
	list.rest               = std::move(rest);
	list.rest_registers     = std::move(registers);
	list.rest_dispatch_base = dispatch_base;
	list.ended.store(false, std::memory_order_relaxed);
	{
		std::scoped_lock lock(m_mutex);
		if (m_stopped) {
			return;
		}
		// The GPU thread is on this list now, and on the others later.
		HelperOf(list.queue).lists.push_front(list.shared_from_this());
	}
	HelperOf(list.queue).ready.notify_one();
}

TableReadAhead::Place TableReadAhead::Here() const {
	return {m_list, m_list != nullptr ? m_list->packet : nullptr};
}

void TableReadAhead::GoTo(const Place& place) {
	EXIT_IF(place.list != m_list);
	if (m_list != nullptr) {
		m_list->packet = place.packet;
	}
}

void TableReadAhead::NextBuffer(bool beside_gpu_written, bool gpu_written) {
	auto& counts = m_taker.counts;
	counts.buffers++;
	counts.buffers_beside_gpu += beside_gpu_written ? 1u : 0u;
	counts.buffers_gpu_written += gpu_written ? 1u : 0u;
}

TableReadAhead::Shader* TableReadAhead::FindShader(uint64_t base, bool insert) {
	for (uint32_t probe = 0; probe < ShaderProbes; ++probe) {
		auto&      shader = m_shaders[(Mix(base) + probe) % ShaderSlots];
		const auto found  = shader.base.load(std::memory_order_acquire);
		if (found == base || (found == 0 && insert)) {
			return &shader;
		}
		if (found == 0) {
			return nullptr;
		}
	}
	return nullptr;
}

void TableReadAhead::Learn(const ResourcePlan& plan, const SrtRuntime& runtime) {
	if (std::exchange(m_taker.known_plan, nullptr) == &plan &&
	    m_taker.known_base == runtime.shader_base) [[likely]] {
		return;
	}
	auto* shader = runtime.shader_base != 0 ? FindShader(runtime.shader_base, true) : nullptr;
	if (shader == nullptr) [[unlikely]] {
		return;
	}
	const auto count     = static_cast<uint32_t>(runtime.user_data.size());
	const bool back_half = count >= 2u && (runtime.user_data[0] | runtime.user_data[1]) != 0u;
	const auto* known    = shader->plan.load(std::memory_order_relaxed);
	if (known != nullptr && known != &plan) {
		auto same = m_same_plan.find(&plan);
		if (same == m_same_plan.end()) [[unlikely]] {
			const auto* like = IR::SaveResourcePlan(*known) == IR::SaveResourcePlan(plan) ? known : &plan;
			const auto  lock = m_readers != nullptr ? std::unique_lock {*m_readers}
			                                        : std::unique_lock<std::shared_mutex> {};
			same             = m_same_plan.emplace(&plan, like).first;
		}
		if (same->second == known) known = &plan;
	}
	if (known == &plan &&
	    shader->user_data_count.load(std::memory_order_relaxed) == count &&
	    shader->back_half.load(std::memory_order_relaxed) == back_half) {
		return;
	}
	// The helper may see these half changed; the result then fails the comparison in Take.
	shader->plan.store(&plan, std::memory_order_release);
	shader->user_data_count.store(count, std::memory_order_relaxed);
	shader->back_half.store(back_half, std::memory_order_relaxed);
	shader->base.store(runtime.shader_base, std::memory_order_release);
}

bool TableReadAhead::Take(const ResourcePlan& plan, const SrtRuntime& runtime, Snapshot& resources,
                          Specialization& specialization, uint64_t* hash) {
	return TakeResult<true>(Here(), m_taker, plan, runtime, resources, specialization, nullptr, hash);
}

bool TableReadAhead::TakeAhead(const Place& place, Taker& taker, const ResourcePlan& plan,
                               const SrtRuntime& runtime, Snapshot& resources,
                               Specialization& specialization, Origin& read, uint64_t* hash) {
	taker.rejected = nullptr;
	return !m_check &&
	       TakeResult<false>(place, taker, plan, runtime, resources, specialization, &read, hash);
}

bool TableReadAhead::ReadHere(Taker& taker, const ResourcePlan& plan, const SrtRuntime& runtime,
                              Snapshot& resources, Specialization& specialization, Origin& read,
                              uint64_t* hash) {
	// The GPU thread owns the image heaps.
	if (m_check || plan.info.uses_image_heap) [[unlikely]] {
		return false;
	}
	auto* shader = FindShader(runtime.shader_base, false);
	if (shader == nullptr || shader->plan.load(std::memory_order_acquire) == nullptr ||
	    runtime.user_data.size() > std::size(Result {}.user_data)) [[unlikely]] {
		return false;
	}
	if (shader->own_misses.load(std::memory_order_relaxed) >= MaxMisses && ++taker.skips % RetryInterval != 0)
	    [[unlikely]] {
		return false;
	}
	if (taker.reader == nullptr) [[unlikely]] {
		taker.reader = std::make_shared<Reader>(m_memory);
	}
	auto& [log, result] = *taker.reader;
	log.gpu_words       = shader->gpu_words.load(std::memory_order_acquire);
	result.plan         = &plan;
	result.shader_base  = runtime.shader_base;
	std::ranges::copy(runtime.user_data, result.user_data.begin());
	result.user_data_count = static_cast<uint32_t>(runtime.user_data.size());

	// As the helper's thread has them for good.
	const auto last_plan    = std::exchange(IR::t_scratch_plan, &log.scratch);
	const auto last_missing = std::exchange(IR::t_srt_readbacks.missing, &log.missing);
	const auto last_log     = std::exchange(Log::t_current, &log);
	const bool good         = Materialize(log, result, runtime);
	Log::t_current              = last_log;
	IR::t_srt_readbacks.missing = last_missing;
	IR::t_scratch_plan          = last_plan;
	if (!good || !result.heaps.empty()) [[unlikely]] {
		Shader::Missed(shader->own_misses);
		return false;
	}
	// The GPU thread will not come to the helper's result any more.
	if (auto* rejected = std::exchange(taker.rejected, nullptr); rejected != nullptr) {
		rejected->Missed();
	}

	read.Clear();
	read.mappings    = result.mappings;
	read.shader_base = runtime.shader_base;
	read.shader      = shader;
	std::span<const uint32_t> words {result.words};
	for (const auto& range: result.ranges) {
		// Only the GPU thread knows which bytes the GPU wrote, and a stamp says that there are none.
		if (range.stamp != 0) [[likely]] {
			read.held.push_back(range);
		} else {
			read.open.push_back(range);
			read.open_words.insert(read.open_words.end(), words.begin(), words.begin() + range.count);
		}
		words = words.subspan(range.count);
	}
	read.assumed = result.assumed;
	std::swap(resources, result.resources);
	std::swap(specialization, result.specialization);
	if (hash != nullptr) {
		*hash = result.specialization_hash;
	}
	IR::SetLastWalk(plan);
	taker.counts.read_here++;
	return true;
}

void TableReadAhead::LearnGpuWords(const ResourcePlan& plan, const SrtRuntime& runtime,
                                   const Snapshot& resources) {
	constexpr uint32_t                Patience = 8;
	constexpr size_t                  MaxKnown = 256;
	constexpr std::array<uint32_t, 1> any {};
	auto* shader = g_assume_gpu_words && runtime.shader_base != 0 ? FindShader(runtime.shader_base, false) : nullptr;
	if (shader == nullptr || !plan.selector_keys.empty()) {
		return;
	}
	const auto* known = shader->gpu_words.load(std::memory_order_relaxed);
	auto&       words = m_learned_words;
	words.clear();
	for (const auto& [index, address]: resources.gpu_srt_words) {
		// What the host read back brought its neighbours along: the next draw finds them clean.
		if (m_memory.compare(address, any) == Words::GpuWritten) words.push_back(index);
	}
	std::ranges::sort(words);
	if (known != nullptr ? *known == words : words.empty()) {
		shader->Fits();
		return;
	}
	if (++shader->misfits < Patience) {
		return;
	}
	shader->misfits = 0;
	// The others may still look at the old one, so all stay.
	auto next = std::ranges::find(m_gpu_words, words);
	if (next == m_gpu_words.end()) {
		if (m_gpu_words.size() >= MaxKnown) {
			return;
		}
		next = m_gpu_words.insert(next, words);
	}
	shader->gpu_words.store(&*next, std::memory_order_release);
	shader->misses.store(0, std::memory_order_relaxed);
	shader->own_misses.store(0, std::memory_order_relaxed);
}

bool TableReadAhead::GpuWrote(std::span<const uint64_t> assumed, Counts& counts) const {
	constexpr std::array<uint32_t, 1> any {};
	counts.assumed_words += assumed.size();
	const bool all = std::ranges::all_of(
	    assumed, [&](uint64_t address) { return m_memory.compare(address, any) == Words::GpuWritten; });
	counts.assumed_wrongly += all ? 0u : 1u;
	return all;
}

bool TableReadAhead::Holds(const Origin& read) {
	if (read.mappings != m_memory.mappings() || !std::ranges::all_of(read.held, [&](const Range& range) {
		    return m_memory.holds(range.address, range.stamp);
	    })) [[unlikely]] {
		return false;
	}
	std::span<const uint32_t> words {read.open_words};
	return std::ranges::all_of(read.open, [&](const Range& range) {
		const auto part = words.first(range.count);
		words           = words.subspan(range.count);
		return m_memory.compare(range.address, part) == Words::Same;
	}) && GpuWrote(read.assumed, m_taker.counts);
}

void TableReadAhead::NoteUse(Origin& read, bool used) {
	if (auto* shader = std::exchange(read.shader, nullptr); used && shader != nullptr) {
		shader->Fits();
	}
	const auto base = std::exchange(read.shader_base, 0);
	if (base == 0) [[likely]] {
		return; // The helper's, which TakeResult counted.
	}
	if (auto* shader = FindShader(base, false); shader != nullptr) [[likely]] {
		used ? Shader::Hit(shader->own_misses) : Shader::Missed(shader->own_misses);
	}
}

template <bool GpuThread>
bool TableReadAhead::TakeResult(const Place& place, Taker& taker, const ResourcePlan& plan,
                                const SrtRuntime& runtime, Snapshot& resources,
                                Specialization& specialization, Origin* read, uint64_t* hash) {
	auto* const list   = place.list;
	auto&       counts = taker.counts;
	if (list == nullptr) [[unlikely]] {
		return false;
	}
	const auto key  = ResultKey(place.packet, plan.stage, list->serial);
	uint32_t   slot = ResultSlots;
	for (uint32_t probe = 0; probe < ResultProbes && slot == ResultSlots; ++probe) {
		const auto at       = static_cast<uint32_t>((key + probe) % ResultSlots);
		auto       expected = key;
		if (m_keys[at].load(std::memory_order_relaxed) == key &&
		    m_keys[at].compare_exchange_strong(expected, Busy, std::memory_order_acquire)) [[likely]] {
			slot = at;
		}
	}
	if (slot == ResultSlots) [[unlikely]] {
		// The GPU thread looks for it again and counts it.
		if constexpr (GpuThread) {
			const bool ahead = list->seen.load(std::memory_order_relaxed) >=
			                   list->current.load(std::memory_order_relaxed);
			(ahead ? counts.unread : counts.overtaken)++;
			if (list->queue != 0) (ahead ? counts.compute_unread : counts.compute_overtaken)++;
		}
		return false;
	}
	auto* const result = &m_results[slot];
	if constexpr (!GpuThread) {
		if (!result->heaps.empty()) {
			m_keys[slot].store(key, std::memory_order_release);
			return false;
		}
		read->Clear();
	}
	const auto  mappings = m_memory.mappings();
	const auto  compare  = [&] {
		const std::span words {result->words};
		size_t          first = 0, compared = 0;
		auto            now    = Words::Same;
		const bool      mapped = result->mappings == m_memory.mappings();
		for (const auto& range: result->ranges) {
			const auto known = words.subspan(first, range.count);
			first += range.count;
			bool holds = mapped && range.stamp != 0 && m_memory.holds(range.address, range.stamp);
			if (holds) {
				if constexpr (!GpuThread) read->held.push_back(range);
				continue;
			}
			compared += range.count;
			// From before the comparison. Tells of later changes, so only for words of one page.
			uint32_t stamp = 0;
			if constexpr (!GpuThread) {
				const auto last = range.address + uint64_t {range.count} * 4u - 1u;
				if (range.address / TRACKER_PAGE_SIZE == last / TRACKER_PAGE_SIZE) {
					stamp = m_memory.stamp(range.address);
				}
			}
			now = m_memory.compare(range.address, known);
			if constexpr (!GpuThread) {
				// Nothing tells of a later change to words without a stamp but another comparison.
				if (now == Words::GpuWritten || (now == Words::Same && stamp == 0)) {
					read->open.push_back(range);
					read->open_words.insert(read->open_words.end(), known.begin(), known.end());
					now = Words::Same;
				} else if (stamp != 0) {
					read->held.push_back({range.address, range.count, stamp});
				}
			}
			if (now != Words::Same) [[unlikely]] {
				break;
			}
		}
		counts.words += compared;
		counts.words_held += first - compared;
		if constexpr (GpuThread) {
			if (now == Words::Same && !GpuWrote(result->assumed, counts)) [[unlikely]] now = Words::Changed;
		} else {
			read->assumed = result->assumed;
		}
		return now;
	};
	const bool  timed  = taker.taken++ % TimedInterval == 0;
	const auto  start  = timed ? Clock::now() : Clock::time_point {};
	const bool taken = [&] {
		const auto same = result->plan != &plan ? m_same_plan.find(&plan) : m_same_plan.end();
		if (result->plan != &plan && (same == m_same_plan.end() || same->second != result->plan)) [[unlikely]] {
			counts.other_program++;
			return false;
		}
		const auto user_data = std::span(result->user_data).first(result->user_data_count);
		const bool counted   = !runtime.workgroup_counts.empty();
		if (result->shader_base != runtime.shader_base ||
		    result->indirect_args_address != runtime.indirect_args_address ||
		    !std::ranges::equal(user_data, runtime.user_data) ||
		    (counted && !std::ranges::equal(result->workgroup_counts, runtime.workgroup_counts))) [[unlikely]] {
			counts.other_inputs++;
			return false;
		}
		const auto now = compare();
		if (now != Words::Same) [[unlikely]] {
			(now == Words::Changed ? counts.changed : counts.gpu_written)++;
		}
		return now == Words::Same;
	}();
	if (timed) [[unlikely]] {
		counts.compare_ns += ElapsedNs(start) * TimedInterval;
	}
	if constexpr (!GpuThread) {
		if (!taken) [[unlikely]] {
			// The GPU thread comes to the same end, and counts it, unless ReadHere finds another result.
			taker.rejected = result->shader;
			m_keys[slot].store(key, std::memory_order_release);
			return false;
		}
	}
	bool good = taken;
	if (GpuThread && taken && !AcquireHeaps(*result, plan, runtime)) [[unlikely]] {
		counts.other_heap++;
		good = false;
	}
	if (GpuThread && good && m_check) [[unlikely]] {
		const auto& a = result->resources;
		const auto& b = m_check_resources;
		good = IR::MaterializeResources(plan, runtime, m_check_resources, m_check_specialization) &&
		       !IR::LastWalkAssumedNonzero() && a.buffers == b.buffers && a.images == b.images &&
		       a.samplers == b.samplers && a.flattened_srt == b.flattened_srt &&
		       a.gpu_srt_words == b.gpu_srt_words && a.user_data == b.user_data &&
		       a.specialization_reads == b.specialization_reads && a.uniform_fill == b.uniform_fill &&
		       result->specialization == m_check_specialization &&
		       result->specialization_hash == IR::HashSpecialization(m_check_specialization);
		// The guest may have changed a word since the comparison; then the two may differ.
		if (!good && compare() != Words::Same) {
			counts.changed++;
		} else if (!good && counts.wrong++ == 0) {
			std::fprintf(stderr, "TableReadAhead: wrong result, shader 0x%016llx\n",
			             static_cast<unsigned long long>(plan.shader_hash));
		}
	}
	if (good) [[likely]] {
		std::swap(resources, result->resources);
		std::swap(specialization, result->specialization);
		if (hash != nullptr) {
			*hash = result->specialization_hash;
		}
		if constexpr (!GpuThread) {
			read->mappings = mappings;
		}
		IR::SetLastWalk(plan);
		counts.used++;
		counts.used_heaps += result->heaps.empty() ? 0u : 1u;
		result->shader->Hit();
		if constexpr (GpuThread) {
			result->shader->Fits();
		} else {
			read->shader = result->shader;
		}
		taker.known_plan = &plan;
		taker.known_base = runtime.shader_base;
	} else {
		result->shader->Missed();
	}
	m_keys[slot].store(0, std::memory_order_release);
	if constexpr (GpuThread) {
		PrefetchAfter(slot);
	} else {
		Prefetch(&m_results[m_next[slot].load(std::memory_order_relaxed)], sizeof(Result));
	}
	return good;
}

// Results are usually taken in the order made, and lie in the helper's cache until then: the next one
// was fetched during the last call, now what it points to follows, and the one after it.
void TableReadAhead::PrefetchAfter(uint32_t slot) const {
	const auto next = m_next[slot].load(std::memory_order_relaxed);
	if (!g_dispatch_fast) [[unlikely]] {
		Prefetch(&m_results[next], sizeof(Result));
		return;
	}
	Prefetch(&m_results[m_next[next].load(std::memory_order_relaxed)], sizeof(Result));
	if (m_keys[next].load(std::memory_order_acquire) <= Busy) [[unlikely]] {
		return;
	}
	// Another thread may take the result meanwhile. What is read here only says where to fetch.
	const auto& result = m_results[next];
	const auto  each   = [&](const auto&... parts) {
		(Prefetch(parts.data(), parts.size() * sizeof(parts[0])), ...);
	};
	each(result.heaps, result.ranges, result.resources.buffers, result.resources.images,
	     result.resources.samplers, result.resources.flattened_srt, result.resources.gpu_srt_words,
	     result.resources.user_data, result.specialization.buffers, result.specialization.images,
	     result.specialization.samplers);
}

void TableReadAhead::AddCounts(Taker& taker) {
	const auto from = std::exchange(taker.counts, {});
	auto&      to   = m_taker.counts;
	to.used += from.used;
	to.read_here += from.read_here;
	to.words += from.words;
	to.words_held += from.words_held;
	to.compare_ns += from.compare_ns;
}

TableReadAhead::Counts TableReadAhead::TakeCounts() {
	auto       counts = std::exchange(m_taker.counts, {});
	const auto take   = [&](HelperCount what) {
		return m_helper_counts[what].exchange(0, std::memory_order_relaxed);
	};
	// First, so that the stages of a list counted here are too: a helper counts the list last.
	counts.compute_lists = take(ComputeLists);
	counts.lists         = take(Lists) + counts.compute_lists;
	counts.read          = take(Read);
	counts.passed        = take(Passed);
	counts.no_program    = take(NoProgram);
	counts.no_registers  = take(NoRegisters);
	counts.skipped       = take(Skipped);
	counts.gave_up       = take(GaveUp);
	counts.failed_checks = take(FailedChecks);
	counts.no_room       = take(NoRoom);
	counts.compute_cut_lists = take(ComputeCutLists);
	counts.compute_busy_ns   = take(ComputeBusyNs);
	counts.cut_lists     = take(CutLists) + counts.compute_cut_lists;
	counts.resumed       = take(Resumed);
	for (size_t i = 0; i < counts.cuts.size(); ++i) {
		counts.cuts[i] = m_cuts[i].exchange(0, std::memory_order_relaxed);
	}
	counts.busy_ns       = take(BusyNs) + counts.compute_busy_ns;
	return counts;
}

void TableReadAhead::DumpDiagStats(FILE* out, double seconds) {
	const auto c     = TakeCounts();
	const auto asked = c.used + c.overtaken + c.unread + c.other_program + c.other_inputs +
	                   c.changed + c.gpu_written + c.other_heap + c.wrong;
	const auto share = [&](uint64_t part) {
		return 100.0 * static_cast<double>(part) / static_cast<double>(std::max<uint64_t>(asked, 1));
	};
	const auto n = [](uint64_t value) { return static_cast<unsigned long long>(value); };
	std::fprintf(out,
	             "  READ_AHEAD: %.0f stages/s, used %.1f%% (with image heaps %.1f%%) | overtaken %.1f%% "
	             "not read %.1f%% other program %.1f%% other inputs %.1f%% changed %.1f%% GPU-written "
	             "%.1f%% other heap %.1f%% wrong %llu%s | "
	             "%llu words compared, %llu on unchanged pages, %.1f ms/s\n",
	             static_cast<double>(asked) / seconds, share(c.used), share(c.used_heaps), share(c.overtaken),
	             share(c.unread), share(c.other_program), share(c.other_inputs), share(c.changed),
	             share(c.gpu_written), share(c.other_heap), n(c.wrong), m_check ? "" : " (not checked)", n(c.words), n(c.words_held),
	             static_cast<double>(c.compare_ns) / 1e6 / seconds);
	std::fprintf(out,
	             "    read by the draw threads themselves: %.0f stages/s | words left to the GPU ahead of it: "
	             "%.0f/s, stages given up since it had not written one: %.1f/s\n",
	             static_cast<double>(c.read_here) / seconds, static_cast<double>(c.assumed_words) / seconds,
	             static_cast<double>(c.assumed_wrongly) / seconds);
	std::fprintf(out,
	             "    helper: busy %.1f ms/s, %llu lists, %llu cut short | stages: read %llu, passed "
	             "%llu, no program %llu, registers unknown %llu, skipped %llu, given up %llu (failed "
	             "checks %llu), no room %llu\n",
	             static_cast<double>(c.busy_ns) / 1e6 / seconds, n(c.lists), n(c.cut_lists),
	             n(c.read), n(c.passed), n(c.no_program), n(c.no_registers), n(c.skipped),
	             n(c.gave_up), n(c.failed_checks), n(c.no_room));
	const auto kind = [&](const char* name, uint64_t lists, uint64_t cut, uint64_t busy_ns, uint64_t overtaken,
	                      uint64_t unread) {
		std::fprintf(out, "%s lists: %llu, %llu cut short, busy %.1f ms/s, overtaken %.1f%% not read %.1f%%", name,
		             n(lists), n(cut), static_cast<double>(busy_ns) / 1e6 / seconds, share(overtaken), share(unread));
	};
	std::fprintf(out, "    %u helpers, shares of all stages | ", m_helpers[1] != nullptr ? 2u : 1u);
	kind("graphics", c.lists - c.compute_lists, c.cut_lists - c.compute_cut_lists, c.busy_ns - c.compute_busy_ns,
	     c.overtaken - c.compute_overtaken, c.unread - c.compute_unread);
	std::fputs(" | ", out);
	kind("compute", c.compute_lists, c.compute_cut_lists, c.compute_busy_ns, c.compute_overtaken, c.compute_unread);
	std::fputs("\n", out);
	std::fprintf(out,
	             "    lists left early: GPU thread done %llu, limit %llu, unmapped buffer %llu, packet "
	             "%llu, register list %llu, branch %llu, failed %llu | resumed %llu\n",
	             n(c.cuts[0]), n(c.cuts[1]), n(c.cuts[2]), n(c.cuts[3]), n(c.cuts[4]), n(c.cuts[5]),
	             n(c.cuts[6]), n(c.resumed));
	if (m_check) {
		std::fprintf(out,
		             "    command buffers %llu, on pages with GPU-written bytes %llu, themselves "
		             "GPU-written %llu\n",
		             n(c.buffers), n(c.buffers_beside_gpu), n(c.buffers_gpu_written));
	}
}

// ---- Helper threads

void TableReadAhead::Run(Helper& helper, const std::stop_token& stop) {
	KYTY_PROFILER_THREAD("Thread_ReadAhead");
	Common::Thread::SetCurrentPriorityBelowNormal();
	// Nothing below may end the emulator.
	Common::t_checks_throw      = true;
	IR::t_scratch_plan          = &helper.log.scratch;
	IR::t_srt_readbacks.missing = &helper.log.missing;
	Log::t_current              = &helper.log;
	for (;;) {
		std::shared_ptr<List> list;
		{
			std::unique_lock lock(m_mutex);
			if (!helper.ready.wait(lock, stop, [&] { return !helper.lists.empty(); })) {
				return;
			}
			list = std::move(helper.lists.front());
			helper.lists.pop_front();
		}
		const auto start     = Clock::now();
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		// At this thread's own priority the GPU thread could wait for a lock while this one is off its
		// core. Pages not closed here are closed by their upload.
		if (Common::Thread::SetCurrentPriorityHighest()) [[likely]] {
			m_memory.close_written();
			Common::Thread::SetCurrentPriorityBelowNormal();
		}
#else
		m_memory.close_written();
#endif
		// The queue's own registers may be those of a later list by the time one is resumed.
		auto&      registers = list->rest.empty() ? m_registers[list->queue] : helper.resumed;
		const bool compute   = list->queue != 0;
		bool       complete  = false;
		try {
			complete = ReadList(*list, registers, stop);
		} catch (const Common::CheckFailed&) {
			Count(FailedChecks);
			Leave(Cut::Failed);
		} catch (const std::exception&) {
			Leave(Cut::Failed);
		}
		if (!complete) {
			// The queue's next list may take registers over from the part not read.
			registers.Forget();
			Count(compute ? ComputeCutLists : CutLists);
		}
		list->ended.store(true, std::memory_order_release);
		Count(compute ? ComputeLists : Lists);
		Count(compute ? ComputeBusyNs : BusyNs, ElapsedNs(start));
	}
}

bool TableReadAhead::ReadList(List& list, Registers& registers, const std::stop_token& stop) {
	const auto read = [&](std::span<const uint32_t> commands) {
		return ReadBuffer(list, registers, reinterpret_cast<uint64_t>(commands.data()),
		                  static_cast<uint32_t>(commands.size()), 0, stop);
	};
	if (list.rest.empty()) [[likely]] {
		return read(list.commands);
	}
	Count(Resumed);
	list.dwords = list.buffers = 0;
	registers.Forget();
	for (const auto& [offset, value]: list.rest_registers) registers.SetShader(offset, value);
	registers.dispatch_base = list.rest_dispatch_base;
	return std::ranges::all_of(list.rest, read);
}

bool TableReadAhead::ReadPackets(uint64_t address, void* data, uint64_t size) const {
	return m_memory.read(address, data, size) || m_memory.read_host(address, data, size);
}

bool TableReadAhead::Leave(Cut reason, uint64_t address, uint32_t header) {
	constexpr std::array names {"done", "limit", "unmapped buffer", "packet", "register list", "branch", "failed"};
	constexpr uint32_t   MaxTold = 24;
	m_cuts[static_cast<size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
	if (reason != Cut::Done && m_cuts_told < MaxTold) {
		m_cuts_told++;
		std::fprintf(stderr, "TableReadAhead: left a list at 0x%llx, header 0x%08x: %s\n",
		             static_cast<unsigned long long>(address), header, names[static_cast<size_t>(reason)]);
	}
	return false;
}

// Follows a command buffer and those it calls. False when the rest of the list is not read.
bool TableReadAhead::ReadBuffer(List& list, Registers& registers, uint64_t address, uint32_t count,
                                uint32_t depth, const std::stop_token& stop) {
	std::vector<uint32_t> commands;
	std::vector<uint32_t> pairs;
	for (;;) {
		list.dwords += count;
		if (depth > MaxCallDepth || ++list.buffers > MaxListBuffers || list.dwords > MaxListDwords) {
			return Leave(Cut::Limit, address, count);
		}
		commands.resize(count);
		if (count != 0 && !ReadPackets(address, commands.data(), uint64_t {count} * 4u)) {
			return Leave(Cut::Unmapped, address, count);
		}
		bool chained = false;
		for (uint32_t offset = 0; offset < count && !chained;) {
			if (stop.stop_requested() || list.done.load(std::memory_order_acquire)) {
				return Leave(Cut::Done);
			}
			const auto* packet = commands.data() + offset;
			const auto  header = packet[0];
			const auto  length = Pm4::PacketSizeDw(header);
			if (header == 0x80000000u || length == 1u) {
				offset++;
				continue;
			}
			const auto at = address + uint64_t {offset} * 4u;
			if ((header >> 30u) != 3u || length > count - offset) {
				return Leave(Cut::Packet, at, header);
			}
			const auto* payload = packet + 1;
			const auto  values  = length - 1u;
			const auto  opcode  = (header >> 8u) & 0xffu;
			const auto  read_pairs = [&](auto&& set) {
				const auto entries = values >= 4u ? payload[3] & 0x3fffu : 0u;
				pairs.resize(size_t {entries} * 2u);
				if (entries != 0 && !ReadPackets(Address(payload[0], payload[1]), pairs.data(),
				                                 uint64_t {entries} * 8u)) {
					return false;
				}
				for (uint32_t i = 0; i < entries; ++i) {
					set(pairs[size_t {i} * 2u] & 0x8fffffffu, pairs[size_t {i} * 2u + 1u]);
				}
				return true;
			};
			switch (opcode) {
				case Pm4::IT_SET_SH_REG:
					for (uint32_t i = 1; i < values; ++i) registers.SetShader(payload[0] + i - 1u, payload[i]);
					break;
				case Pm4::IT_SET_SH_REG_INDIRECT:
					if (!read_pairs([&](uint32_t reg, uint32_t data) { registers.SetShader(reg, data); }))
						return Leave(Cut::RegisterList, at, header);
					break;
				case Pm4::IT_SET_CONTEXT_REG:
					for (uint32_t i = 1; i < values; ++i)
						registers.SetContext((payload[0] & 0x8fffffffu) + i - 1u, payload[i]);
					break;
				case Pm4::IT_SET_CONTEXT_REG_INDIRECT:
					if (!read_pairs([&](uint32_t reg, uint32_t data) { registers.SetContext(reg, data); }))
						return Leave(Cut::RegisterList, at, header);
					break;
				case Pm4::IT_CLEAR_STATE: registers.ForgetContext(); break;
				case Pm4::IT_NOP:
					if (KYTY_PM4_R(header) == Pm4::R_CONTEXT_STATE) registers.ForgetContext();
					break;
				case Pm4::IT_SET_UCONFIG_REG:
				case Pm4::IT_SET_UCONFIG_REG_INDEX:
					// As CpOpSetUconfigReg: only the reset of a queue changes registers.
					if (values >= 2u && payload[0] == Pm4::SQ_THREAD_TRACE_USERDATA_2 &&
					    (KYTY_PM4_R(header) == 1u || list.queue != 0) &&
					    (payload[1] & 0xff000000u) == Pm4::USERDATA_TAG_RESET_QUEUE) {
						if ((payload[1] & Pm4::ResetQueueOp::ShState) != 0) {
							registers.value.fill(0);
							registers.known.set();
						}
						registers.ForgetContext();
					}
					break;
				case Pm4::IT_SET_BASE:
					if (values >= 3u && ((header >> 1u) & 3u) == 1u) {
						registers.dispatch_base =
						    (payload[1] & ~7u) | (uint64_t {payload[2] & 0xffffu} << 32u);
					}
					break;
				case Pm4::IT_INDIRECT_BUFFER: {
					const auto* target = payload;
					bool        chain  = length != 4u;
					if (length == 14u) {
						// As CpOpBranch: the taken side runs in place of the rest.
						uint64_t   value = 0;
						const auto compare = (payload[1] & ~7u) | (uint64_t {payload[2]} << 32u);
						if (!ReadPackets(compare, &value, sizeof(value))) {
							return Leave(Cut::Branch, at, header);
						}
						const auto mask      = payload[3] | (uint64_t {payload[4]} << 32u);
						const auto reference = payload[5] | (uint64_t {payload[6]} << 32u);
						const bool taken =
						    TestWaitRegMemValue(value, reference, mask, (payload[0] >> 8u) & 7u);
						if (!taken && ((payload[0] & 3u) != 2u || (payload[12] & 0xfffffu) == 0)) break;
						target += taken ? 7u : 10u;
					} else if (length != 4u) {
						return Leave(Cut::Packet, at, header);
					} else {
						chain = (payload[2] & (1u << 20u)) != 0;
					}
					const auto next = Address(target[0], target[1]);
					const auto size = target[2] & 0xfffffu;
					if (size == 0) break;
					if (!chain) {
						if (!ReadBuffer(list, registers, next, size, depth + 1u, stop)) return false;
						break;
					}
					address = next;
					count   = size;
					chained = true;
					break;
				}
				default:
					if (!IsDraw(opcode) && !IsDispatch(opcode)) break;
					// The results' key needs the packet's place in guest memory.
					const auto* guest = reinterpret_cast<const uint32_t*>(address) + offset;
					const auto  seen  = list.seen.load(std::memory_order_relaxed) + 1u;
					const auto current = list.current.load(std::memory_order_relaxed);
					if (current != 0 && seen <= current + Lead) {
						Count(Passed);
					} else if (IsDraw(opcode)) {
						ReadStage(list, registers, guest, Pm4::SPI_SHADER_PGM_LO_ES,
						          Pm4::SPI_SHADER_PGM_RSRC2_GS, Pm4::SPI_SHADER_USER_DATA_GS_0, {});
						// Bits of DB_SHADER_CONTROL that run it without a color target: depth, kill,
						// mask, dual export, execute on no-op.
						constexpr uint32_t effects = 0x1u | 0x40u | 0x100u | 0x200u | 0x400u;
						if ((registers.target_mask & registers.shader_mask) != 0 ||
						    (registers.depth_control & effects) != 0) {
							ReadStage(list, registers, guest, Pm4::SPI_SHADER_PGM_LO_PS,
							          Pm4::SPI_SHADER_PGM_RSRC2_PS, Pm4::SPI_SHADER_USER_DATA_PS_0, {});
						}
					} else {
						std::array<uint32_t, 3> groups {};
						SrtRuntime              dispatch {.workgroup_counts = groups};
						bool                    known = true;
						if (opcode == Pm4::IT_DISPATCH_DIRECT && values >= 4u) {
							const bool threads =
							    (payload[3] & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
							for (uint32_t axis = 0; axis < 3u; ++axis) {
								const auto size = threads
								    ? std::max(registers.value[Pm4::COMPUTE_NUM_THREAD_X + axis], 1u) : 1u;
								groups[axis] = payload[axis] / size + (payload[axis] % size != 0u ? 1u : 0u);
							}
						} else if (opcode == Pm4::IT_DISPATCH_INDIRECT) {
							dispatch.indirect_args_address = length == 4u
							    ? payload[0] | (uint64_t {payload[1]} << 32u)
							    : registers.dispatch_base + payload[0];
							const auto mode = payload[length == 4u ? 2u : 1u];
							if ((mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0) {
								// Take does not compare the sizes, so a guess would go unnoticed.
								known = registers.Knows(Pm4::COMPUTE_NUM_THREAD_X, 3);
								for (uint32_t axis = 0; axis < 3u; ++axis) {
									dispatch.indirect_group_size[axis] =
									    std::max(registers.value[Pm4::COMPUTE_NUM_THREAD_X + axis], 1u);
								}
							}
						}
						if (known) [[likely]] {
							ReadStage(list, registers, guest, Pm4::COMPUTE_PGM_LO, Pm4::COMPUTE_PGM_RSRC2,
							          Pm4::COMPUTE_USER_DATA_0, dispatch);
						} else {
							Count(NoRegisters);
						}
					}
					list.seen.store(seen, std::memory_order_relaxed);
					break;
			}
			offset += length;
		}
		if (!chained) {
			return true;
		}
	}
}

uint32_t TableReadAhead::Claim(uint64_t key) {
	for (uint32_t probe = 0; probe < ResultProbes; ++probe) {
		const auto slot  = static_cast<uint32_t>((key + probe) % ResultSlots);
		auto       owned = m_keys[slot].load(std::memory_order_relaxed);
		if (owned == Busy || !m_keys[slot].compare_exchange_strong(owned, Busy, std::memory_order_acquire)) {
			continue;
		}
		// Only the slot's owner may look at the list, which the other helper could be replacing. Untaken
		// results of a finished list are free as well.
		if (owned == 0 || m_results[slot].list->done.load(std::memory_order_acquire)) [[likely]] {
			return slot;
		}
		// Whoever looked for this result in between did not find it and does the work itself. That is
		// rare: few slots are looked at here at all, each for the time of two loads.
		m_keys[slot].store(owned, std::memory_order_release);
	}
	return ResultSlots;
}

void TableReadAhead::ReadStage(List& list, const Registers& registers, const uint32_t* packet,
                               uint32_t address_register, uint32_t rsrc2_register,
                               uint32_t user_data_register, const SrtRuntime& dispatch) {
	if (!registers.Knows(address_register, 2) || !registers.Knows(rsrc2_register, 1)) {
		Count(NoRegisters);
		return;
	}
	const auto base = (uint64_t {registers.value[address_register]} << 8u) |
	                  (uint64_t {registers.value[address_register + 1u] & 0xffu} << 40u);
	if (base == 0) {
		return;
	}
	auto*       shader = FindShader(base, false);
	const auto* plan   = shader != nullptr ? shader->plan.load(std::memory_order_acquire) : nullptr;
	if (plan == nullptr) {
		Count(NoProgram);
		return;
	}
	if (shader->misses.load(std::memory_order_relaxed) >= MaxMisses && ++shader->skips % RetryInterval != 0) [[unlikely]] {
		Count(Skipped);
		return;
	}
	const auto rsrc2 = registers.value[rsrc2_register];
	auto       own   = (rsrc2 >> 1u) & 0x1fu;
	if (plan->stage != ShaderType::Compute) {
		own |= ((rsrc2 >> 27u) & 1u) << 5u;
	}
	// Merged stages have s0:s7 in front of the user data registers.
	const auto count  = shader->user_data_count.load(std::memory_order_relaxed);
	const auto prefix = count - own;
	if ((prefix != 0u && prefix != 8u) || count > std::size(Result {}.user_data) ||
	    !registers.Knows(user_data_register, own)) {
		Count(NoRegisters);
		return;
	}
	const auto key  = ResultKey(packet, plan->stage, list.serial);
	const auto slot = Claim(key);
	if (slot == ResultSlots) {
		Count(NoRoom);
		return;
	}
	auto& helper = HelperOf(list.queue);
	m_next[std::exchange(helper.last_slot, slot)].store(slot, std::memory_order_relaxed);
	auto* const result      = &m_results[slot];
	// Else every place would in time keep the memory of the largest stage that ever used it.
	if (result->words.capacity() > MaxKeptWords || result->resources.flattened_srt.capacity() > MaxKeptWords ||
	    result->resources.images.capacity() > MaxKeptImages) [[unlikely]] {
		std::vector<uint32_t>().swap(result->words);
		result->resources      = {};
		result->specialization = {};
	}
	if (result->ranges.capacity() > MaxKeptRanges && FreesRanges()) [[unlikely]] {
		std::vector<Range>().swap(result->ranges);
	}
	result->list            = list.shared_from_this();
	result->plan            = plan;
	result->shader          = shader;
	result->shader_base     = base;
	result->user_data_count = count;
	result->user_data.fill(0);
	if (prefix != 0u && shader->back_half.load(std::memory_order_relaxed)) {
		result->user_data[0] = registers.value[Pm4::SPI_SHADER_USER_DATA_ADDR_LO_GS];
		result->user_data[1] = registers.value[Pm4::SPI_SHADER_USER_DATA_ADDR_HI_GS];
	}
	std::copy_n(registers.value.begin() + user_data_register, own, result->user_data.begin() + prefix);
	result->workgroup_counts = {};
	std::ranges::copy(dispatch.workgroup_counts, result->workgroup_counts.begin());
	result->indirect_args_address = dispatch.indirect_args_address;

	helper.log.gpu_words = shader->gpu_words.load(std::memory_order_acquire);
	const bool good      = Materialize(helper.log, *result, dispatch);
	if (!good) {
		// Counts as a miss, so that a shader the helper cannot do is soon left alone.
		shader->Missed();
	}
	Count(good ? Read : GaveUp);
	m_keys[slot].store(good ? key : 0u, std::memory_order_release);
}

bool TableReadAhead::Materialize(Log& log, Result& result, const SrtRuntime& dispatch) {
	// The GPU thread owns the resident heaps; it checks what is assumed here.
	struct ExpectedHeaps final: IR::ImageHeapSource {
		ExpectedHeaps(TableReadAhead& read_ahead, Result& stage): owner(read_ahead), result(stage) {}
		bool Acquire(const IR::ImageHeapRequest& request, IR::ImageHeapView& view) override {
			auto&       heap = result.heaps.emplace_back(Result::Heap {request, 0u, HeapView {request}});
			const auto& images = result.plan->info.images;
			heap.image = static_cast<uint32_t>(request.root - images.data());
			{
				// The table itself, else likely an older copy of it: one as large, else any, and of
				// those the one learned last.
				std::scoped_lock lock {owner.m_heap_mutex};
				const HeapView*  best      = nullptr;
				uint32_t         best_rank = 0;
				for (const auto& known: owner.m_heaps) {
					if (!known.SamePlaces(heap.view)) continue;
					const auto rank = known.base == heap.view.base   ? 3u
					                  : known.size == heap.view.size ? 2u
					                                                 : 1u;
					if (rank >= best_rank) {
						best      = &known;
						best_rank = rank;
					}
				}
				if (best == nullptr) throw GiveUp {};
				heap.view.kinds = best->kinds;
			}
			// Take fills in the slots.
			view = {.slot_count = static_cast<uint32_t>(heap.view.size / 4u), .kinds = heap.view.kinds};
			return true;
		}
		TableReadAhead& owner;
		Result&         result;
	} heap {*this, result};
	result.mappings = m_memory.mappings();
	result.words.clear();
	result.ranges.clear();
	result.assumed.clear();
	result.heaps.clear();
	log.result = &result;
	log.failed = log.check_failed = false;
	log.missing.clear();
	auto&       scratch = log.scratch;
	const auto& plan    = *result.plan;
	const SrtRuntime runtime {
	    .user_data                  = std::span(result.user_data).first(result.user_data_count),
	    .shader_base                = result.shader_base,
	    .read_specialization_memory = Log::ReadTable,
	    .workgroup_counts           = dispatch.workgroup_counts,
	    .indirect_args_address      = dispatch.indirect_args_address,
	    .indirect_group_size        = dispatch.indirect_group_size,
	    .image_heap                 = &heap,
	    .page_watchers              = IR::SrtServeAll,
	    .serve_load                 = Log::Serve,
	};
	try {
		scratch.srt_scratch.assign(plan.srt_scratch.size(), 0u);
		scratch.selector_keys.resize(std::max(scratch.selector_keys.size(), plan.selector_keys.size()));
		const bool good = IR::MaterializeResources(plan, runtime, result.resources, result.specialization);
		result.specialization_hash = good ? IR::HashSpecialization(result.specialization) : 0u;
		Count(FailedChecks, log.check_failed ? 1u : 0u);
		return good && !log.failed;
	} catch (const Common::CheckFailed&) {
		Count(FailedChecks);
	} catch (const GiveUp&) {
	} catch (const std::exception&) {
	}
	return false;
}

} // namespace Libs::Graphics
