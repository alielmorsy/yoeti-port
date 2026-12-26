#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_TABLEREADAHEAD_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_TABLEREADAHEAD_H_

#include "common/common.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "kernel/memory.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

// Materializes the resources of draws and dispatches on helper threads, ahead of the GPU thread.
// A helper goes through a list as soon as the guest submits it. Queue 0 and the other queues have
// one each, as the GPU thread puts compute lists between the parts of a long graphics list that its
// helper is still reading. What a helper finds is a guess: the
// GPU thread takes it only if the shader, its inputs and every word read are still the same, and
// else does the work as without the helper. The helper never makes the GPU thread wait, reads
// guest memory only through its backing, and gives a stage up when anything about it is unusual.
class TableReadAhead {
public:
	using ResourcePlan   = ShaderRecompiler::IR::ResourcePlan;
	using Snapshot       = ShaderRecompiler::IR::ResourceSnapshot;
	using Specialization = ShaderRecompiler::IR::ResourceSpecialization;
	using SrtRuntime     = ShaderRecompiler::IR::SrtRuntime;
	using Words          = LibKernel::Memory::TableWords;

	struct Memory {
		// Any thread: copies guest bytes, or returns false. Never faults or waits.
		bool (*read)(uint64_t address, void* data, uint64_t size);
		// Any thread: the same for packets and register lists the first one cannot read.
		bool (*read_host)(uint64_t address, void* data, uint64_t size) = LibKernel::Memory::TryReadHost;
		// GPU thread: what the GPU thread would read there now, compared with these words.
		Words (*compare)(uint64_t address, std::span<const uint32_t> words);
		// Any thread: words read from a page after its stamp need no comparison while it holds and
		// no mapping changed. There is no stamp, but 0, while a change could go unnoticed.
		uint32_t (*stamp)(uint64_t address)             = LibKernel::Memory::WatchedPageStamp;
		bool (*holds)(uint64_t address, uint32_t stamp) = LibKernel::Memory::HasPageStamp;
		uint32_t (*mappings)()                          = LibKernel::Memory::MappingEpoch;
		// Helper, before it reads a list: closes the pages the guest wrote for it, so their stamps
		// hold and the GPU thread finds them closed.
		void (*close_written)()                         = LibKernel::Memory::CloseWrittenPages;
	};

	struct Counts {
		// GPU thread, by stage.
		uint64_t used = 0, overtaken = 0, unread = 0, other_program = 0, other_inputs = 0,
		         changed = 0, gpu_written = 0, other_heap = 0, wrong = 0;
		uint64_t used_heaps = 0; // Of the used ones.
		uint64_t read_here  = 0; // Stages read by ReadHere.
		uint64_t assumed_words = 0, assumed_wrongly = 0; // Checked on the GPU thread, and stages given up for one.
		uint64_t words = 0, words_held = 0, compare_ns = 0; // Compared, and not because of a stamp.
		uint64_t buffers = 0, buffers_beside_gpu = 0, buffers_gpu_written = 0; // Check mode only.
		// Helper, by stage: read, and why not.
		uint64_t read = 0, passed = 0, no_program = 0, no_registers = 0, skipped = 0, gave_up = 0,
		         failed_checks = 0, no_room = 0;
		uint64_t lists = 0, cut_lists = 0, resumed = 0, busy_ns = 0;
		// Of the above, those of lists of other queues than 0.
		uint64_t compute_overtaken = 0, compute_unread = 0, compute_lists = 0, compute_cut_lists = 0,
		         compute_busy_ns = 0;
		std::array<uint64_t, 7> cuts {}; // By Cut.
	};

	static constexpr uint32_t QueueCount = 57;
	static constexpr uint32_t MaxHelpers = 2;
	// KYTY_READ_AHEAD_HELPERS=1: one helper reads the lists of all queues, as before.
	static uint32_t           HelpersWanted();

	class List;
	struct Reader;
	struct Shader;

	// Where a draw or dispatch stands in the lists, which with the stage names its results.
	struct Place {
		List*           list   = nullptr;
		const uint32_t* packet = nullptr;
	};
	struct Range {
		uint64_t address = 0;
		uint32_t count   = 0; // Words, within one page if there is a stamp.
		uint32_t stamp   = 0; // Of the page, from before the words were read.
	};
	// What a thread that takes results keeps between them.
	struct Taker {
		Counts              counts;
		uint32_t            taken      = 0;
		const ResourcePlan* known_plan = nullptr; // Of the last result used, whose shader is known.
		uint64_t            known_base = 0;
		std::shared_ptr<Reader> reader; // Scratch of ReadHere, from its first call on.
		uint32_t                skips = 0; // Of ReadHere, for shaders with many misses.
		// Of the helper's result that the last TakeAhead turned down, if it did.
		Shader*                 rejected = nullptr;
	};

	// check: the GPU thread also does the work itself and compares. Other threads that take results
	// hold readers shared meanwhile.
	TableReadAhead(const Memory& memory, bool check, std::shared_mutex* readers = nullptr,
	               uint32_t helpers = HelpersWanted());
	~TableReadAhead();
	KYTY_CLASS_NO_COPY(TableReadAhead);

	// Any thread: hands a list to its queue's helper, in the order of the queue.
	std::shared_ptr<List> Submit(uint32_t queue, std::span<const uint32_t> commands);
	// Ends the helpers, in the middle of a list if need be. Results so far stay usable.
	void Stop();

	// GPU thread. A list may begin several times before it is complete.
	void Begin(List* list) { m_list = list; }
	void End(bool complete);
	// True if the helper left the list and has not read this draw or dispatch: it could not follow the
	// list from here on, or found another way through it than the GPU thread, which decides with
	// the values of now. Resume then lets it go on.
	bool NextPacket(const uint32_t* packet, uint32_t opcode);
	// Hands the helper the list from the packet of the last NextPacket on: what is left of each open
	// buffer, the innermost first, and the shader registers as offset and value.
	void Resume(std::vector<std::span<const uint32_t>>            rest,
	            std::vector<std::pair<uint32_t, uint32_t>> registers, uint64_t dispatch_base);
	[[nodiscard]] Place Here() const;
	// Goes back to a draw of the list whose packet was passed over, and forth again.
	void GoTo(const Place& place);
	void NextBuffer(bool beside_gpu_written, bool gpu_written);
	// Fills resources and specialization as MaterializeResources would, or returns false.
	// Acquires the image heaps of the stage from runtime.image_heap, as the materialization does.
	// hash receives HashSpecialization of the specialization, which saves reading it to compare.
	bool Take(const ResourcePlan& plan, const SrtRuntime& runtime, Snapshot& resources,
	          Specialization& specialization, uint64_t* hash = nullptr);
	// What was read for a result that another thread took.
	struct Origin {
		std::vector<Range> held; // On pages with a stamp, which was current when it was taken.
		// Without a stamp that would tell of a change, so the GPU thread compares the words when the
		// result is used. On pages with GPU-written bytes nobody has compared them yet: only the GPU
		// thread knows which bytes those are.
		std::vector<Range>    open;
		std::vector<uint32_t> open_words;
		std::vector<uint64_t> assumed; // Words left to the GPU, which must have written them. See LearnGpuWords.
		uint32_t              mappings = 0; // As the stamps need it.
		uint64_t              shader_base = 0; // After ReadHere, until NoteUse.
		Shader*               shader = nullptr; // Whose stage it is, for NoteUse.

		void Clear() {
			held.clear();
			open.clear();
			open_words.clear();
			assumed.clear();
			shader_base = 0;
			shader      = nullptr;
		}
	};
	// The same on any thread, for stages without image heaps. Without a result it could use, it
	// changes nothing, and the GPU thread finds the result as it was.
	bool TakeAhead(const Place& place, Taker& taker, const ResourcePlan& plan,
	               const SrtRuntime& runtime, Snapshot& resources, Specialization& specialization,
	               Origin& read, uint64_t* hash = nullptr);
	// Any thread but the GPU thread and the helper: reads the stage itself, for one that the helper
	// passed or has not come to. The rest is as for TakeAhead. False also for shaders that the
	// helper does not know yet, as only the GPU thread can tell it about them (Learn).
	bool ReadHere(Taker& taker, const ResourcePlan& plan, const SrtRuntime& runtime,
	              Snapshot& resources, Specialization& specialization, Origin& read,
	              uint64_t* hash = nullptr);
	// GPU thread: false if what was read has changed since.
	[[nodiscard]] bool Holds(const Origin& read);
	// GPU thread: whether the result could be used. Other threads read shaders whose results mostly
	// cannot only now and then.
	void NoteUse(Origin& read, bool used);
	// The source to put between a materialization and the resident heaps, so that the helper learns
	// what they are.
	ShaderRecompiler::IR::ImageHeapSource* Observe(ShaderRecompiler::IR::ImageHeapSource* heaps) {
		m_observer.source = heaps;
		return heaps != nullptr ? &m_observer : nullptr;
	}
	// Tells the helper which plan the shader at runtime.shader_base has. The plan must outlive it.
	void Learn(const ResourcePlan& plan, const SrtRuntime& runtime);
	// GPU thread, after it materialized a stage itself and read back what the host needs. Only this thread knows which bytes the GPU wrote,
	// and it leaves such words to the GPU. The others now do so for the same flattened words of the shader,
	// and a result holds only if this thread finds each of them GPU-written at its turn: then it would
	// have left out just these, and every other word is compared or stamped as always.
	// The words change only once eight more stages found other ones than results were used, so that a
	// few draws with another kind of table do not cost all others their results.
	void LearnGpuWords(const ResourcePlan& plan, const SrtRuntime& runtime, const Snapshot& resources);

	[[nodiscard]] bool Checks() const { return m_check; }
	// GPU thread: the counts since the last call.
	Counts TakeCounts();
	// GPU thread, while no other thread takes results: adds the counts of one that did.
	void   AddCounts(Taker& taker);
	void   DumpDiagStats(FILE* out, double seconds);

private:
	// GPU thread: whether the GPU wrote all these words and nobody read them back.
	[[nodiscard]] bool GpuWrote(std::span<const uint64_t> assumed, Counts& counts) const;
	// A view of a resident image heap, as the GPU thread last got it. Where its slots are is not
	// kept: the guest moves its tables, and Take asks for them anyway.
	struct HeapView {
		HeapView(const ShaderRecompiler::IR::ImageHeapRequest& request);
		// Whether both probe the same places of their tables.
		[[nodiscard]] bool SamePlaces(const HeapView& other) const;

		uint64_t                            base = 0, size = 0, step = 0, first = 0, limit = 0;
		ShaderRecompiler::IR::ImageResource root; // What the heap keeps of the request's.
		std::vector<ShaderRecompiler::IR::DescriptorValue> kinds;
	};
	struct Observer final: ShaderRecompiler::IR::ImageHeapSource {
		explicit Observer(TableReadAhead& read_ahead): owner(read_ahead) {}
		bool Acquire(const ShaderRecompiler::IR::ImageHeapRequest& request,
		             ShaderRecompiler::IR::ImageHeapView&          view) override;

		TableReadAhead&                        owner;
		ShaderRecompiler::IR::ImageHeapSource* source = nullptr;
	};
	struct Result;
	struct Registers;
	struct Log;
	struct Helper;
	// Lists, CutLists and BusyNs are those of queue 0 only.
	enum HelperCount { Read, Passed, NoProgram, NoRegisters, Skipped, GaveUp, FailedChecks, NoRoom,
	                   Lists, CutLists, Resumed, BusyNs, ComputeLists, ComputeCutLists, ComputeBusyNs,
	                   HelperCounts };
	// Why the helper left a list before its end.
	enum class Cut { Done, Limit, Unmapped, Packet, RegisterList, Branch, Failed };

	static constexpr uint32_t ShaderSlots = 1u << 14u, ShaderProbes = 32;
	// A frame has up to about 12,000 stages, and the helper may be most of one ahead.
	static constexpr uint32_t ResultSlots = 1u << 15u, ResultProbes = 16;

	void    Run(Helper& helper, const std::stop_token& stop);
	Helper& HelperOf(uint32_t queue) const;
	bool    ReadList(List& list, Registers& registers, const std::stop_token& stop);
	bool    ReadPackets(uint64_t address, void* data, uint64_t size) const;
	// Counts the reason and returns false.
	bool    Leave(Cut reason, uint64_t address = 0, uint32_t header = 0);
	// AcquireHeaps for the GPU thread; without, a result with heaps is left alone.
	template <bool GpuThread>
	bool    TakeResult(const Place& place, Taker& taker, const ResourcePlan& plan,
	                   const SrtRuntime& runtime, Snapshot& resources, Specialization& specialization,
	                   Origin* read, uint64_t* hash);
	bool    ReadBuffer(List& list, Registers& registers, uint64_t address, uint32_t count,
	                   uint32_t depth, const std::stop_token& stop);
	void    ReadStage(List& list, const Registers& registers, const uint32_t* packet,
	                  uint32_t address_register, uint32_t rsrc2_register, uint32_t user_data_register,
	                  const SrtRuntime& dispatch);
	bool    Materialize(Log& log, Result& result, const SrtRuntime& dispatch);
	bool    AcquireHeaps(Result& result, const ResourcePlan& plan, const SrtRuntime& runtime);
	Shader* FindShader(uint64_t base, bool insert);
	void    PrefetchAfter(uint32_t slot) const;
	// Takes over the free or finished slot for a new result; ResultSlots when there is none.
	uint32_t Claim(uint64_t key);
	void    Count(HelperCount what, uint64_t amount = 1) {
		m_helper_counts[what].fetch_add(amount, std::memory_order_relaxed);
	}

	const Memory m_memory;
	const bool   m_check;

	std::unique_ptr<Shader[]> m_shaders; // By base address; the GPU thread adds.
	// Results by packet and stage; the helpers fill them, the GPU thread takes them. A key of 0 marks
	// a free slot. The keys lie apart so that a search touches few cache lines.
	std::unique_ptr<std::atomic<uint64_t>[]> m_keys;
	std::unique_ptr<Result[]>                m_results;
	// Where the helper put the result after this one; a hint for the prefetch only.
	std::unique_ptr<std::atomic<uint32_t>[]> m_next;

	// Written by the GPU thread, under the lock and only if it is free; read by the helpers.
	std::mutex            m_heap_mutex;
	std::vector<HeapView> m_heaps; // The one learned last at the end.
	Observer              m_observer {*this};

	List*          m_list = nullptr;
	Taker          m_taker;
	Snapshot       m_check_resources;
	Specialization m_check_specialization;
	// Programs of one shader that differ in other state usually have the same plan: the plan the
	// helper uses for it, or itself. The GPU thread adds, with m_readers held.
	std::unordered_map<const ResourcePlan*, const ResourcePlan*> m_same_plan;
	std::deque<std::vector<uint32_t>>                            m_gpu_words; // GPU thread adds, see Shader.
	std::vector<uint32_t>                                        m_learned_words; // Scratch.
	std::shared_mutex* const                                     m_readers;
	std::array<std::atomic<uint64_t>, HelperCounts> m_helper_counts {};

	std::array<std::atomic<uint64_t>, 7> m_cuts {};
	std::atomic<uint32_t>        m_cuts_told {0};
	std::unique_ptr<Registers[]> m_registers; // By queue, for the queue's helper only.

	std::mutex m_mutex; // Also for the lists of each helper.
	uint64_t   m_serial  = 0;
	bool       m_stopped = false;
	std::array<std::unique_ptr<Helper>, MaxHelpers> m_helpers; // The second is null if one reads all.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_TABLEREADAHEAD_H_
