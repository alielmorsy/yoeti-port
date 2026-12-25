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

// Materializes the resources of draws and dispatches on a helper thread, ahead of the GPU thread.
// The helper goes through a list as soon as the guest submits it. What it finds is a guess: the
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
		uint64_t words = 0, words_held = 0, compare_ns = 0; // Compared, and not because of a stamp.
		uint64_t buffers = 0, buffers_beside_gpu = 0, buffers_gpu_written = 0; // Check mode only.
		// Helper, by stage: read, and why not.
		uint64_t read = 0, passed = 0, no_program = 0, no_registers = 0, skipped = 0, gave_up = 0,
		         failed_checks = 0, no_room = 0;
		uint64_t lists = 0, cut_lists = 0, busy_ns = 0;
	};

	static constexpr uint32_t QueueCount = 57;

	class List;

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
	};

	// check: the GPU thread also does the work itself and compares. Other threads that take results
	// hold readers shared meanwhile.
	TableReadAhead(const Memory& memory, bool check, std::shared_mutex* readers = nullptr);
	~TableReadAhead();
	KYTY_CLASS_NO_COPY(TableReadAhead);

	// Any thread: hands a list to the helper, in the order of its queue.
	std::shared_ptr<List> Submit(uint32_t queue, std::span<const uint32_t> commands);
	// Ends the helper, in the middle of a list if need be. Results so far stay usable.
	void Stop();

	// GPU thread. A list may begin several times before it is complete.
	void Begin(List* list) { m_list = list; }
	void End(bool complete);
	void NextPacket(const uint32_t* packet, uint32_t opcode);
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
		// On pages with GPU-written bytes. Only the GPU thread knows which bytes those are, so nobody
		// compared these words yet.
		std::vector<Range>    open;
		std::vector<uint32_t> open_words;
		uint32_t              mappings = 0; // As the stamps need it.

		void Clear() {
			held.clear();
			open.clear();
			open_words.clear();
		}
	};
	// The same on any thread, for stages without image heaps. Without a result it could use, it
	// changes nothing, and the GPU thread finds the result as it was.
	bool TakeAhead(const Place& place, Taker& taker, const ResourcePlan& plan,
	               const SrtRuntime& runtime, Snapshot& resources, Specialization& specialization,
	               Origin& read, uint64_t* hash = nullptr);
	// GPU thread: false if what was read is known to have changed. Words on pages that have no stamp
	// and that the GPU did not write were compared when the result was taken, and are not again.
	[[nodiscard]] bool Holds(const Origin& read) const;
	// The source to put between a materialization and the resident heaps, so that the helper learns
	// what they are.
	ShaderRecompiler::IR::ImageHeapSource* Observe(ShaderRecompiler::IR::ImageHeapSource* heaps) {
		m_observer.source = heaps;
		return heaps != nullptr ? &m_observer : nullptr;
	}
	// Tells the helper which plan the shader at runtime.shader_base has. The plan must outlive it.
	void Learn(const ResourcePlan& plan, const SrtRuntime& runtime);

	[[nodiscard]] bool Checks() const { return m_check; }
	// GPU thread: the counts since the last call.
	Counts TakeCounts();
	// GPU thread, while no other thread takes results: adds the counts of one that did.
	void   AddCounts(Taker& taker);
	void   DumpDiagStats(FILE* out, double seconds);

private:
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
	struct Shader;
	struct Result;
	struct Registers;
	struct Log;
	enum HelperCount { Read, Passed, NoProgram, NoRegisters, Skipped, GaveUp, FailedChecks, NoRoom,
	                   Lists, CutLists, BusyNs, HelperCounts };

	static constexpr uint32_t ShaderSlots = 1u << 14u, ShaderProbes = 32;
	// A frame has up to about 12,000 stages, and the helper may be most of one ahead.
	static constexpr uint32_t ResultSlots = 1u << 15u, ResultProbes = 16;

	void    Run(const std::stop_token& stop);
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
	bool    Materialize(Result& result, const SrtRuntime& dispatch);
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
	// Results by packet and stage; the helper fills them, the GPU thread takes them. A key of 0 marks
	// a free slot. The keys lie apart so that a search touches few cache lines.
	std::unique_ptr<std::atomic<uint64_t>[]> m_keys;
	std::unique_ptr<Result[]>                m_results;
	// Where the helper put the result after this one; a hint for the prefetch only.
	std::unique_ptr<std::atomic<uint32_t>[]> m_next;

	// Written by the GPU thread, under the lock and only if it is free; read by the helper.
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
	std::shared_mutex* const                                     m_readers;
	std::array<std::atomic<uint64_t>, HelperCounts> m_helper_counts {};

	std::unique_ptr<Registers[]> m_registers; // Helper only, by queue.
	std::unique_ptr<Log>         m_log;       // Helper only.
	uint32_t                     m_last_slot = 0; // Helper only.

	std::mutex                        m_mutex;
	std::condition_variable_any       m_ready;
	std::deque<std::shared_ptr<List>> m_lists;
	uint64_t                          m_serial  = 0;
	bool                              m_stopped = false;
	std::jthread                      m_thread;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_TABLEREADAHEAD_H_
