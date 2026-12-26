#include "graphics/host_gpu/renderer/pipeline/tableReadAhead.h"

#include "SrtWalkerTestMemory.h"
#include "common/assert.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <thread>

namespace {

using namespace Libs::Graphics;
namespace IR = ShaderRecompiler::IR;
using Words  = TableReadAhead::Words;

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "TableReadAheadTests: failed: %s\n", text);
		std::abort();
	}
}

// Guest memory at addresses that nothing maps, so any direct access ends the test.
constexpr uint64_t GuestBase = 0x1000000000ull;
constexpr uint64_t GuestSize = 0x100000;
constexpr uint64_t Trap      = GuestBase + 0x200000; // A read here fails a check.
constexpr uint64_t Slow      = GuestBase + 0x300000; // A read here takes 1 ms.

struct Guest {
	static inline std::vector<uint32_t> words;
	static inline std::shared_mutex     mutex;
	static inline uint64_t              gpu_written = 0;
	static inline bool                  blind       = false; // Compare finds no difference.
	static inline uint64_t              racing      = 0;     // Changes right after it compared equal.
	static inline std::atomic<uint32_t> slow_reads {0};
	static inline std::atomic_bool      hold {false}; // A read of Slow lasts until this ends.
	static inline std::array<std::atomic<uint32_t>, GuestSize / 0x1000u> stamps {};
	static inline std::atomic<uint32_t> mappings {0};
	static inline std::atomic<uint32_t> compared {0}; // Calls of Compare.
	static inline uint64_t              written_on_read = 0; // Changes right after it was read.

	static void Reset() {
		words.assign(GuestSize / 4u, 0u);
		gpu_written = 0;
		blind       = false;
		racing      = 0;
		slow_reads  = 0;
		for (auto& stamp: stamps) stamp = 0;
		mappings = compared = 0;
		written_on_read     = 0;
	}
	static void Write(uint64_t address, std::span<const uint32_t> data) {
		std::unique_lock lock(mutex);
		std::ranges::copy(data, words.begin() + static_cast<ptrdiff_t>((address - GuestBase) / 4u));
	}
	static bool Read(uint64_t address, void* data, uint64_t size) {
		EXIT_IF(address == Trap);
		if (address == Slow) {
			slow_reads++;
			do std::this_thread::sleep_for(std::chrono::milliseconds(1));
			while (hold);
			std::memset(data, 0, size);
			return true;
		}
		if (address < GuestBase || size > GuestSize || address - GuestBase > GuestSize - size) {
			return false;
		}
		{
			std::shared_lock lock(mutex);
			std::memcpy(data, reinterpret_cast<const uint8_t*>(words.data()) + (address - GuestBase), size);
		}
		if (written_on_read == address) {
			written_on_read = 0;
			Write(address, std::array {0x7000u});
			StampOf(address) += 2u;
		}
		return true;
	}
	static std::atomic<uint32_t>& StampOf(uint64_t address) { return stamps[(address - GuestBase) / 0x1000u]; }
	static uint32_t Stamp(uint64_t address) {
		return address >= GuestBase && address < GuestBase + GuestSize ? StampOf(address).load() : 0u;
	}
	static bool     Holds(uint64_t address, uint32_t stamp) { return StampOf(address) == stamp; }
	static uint32_t Mappings() { return mappings; }
	static Words Compare(uint64_t address, std::span<const uint32_t> expected) {
		++compared;
		if (gpu_written >= address && gpu_written < address + expected.size_bytes()) {
			return Words::GpuWritten;
		}
		std::vector<uint32_t> now(expected.size());
		const bool same = blind || (Read(address, now.data(), expected.size_bytes()) &&
		                            std::ranges::equal(now, expected));
		if (same && racing == address) {
			racing = 0;
			Write(address + 8u, std::array {0x55u});
		}
		return same ? Words::Same : Words::Changed;
	}
	static uint64_t KYTY_SYSV_ABI Serve(uint64_t, uint64_t address) {
		uint32_t word = 0;
		return Read(address, &word, sizeof(word)) ? word : 0u;
	}
	static uint64_t KYTY_SYSV_ABI ServeOrDefer(uint64_t rip, uint64_t address) {
		return address == gpu_written && IR::DeferSrtWalkerLoad(rip, address) ? 1u : Serve(rip, address);
	}
	static bool ReadTable(void*, uint64_t address, std::span<uint32_t> values) {
		return Read(address, values.data(), values.size_bytes());
	}
};

constexpr TableReadAhead::Memory TestMemory {.read = Guest::Read, .compare = Guest::Compare};
constexpr TableReadAhead::Memory StampedMemory {.read     = Guest::Read,
                                                .compare  = Guest::Compare,
                                                .stamp    = Guest::Stamp,
                                                .holds    = Guest::Holds,
                                                .mappings = Guest::Mappings};

// A program whose buffer descriptor lies where user data dwords first and first + 1 point.
// loose: it also reads the word after the descriptor, for the shader alone.
IR::ResourcePlan TablePlan(ShaderType stage, uint32_t first = 0, bool loose = false) {
	IR::Program program;
	program.stage             = stage;
	program.srt_plan_complete = program.resource_tracking_complete = true;
	program.user_data_count   = first + 2u;
	auto&      block = AddValueBlock(program);
	const auto emit  = [&](IR::ValueOpcode opcode, std::initializer_list<IR::Value> args) {
		return IR::Value(&block.AppendNewInst(opcode, args));
	};
	const auto user = [&](uint32_t index) {
		return emit(IR::ValueOpcode::GetUserData, {IR::Value(static_cast<IR::ScalarReg>(index))});
	};
	const auto           handle = emit(IR::ValueOpcode::GetAddressResource, {user(first), user(first + 1u)});
	IR::DescriptorSource source;
	source.dword_count = 4;
	for (uint32_t i = 0; i < (loose ? 5u : 4u); ++i) {
		const auto word = emit(IR::ValueOpcode::LoadAddressU32,
		                       {handle, IR::Value(i * 4u), IR::Value(0u), IR::Value(true)});
		word.Instruction()->SetFlags(IR::MemoryFlags {.index = i});
		program.memory_info.push_back({.kind = IR::ResourceKind::ScalarAddress, .planning_only = true});
		program.srt_reads.push_back({word, i});
		if (i < 4u) source.dwords[i] = word;
	}
	program.descriptor_sources.push_back(source);
	program.info.buffers.push_back({.source = 0});
	return IR::ExtractResourcePlan(program);
}

IR::SrtRuntime DirectRuntime(std::span<const uint32_t> user_data, uint64_t shader) {
	return {.user_data                  = user_data,
	        .shader_base                = shader,
	        .read_specialization_memory = Guest::ReadTable,
	        .page_watchers              = IR::SrtServeAll,
	        .serve_load                 = Guest::Serve};
}

// Builds a list in guest memory and remembers where its draws and dispatches are.
struct Commands {
	uint64_t                     base;
	std::vector<uint32_t>        words;
	std::vector<const uint32_t*> work;

	void Packet(uint32_t opcode, std::initializer_list<uint32_t> payload, uint32_t type = 0) {
		words.push_back(0xc0000000u | (static_cast<uint32_t>(payload.size() - 1u) << 16u) |
		                (opcode << 8u) | (type << 1u));
		words.insert(words.end(), payload);
	}
	void Shader(uint32_t address_register, uint32_t rsrc2_register, uint32_t user_register,
	            uint64_t shader, uint64_t table) {
		Packet(Pm4::IT_SET_SH_REG, {address_register, static_cast<uint32_t>(shader >> 8u),
		                            static_cast<uint32_t>(shader >> 40u)});
		Packet(Pm4::IT_SET_SH_REG, {rsrc2_register, 2u << 1u});
		Packet(Pm4::IT_SET_SH_REG, {user_register, static_cast<uint32_t>(table),
		                            static_cast<uint32_t>(table >> 32u)});
	}
	void Compute(uint64_t shader, uint64_t table) {
		Shader(Pm4::COMPUTE_PGM_LO, Pm4::COMPUTE_PGM_RSRC2, Pm4::COMPUTE_USER_DATA_0, shader, table);
	}
	void Dispatch() {
		work.push_back(reinterpret_cast<const uint32_t*>(base) + words.size());
		Packet(Pm4::IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u});
	}
	void Draw() {
		work.push_back(reinterpret_cast<const uint32_t*>(base) + words.size());
		Packet(Pm4::IT_DRAW_INDEX_AUTO, {3u, 2u});
	}
	void Buffer(const Commands& target, bool chain) {
		Packet(Pm4::IT_INDIRECT_BUFFER,
		       {static_cast<uint32_t>(target.base), static_cast<uint32_t>(target.base >> 32u),
		        static_cast<uint32_t>(target.words.size()) | (chain ? 1u << 20u : 0u)});
	}
	std::span<const uint32_t> Store() const {
		Guest::Write(base, words);
		return {reinterpret_cast<const uint32_t*>(base), words.size()};
	}
};

constexpr uint64_t ListAt  = GuestBase + 0x1000;
constexpr uint64_t OtherAt = GuestBase + 0x8000;
constexpr uint64_t TableAt = GuestBase + 0x40000;
constexpr uint64_t ShaderA = 0x2000000100ull;
constexpr uint64_t ShaderB = 0x2000000200ull;
constexpr uint32_t Leads   = 0; // Nothing is left alone in a list that has not begun.
constexpr uint32_t Total   = 12;

uint64_t Table(uint32_t index) { return TableAt + uint64_t {index} * 0x100u; }

void StoreTables() {
	for (uint32_t i = 0; i < 64u; ++i) {
		const std::array<uint32_t, 4> descriptor {0x1000u * (i + 1u), 16u << 16u, 64u + i, 0x31016facu};
		Guest::Write(Table(i), descriptor);
	}
}

// What the helper has counted since the last call, once it is through with `lists` more lists.
TableReadAhead::Counts Await(TableReadAhead& ahead, uint64_t lists = 1) {
	TableReadAhead::Counts sum;
	const auto             end = std::chrono::steady_clock::now() + std::chrono::seconds(20);
	while (sum.lists < lists) {
		Check(std::chrono::steady_clock::now() < end, "the helper did not finish a list");
		std::this_thread::sleep_for(std::chrono::microseconds(100));
		const auto counts = ahead.TakeCounts();
		sum.lists += counts.lists;
		sum.compute_lists += counts.compute_lists;
		sum.cut_lists += counts.cut_lists;
		sum.read += counts.read;
		sum.passed += counts.passed;
		sum.gave_up += counts.gave_up;
		sum.failed_checks += counts.failed_checks;
		sum.no_program += counts.no_program;
		sum.no_registers += counts.no_registers;
		sum.skipped += counts.skipped;
		sum.no_room += counts.no_room;
	}
	return sum;
}

struct Taken {
	IR::ResourceSnapshot       resources;
	IR::ResourceSpecialization specialization;
};

bool Take(TableReadAhead& ahead, const IR::ResourcePlan& plan, uint64_t shader, uint64_t table,
          Taken& taken) {
	const std::array user_data {static_cast<uint32_t>(table), static_cast<uint32_t>(table >> 32u)};
	constexpr std::array<uint32_t, 3> groups {1u, 1u, 1u};
	auto runtime = DirectRuntime(user_data, shader);
	if (plan.stage == ShaderType::Compute) runtime.workgroup_counts = groups;
	uint64_t   hash = 0;
	const bool used = ahead.Take(plan, runtime, taken.resources, taken.specialization, &hash);
	Check(!used || hash == IR::HashSpecialization(taken.specialization), "a result has another variant's hash");
	return used;
}

void Learn(TableReadAhead& ahead, const IR::ResourcePlan& plan, uint64_t shader) {
	const std::array<uint32_t, 2> user_data {1u, 0u};
	ahead.Learn(plan, DirectRuntime(user_data, shader));
}

bool SameAsDirect(const IR::ResourcePlan& plan, uint64_t shader, uint64_t table, const Taken& taken) {
	const std::array user_data {static_cast<uint32_t>(table), static_cast<uint32_t>(table >> 32u)};
	Taken direct;
	return IR::MaterializeResources(plan, DirectRuntime(user_data, shader), direct.resources,
	                                direct.specialization) &&
	       direct.resources.buffers == taken.resources.buffers &&
	       direct.resources.flattened_srt == taken.resources.flattened_srt &&
	       direct.resources.user_data == taken.resources.user_data &&
	       direct.resources.buffers.at(0).dwords[2] != 0u && direct.specialization == taken.specialization;
}

Commands Dispatches(uint32_t count = Total) {
	Commands list {ListAt};
	for (uint32_t i = 0; i < count; ++i) {
		list.Compute(ShaderA, Table(i));
		list.Dispatch();
	}
	return list;
}

// Results are used, and equal to what the GPU thread would have found. The memory of single tables
// changes, or the GPU writes it, between reading and use.
void TestUsedAndRejected(bool check) {
	Guest::Reset();
	StoreTables();
	const auto     plan = TablePlan(ShaderType::Compute);
	TableReadAhead ahead(TestMemory, check);
	Learn(ahead, plan, ShaderA);
	const auto commands = Dispatches();
	const auto list     = ahead.Submit(0, commands.Store());
	const auto counts   = Await(ahead);
	Check(counts.read == Total - Leads && counts.passed == Leads && counts.cut_lists == 0,
	      "the helper did not read every dispatch after its lead");

	Guest::Write(Table(6) + 8u, std::array {0x77u});
	Guest::gpu_written = Table(8) + 4u;
	ahead.Begin(list.get());
	for (uint32_t i = 0; i < Total; ++i) {
		ahead.NextPacket(commands.work[i], Pm4::IT_DISPATCH_DIRECT);
		ahead.NextPacket(commands.work[i], Pm4::IT_DISPATCH_DIRECT); // Suspended and run again.
		Taken      taken;
		const bool used = Take(ahead, plan, ShaderA, Table(i), taken);
		Check(used == (i >= Leads && i != 6u && i != 8u), "a result was wrongly used or rejected");
		Check(!used || SameAsDirect(plan, ShaderA, Table(i), taken), "a used result differs");
		Check(!Take(ahead, plan, ShaderA, Table(i), taken), "a result was used twice");
	}
	ahead.End(true);
	const auto done = ahead.TakeCounts();
	Check(done.used == Total - Leads - 2u && done.changed == 1u && done.gpu_written == 1u &&
	          done.wrong == 0u && done.overtaken == 0u,
	      "the reasons were not counted");
}

// Other user data, shader or workgroup counts than the helper saw; a result nobody can compare
// right shows up in check mode.
void TestOtherInputs() {
	Guest::Reset();
	StoreTables();
	const auto     plan = TablePlan(ShaderType::Compute), other = TablePlan(ShaderType::Compute),
	           longer = TablePlan(ShaderType::Compute, 1);
	TableReadAhead ahead(TestMemory, true);
	Learn(ahead, plan, ShaderA);
	const auto commands = Dispatches();
	const auto list     = ahead.Submit(3, commands.Store());
	Await(ahead);
	ahead.Begin(list.get());
	const auto go = [&](uint32_t index) {
		ahead.NextPacket(commands.work[index], Pm4::IT_DISPATCH_DIRECT);
	};
	Taken taken;
	go(4);
	Check(!Take(ahead, plan, ShaderA, Table(5), taken), "other user data was accepted");
	go(5);
	Check(!Take(ahead, other, ShaderA, Table(5), taken), "another program was accepted");
	go(6);
	Check(!Take(ahead, plan, ShaderB, Table(6), taken), "another shader address was accepted");
	Learn(ahead, other, ShaderA);
	Learn(ahead, longer, ShaderB);
	Learn(ahead, plan, ShaderB);
	go(8);
	Check(Take(ahead, other, ShaderA, Table(8), taken), "a program with the same plan was rejected");
	go(9);
	Check(!Take(ahead, longer, ShaderA, Table(9), taken), "a program with another plan was accepted");
	Guest::Write(Table(7) + 8u, std::array {0x99u});
	Guest::blind = true;
	go(7);
	Check(!Take(ahead, plan, ShaderA, Table(7), taken), "check mode let a wrong result through");
	const auto counts = ahead.TakeCounts();
	Check(counts.other_inputs == 2u && counts.other_program == 2u && counts.wrong == 1u,
	      "wrong inputs were not counted");
	ahead.End(true);
}

// The group counts of a dispatch, or where the GPU finds them, belong to the inputs. In check mode a
// word that changes after the comparison is a change, not a wrong result.
void TestDispatchInputs() {
	Guest::Reset();
	StoreTables();
	const auto     plan = TablePlan(ShaderType::Compute);
	TableReadAhead ahead(TestMemory, true);
	Learn(ahead, plan, ShaderA);
	auto commands = Dispatches(8);
	for (uint32_t i = 8; i < 10u; ++i) {
		commands.Compute(ShaderA, Table(i));
		commands.work.push_back(reinterpret_cast<const uint32_t*>(commands.base) + commands.words.size());
		commands.Packet(Pm4::IT_DISPATCH_INDIRECT, {static_cast<uint32_t>(OtherAt),
		                                            static_cast<uint32_t>(OtherAt >> 32u), 1u});
	}
	// Counts threads in groups of a size that no packet has set.
	commands.Compute(ShaderA, Table(0));
	commands.Packet(Pm4::IT_DISPATCH_INDIRECT, {static_cast<uint32_t>(OtherAt), static_cast<uint32_t>(OtherAt >> 32u),
	                                            1u | Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS});
	const auto list = ahead.Submit(0, commands.Store());
	const auto read = Await(ahead);
	Check(read.read == 10u && read.no_registers == 1u, "a dispatch was not read, or one of unknown group size was");
	ahead.Begin(list.get());
	const auto take = [&](uint32_t index, std::array<uint32_t, 3> groups, uint64_t args) {
		const std::array user_data {static_cast<uint32_t>(Table(index)),
		                            static_cast<uint32_t>(Table(index) >> 32u)};
		auto runtime = DirectRuntime(user_data, ShaderA);
		runtime.workgroup_counts      = groups;
		runtime.indirect_args_address = args;
		Taken taken;
		ahead.NextPacket(commands.work[index], args != 0 ? Pm4::IT_DISPATCH_INDIRECT : Pm4::IT_DISPATCH_DIRECT);
		return ahead.Take(plan, runtime, taken.resources, taken.specialization);
	};
	Check(take(4, {1u, 1u, 1u}, 0), "equal group counts were rejected");
	Check(!take(5, {1u, 2u, 1u}, 0), "other group counts were accepted");
	Check(take(8, {}, OtherAt), "an indirect dispatch was rejected");
	Check(!take(9, {}, OtherAt + 0x10u), "other indirect arguments were accepted");
	Guest::racing = Table(6);
	Check(!take(6, {1u, 1u, 1u}, 0), "a table that changed meanwhile was used in check mode");
	Check(take(7, {1u, 1u, 1u}, 0), "a table was rejected without a reason");
	const auto counts = ahead.TakeCounts();
	Check(counts.other_inputs == 2u && counts.used == 3u, "the inputs of dispatches were not counted");
	Check(counts.wrong == 0u && counts.changed == 1u, "a change during the check counted as a wrong result");
	ahead.End(true);
}

// Sixteen shaders fail at first, and one of them always. The others must come back.
void TestRetryReachesEveryShader() {
	Guest::Reset();
	StoreTables();
	constexpr uint32_t shaders = 16;
	const auto         plan    = TablePlan(ShaderType::Compute);
	TableReadAhead     ahead(TestMemory, false);
	Commands           commands {ListAt};
	for (uint32_t i = 0; i < Leads; ++i) {
		commands.Compute(ShaderA + 0x10000u, Table(0));
		commands.Dispatch();
	}
	const auto table = [](uint32_t i) { return i == shaders - 1u ? uint64_t {0xdead00000000ull} : Table(i); };
	for (uint32_t i = 0; i < shaders; ++i) {
		Learn(ahead, plan, ShaderA + i * 0x100u);
		commands.Compute(ShaderA + i * 0x100u, table(i));
		commands.Dispatch();
	}
	const auto                    stored = commands.Store();
	std::array<uint32_t, shaders> used {};
	constexpr uint32_t failing = 40, rounds = 128; // Enough misses that every shader is skipped.
	for (uint32_t round = 0; round < rounds; ++round) {
		const auto list = ahead.Submit(0, stored);
		Await(ahead);
		ahead.Begin(list.get());
		for (uint32_t i = 0; i < shaders; ++i) {
			if (round < failing) Guest::Write(Table(i) + 8u, std::array {1000u + round * shaders + i});
			Taken taken;
			ahead.NextPacket(commands.work[Leads + i], Pm4::IT_DISPATCH_DIRECT);
			used[i] += Take(ahead, plan, ShaderA + i * 0x100u, table(i), taken) ? 1u : 0u;
		}
		ahead.End(true);
	}
	const auto back = std::ranges::count_if(used, [](uint32_t count) { return count >= 64u; });
	std::printf("TableReadAheadTests: %d of %u shaders came back\n", static_cast<int>(back), shaders - 1u);
	Check(back == shaders - 1u, "a shader that is useful again was never tried");
}

// Tables and buffers nothing maps, a check that fails in the helper, and lists of garbage: only the
// stage or the list at hand is given up.
void TestBadMemory() {
	Guest::Reset();
	StoreTables();
	const auto     plan = TablePlan(ShaderType::Compute);
	TableReadAhead ahead(TestMemory, false);
	Learn(ahead, plan, ShaderA);
	Commands commands {ListAt};
	for (uint32_t i = 0; i < Leads; ++i) {
		commands.Compute(ShaderA, Table(i));
		commands.Dispatch();
	}
	for (const auto table: {GuestBase + GuestSize - 8u, uint64_t {0xdead00000000ull}, Trap, Table(9)}) {
		commands.Compute(ShaderA, table);
		commands.Dispatch();
	}
	auto list   = ahead.Submit(0, commands.Store());
	auto counts = Await(ahead);
	Check(counts.read == 1u && counts.gave_up == 3u && counts.failed_checks == 1u && counts.cut_lists == 0u,
	      "a bad table was not given up alone");
	ahead.Begin(list.get());
	Taken taken;
	for (uint32_t i = 0; i < commands.work.size(); ++i) {
		ahead.NextPacket(commands.work[i], Pm4::IT_DISPATCH_DIRECT);
		Check(Take(ahead, plan, ShaderA, i == Leads + 3u ? Table(9) : Table(i), taken) == (i == Leads + 3u),
		      "a result came out of unmapped memory");
	}
	ahead.End(true);

	// The buffer itself fails a check or is not mapped.
	for (const auto address: {Trap, GuestBase + GuestSize}) {
		(void)ahead.Submit(0, {reinterpret_cast<const uint32_t*>(address), 16u});
		counts = Await(ahead);
		Check(counts.cut_lists == 1u && counts.failed_checks == (address == Trap ? 1u : 0u),
		      "a bad buffer was not given up");
	}

	std::mt19937 random(1);
	constexpr std::array opcodes {Pm4::IT_SET_SH_REG,         Pm4::IT_SET_SH_REG_INDIRECT,
	                              Pm4::IT_SET_CONTEXT_REG,    Pm4::IT_SET_CONTEXT_REG_INDIRECT,
	                              Pm4::IT_INDIRECT_BUFFER,    Pm4::IT_DISPATCH_DIRECT,
	                              Pm4::IT_DISPATCH_INDIRECT,  Pm4::IT_DRAW_INDEX_AUTO,
	                              Pm4::IT_SET_BASE,           Pm4::IT_SET_UCONFIG_REG,
	                              Pm4::IT_NOP,                Pm4::IT_CLEAR_STATE};
	for (uint32_t round = 0; round < 3000u; ++round) {
		std::vector<uint32_t> garbage(64);
		for (auto& word: garbage) {
			const auto kind = random() % 4u;
			word            = kind == 0 ? 0xc0000000u | (random() % 14u) << 16u |
			                       opcodes[random() % opcodes.size()] << 8u
			                : kind == 1 ? static_cast<uint32_t>(ListAt) + random() % 256u
			                : kind == 2 ? static_cast<uint32_t>(GuestBase >> 32u)
			                            : static_cast<uint32_t>(random());
		}
		Guest::Write(ListAt, garbage);
		(void)ahead.Submit(round % TableReadAhead::QueueCount,
		                   {reinterpret_cast<const uint32_t*>(ListAt), garbage.size()});
		if (round % 64u == 63u) Await(ahead, 64);
	}
	Await(ahead, 3000u % 64u);
	list = ahead.Submit(0, commands.Store());
	Check(Await(ahead).read == 1u, "the helper did not survive garbage");
}

// Called and chained buffers, register lists, a reset queue and the stages of a draw.
void TestPackets() {
	Guest::Reset();
	StoreTables();
	const auto compute = TablePlan(ShaderType::Compute), vertex = TablePlan(ShaderType::Mesh, 8),
	           pixel = TablePlan(ShaderType::Pixel);
	TableReadAhead ahead(TestMemory, false);
	Learn(ahead, compute, ShaderA);
	Learn(ahead, pixel, ShaderB);
	constexpr uint64_t      ShaderC = 0x2000000300ull;
	std::array<uint32_t, 10> merged {};
	merged[8] = static_cast<uint32_t>(Table(20));
	merged[9] = static_cast<uint32_t>(Table(20) >> 32u);
	ahead.Learn(vertex, DirectRuntime(merged, ShaderC));

	Commands called {OtherAt}, last {OtherAt + 0x2000};
	for (uint32_t i = 0; i < Leads; ++i) called.Dispatch(); // Nothing is known about the shader yet.
	called.Compute(ShaderA, Table(10));
	called.Dispatch();
	last.Dispatch(); // Registers go on over a chain.
	last.Shader(Pm4::SPI_SHADER_PGM_LO_ES, Pm4::SPI_SHADER_PGM_RSRC2_GS, Pm4::SPI_SHADER_USER_DATA_GS_0,
	            ShaderC, Table(20));
	// The pixel shader's registers come from a list.
	const std::array<uint32_t, 10> pairs {
	    Pm4::SPI_SHADER_PGM_LO_PS, static_cast<uint32_t>(ShaderB >> 8u),
	    Pm4::SPI_SHADER_PGM_HI_PS | 0x10000000u, static_cast<uint32_t>(ShaderB >> 40u),
	    Pm4::SPI_SHADER_PGM_RSRC2_PS, 2u << 1u,
	    Pm4::SPI_SHADER_USER_DATA_PS_0, static_cast<uint32_t>(Table(21)),
	    Pm4::SPI_SHADER_USER_DATA_PS_0 + 1u, static_cast<uint32_t>(Table(21) >> 32u)};
	Guest::Write(OtherAt + 0x4000, pairs);
	last.Packet(Pm4::IT_SET_SH_REG_INDIRECT,
	            {static_cast<uint32_t>(OtherAt + 0x4000), static_cast<uint32_t>(OtherAt >> 32u), 0u, 5u});
	last.Draw();
	// Without a color target or an effect no pixel shader runs.
	last.Packet(Pm4::IT_SET_CONTEXT_REG, {Pm4::CB_TARGET_MASK, 0u});
	last.Packet(Pm4::IT_SET_CONTEXT_REG, {Pm4::DB_SHADER_CONTROL, 0u});
	last.Draw();
	// After a reset every register is known, and no shader is set.
	last.Packet(Pm4::IT_SET_UCONFIG_REG, {Pm4::SQ_THREAD_TRACE_USERDATA_2,
	                                      Pm4::USERDATA_TAG_RESET_QUEUE | Pm4::ResetQueueOp::ShState});
	last.words[last.words.size() - 3u] |= 1u << 2u; // R = 1.
	last.Dispatch();
	Commands list {ListAt};
	called.Store();
	list.Buffer(called, false);
	last.Store();
	list.Buffer(last, true);
	list.Dispatch(); // Behind a chain, so it never runs.
	const auto submitted = ahead.Submit(0, list.Store());
	const auto counts    = Await(ahead);
	Check(counts.read == 5u && counts.cut_lists == 0u && counts.passed == Leads,
	      "calls, chains or register lists were not followed");

	ahead.Begin(submitted.get());
	const auto expect = [&](const uint32_t* packet, uint32_t opcode, const IR::ResourcePlan& plan,
	                        uint64_t shader, std::span<const uint32_t> user_data, bool used) {
		constexpr std::array<uint32_t, 3> groups {1u, 1u, 1u};
		auto runtime = DirectRuntime(user_data, shader);
		if (plan.stage == ShaderType::Compute) runtime.workgroup_counts = groups;
		Taken taken;
		ahead.NextPacket(packet, opcode);
		Check(ahead.Take(plan, runtime, taken.resources, taken.specialization) == used,
		      "a stage of a called or chained buffer was not read right");
	};
	const auto user = [](uint32_t table) {
		return std::array {static_cast<uint32_t>(Table(table)), static_cast<uint32_t>(Table(table) >> 32u)};
	};
	expect(called.work[Leads], Pm4::IT_DISPATCH_DIRECT, compute, ShaderA, user(10), true);
	expect(last.work[0], Pm4::IT_DISPATCH_DIRECT, compute, ShaderA, user(10), true);
	expect(last.work[1], Pm4::IT_DRAW_INDEX_AUTO, pixel, ShaderB, user(21), true);
	expect(last.work[1], Pm4::IT_DRAW_INDEX_AUTO, vertex, ShaderC, merged, true);
	expect(last.work[2], Pm4::IT_DRAW_INDEX_AUTO, pixel, ShaderB, user(21), false);
	expect(last.work[2], Pm4::IT_DRAW_INDEX_AUTO, vertex, ShaderC, merged, true);
	ahead.End(true);
}

// Stopping in the middle of a list neither waits for its end nor loses what was read; the GPU thread
// overtakes a helper that is gone, and passes one that is slow.
void TestStopAndOvertaking() {
	Guest::Reset();
	StoreTables();
	const auto     plan = TablePlan(ShaderType::Compute);
	TableReadAhead ahead(TestMemory, false, nullptr, 2);
	Learn(ahead, plan, ShaderA);
	Commands commands = Dispatches(6);
	for (uint32_t i = 0; i < 2000u; ++i) {
		commands.Compute(ShaderA, Slow);
		commands.Dispatch();
	}
	Guest::hold = true;
	auto list   = ahead.Submit(0, commands.Store());
	(void)ahead.Submit(1, commands.Store());
	while (Guest::slow_reads < 2u) std::this_thread::yield(); // One of each helper.
	Guest::hold      = false;
	const auto start = std::chrono::steady_clock::now();
	ahead.Stop();
	Check(std::chrono::steady_clock::now() - start < std::chrono::seconds(1) && Guest::slow_reads < 1000u,
	      "the helper went on after it was stopped");
	Check(ahead.Submit(0, commands.Store()) == nullptr, "a stopped helper took a list");
	ahead.Begin(list.get());
	Taken taken;
	for (uint32_t i = 0; i < 6u; ++i) {
		ahead.NextPacket(commands.work[i], Pm4::IT_DISPATCH_DIRECT);
		Check(Take(ahead, plan, ShaderA, Table(i), taken) == (i >= Leads), "a finished result was lost");
	}
	Check(ahead.TakeCounts().cut_lists == 2u, "a stopped helper read its list to the end");
	for (size_t i = 6; i < commands.work.size(); ++i)
		ahead.NextPacket(commands.work[i], Pm4::IT_DISPATCH_DIRECT);
	Check(!Take(ahead, plan, ShaderA, Slow, taken) && ahead.TakeCounts().overtaken == 1u,
	      "an overtaken helper was not counted");
	ahead.End(true);

	// A list that is done meanwhile is dropped.
	TableReadAhead second(TestMemory, false);
	Learn(second, plan, ShaderA);
	Guest::slow_reads = 0;
	list = second.Submit(0, commands.Store());
	while (Guest::slow_reads == 0) std::this_thread::yield();
	second.Begin(list.get());
	second.End(true);
	Check(Await(second).cut_lists == 1u && Guest::slow_reads < 1000u, "a finished list was read on");
}

// A called buffer the guest fills only after the submission. The helper leaves the list there; once the
// GPU thread gets there, the helper reads on from its place, with its registers.
// beside: all that in another queue than 0, whose helper is busy with a list meanwhile.
void TestResume(bool beside) {
	Guest::Reset();
	StoreTables();
	const auto     plan = TablePlan(ShaderType::Compute);
	TableReadAhead ahead(TestMemory, false, nullptr, 2);
	Learn(ahead, plan, ShaderA);
	if (beside) {
		Commands slow {OtherAt + 0x1000};
		slow.Compute(ShaderA, Slow);
		slow.Dispatch();
		Guest::hold = true;
		(void)ahead.Submit(0, slow.Store());
		while (Guest::slow_reads == 0) std::this_thread::yield();
	}
	constexpr uint32_t Before = 4, Calls = 8, After = 200;
	Commands           called {OtherAt}, list {ListAt};
	for (uint32_t i = 0; i < Calls; ++i) called.Dispatch(); // With the registers of the caller.
	for (uint32_t i = 0; i < Before; ++i) {
		list.Compute(ShaderA, Table(i));
		list.Dispatch();
	}
	list.Buffer(called, false);
	const auto behind = list.words.size();
	for (uint32_t i = 0; i < After; ++i) {
		list.Compute(ShaderA, Table(i % 64u));
		list.Dispatch();
	}
	Guest::Write(OtherAt, std::array {0x12345678u});
	const auto commands  = list.Store();
	const auto submitted = ahead.Submit(beside ? 1 : 0, commands);
	auto       counts    = Await(ahead);
	Check(counts.read == Before && counts.cut_lists == 1u, "an unwritten buffer did not end the list");

	const auto rest = called.Store();
	ahead.Begin(submitted.get());
	Taken taken;
	for (uint32_t i = 0; i < Before; ++i) {
		Check(!ahead.NextPacket(list.work[i], Pm4::IT_DISPATCH_DIRECT), "a list was resumed too early");
		Check(Take(ahead, plan, ShaderA, Table(i), taken), "a result from before the gap was lost");
	}
	Check(ahead.NextPacket(called.work[0], Pm4::IT_DISPATCH_DIRECT), "a list left early was not resumed");
	const auto table = Table(Before - 1u);
	ahead.Resume({rest, commands.subspan(behind)},
	             {{Pm4::COMPUTE_PGM_LO, static_cast<uint32_t>(ShaderA >> 8u)},
	              {Pm4::COMPUTE_PGM_LO + 1u, static_cast<uint32_t>(ShaderA >> 40u)},
	              {Pm4::COMPUTE_PGM_RSRC2, 2u << 1u},
	              {Pm4::COMPUTE_USER_DATA_0, static_cast<uint32_t>(table)},
	              {Pm4::COMPUTE_USER_DATA_0 + 1u, static_cast<uint32_t>(table >> 32u)}},
	             0);
	counts = Await(ahead);
	Check(counts.read + counts.passed == Calls + After && counts.passed <= 8u && counts.cut_lists == 0u,
	      "a resumed list was not read to its end");
	const auto passed = counts.passed;
	Check(Take(ahead, plan, ShaderA, table, taken) == (passed == 0u), "a passed dispatch has a result");
	for (uint32_t i = 1; i < Calls + After; ++i) {
		const bool inside = i < Calls;
		Check(!ahead.NextPacket(inside ? called.work[i] : list.work[Before + i - Calls],
		                        Pm4::IT_DISPATCH_DIRECT),
		      "a list read to its end was resumed");
		Check(Take(ahead, plan, ShaderA, inside ? table : Table((i - Calls) % 64u), taken) == (i >= passed),
		      "a result of a resumed list was not used");
	}
	ahead.End(true);
	Guest::hold = false;
}

// A register list in memory that is not the guest's own, as constant ones of the game's image are.
void TestHostRegisterList() {
	Guest::Reset();
	StoreTables();
	const auto plan   = TablePlan(ShaderType::Compute);
	auto       memory = TestMemory;
	static const std::array<uint32_t, 4> pairs {
	    Pm4::COMPUTE_USER_DATA_0, static_cast<uint32_t>(Table(5)),
	    Pm4::COMPUTE_USER_DATA_0 + 1u, static_cast<uint32_t>(Table(5) >> 32u)};
	constexpr uint64_t Host = 0x7000000000ull;
	memory.read_host = +[](uint64_t address, void* data, uint64_t size) {
		if (address != Host || size != sizeof(pairs)) return false;
		std::memcpy(data, pairs.data(), size);
		return true;
	};
	TableReadAhead ahead(memory, false);
	Learn(ahead, plan, ShaderA);
	Commands commands {ListAt};
	commands.Compute(ShaderA, Table(4));
	commands.Packet(Pm4::IT_SET_SH_REG_INDIRECT,
	                {static_cast<uint32_t>(Host), static_cast<uint32_t>(Host >> 32u), 0u, 2u});
	commands.Dispatch();
	const auto list = ahead.Submit(0, commands.Store());
	Check(Await(ahead).cut_lists == 0u, "a register list outside guest memory ended the list");
	ahead.Begin(list.get());
	ahead.NextPacket(commands.work[0], Pm4::IT_DISPATCH_DIRECT);
	Taken taken;
	Check(Take(ahead, plan, ShaderA, Table(5), taken), "a register list outside guest memory was not used");
	ahead.End(true);
}

// Words on pages that kept their stamp are not compared; all others are, whatever the reason.
void TestStampedPages(bool check) {
	Guest::Reset();
	for (auto& stamp: Guest::stamps) stamp = 1;
	constexpr uint32_t count = 8;
	// One table per page, and one that goes on in the next page.
	const auto table = [](uint32_t i) { return TableAt + uint64_t {i} * 0x2000u + (i == 7u ? 0xff8u : 0u); };
	const auto store = [&] {
		for (uint32_t i = 0; i < count; ++i) {
			Guest::Write(table(i), std::array<uint32_t, 4> {0x1000u * (i + 1u), 16u << 16u, 64u + i, 0x31016facu});
		}
	};
	const auto     plan = TablePlan(ShaderType::Compute);
	TableReadAhead ahead(StampedMemory, check);
	Learn(ahead, plan, ShaderA);
	Commands commands {ListAt};
	for (uint32_t i = 0; i < count; ++i) {
		commands.Compute(ShaderA, table(i));
		commands.Dispatch();
	}
	const auto stored = commands.Store();
	// Returns which results were used after the change.
	const auto run = [&](auto&& change) {
		const auto list = ahead.Submit(0, stored);
		Check(Await(ahead).read == count, "a table was not read");
		change();
		Guest::compared = 0;
		ahead.Begin(list.get());
		uint32_t used = 0;
		for (uint32_t i = 0; i < count; ++i) {
			Taken taken;
			ahead.NextPacket(commands.work[i], Pm4::IT_DISPATCH_DIRECT);
			const bool good = Take(ahead, plan, ShaderA, table(i), taken);
			Check(!good || SameAsDirect(plan, ShaderA, table(i), taken), "a used result differs");
			used |= good ? 1u << i : 0u;
			Learn(ahead, plan, ShaderA);
		}
		ahead.End(true);
		return used;
	};
	constexpr uint32_t all = (1u << count) - 1u;
	store();
	Check(run([] {}) == all && Guest::compared == 0u, "unchanged pages were compared");
	auto counts = ahead.TakeCounts();
	Check(counts.words == 0u && counts.words_held == count * 4u, "words on unchanged pages were not counted");

	Check(run([&] {
		      Guest::Write(table(1) + 8u, std::array {0x99u}); // Opened, written and closed again.
		      Guest::StampOf(table(1)) += 2u;
		      Guest::StampOf(table(2)) += 2u; // Something else on the page changed.
		      Guest::Write(table(7) + 8u, std::array {0x99u}); // On the second page only.
		      Guest::StampOf(table(7) + 8u) += 2u;
	      }) == (all & ~(1u << 1u | 1u << 7u)) &&
	          Guest::compared == 3u,
	      "a changed page was not compared, or an unchanged one was");

	store();
	Guest::StampOf(table(3)) = 0u; // Never protected.
	Check(run([&] { Guest::Write(table(3) + 8u, std::array {0x99u}); }) == (all & ~(1u << 3u)),
	      "a page without a stamp was not compared");
	Guest::StampOf(table(3)) = 1u;

	// Mapped elsewhere meanwhile and written there: no stamp shows it.
	store();
	Check(run([&] {
		      Guest::Write(table(4) + 8u, std::array {0x99u});
		      ++Guest::mappings;
	      }) == (all & ~(1u << 4u)),
	      "stamps from before a mapping changed were trusted");

	// The page changes just after the helper read it, so the stamp must be from before.
	store();
	Guest::written_on_read = table(5);
	Check(run([] {}) == (all & ~(1u << 5u)), "a page that changed while it was read was trusted");
	Check(ahead.TakeCounts().wrong == 0u, "a stamped page gave a wrong result");
}

// Several threads take the results of one list at once, each by its place. Every result goes to one
// of them, equal to what the GPU thread would have found, and one that no longer holds to nobody.
// The ranges tell of a later write.
void TestTakenAhead() {
	Guest::Reset();
	for (auto& stamp: Guest::stamps) stamp = 1;
	constexpr uint32_t count = 60;
	StoreTables();
	const auto        plan = TablePlan(ShaderType::Compute), other = TablePlan(ShaderType::Compute);
	std::shared_mutex readers;
	TableReadAhead    ahead(StampedMemory, false, &readers);
	Learn(ahead, plan, ShaderA);
	Learn(ahead, other, ShaderA); // The same plan, known by another name.
	const auto commands = Dispatches(count);
	const auto stored   = commands.Store();
	uint32_t   open     = 0; // Results with words nobody could compare yet.
	for (uint32_t round = 0; round < 50u; ++round) {
		const auto list = ahead.Submit(0, stored);
		Check(Await(ahead).read == count, "a table was not read");
		Guest::Write(Table(9) + 8u, std::array {0x500u + round});
		Guest::StampOf(Table(9)) += 2u;
		// The GPU wrote words of table 20, whose page also lost its stamps.
		Guest::StampOf(Table(20)) = 0u;
		Guest::gpu_written        = Table(20) + 4u;
		ahead.Begin(list.get());
		ahead.NextPacket(commands.work[0], Pm4::IT_DISPATCH_DIRECT);
		const auto                             here = ahead.Here();
		std::array<TableReadAhead::Origin, count> reads;
		std::array<std::atomic<uint32_t>, count> taken {};
		std::array<Taken, count>                 results;
		std::array<uint64_t, count>              hashes {};
		std::array<TableReadAhead::Taker, 3>     takers;
		{
			std::vector<std::jthread> threads;
			for (auto& taker: takers) {
				threads.emplace_back([&] {
					const std::shared_lock lock {readers};
					for (uint32_t i = 0; i < count; ++i) {
						const std::array user_data {static_cast<uint32_t>(Table(i)), static_cast<uint32_t>(Table(i) >> 32u)};
						constexpr std::array<uint32_t, 3> groups {1u, 1u, 1u};
						auto runtime             = DirectRuntime(user_data, ShaderA);
						runtime.workgroup_counts = groups;
						Taken                              mine;
						TableReadAhead::Origin             read;
						uint64_t                           hash = 0;
						if (!ahead.TakeAhead({here.list, commands.work[i]}, taker, i % 2u == 0 ? plan : other,
						                     runtime, mine.resources, mine.specialization, read, &hash)) {
							continue;
						}
						if (taken[i]++ == 0) {
							results[i] = std::move(mine);
							reads[i]   = std::move(read);
							hashes[i]  = hash;
						}
					}
				});
			}
		}
		for (uint32_t i = 0; i < count; ++i) {
			Check(taken[i] == (i == 9u ? 0u : 1u), "a result was lost, taken twice or outdated");
			Check(i == 9u || SameAsDirect(plan, ShaderA, Table(i), results[i]), "a thread took a wrong result");
			if (i == 9u) continue;
			Check(hashes[i] == IR::HashSpecialization(results[i].specialization), "a thread got another variant's hash");
			auto& read = reads[i];
			Check(ahead.Holds(read) == (i != 20u), "GPU-written words held, or others did not");
			Check(read.open.empty() == (Guest::Stamp(Table(i)) != 0),
			      "the words without a stamp were not kept, or others were");
			if (i == 20u) {
				open++;
				Guest::gpu_written = 0; // Another word of the page only.
				Check(ahead.Holds(read), "a page with other GPU-written words outdated a result");
				const auto word = read.open_words[2];
				read.open_words[2] ^= 1u;
				Check(!ahead.Holds(read), "changed words on a GPU-written page were not noticed");
				read.open_words[2] = word;
				++Guest::mappings;
				Check(!ahead.Holds(read), "a mapping changed since and nothing noticed");
				--Guest::mappings;
			} else if (Guest::Stamp(Table(i)) != 0) {
				Check(!read.held.empty(), "a page with a stamp was not kept");
				auto& stamp = Guest::StampOf(Table(i));
				stamp += 2u;
				Check(!ahead.Holds(read), "a page written since was not noticed");
				stamp -= 2u;
			}
		}
		// The result nobody could use is still there for the GPU thread, which counts why.
		ahead.NextPacket(commands.work[9], Pm4::IT_DISPATCH_DIRECT);
		Taken outdated;
		Check(!Take(ahead, plan, ShaderA, Table(9), outdated), "an outdated result was used");
		Guest::StampOf(Table(20)) = 1u;
		for (auto& taker: takers) ahead.AddCounts(taker);
		const auto counts = ahead.TakeCounts();
		Check(counts.used == count - 1u && counts.changed == 1u && counts.unread == 0u && counts.overtaken == 0u,
		      "the threads' results were not counted, or one they could not use was gone");
		ahead.End(true);
	}
	Check(open == 50u, "no result had words on a GPU-written page");

	// Check mode compares on the GPU thread, so it leaves everything to it.
	TableReadAhead checked(StampedMemory, true);
	Learn(checked, plan, ShaderA);
	const auto list = checked.Submit(0, stored);
	Await(checked);
	checked.Begin(list.get());
	checked.NextPacket(commands.work[0], Pm4::IT_DISPATCH_DIRECT);
	TableReadAhead::Taker taker;
	TableReadAhead::Origin read;
	Taken                 mine;
	const std::array user_data {static_cast<uint32_t>(Table(0)), static_cast<uint32_t>(Table(0) >> 32u)};
	Check(!checked.TakeAhead(checked.Here(), taker, plan, DirectRuntime(user_data, ShaderA), mine.resources,
	                         mine.specialization, read) &&
	          Take(checked, plan, ShaderA, Table(0), mine),
	      "a result was taken unchecked in check mode");
	checked.End(true);
}

// Words that a thread took from a page without a stamp are compared again when they are used: all of a
// table, and the part of one that ends on such a page.
void TestTakenWithoutStamp() {
	constexpr uint64_t page = OtherAt + 0x1000u;
	for (const uint64_t table: {page + 0x100u, page - 8u}) {
		Guest::Reset();
		Guest::StampOf(page - 8u) = 1u;
		const std::array descriptor {0x1000u, 0u, 16u, 0u};
		Guest::Write(table, descriptor);
		const auto        plan = TablePlan(ShaderType::Compute);
		std::shared_mutex readers;
		TableReadAhead    ahead(StampedMemory, false, &readers);
		Learn(ahead, plan, ShaderA);
		Commands commands {ListAt};
		commands.Compute(ShaderA, table);
		commands.Dispatch();
		const auto list = ahead.Submit(0, commands.Store());
		Check(Await(ahead).read == 1u, "the table was not read");
		ahead.Begin(list.get());
		ahead.NextPacket(commands.work[0], Pm4::IT_DISPATCH_DIRECT);
		const std::array user_data {static_cast<uint32_t>(table), static_cast<uint32_t>(table >> 32u)};
		constexpr std::array<uint32_t, 3> groups {1u, 1u, 1u};
		auto runtime             = DirectRuntime(user_data, ShaderA);
		runtime.workgroup_counts = groups;
		TableReadAhead::Taker  taker;
		TableReadAhead::Origin read;
		Taken                  taken;
		{
			const std::shared_lock lock {readers};
			Check(ahead.TakeAhead(ahead.Here(), taker, plan, runtime, taken.resources,
			                      taken.specialization, read),
			      "a table without a stamp was not taken");
		}
		Check(read.held.empty() == (table > page), "the part with a stamp was not kept by its stamp");
		Check(ahead.Holds(read), "an unchanged table did not hold");
		Guest::Write(table + 8u, std::array {17u});
		Check(!ahead.Holds(read), "a change without a stamp was not noticed");
		Guest::Write(table + 8u, std::array {16u});
		Check(ahead.Holds(read), "a table that reads the same did not hold");
		ahead.End(true);
	}
}

// A thread reads a stage itself that the helper has no result for, and notices what changes later.
void TestReadHere() {
	constexpr uint64_t stamped = OtherAt + 0x100u, plain = OtherAt + 0x1100u;
	Guest::Reset();
	Guest::StampOf(stamped) = 1u;
	const std::array descriptor {0x1000u, 0u, 16u, 0u};
	Guest::Write(stamped, descriptor);
	Guest::Write(plain, descriptor);
	const auto     plan = TablePlan(ShaderType::Compute);
	TableReadAhead ahead(StampedMemory, false), checked(StampedMemory, true);
	constexpr std::array<uint32_t, 3> groups {1u, 1u, 1u};
	TableReadAhead::Taker             taker;
	TableReadAhead::Origin            read;
	Taken                             taken, own;
	const auto here = [&](TableReadAhead& from, uint64_t table, uint64_t* hash) {
		const std::array user_data {static_cast<uint32_t>(table), static_cast<uint32_t>(table >> 32u)};
		auto             runtime = DirectRuntime(user_data, ShaderA);
		runtime.workgroup_counts = groups;
		return from.ReadHere(taker, plan, runtime, taken.resources, taken.specialization, read, hash) &&
		       IR::MaterializeResources(plan, runtime, own.resources, own.specialization);
	};
	uint64_t hash = 0;
	Check(!here(ahead, stamped, &hash), "a shader the helper does not know was not left to the GPU thread");
	Learn(ahead, plan, ShaderA);
	Learn(checked, plan, ShaderA);
	Check(!here(checked, stamped, &hash), "a stage was read unchecked in check mode");
	for (const uint64_t table: {stamped, plain, stamped}) {
		Check(here(ahead, table, &hash) && taken.resources.buffers == own.resources.buffers &&
		          taken.resources.user_data == own.resources.user_data &&
		          taken.specialization == own.specialization &&
		          hash == IR::HashSpecialization(own.specialization),
		      "a thread read something else than the GPU thread");
		Check(read.held.empty() == (table == plain) && read.open.empty() == (table == stamped),
		      "what tells of a change is wrong");
		Check(ahead.Holds(read), "an unchanged table did not hold");
	}
	Guest::StampOf(stamped) += 2u;
	Check(!ahead.Holds(read), "a change on a page with a stamp was not noticed");
	Check(here(ahead, plain, &hash), "the table was not read again");
	Guest::gpu_written = plain + 4u;
	Check(!ahead.Holds(read), "words the GPU wrote were used");
	Guest::gpu_written = 0;
	Guest::Write(plain + 8u, std::array {17u});
	Check(!ahead.Holds(read), "a change on a page without a stamp was not noticed");
	Check(!here(ahead, GuestBase + GuestSize, &hash), "a table outside the memory was read");
	Check(taker.counts.read_here == 4u, "the stages read were not counted");

	// A shader whose results are never used is only tried now and then, until one is used.
	Guest::Write(plain + 8u, std::array {16u});
	const auto tries = [&](bool used) {
		uint32_t reads = 0;
		for (uint32_t i = 0; i < 64u; ++i) {
			if (here(ahead, plain, &hash)) {
				reads++;
				ahead.NoteUse(read, used);
			}
		}
		return reads;
	};
	Check(tries(false) < 64u && tries(false) == 4u, "a shader whose results are useless was read every time");
	Check(tries(true) > 40u && tries(true) == 64u, "a shader whose results are used again was not read");
}

// A word the GPU wrote, which the GPU thread leaves to the GPU, is left out by the others too once they know
// of it. They are wrong if the GPU wrote another one, or this one was read back.
void TestLearnedGpuWords(bool check) {
	const char* setting = std::getenv("KYTY_ASSUME_GPU_WORDS");
	if (setting != nullptr && setting[0] == '0') {
		return;
	}
	Guest::Reset();
	StoreTables();
	constexpr uint32_t count = 8;
	const auto         loose = [](uint32_t table) { return Table(table) + 16u; };
	for (uint32_t i = 0; i < count; ++i) Guest::Write(loose(i), std::array {0x100u + i});
	const auto     plan = TablePlan(ShaderType::Compute, 0, true);
	TableReadAhead ahead(StampedMemory, check);
	Learn(ahead, plan, ShaderA);
	constexpr std::array<uint32_t, 3> groups {1u, 1u, 1u};
	// What the GPU thread does by itself.
	const auto direct = [&](uint32_t table, Taken& taken) {
		const std::array user_data {static_cast<uint32_t>(Table(table)), static_cast<uint32_t>(Table(table) >> 32u)};
		auto             runtime = DirectRuntime(user_data, ShaderA);
		runtime.workgroup_counts = groups;
		runtime.serve_load       = Guest::ServeOrDefer;
		Check(IR::MaterializeResources(plan, runtime, taken.resources, taken.specialization), "a table is not valid");
		return runtime;
	};
	const auto same = [](const Taken& a, const Taken& b) {
		return a.resources.buffers == b.resources.buffers && a.resources.flattened_srt == b.resources.flattened_srt &&
		       a.resources.gpu_srt_words == b.resources.gpu_srt_words && a.specialization == b.specialization;
	};
	const auto take = [&](uint32_t table, Taken& taken) {
		Taken      own;
		const auto runtime = direct(table, own);
		return ahead.Take(plan, runtime, taken.resources, taken.specialization) && same(taken, own);
	};
	const auto commands = Dispatches(count);
	const auto stored   = commands.Store();
	// Which of the results of one list are used, by table.
	const auto round = [&](auto&& before) {
		const auto list = ahead.Submit(0, stored);
		Check(Await(ahead).read == count, "a table was not read");
		ahead.Begin(list.get());
		uint32_t used = 0;
		for (uint32_t i = 0; i < count; ++i) {
			ahead.NextPacket(commands.work[i], Pm4::IT_DISPATCH_DIRECT);
			before(i);
			Taken taken;
			used |= take(i, taken) ? 1u << i : 0u;
		}
		ahead.End(true);
		return used;
	};
	Check(round([&](uint32_t i) { Guest::gpu_written = loose(i); }) == 0u, "a word of the GPU was used");
	Taken      own;
	const auto runtime = direct(count - 1u, own);
	Check(own.resources.gpu_srt_words.size() == 1u, "the word was not left to the GPU");
	Guest::gpu_written = loose(count - 1u);
	for (uint32_t i = 0; i < 7u; ++i) ahead.LearnGpuWords(plan, runtime, own.resources);
	Check(round([&](uint32_t i) { Guest::gpu_written = loose(i); }) == 0u, "a few draws were enough to learn a word");
	Guest::gpu_written = loose(count - 1u);
	ahead.LearnGpuWords(plan, runtime, own.resources);
	Check(round([&](uint32_t i) { Guest::gpu_written = loose(i); }) == 0xffu, "a word was not left to the GPU ahead");
	Check(round([&](uint32_t i) { Guest::gpu_written = i == 3u ? 0u : loose(i); }) == 0xf7u,
	      "a result without a word that the GPU did not write was used");
	Check(round([&](uint32_t i) { Guest::gpu_written = i == 5u ? Table(i) + 4u : loose(i); }) == 0xdfu,
	      "a result with a word that the GPU wrote was used");

	// The same for what the other threads read themselves.
	TableReadAhead::Taker  taker;
	TableReadAhead::Origin read;
	Taken                  taken;
	uint64_t               hash = 0;
	Guest::gpu_written          = loose(2);
	const auto reader           = direct(2, own);
	const bool here             = ahead.ReadHere(taker, plan, reader, taken.resources, taken.specialization, read, &hash);
	Check(here != check, "a thread did not read a stage, or did in check mode");
	if (here) {
		Check(same(taken, own) && ahead.Holds(read), "a thread did not leave the word to the GPU");
		Guest::gpu_written = 0;
		Check(!ahead.Holds(read), "a word that was read back stayed left to the GPU");
	}
	// Once the GPU no longer writes it, it is read again.
	Guest::gpu_written = 0;
	const auto other = direct(2, own);
	ahead.LearnGpuWords(plan, other, own.resources);
	Check(round([&](uint32_t i) { Guest::gpu_written = loose(i); }) == 0xffu, "one draw without the word changed the others");
	Guest::gpu_written = 0;
	const auto last = direct(2, own);
	for (uint32_t i = 0; i < 8u; ++i) ahead.LearnGpuWords(plan, last, own.resources);
	Check(round([](uint32_t) {}) == 0xffu, "a word stayed left to the GPU for good");
	// Among many tables of the CPU a single one of the GPU changes nothing, however often it comes.
	for (uint32_t i = 0; i < 40u; ++i) {
		const auto used = round([&](uint32_t table) { Guest::gpu_written = table == 4u ? loose(table) : 0u; });
		Check(used == 0xefu, "one table of the GPU cost those of the CPU their results");
		Guest::gpu_written = loose(4);
		const auto single = direct(4, own);
		ahead.LearnGpuWords(plan, single, own.resources);
	}
	Check(ahead.TakeCounts().wrong == 0u, "the check found a difference");
}

// The helper leaves a shader alone whose tables change after it read them, also if other threads read
// them again in time.
void TestHelperMissesBesideReads() {
	Guest::Reset();
	StoreTables();
	const auto     plan = TablePlan(ShaderType::Compute);
	TableReadAhead ahead(TestMemory, false);
	Learn(ahead, plan, ShaderA);
	const auto commands = Dispatches(64);
	const auto stored   = commands.Store();
	constexpr std::array<uint32_t, 3> groups {1u, 1u, 1u};
	TableReadAhead::Taker             taker;
	const auto run = [&](uint32_t records) {
		const auto list  = ahead.Submit(0, stored);
		const auto stage = Await(ahead).read;
		ahead.Begin(list.get());
		for (uint32_t i = 0; i < 64u; ++i) {
			Guest::Write(Table(i) + 8u, std::array {records});
			const std::array user_data {static_cast<uint32_t>(Table(i)), static_cast<uint32_t>(Table(i) >> 32u)};
			auto             runtime = DirectRuntime(user_data, ShaderA);
			runtime.workgroup_counts = groups;
			TableReadAhead::Origin read;
			Taken                  taken;
			const TableReadAhead::Place place {list.get(), commands.work[i]};
			Check(!ahead.TakeAhead(place, taker, plan, runtime, taken.resources, taken.specialization, read) &&
			          ahead.ReadHere(taker, plan, runtime, taken.resources, taken.specialization, read) &&
			          ahead.Holds(read),
			      "a table that changed was not read again");
			ahead.NoteUse(read, true);
		}
		ahead.End(true);
		return stage;
	};
	Check(run(1001u) == 64u && run(1002u) <= 4u, "the helper went on reading what nobody can use");
}

// In a list the GPU thread is already working on, the next few dispatches are left to it.
void TestLead() {
	Guest::Reset();
	StoreTables();
	const auto     plan = TablePlan(ShaderType::Compute);
	TableReadAhead ahead(TestMemory, false);
	Learn(ahead, plan, ShaderA);
	Commands first {OtherAt};
	first.Compute(ShaderA, Slow);
	first.Dispatch();
	Guest::hold = true;
	(void)ahead.Submit(0, first.Store());
	while (Guest::slow_reads == 0) std::this_thread::yield();
	const auto commands = Dispatches();
	const auto list     = ahead.Submit(0, commands.Store());
	ahead.Begin(list.get());
	ahead.NextPacket(commands.work[0], Pm4::IT_DISPATCH_DIRECT);
	Guest::hold = false;
	const auto counts = Await(ahead, 2);
	Check(counts.passed == 5u && counts.read == Total - 5u, "the helper did not keep its distance");
	Taken taken;
	Check(!Take(ahead, plan, ShaderA, Table(0), taken), "a dispatch the helper left alone had a result");
	ahead.NextPacket(commands.work[5], Pm4::IT_DISPATCH_DIRECT);
	Check(Take(ahead, plan, ShaderA, Table(5), taken), "the first dispatch after the lead had no result");
	ahead.End(true);
}

// While the helper of queue 0 is busy with a long list, those of the other queues are read, unless one
// helper reads all.
void TestOwnHelpers() {
	constexpr uint32_t Behind = 4;
	for (const uint32_t helpers: {1u, 2u}) {
		Guest::Reset();
		StoreTables();
		const auto     plan = TablePlan(ShaderType::Compute);
		TableReadAhead ahead(TestMemory, false, nullptr, helpers);
		Learn(ahead, plan, ShaderA);
		Commands graphics {OtherAt};
		graphics.Compute(ShaderA, Slow);
		graphics.Dispatch();
		for (uint32_t i = 0; i < Behind; ++i) {
			graphics.Compute(ShaderA, Table(20u + i));
			graphics.Dispatch();
		}
		Guest::hold     = true;
		const auto held = ahead.Submit(0, graphics.Store());
		while (Guest::slow_reads == 0) std::this_thread::yield();
		const auto commands = Dispatches();
		const auto list     = ahead.Submit(1, commands.Store());
		const auto take     = [&](TableReadAhead::List* from, const uint32_t* packet, uint32_t table) {
			ahead.Begin(from);
			ahead.NextPacket(packet, Pm4::IT_DISPATCH_DIRECT);
			Taken      taken;
			const bool used = Take(ahead, plan, ShaderA, Table(table), taken);
			ahead.End(false);
			return used && SameAsDirect(plan, ShaderA, Table(table), taken);
		};
		if (helpers == 1u) {
			std::this_thread::sleep_for(std::chrono::milliseconds(50));
			const auto counts = ahead.TakeCounts();
			Check(counts.read == 0u && counts.lists == 0u, "a single helper read two lists at once");
			Guest::hold = false;
			Check(Await(ahead, 2).read == Total + Behind, "a single helper did not read both lists");
		} else {
			const auto counts = Await(ahead);
			Check(counts.read == Total && counts.lists == 1u && counts.compute_lists == 1u,
			      "a compute list waited for a graphics list");
		}
		for (uint32_t i = 0; i < Total; ++i) {
			Check(take(list.get(), commands.work[i], i), "a result of a compute list was not used");
		}
		if (helpers == 2u) {
			Check(!take(held.get(), graphics.work[1], 20u), "a result was there before it was read");
			const auto missed = ahead.TakeCounts();
			Check(missed.overtaken == 1u && missed.compute_overtaken == 0u && missed.compute_unread == 0u,
			      "a graphics stage was counted as one of a compute list");
			Guest::hold       = false;
			const auto counts = Await(ahead);
			Check(counts.read + counts.passed == Behind && counts.compute_lists == 0u,
			      "the graphics list was not read on");
		} else {
			for (uint32_t i = 0; i < Behind; ++i) {
				Check(take(held.get(), graphics.work[1u + i], 20u + i), "a result of a graphics list was not used");
			}
		}
	}
}

// Both helpers fill the places, nearly all of them, while two threads take the results and others are
// left over from finished lists. Each result read goes to one taker, and is right.
void TestHelpersShareRoom() {
	Guest::Reset();
	StoreTables();
	constexpr uint32_t Rounds = 10, Lists = 9, Count = 3000, Tables = 64;
	const auto         plan = TablePlan(ShaderType::Compute);
	TableReadAhead     ahead(TestMemory, false, nullptr, 2);
	Learn(ahead, plan, ShaderA);
	Commands commands {ListAt};
	for (uint32_t i = 0; i < Count; ++i) {
		commands.Compute(ShaderA, Table(i % Tables));
		commands.Dispatch();
	}
	const auto stored = commands.Store();
	const auto finish = [&](TableReadAhead::List* list) {
		ahead.Begin(list);
		ahead.End(true);
	};
	uint64_t all = 0, no_room = 0;
	for (uint32_t round = 0; round < Rounds; ++round) {
		// Nobody takes these. Their places are free once they are finished, for either helper.
		const std::array left {ahead.Submit(0, stored), ahead.Submit(1, stored)};
		Await(ahead, left.size());
		for (const auto& list: left) finish(list.get());

		std::vector<std::shared_ptr<TableReadAhead::List>> lists;
		for (uint32_t i = 0; i < Lists; ++i) lists.push_back(ahead.Submit(i % 3u, stored));
		std::vector<std::atomic<uint32_t>> taken(size_t {Lists} * Count);
		const auto sweep = [&](TableReadAhead::Taker& taker) {
			for (uint32_t i = 0; i < taken.size(); ++i) {
				if (taken[i] != 0) continue;
				const auto       table = i % Count % Tables;
				const std::array user_data {static_cast<uint32_t>(Table(table)),
				                            static_cast<uint32_t>(Table(table) >> 32u)};
				constexpr std::array<uint32_t, 3> groups {1u, 1u, 1u};
				auto runtime             = DirectRuntime(user_data, ShaderA);
				runtime.workgroup_counts = groups;
				Taken                  mine;
				TableReadAhead::Origin read;
				if (!ahead.TakeAhead({lists[i / Count].get(), commands.work[i % Count]}, taker, plan, runtime,
				                     mine.resources, mine.specialization, read)) {
					continue;
				}
				const auto& buffer = mine.resources.buffers.at(0).dwords;
				Check(buffer[0] == 0x1000u * (table + 1u) && buffer[2] == 64u + table,
				      "a result was mixed up between the helpers");
				taken[i]++;
			}
		};
		std::atomic_bool       stop {false};
		TableReadAhead::Counts counts;
		{
			std::vector<std::jthread> takers;
			for (uint32_t i = 0; i < 2u; ++i) {
				takers.emplace_back([&] {
					TableReadAhead::Taker taker;
					while (!stop) sweep(taker);
				});
			}
			counts = Await(ahead, Lists);
			stop   = true;
		}
		// What a taker missed while a helper looked at its place is still there.
		TableReadAhead::Taker taker;
		sweep(taker);
		uint64_t used = 0;
		for (const auto& times: taken) {
			Check(times <= 1u, "a result was taken twice");
			used += times;
		}
		Check(counts.read + counts.no_room == taken.size(), "a stage was not read");
		Check(used == counts.read, "a result was lost between the helpers");
		all += used;
		no_room += counts.no_room;
		for (const auto& list: lists) finish(list.get());
	}
	std::printf("TableReadAheadTests: %llu results of two helpers taken, %llu without room\n",
	            static_cast<unsigned long long>(all), static_cast<unsigned long long>(no_room));
}

// Shaders with an image heap: the helper expects the kinds the GPU thread got last, and the GPU thread
// acquires the heap itself. Other kinds, or no view, reject the result. A table that only grew or moved
// does not, and neither do slots at another place.
void TestImageHeaps(bool check) {
	constexpr uint64_t HeapsAt = GuestBase + 0x60000;
	constexpr uint32_t count   = 12;
	constexpr uint32_t moves   = 12; // Together more tables than the helper remembers.
	struct Heaps final: IR::ImageHeapSource {
		std::array<uint64_t, count>                         slots {};
		std::array<std::vector<IR::DescriptorValue>, count> kinds;
		uint32_t                                            declined = UINT32_MAX;
		uint32_t                                            acquired = 0;
		bool Acquire(const IR::ImageHeapRequest& request, IR::ImageHeapView& view) override {
			const auto place = static_cast<uint32_t>((request.base - HeapsAt) / 0x400u);
			const auto index = place % count, moved = place / count;
			++acquired;
			if (index == declined) return false;
			view = {.slots      = slots[index] + moved * 0x100000000ull,
			        .slot_count = static_cast<uint32_t>(request.size / 4u) + moved,
			        .kinds      = kinds[index]};
			return true;
		}
	} heaps;
	Guest::Reset();
	const auto store = [&](uint32_t index, uint32_t entries, uint32_t moved = 0) {
		Guest::Write(Table(index), std::array {static_cast<uint32_t>(HeapsAt + (index + moved * count) * 0x400u),
		                                       static_cast<uint32_t>(HeapsAt >> 32u) | 32u << 16u, entries, 0x31016facu});
	};
	for (uint32_t i = 0; i < count; ++i) {
		heaps.slots[i] = 0x7000000000ull + i * 0x10000u;
		heaps.kinds[i] = {{ImageTableEntry(0x100u), 8u}};
		store(i, 4u + i);
	}
	// The GPU thread runs a program of its own with the plan the helper knows.
	const auto     first = IR::ExtractResourcePlan(ImageTableProgram()), plan = IR::ExtractResourcePlan(ImageTableProgram());
	TableReadAhead ahead(TestMemory, check);
	Learn(ahead, first, ShaderA);
	Learn(ahead, plan, ShaderA);
	const auto commands = Dispatches(count);
	const auto stored   = commands.Store();
	// Returns which dispatches used a result; a used one equals what the GPU thread finds.
	const auto run = [&](auto&& change, uint64_t read) {
		const auto list   = ahead.Submit(0, stored);
		const auto counts = Await(ahead);
		if (counts.read != read || counts.read + counts.gave_up + counts.skipped != count) {
			std::fprintf(stderr, "heap stages: read %llu of %llu expected, gave up %llu, skipped %llu, passed %llu, no program %llu\n",
			             static_cast<unsigned long long>(counts.read), static_cast<unsigned long long>(read),
			             static_cast<unsigned long long>(counts.gave_up), static_cast<unsigned long long>(counts.skipped),
			             static_cast<unsigned long long>(counts.passed), static_cast<unsigned long long>(counts.no_program));
		}
		Check(counts.read == read && counts.read + counts.gave_up + counts.skipped == count,
		      "stages with a heap were not read");
		change();
		ahead.Begin(list.get());
		uint32_t used = 0;
		for (uint32_t i = 0; i < count; ++i) {
			const std::array user_data {static_cast<uint32_t>(Table(i)), static_cast<uint32_t>(Table(i) >> 32u)};
			constexpr std::array<uint32_t, 3> groups {1u, 1u, 1u};
			auto runtime             = DirectRuntime(user_data, ShaderA);
			runtime.workgroup_counts = groups;
			runtime.image_heap       = ahead.Observe(&heaps);
			Taken taken, direct;
			ahead.NextPacket(commands.work[i], Pm4::IT_DISPATCH_DIRECT);
			heaps.acquired  = 0;
			const bool good = ahead.Take(plan, runtime, taken.resources, taken.specialization);
			Check(!good || heaps.acquired == (check ? 2u : 1u), "a result was used without acquiring its heap");
			// What the GPU thread does without a result, and compares with here.
			if (i != heaps.declined) {
				Check(IR::MaterializeResources(plan, runtime, direct.resources, direct.specialization), "no heap");
			}
			used |= good ? 1u << i : 0u;
			Check(!good || (direct.resources.images == taken.resources.images &&
			                direct.resources.flattened_srt == taken.resources.flattened_srt &&
			                direct.resources.specialization_reads == taken.resources.specialization_reads &&
			                direct.specialization == taken.specialization && direct.specialization.images[0].heap),
			      "a stage with a heap was read wrong");
		}
		ahead.End(true);
		return used;
	};
	constexpr uint32_t all = (1u << count) - 1u;
	Check(run([] {}, 0) == 0u, "a heap was used that the helper cannot know");
	// Now that they are known, all of them get results.
	uint32_t used = 0;
	for (uint32_t round = 0; round < 40u && used != all; ++round) {
		const auto list   = ahead.Submit(0, stored);
		const auto counts = Await(ahead);
		ahead.Begin(list.get());
		used = 0;
		for (uint32_t i = 0; i < count; ++i) {
			const std::array user_data {static_cast<uint32_t>(Table(i)), static_cast<uint32_t>(Table(i) >> 32u)};
			constexpr std::array<uint32_t, 3> groups {1u, 1u, 1u};
			auto runtime             = DirectRuntime(user_data, ShaderA);
			runtime.workgroup_counts = groups;
			runtime.image_heap       = ahead.Observe(&heaps);
			Taken taken;
			ahead.NextPacket(commands.work[i], Pm4::IT_DISPATCH_DIRECT);
			used |= ahead.Take(plan, runtime, taken.resources, taken.specialization) ? 1u << i : 0u;
		}
		ahead.End(true);
	}
	Check(used == all, "stages with heaps never got results");
	ahead.TakeCounts();
	store(6, 20); // The table grew before the helper read it.
	const auto changed = run([&] {
		heaps.slots[3] += 0x100000u;
		heaps.kinds[5].push_back({ImageTableEntry(0x200u), 8u});
		heaps.declined = 8;
	}, count);
	Check(changed == (all & ~(1u << 5u | 1u << 8u)), "a changed heap was accepted, or an unchanged one not");
	const auto counts = ahead.TakeCounts();
	// Other threads leave stages with heaps to the GPU thread, whose result stays.
	{
		const auto list = ahead.Submit(0, stored);
		Await(ahead);
		ahead.Begin(list.get());
		ahead.NextPacket(commands.work[0], Pm4::IT_DISPATCH_DIRECT);
		const std::array user_data {static_cast<uint32_t>(Table(0)), static_cast<uint32_t>(Table(0) >> 32u)};
		constexpr std::array<uint32_t, 3> groups {1u, 1u, 1u};
		auto runtime             = DirectRuntime(user_data, ShaderA);
		runtime.workgroup_counts = groups;
		runtime.image_heap       = ahead.Observe(&heaps);
		TableReadAhead::Taker taker;
		TableReadAhead::Origin read;
		Taken                 taken;
		heaps.acquired = 0;
		Check(!ahead.TakeAhead(ahead.Here(), taker, plan, runtime, taken.resources, taken.specialization, read) &&
		          heaps.acquired == 0 &&
		          ahead.Take(plan, runtime, taken.resources, taken.specialization),
		      "a stage with a heap was not left to the GPU thread");
		ahead.End(true);
		ahead.TakeCounts();
	}
	Check(counts.other_heap == 2u && counts.used_heaps == count - 2u && counts.wrong == 0u,
	      "changed heaps were not counted");
	heaps.declined = UINT32_MAX;
	Check(run([] {}, count) == all, "the helper did not learn the changed heaps");
	// Table 5 has kinds of its own, which its size tells apart. The oldest places are forgotten.
	for (uint32_t moved = 1; moved <= moves; ++moved) {
		for (uint32_t i = 0; i < count; ++i) store(i, i == 6u ? 20u : 4u + i, moved);
		Check(run([] {}, count) == all, "a table that moved was not expected");
	}
	Check(ahead.TakeCounts().wrong == 0u, "a table that moved gave a wrong result");
}

// A long frame's stages all find a place, though the GPU thread has not taken a single one yet.
void TestRoom() {
	Guest::Reset();
	StoreTables();
	const auto     plan = TablePlan(ShaderType::Compute);
	TableReadAhead ahead(TestMemory, false);
	Learn(ahead, plan, ShaderA);
	Commands commands {ListAt};
	commands.Compute(ShaderA, Table(0));
	for (uint32_t i = 0; i < 12000u; ++i) commands.Dispatch();
	const auto list   = ahead.Submit(0, commands.Store());
	const auto counts = Await(ahead);
	Check(counts.no_room <= 8u && counts.read + counts.no_room == commands.work.size(),
	      "a long list ran out of places");
	ahead.Begin(list.get());
	uint64_t used = 0;
	for (const auto* packet: commands.work) {
		Taken taken;
		ahead.NextPacket(packet, Pm4::IT_DISPATCH_DIRECT);
		used += Take(ahead, plan, ShaderA, Table(0), taken) ? 1u : 0u;
	}
	ahead.End(true);
	Check(used == counts.read, "a result of a long list was not found");
}

// A shader whose results never hold is tried only now and then; a thousand lists at once keep both
// threads busy on the same results.
void TestMissesAndLoad() {
	Guest::Reset();
	StoreTables();
	const auto     plan = TablePlan(ShaderType::Compute);
	TableReadAhead ahead(TestMemory, false);
	Learn(ahead, plan, ShaderA);
	const auto commands = Dispatches(64);
	const auto stored   = commands.Store();
	const auto run      = [&](bool gpu_written) {
		const auto list = ahead.Submit(0, stored);
		const auto read = Await(ahead).read;
		ahead.Begin(list.get());
		Taken taken;
		for (uint32_t i = 0; i < 64u; ++i) {
			Guest::gpu_written = gpu_written ? Table(i) : 0u;
			ahead.NextPacket(commands.work[i], Pm4::IT_DISPATCH_DIRECT);
			Check(!Take(ahead, plan, ShaderA, Table(i), taken) || !gpu_written, "GPU-written words were used");
		}
		ahead.End(true);
		return read;
	};
	Check(run(true) == 64u && run(true) <= 4u, "a useless shader was read again");
	uint64_t read = 0;
	for (uint32_t i = 0; i < 8u && read != 64u; ++i) read = run(false);
	Check(read == 64u, "a shader that is useful again was not read");

	// Some tables the GPU writes, even one after the other, do not cost the shader its other results.
	for (uint32_t round = 0; round < 8u; ++round) {
		const auto list = ahead.Submit(0, stored);
		Check(Await(ahead).read == 64u, "a shader that is mostly useful was skipped");
		ahead.Begin(list.get());
		Taken taken;
		for (uint32_t i = 0; i < 64u; ++i) {
			const bool gpu_written = i % 32u < 8u;
			Guest::gpu_written     = gpu_written ? Table(i) : 0u;
			ahead.NextPacket(commands.work[i], Pm4::IT_DISPATCH_DIRECT);
			Check(Take(ahead, plan, ShaderA, Table(i), taken) != gpu_written, "a result was wrongly used or rejected");
		}
		ahead.End(true);
	}
	Guest::gpu_written = 0;

	std::atomic_bool stop {false};
	std::thread      writer([&] {
		for (uint32_t i = 0; !stop; ++i) Guest::Write(Table(i % 64u) + 8u, std::array {64u + i % 7u});
	});
	ahead.TakeCounts();
	uint64_t used = 0;
	for (uint32_t round = 0; round < 1000u; ++round) {
		const auto list = ahead.Submit(round % 3u, stored);
		ahead.Begin(list.get());
		Taken taken;
		for (uint32_t i = 0; i < 64u; ++i) {
			ahead.NextPacket(commands.work[i], Pm4::IT_DISPATCH_DIRECT);
			if (Take(ahead, plan, ShaderA, Table(i), taken)) {
				const auto& buffer = taken.resources.buffers.at(0).dwords;
				Check(buffer[0] == 0x1000u * (i + 1u) && buffer[2] >= 64u && buffer[2] < 128u,
				      "a result was mixed up under load");
				used++;
			}
			if (i % 8u == 0) std::this_thread::yield();
		}
		ahead.End(true);
	}
	stop = true;
	writer.join();
	std::printf("TableReadAheadTests: %llu results used under load\n", static_cast<unsigned long long>(used));
}

} // namespace

int main() {
	for (const bool check: {false, true}) TestUsedAndRejected(check);
	TestOtherInputs();
	TestDispatchInputs();
	TestRetryReachesEveryShader();
	TestBadMemory();
	TestPackets();
	TestStopAndOvertaking();
	for (const bool beside: {false, true}) TestResume(beside);
	TestHostRegisterList();
	TestLead();
	TestOwnHelpers();
	TestHelpersShareRoom();
	TestTakenAhead();
	TestTakenWithoutStamp();
	TestReadHere();
	TestLearnedGpuWords(false);
	TestLearnedGpuWords(true);
	TestHelperMissesBesideReads();
	for (const bool check: {false, true}) TestStampedPages(check);
	for (const bool check: {false, true}) TestImageHeaps(check);
	TestRoom();
	TestMissesAndLoad();
	std::puts("TableReadAheadTests: all cases passed");
	return 0;
}
