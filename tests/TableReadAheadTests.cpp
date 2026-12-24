#include "graphics/host_gpu/renderer/pipeline/tableReadAhead.h"

#include "SrtWalkerTestMemory.h"
#include "common/assert.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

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

	static void Reset() {
		words.assign(GuestSize / 4u, 0u);
		gpu_written = 0;
		blind       = false;
		racing      = 0;
		slow_reads  = 0;
	}
	static void Write(uint64_t address, std::span<const uint32_t> data) {
		std::unique_lock lock(mutex);
		std::ranges::copy(data, words.begin() + static_cast<ptrdiff_t>((address - GuestBase) / 4u));
	}
	static bool Read(uint64_t address, void* data, uint64_t size) {
		EXIT_IF(address == Trap);
		if (address == Slow) {
			slow_reads++;
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
			std::memset(data, 0, size);
			return true;
		}
		if (address < GuestBase || size > GuestSize || address - GuestBase > GuestSize - size) {
			return false;
		}
		std::shared_lock lock(mutex);
		std::memcpy(data, reinterpret_cast<const uint8_t*>(words.data()) + (address - GuestBase), size);
		return true;
	}
	static Words Compare(uint64_t address, std::span<const uint32_t> expected) {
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
	static bool ReadTable(void*, uint64_t address, std::span<uint32_t> values) {
		return Read(address, values.data(), values.size_bytes());
	}
};

constexpr TableReadAhead::Memory TestMemory {.read = Guest::Read, .compare = Guest::Compare};

// A program whose buffer descriptor lies where user data dwords first and first + 1 point.
IR::ResourcePlan TablePlan(ShaderType stage, uint32_t first = 0) {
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
	for (uint32_t i = 0; i < 4u; ++i) {
		const auto word = emit(IR::ValueOpcode::LoadAddressU32,
		                       {handle, IR::Value(i * 4u), IR::Value(0u), IR::Value(true)});
		word.Instruction()->SetFlags(IR::MemoryFlags {.index = i});
		program.memory_info.push_back({.kind = IR::ResourceKind::ScalarAddress, .planning_only = true});
		program.srt_reads.push_back({word, i});
		source.dwords[i] = word;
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
constexpr uint32_t Leads   = 4; // The first dispatches the helper leaves alone.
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
		sum.cut_lists += counts.cut_lists;
		sum.read += counts.read;
		sum.passed += counts.passed;
		sum.gave_up += counts.gave_up;
		sum.failed_checks += counts.failed_checks;
		sum.no_program += counts.no_program;
		sum.no_registers += counts.no_registers;
		sum.skipped += counts.skipped;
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
	return ahead.Take(plan, runtime, taken.resources, taken.specialization);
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
	const auto list = ahead.Submit(0, commands.Store());
	Check(Await(ahead).read == 6u, "a dispatch was not read");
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
	for (uint32_t round = 0; round < 64u; ++round) {
		const auto list = ahead.Submit(0, stored);
		Await(ahead);
		ahead.Begin(list.get());
		for (uint32_t i = 0; i < shaders; ++i) {
			if (round < 4u) Guest::Write(Table(i) + 8u, std::array {1000u + round * shaders + i});
			Taken taken;
			ahead.NextPacket(commands.work[Leads + i], Pm4::IT_DISPATCH_DIRECT);
			used[i] += Take(ahead, plan, ShaderA + i * 0x100u, table(i), taken) ? 1u : 0u;
		}
		ahead.End(true);
	}
	const auto back = std::ranges::count_if(used, [](uint32_t count) { return count >= 40u; });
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
		Check(Take(ahead, plan, ShaderA, i == 7u ? Table(9) : Table(i), taken) == (i == 7u),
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
	expect(called.work[4], Pm4::IT_DISPATCH_DIRECT, compute, ShaderA, user(10), true);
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
	TableReadAhead ahead(TestMemory, false);
	Learn(ahead, plan, ShaderA);
	Commands commands = Dispatches(6);
	for (uint32_t i = 0; i < 2000u; ++i) {
		commands.Compute(ShaderA, Slow);
		commands.Dispatch();
	}
	auto list = ahead.Submit(0, commands.Store());
	while (Guest::slow_reads == 0) std::this_thread::yield();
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
	ahead.TakeCounts();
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
	Check(run(true) == 60u && run(true) <= 4u, "a useless shader was read again");
	uint64_t read = 0;
	for (uint32_t i = 0; i < 8u && read != 60u; ++i) read = run(false);
	Check(read == 60u, "a shader that is useful again was not read");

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
	TestMissesAndLoad();
	std::puts("TableReadAheadTests: all cases passed");
	return 0;
}
