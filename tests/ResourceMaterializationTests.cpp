#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "SrtWalkerTestMemory.h"
#include "common/virtualMemory.h"
#include "graphics/host_gpu/pageManager.h"

#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <thread>

#if !defined(_WIN32)
#include <sys/mman.h>
#endif

namespace {

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "ResourceMaterializationTests: failed: %s\n", text);
    std::abort();
  }
}

// Every extracted plan below is the one a restarted game loads from the shader cache: exactly
// its bytes load, and the loaded plan saves back to them.
Libs::Graphics::ShaderRecompiler::IR::ResourcePlan
Extract(const Libs::Graphics::ShaderRecompiler::IR::Program &program) {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  const auto bytes = SaveResourcePlan(ExtractResourcePlan(program));
  auto extended = bytes;
  extended.push_back(0u);
  ResourcePlan loaded, truncated, padded;
  Check(LoadResourcePlan(bytes, loaded) && SaveResourcePlan(loaded) == bytes &&
            !LoadResourcePlan(std::span(bytes).first(bytes.size() - 1u), truncated) &&
            !LoadResourcePlan(extended, padded),
        "resource plan did not round-trip through its exact cache bytes");
  return loaded;
}

bool RejectSpecializationRead(void *userdata, uint64_t, std::span<uint32_t>) {
  ++*static_cast<uint32_t *>(userdata);
  return false;
}

// Lists one extra source per block and walks the plan: each source's activity is its block's reachability.
std::vector<uint8_t> ReachedBlocks(Libs::Graphics::ShaderRecompiler::IR::ResourcePlan &plan,
                                   const Libs::Graphics::ShaderRecompiler::IR::SrtRuntime &runtime) {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  const auto first = static_cast<uint32_t>(plan.descriptor_sources.size());
  for (uint32_t block = 0; block < plan.control_flow.size(); ++block) {
    plan.descriptor_sources.emplace_back();
    plan.control_flow[block].sources.push_back(first + block);
  }
  CompileSrtWalker(plan);
  std::vector<uint32_t> flat;
  Check(WalkSrt(plan, runtime, flat, nullptr), "reachability walk failed");
  std::vector<uint8_t> reached;
  for (uint32_t block = 0; block < plan.control_flow.size(); ++block)
    reached.push_back(WalkedActive(plan, first + block));
  return reached;
}

Libs::Graphics::ShaderRecompiler::IR::ResourcePlan UnbasedFlatPlan() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  AddValueBlock(program);
  return Extract(program);
}

Libs::Graphics::ShaderRecompiler::IR::ResourcePlan UserDataBufferPlan() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  auto &value_block = AddValueBlock(program);

  auto &user_data = value_block.AppendNewInst(
      ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(0))});
  DescriptorSource source;
  source.dwords[0] = Value(&user_data);
  source.dwords[1] = Value(0u);
  source.dwords[2] = Value(0u);
  source.dwords[3] = Value(0u);
  source.dword_count = 4;
  program.descriptor_sources.push_back(source);
  program.info.buffers.push_back({.source = 0});
  return Extract(program);
}

Libs::Graphics::ShaderRecompiler::IR::Program MixedSamplerProgram() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  auto &block = AddValueBlock(program);

  const auto AddSource = [&program](uint32_t dword_count) {
    DescriptorSource source;
    source.dword_count = dword_count;
    for (uint32_t i = 0; i < dword_count; i++) {
      source.dwords[i] = Value(0u);
    }
    program.descriptor_sources.push_back(source);
    return static_cast<uint32_t>(program.descriptor_sources.size() - 1u);
  };

  const auto image0 = AddSource(8);
  const auto image1 = AddSource(8);
  const auto sampler0 = AddSource(4);
  const auto sampler1 = AddSource(4);
  program.descriptor_sources[image1].dwords[0] = Value(1u);
  program.descriptor_sources[image1].dwords[1] = Value(static_cast<uint32_t>(
      Libs::Graphics::Prospero::BufferFormat::k11_11_10UInt) << 20u);
  program.descriptor_sources[image1].dwords[3] = Value(Libs::Graphics::DstSel(4, 5, 6, 7) |
      uint32_t(Libs::Graphics::Prospero::ImageType::kColor2D) << 28u);
  for (uint32_t index = 0; index < 2; ++index) {
    auto &value = block.AppendNewInst(
        ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(index))});
    program.descriptor_sources[sampler0 + index].dwords[0] = Value(&value);
  }
  program.info.images.push_back(
      {.source = image0,
       .resource_class = ImageResourceClass::Sampled,
       .numeric_class = Libs::Graphics::Prospero::TextureNumericClass::Float,
       .dimension =
           Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D});
  program.info.images.push_back(
      {.source = image1,
       .resource_class = ImageResourceClass::Sampled,
       .numeric_class = Libs::Graphics::Prospero::TextureNumericClass::Float,
       .dimension =
           Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D});
  program.info.samplers.push_back({.source = sampler0});
  program.info.samplers.push_back({.source = sampler1});
  program.info.sampled_pairs.push_back({.image = 0, .sampler = 0});
  program.info.sampled_pairs.push_back({.image = 0, .sampler = 1});
  program.info.sampled_pairs.push_back({.image = 1, .sampler = 1});
  return program;
}

void TestWalkerLoadsBypassSpecializationReader() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  const uint32_t dword = 0x12345678;
  auto plan = Extract(SrtProgram(reinterpret_cast<uint64_t>(&dword)));
  uint32_t specialization_reads = 0;
  const SrtRuntime runtime{.userdata = &specialization_reads,
                           .read_specialization_memory =
                               RejectSpecializationRead};
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization),
        "mapped SRT stage materialization failed");
  Check(specialization_reads == 0,
        "walker load used the specialization reader");
  Check(snapshot.flattened_srt.size() == 1 &&
            snapshot.flattened_srt[0] == dword,
        "walker did not load the mapped SRT DWORD");
}

void TestNativeNestedSrtRefresh() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  std::array<uint32_t, 3> first{0u, 0x12345678u, 0xabcdef01u};
  std::array<uint32_t, 3> second{0u, 0x87654321u, 0x10fedcbau};
  const auto pointer_words = [](const void *pointer) {
    const auto address = reinterpret_cast<uint64_t>(pointer);
    return std::array<uint32_t, 2>{static_cast<uint32_t>(address) | 3u,
                                  static_cast<uint32_t>(address >> 32u) | 0xabcd0000u};
  };
  auto table = pointer_words(first.data());
  const auto user_data = pointer_words(table.data());
  auto program = SrtProgram(0u);
  program.user_data_base = 4;
  program.user_data_count = 2;
  auto &block = *program.blocks[0];
  const auto emit = [&](ValueOpcode opcode, std::initializer_list<Value> args) {
    return Value(&block.AppendNewInst(opcode, args));
  };
  const auto low = emit(ValueOpcode::GetUserData, {Value(ScalarReg(4))});
  const auto high = emit(ValueOpcode::GetUserData, {Value(ScalarReg(5))});
  const auto root = emit(ValueOpcode::GetAddressResource, {low, high});
  const auto read = [&](Value address, uint32_t offset) {
    const auto value = emit(ValueOpcode::LoadAddressU32,
                            {address, Value(offset), Value(0u), Value(true)});
    value.Instruction()->SetFlags(MemoryFlags{.index = 0});
    program.srt_reads.push_back(
        {value, static_cast<uint32_t>(program.srt_reads.size())});
    return value;
  };
  const auto pointer_low = read(root, 0u);
  const auto pointer_high = read(root, 4u);
  auto *leaf = program.srt_reads[0].value.Instruction();
  leaf->Arg(0).Instruction()->SetArg(0, pointer_low);
  leaf->Arg(0).Instruction()->SetArg(1, pointer_high);
  leaf->SetArg(1, Value(7u));
  read(leaf->Arg(0), 11u);
  auto plan = Extract(program);
  Check(plan.srt_code != nullptr, "nested user-data tree did not compile an x86 walker");
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  const SrtRuntime runtime{.user_data = user_data};
  for (const auto *data : {&first, &second}) {
    table = pointer_words(data->data());
    Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
              snapshot.flattened_srt ==
                  std::vector<uint32_t>{(*data)[1], table[0], table[1], (*data)[2]},
          "native SRT refresh lost pointer masking, alignment, or current values");
  }
  {
    // Unmapped tables and the null pointer they yield read as zero.
    FakeGuestMemory unmapped;
    const std::array<uint32_t, 2> unmapped_table{0x1000u, 0u};
    Check(MaterializeResources(plan, {.user_data = unmapped_table}, snapshot, specialization) &&
              snapshot.flattened_srt == std::vector<uint32_t>(4, 0u),
          "faulting walker loads of a table and a null pointer did not read zero");
  }
  Check(!MaterializeResources(plan, {.user_data = std::span(user_data).first(1)},
                              snapshot, specialization),
        "native SRT walk accepted truncated user data");
  const std::array<uint32_t, 2> fake_user_data{0x1003u, 0xabcd0000u};
  uint32_t reads = 0;
  FakeGuestMemory fake(+[](void *data, uint64_t address, std::span<uint32_t> words) {
        ++*static_cast<uint32_t *>(data);
        switch (address) {
          case 0x1000u: words[0] = 0x2003u; break;
          case 0x1004u: words[0] = 0xabcd0000u; break;
          case 0x2004u: words[0] = 0x1234u; break;
          case 0x2008u: words[0] = 0x5678u; break;
          default: return false;
        }
        return true;
      }, &reads);
  Check(MaterializeResources(plan, {.user_data = fake_user_data}, snapshot, specialization) && reads == 4 &&
            snapshot.flattened_srt ==
                std::vector<uint32_t>{0x1234u, 0x2003u, 0xabcd0000u, 0x5678u},
        "native SRT walk repeated nested pointer reads");
  leaf->SetArg(0, root);
  leaf->SetArg(1, Value(0u));
  program.srt_reads.resize(1);
  for (const int32_t offset : {-1, 7}) {
    program.memory_info[0].offset = static_cast<uint32_t>(offset);
    auto bounded = Extract(program);
    auto base = pointer_words(second.data() + 1);
    Check(bounded.srt_code != nullptr &&
              MaterializeResources(bounded, {.user_data = base}, snapshot, specialization) &&
              snapshot.flattened_srt[0] == second[offset < 0 ? 0 : 2],
          "native SRT applied a signed immediate offset incorrectly");
    base = offset < 0 ? std::array<uint32_t, 2>{0u, 0u}
                      : std::array<uint32_t, 2>{0xfffffffcu, 0xffffu};
    Check(!MaterializeResources(bounded, {.user_data = base}, snapshot, specialization),
          "native SRT accepted address underflow or 48-bit overflow");
  }
}

void TestIntegerRuntimeValueFollowsSrtReads() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  auto plan = SrtProgram(0x10000);
  const auto root = plan.descriptor_sources.front().dwords[0];
  Check(ValidateRuntimeValue(plan, root, RuntimeValueType::Integer),
        "integer SRT read was rejected");

  Block values;
  auto &comparison = values.AppendNewInst(ValueOpcode::FPOrdLessThanEqual32,
                                          {Value::F32(1.f), Value::F32(0.f)});
  auto &selection = values.AppendNewInst(
      ValueOpcode::SelectU32, {Value(&comparison), Value(1u), Value(0u)});
  plan.srt_reads[0].value = Value(&selection);
  Check(ValidateRuntimeValue(plan, root),
        "ordinary SRT validation rejected a floating-point dependency");
  Check(!ValidateRuntimeValue(plan, root, RuntimeValueType::Integer),
        "integer SRT validation missed a hidden floating-point dependency");

  auto &first =
      values.AppendNewInst(ValueOpcode::ReadFirstLane, {root, Value(true)});
  Check(!ValidateRuntimeValue(plan, Value(&first), RuntimeValueType::Integer),
        "read-first-lane lost integer-only SRT validation");

  auto &active = values.AppendNewInst(ValueOpcode::ReadFirstLane,
                                      {Value(&selection), Value(&comparison)});
  Check(!ValidateRuntimeValue(plan, Value(&active), RuntimeValueType::Integer),
        "floating-point execution mask was accepted as integer-only");

  auto &lane = values.AppendNewInst(
      ValueOpcode::GetBuiltin,
      {Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId)),
       Value(0u)});
  auto &mask =
      values.AppendNewInst(ValueOpcode::INotEqual32, {Value(&lane), Value(0u)});
  selection.SetArg(0, Value(&mask));
  active.SetArg(1, Value(&mask));
  Check(ValidateRuntimeValue(plan, Value(&active), RuntimeValueType::Integer),
        "nonuniform integer execution mask was rejected");
  auto &float_value =
      values.AppendNewInst(ValueOpcode::BitCastU32F32, {Value::F32(1.f)});
  selection.SetArg(2, Value(&float_value));
  Check(!ValidateRuntimeValue(plan, Value(&active), RuntimeValueType::Integer),
        "floating-point inactive arm was accepted as integer-only");

  plan.srt_reads[0].value = Value(&first);
  Check(!ValidateRuntimeValue(plan, root, RuntimeValueType::Integer),
        "cyclic SRT read-first-lane dependency was accepted");
}

void TestSrtAliasesShareReads() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  auto program = SrtProgram(0x1000u);
  auto &block = *program.blocks[0];
  const auto append_read = [&](uint32_t address) {
    auto &handle = block.AppendNewInst(ValueOpcode::GetAddressResource,
                                       {Value(address), Value(0u)});
    auto &read = block.AppendNewInst(ValueOpcode::LoadAddressU32,
        {Value(&handle), Value(0u), Value(0u), Value(true)});
    // Different reads deliberately share MemoryInfo but have different guest PCs.
    read.SetFlags(MemoryFlags{.index = 0, .pc = address});
    const auto slot = static_cast<uint32_t>(program.srt_reads.size());
    program.srt_reads.push_back({Value(&read), slot});
    auto &srt = block.AppendNewInst(ValueOpcode::GetSrtResource);
    return Value(&block.AppendNewInst(ValueOpcode::ReadConst,
                                      {Value(&srt), Value(slot)}));
  };
  const auto ordinary = append_read(0x2000u);
  const auto pointer = append_read(0x3000u);
  program.srt_reads[0].value.Instruction()->Arg(0).Instruction()->SetArg(0, pointer);
  auto &mask = block.AppendNewInst(ValueOpcode::INotEqual32, {ordinary, Value(0u)});
  auto &first = block.AppendNewInst(ValueOpcode::ReadFirstLane,
                                    {Value(9u), Value(&mask)});
  program.descriptor_sources.push_back({.dwords = {Value(&first), Value(0u)},
                                       .dword_count = 2});
  DescriptorSource indirect;
  indirect.indirect_descriptor.emplace(DescriptorSource::IndirectDescriptor{}).sources = {0, 1};
  program.descriptor_sources.push_back(indirect);
  auto plan = Extract(program);
  for (const auto &inst : plan.value_storage) {
    Check(inst.GetOpcode() != ValueOpcode::ReadConst &&
              inst.GetOpcode() != ValueOpcode::GetSrtResource,
          "retained plan still contains flattened-read aliases");
  }
  Check(plan.descriptor_sources[0].dwords[0] == plan.srt_reads[0].value,
        "alias normalization lost read identity");
  struct Reads { uint32_t count = 0; bool dirty = false; } reads;
  FakeGuestMemory fake(+[](void *data, uint64_t address, std::span<uint32_t> words) {
        auto &reads = *static_cast<Reads *>(data);
        ++reads.count;
        if (address == 0x1000u) words[0] = 0x1111u;
        else if (address == 0x2000u) words[0] = 0x2222u;
        else if (address == 0x3000u && !reads.dirty) words[0] = 0x1000u;
        else return false;
        return true;
      }, &reads);
  std::vector<uint32_t> flat;
  Check(WalkSrt(plan, {}, flat, nullptr) && flat == std::vector<uint32_t>{0x1111u, 0x2222u, 0x1000u} &&
            reads.count == 3,
        "normalized aliases changed nested reads or repeated a shared read");
  // An unreadable pointer reads as zero, and so does the null table it yields.
  reads = {.dirty = true};
  Check(WalkSrt(plan, {}, flat, nullptr) && flat == std::vector<uint32_t>{0u, 0x2222u, 0u} &&
            reads.count == 3,
        "unreadable pointer did not read as zero");
}

void TestUniformVectorDescriptorRead() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  auto &block = AddValueBlock(program);
  auto &handle = block.AppendNewInst(ValueOpcode::GetBufferResource,
      {Value(0x1000u), Value(4u << 16u), Value(1u), Value(0x16204u)});
  program.memory_info.push_back({.kind = ResourceKind::Buffer});
  auto &count = block.AppendNewInst(ValueOpcode::LoadBufferU32,
      {Value(&handle), Value(0u), Value(0u), Value(0u), Value(true)});
  count.SetFlags(MemoryFlags{.index = 0});
  // The captured indirect kernel shares one read across sibling scalar lane reads,
  // enclosed by a different EXEC mask. Its resource plan must share that read too.
  auto &lane = block.AppendNewInst(ValueOpcode::GetBuiltin,
      {Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId)), Value(0u)});
  auto &active = block.AppendNewInst(ValueOpcode::ULessThan32, {Value(&lane), Value(32u)});
  auto &first = block.AppendNewInst(ValueOpcode::ReadFirstLane, {Value(&count), Value(true)});
  auto &next = block.AppendNewInst(ValueOpcode::IAdd32, {Value(&count), Value(1u)});
  auto &second = block.AppendNewInst(ValueOpcode::ReadFirstLane, {Value(&next), Value(true)});
  auto &sum = block.AppendNewInst(ValueOpcode::IAdd32, {Value(&first), Value(&second)});
  auto &small = block.AppendNewInst(ValueOpcode::ULessThanEqual32, {Value(&count), Value(72u)});
  auto &selected = block.AppendNewInst(ValueOpcode::SelectU32, {Value(&small), Value(&sum), Value(&count)});
  auto &masked = block.AppendNewInst(ValueOpcode::SelectU32, {Value(&active), Value(&selected), Value(0u)});
  auto &records = block.AppendNewInst(ValueOpcode::ReadFirstLane, {Value(&masked), Value(&active)});
  DescriptorSource source;
  source.dword_count = 4;
  source.dwords = {Value(0x2000u), Value(4u << 16u), Value(&records), Value(0x16204u)};
  program.descriptor_sources.push_back(source);
  program.info.buffers.push_back({.source = 0, .written = true});
  Check(ValidateRuntimeValue(program, Value(&count)), "uniform DWORD count was rejected");
  struct Reads { uint32_t value = 72; uint32_t count = 0; bool readable = true; } reads;
  FakeGuestMemory fake([](void *data, uint64_t address, std::span<uint32_t> words) {
        auto &reads = *static_cast<Reads *>(data);
        ++reads.count;
        if (!reads.readable || address != 0x1000u || words.size() != 1) return false;
        words[0] = reads.value;
        return true;
      }, &reads);
  const SrtRuntime runtime;
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  for (const bool written : {false, true}) {
    program.info.buffers[0].written = written;
    auto plan = Extract(program);
    Check(plan.control_flow.empty() && plan.capture_specialization_reads,
          "vector descriptor read depended on incidental control-flow capture");
    reads = {};
    Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
              snapshot.buffers[0].dwords[2] == 145 && reads.count == 1 &&
              snapshot.specialization_reads ==
                  std::vector<std::pair<uint64_t, uint64_t>>{{0x1000u, 4u}},
          "vector descriptor input was not read and captured exactly once");
    // An unreadable input reads as zero, so the count selects 0 + 1.
    reads = {.readable = false};
    Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
              snapshot.buffers[0].dwords[2] == 1 && reads.count == 1,
          "unreadable vector descriptor input did not read as zero");
  }
  // A read guarded by its EXEC mask depends on that mask, so it cannot reuse the unmasked read.
  auto &guarded = block.AppendNewInst(ValueOpcode::LoadBufferU32,
      {Value(&handle), Value(0u), Value(0u), Value(0u), Value(&active)});
  guarded.SetFlags(MemoryFlags{.index = 0});
  auto &guarded_lane = block.AppendNewInst(ValueOpcode::ReadFirstLane, {Value(&guarded), Value(&active)});
  program.descriptor_sources.push_back({.dwords = {Value(&guarded_lane)}, .dword_count = 1});
  {
    auto plan = Extract(program);
    uint32_t value = 0;
    reads = {};
    Check(EvaluateSrtValue(plan, runtime, plan.descriptor_sources.back().dwords[0], value) &&
              value == 72u && reads.count == 1,
          "EXEC-guarded vector read lost its mask");
  }
  count.SetArg(4, Value(false));
  auto &inactive = block.AppendNewInst(ValueOpcode::ReadFirstLane, {Value(&count), Value(false)});
  program.descriptor_sources.push_back({.dwords = {Value(&inactive)}, .dword_count = 1});
  reads.count = 0;
  uint32_t result = 99;
  {
    auto plan = Extract(program);
    Check(EvaluateSrtValue(plan, runtime, plan.descriptor_sources.back().dwords[0], result) &&
              result == 0 && reads.count == 0,
          "literal false EXEC read vector memory");
  }
  count.SetArg(4, Value(true));
  handle.SetArg(3, Value(0x204u));
  program.descriptor_sources.back().dwords[0] = Value(&count);
  {
    auto plan = Extract(program);
    Check(EvaluateSrtValue(plan, runtime, plan.descriptor_sources.back().dwords[0], result) &&
              result == 0 && reads.count == 0,
          "invalid vector buffer format read memory");
  }
  handle.SetArg(3, Value(0x16204u));
  count.SetArg(1, Value(&lane));
  Check(!ValidateRuntimeValue(program, Value(&count)),
        "varying vector address was treated as a uniform descriptor read");
}

void TestExactReciprocalDescriptorArithmetic() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Program program;
  auto &block = AddValueBlock(program);
  for (const float divisor : {64.f, 128.f, 256.f, 512.f,
                              std::numeric_limits<float>::min(),
                              std::bit_cast<float>(253u << 23u)}) {
    auto &reciprocal = block.AppendNewInst(ValueOpcode::FPRecipIFlag32, {Value::F32(divisor)});
    uint32_t result = 0;
    Check(EvaluateSrtValue(program, {}, Value(&reciprocal), result) &&
              result == std::bit_cast<uint32_t>(1.f / divisor),
          "power-of-two reciprocal was not exact");
  }
  for (const float divisor : {0.f, 3.f, -64.f, std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::denorm_min(),
                              std::bit_cast<float>(254u << 23u)}) {
    auto &reciprocal = block.AppendNewInst(ValueOpcode::FPRecipIFlag32, {Value::F32(divisor)});
    uint32_t result = 0;
    Check(!EvaluateSrtValue(program, {}, Value(&reciprocal), result),
          "unsupported reciprocal rounding or exceptional input was accepted");
  }
}

void TestUnbasedFlatCacheHitMaterializes() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  auto plan = UnbasedFlatPlan();
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, {}, snapshot, specialization),
        "unbased FLAT stage materialization failed");
  Check(snapshot.buffers.empty() && snapshot.images.empty(),
        "unbased FLAT plan produced unexpected descriptors");
}

void TestWrittenDescriptorPredicateReads(bool memory_condition) {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.user_data_count = 1;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  auto &block = AddValueBlock(program);
  program.memory_info.push_back({.kind = ResourceKind::ScalarAddress});
  auto &handle = block.AppendNewInst(ValueOpcode::GetAddressResource,
                                     {Value(0x1000u), Value(0u)});
  auto &offset = block.AppendNewInst(ValueOpcode::GetUserData,
                                     {Value(static_cast<ScalarReg>(0))});
  auto &read = block.AppendNewInst(ValueOpcode::LoadAddressU32,
      {Value(&handle), Value(&offset), Value(0u), Value(false)});
  read.SetFlags(MemoryFlags{.index = 0});
  DescriptorSource source;
  source.dwords = {Value(&read), Value(0u), Value(4u), Value(0u)};
  source.dword_count = 4;
  program.descriptor_sources.push_back(source);
  program.info.buffers.push_back({.source = 0, .written = true});
  // Only memory-derived host decisions capture their descriptor reads.
  auto &condition = block.AppendNewInst(ValueOpcode::IEqual32,
      {memory_condition ? Value(&read) : Value(&offset),
       Value(memory_condition ? 0x8000u : 4u)});
  auto &store_block = AddValueBlock(program);
  AddValueBlock(program);
  program.blocks[0]->SetCondition(Value(&condition));
  program.blocks[0]->terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::ConditionalBranch;
  program.blocks[0]->terminator.true_block = program.blocks[1];
  program.blocks[0]->terminator.false_block = program.blocks[2];
  program.blocks[1]->id = 1;
  program.blocks[1]->terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;
  program.blocks[2]->id = 2;
  program.blocks[2]->terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;
  program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = 0});
  auto &output = store_block.AppendNewInst(ValueOpcode::GetBufferResource,
      {source.dwords[0], source.dwords[1], source.dwords[2], source.dwords[3]});
  store_block.AppendNewInst(ValueOpcode::StoreBufferU32,
      {Value(&output), Value(0u), Value(0u), Value(0u), Value(1u), Value(true)})
      .SetFlags(MemoryFlags{.index = 1});
  auto plan = Extract(program);
  Check(plan.capture_specialization_reads == memory_condition && !plan.control_flow.empty(),
        "conditional writable descriptor used the wrong memory dependency policy");
  struct Reads { uint32_t count = 0; bool readable = false; } reads;
  const std::array<uint32_t, 1> user_data{4u};
  FakeGuestMemory fake(+[](void *data, uint64_t address, std::span<uint32_t> words) {
        auto &reads = *static_cast<Reads *>(data);
        ++reads.count;
        if (!reads.readable || address != 0x1004u) return false;
        words[0] = 0x8000u;
        return true;
      }, &reads);
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  for (const bool readable : {false, true}) {
    reads = {.readable = readable};
    // The predicate and the descriptor share one read. An unreadable one is zero, which
    // makes a memory predicate skip the store block and leave its descriptor inactive.
    Check(MaterializeResources(plan, {.user_data = user_data}, snapshot, specialization) &&
              reads.count == 1,
          "writable descriptor repeated or skipped its shared read");
    Check(snapshot.buffers[0].dwords[0] == (readable ? 0x8000u : 0u) &&
              snapshot.specialization_reads == (memory_condition
                  ? std::vector<std::pair<uint64_t, uint64_t>>{{0x1004u, 4u}}
                  : std::vector<std::pair<uint64_t, uint64_t>>{}),
          "writable descriptor lost its address or captured an immutable predicate");
  }
}

void TestFailedMaterializationRejectsStage() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  auto plan = UserDataBufferPlan();
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(!MaterializeResources(plan, {}, snapshot, specialization),
        "missing runtime user data did not reject the cached stage");
}

void TestSharedControlPredicates() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind;
  constexpr uint32_t depth = 8;
  for (const auto operation : {ValueOpcode::LogicalAnd, ValueOpcode::LogicalOr}) {
    Program program;
    program.user_data_count = 1;
    program.srt_plan_complete = program.resource_tracking_complete = true;
    auto &block = AddValueBlock(program);
    const auto emit = [&](ValueOpcode opcode, std::initializer_list<Value> args) {
      return Value(&block.AppendNewInst(opcode, args));
    };
    const auto user = emit(ValueOpcode::GetUserData, {Value(ScalarReg(0))});
    const auto uniform = emit(ValueOpcode::INotEqual32, {user, Value(0u)});
    const auto lane = emit(ValueOpcode::GetBuiltin,
        {Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId)), Value(0u)});
    auto varying = emit(ValueOpcode::INotEqual32, {lane, Value(0u)});
    // Both failed and partially uniform subgraphs share their operands exponentially.
    for (uint32_t i = 0; i < depth; ++i)
      varying = emit(ValueOpcode::LogicalOr, {varying, varying});
    auto condition = emit(operation, {varying, uniform});
    for (uint32_t i = 0; i < depth; ++i)
      condition = emit(ValueOpcode::LogicalOr, {condition, condition});
    condition = emit(ValueOpcode::LogicalNot, {condition});
    condition = emit(ValueOpcode::ConditionRef, {condition});
    for (uint32_t i = 0; i < 3; ++i) AddValueBlock(program);
    for (uint32_t i = 0; i < 2; ++i) {
      program.blocks[i]->SetCondition(condition);
      program.blocks[i]->terminator.kind = TerminatorKind::ConditionalBranch;
      program.blocks[i]->terminator.true_block = program.blocks[i == 0 ? 1 : 3];
      program.blocks[i]->terminator.false_block = program.blocks[2];
    }
    auto plan = Extract(program);
    Check(plan.value_storage.size() <= 2u * depth + 12u &&
              plan.control_flow.size() == 4 &&
              plan.control_flow[0].condition == plan.control_flow[1].condition &&
              !plan.capture_specialization_reads,
          "shared predicates expanded into trees or retained varying dependencies");
    for (const uint32_t flag : {0u, 1u}) {
      const std::array<uint32_t, 1> user_data{flag};
      uint32_t result = 99;
      const bool conjunction = operation == ValueOpcode::LogicalAnd;
      const bool known = conjunction ? flag == 0 : flag != 0;
      Check(EvaluateSrtValue(plan, {.user_data = user_data}, plan.control_flow[0].condition, result) == known &&
                (!known || result == uint32_t{conjunction}),
            "shared predicate changed its uniform factor or cached runtime values");
      Check(ReachedBlocks(plan, {.user_data = user_data}) == (known
                    ? (conjunction ? std::vector<uint8_t>{1, 1, 0, 1}
                                   : std::vector<uint8_t>{1, 0, 1, 0})
                    : std::vector<uint8_t>{1, 1, 1, 1}),
            "shared predicate skipped an unknown branch or followed a rejected branch");
    }
  }
}

void TestNestedExecPredicatesReuseReads() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind;
  constexpr uint32_t depth = 12;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  for (uint32_t i = 0; i < 3; ++i) AddValueBlock(program);
  auto &entry = *program.blocks[0];
  auto &use = *program.blocks[1];
  auto &exit = *program.blocks[2];
  const auto emit = [&](ValueOpcode opcode, std::initializer_list<Value> args) {
    return Value(&entry.AppendNewInst(opcode, args));
  };
  const auto lane = emit(ValueOpcode::GetBuiltin,
      {Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId)), Value(0u)});
  program.memory_info.push_back({.kind = ResourceKind::ScalarAddress, .planning_only = true});
  const auto address = emit(ValueOpcode::GetAddressResource, {Value(0x1000u), Value(0u)});
  const auto count = emit(ValueOpcode::LoadAddressU32,
      {address, Value(0u), Value(0u), Value(true)});
  count.Instruction()->SetFlags(MemoryFlags{.index = 0});
  auto condition = emit(ValueOpcode::LogicalNot,
      {emit(ValueOpcode::ULessThanEqual32, {count, lane})});
  // A compact shared DAG must not become a tree of fresh EXEC evaluations.
  for (uint32_t i = 0; i < depth; ++i) {
    const auto mask = emit(ValueOpcode::INotEqual32, {lane, Value(i)});
    condition = emit(ValueOpcode::LogicalAnd,
        {mask, emit(ValueOpcode::LogicalOr, {condition, condition})});
  }
  entry.SetCondition(condition);
  entry.terminator.kind = TerminatorKind::ConditionalBranch;
  entry.terminator.true_block = &use;
  entry.terminator.false_block = &exit;
  entry.AddBranch(&use);
  entry.AddBranch(&exit);
  use.terminator.kind = TerminatorKind::Branch;
  use.terminator.true_block = &exit;
  use.AddBranch(&exit);
  DescriptorSource source;
  source.dwords = {Value(0x8000u), Value(1u << 16u), Value(16u), Value(3u << 28u)};
  source.dword_count = 4;
  program.descriptor_sources.push_back(source);
  program.info.buffers.push_back({.source = 0, .read = true});
  program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = 0});
  const auto buffer = Value(&use.AppendNewInst(ValueOpcode::GetBufferResource,
      {source.dwords[0], source.dwords[1], source.dwords[2], source.dwords[3]}));
  use.AppendNewInst(ValueOpcode::LoadBufferU32,
      {buffer, Value(0u), Value(0u), Value(0u), Value(true)})
      .SetFlags(MemoryFlags{.index = 1});
  auto plan = Extract(program);
  struct Reads { uint32_t value = 0; bool readable = true; uint32_t count = 0; } reads;
  FakeGuestMemory fake(+[](void *data, uint64_t address, std::span<uint32_t> words) {
        auto &reads = *static_cast<Reads *>(data);
        ++reads.count;
        if (!reads.readable || address != 0x1000u || words.size() != 1) return false;
        words[0] = reads.value;
        return true;
      }, &reads);
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  for (const auto state : {Reads{64u, true}, Reads{0u, true}, Reads{64u, false}, Reads{64u, true}}) {
    reads = state;
    Check(MaterializeResources(plan, {}, snapshot, specialization),
          "nested EXEC predicates rejected a valid resource snapshot");
    // An unreadable count reads as zero.
    const bool inactive = !reads.readable || reads.value == 0;
    Check(snapshot.buffers[0].dwords[0] == (inactive ? 0u : 0x8000u),
          "nested EXEC predicates lost an unknown branch or retained stale runtime facts");
    Check(reads.count == 1 && snapshot.specialization_reads ==
              std::vector<std::pair<uint64_t, uint64_t>>{{0x1000u, 4u}},
          "EXEC contexts repeated a mask-independent scalar read");
  }
}

void TestFiniteImageRefreshReusesScalarReads() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  auto &block = AddValueBlock(program);
  program.memory_info.push_back({.kind = ResourceKind::ScalarAddress});
  auto &handle = block.AppendNewInst(ValueOpcode::GetAddressResource,
                                     {Value(0x1000u), Value(0u)});
  auto &srt = block.AppendNewInst(ValueOpcode::GetSrtResource);
  for (uint32_t index = 0; index < 3; ++index) {
    auto &read = block.AppendNewInst(ValueOpcode::LoadAddressU32,
        {Value(&handle), Value(index * 4u), Value(0u), Value(true)});
    read.SetFlags(MemoryFlags{.index = 0});
    program.srt_reads.push_back({Value(&read), index});
    auto &flat = block.AppendNewInst(ValueOpcode::ReadConst,
                                     {Value(&srt), Value(index)});
    DescriptorSource source;
    source.dword_count = 8;
    source.dwords.fill(Value(0u));
    source.dwords[0] = Value(&flat);
    source.dwords[1] = Value(static_cast<uint32_t>(
        Libs::Graphics::Prospero::BufferFormat::k32_32_32_32Float) << 20u);
    source.dwords[3] = Value(Libs::Graphics::DstSel(4, 5, 6, 7) |
        (static_cast<uint32_t>(Libs::Graphics::Prospero::ImageType::kColor2D) << 28u));
    program.descriptor_sources.push_back(source);
  }
  DescriptorSource root;
  root.dword_count = 8;
  root.dwords.fill(Value(0u));
  root.indirect_descriptor.emplace(DescriptorSource::IndirectDescriptor{}).sources = {0, 1, 2, 1};
  program.descriptor_sources.push_back(root);
  program.info.images.push_back({
      .source = 3,
      .resource_class = ImageResourceClass::Sampled,
      .numeric_class = Libs::Graphics::Prospero::TextureNumericClass::Float,
      .dimension = Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D});
  auto plan = Extract(program);
  struct Reads {
    std::array<uint32_t, 3> words{0x100u, 0x200u, 0x200u};
    std::array<uint32_t, 3> counts{};
  } reads;
  FakeGuestMemory fake(+[](void *data, uint64_t address, std::span<uint32_t> words) {
        if (words.size() != 1 || address < 0x1000u || address >= 0x100cu ||
            (address & 3u) != 0) return false;
        auto &reads = *static_cast<Reads *>(data);
        const auto index = (address - 0x1000u) / 4u;
        ++reads.counts[index];
        words[0] = reads.words[index];
        return true;
      }, &reads);
  const SrtRuntime runtime;
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  const auto capacities = [&] {
    return std::array{snapshot.images.capacity(), snapshot.flattened_srt.capacity(),
                      snapshot.specialization_reads.capacity(), specialization.images.capacity()};
  };
  const auto check_mapping = [&](std::array<uint32_t, 4> ordinals) {
    const auto offset = specialization.images[0].indirect_mapping_offset;
    Check(snapshot.images.size() == 2 && snapshot.flattened_srt[offset] == 4,
          "finite image candidates were not deduplicated");
    for (uint32_t key = 0; key < ordinals.size(); ++key) {
      Check(snapshot.flattened_srt[offset + 1u + key * 2u] == key &&
                snapshot.flattened_srt[offset + 2u + key * 2u] == ordinals[key],
            "finite image selector mapping is stale or incorrect");
    }
  };
  Check(MaterializeResources(plan, runtime, snapshot, specialization),
        "finite image materialization failed");
  Check(reads.counts == std::array<uint32_t, 3>{1, 1, 1} &&
            snapshot.specialization_reads.size() == 3,
        "finite image candidates repeated or skipped scalar reads");
  check_mapping({0, 1, 1, 1});
  const auto warm_capacities = capacities();
  reads.words = {0x300u, 0x300u, 0x400u};
  Check(MaterializeResources(plan, runtime, snapshot, specialization),
        "finite image refresh failed after descriptor changes");
  Check(reads.counts == std::array<uint32_t, 3>{2, 2, 2} &&
            snapshot.specialization_reads.size() == 3 &&
            snapshot.images[0].dwords[0] == 0x300u && snapshot.images[1].dwords[0] == 0x400u,
        "finite image refresh retained old scalar values or repeated reads");
  check_mapping({0, 0, 1, 0});
  Check(capacities() == warm_capacities,
        "finite image refresh grew reusable resource storage after warmup");
}

void TestEmptyTraversalSkipsUnmappedDescriptor(bool independent_mask, bool counted_loop = false) {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  for (uint32_t i = 0; i < 6; ++i) AddValueBlock(program);
  auto &entry = *program.blocks[0];
  auto &loop = *program.blocks[1];
  auto &body = *program.blocks[2];
  auto &merge = *program.blocks[3];
  auto &use = *program.blocks[4];
  auto &exit = *program.blocks[5];
  const auto emit = [](Block &block, ValueOpcode opcode, std::initializer_list<Value> args) {
    return Value(&block.AppendNewInst(opcode, args));
  };
  const auto branch = [](Block &block, Block &target, Value condition = {}, Block *other = nullptr) {
    block.terminator.kind = other ? TerminatorKind::ConditionalBranch : TerminatorKind::Branch;
    block.terminator.true_block = &target;
    block.terminator.false_block = other;
    if (other) block.SetCondition(condition);
    block.AddBranch(&target);
    if (other) block.AddBranch(other);
  };
  Value lane, active, initial;
  if (!counted_loop) {
    lane = emit(entry, ValueOpcode::GetBuiltin,
        {Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId)), Value(0u)});
    active = emit(entry, ValueOpcode::INotEqual32, {lane, Value(0u)});
    const auto initial_mask = independent_mask
        ? emit(entry, ValueOpcode::IEqual32, {lane, Value(0u)}) : active;
    initial = emit(entry, ValueOpcode::SelectU32,
        {initial_mask, Value(UINT32_MAX), Value(0u)});
  }
  program.memory_info.push_back({.kind = ResourceKind::ScalarAddress, .planning_only = true});
  const auto address = emit(entry, ValueOpcode::GetAddressResource, {Value(0x1000u), Value(0u)});
  const auto count = emit(entry, ValueOpcode::LoadAddressU32,
      {address, Value(0u), Value(0u), Value(true)});
  count.Instruction()->SetFlags(MemoryFlags{.index = 0});
  if (counted_loop) {
    branch(entry, loop);
  } else {
    const auto rejected = emit(entry, ValueOpcode::ULessThanEqual32, {count, lane});
    const auto accepted = emit(entry, ValueOpcode::LogicalNot, {rejected});
    branch(entry, loop, emit(entry, ValueOpcode::LogicalAnd, {active, accepted}), &merge);
  }

  // A nonempty traversal contains a varying loop-carried value. Its cycle must
  // remain unknown; only the proven empty traversal can select the bypass arm.
  auto &carried = loop.AppendNewInst(ValueOpcode::Phi);
  carried.SetFlags(Type::U32);
  const auto next = emit(body, ValueOpcode::IAdd32, {Value(&carried), Value(1u)});
  carried.AddPhiOperand(&entry, counted_loop ? Value(0u) : lane);
  carried.AddPhiOperand(&body, next);
  const auto condition = counted_loop
      ? emit(loop, ValueOpcode::ULessThan32, {Value(&carried), count})
      : emit(loop, ValueOpcode::INotEqual32, {Value(&carried), Value(UINT32_MAX)});
  branch(loop, counted_loop ? use : body, condition, &merge);
  loop.terminator.loop_header = true;
  loop.terminator.continue_block = &body;
  loop.terminator.merge_block = &merge;
  branch(body, loop);
  if (counted_loop) {
    branch(merge, exit);
    branch(use, body);
  } else {
    auto &selected = merge.AppendNewInst(ValueOpcode::Phi);
    selected.SetFlags(Type::U32);
    selected.AddPhiOperand(&entry, initial);
    selected.AddPhiOperand(&loop, Value(&carried));
    const auto valid = emit(merge, ValueOpcode::INotEqual32, {Value(&selected), Value(UINT32_MAX)});
    branch(merge, use, emit(merge, ValueOpcode::LogicalAnd, {active, valid}), &exit);
    branch(use, exit);
  }
  DescriptorSource source;
  const auto descriptor_address = emit(use, ValueOpcode::GetAddressResource,
      {Value(0x2000u), Value(0u)});
  for (uint32_t i = 0; i < 4; ++i) {
    const auto index = static_cast<uint32_t>(program.memory_info.size());
    program.memory_info.push_back({.kind = ResourceKind::ScalarAddress, .planning_only = true});
    source.dwords[i] = emit(use, ValueOpcode::LoadAddressU32,
        {descriptor_address, Value(i * 4u), Value(0u), Value(true)});
    source.dwords[i].Instruction()->SetFlags(MemoryFlags{.index = index});
  }
  source.dword_count = 4;
  program.descriptor_sources.push_back(source);
  program.info.buffers.push_back({.source = 0, .read = true});
  const auto buffer_index = static_cast<uint32_t>(program.memory_info.size());
  program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = 0});
  const auto buffer = emit(use, ValueOpcode::GetBufferResource,
      {source.dwords[0], source.dwords[1], source.dwords[2], source.dwords[3]});
  emit(use, ValueOpcode::LoadBufferU32, {buffer, Value(0u), Value(0u), Value(0u), Value(true)})
      .Instruction()->SetFlags(MemoryFlags{.index = buffer_index});
  auto plan = Extract(program);
  struct Reads { uint32_t count = 0; bool readable = true; uint32_t descriptors = 0; } reads;
  FakeGuestMemory fake(+[](void *data, uint64_t address, std::span<uint32_t> words) {
        constexpr std::array<uint32_t, 4> descriptor{0x8000u, 1u << 16u, 16u,
                                                   (3u << 28u) | 0x4dfacu};
        auto &reads = *static_cast<Reads *>(data);
        if (address == 0x1000u && reads.readable) {
          words[0] = reads.count;
          return true;
        }
        if (address < 0x2000u || address >= 0x2010u || address % 4u || words.size() != 1)
          return false;
        ++reads.descriptors;
        words[0] = descriptor[(address - 0x2000u) / 4u];
        return true;
      }, &reads);
  const SrtRuntime runtime;
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  for (const auto state : {Reads{0u, true}, Reads{4u, true}, Reads{4u, false}, Reads{0u, true}}) {
    reads = state;
    if (!counted_loop) {
      uint32_t condition = 99;
      Check(!EvaluateSrtValue(plan, runtime, plan.control_flow[3].condition, condition),
            "direct merge evaluation used missing or previous runtime reachability");
    }
    Check(MaterializeResources(plan, runtime, snapshot, specialization),
          "partial traversal proof rejected a valid resource snapshot");
    // An unreadable count reads as zero.
    const bool inactive = !independent_mask && (!reads.readable || reads.count == 0u);
    Check(snapshot.buffers[0].dwords[0] == (inactive ? 0u : 0x8000u),
          "empty traversal kept its descriptor or an uncertain traversal lost it");
    Check(specialization.buffers[0].zero_stride_oob == inactive,
          "inactive traversal did not expose dead vector reads to specialization");
    Check(reads.descriptors == (inactive ? 0u : 4u),
          "inactive traversal read its descriptor or an uncertain traversal skipped it");
    if (inactive) {
      Check(!snapshot.specialization_reads.empty(), "empty traversal lost its captured scalar read");
      for (const auto &read : snapshot.specialization_reads)
        Check(read == std::pair<uint64_t, uint64_t>{0x1000u, 4u},
              "empty traversal proof captured an unrelated memory range");
    }
  }
}

// A count only tested against each lane's own index says nothing to the host but "zero or not", so
// a GPU-written one is not read, unless the buffer behind it must not be bound for nothing.
void TestGpuWrittenLaneCount(bool host_bound) {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  for (uint32_t i = 0; i < 3; ++i) AddValueBlock(program);
  auto &entry = *program.blocks[0];
  auto &body = *program.blocks[1];
  auto &exit = *program.blocks[2];
  const auto emit = [](Block &block, ValueOpcode opcode, std::initializer_list<Value> args) {
    return Value(&block.AppendNewInst(opcode, args));
  };
  const auto load = [&](Block &block, uint32_t address) {
    const auto handle = emit(block, ValueOpcode::GetAddressResource, {Value(address), Value(0u)});
    const auto value = emit(block, ValueOpcode::LoadAddressU32,
                            {handle, Value(0u), Value(0u), Value(true)});
    value.Instruction()->SetFlags(
        MemoryFlags{.index = static_cast<uint32_t>(program.memory_info.size())});
    program.memory_info.push_back({.kind = ResourceKind::ScalarAddress, .planning_only = true});
    return value;
  };
  const auto count = load(entry, 0x1000u);
  const auto lane = host_bound ? Value(2u) : emit(entry, ValueOpcode::GetBuiltin,
      {Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId)), Value(0u)});
  const auto rejected = emit(entry, ValueOpcode::ULessThanEqual32, {count, lane});
  entry.terminator = {.kind = TerminatorKind::ConditionalBranch, .true_block = &exit,
                      .false_block = &body};
  entry.SetCondition(rejected);
  entry.AddBranch(&exit);
  entry.AddBranch(&body);
  body.terminator = {.kind = TerminatorKind::Branch, .true_block = &exit};
  body.AddBranch(&exit);
  DescriptorSource source;
  for (uint32_t i = 0; i < 4; ++i) source.dwords[i] = load(body, 0x2000u + i * 4u);
  source.dword_count = 4;
  program.descriptor_sources.push_back(source);
  program.info.buffers.push_back({.source = 0, .written = true});
  program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = 0});
  const auto buffer = emit(body, ValueOpcode::GetBufferResource,
      {source.dwords[0], source.dwords[1], source.dwords[2], source.dwords[3]});
  emit(body, ValueOpcode::LoadBufferU32, {buffer, Value(0u), Value(0u), Value(0u), Value(true)})
      .Instruction()->SetFlags(
          MemoryFlags{.index = static_cast<uint32_t>(program.memory_info.size() - 1u)});
  auto plan = Extract(program);

  static uint32_t count_reads, count_value;
  static bool bindable;
  FakeGuestMemory fake(+[](void *, uint64_t address, std::span<uint32_t> words) {
    constexpr std::array<uint32_t, 4> descriptor{0x8000u, 4u << 16u, 16u, 0x4dfacu};
    if (address == 0x1000u) {
      ++count_reads;
      words[0] = count_value;
    } else {
      words[0] = descriptor[(address - 0x2000u) / 4u];
    }
    return true;
  });
  FakeGuestMemory::gpu_written = 0x1000u;
  const auto walk = [&](const SrtRuntime &runtime, uint32_t value) {
    count_reads = 0;
    count_value = value;
    std::vector<uint32_t> flat;
    std::vector<std::pair<uint32_t, uint64_t>> gpu_words;
    Check(WalkSrt(plan, runtime, flat, nullptr, &gpu_words), "lane count walk failed");
    return WalkedActive(plan, 0);
  };
  const SrtRuntime checked{.can_bind_unreached = +[](uint64_t address, uint64_t size, bool written) {
    Check(address == 0x8000u && size == 64u && written, "a wrong range was checked");
    return bindable;
  }};
  Check(!walk({}, 0u) && count_reads == 1u && walk({}, 5u) && count_reads == 1u,
        "an unchecked binding was assumed");
  bindable = true;
  Check(walk(checked, 0u) == !host_bound && count_reads == (host_bound ? 1u : 0u) &&
            LastWalkAssumedNonzero() == !host_bound,
        "a GPU-written lane count was read, or a count the host can compare was not");
  bindable = false;
  Check(!walk(checked, 0u) && count_reads == 1u && !LastWalkAssumedNonzero() &&
            walk(checked, 5u) && count_reads == 1u,
        "an unsafe binding did not fall back to the real count");
  FakeGuestMemory::gpu_written = 0;
}

uint32_t PageWord(uint64_t address) { return static_cast<uint32_t>(address) * 2654435761u | 1u; }

// Reserves inaccessible pages at an address the page table covers, and opens the first `open`.
uint8_t *ReservePages(size_t open, size_t total) {
  auto *hint = reinterpret_cast<void *>(uint64_t{0x5100000000});
#if defined(_WIN32)
  auto *memory = VirtualAlloc(hint, total, MEM_RESERVE, PAGE_NOACCESS);
  Check(memory != nullptr && VirtualAlloc(memory, open, MEM_COMMIT, PAGE_READWRITE) != nullptr,
        "page allocation failed");
#else
  auto *memory = mmap(hint, total, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  Check(memory != MAP_FAILED && reinterpret_cast<uint64_t>(memory) < (uint64_t{1} << 40u) &&
            mprotect(memory, open, PROT_READ | PROT_WRITE) == 0,
        "page allocation failed");
#endif
  return static_cast<uint8_t *>(memory);
}

// Walks over real pages with real watchers: only loads the page table cannot answer may trap, and
// every value, captured address and word left to the GPU is the one the trapping walk gives.
void TestWalkerAsksBeforeLoading() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::PageManager;
  constexpr uint64_t page = Libs::Graphics::TRACKER_PAGE_SIZE;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  program.user_data_count = 2;
  auto &block = AddValueBlock(program);
  const auto emit = [&](ValueOpcode opcode, std::initializer_list<Value> args) {
    return Value(&block.AppendNewInst(opcode, args));
  };
  const auto load = [&](Value low, Value high, uint64_t offset) {
    const auto value = emit(ValueOpcode::LoadAddressU32,
                            {emit(ValueOpcode::GetAddressResource, {low, high}),
                             Value(static_cast<uint32_t>(offset)), Value(0u), Value(true)});
    value.Instruction()->SetFlags(
        MemoryFlags{.index = static_cast<uint32_t>(program.memory_info.size())});
    program.memory_info.push_back({.kind = ResourceKind::ScalarAddress, .planning_only = true});
    return value;
  };
  const auto low = emit(ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(0))});
  const auto high = emit(ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(1))});
  // Page 0 is clean, 1 holds GPU-written bytes, 2 only traps writes, 3 is unmapped.
  const std::array<uint64_t, 9> offsets{0x10u,        page - 4u,        page,
                                        page + 0x20u, page + 0x24u,     2u * page - 4u,
                                        2u * page,    3u * page + 0x8u, page + 0x40u};
  const auto flat_read = [&](Value value) {
    program.srt_reads.push_back({value, static_cast<uint32_t>(program.srt_reads.size())});
  };
  for (const auto offset : offsets) flat_read(load(low, high, offset));
  flat_read(load(Value(0u), Value(0u), 0x10u));        // Null.
  flat_read(load(Value(0u), Value(0xc000u), 0x10u));   // Past the table.
  DescriptorSource source;
  source.dwords[0] = program.srt_reads[8].value; // The host needs this one.
  source.dwords[1] = Value(0u);
  source.dword_count = 2;
  program.descriptor_sources.push_back(source);
  program.info.buffers.push_back({.source = 0});
  auto plan = Extract(program);

  auto *memory = ReservePages(3u * page, 4u * page);
  const auto base = reinterpret_cast<uint64_t>(memory);
  for (uint64_t offset = 0; offset < 3u * page; offset += 4u)
    *reinterpret_cast<uint32_t *>(memory + offset) = PageWord(base + offset);
  FakeGuestMemory fake(+[](void *start, uint64_t address, std::span<uint32_t> words) {
    if (address - reinterpret_cast<uint64_t>(start) >= 3u * page) return false;
    words[0] = PageWord(address);
    return true;
  }, memory);

  PageManager manager;
  const std::array user_data{static_cast<uint32_t>(base), static_cast<uint32_t>(base >> 32u)};
  const SrtRuntime trapping{.user_data = user_data};
  const SrtRuntime asking{.user_data = user_data, .page_watchers = manager.Watchers(),
                          .serve_load = FakeGuestMemory::Serve};
  struct Result {
    std::vector<uint32_t> flat;
    std::vector<std::pair<uint64_t, uint64_t>> reads;
    std::vector<std::pair<uint32_t, uint64_t>> gpu_words;
    uint32_t traps = 0, served = 0;
  };
  const auto walk = [&](const SrtRuntime &runtime) {
    Result result;
    FakeGuestMemory::traps = FakeGuestMemory::served = 0;
    Check(WalkSrt(plan, runtime, result.flat, &result.reads, &result.gpu_words), "page walk failed");
    result.traps = FakeGuestMemory::traps;
    result.served = FakeGuestMemory::served;
    return result;
  };
  const auto compare = [&](uint32_t trapping_traps, uint32_t traps, uint32_t served) {
    const auto before = walk(trapping), after = walk(asking);
    Check(before.flat == after.flat && before.reads == after.reads &&
              before.gpu_words == after.gpu_words && before.reads.size() == offsets.size() + 2u,
          "asking first changed what a walk returns");
    Check(before.traps == trapping_traps && before.served == 0u, "the plain walk changed");
    Check(after.traps == traps && after.served == served,
          "a load trapped that could have asked, or asked for nothing");
    for (size_t i = 0; i < offsets.size(); ++i) {
      const bool left = !after.gpu_words.empty() && after.gpu_words[0].first == i;
      Check(after.flat[i] == (left ? 1u : i == 7u ? 0u : PageWord(base + offsets[i])),
            "a walk read a wrong value");
    }
    return after;
  };
  // Nothing watched: null asks, the unmapped page and the address past the table trap.
  Check(compare(3u, 2u, 1u).gpu_words.empty(), "a clean word was left to the GPU");
  manager.UpdatePageWatchers<true>(base + 2u * page, page);
  manager.UpdatePageWatchers<true, true>(base + page, page);
  FakeGuestMemory::gpu_written = base + page + 0x20u; // Clean words around it are still served.
  Check(compare(8u, 2u, 6u).gpu_words ==
            std::vector{std::pair{3u, base + page + 0x20u}},
        "a GPU-written word was not left to the GPU");
  FakeGuestMemory::gpu_written = base + page + 0x40u;
  Check(compare(8u, 2u, 6u).gpu_words.empty(), "a word the host needs was left to the GPU");
  std::vector<std::pair<uint64_t, uint64_t>> missing;
  t_srt_readbacks.needed = false;
  ResourceSnapshot probed;
  ResourceSpecialization probed_as;
  Check(!ProbeResources(plan, asking, missing, probed, probed_as) &&
            missing == std::vector{std::pair{base + page + 0x40u, uint64_t{4}}} &&
            !t_srt_readbacks.needed && t_srt_readbacks.missing == nullptr,
        "a probe did not list the word the host needs, or read it");
  Check(compare(8u, 2u, 6u).flat[8] == PageWord(base + page + 0x40u) && t_srt_readbacks.needed,
        "a walk after a probe kept its zero, or its wait went unnoticed");
  FakeGuestMemory::gpu_written = 0;

  // With SrtServeAll no load is made, not even past the table.
  const SrtRuntime all{.user_data = user_data, .page_watchers = SrtServeAll,
                       .serve_load = FakeGuestMemory::Serve};
  const auto served = walk(all);
  Check(served.flat == walk(asking).flat && served.traps == 0u &&
            served.served == offsets.size() + 2u,
        "a load was made that had to be served");

  // The page closes and opens while the walk runs: a load asks, reads or traps, all the same.
  const auto expected = walk(asking).flat;
  std::atomic_bool stop{false};
  std::thread writer([&] {
    while (!stop.load(std::memory_order_relaxed)) {
      manager.UpdatePageWatchers<false, true>(base + page, page);
      manager.UpdatePageWatchers<true, true>(base + page, page);
    }
  });
  for (uint32_t i = 0; i < 20000u; ++i)
    Check(walk(asking).flat == expected, "a page that changed state gave a wrong value");
  stop = true;
  writer.join();
  manager.UpdatePageWatchers<false, true>(base + page, page);
  manager.UpdatePageWatchers<false>(base + 2u * page, page);
  compare(3u, 2u, 1u);
#if defined(_WIN32)
  VirtualFree(memory, 0, MEM_RELEASE);
#else
  munmap(memory, 4u * page);
#endif
}

void TestCyclicControlPredicatesRemainUnknown() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  for (uint32_t i = 0; i < 4; ++i) AddValueBlock(program);
  auto &entry = *program.blocks[0];
  auto &left = *program.blocks[1];
  auto &right = *program.blocks[2];
  auto &exit = *program.blocks[3];
  const auto lane = Value(&entry.AppendNewInst(ValueOpcode::GetBuiltin,
      {Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId)), Value(0u)}));
  const auto u = Value(&entry.AppendNewInst(ValueOpcode::INotEqual32, {lane, Value(0u)}));
  const auto v = Value(&entry.AppendNewInst(ValueOpcode::INotEqual32, {lane, Value(1u)}));
  auto &p = left.AppendNewInst(ValueOpcode::Phi);
  auto &q = right.AppendNewInst(ValueOpcode::Phi);
  p.SetFlags(Type::U1);
  q.SetFlags(Type::U1);
  const auto a = Value(&left.AppendNewInst(ValueOpcode::LogicalAnd, {u, Value(&p)}));
  const auto b = Value(&right.AppendNewInst(ValueOpcode::LogicalAnd, {v, Value(&q)}));
  p.AddPhiOperand(&entry, Value(true));
  p.AddPhiOperand(&right, b);
  q.AddPhiOperand(&entry, Value(true));
  q.AddPhiOperand(&left, a);
  const auto branch = [](Block &block, Value condition, Block &yes, Block &no) {
    block.SetCondition(condition);
    block.terminator.kind = TerminatorKind::ConditionalBranch;
    block.terminator.true_block = &yes;
    block.terminator.false_block = &no;
    block.AddBranch(&yes);
    block.AddBranch(&no);
  };
  // Two loop entries have no single header whose Phi can be discarded up front.
  branch(entry, u, left, right);
  branch(left, a, right, exit);
  branch(right, b, left, exit);
  auto plan = Extract(program);
  uint32_t value = 99;
  Check(!EvaluateSrtValue(plan, {}, plan.control_flow[1].condition, value) &&
            !EvaluateSrtValue(plan, {}, plan.control_flow[2].condition, value),
        "cyclic varying control acquired an unsupported uniform value");
  Check(ReachedBlocks(plan, {}) == std::vector<uint8_t>({1, 1, 1, 1}),
        "cyclic control lost a possible branch during reachability");
}

void TestBackEdgeReachesPhiPredecessor() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.user_data_count = 3;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  for (uint32_t i = 0; i < 4; ++i) AddValueBlock(program);
  auto &entry = *program.blocks[0];
  auto &header = *program.blocks[1];
  auto &body = *program.blocks[2];
  auto &exit = *program.blocks[3];
  const auto branch = [](Block &block, Block &target, Value condition = {}, Block *other = nullptr) {
    block.terminator.kind = other ? TerminatorKind::ConditionalBranch : TerminatorKind::Branch;
    block.terminator.true_block = &target;
    block.terminator.false_block = other;
    if (other) block.SetCondition(condition);
    block.AddBranch(&target);
    if (other) block.AddBranch(other);
  };
  // header: p = Phi(entry: 0, body: 1); table[1] == p enters body, which returns to header. The
  // first pass evaluates p and loads table[1] before body is reached; the walk must revisit both,
  // capture the load once and reach exit, which loads table[0].
  program.memory_info.push_back({.kind = ResourceKind::ScalarAddress});
  const auto table = Value(&entry.AppendNewInst(ValueOpcode::GetAddressResource,
      {Value(&entry.AppendNewInst(ValueOpcode::GetUserData, {Value(ScalarReg(0))})),
       Value(&entry.AppendNewInst(ValueOpcode::GetUserData, {Value(ScalarReg(1))}))}));
  const auto load = [&](Block &block, uint32_t offset) -> Inst & {
    auto &read = block.AppendNewInst(ValueOpcode::LoadAddressU32, {table, Value(offset), Value(0u), Value(true)});
    read.SetFlags(MemoryFlags{.index = 0});
    return read;
  };
  auto &p = header.AppendNewInst(ValueOpcode::Phi);
  p.SetFlags(Type::U32);
  p.AddPhiOperand(&entry, Value(0u));
  p.AddPhiOperand(&body, Value(1u));
  branch(entry, header);
  branch(header, body, Value(&header.AppendNewInst(ValueOpcode::IEqual32, {Value(&load(header, 4u)), Value(&p)})),
         &exit);
  branch(body, header);
  exit.terminator.kind = TerminatorKind::Return;
  program.srt_reads.push_back({Value(&load(exit, 0u)), 0});
  exit.AppendNewInst(ValueOpcode::ReadConst,
                     {Value(&exit.AppendNewInst(ValueOpcode::GetSrtResource)), Value(0u)});
  auto plan = Extract(program);
  Check(plan.control_flow.size() == 4 && plan.control_phi_predecessors.size() == 1,
        "back-edge plan lost its control flow or Phi");
  plan.capture_specialization_reads = true;
  const std::array<uint32_t, 2> user_data{0x1000u, 0u};
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  {
    // The table is unmapped: its loads read zero instead of faulting the walk.
    FakeGuestMemory unmapped;
    Check(MaterializeResources(plan, {.user_data = user_data}, snapshot, specialization) &&
              snapshot.flattened_srt == std::vector<uint32_t>{0u},
          "faulting load in a reachable block did not read zero");
  }
  for (uint32_t selected : {0u, 1u}) {
    FakeGuestMemory fake(+[](void *userdata, uint64_t address, std::span<uint32_t> words) {
          words[0] = address == 0x1000u ? 0x5678u : *static_cast<uint32_t *>(userdata);
          return address == 0x1000u || address == 0x1004u;
        }, &selected);
    Check(MaterializeResources(plan, {.user_data = user_data}, snapshot, specialization) &&
              snapshot.flattened_srt == std::vector<uint32_t>{0x5678u},
          "back edge to an evaluated Phi left its exit unreachable");
    Check(snapshot.specialization_reads ==
              std::vector<std::pair<uint64_t, uint64_t>>{{0x1004u, 4u}, {0x1000u, 4u}},
          "Phi restart kept the loads of the abandoned pass");
    Check(ReachedBlocks(plan, {.user_data = user_data}) ==
              (selected == 0u ? std::vector<uint8_t>{1, 1, 1, 1} : std::vector<uint8_t>{1, 1, 0, 1}),
          "Phi restart followed a rejected edge or missed a reachable one");
  }
}

void TestEmptyScalarBufferSpecialization() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  struct Fixture {
    Program program;
    std::vector<std::pair<Inst *, Type>> uses;
    Inst *nonnull = nullptr;
  };
  const auto make_fixture = [] {
    Fixture fixture;
    auto &program = fixture.program;
    program.stage = Libs::Graphics::ShaderType::Compute;
    program.srt_plan_complete = program.resource_tracking_complete = true;
    program.user_data_count = 4u;
    auto &block = AddValueBlock(program);
    DescriptorSource source;
    source.dword_count = 4u;
    for (uint32_t word = 0; word < 4u; ++word)
      source.dwords[word] = Value(&block.AppendNewInst(ValueOpcode::GetUserData,
          {Value(static_cast<ScalarReg>(word))}));
    program.descriptor_sources.push_back(source);
    program.info.buffers.push_back({.source = 0u, .read = true, .scalar = true});
    const auto table = Value(&block.AppendNewInst(ValueOpcode::GetBufferResource,
        {source.dwords[0], source.dwords[1], source.dwords[2], source.dwords[3]}));
    std::array<Value, 4> words;
    for (uint32_t word = 0; word < 4u; ++word) {
      program.memory_info.push_back({.kind = ResourceKind::ScalarBuffer, .resource = 0u,
                                     .offset = word * 4u});
      auto &read = block.AppendNewInst(ValueOpcode::ReadConstBuffer, {table, Value(0u)});
      read.SetFlags(MemoryFlags{.index = word});
      words[word] = Value(&read);
    }
    const auto handle = Value(&block.AppendNewInst(ValueOpcode::GetBufferResource,
        {words[0], words[1], words[2], words[3]}));
    for (const auto opcode : {ValueOpcode::ReadConstBuffer, ValueOpcode::LoadBufferU8,
                              ValueOpcode::LoadBufferU16, ValueOpcode::LoadBufferU32,
                              ValueOpcode::LoadBufferU32x2, ValueOpcode::LoadBufferU32x3,
                              ValueOpcode::LoadBufferU32x4}) {
      const auto index = static_cast<uint32_t>(program.memory_info.size());
      program.memory_info.push_back({.kind = ResourceKind::IndirectBuffer, .resource = UINT32_MAX,
          .data_dwords = BufferComponentCount(opcode),
          .data_bits = opcode == ValueOpcode::LoadBufferU8 ? 8u : opcode == ValueOpcode::LoadBufferU16 ? 16u : 32u,
          .formatted = opcode == ValueOpcode::LoadBufferU32});
      auto &read = opcode == ValueOpcode::ReadConstBuffer
          ? block.AppendNewInst(opcode, {handle, Value(0u)})
          : block.AppendNewInst(opcode, {handle, Value(0u), Value(0u), Value(0u), Value(true)});
      read.SetFlags(MemoryFlags{.index = index});
      fixture.uses.emplace_back(&block.AppendNewInst(ValueOpcode::Identity, {Value(&read)}), read.GetType());
    }
    const auto nonnull = Value(&block.AppendNewInst(ValueOpcode::GetBufferResource,
        {words[0], words[1], words[2], Value(1u)}));
    auto &read = block.AppendNewInst(ValueOpcode::ReadConstBuffer, {nonnull, Value(0u)});
    read.SetFlags(MemoryFlags{.index = 4u});
    fixture.nonnull = &block.AppendNewInst(ValueOpcode::Identity, {Value(&read)});
    return fixture;
  };
  auto fixture = make_fixture();
  auto plan = Extract(fixture.program);
  std::array<uint32_t, 4> descriptor{0x1000u, 8u << 16u, 0u, 3u << 28u};
  uint32_t reads = 0u;
  const SrtRuntime runtime{.user_data = descriptor, .userdata = &reads,
                           .read_specialization_memory = RejectSpecializationRead};
  FakeGuestMemory fake(RejectSpecializationRead, &reads);
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization, empty, populated;
  for (const uint32_t records : {0u, 1u, 0x20000000u, 0u}) {
    descriptor[2] = records;
    Check(MaterializeResources(plan, runtime, snapshot, specialization) && reads == 0u &&
              specialization.buffers[0].scalar_empty == (records == 0u),
          "scalar emptiness read table contents or truncated its 64-bit byte size");
    if (records == 0u) {
      if (empty.buffers.empty()) empty = specialization;
      else Check(specialization == empty, "returning to an empty scalar table changed its specialization");
    }
    else if (records == 1u) populated = specialization;
    else Check(specialization == populated, "nonempty scalar size created a shader permutation");
    auto current = make_fixture();
    ApplyResourceSpecialization(current.program, specialization);
    for (const auto &[use, type] : current.uses) {
      const auto value = use->Arg(0).Resolve();
      Check(value.GetType() == type, "empty scalar-table folding changed the load result type");
      if (records != 0u) {
        Check(value.TryInstruction() != nullptr && BufferAccessOf(value.Instruction()->GetOpcode()) == BufferAccess::Read,
              "nonempty scalar table lost a runtime buffer load");
      } else if (value.IsImmediate()) {
        Check(value == Value(uint8_t{0}) || value == Value(uint16_t{0}) || value == Value(0u),
              "empty scalar table did not produce a typed zero");
      } else {
        for (size_t component = 0; component < value.Instruction()->NumArgs(); ++component)
          Check(value.Instruction()->Arg(component) == Value(0u),
                "empty scalar table retained a nonzero vector component");
      }
    }
    Check(current.nonnull->Arg(0).Resolve().TryInstruction() != nullptr,
          "a partly nonzero indirect descriptor was treated as unbound");
  }
  Check(empty != populated, "empty-to-populated scalar transition reused the folded specialization");
  plan.info.buffers[0].scalar = false;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
            !specialization.buffers[0].scalar_empty,
        "vector-only resource acquired scalar-empty specialization");
  const auto folded = empty;
  empty.buffers[0].indirect_root = 0u;
  empty.buffers.push_back(empty.buffers[0]);
  empty.buffers[1].scalar_empty = false;
  ApplyResourceSpecialization(fixture.program, empty);
  // A planning-only read still names its scalar register, which is no resource index.
  for (const uint32_t scalar_register : {0u, 17u}) {
    auto planned = make_fixture();
    for (uint32_t word = 0; word < 4u; ++word) {
      planned.program.memory_info[word].resource = scalar_register;
      planned.program.memory_info[word].planning_only = true;
    }
    ApplyResourceSpecialization(planned.program, folded);
    Check(planned.nonnull->Arg(0).Resolve().Instruction()->Arg(0).Resolve().Instruction()->Arg(0)
                  .Resolve().TryInstruction() != nullptr,
          "a planning-only read was folded by the buffer that its register number names");
  }
  for (const auto &[use, type] : fixture.uses)
    Check(use->Arg(0).GetType() == type && use->Arg(0).Resolve().TryInstruction() != nullptr &&
              BufferAccessOf(use->Arg(0).ResolveInstruction()->GetOpcode()) == BufferAccess::Read,
          "empty root folded a scalar read with nonempty candidates");
}

void TestMixedSamplerVariantsShareRuntimeDescriptor() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  auto program = MixedSamplerProgram();
  auto plan = Extract(program);
  std::array<uint32_t, 2> user_data{0x11111111u, 0x22222222u};
  const SrtRuntime runtime{.user_data = user_data};
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization),
        "mixed sampler materialization failed");
  ApplyResourceSpecialization(program, specialization);
  const auto &samplers = program.info.samplers;
  Check(snapshot.samplers.size() == 2 && samplers.size() == 3 &&
            samplers[0].snapshot_index == 0 && samplers[1].snapshot_index == 1 &&
            samplers[2].snapshot_index == 1 &&
            samplers[0].source == plan.info.samplers[0].source &&
            samplers[1].source == plan.info.samplers[1].source &&
            samplers[2].source == samplers[1].source &&
            !samplers[1].force_point_filtering && samplers[2].force_point_filtering &&
            program.info.sampled_pairs[2].sampler == 2,
        "native sampler variants lost their source identity or binding order");
  const auto capacity = snapshot.samplers.capacity();
  user_data[1] = 0x33333333u;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
            snapshot.samplers.size() == 2 && snapshot.samplers.capacity() == capacity &&
            snapshot.samplers[samplers[0].snapshot_index].dwords[0] == user_data[0] &&
            snapshot.samplers[samplers[1].snapshot_index].dwords[0] == user_data[1] &&
            snapshot.samplers[samplers[2].snapshot_index].dwords[0] == user_data[1],
        "sampler variants retained stale or duplicated descriptors after refresh");
}

// A storage table with filtered accesses materializes when its candidates share one swizzle,
// whatever their formats.
void TestIndirectStorageSwizzles() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using F = Libs::Graphics::Prospero::BufferFormat;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  const auto x001 = Libs::Graphics::DstSel(4, 0, 0, 1);
  for (const auto format : {F::k8UNorm, F::k8_8UNorm}) {
    DescriptorSource source;
    source.dword_count = 8u;
    source.dwords.fill(Value(0u));
    source.dwords[0] = Value(0x100u);
    source.dwords[1] = Value(uint32_t(format) << 20u);
    source.dwords[3] =
        Value(x001 | (uint32_t(Libs::Graphics::Prospero::ImageType::kColor2D) << 28u));
    program.descriptor_sources.push_back(source);
  }
  DescriptorSource root;
  root.dword_count = 8u;
  root.dwords.fill(Value(0u));
  root.indirect_descriptor.emplace(DescriptorSource::IndirectDescriptor{}).sources = {0, 1};
  program.descriptor_sources.push_back(root);
  program.info.images.push_back({.source = 2u, .resource_class = ImageResourceClass::Storage,
      .dimension = Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D,
      .written = true, .unfiltered_access_only = false});
  auto plan = Extract(program);
  const SrtRuntime runtime{};
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization),
        "indirect storage candidates sharing one swizzle were incompatible");
}

// A storage swizzle that fills only the channels an unconverted format lacks becomes the identity.
void TestStorageFillSwizzle() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::DstSel;
  using F = Libs::Graphics::Prospero::BufferFormat;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  program.user_data_count = 2u;
  auto &block = AddValueBlock(program);
  DescriptorSource source;
  source.dword_count = 8u;
  source.dwords.fill(Value(0u));
  source.dwords[0] = Value(0x100u);
  source.dwords[1] = Value(&block.AppendNewInst(ValueOpcode::GetUserData, {Value(ScalarReg(0))}));
  source.dwords[3] = Value(&block.AppendNewInst(ValueOpcode::GetUserData, {Value(ScalarReg(1))}));
  program.descriptor_sources.push_back(source);
  program.info.images.push_back({.source = 0u, .resource_class = ImageResourceClass::Storage,
      .dimension = Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D, .written = true});
  auto plan = Extract(program);
  std::array<uint32_t, 2> data{};
  const SrtRuntime runtime{.user_data = data};
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  const auto x001 = DstSel(4, 0, 0, 1), xyz1 = DstSel(4, 5, 6, 1);
  struct Case { F format; uint32_t swizzle; uint32_t expected; };
  for (const auto test : {Case{F::k8UNorm, x001, ShaderImageIdentitySwizzle},
                          Case{F::k8_8UNorm, DstSel(4, 5, 0, 1), ShaderImageIdentitySwizzle},
                          Case{F::k8_8UNorm, x001, x001},
                          Case{F::k11_11_10Float, xyz1, ShaderImageIdentitySwizzle},
                          Case{F::k8_8_8_8UNorm, xyz1, xyz1},
                          Case{F::k16SInt, x001, x001}}) {
    data[0] = uint32_t(test.format) << 20u;
    data[1] = test.swizzle | (uint32_t(Libs::Graphics::Prospero::ImageType::kColor2D) << 28u);
    Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
              specialization.images[0].shader_swizzle == test.expected,
          "a storage swizzle was dropped where it stores a channel, or kept where it only fills");
  }
}

void TestSignedStorageSpecialization() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using F = Libs::Graphics::Prospero::BufferFormat;
  using N = Libs::Graphics::Prospero::TextureNumericClass;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  program.user_data_count = 1u;
  auto &block = AddValueBlock(program);
  DescriptorSource source;
  source.dword_count = 8u;
  source.dwords.fill(Value(0u));
  source.dwords[0] = Value(0x100u);
  source.dwords[1] = Value(&block.AppendNewInst(ValueOpcode::GetUserData, {Value(ScalarReg(0))}));
  constexpr auto swizzle = Libs::Graphics::DstSel(5, 4, 1, 0);
  source.dwords[3] = Value(swizzle |
      (uint32_t(Libs::Graphics::Prospero::ImageType::kColor2D) << 28u));
  program.descriptor_sources.push_back(source);
  program.info.images.push_back({.source = 0u, .resource_class = ImageResourceClass::Storage,
      .dimension = Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D, .written = true});
  auto plan = Extract(program);
  std::array<uint32_t, 1> data{};
  const SrtRuntime runtime{.user_data = data};
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization, signed16;
  for (const auto format : {F::k16SInt, F::k32SInt, F::k16SInt}) {
    data[0] = uint32_t(format) << 20u;
    Check(MaterializeResources(plan, runtime, snapshot, specialization),
          "write-only signed storage image failed materialization");
    const auto conversion = format == F::k16SInt ? format : F::kInvalid;
    const auto view = format == F::k16SInt ? F::k16UInt : F::k32UInt;
    Check(specialization.images[0].numeric_class == N::Uint &&
              specialization.images[0].conversion_format == conversion &&
              specialization.images[0].shader_swizzle == swizzle &&
              snapshot.images[0].dwords[1] == data[0] &&
              RawSignedStorageFormat(plan.info.images[0], format) == view,
          "signed storage specialization lost guest format, conversion, swizzle or raw view width");
    if (format == F::k16SInt) {
      if (signed16.images.empty()) signed16 = specialization;
      else Check(specialization == signed16, "signed storage format refresh retained a stale specialization");
    } else {
      Check(specialization != signed16, "signed 16/32-bit stores shared incompatible conversion state");
    }
    ApplyResourceSpecialization(program, specialization);
    const auto binding = DescriptorBindingForImage(program.info.images[0]);
    Check(binding && ImageBindingResourceClass(*binding) == ImageResourceClass::Storage,
          "signed storage conversion did not reuse the unsigned storage binding");
  }
  std::vector<std::pair<uint64_t, uint64_t>> missing; // The GPU thread would bind null instead.
  for (const auto format : {F::k8SInt, F::k16SInt, F::k32SInt}) {
    data[0] = uint32_t(format) << 20u;
    auto &image = plan.info.images[0];
    image.read = true;
    Check(RawSignedStorageFormat(image, format) == F::kInvalid &&
              !ProbeResources(plan, runtime, missing, snapshot, specialization),
          "signed raw storage view accepted a non-atomic read/write image");
    image.atomic = true;
    Check(RawSignedStorageFormat(image, format) == F::kInvalid &&
              ProbeResources(plan, runtime, missing, snapshot, specialization) == (format == F::k32SInt),
          "signed storage conversion changed atomic format eligibility");
    image.atomic64 = true;
    Check(RawSignedStorageFormat(image, format) == F::kInvalid &&
              !ProbeResources(plan, runtime, missing, snapshot, specialization),
          "signed 16/32-bit image acquired a 64-bit atomic raw view");
    image.resource_class = ImageResourceClass::Sampled;
    image.written = image.atomic = image.atomic64 = false;
    Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
              specialization.images[0].numeric_class == N::Sint &&
              specialization.images[0].conversion_format == F::kInvalid &&
              Libs::Graphics::Prospero::NumBytesPerElement(format) ==
                  (format == F::k8SInt ? 1u : format == F::k16SInt ? 2u : 4u) &&
              RawSignedStorageFormat(image, format) == F::kInvalid,
          "storage conversion changed ordinary signed image reads");
    image.resource_class = ImageResourceClass::Storage;
    image.written = true;
    image.read = false;
  }
  // A 32-bit atomic accepts a k8UInt T# only where every use is an OR whose result is unused.
  auto &image = plan.info.images[0];
  image.read = image.atomic = true;
  for (const bool unread_or : {false, true}) {
    image.unread_or_only = unread_or;
    for (const auto format : {F::k8UInt, F::k16UInt, F::k8SInt}) {
      data[0] = uint32_t(format) << 20u;
      Check(ProbeResources(plan, runtime, missing, snapshot, specialization) ==
                (unread_or && format == F::k8UInt),
            "a 32-bit image atomic accepted a format it cannot update, or rejected an unread OR");
    }
  }
}

// One descriptor serves a store, an atomic that a user-data condition guards, and an image no
// block lists. Unreached, the atomic reads a zero descriptor instead of the RGBA8 format the
// others use; reached, it rejects that format.
void TestUnreachedImageIgnoresSharedDescriptor(bool atomic64) {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind;
  using Libs::Graphics::Prospero::BufferFormat;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  program.user_data_count = 2u;
  auto &entry = AddValueBlock(program);
  auto &guarded = AddValueBlock(program);
  auto &done = AddValueBlock(program);
  const auto user = [&](uint32_t index) {
    return Value(&entry.AppendNewInst(ValueOpcode::GetUserData, {Value(ScalarReg(index))}));
  };
  DescriptorSource source;
  source.dword_count = 8u;
  source.dwords.fill(Value(0u));
  source.dwords[0] = Value(0x100u);
  source.dwords[1] = user(0);
  source.dwords[3] = Value(uint32_t(Libs::Graphics::Prospero::ImageType::kColor2D) << 28u);
  program.descriptor_sources.push_back(source);
  const auto dimension = Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D;
  for (const bool atomic : {false, true, false})
    program.info.images.push_back({.source = 0u, .resource_class = ImageResourceClass::Storage,
        .dimension = dimension, .written = true, .atomic = atomic, .atomic64 = atomic && atomic64});
  for (uint32_t image = 0; image < 2u; ++image)
    program.memory_info.push_back({.kind = ResourceKind::Image, .resource = image});
  entry.AppendNewInst(ValueOpcode::ImageWrite, {Value(0u), Value(0u), Value(0u), Value(true)})
      .SetFlags(MemoryFlags{.index = 0});
  guarded.AppendNewInst(atomic64 ? ValueOpcode::ImageAtomicUMax64 : ValueOpcode::ImageAtomicUMax32,
                        {Value(0u), Value(0u), Value(0u), Value(true)})
      .SetFlags(MemoryFlags{.index = 1});
  entry.SetCondition(Value(&entry.AppendNewInst(ValueOpcode::INotEqual32, {user(1), Value(0u)})));
  entry.terminator.kind = TerminatorKind::ConditionalBranch;
  entry.terminator.true_block = &guarded;
  entry.terminator.false_block = &done;
  guarded.terminator.kind = TerminatorKind::Branch;
  guarded.terminator.true_block = &done;
  done.terminator.kind = TerminatorKind::Return;
  auto plan = Extract(program);
  std::array<uint32_t, 2> data{uint32_t(BufferFormat::k8_8_8_8UNorm) << 20u, 0u};
  const SrtRuntime runtime{.user_data = data};
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
            snapshot.images[0].dwords[1] == data[0] && snapshot.images[2].dwords[1] == data[0] &&
            snapshot.images[1] == DescriptorValue{.dword_count = 8u},
        "unreached atomic image kept the shared descriptor or an unlisted image lost it");
  data[1] = 1u;
  std::vector<std::pair<uint64_t, uint64_t>> missing;
  Check(!ProbeResources(plan, runtime, missing, snapshot, specialization) &&
            MaterializeResources(plan, runtime, snapshot, specialization) &&
            snapshot.images[1] == DescriptorValue{.dword_count = 8u},
        "reached atomic image accepted a format its width rejects");
}

void TestIndirectImageSamplerClasses(bool mixed) {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::Prospero::BufferFormat;
  using Libs::Graphics::Prospero::TextureNumericClass;
  auto program = MixedSamplerProgram();
  auto &first = program.descriptor_sources[0];
  first.dwords[0] = Value(0x100u);
  first.dwords[1] = Value(static_cast<uint32_t>(BufferFormat::k8UNorm) << 20u);
  first.dwords[3] = program.descriptor_sources[1].dwords[3];
  program.descriptor_sources[1].dwords[1] = Value(static_cast<uint32_t>(
      mixed ? BufferFormat::k8UInt : BufferFormat::k8UNorm) << 20u);
  DescriptorSource root;
  root.dword_count = 8;
  root.dwords.fill(Value(0u));
  root.indirect_descriptor.emplace(DescriptorSource::IndirectDescriptor{}).sources = {0, 1, 0};
  program.info.images.resize(1);
  program.info.images[0].source = static_cast<uint32_t>(program.descriptor_sources.size());
  program.descriptor_sources.push_back(root);
  program.info.samplers.resize(1);
  program.info.sampled_pairs.resize(1);
  auto plan = Extract(program);
  std::array<uint32_t, 1> user_data{0x11111111u};
  uint32_t reads = 0;
  const SrtRuntime runtime{.user_data = user_data, .userdata = &reads,
                           .read_specialization_memory = RejectSpecializationRead};
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) && reads == 0 &&
            snapshot.images.size() == 2 && snapshot.images[0].dwords[0] == 0x100u &&
            snapshot.images[1].dwords[0] == 1u &&
            specialization.images[0].numeric_class == TextureNumericClass::Float &&
            specialization.images[1].numeric_class ==
                (mixed ? TextureNumericClass::Uint : TextureNumericClass::Float),
        "indirect image materialization rejected or changed a typed candidate");
  const auto offset = specialization.images[0].indirect_mapping_offset;
  Check(snapshot.flattened_srt[offset] == 3u &&
            snapshot.flattened_srt[offset + 2u] == 0u &&
            snapshot.flattened_srt[offset + 4u] == 1u &&
            snapshot.flattened_srt[offset + 6u] == 0u,
        "mixed image classes changed selector ordinals or duplicated candidates");
  ApplyResourceSpecialization(program, specialization);
  Check(program.info.images[0].indirect_resources == std::vector<uint32_t>({0, 1}) &&
            snapshot.samplers.size() == 1 && program.info.samplers.size() == (mixed ? 2u : 1u),
        "indirect images lost candidates or created unnecessary sampler variants");
  user_data[0] = 0x33333333u;
  Check(MaterializeResources(plan, runtime, snapshot, specialization),
        "mixed image sampler refresh failed");
  for (uint32_t index = 0; index < program.info.samplers.size(); ++index) {
    const auto &sampler = program.info.samplers[index];
    Check(sampler.snapshot_index == 0u && sampler.source == plan.info.samplers[0].source &&
              sampler.force_point_filtering == (index != 0u) &&
              sampler.integer_border == (index != 0u) &&
              snapshot.samplers[sampler.snapshot_index].dwords[0] == user_data[0],
          "typed sampler variants lost filtering, border class, or shared live descriptor");
  }
}

Libs::Graphics::ShaderRecompiler::IR::DescriptorValue BufferDescriptor(uint32_t stride,
                                                                        uint32_t records) {
  return {.dwords = {0x1000u, stride << 16u, records, 0u}, .dword_count = 4u};
}

// Every field of a variant counts towards its hash, and nothing else does.
void TestSpecializationHash() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  ResourceSpecialization base;
  base.buffers.resize(2);
  base.images.resize(2);
  base.samplers.resize(2);
  std::vector<uint64_t> hashes{HashSpecialization(base), HashSpecialization({})};
  const auto differs = [&](const char *what, auto &&change) {
    auto other = base;
    change(other);
    Check(other != base, what);
    hashes.push_back(HashSpecialization(other));
  };
  const auto fields = [&](const char *what, auto list) {
    // In both entries, so that the place counts as well.
    for (const size_t at : {size_t{0}, size_t{1}}) {
      const auto each = [&](auto field) {
        differs(what, [&](auto &other) {
          auto &value = (other.*list)[at].*field;
          using T = std::remove_reference_t<decltype(value)>;
          value = static_cast<T>(static_cast<uint32_t>(value) ^ 1u);
        });
      };
      if constexpr (std::is_same_v<decltype(list), decltype(&ResourceSpecialization::buffers)>) {
        using B = ResourceSpecialization::Buffer;
        each(&B::packed_stride), each(&B::descriptor_format), each(&B::descriptor_swizzle);
        each(&B::zero_stride_oob), each(&B::scalar_empty), each(&B::indirect_root);
        each(&B::indirect_search_iterations);
      } else if constexpr (std::is_same_v<decltype(list), decltype(&ResourceSpecialization::images)>) {
        using I = ResourceSpecialization::Image;
        each(&I::numeric_class), each(&I::dimension), each(&I::mip_count);
        each(&I::conversion_format), each(&I::shader_swizzle), each(&I::srgb_decode);
        each(&I::indirect_root);
        each(&I::indirect_search_iterations), each(&I::cube), each(&I::skip_degamma);
        each(&I::fmask), each(&I::heap);
      } else {
        using S = ResourceSpecialization::Sampler;
        each(&S::indirect_root);
        each(&S::indirect_search_iterations), each(&S::force_unnormalized);
      }
    }
  };
  fields("buffer field", &ResourceSpecialization::buffers);
  fields("image field", &ResourceSpecialization::images);
  fields("sampler field", &ResourceSpecialization::samplers);
  differs("buffer count", [](auto &other) { other.buffers.emplace_back(); });
  differs("image count", [](auto &other) { other.images.pop_back(); });
  differs("sampler count", [](auto &other) { other.samplers.clear(); });
  std::ranges::sort(hashes);
  Check(std::ranges::adjacent_find(hashes) == hashes.end(), "two variants have the same hash");

  // The shader reads at run time where the keys of its tables start.
  auto moved = base;
  for (auto &buffer : moved.buffers) buffer.indirect_mapping_offset += 7u;
  for (auto &image : moved.images) image.indirect_mapping_offset += 8u;
  for (auto &sampler : moved.samplers) sampler.indirect_mapping_offset += 9u;
  Check(moved != base && HashSpecialization(moved) == HashSpecialization(base),
        "the place of a table's keys made another variant");

  // Padding is not part of a variant.
  auto copy = base;
  for (auto &image : copy.images) {
    const auto value = image;
    std::memset(static_cast<void *>(&image), 0xa5, sizeof(image));
    auto &[a, b, c, d, e, f, g, h, i, j, k, l, m] = image;
    a = value.numeric_class, b = value.dimension, c = value.mip_count;
    d = value.conversion_format, e = value.shader_swizzle, f = value.srgb_decode;
    g = value.indirect_root, h = value.indirect_mapping_offset;
    i = value.indirect_search_iterations, j = value.cube, k = value.skip_degamma;
    l = value.fmask, m = value.heap;
  }
  Check(copy == base && HashSpecialization(copy) == HashSpecialization(base),
        "padding changed the hash of a variant");
}

void TestEmptyBufferSharesModule() {
  using namespace Libs::Graphics;
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Shape = ResourceSpecialization::Buffer;
  const auto plan = [](MemoryInfo memory) {
    ResourcePlan result;
    result.stage = ShaderType::Compute;
    result.info.buffers.push_back({.read = true, .formatted = memory.formatted});
    memory.kind = ResourceKind::Buffer;
    result.memory_info.push_back(memory);
    return result;
  };
  const Shape null_shape{.descriptor_swizzle = 0u, .zero_stride_oob = true};
  // X from memory, W constant 1.
  const Shape bound{.packed_stride = 8u, .descriptor_format = Prospero::BufferFormat::k32Float,
                    .descriptor_swizzle = DstSel(4, 0, 0, 1)};
  const ResourceSpecialization compiled{.buffers = {bound}}, wanted{.buffers = {null_shape}};
  const auto serves = [&](const ResourcePlan &p, const DescriptorValue &descriptor) {
    const ResourceSnapshot snapshot{.buffers = {descriptor}};
    return ServesSpecialization(p, compiled, wanted, &snapshot);
  };
  const auto reads = [](uint32_t components, bool typed = false, uint32_t bits = 32u) {
    return MemoryInfo{.data_dwords = bits == 16u ? (components + 1u) / 2u : components,
                      .data_bits = bits, .component_count = components, .typed = typed,
                      .formatted = true};
  };
  const DescriptorValue null{.dword_count = 4u};
  Check(serves(plan({.data_dwords = 4u}), null), "a raw null buffer needed its own module");
  Check(serves(plan(reads(3u)), null), "a formatted null buffer needed its own module");
  Check(serves(plan(reads(4u, true)), null), "a typed load does not read the constant channel");
  // The bound shape returns 1 out of bounds where the null descriptor's module returns 0.
  Check(!serves(plan(reads(4u)), null), "a constant-one channel was read through the wrong shape");
  Check(!serves(plan(reads(4u, false, 16u)), null) && serves(plan(reads(3u, false, 16u)), null),
        "D16 loads checked the wrong channels");
  Check(serves(plan({.data_dwords = 1u}), BufferDescriptor(8u, 0u)),
        "a buffer without records needed its own module");
  // The reverse: a module built for the null shape has no reads left.
  const ResourceSnapshot live{.buffers = {BufferDescriptor(8u, 4u)}};
  Check(!ServesSpecialization(plan({.data_dwords = 1u}), wanted, compiled, &live),
        "a bound buffer used the null module");

  // A new variant takes the known shape of what it leaves empty, and only of that.
  ResourcePlan two = plan({.data_dwords = 1u});
  two.descriptor_sources.resize(1u);
  two.info.buffers.push_back(two.info.buffers[0]);
  const Shape raw{.packed_stride = 16u};
  const Shape other_raw{.packed_stride = 32u};
  const ResourceSnapshot snapshot{.buffers = {null, BufferDescriptor(32u, 4u)}};
  const ResourceSpecialization earlier{.buffers = {raw, null_shape}};
  const std::array known{&earlier};
  ResourceSpecialization merged{.buffers = {null_shape, other_raw}};
  MergeSpecializations(two, known, &snapshot, merged);
  Check(merged.buffers == std::vector{raw, other_raw}, "merged variant has the wrong shapes");

  // A bound buffer whose zero stride puts every read out of bounds must not be read through the
  // other shape, so its descriptor goes.
  ResourceSnapshot zero_stride{.buffers = {BufferDescriptor(0u, 64u), BufferDescriptor(32u, 4u)}};
  const ResourceSpecialization seen{.buffers = {null_shape, other_raw}};
  Check(ServesSpecialization(two, merged, seen, &zero_stride), "a zero stride needed its own module");
  // A remembered answer holds for other descriptors only if they are empty in the same places.
  const auto inputs = [&](const DescriptorValue &first, const DescriptorValue &second, size_t words) {
    ResourceSnapshot asked{.buffers = {first, second}};
    asked.flattened_srt.resize(words);
    std::vector<uint32_t> result;
    ServingInputs(two, asked, result);
    return result;
  };
  const auto live_inputs = inputs(BufferDescriptor(8u, 4u), BufferDescriptor(32u, 4u), 2u);
  Check(live_inputs == inputs(BufferDescriptor(16u, 9u), BufferDescriptor(32u, 1u), 2u) &&
            live_inputs != inputs(null, BufferDescriptor(32u, 4u), 2u) &&
            live_inputs != inputs(BufferDescriptor(8u, 4u), BufferDescriptor(32u, 0u), 2u) &&
            live_inputs == inputs(BufferDescriptor(8u, 4u), BufferDescriptor(32u, 4u), 3u),
        "the inputs of a search missed an empty buffer or depend on the table size");
  FitSnapshot(two, merged, seen, zero_stride);
  Check(zero_stride.buffers == snapshot.buffers, "a zero-stride buffer stayed bound");
  // Writes would reach a bound buffer, and scalar reads ignore the stride.
  for (const bool scalar : {false, true}) {
    auto kept = plan({.data_dwords = 1u});
    kept.info.buffers[0].written = !scalar;
    kept.info.buffers[0].scalar = scalar;
    const ResourceSnapshot bound_zero{.buffers = {BufferDescriptor(0u, 64u)}};
    Check(!ServesSpecialization(kept, {.buffers = {raw}}, {.buffers = {null_shape}}, &bound_zero) &&
              ServesSpecialization(kept, {.buffers = {raw}}, {.buffers = {null_shape}}, &snapshot),
          "a live buffer was taken for an empty one");
  }
}

void TestRuntimeStrideSharesModule() {
  using namespace Libs::Graphics;
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Shape = ResourceSpecialization::Buffer;
  ResourcePlan plan;
  plan.stage = ShaderType::Compute;
  plan.descriptor_sources.resize(1u);
  plan.info.buffers.push_back({.read = true, .written = true});
  const ResourceSnapshot snapshot{.buffers = {BufferDescriptor(4u, 64u)}};
  const auto merge = [&](Shape known, Shape wanted) {
    const ResourceSpecialization earlier{.buffers = {known}};
    const std::array list{&earlier};
    ResourceSpecialization result{.buffers = {wanted}};
    MergeSpecializations(plan, list, &snapshot, result);
    return result;
  };
  const Shape eight{.packed_stride = 8u}, four{.packed_stride = 4u};
  const auto merged = merge(eight, four);
  Check(merged.buffers[0].packed_stride == BufferResource::RuntimeStride, "two strides stayed baked");
  Check(merge(four, four).buffers[0] == four, "a single stride was not baked");
  for (const auto stride : {eight, four}) {
    ResourceSpecialization first{.buffers = {stride}};
    MergeSpecializations(plan, {}, &snapshot, first, true);
    Check(first.buffers[0].packed_stride == (stride == eight ? BufferResource::RuntimeStride : 4u),
          "only the stride of a stand-in is read at runtime from the start");
  }
  for (const uint32_t stride : {1u, 4u, 8u, 0x3fffu}) {
    Check(ServesSpecialization(plan, merged, {.buffers = {{.packed_stride = stride}}}, &snapshot),
          "a runtime stride did not serve a stride");
  }
  Check(!ServesSpecialization(plan, {.buffers = {eight}}, {.buffers = {four}}, &snapshot),
        "a baked stride served another");
  // Swizzled and thread-id addressing, another format, and records of an indexed table stay baked.
  const uint32_t swizzled = 4u | 1u << 14u, thread_id = 4u | 1u << 20u;
  for (const auto stride : {swizzled, thread_id}) {
    const Shape shape{.packed_stride = stride};
    Check(merge(eight, shape).buffers[0] == shape && merge(shape, four).buffers[0] == four &&
              !ServesSpecialization(plan, merged, {.buffers = {shape}}, &snapshot),
          "a stride with other addressing was read at runtime");
  }
  Shape formatted = four;
  formatted.descriptor_format = Prospero::BufferFormat::k32Float;
  Check(merge(eight, formatted).buffers[0] == formatted, "shapes of two formats were merged");
  plan.descriptor_sources[0].indirect_descriptor.emplace();
  Check(merge(eight, four).buffers[0] == four &&
            !ServesSpecialization(plan, merged, {.buffers = {four}}, &snapshot),
        "a table record's stride was read at runtime");
}

void TestTableCapacitySharesModule() {
  using namespace Libs::Graphics;
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  ResourcePlan plan;
  plan.stage = ShaderType::Compute;
  plan.info.buffers.resize(1u);
  plan.info.images.resize(1u);
  plan.info.samplers.resize(1u);
  // One flattened word, then each table: a count and one ordinal per key.
  const auto table = [](uint32_t entries, ResourceSnapshot &snapshot) {
    ResourceSpecialization result;
    snapshot = {.buffers = {DescriptorValue{.dword_count = 4u}}, .flattened_srt = {77u, entries}};
    result.buffers.push_back({.zero_stride_oob = true, .indirect_root = 0u, .indirect_mapping_offset = 1u});
    for (uint32_t i = 1; i <= entries; ++i) {
      snapshot.buffers.push_back(BufferDescriptor(4u, i));
      snapshot.flattened_srt.push_back(i);
      result.buffers.push_back({.packed_stride = 4u, .indirect_root = 0u});
    }
    for (const uint32_t word : {1u, 501u}) snapshot.flattened_srt.push_back(word);
    result.images.push_back({.indirect_root = 0u, .indirect_mapping_offset = entries + 2u});
    for (const uint32_t word : {1u, 601u}) snapshot.flattened_srt.push_back(word);
    result.samplers.push_back({.indirect_root = 0u, .indirect_mapping_offset = entries + 4u});
    return result;
  };
  ResourceSnapshot small_snapshot, large_snapshot;
  const auto small = table(2u, small_snapshot), large = table(5u, large_snapshot);
  Check(ServesSpecialization(plan, large, small, &small_snapshot) &&
            !ServesSpecialization(plan, small, large, &large_snapshot),
        "table capacity was compared the wrong way");
  auto snapshot = small_snapshot;
  FitSnapshot(plan, large, small, snapshot);
  auto buffers = small_snapshot.buffers;
  buffers.resize(large.buffers.size(), {.dword_count = 4u});
  Check(snapshot.buffers == buffers, "unused table entries are not null descriptors");
  // The keys stay where they are, and the shader is told where that is.
  Check(snapshot.flattened_srt == small_snapshot.flattened_srt &&
            snapshot.table_offsets == std::vector<uint32_t>{1u, 4u, 6u},
        "the shader looks for tables in the wrong place");

  auto other = large;
  other.buffers.back().packed_stride = 8u;
  Check(ServesSpecialization(plan, other, small, &small_snapshot), "an unused entry's shape mattered");
  other.buffers[1].packed_stride = 8u;
  Check(ServesSpecialization(plan, other, small, &small_snapshot), "the place of an entry mattered");
  for (uint32_t i = 2; i < 5u; ++i) other.buffers[i].packed_stride = 8u;
  Check(!ServesSpecialization(plan, other, small, &small_snapshot), "a used entry changed its shape");
  other = large;
  other.images[0].cube = true;
  Check(!ServesSpecialization(plan, other, small, &small_snapshot), "an image changed its shape");
  other = large;
  other.buffers[0].indirect_search_iterations = 3u;
  Check(!ServesSpecialization(plan, other, small, &small_snapshot), "the key search changed");
  other = large;
  other.images[0].indirect_mapping_offset = 3u;
  Check(ServesSpecialization(plan, other, small, &small_snapshot), "the place of the keys mattered");

  // Merging leaves room for the variants it was made from and the next larger ones.
  auto merged = small;
  const std::array known{&large};
  MergeSpecializations(plan, known, &small_snapshot, merged);
  ResourceSnapshot next_snapshot;
  const auto next = table(9u, next_snapshot);
  Check(merged.buffers.size() == 17u && ServesSpecialization(plan, merged, small, &small_snapshot) &&
            ServesSpecialization(plan, merged, large, &large_snapshot) &&
            ServesSpecialization(plan, merged, next, &next_snapshot),
        "a merged table does not serve its growth");
  FitSnapshot(plan, merged, next, next_snapshot);
  const auto &flat = next_snapshot.flattened_srt;
  Check(next_snapshot.table_offsets.size() == 3u, "a table has no place");
  const auto image = next_snapshot.table_offsets[1], sampler = next_snapshot.table_offsets[2];
  Check(next_snapshot.buffers.size() == 17u && next_snapshot.table_offsets[0] == 1u && flat[1] == 9u && flat[10] == 9u &&
            flat[image] == 1u && flat[image + 1u] == 501u && flat[sampler] == 1u && flat[sampler + 1u] == 601u,
        "a grown table lost its keys");
}

void TestSearchedImageTablesShareModule() {
  using namespace Libs::Graphics;
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Image = ResourceSpecialization::Image;
  ResourcePlan plan;
  plan.stage = ShaderType::Compute;
  plan.info.images.resize(2u);
  // Two tables of sorted {key, ordinal} pairs after one flattened word; zero entries need none.
  const auto tables = [](uint32_t first, uint32_t second, ResourceSnapshot &snapshot) {
    ResourceSpecialization result{.images = {Image{}, Image{}}};
    snapshot = {.images = {DescriptorValue{.dword_count = 8u}, DescriptorValue{.dword_count = 8u}},
                .flattened_srt = {77u}};
    for (const auto [root, count] : {std::pair{0u, first}, std::pair{1u, second}}) {
      if (count == 0u) continue;
      result.images[root].indirect_root = root;
      result.images[root].indirect_mapping_offset = static_cast<uint32_t>(snapshot.flattened_srt.size());
      result.images[root].indirect_search_iterations = std::bit_width(count);
      snapshot.flattened_srt.push_back(count);
      for (uint32_t i = 0; i < count; ++i) {
        snapshot.flattened_srt.push_back(root * 1000u + i * 4u);
        snapshot.flattened_srt.push_back(i);
        if (i == 0u) continue;
        result.images.push_back({.indirect_root = root});
        snapshot.images.push_back({.dwords = {root * 1000u + i}, .dword_count = 8u});
      }
    }
    return result;
  };
  ResourceSnapshot small_snapshot, large_snapshot, direct_snapshot;
  const auto small = tables(2u, 3u, small_snapshot), large = tables(6u, 2u, large_snapshot);
  const auto direct = tables(0u, 3u, direct_snapshot);
  auto merged = small;
  const std::array known{&large};
  MergeSpecializations(plan, known, &small_snapshot, merged);
  for (auto [wanted, snapshot] : {std::pair{&small, &small_snapshot}, std::pair{&large, &large_snapshot},
                                  std::pair{&direct, &direct_snapshot}}) {
    Check(ServesSpecialization(plan, merged, *wanted, snapshot), "an image table needed its own module");
    const auto before = *snapshot;
    FitSnapshot(plan, merged, *wanted, *snapshot);
    Check(snapshot->images.size() == merged.images.size(), "image tables have the wrong size");
    // Search as the shader does, with the merged module's steps.
    for (uint32_t root = 0; root < 2u; ++root) {
      const auto &flat = snapshot->flattened_srt;
      const auto base = snapshot->table_offsets.at(root);
      const auto old = wanted->images[root].indirect_root == root
                           ? before.flattened_srt[wanted->images[root].indirect_mapping_offset] : 0u;
      Check(flat[base] == old, "a table lost its count");
      for (uint32_t key = root * 1000u; key < root * 1000u + 32u; ++key) {
        uint32_t low = 0u, high = flat[base];
        for (uint32_t step = 0; step < merged.images[root].indirect_search_iterations; ++step) {
          const bool active = low < high;
          const auto mid = (low + high) / 2u;
          const bool less = flat[base + 1u + (active ? mid : 0u) * 2u] < key;
          if (active && less) low = mid + 1u;
          if (active && !less) high = mid;
        }
        const bool match = low < flat[base] && flat[base + 1u + low * 2u] == key;
        const bool listed = key % 4u == 0u && (key - root * 1000u) / 4u < old;
        Check(match == listed && (!match || flat[base + 2u + low * 2u] == (key - root * 1000u) / 4u),
              "a key found the wrong entry");
      }
    }
  }
  // Heap and direct images stay apart, and so do images of another kind.
  auto other = merged;
  other.images[0].heap = true;
  Check(!ServesSpecialization(plan, other, direct, &direct_snapshot), "a heap served a direct image");
  other = merged;
  other.images[0].numeric_class = Prospero::TextureNumericClass::Uint;
  Check(!ServesSpecialization(plan, other, direct, &direct_snapshot), "a direct image changed its class");
}

// Entries of two kinds in changing order: the module needs enough of each, and every key still
// leads to the descriptor it had.
void TestMixedTablesShareModule() {
  using namespace Libs::Graphics;
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Class = Prospero::TextureNumericClass;
  for (const uint32_t steps : {0u, 5u}) {
    ResourcePlan plan;
    plan.stage = ShaderType::Pixel;
    plan.info.images.resize(2u);
    const auto variant = [&](std::array<std::string_view, 2> kinds, ResourceSnapshot &snapshot) {
      ResourceSpecialization result;
      snapshot = {.flattened_srt = {77u}};
      result.images.resize(2u, {.numeric_class = Class::Float});
      snapshot.images.resize(2u, {.dword_count = 8u});
      for (uint32_t root = 0; root < 2u; ++root) {
        auto &table = result.images[root];
        table.indirect_root = root;
        table.indirect_mapping_offset = static_cast<uint32_t>(snapshot.flattened_srt.size());
        table.indirect_search_iterations = steps;
        // Every entry has two keys, and one key at the end leads to the null root.
        const auto entries = static_cast<uint32_t>(kinds[root].size());
        snapshot.flattened_srt.push_back(entries * 2u + 1u);
        for (uint32_t key = 0; key <= entries * 2u; ++key) {
          if (steps != 0u) snapshot.flattened_srt.push_back(key * 4u);
          snapshot.flattened_srt.push_back(key == entries * 2u ? 0u : key % entries + 1u);
        }
        for (uint32_t i = 0; i < entries; ++i) {
          result.images.push_back({.numeric_class = kinds[root][i] == 'U' ? Class::Uint : Class::Float,
                                   .indirect_root = root});
          snapshot.images.push_back({.dwords = {root * 1000u + i + 1u}, .dword_count = 8u});
        }
      }
      return result;
    };
    // The kind and descriptor of each key, read as the shader does.
    const auto read = [&](const ResourceSpecialization &module, const ResourceSnapshot &snapshot) {
      std::vector<std::array<uint32_t, 2>> result;
      for (uint32_t root = 0; root < 2u; ++root) {
        std::vector<uint32_t> table{root};
        for (uint32_t i = 2; i < module.images.size(); ++i)
          if (module.images[i].indirect_root == root) table.push_back(i);
        const auto offset = snapshot.table_offsets.empty() ? module.images[root].indirect_mapping_offset
                                                           : snapshot.table_offsets.at(root);
        for (uint32_t key = 0; key < snapshot.flattened_srt[offset]; ++key) {
          const auto image = table.at(snapshot.flattened_srt[offset + (key + 1u) * (steps == 0u ? 1u : 2u)]);
          result.push_back({static_cast<uint32_t>(module.images[image].numeric_class),
                            snapshot.images.at(image).dwords[0]});
        }
      }
      return result;
    };
    std::array<ResourceSnapshot, 4> snapshots;
    const std::array variants{variant({"FFUF", "F"}, snapshots[0]), variant({"UFF", "UFFFFFFFFFFFFFFFFFFF"}, snapshots[1]),
                              variant({"FFFFF", "UU"}, snapshots[2]), variant({"UUUFF", "FUF"}, snapshots[3])};
    Check(!ServesSpecialization(plan, variants[2], variants[0], &snapshots[0]), "a table without integer images served one");
    auto merged = variants[0];
    const std::array known{&variants[1], &variants[2]};
    MergeSpecializations(plan, known, &snapshots[0], merged);
    // 16 of each kind, and 32 for the 19 float images of the second table.
    Check(merged.images.size() == 2u + 32u + 48u, "the merged tables have the wrong size");
    for (size_t i = 0; i < variants.size(); ++i) {
      Check(ServesSpecialization(plan, merged, variants[i], &snapshots[i]), "a mixed table needed its own module");
      const auto wanted = read(variants[i], snapshots[i]);
      FitSnapshot(plan, merged, variants[i], snapshots[i]);
      Check(snapshots[i].images.size() == merged.images.size() && read(merged, snapshots[i]) == wanted,
            "a key of a mixed table found another image");
    }
    // With room for what other tables hold, a table may take over the kinds and size of its neighbor.
    for (auto &image : plan.info.images) image.resource_class = ImageResourceClass::Sampled;
    ResourceSnapshot few_snapshot, many_snapshot, next, larger;
    const auto few = variant({"FF", "F"}, few_snapshot);
    const auto many = variant({"UFFFFFFFFFFFFFFFFFFF", "FFFFFFFFFFFFFFFFFFFF"}, many_snapshot);
    const auto swapped = variant({"FFFFFFFFFFFFFFFFFFFF", "UUUFFFFFFFFFFFFFFFFF"}, next);
    const auto grown = variant({"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF", "F"}, larger);
    auto roomy = many;
    const std::array one{&few};
    MergeSpecializations(plan, one, &many_snapshot, roomy, true);
    // For both tables, 16 integer images and 32 float ones.
    Check(roomy.images.size() == 2u + 2u * 48u && ServesSpecialization(plan, roomy, few, &few_snapshot) &&
              ServesSpecialization(plan, roomy, many, &many_snapshot) &&
              ServesSpecialization(plan, roomy, swapped, &next) && !ServesSpecialization(plan, roomy, grown, &larger),
          "tables that are read alike did not get the same room");
    const auto wanted = read(swapped, next);
    FitSnapshot(plan, roomy, swapped, next);
    Check(read(roomy, next) == wanted, "a key of a table with shared kinds found another image");
    // Nor do tables take over what they could not hold themselves: texels that are unpacked in
    // another way, or other coordinates.
    for (const bool converted : {false, true}) {
      auto mixed = many;
      for (auto &image : mixed.images) {
        if (image.indirect_root != 1u) continue;
        if (converted) image.conversion_format = Prospero::BufferFormat::k5_6_5UNorm;
        else image.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim3D;
      }
      MergeSpecializations(plan, one, &many_snapshot, mixed, true);
      Check(mixed.images.size() == 2u + 16u + 32u + 32u, "a table got a kind that does not fit it");
    }
    // Tables that the program reads in other ways keep to their own kinds.
    plan.info.images[1].depth_compare = true;
    auto apart = many;
    MergeSpecializations(plan, one, &many_snapshot, apart, true);
    Check(apart.images.size() == 2u + 16u + 32u + 32u, "tables that are read differently shared kinds");
  }
}

// Which textures and samplers of a material differ changes with the materials in view, and with it
// what is a table. One module serves every mix, and every key still leads to what it had.
void TestMaterialTablesShareModule() {
  using namespace Libs::Graphics;
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  ResourcePlan plan;
  plan.stage = ShaderType::Compute;
  plan.descriptor_sources.resize(3u);
  plan.selector_groups = {0u, 0u, 0u};
  for (uint32_t i = 0; i < 2u; ++i) {
    ImageResource image;
    image.resource_class = ImageResourceClass::Sampled;
    image.source = i;
    plan.info.images.push_back(image);
  }
  plan.info.samplers.resize(1u);
  plan.info.samplers[0].source = 2u;
  // The entries of the two images and the sampler for this many keys; one entry needs no table.
  const auto variant = [](uint32_t keys, std::array<uint32_t, 3> entries, ResourceSnapshot &snapshot) {
    snapshot = {.flattened_srt = {77u}};
    ResourceSpecialization result;
    result.images.resize(2u, {.numeric_class = Prospero::TextureNumericClass::Float});
    result.samplers.resize(1u);
    const auto fill = [&](uint32_t id, uint32_t root, uint32_t dwords, auto &resources, auto &descriptors) {
      descriptors.push_back({.dwords = {id * 1000u}, .dword_count = dwords});
      if (entries[id] == 1u) return;
      resources[root].indirect_root = root;
      resources[root].indirect_mapping_offset = static_cast<uint32_t>(snapshot.flattened_srt.size());
      resources[root].indirect_search_iterations = std::bit_width(keys);
      snapshot.flattened_srt.push_back(keys);
      for (uint32_t key = 0; key < keys; ++key) {
        snapshot.flattened_srt.push_back(key * 3u);
        snapshot.flattened_srt.push_back(key % entries[id]);
      }
    };
    const auto children = [&](uint32_t id, uint32_t root, uint32_t dwords, auto &resources, auto &descriptors) {
      for (uint32_t i = 1; i < entries[id]; ++i) {
        auto child = resources[root];
        child.indirect_mapping_offset = child.indirect_search_iterations = 0u;
        resources.push_back(child);
        descriptors.push_back({.dwords = {id * 1000u + i}, .dword_count = dwords});
      }
    };
    fill(0u, 0u, 8u, result.images, snapshot.images);
    fill(1u, 1u, 8u, result.images, snapshot.images);
    fill(2u, 0u, 4u, result.samplers, snapshot.samplers);
    children(0u, 0u, 8u, result.images, snapshot.images);
    children(1u, 1u, 8u, result.images, snapshot.images);
    children(2u, 0u, 4u, result.samplers, snapshot.samplers);
    return result;
  };
  // What each key selects, searched as the shader does.
  const auto read = [](const ResourceSpecialization &module, const ResourceSnapshot &snapshot, uint32_t keys) {
    std::vector<uint32_t> result;
    const auto select = [&](const auto &resources, const auto &descriptors, uint32_t root, uint32_t place) {
      Check(resources.size() == descriptors.size(), "a descriptor is missing");
      std::vector<uint32_t> table{root};
      for (uint32_t i = 0; i < resources.size(); ++i)
        if (i != root && resources[i].indirect_root == root) table.push_back(i);
      const auto &flat = snapshot.flattened_srt;
      const auto base = snapshot.table_offsets.empty() ? resources[root].indirect_mapping_offset
                                                       : snapshot.table_offsets.at(place);
      for (uint32_t key = 0; key < keys; ++key) {
        uint32_t ordinal = 0u, low = 0u, high = resources[root].indirect_root == root ? flat.at(base) : 0u;
        for (uint32_t step = 0; step < resources[root].indirect_search_iterations && low < high; ++step) {
          const auto mid = (low + high) / 2u;
          if (flat.at(base + 1u + mid * 2u) < key * 3u) low = mid + 1u;
          else high = mid;
        }
        if (resources[root].indirect_root == root && low < flat.at(base) && flat.at(base + 1u + low * 2u) == key * 3u)
          ordinal = flat.at(base + 2u + low * 2u);
        result.push_back(descriptors.at(table.at(ordinal)).dwords[0]);
      }
    };
    select(module.images, snapshot.images, 0u, 0u);
    select(module.images, snapshot.images, 1u, 1u);
    select(module.samplers, snapshot.samplers, 0u, 2u);
    return result;
  };
  constexpr std::array<uint32_t, 5> keys{3u, 20u, 90u, 60u, 5u};
  constexpr std::array<std::array<uint32_t, 3>, 5> entries{{{3, 1, 1}, {4, 1, 1}, {9, 12, 3}, {1, 7, 2}, {1, 1, 1}}};
  std::array<ResourceSnapshot, 5> snapshots;
  std::array<ResourceSpecialization, 5> variants;
  for (size_t i = 0; i < variants.size(); ++i) variants[i] = variant(keys[i], entries[i], snapshots[i]);
  auto merged = variants[0];
  const std::array known{&variants[1]};
  MergeSpecializations(plan, known, &snapshots[0], merged, true);
  Check(merged.images.size() == 2u + 2u * 16u && merged.samplers.size() == 5u,
        "an image or sampler that a material selects did not become a table");
  for (size_t i = 0; i < variants.size(); ++i) {
    Check(ServesSpecialization(plan, merged, variants[i], &snapshots[i]), "a mix of tables needed its own module");
    const auto wanted = read(variants[i], snapshots[i], keys[i]);
    FitSnapshot(plan, merged, variants[i], snapshots[i]);
    Check(read(merged, snapshots[i], keys[i]) == wanted, "a material got the texture or sampler of another");
    Check(std::ranges::none_of(snapshots[i].samplers, [](const auto &sampler) { return sampler.dwords[0] < 2000u; }),
          "a spare sampler is not a copy of its root");
  }
  // Merging again, as every start does with the listed variants, changes nothing.
  auto again = variants[4];
  const std::array all{&variants[2], &merged, &variants[0]};
  MergeSpecializations(plan, all, nullptr, again, true);
  Check(ServesSpecialization(plan, merged, again, nullptr), "the merged module changes with every start");
  // Without a common selector they stay as they are, and so they do for other games.
  auto apart = variants[0];
  MergeSpecializations(plan, known, &snapshots[0], apart);
  Check(apart.samplers.size() == 1u && apart.images.size() == 2u + 16u, "another game got material tables");
}

// A vertex program that samples a 3D texture in one draw and a 2D one in another binds both, and a
// word says which one to read.
void TestEitherDimensionSharesModule() {
  using namespace Libs::Graphics;
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension;
  ResourcePlan plan;
  plan.stage = ShaderType::Vertex;
  plan.descriptor_sources.resize(2u);
  plan.srt_reads.resize(1u);
  for (const auto dimension : {ImageDimension::Dim3D, ImageDimension::Dim2D}) {
    ImageResource image;
    image.resource_class = ImageResourceClass::Sampled;
    image.dimension = dimension;
    image.source = static_cast<uint32_t>(plan.info.images.size());
    plan.info.images.push_back(image);
  }
  MemoryInfo sample;
  sample.kind = ResourceKind::Image;
  plan.memory_info.push_back(sample);
  const auto variant = [](ImageDimension dimension, uint32_t word, ResourceSnapshot &snapshot) {
    snapshot = {.images = {{.dwords = {word}, .dword_count = 8u}, {.dwords = {9u}, .dword_count = 8u}},
                .flattened_srt = {77u}};
    ResourceSpecialization result{.images = {{}, {}}};
    result.images[0].dimension = dimension;
    result.images[1].dimension = ImageDimension::Dim2D;
    for (auto &image : result.images) image.numeric_class = Prospero::TextureNumericClass::Float;
    return result;
  };
  ResourceSnapshot flat_snapshot, volume_snapshot;
  const auto flat = variant(ImageDimension::Dim2D, 5u, flat_snapshot),
             volume = variant(ImageDimension::Dim3D, 6u, volume_snapshot);
  Check(!ServesSpecialization(plan, flat, volume, &volume_snapshot) &&
            !ServesSpecialization(plan, volume, flat, &flat_snapshot),
        "a module of one dimension served the other");
  const auto merge = [&](const ResourceSpecialization &wanted, const ResourceSnapshot &snapshot,
                         std::vector<const ResourceSpecialization *> known, bool stand_ins) {
    auto merged = wanted;
    MergeSpecializations(plan, known, &snapshot, merged, stand_ins);
    return merged;
  };
  const auto merged = merge(volume, volume_snapshot, {&flat}, false);
  Check(merged.images.size() == 3u && merged.images[1] == flat.images[1] &&
            merge(flat, flat_snapshot, {&volume}, false) == merged &&
            merge(flat, flat_snapshot, {}, true) == merged && merge(volume, volume_snapshot, {}, true) == merged &&
            merge(volume, volume_snapshot, {&volume, &merged}, false) == merged,
        "the module for both dimensions depends on what led to it");
  Check(merge(volume, volume_snapshot, {}, false) == volume && merge(volume, volume_snapshot, {&volume}, false) == volume,
        "an image was bound twice without need");
  for (const bool is_volume : {false, true}) {
    auto snapshot = is_volume ? volume_snapshot : flat_snapshot;
    const auto &wanted = is_volume ? volume : flat;
    Check(ServesSpecialization(plan, merged, wanted, &snapshot), "a dimension needed its own module");
    FitSnapshot(plan, merged, wanted, snapshot);
    Check(snapshot.table_offsets.size() == 1u, "the word that says which dimension to read has no place");
    const auto offset = snapshot.table_offsets[0];
    const DescriptorValue null{.dword_count = 8u};
    Check(offset == 1u && snapshot.flattened_srt[0] == 77u && snapshot.flattened_srt[offset] == (is_volume ? 1u : 0u) &&
              snapshot.images.size() == 3u && snapshot.images[1].dwords[0] == 9u &&
              snapshot.images[is_volume ? 2u : 0u].dwords[0] == (is_volume ? 6u : 5u) &&
              snapshot.images[is_volume ? 0u : 2u] == null,
          "the shader reads the wrong dimension or the other one stayed bound");
  }
  // Another class, a cube, or an operand behind the coordinates keep their own modules.
  auto other = volume;
  other.images[0].numeric_class = Prospero::TextureNumericClass::Uint;
  Check(!ServesSpecialization(plan, merged, other, &volume_snapshot) &&
            merge(other, volume_snapshot, {&flat}, false).images[0] == other.images[0],
        "images that differ in more than the dimension shared a module");
  plan.memory_info[0].image_has_mip = true;
  Check(merge(volume, volume_snapshot, {&flat}, true) == volume, "a mip operand would move with the dimension");
  plan.memory_info[0].image_has_mip = false;
  plan.stage = ShaderType::Compute;
  Check(merge(volume, volume_snapshot, {&flat}, true) == volume, "a compute program selects at every access");
}

// Renumbering a table must leave the words of a resident heap beside it alone.
void TestHeapBesideMixedTable() {
  using namespace Libs::Graphics;
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Class = Prospero::TextureNumericClass;
  ResourcePlan plan;
  plan.stage = ShaderType::Pixel;
  plan.info.images.resize(2u);
  const auto variant = [](std::string_view kinds, ResourceSnapshot &snapshot) {
    ResourceSpecialization result;
    // One word of the shader, then the heap's slot count and slot address, then the table's keys.
    snapshot = {.flattened_srt = {77u, 40000u, 0x20000000u, 0x7fu}};
    result.images.resize(2u, {.numeric_class = Class::Float});
    snapshot.images.resize(2u, {.dword_count = 8u});
    result.images[0].indirect_root = 0u;
    result.images[0].indirect_mapping_offset = 1u;
    result.images[0].heap = true;
    result.images[1].indirect_root = 1u;
    result.images[1].indirect_mapping_offset = 4u;
    for (const auto kind : {Class::Float, Class::Uint}) {
      auto child = result.images[0];
      child.numeric_class = kind;
      result.images.push_back(child);
      snapshot.images.push_back({.dword_count = 8u});
    }
    snapshot.flattened_srt.push_back(static_cast<uint32_t>(kinds.size()));
    for (uint32_t i = 0; i < kinds.size(); ++i) {
      snapshot.flattened_srt.push_back(i + 1u);
      result.images.push_back({.numeric_class = kinds[i] == 'U' ? Class::Uint : Class::Float, .indirect_root = 1u});
      snapshot.images.push_back({.dwords = {i + 1u}, .dword_count = 8u});
    }
    return result;
  };
  std::array<ResourceSnapshot, 2> snapshots;
  const auto first = variant("FU", snapshots[0]), second = variant("UFF", snapshots[1]);
  auto merged = second;
  const std::array known{&first};
  MergeSpecializations(plan, known, &snapshots[1], merged);
  Check(ServesSpecialization(plan, merged, second, &snapshots[1]), "a table beside a heap needed its own module");
  FitSnapshot(plan, merged, second, snapshots[1]);
  const auto &flat = snapshots[1].flattened_srt;
  const auto heap = snapshots[1].table_offsets.at(0), table = snapshots[1].table_offsets.at(1);
  Check(flat[heap] == 40000u && flat[heap + 1u] == 0x20000000u && flat[heap + 2u] == 0x7fu, "a heap's slot words changed");
  std::vector<uint32_t> children;
  for (uint32_t i = 2; i < merged.images.size(); ++i)
    if (merged.images[i].indirect_root == 1u) children.push_back(i);
  for (uint32_t key = 0; key < 3u; ++key) {
    const auto image = children.at(flat[table + 1u + key] - 1u);
    Check(snapshots[1].images[image].dwords[0] == key + 1u &&
              merged.images[image].numeric_class == (key == 0u ? Class::Uint : Class::Float),
          "a key beside a heap found another image");
  }
}

// A table of thousands of descriptors, most of them there several times: each entry selects the first
// one equal to it, and only different ones become resources.
void TestLargeTableSharesEqualDescriptors() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  constexpr uint32_t entries = 3000, different = 1100;
  constexpr uint64_t table = 0x100000, pointer = 0x1000;
  struct Memory {
    std::vector<uint32_t> words = std::vector<uint32_t>(entries * 8u);
    std::array<uint32_t, 4> buffer{static_cast<uint32_t>(table), 32u << 16u, entries, 0x31016facu};
    static bool Read(void *self, uint64_t address, std::span<uint32_t> values) {
      auto &memory = *static_cast<Memory *>(self);
      const bool in_table = address >= table;
      const auto from = in_table ? std::span<const uint32_t>(memory.words) : std::span<const uint32_t>(memory.buffer);
      const auto first = (address - (in_table ? table : pointer)) / 4u;
      if (first > from.size() || values.size() > from.size() - first) return false;
      std::ranges::copy(from.subspan(first, values.size()), values.begin());
      return true;
    }
  } memory;
  // Entry 5 is null; it takes no resource.
  const auto value = [](uint32_t entry) { return entry * 7u % different; };
  for (uint32_t entry = 0; entry < entries; ++entry) {
    if (entry != 5u)
      std::ranges::copy(ImageTableEntry(0x100u + value(entry)), memory.words.begin() + entry * 8u);
  }
  const auto plan = Extract(ImageTableProgram());
  FakeGuestMemory fake(Memory::Read, &memory);
  const std::array user_data{static_cast<uint32_t>(pointer), 0u};
  const SrtRuntime runtime{.user_data = user_data, .userdata = &memory,
                           .read_specialization_memory = Memory::Read, .page_watchers = SrtServeAll,
                           .serve_load = FakeGuestMemory::Serve};
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization), "a large image table was refused");
  Check(snapshot.images.size() == different + 1u && specialization.images.size() == snapshot.images.size(),
        "equal descriptors of a large table took more than one resource");
  std::vector<uint32_t> ordinals(different, 0u);
  uint32_t next = 1;
  const auto mapping = specialization.images[0].indirect_mapping_offset;
  for (uint32_t entry = 0; entry < entries; ++entry) {
    const auto ordinal = snapshot.flattened_srt[mapping + 1u + entry * 8u];
    if (entry == 5u) {
      Check(ordinal == 0u, "a null entry of a large table selected a resource");
      continue;
    }
    auto &expected = ordinals[value(entry)];
    if (expected == 0u) expected = next++;
    Check(ordinal == expected && snapshot.images[ordinal].dwords == ImageTableEntry(0x100u + value(entry)),
          "an entry of a large table selected another resource than before");
  }
}

void TestShaderCacheRecords() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  // Equivalent selector domains share one key group, which a load rebuilds.
  Program selectors;
  AddValueBlock(selectors);
  for (const uint32_t stride : {4u, 8u, 4u}) {
    DescriptorSource source;
    source.indirect_descriptor = DescriptorSource::IndirectDescriptor{
        .selector = DescriptorSource::IndirectDescriptor::SelectorRead{.stride = stride}};
    selectors.descriptor_sources.push_back(source);
  }
  selectors.descriptor_sources.emplace_back();
  const auto plan = Extract(selectors);
  Check(plan.selector_groups == std::vector<uint32_t>{0u, 1u, 0u, UINT32_MAX} &&
            plan.selector_keys.size() == 2u,
        "loaded plan lost its selector key groups");

  const std::array values{Value(), Value(ScalarReg(3)), Value(VectorReg(5)), Value(true),
                          Value(uint8_t{7}), Value(uint16_t{9}), Value(11u), Value(uint64_t{1} << 40u),
                          Value::F16(0x3c00u), Value::F32(-2.5f)};
  Writer writer;
  Io(writer, values);
  Reader reader{writer.bytes};
  std::array<Value, values.size()> loaded;
  Io(reader, loaded);
  Check(reader.ok && reader.bytes.empty() && loaded == values,
        "immediate values changed through the shader cache");
  // Damaged records: a missing instruction, a type that is no value type, an oversized count and
  // an unknown opcode.
  for (const uint8_t type : {1u, 3u}) {
    const std::array<uint8_t, 12> bytes{type};
    Reader damaged{bytes};
    Value value;
    Io(damaged, value);
    Check(!damaged.ok, "damaged value was accepted");
  }
  ResourcePlan oversized, unknown;
  Check(!LoadResourcePlan(std::array<uint8_t, 4>{0xffu, 0xffu, 0xffu, 0xffu}, oversized) &&
            !LoadResourcePlan(std::array<uint8_t, 14>{1u, 0u, 0u, 0u, 0xffu, 0xffu}, unknown),
        "damaged resource plan was accepted");
}

} // namespace

namespace Common::Thread {
bool SetCurrentPriorityHighest() { return true; }
} // namespace Common::Thread

namespace Common {

void DbgExitHandler(const char *, int, std::string_view) { std::abort(); }

void DbgExitIfHandler(const char *, const char *, int) { std::abort(); }

} // namespace Common

namespace Libs::LibKernel::Memory {

bool ProtectGuestHostMemory(uint64_t vaddr, uint64_t size, Common::VirtualMemory::Mode mode) {
  using Mode = Common::VirtualMemory::Mode;
#if defined(_WIN32)
  DWORD old = 0;
  return VirtualProtect(reinterpret_cast<void *>(vaddr), size,
                        mode == Mode::NoAccess ? PAGE_NOACCESS
                        : mode == Mode::Read   ? PAGE_READONLY
                                               : PAGE_READWRITE,
                        &old) != 0;
#else
  return mprotect(reinterpret_cast<void *>(vaddr), size,
                  mode == Mode::NoAccess ? PROT_NONE
                  : mode == Mode::Read   ? PROT_READ
                                         : PROT_READ | PROT_WRITE) == 0;
#endif
}

} // namespace Libs::LibKernel::Memory

// A flood of one fault must hide neither another fault of the same slots nor a repeat of itself.
void TestBadDescriptorReports() {
  using Libs::Graphics::ShaderRecompiler::IR::FirstBadDescriptor;
  uint32_t reported = 0;
  for (uint64_t slot = 0; slot < 1000; ++slot) reported += FirstBadDescriptor(1, slot, "flood", 1) ? 1u : 0u;
  Check(reported > 1u && reported < 100u, "the reports of one reason are not limited");
  Check(!FirstBadDescriptor(1, 0, "flood", 1) && FirstBadDescriptor(1, 0, "flood", 2) &&
            FirstBadDescriptor(1, 0, "other", 1) && !FirstBadDescriptor(1, 0, "other", 1) &&
            FirstBadDescriptor(2, 0, "other", 1) && FirstBadDescriptor(1, 1, "other", 1),
        "a new fault was hidden, or a known one was reported again");
}

int main() {
  TestBadDescriptorReports();
  TestWalkerLoadsBypassSpecializationReader();
  TestNativeNestedSrtRefresh();
  TestIntegerRuntimeValueFollowsSrtReads();
  TestSrtAliasesShareReads();
  TestUniformVectorDescriptorRead();
  TestExactReciprocalDescriptorArithmetic();
  TestUnbasedFlatCacheHitMaterializes();
  for (const bool memory_condition : {false, true})
    TestWrittenDescriptorPredicateReads(memory_condition);
  TestFailedMaterializationRejectsStage();
  TestSharedControlPredicates();
  TestNestedExecPredicatesReuseReads();
  TestFiniteImageRefreshReusesScalarReads();
  for (const bool independent_mask : {false, true})
    TestEmptyTraversalSkipsUnmappedDescriptor(independent_mask);
  TestEmptyTraversalSkipsUnmappedDescriptor(false, true);
  for (const bool host_bound : {false, true}) TestGpuWrittenLaneCount(host_bound);
  TestWalkerAsksBeforeLoading();
  TestCyclicControlPredicatesRemainUnknown();
  TestBackEdgeReachesPhiPredecessor();
  TestEmptyScalarBufferSpecialization();
  TestMixedSamplerVariantsShareRuntimeDescriptor();
  TestIndirectStorageSwizzles();
  TestStorageFillSwizzle();
  TestSignedStorageSpecialization();
  for (const bool atomic64 : {false, true}) TestUnreachedImageIgnoresSharedDescriptor(atomic64);
  for (const bool mixed : {false, true}) TestIndirectImageSamplerClasses(mixed);
  TestSpecializationHash();
  TestEmptyBufferSharesModule();
  TestRuntimeStrideSharesModule();
  TestTableCapacitySharesModule();
  TestSearchedImageTablesShareModule();
  TestMixedTablesShareModule();
  TestMaterialTablesShareModule();
  TestHeapBesideMixedTable();
  TestEitherDimensionSharesModule();
  TestLargeTableSharesEqualDescriptors();
  TestShaderCacheRecords();
  std::puts("ResourceMaterializationTests: all cases passed");
  return 0;
}

// Keep this focused standalone target self-contained by amalgamating its small
// typed-IR implementation set.
#include "graphics/shader/recompiler/ir/Block.cpp"
#include "graphics/shader/recompiler/ir/Program.cpp"
#include "graphics/shader/recompiler/ir/Type.cpp"
#include "graphics/shader/recompiler/ir/Value.cpp"
#include "graphics/shader/recompiler/ir/opcodes/ValueOpcodes.cpp"
