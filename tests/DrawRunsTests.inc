// Where a draw's buffers lie. The range [base, base + size) is mapped and ends the memory there.
void CheckBufferRanges(const char *name, const GraphicContext &graphics, uint64_t base, uint64_t size) {
  using namespace ShaderRecompiler::IR;
  constexpr u32 all = UINT32_MAX;
  struct Case {
    uint64_t address;
    u32 stride, records;
    bool written;
  };
  // Finite, null, open until the memory ends, and open until a table that the other stage read.
  // Then what a slot the game did not fill may hold: a finite range at an address no guest memory can
  // have, and an open and an oversized one where nothing is mapped. Those bind nothing.
  const std::array<Case, 7> cases{{{base + 0x100, 16, 8, true}, {0, 16, 8, false},
                                   {base + size - 0x1000, 0, all, false}, {base + 0x2000, 0, all, true},
                                   {0x0000012345678900ull, 0, 100, true},
                                   {base + size + 0x1000, 0, all, false},
                                   {base + size + 0x1000, 0x100, 0x800000, false}}};
  ShaderModule module, other;
  ResourceSnapshot resources, other_resources;
  module.info.bindings.descriptor_counts[static_cast<size_t>(DescriptorBindingKind::Buffers)] = cases.size();
  for (u32 i = 0; i < cases.size(); ++i) {
    const auto &value = cases[i];
    BufferResource resource;
    resource.descriptor_index = static_cast<u32>(cases.size()) - 1u - i;
    resource.written = value.written;
    module.info.info.buffers.push_back(resource);
    resources.buffers.push_back({.dwords = {static_cast<u32>(value.address),
                                            static_cast<u32>(value.address >> 32u) | value.stride << 16u,
                                            value.records, 0},
                                 .dword_count = 4});
  }
  other_resources.specialization_reads = {{base + 0x3000, 16}, {base + 0x1000, 16}};
  const ShaderStageRuntime stage{.module = &module, .resources = &resources};
  const ShaderStageRuntime reader{.module = &other, .resources = &other_resources};
  const std::array<const ShaderStageRuntime *, 2> stages{&stage, &reader};
  std::vector<ShaderBufferRange> ranges{{1, 1}};
  DescribeBuffers(graphics, stages, stage, ranges);
  Require(name, "buffer ranges",
          ranges == std::vector<ShaderBufferRange>{{}, {}, {}, {base + 0x2000, 0x1000},
                                                   {base + size - 0x1000, 0x1000}, {}, {base + 0x100, 0x80}},
          "a buffer range is wrong");
  // Vertices of 52 bytes whose attribute of 8 bytes begins at byte 44: the array of the attribute ends 44
  // bytes past them, but the shader reaches only to their end.
  {
    constexpr uint64_t appends = 0xd930a34f06ae16cfull;
    const ShaderBufferResource vertices{{static_cast<u32>(base) + 44u, 52u << 16u, 100u,
                                         static_cast<u32>(Prospero::BufferFormat::k16_16_16_16Float) << 12u}};
    BufferResource attribute;
    attribute.written = attribute.formatted = true;
    attribute.max_byte_extent = 16;
    auto position = attribute;
    position.formatted = false;
    position.max_byte_extent = 12;
    auto counter = attribute;
    counter.atomic = true;
    Require(name, "stored end",
            StoredEnd(appends, attribute, vertices, 5200) == 5156u && StoredEnd(appends, position, vertices, 5200) == 5160u &&
                StoredEnd(appends, counter, vertices, 5200) == 0u && StoredEnd(appends, attribute, vertices, 5148) == 0u &&
                StoredEnd(appends + 1u, attribute, vertices, 5200) == 0u,
            "the bytes a shader leaves alone at the end of a buffer are wrong");
  }
  DescribeBuffers(graphics, stages, reader, ranges);
  Require(name, "no buffers", ranges.empty(), "a stage without buffers got ranges");

  // Out of order, two that touch, one without records and one past the end of the memory.
  ShaderVertexInputInfo input;
  const std::array<Case, 4> buffers{{{base + size - 0x100, 16, 0x100, false}, {base + 0x1100, 4, 0x40, false},
                                     {base, 16, 0, false}, {base + 0x1000, 16, 0x10, false}}};
  input.buffers_num = static_cast<int>(buffers.size());
  for (size_t i = 0; i < buffers.size(); ++i) {
    input.buffers[i].addr = buffers[i].address;
    input.buffers[i].stride = buffers[i].stride;
    input.buffers[i].num_records = buffers[i].records;
  }
  VertexRanges vertices;
  DescribeVertexBuffers(input, vertices);
  Require(name, "vertex ranges",
          vertices.count == 2 && vertices.ranges[0].begin == base + 0x1000 &&
              vertices.ranges[0].end == base + 0x1200 && vertices.ranges[1].begin == base + size - 0x100 &&
              vertices.ranges[1].end == base + size && vertices.sizes[0] == 0x1000 &&
              vertices.sizes[1] == 0x100 && vertices.sizes[2] == 0 && vertices.sizes[3] == 0x100,
          "a vertex buffer range is wrong");
}

} // namespace

struct DrawRunsTestAccess {
  static void Close(DrawRuns &runs, uint64_t window) { runs.CloseForReaders(window); }
  // Only while the runs are empty.
  static void PlantDifference(DrawRuns &runs, bool plant) { runs.m_plants_difference = plant; }
};

namespace {

// The draw threads' lookups of a whole test, of which the GPU thread must have used some.
void StartLookedAhead() {
  auto &stats = PerfDiag::GetStats();
  stats.ahead_images = stats.ahead_images_checked = stats.ahead_buffers = stats.ahead_buffers_checked = 0;
}
void CheckLookedAhead(const char *name, bool prepared) {
  auto &stats = PerfDiag::GetStats();
  const auto images = stats.ahead_images.exchange(0), images_checked = stats.ahead_images_checked.exchange(0);
  const auto buffers = stats.ahead_buffers.exchange(0), buffers_checked = stats.ahead_buffers_checked.exchange(0);
  std::printf("%s: stages looked up ahead: images used %llu, not %llu | buffers used %llu, not %llu\n", name,
              static_cast<unsigned long long>(images), static_cast<unsigned long long>(images_checked),
              static_cast<unsigned long long>(buffers), static_cast<unsigned long long>(buffers_checked));
  const char *ranges = std::getenv("KYTY_DRAW_RANGES");
  const bool looks = g_look_ahead != 0 && prepared, describes = ranges == nullptr || std::strcmp(ranges, "0") != 0;
  Require(name, "look ahead", (!prepared && g_look_ahead != 0) ||
                                  ((images != 0) == looks && (buffers != 0) == (looks && describes)),
          "no lookup of a draw thread was used, or one was with it off");
  Require(name, "look ahead check", stats.ahead_wrong == 0, "a lookup of a draw thread was wrong");
}

// Draws that other threads prepare. The packets change the scissor of some draws and the color
// table of all, a write in the middle changes tables that draws on both sides of it use, and there
// are more draws than one run holds. Every pixel must show the last draw over it.
void CheckDrawRuns(VulkanHarness &vulkan) {
  constexpr const char *name = "DrawRuns";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x200000, step = 0x40;
  constexpr uint64_t lists = base + 0x10000, tables = base + 0x80000, target = base + 0x100000;
  constexpr u32 side = 16, count = 300, colors = 170, write_at = 160, rewritten = 40;
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  RenderContext context(vulkan.RuntimeContext());
  context.InitializeGpu(nullptr);
  void *mapped = reinterpret_cast<void *>(base);
  int64_t direct = -1;
  Require(name, "allocation",
          LibKernel::Memory::KernelAllocateDirectMemory(
              0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
              LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, direct, 0x10000) == 0,
          "guest allocation failed");
  std::memset(mapped, 0, size);
  LibKernel::Memory::InstallGpuResources(&context);
  CheckBufferRanges(name, context.GetGraphics(), base, size);

  // A triangle over the whole target.
  static const auto vertex = [] {
    std::vector<u32> code;
    AppendVMovLiteral(&code, 1, 0xbf800000u);
    AppendVMovLiteral(&code, 2, 0x40400000u);
    code.push_back(EncodeVopc(0xc2, InlineU32(1), 5));
    code.push_back(EncodeVop2(0x01, 3, Vgpr(1), 2));
    code.push_back(EncodeVopc(0xc2, InlineU32(2), 5));
    code.push_back(EncodeVop2(0x01, 4, Vgpr(1), 2));
    AppendVMovU32(&code, 0, 0);
    AppendVMovLiteral(&code, 6, 0x3f800000u);
    code.push_back(EncodeExp0(0x0c, 0xf));
    code.push_back(EncodeExp1(3, 4, 0, 6));
    AppendEnd(&code);
    return code;
  }();
  // s_load_dwordx4 s[4:7], s[0:1]; exports the four words.
  static const std::vector<u32> pixel{
      EncodeSmem0(0x02, 4, 0),  EncodeSmem1(0, 125),      EncodeVop1(0x01, 0, 4),
      EncodeVop1(0x01, 1, 5),   EncodeVop1(0x01, 2, 6),   EncodeVop1(0x01, 3, 7),
      EncodeExp0(0x00, 0xf),    EncodeExp1(0, 1, 2, 3),   EncodeSopp(0x01)};
  static ShaderUserData vertex_user_data{};
  // The packets hold bits 8 and up of an address.
  const auto store = [&](const std::vector<u32> &code, uint64_t offset) {
    std::memcpy(reinterpret_cast<void *>(base + offset), code.data(), code.size() * sizeof(u32));
    return base + offset;
  };
  const auto vertex_address = store(vertex, 0), pixel_address = store(pixel, 0x1000);
  ShaderMapUserData(vertex_address, {.type = Prospero::ShaderBinaryType::kGs,
                                     .user_data = &vertex_user_data,
                                     .code_size_bytes = static_cast<u32>(vertex.size() * sizeof(u32))});
  ShaderMapUserData(pixel_address, {.type = Prospero::ShaderBinaryType::kPs,
                                    .code_size_bytes = static_cast<u32>(pixel.size() * sizeof(u32))});

  const auto color = [](u32 table, bool after) {
    std::array<u32, 4> words{};
    for (u32 i = 0; i < 4; ++i) words[i] = std::bit_cast<u32>(static_cast<float>(table * 8 + i + (after ? 5000 : 1)));
    return words;
  };
  const auto table_of = [](u32 draw) { return draw % colors; };
  static_assert(rewritten < write_at && rewritten + colors < count);
  std::vector<u32> list;
  std::vector<size_t> draw_at;
  const auto shader = [&](u32 lo, u32 rsrc2, uint64_t address, u32 user_sgprs) {
    list.insert(list.end(), {KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), lo, static_cast<u32>(address >> 8u),
                             static_cast<u32>(address >> 40u),
                             KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), rsrc2, user_sgprs << 1u});
  };
  shader(Pm4::SPI_SHADER_PGM_LO_ES, Pm4::SPI_SHADER_PGM_RSRC2_GS, vertex_address, 0);
  shader(Pm4::SPI_SHADER_PGM_LO_PS, Pm4::SPI_SHADER_PGM_RSRC2_PS, pixel_address, 2);
  std::array<std::array<u32, 4>, side * side> expected{};
  u32 left = 0, top = 0;
  for (u32 i = 0; i < count; ++i) {
    if (i == write_at) {
      const auto address = tables + rewritten * step;
      list.insert(list.end(), {KYTY_PM4(8, Pm4::IT_WRITE_DATA, 0), 0, static_cast<u32>(address),
                               static_cast<u32>(address >> 32u)});
      const auto words = color(rewritten, true);
      list.insert(list.end(), words.begin(), words.end());
    }
    if (i % 4 == 0) {
      left = i % side, top = i / side % side;
      list.insert(list.end(), {KYTY_PM4(4, Pm4::IT_SET_CONTEXT_REG, 0), Pm4::PA_SC_GENERIC_SCISSOR_TL,
                               left | top << 16u | 0x80000000u, side | side << 16u});
    }
    const auto table = tables + table_of(i) * step;
    list.insert(list.end(), {KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::SPI_SHADER_USER_DATA_PS_0,
                             static_cast<u32>(table), static_cast<u32>(table >> 32u)});
    draw_at.push_back(list.size());
    list.insert(list.end(), {KYTY_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0), 3, 2});
    // Draws up to the write use the old words of the table, draws behind it the new ones.
    const auto drawn = color(table_of(i), table_of(i) == rewritten && i >= write_at);
    for (u32 y = top; y < side; ++y) {
      for (u32 x = left; x < side; ++x) expected[y * side + x] = drawn;
    }
  }
  std::memcpy(reinterpret_cast<void *>(lists), list.data(), list.size() * sizeof(u32));

  auto *ahead = context.GetPipelineCache().GetReadAhead();
  auto *runs = context.GetDrawRuns();
  Require(name, "threads", ahead != nullptr && runs != nullptr, "nothing prepares draws");
  uint64_t by_threads = 0;
  StartLookedAhead();
  constexpr u32 rounds = 40;
  for (u32 round = 0; round < rounds; ++round) {
    for (u32 table = 0; table < colors; ++table) {
      const auto words = color(table, false);
      context.GetGpu().SendCommandSync([&] {
        std::memcpy(reinterpret_cast<void *>(tables + table * step), words.data(), sizeof(words));
      });
    }
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      if (round == 0) context.MapMemory(base, size);
      auto &registers = processor.GetCtx();
      registers.SetViewportTransformControl(0x300);
      registers.SetViewportScaleOffset(0, side / 2, side / 2, side / 2, side / 2, 1, 0);
      registers.SetViewportZMax(0, 1);
      registers.SetScreenScissor(0, 0, side, side);
      registers.SetWindowScissor(0, 0, side, side, false);
      registers.SetGenericScissor(0, 0, side, side, false);
      registers.SetRenderTargetMask(0xf);
      registers.SetShaderMask(0xf);
      registers.SetTargetOutputMode(0, 4);
      registers.SetPsInputEna(2);
      registers.SetPsInputAddr(2);
      registers.SetPsInControl(1);
      registers.SetColorBase(0, {.addr = target});
      registers.SetColorInfo(0, {.format = Prospero::ChannelLayout::k32_32_32_32,
                                 .channel_type = Prospero::ChannelType::kFloat,
                                 .channel_order = Prospero::ChannelOrder::kStandard});
      registers.SetColorAttrib2(0, {.height = side - 1, .width = side - 1});
      registers.SetColorAttrib3(0, {.tile_mode = Prospero::TileMode::kLinear, .dimension = 1});
      processor.GetUcfg().SetPrimitiveType(Prospero::PrimitiveType::kTriList);

      const std::span commands{reinterpret_cast<const u32 *>(lists), list.size()};
      const auto submitted = ahead->Submit(0, commands);
      // Every other round the helper may still be reading.
      const auto start = std::chrono::steady_clock::now();
      while (round % 2 == 0 && ahead->TakeCounts().lists == 0 &&
             std::chrono::steady_clock::now() - start < std::chrono::seconds(5)) {
        std::this_thread::yield();
      }
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      Require(name, "packets", processor.Process(execution, commands) == Pm4ProcessResult::Complete,
              "the command processor did not finish the packets");
      ahead->End(true);
      Require(name, "run end", runs->Empty(), "a list ended with draws that were not recorded");
      (void)ahead->TakeCounts();
      runs->CollectCounts();
      const auto taken = ahead->TakeCounts();
      by_threads += taken.used + taken.read_here;

      RenderColorInfo resolved{};
      RenderExecutorTestAccess::ResolveRenderColorTarget(
          context.GetRenderExecutor(), context.GetCommandScheduler().Current(), resolved, 0);
      const auto pixels = vulkan.ReadCachedTexel(name, context, resolved.image_id, {}, {side, side, 1});
      Require(name, "pixels", std::memcmp(pixels.data(), expected.data(), sizeof(expected)) == 0,
              "a draw was lost, out of order, or used other registers or tables than its own");
      if (round + 1 != rounds) return;

      // A page the guest writes after a draw was prepared from it outdates the draw. Stores to it
      // are only seen while a buffer holds it, which a small range does not get.
      (void)context.GetBufferCache().ObtainBuffer(tables, 0x10000, false);
      const auto again = ahead->Submit(0, commands);
      while (ahead->TakeCounts().lists == 0) std::this_thread::yield();
      ahead->Begin(again.get());
      processor.GetShCtx().SetPsUserSgpr(0, static_cast<u32>(tables));
      processor.GetShCtx().SetPsUserSgpr(1, static_cast<u32>(tables >> 32u));
      constexpr u32 noted = 16; // Enough to wake a thread. Only the first is at its place.
      for (u32 i = 0; i < noted; ++i) {
        runs->Add(DrawAutoArgs{.vertex_count = 3, .instance_count = 1},
                  {again.get(), commands.data() + draw_at[i]}, Pm4::IT_DRAW_INDEX_AUTO,
                  {processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx()}, i == 0);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      auto &pipelines = context.GetPipelineCache();
      const auto &buffer = context.GetCommandScheduler().Current();
      for (u32 i = 0; i < noted; ++i) {
        auto &draw = runs->Next();
        // The others find nothing of theirs at their place, so the thread reads their table itself.
        const auto &user_data = draw.tables.pixel.resources.user_data;
        Require(name, "own place",
                draw.ready == (i == 0 || g_worker_reads != 0) &&
                    (!draw.ready || (user_data.size() == 2 && user_data[0] == static_cast<u32>(tables))),
                "a draw took the tables of another one");
        if (i == 0 && g_worker_reads == 2) {
          // The check notices a wrong register, attribute or word.
          auto &wrong = PerfDiag::GetStats().draws_wrong;
          const auto noticed = [&](auto &value) {
            const auto right = std::exchange(value, value ^ 1u);
            const auto earlier = wrong.load();
            (void)pipelines.FinishGraphicsPrograms(buffer, draw.tables, draw.state);
            value = right;
            return wrong.exchange(earlier) == earlier + 1;
          };
          Require(name, "check of the check",
                  noticed(draw.state.mrt_mask) && noticed(draw.state.vertex_info[0].buffers[0].stride) &&
                      noticed(draw.state.ps_input_info.input_num) &&
                      noticed(draw.tables.pixel.resources.flattened_srt.at(0)),
                  "a wrong result went unnoticed");
        }
        if (i == 0) {
          const bool before = pipelines.FinishGraphicsPrograms(buffer, draw.tables, draw.state);
          *reinterpret_cast<u32 *>(tables + 0x3000) = 1; // Beside what the draw read.
          const bool beside = pipelines.FinishGraphicsPrograms(buffer, draw.tables, draw.state);
          *reinterpret_cast<u32 *>(tables + 4) = 1;
          const bool after = pipelines.FinishGraphicsPrograms(buffer, draw.tables, draw.state);
          Require(name, "current", before && beside, "a draw was outdated though nothing it read changed");
          Require(name, "outdated", !after,
                  "a table written after a draw was prepared from it was not noticed");
          Require(name, "ranges",
                  draw.state.vertex_ranges == &draw.vertex_buffers &&
                      draw.state.vertex_info[0].stage.buffer_ranges == &draw.vertex_stage_buffers &&
                      draw.state.ps_input_info.stage.buffer_ranges == &draw.pixel_stage_buffers,
                  "a draw was prepared without the ranges of its buffers");
        }
        runs->Done();
      }
      ahead->End(true);

      // The first reader by address of a draw window closes the pages the guest wrote, once.
      if (g_close_for_readers) {
        const bool closes = std::exchange(context.closes_pages_ahead, true);
        const auto open_after = [&](uint64_t window) {
          (void)context.HandleFault(PageFaultAccess::Write, tables + 0x3000);
          DrawRunsTestAccess::Close(*runs, window);
          return (context.GetPageManager().Stamp(tables + 0x3000) & 1u) == 0;
        };
        constexpr uint64_t window = uint64_t{1} << 40u;
        Require(name, "closed for a reader",
                !open_after(window) && open_after(window) && !open_after(window + 1) &&
                    open_after(window),
                "the pages were not closed exactly once per draw window");
        context.closes_pages_ahead = closes;
      }

      // Indices that the GPU wrote right before the draw, on a page whose close still waits, and that
      // the GPU thread reads itself: 8-bit ones, and those it searches for an unusual restart index.
      // Guest memory holds indices that draw nothing, and the restart index.
      auto &pages = context.GetPageManager();
      auto &cache = context.GetBufferCache();
      pages.HoldLateCloses(true);
      const auto draw_indices = [&](uint64_t offset, std::array<u32, 2> stale, std::array<u32, 2> written,
                                    Prospero::IndexType type, u32 table) {
        const auto address = base + offset;
        std::memcpy(reinterpret_cast<void *>(address), stale.data(), sizeof(stale));
        const auto words = color(table, true);
        std::memcpy(reinterpret_cast<void *>(tables + table * step), words.data(), sizeof(words));
        processor.GetShCtx().SetPsUserSgpr(0, static_cast<u32>(tables + table * step));
        processor.GetShCtx().SetPsUserSgpr(1, static_cast<u32>((tables + table * step) >> 32u));
        (void)cache.ObtainBuffer(address, sizeof(written), true);
        for (u32 i = 0; i < written.size(); ++i) cache.FillBuffer(address + i * 4u, 4, written[i], false);
        const bool late = pages.AwaitsClose(address, sizeof(written));
        (void)RenderExecutorTestAccess::DrawIndex(
            context.GetRenderExecutor(), context.GetCommandScheduler().Current(),
            {.index_count = 3, .index_addr = reinterpret_cast<const void *>(address), .instance_count = 1,
             .index_type_and_size = static_cast<u32>(type)});
        const auto shown = vulkan.ReadCachedTexel(name, context, resolved.image_id, {}, {side, side, 1});
        std::array<std::array<u32, 4>, side * side> wanted;
        wanted.fill(words);
        Require(name, "indices written by the GPU",
                std::memcmp(shown.data(), wanted.data(), sizeof(wanted)) == 0,
                "a draw took the indices from before a GPU write");
        return late;
      };
      registers.SetGenericScissor(0, 0, side, side, false);
      const bool bytes = draw_indices(0x40000, {0, 0}, {0x00020100, 0}, Prospero::IndexType::kIndex8, 20);
      registers.SetPrimitiveResetIndex(7);
      processor.GetUcfg().SetPrimitiveResetControl(1);
      processor.GetUcfg().SetPrimitiveType(Prospero::PrimitiveType::kTriStrip);
      const bool strip = draw_indices(0x42000, {0x00070007, 0x00070007}, {0x00010000, 0x00020002},
                                      Prospero::IndexType::kIndex16, 21);
      pages.HoldLateCloses(false);

      // A draw whose pixels store a word to the page on which its indices end. The buffer around both takes
      // the place of the one bound for the store, which must not go to the old one.
      {
        // s_load_dwordx4 s[4:7], s[0:1]; stores the literal through them and exports it.
        static const auto storing = [] {
          std::vector<u32> code{EncodeSmem0(0x02, 4, 0), EncodeSmem1(0, 125), EncodeVop1(0x01, 0, InlineU32(0))};
          AppendVMovLiteral(&code, 1, 0x3f800000u);
          code.insert(code.end(), {EncodeMubuf0(0x1cu, 0, false, false), EncodeMubuf1(1, 1, 0),
                                   EncodeExp0(0x00, 0xf), EncodeExp1(1, 1, 1, 1), EncodeSopp(0x01)});
          return code;
        }();
        constexpr uint64_t page = base + 0x64000, word = page + 0x800, indices = page - 2, table = tables + 0x8000;
        const auto address = store(storing, 0x2000);
        ShaderMapUserData(address, {.type = Prospero::ShaderBinaryType::kPs,
                                    .code_size_bytes = static_cast<u32>(storing.size() * sizeof(u32))});
        const std::array<uint16_t, 3> triangle{0, 1, 2};
        std::memcpy(reinterpret_cast<void *>(indices), triangle.data(), sizeof(triangle));
        const std::array<u32, 4> descriptor{
            static_cast<u32>(word), static_cast<u32>(word >> 32u), 4,
            DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u)};
        std::memcpy(reinterpret_cast<void *>(table), descriptor.data(), sizeof(descriptor));
        processor.GetShCtx().SetPsShaderBase(address);
        processor.GetShCtx().SetPsUserSgpr(0, static_cast<u32>(table));
        processor.GetShCtx().SetPsUserSgpr(1, static_cast<u32>(table >> 32u));
        processor.GetUcfg().SetPrimitiveResetControl(0);
        processor.GetUcfg().SetPrimitiveType(Prospero::PrimitiveType::kTriList);
        const auto tables_before = cache.PageTableChanges();
        (void)RenderExecutorTestAccess::DrawIndex(
            context.GetRenderExecutor(), context.GetCommandScheduler().Current(),
            {.index_count = 3, .index_addr = reinterpret_cast<const void *>(indices), .instance_count = 1,
             .index_type_and_size = static_cast<u32>(Prospero::IndexType::kIndex16)});
        // One buffer made for the store, which goes away for another one.
        Require(name, "replaced buffer", cache.PageTableChanges() >= tables_before + 6u,
                "the indices did not replace the buffer of the store, so nothing was tested");
        u32 stored = 0;
        cache.ReadMemory(word, sizeof(stored));
        Require(name, "store to a replaced buffer",
                LibKernel::Memory::TryReadBacking(word, &stored, sizeof(stored)) && stored == 0x3f800000u,
                "a store went to a buffer that the indices of the same draw had replaced, got " + Hex(stored));
      }

      // The check of buffers that a shader writes in part: a download finds bytes that changed though they
      // should not have.
      {
        const auto address = base + 0x44000;
        const auto wrong = cache.WrongParts();
        (void)cache.ObtainBuffer(address, 0x100, true);
        cache.ExpectUnwritten(address + 0x80, 0x80);
        cache.ReadMemory(address, 0x100);
        const auto unchanged = cache.WrongParts() - wrong;
        (void)cache.ObtainBuffer(address, 0x100, true); // So that the GPU makes the fills.
        for (u32 i = 0; i < 2; ++i) cache.FillBuffer(address + 0x80 * i, 4, 5, false);
        cache.ExpectUnwritten(address + 0x80, 0x80);
        cache.ReadMemory(address, 0x100);
        Require(name, "written parts check", unchanged == 0 && cache.WrongParts() - wrong == 1,
                "a write where none was expected went unnoticed, or bytes that kept their value did not");
      }
      const char *setting = std::getenv("KYTY_LATE_CLOSES");
      Require(name, "late index pages", (bytes && strip) || (setting != nullptr && setting[0] == '0'),
              "the pages of the indices did not wait, so nothing was tested");
    });
  }
  std::printf("%s: other threads prepared %llu of %u stages\n", name,
              static_cast<unsigned long long>(by_threads), rounds * count * 2);
  Require(name, "use", by_threads > rounds * count / 2, "other threads prepared hardly any draw");
  Require(name, "check mode", PerfDiag::GetStats().draws_wrong == 0,
          "other threads found something else than the GPU thread");
  CheckLookedAhead(name, true);

  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  std::printf("[gpu]     %-32s ok\n", name);
}

// Dispatches that other threads prepare, more than one run holds. Each stores its own word through a
// descriptor of its own. In the last round one dispatch stores to the descriptor of a later one of the
// same run, which was prepared before that store was recorded and has to follow the new address.
// Each also adds a texel. Every fourth names a tile mode that does not exist and gets zero for it, no
// matter which thread read its descriptor.
// gpu_words: each adds a word of its table too that the GPU wrote just before the run, but for one
// dispatch, which finds the CPU's. The threads have to leave out the word of all but that one.
void CheckDispatchRuns(VulkanHarness &vulkan, bool gpu_words = false) {
  const char *const name = gpu_words ? "DispatchRunsGpuWords" : "DispatchRuns";
  constexpr u32 by_cpu = 7;
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x200000, step = 0x40;
  constexpr uint64_t lists = base + 0x10000, tables = base + 0x80000, output = base + 0x100000;
  constexpr uint64_t texture = base + 0x180000;
  constexpr u32 count = 150, rounds = 12, writer = 20, redirected = 100, spare = count, texel = 0x10000;
  const auto describes_nothing = [](u32 i) { return i % 4 == 0; };
  static_assert(writer % 4 == 0 && redirected % 4 == 0);
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  RenderContext context(vulkan.RuntimeContext());
  context.InitializeGpu(nullptr);
  void *mapped = reinterpret_cast<void *>(base);
  int64_t direct = -1;
  Require(name, "allocation",
          LibKernel::Memory::KernelAllocateDirectMemory(
              0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
              LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, direct, 0x10000) == 0,
          "guest allocation failed");
  std::memset(mapped, 0, size);
  LibKernel::Memory::InstallGpuResources(&context);

  // s_load_dwordx4 s[4:7], s[0:1]; s_load_dwordx8 s[8:15], s[0:1], 0x20; s_load_dword s3, s[0:1], 0x10;
  // stores s2 plus s3 plus a texel.
  static const auto code = [] {
    std::vector<u32> words{EncodeSmem0(0x02, 4, 0), EncodeSmem1(0, 125), EncodeSmem0(0x03, 8, 0),
                           EncodeSmem1(0x20, 125), EncodeSmem0(0x00, 3, 0), EncodeSmem1(0x10, 125),
                           EncodeVop1(0x01, 0, InlineU32(0)),
                           EncodeVop1(0x01, 1, InlineU32(0)), EncodeMimg0(0x00, 1), EncodeMimg1(2, 0, 2),
                           EncodeVop2(0x25, 1, 2, 2), EncodeVop2(0x25, 1, 3, 1),
                           EncodeMubuf0(0x1cu, 0, false, false),
                           EncodeMubuf1(1, 1, 0)};
    AppendEnd(&words);
    return words;
  }();
  std::memcpy(reinterpret_cast<void *>(base), code.data(), code.size() * sizeof(u32));
  ShaderMapUserData(base, {.type = Prospero::ShaderBinaryType::kCs,
                           .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});

  auto *ahead = context.GetPipelineCache().GetReadAhead();
  auto *runs = context.GetDrawRuns();
  Require(name, "threads", ahead != nullptr && runs != nullptr, "nothing prepares dispatches");
  const auto target = [](u32 i) { return output + i * step; };
  std::fill_n(reinterpret_cast<u32 *>(texture), 0x400, texel);
  auto &prepared = PerfDiag::GetStats().dispatches_prepared;
  auto &refused = PerfDiag::GetStats().textures_refused;
  auto &waits = PerfDiag::GetStats().run_wait_ns;
  prepared = refused = 0;
  StartLookedAhead();
  std::chrono::nanoseconds recording{}; // Reading the packets and recording the dispatches.
  for (u32 round = 0; round < rounds; ++round) {
    const bool last = round + 1 == rounds;
    const auto value = [&](u32 i) {
      return last && i == writer ? static_cast<u32>(target(spare)) : round * 1000u + i + 1u;
    };
    std::vector<u32> list{KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO,
                          static_cast<u32>(base >> 8u), static_cast<u32>(base >> 40u),
                          KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC2, 3u << 1u};
    std::vector<u32> descriptors(count * step / sizeof(u32));
    for (u32 i = 0; i < count; ++i) {
      const auto at = last && i == writer ? tables + redirected * step : target(i);
      auto *words = descriptors.data() + i * step / sizeof(u32);
      words[0] = static_cast<u32>(at);
      words[1] = static_cast<u32>(at >> 32u);
      words[2] = 4;
      words[3] = DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u);
      words[8] = static_cast<u32>(texture >> 8u);
      words[9] = static_cast<u32>(texture >> 40u) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 20u);
      words[10] = 3u | 3u << 14u;
      words[11] = DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::ImageType::kColor2D) << 28u) |
                  (describes_nothing(i) ? 2u << 20u : 0u);
      const auto table = tables + i * step;
      list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0,
                               static_cast<u32>(table), static_cast<u32>(table >> 32u), value(i),
                               KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u});
    }
    // As the guest does, which waits here for what the GPU wrote.
    std::memcpy(reinterpret_cast<void *>(tables), descriptors.data(), descriptors.size() * sizeof(u32));
    context.GetGpu().SendCommandSync([&] {
      std::memcpy(reinterpret_cast<void *>(lists), list.data(), list.size() * sizeof(u32));
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      if (round == 0) context.MapMemory(base, size);
      processor.GetShCtx().SetCsShader({.data_addr = base, .num_thread_x = 1, .num_thread_y = 1,
                                        .num_thread_z = 1, .wave_size = 64, .user_sgpr = 3});
      const std::span commands{reinterpret_cast<const u32 *>(lists), list.size()};
      const auto submitted = ahead->Submit(0, commands);
      const auto start = std::chrono::steady_clock::now();
      while (ahead->TakeCounts().lists == 0 &&
             std::chrono::steady_clock::now() - start < std::chrono::seconds(5)) {
        std::this_thread::yield();
      }
      // The writer's sum is an address in the last round.
      const auto word = [&](u32 i) {
        return gpu_words && i != by_cpu && !(last && i == writer) ? (round + 1u) * 0x1000000u + i : 0u;
      };
      context.GetBufferCache().EndDrawWindow(); // As before every list.
      context.GetBufferCache().ApplyHostStores();
      for (u32 i = 0; i < count; ++i) {
        if (word(i) == 0u) continue;
        (void)context.GetBufferCache().ObtainBuffer(tables + i * step + 0x10, 4, true);
        context.GetBufferCache().FillBuffer(tables + i * step + 0x10, 4, word(i), false);
      }
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      const auto began = std::chrono::steady_clock::now();
      Require(name, "packets", processor.Process(execution, commands) == Pm4ProcessResult::Complete,
              "the command processor did not finish the packets");
      if (round == 1) waits = 0;
      if (round > 1) recording += std::chrono::steady_clock::now() - began;
      ahead->End(true);
      Require(name, "run end", runs->Empty(), "a list ended with dispatches that were not recorded");
      runs->CollectCounts();
      auto &cache = context.GetBufferCache();
      std::vector<u32> actual((count + 1) * step / sizeof(u32));
      cache.ReadMemory(output, actual.size() * sizeof(u32));
      Require(name, "readback",
              LibKernel::Memory::TryReadBacking(output, actual.data(), actual.size() * sizeof(u32)),
              "the output could not be read back");
      for (u32 i = 0; i <= count; ++i) {
        // What the writer and the redirected dispatch stored in the round before is still there.
        const bool elsewhere = last && (i == writer || i == redirected);
        const u32 before = gpu_words && i != by_cpu ? round * 0x1000000u + i : 0u; // Of the last round.
        const u32 expected = i == spare ? (last ? value(redirected) + word(redirected) : 0u)
                             : elsewhere ? (round - 1u) * 1000u + i + 1u + before
                                         : value(i) + word(i) + (describes_nothing(i) ? 0u : texel);
        const auto got = actual[i * step / sizeof(u32)];
        Require(name, "stored words", got == expected,
                "round " + std::to_string(round) + " dispatch " + std::to_string(i) + " expected " +
                    Hex(expected) + ", got " + Hex(got));
      }
    });
  }
  const auto by_threads = prepared.load();
  std::printf("%s: other threads prepared %llu of %u dispatches, %.2f us each on the GPU thread, %.2f of it waiting for them\n", name,
              static_cast<unsigned long long>(by_threads), rounds * count,
              static_cast<double>(recording.count()) / 1e3 / ((rounds - 2) * count),
              static_cast<double>(waits.exchange(0)) / 1e3 / ((rounds - 2) * count));
  const char *assumes = std::getenv("KYTY_ASSUME_GPU_WORDS");
  const bool none = g_dispatch_runs == 0 || (gpu_words && assumes != nullptr && assumes[0] == '0');
  Require(name, "use", none ? by_threads <= rounds : by_threads > rounds * count / 4,
          "other threads prepared hardly any dispatch, or did with the runs off");
  Require(name, "refused textures", refused != 0, "no texture was refused, so nothing was tested");
  Require(name, "check mode", PerfDiag::GetStats().dispatches_wrong == 0,
          "a prepared dispatch differs from one prepared in order");
  CheckLookedAhead(name, !none);

  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  std::printf("[gpu]     %-32s ok\n", name);
}

// Four dispatches in a row share a table of which the GPU wrote two parts: an address that the shader loads
// from, which the host needs too and reads back for the first of them, and a word far from it, which stays
// with the GPU. The other three can be prepared by threads. In check mode each difference counts that is
// planted in what they prepared: nothing the GPU thread read back itself may hide it.
void CheckRunsWithHostWords(VulkanHarness &vulkan) {
  constexpr const char *name = "DispatchRunsHostWords";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x400000, step = 0x40;
  constexpr uint64_t lists = base + 0x10000, tables = base + 0x100000, output = base + 0x200000;
  constexpr uint64_t leaves = base + 0x300000;
  constexpr u32 distant = 0x20000, count = 120, shared = 4, rounds = 14;
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  RenderContext context(vulkan.RuntimeContext());
  context.InitializeGpu(nullptr);
  void *mapped = reinterpret_cast<void *>(base);
  int64_t direct = -1;
  Require(name, "allocation",
          LibKernel::Memory::KernelAllocateDirectMemory(
              0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
              LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, direct, 0x10000) == 0,
          "guest allocation failed");
  std::memset(mapped, 0, size);
  LibKernel::Memory::InstallGpuResources(&context);
  // s_load_dwordx2 s[8:9], s[0:1]; s_load_dword s10, s[0:1], distant; global_load_dword v1, v0, s[8:9];
  // v1 += s10; stores v1 through s[4:7].
  static const auto code = [] {
    std::vector<u32> words{EncodeSmem0(0x01, 8, 0), EncodeSmem1(0, 125), EncodeSmem0(0x00, 10, 0),
                           EncodeSmem1(distant, 125), EncodeVop1(0x01, 0, InlineU32(0)),
                           EncodeFlat0(0x0c, 2), EncodeFlat1(1, 8, 0, 0), EncodeVop2(0x25, 1, 10, 1),
                           EncodeMubuf0(0x1cu, 0, false, false), EncodeMubuf1(1, 1, 0)};
    AppendEnd(&words);
    return words;
  }();
  std::memcpy(mapped, code.data(), code.size() * sizeof(u32));
  ShaderMapUserData(base, {.type = Prospero::ShaderBinaryType::kCs,
                           .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
  auto *ahead = context.GetPipelineCache().GetReadAhead();
  auto *runs = context.GetDrawRuns();
  Require(name, "threads", ahead != nullptr && runs != nullptr, "nothing prepares dispatches");
  std::vector<u32> list{KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO,
                        static_cast<u32>(base >> 8u), static_cast<u32>(base >> 40u),
                        KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC2, 8u << 1u};
  for (u32 i = 0; i < count; ++i) {
    const auto table = tables + i / shared * step, target = output + i * step;
    list.insert(list.end(), {KYTY_PM4(10, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0,
                             static_cast<u32>(table), static_cast<u32>(table >> 32u), 0u, 0u,
                             static_cast<u32>(target), static_cast<u32>(target >> 32u), 4u,
                             DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u),
                             KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u});
  }
  std::memcpy(reinterpret_cast<void *>(lists), list.data(), list.size() * sizeof(u32));
  for (u32 i = 0; i < 0x1000; ++i) reinterpret_cast<u32 *>(leaves)[i] = 100000u + i;
  auto &prepared = PerfDiag::GetStats().dispatches_prepared;
  auto &wrong = PerfDiag::GetStats().dispatches_wrong;
  const auto wrong_before = wrong.load();
  u32 late = 0, planted = 0, counted = 0; // In the last rounds, when the words are known.
  for (u32 round = 0; round < rounds; ++round) {
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      if (round == 0) context.MapMemory(base, size);
      processor.GetShCtx().SetCsShader({.data_addr = base, .num_thread_x = 1, .num_thread_y = 1,
                                        .num_thread_z = 1, .wave_size = 64, .user_sgpr = 8});
      auto &cache = context.GetBufferCache();
      const std::span commands{reinterpret_cast<const u32 *>(lists), list.size()};
      const auto submitted = ahead->Submit(0, commands);
      const auto start = std::chrono::steady_clock::now();
      while (ahead->TakeCounts().lists == 0 && std::chrono::steady_clock::now() - start < std::chrono::seconds(5)) {
        std::this_thread::yield();
      }
      // The same address each time: what the threads read before it is read back is right, then.
      const auto leaf = [&](u32 table) { return 40u + table; };
      const auto word = [&](u32 table) { return (round + 1u) * 0x1000000u + table; };
      const auto write = [&](uint64_t address, u32 value) {
        (void)cache.ObtainBuffer(address, 4, true);
        cache.FillBuffer(address, 4, value, false);
      };
      for (u32 table = 0; table < count / shared; ++table) {
        const auto pointer = leaves + leaf(table) * sizeof(u32);
        write(tables + table * step, static_cast<u32>(pointer));
        write(tables + table * step + 4, static_cast<u32>(pointer >> 32u));
        write(tables + table * step + distant, word(table));
      }
      const bool plants = round + 1 == rounds;
      DrawRunsTestAccess::PlantDifference(*runs, plants);
      const auto before = prepared.load();
      const auto wrong_now = wrong.load();
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      Require(name, "packets", processor.Process(execution, commands) == Pm4ProcessResult::Complete,
              "the command processor did not finish the packets");
      ahead->End(true);
      DrawRunsTestAccess::PlantDifference(*runs, false);
      if (round + 3 >= rounds && !plants) late += static_cast<u32>(prepared - before);
      if (plants) {
        planted = static_cast<u32>(prepared - before);
        counted = static_cast<u32>(wrong - wrong_now);
        wrong = wrong_now;
      }
      runs->CollectCounts();
      for (u32 i = 0; i < count; ++i) {
        u32 got = 0;
        cache.ReadMemory(output + i * step, sizeof(got));
        LibKernel::Memory::TryReadBacking(output + i * step, &got, sizeof(got));
        const u32 expected = 100000u + leaf(i / shared) + word(i / shared);
        Require(name, "stored words", got == expected,
                "round " + std::to_string(round) + " dispatch " + std::to_string(i) + " expected " +
                    Hex(expected) + ", got " + Hex(got));
      }
    });
  }
  std::printf("%s: other threads prepared %u of %u late dispatches, %u of %u planted differences counted\n", name,
              late, 2 * count, counted, planted);
  const char *assumes = std::getenv("KYTY_ASSUME_GPU_WORDS");
  Require(name, "use", g_dispatch_runs == 0 || (assumes != nullptr && assumes[0] == '0') || late > count,
          "dispatches that share a table were not prepared by other threads");
  Require(name, "check mode", wrong == wrong_before, "a prepared dispatch differs from one prepared in order");
  Require(name, "planted difference", counted == (g_dispatch_runs == 2 ? planted : 0u),
          "the check mode did not count a planted difference");
  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  std::printf("[gpu]     %-32s ok\n", name);
}

// Both, also with the GPU thread checking what the others found.
void CheckRuns(VulkanHarness &vulkan) {
  const auto reads = g_worker_reads, dispatches = g_dispatch_runs, looks = g_look_ahead;
  CheckDrawRuns(vulkan);
  CheckDispatchRuns(vulkan);
  CheckDispatchRuns(vulkan, true);
  CheckRunsWithHostWords(vulkan);
  if (reads == 1 && dispatches == 1) {
    g_worker_reads = g_dispatch_runs = 2;
    if (looks == 1) g_look_ahead = 2;
    CheckDrawRuns(vulkan);
    CheckDispatchRuns(vulkan);
    CheckDispatchRuns(vulkan, true);
    CheckRunsWithHostWords(vulkan);
    g_worker_reads = g_dispatch_runs = 1;
    g_look_ahead = looks;
  }
}
