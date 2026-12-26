  // Dispatches of listed shaders in the guest's async compute lists run on the card's compute queue. Each
  // case gives the same result there as on the graphics queue. A closed gate holds the compute queue still,
  // which shows what waits for it and what does not.
  void CheckAsyncCompute(bool async) {
    const char *name = async ? "AsyncCompute" : "AsyncComputeOff";
    constexpr uint64_t base = 0x0000000207b00000ull;
    constexpr uint64_t size = 0x200000, block = 0x8000, code_base = base + size - 0x10000;
    constexpr u32 queue = 0x25;
    EnsureRuntimeContext();
    if (async && m_compute_queue == nullptr) {
      std::printf("[gpu]     %-32s skipped, no compute-only queue family\n", name);
      return;
    }
    m_runtime_context.async_compute = async;
    auto &stats = PerfDiag::GetStats();
    stats.async_dispatches = 0;
    for (auto &waits : stats.async_waits) waits = 0;

    // buffer_load_dword v1, s[8:11]; v1 += add; buffer_store_dword v1, s[12:15]
    const auto adds = [](u32 add) {
      std::vector<u32> code{EncodeVop2(0x1a, 20, InlineU32(2), 0),
                            EncodeMubuf0(0x0c), EncodeMubuf1(1, 2, 20),
                            EncodeVop2(0x25, 1, InlineU32(add), 1),
                            EncodeMubuf0(0x1c), EncodeMubuf1(1, 3, 20)};
      AppendEnd(&code);
      return code;
    };
    // The same with global_load_dword v1, v20, s[0:1].
    std::vector<u32> by_address{EncodeVop2(0x1a, 20, InlineU32(2), 0),
                                EncodeFlat0(0x0c, 2), EncodeFlat1(1, 0, 0, 20),
                                EncodeVop2(0x25, 1, InlineU32(10), 1),
                                EncodeMubuf0(0x1c), EncodeMubuf1(1, 3, 20)};
    AppendEnd(&by_address);
    // A walk whose every load waits for the one before it: one group is long and leaves the card empty.
    const auto walk = [](u32 id, u32 steps) {
      std::vector<u32> code{EncodeVop2(0x1a, 20, InlineU32(2), 0), EncodeSMovB32(20, InlineU32(0))};
      AppendVMovU32(&code, 1, id);
      const auto loop = code.size();
      AppendVop3(&code, 0x169, 1, Vgpr(1), InlineU32(61)); // v_mul_lo_u32 v1, v1, 61
      code.insert(code.end(), {EncodeVop2(0x25, 1, InlineU32(17), 1),
                               EncodeVop2(0x1b, 2, 255u, 1), 0x7ffcu, // v_and_b32 v2, 0x7ffc, v1
                               EncodeMubuf0(0x0c), EncodeMubuf1(3, 2, 2),
                               EncodeVop2(0x25, 1, Vgpr(3), 1),
                               EncodeSop2(0x00, 20, 20, InlineU32(1)),
                               EncodeSopc(0x0a, 20, 255u), steps});
      code.push_back(EncodeSopp(0x05, static_cast<u32>(loop - code.size() - 1u)));
      code.insert(code.end(), {EncodeMubuf0(0x1c), EncodeMubuf1(1, 3, 20)});
      AppendEnd(&code);
      return code;
    };

    // As in the game: other threads prepare runs of dispatches.
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
    _putenv_s("KYTY_READ_AHEAD", "1");
#else
    setenv("KYTY_READ_AHEAD", "1", 1);
#endif
    RenderContext context(m_runtime_context);
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
    _putenv_s("KYTY_READ_AHEAD", "");
#else
    unsetenv("KYTY_READ_AHEAD");
#endif
    context.InitializeGpu(nullptr);
    auto &gpu = context.GetGpu();
    auto &scheduler = context.GetCommandScheduler();
    auto &cache = context.GetBufferCache();
    void *mapped = reinterpret_cast<void *>(base);
    int64_t direct = -1;
    Require(name, "allocation",
            LibKernel::Memory::KernelAllocateDirectMemory(
                0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
                LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, direct, 0x10000) == 0,
            "guest allocation failed");
    std::memset(mapped, 0, size);

    uint64_t next_code = code_base;
    const auto old_shaders = g_async_compute_shaders;
    const auto place = [&](const std::vector<u32> &code, bool listed) {
      const auto at = next_code;
      const auto bytes = code.size() * sizeof(u32);
      std::memcpy(reinterpret_cast<void *>(at), code.data(), bytes);
      ShaderMapUserData(at, {.type = Prospero::ShaderBinaryType::kCs,
                             .code_size_bytes = static_cast<u32>(bytes)});
      if (listed) g_async_compute_shaders.push_back(XXH3_64bits(code.data(), bytes));
      next_code += Common::AlignUp(bytes, uint64_t{256});
      return at;
    };
    const auto plain = place(adds(1), false);
    const auto cloth = place(adds(10), true);
    const auto cloth_by_address = place(by_address, true);
    const auto long_cloth = place(walk(1, 14000), true);
    const auto wide = place(walk(2, 900), false);
    LibKernel::Memory::InstallGpuResources(&context);
    gpu.SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      context.MapMemory(base, size);
    });

    using List = std::vector<u32>;
    const auto slot = [](u32 index) { return base + index * block; };
    constexpr u32 mode = 0x41u | 1u << Pm4::COMPUTE_DISPATCH_INITIATOR_CS_W32_EN_SHIFT;
    const auto dispatch = [&](List &list, uint64_t shader, u32 from, u32 to, u32 groups = 1) {
      list.insert(list.end(), {KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO,
                               static_cast<u32>(shader >> 8u), static_cast<u32>(shader >> 40u),
                               KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_NUM_THREAD_X, 32, 1, 1,
                               KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC2, 16u << 1u,
                               KYTY_PM4(18, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0,
                               static_cast<u32>(slot(from)), static_cast<u32>(slot(from) >> 32u),
                               0, 0, 0, 0, 0, 0});
      for (const u32 index : {from, to}) {
        ShaderBufferResource buffer{};
        buffer.UpdateAddress48(slot(index));
        buffer.fields[2] = static_cast<u32>(block);
        buffer.fields[3] = DstSel(4, 5, 6, 7) |
                           (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u) | 3u << 28u;
        list.insert(list.end(), std::begin(buffer.fields), std::end(buffer.fields));
      }
      list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), groups, 1, 1, mode});
    };
    const auto flush = [](List &list) {
      list.insert(list.end(), {KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0), 0x407u});
    };
    const auto low = [](const volatile u32 *at) { return static_cast<u32>(reinterpret_cast<uint64_t>(at)); };
    const auto high = [](const volatile u32 *at) {
      return static_cast<u32>(reinterpret_cast<uint64_t>(at) >> 32u);
    };
    const auto release = [&](List &list, volatile u32 *label, u32 value) {
      list.insert(list.end(), {KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x28u | 5u << 8u, 1u << 29u,
                               low(label), high(label), value, 0, 0});
    };
    const auto wait = [&](List &list, volatile u32 *label, u32 value) {
      list.insert(list.end(), {KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), 0x10u | 3u, low(label), high(label),
                               value, UINT32_MAX, 0u});
    };
    const auto reaches = [](const volatile u32 &label, u32 value, u32 ms) {
      const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
      while (label != value) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::yield();
      }
      return true;
    };
    constexpr u32 Long = 20000, Short = 60;
    const auto store = [&](u32 index, u32 value) {
      *reinterpret_cast<volatile u32 *>(slot(index)) = value;
    };
    const auto read = [&](u32 index) {
      u32 value = 0;
      cache.ReadMemory(slot(index), sizeof(value));
      LibKernel::Memory::TryReadBacking(slot(index), &value, sizeof(value));
      return value;
    };
    const auto check = [&](u32 index, u32 expected, const char *what) {
      const auto value = read(index);
      Require(name, what, value == expected,
              "found " + std::to_string(value) + " instead of " + std::to_string(expected));
    };

    vk::SemaphoreTypeCreateInfo timeline{};
    timeline.semaphoreType = vk::SemaphoreType::eTimeline;
    vk::SemaphoreCreateInfo semaphore_info{};
    semaphore_info.pNext = &timeline;
    vk::Semaphore gate = nullptr;
    RequireVk(name, "gate", m_device.createSemaphore(&semaphore_info, nullptr, &gate), "vkCreateSemaphore");
    uint64_t gates = 0;
    const auto close = [&] {
      ++gates;
      if (!async) return;
      const vk::PipelineStageFlags stage = vk::PipelineStageFlagBits::eAllCommands;
      vk::TimelineSemaphoreSubmitInfo values{};
      values.waitSemaphoreValueCount = 1;
      values.pWaitSemaphoreValues = &gates;
      vk::SubmitInfo submit{};
      submit.pNext = &values;
      submit.waitSemaphoreCount = 1;
      submit.pWaitSemaphores = &gate;
      submit.pWaitDstStageMask = &stage;
      Common::LockGuard lock(m_runtime_context.ComputeQueueMutex());
      RequireVk(name, "gate", m_compute_queue.submit(1, &submit, nullptr), "vkQueueSubmit");
    };
    const auto open = [&] {
      vk::SemaphoreSignalInfo info{};
      info.semaphore = gate;
      info.value = gates;
      RequireVk(name, "gate", m_device.signalSemaphore(&info), "vkSignalSemaphore");
    };
    const auto finish = [&] {
      gpu.WaitForIdle();
      gpu.SendCommandSync([&] { scheduler.Finish(); });
    };
    const auto table_waits = [&] {
      return stats.async_waits[static_cast<size_t>(PerfDiag::AsyncWait::Table)].load();
    };

    {
      // The buffers exist before the gate closes, so nothing changes the page table while it is.
      List list;
      for (u32 index = 1; index < 24; ++index) dispatch(list, plain, 0, index);
      gpu.Submit(list);
      finish();
    }
    for (u32 round = 0; round < 3; ++round) {
      // Graphics work beside dispatches that cannot go on.
      volatile u32 done = 0, beside = 0, after = 0;
      const u32 start = 100 * (round + 1);
      store(1, start);
      store(4, start + 7);
      List first, second, third;
      dispatch(first, cloth, 1, 2);
      flush(first);
      dispatch(first, round == 1 ? cloth_by_address : cloth, 2, 3);
      release(first, &done, 1);
      dispatch(second, plain, 4, 5);
      release(second, &beside, 1);
      wait(third, &done, 1);
      dispatch(third, plain, 3, 6);
      release(third, &after, 1);
      close();
      gpu.SubmitCompute(queue, first);
      gpu.Submit(second);
      gpu.Submit(third);
      Require(name, "graphics label", reaches(beside, 1, Long),
              "a list of graphics work did not run beside the compute queue");
      check(5, start + 8, "readback beside the compute queue");
      if (async) {
        bool finished = false, free = true;
        gpu.SendCommandSync([&] {
          const auto tick = scheduler.CurrentTick() - 1;
          finished = scheduler.IsFinished(tick);
          free = scheduler.IsFree(tick);
        });
        Require(name, "ticks", finished && !free,
                "a tick counted as unfinished for work of an earlier one, or freed its resources");
        Require(name, "held label", !reaches(done, 1, Short) && after == 0,
                "the guest heard of the end of dispatches that had not run");
      }
      open();
      Require(name, "label", reaches(done, 1, Long) && reaches(after, 1, Long),
              "a label was lost behind the compute queue");
      check(3, start + 20, "dispatches in order");
      check(6, start + 21, "graphics work behind a label");
    }
    {
      // The same guest queue goes on with work that stays on the graphics queue, and again.
      volatile u32 done = 0;
      store(1, 40);
      List list;
      dispatch(list, cloth, 1, 7);
      flush(list);
      dispatch(list, plain, 7, 8);
      flush(list);
      dispatch(list, cloth, 8, 9);
      release(list, &done, 1);
      close();
      gpu.SubmitCompute(queue, list);
      if (async) {
        Require(name, "same queue", !reaches(done, 1, Short), "a guest queue overtook itself");
      }
      open();
      Require(name, "same queue label", reaches(done, 1, Long), "a label was lost");
      check(9, 61, "one guest queue on two queues");
    }
    {
      // A thread reads what the compute queue still has to write, without any label.
      volatile u32 returned = 0;
      store(1, 50);
      List list;
      dispatch(list, cloth, 1, 10);
      close();
      gpu.SubmitCompute(queue, list);
      gpu.SendCommandSync([] {});
      while (async && stats.async_dispatches.load() == 0) std::this_thread::yield();
      u32 value = 0;
      std::jthread reader([&] {
        gpu.WaitForIdle();
        value = read(10);
        returned = 1;
      });
      if (async) {
        Require(name, "early readback", !reaches(returned, 1, Short),
                "a readback did not wait for the compute queue");
      }
      open();
      reader.join();
      Require(name, "readback", value == 60, "a readback missed the write: " + std::to_string(value));
    }
    {
      // A larger buffer takes over those of dispatches that still run: one reads by address, both write.
      volatile u32 done = 0, after = 0;
      store(11, 70);
      List list, next;
      dispatch(list, cloth_by_address, 11, 12);
      flush(list);
      dispatch(list, cloth, 12, 13);
      release(list, &done, 1);
      wait(next, &done, 1);
      dispatch(next, plain, 13, 14);
      release(next, &after, 1);
      close();
      gpu.SubmitCompute(queue, list);
      gpu.SendCommandSync([] {});
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      const auto waits = table_waits();
      gpu.SendCommandSync([&] {
        (void)cache.FindBuffer(slot(11), 3 * block);
        scheduler.Flush();
      });
      Require(name, "page table", !async || table_waits() == waits + 1,
              "a buffer was replaced beside dispatches that use it");
      gpu.Submit(next);
      open();
      Require(name, "replaced buffer label", reaches(done, 1, Long) && reaches(after, 1, Long),
              "a label was lost");
      check(12, 80, "replaced buffer");
      check(13, 90, "replaced buffer, second dispatch");
      check(14, 91, "graphics work on the replaced buffer");
      finish();
    }
    {
      // A store of the command processor after a flush is a label as well.
      volatile u32 done = 0, beside = 0;
      store(1, 90);
      List list, second;
      dispatch(list, cloth, 1, 15);
      flush(list);
      list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 0, low(&done), high(&done), 5});
      release(second, &beside, 1);
      close();
      const auto signals = stats.async_signals.load();
      gpu.SubmitCompute(queue, list);
      gpu.Submit(second);
      Require(name, "other queue", reaches(beside, 1, Long), "a stopped list held up another queue");
      if (async) {
        // Each of these ends, and the stopped list is tried again.
        for (u32 i = 0; i < 20; ++i) gpu.Submit(second);
        Require(name, "store after a flush", !reaches(done, 5, Short), "a store overtook the dispatches");
      }
      open();
      Require(name, "store", reaches(done, 5, Long), "a stopped list did not go on");
      finish();
      Require(name, "stopped list", stats.async_signals.load() == signals,
              "going on with a stopped list was counted as a held signal");
      check(15, 100, "dispatch before a store");
    }
    {
      // Pages that shaders missed are reported in every frame, also while the compute queue is busy.
      const auto missed = slot(40);
      volatile u32 done = 0;
      store(1, 30);
      List list;
      dispatch(list, cloth, 1, 2);
      release(list, &done, 1);
      gpu.SendCommandSync([&] {
        scheduler.EndRendering();
        scheduler.Current().Handle().fillBuffer(cache.GetFaultBuffer()->Handle(),
                                                BufferCache::PageIndex(missed) / 32 * 4, 4,
                                                1u << (BufferCache::PageIndex(missed) % 32));
        scheduler.Flush();
      });
      const auto recorded = stats.async_dispatches.load();
      close();
      gpu.SubmitCompute(queue, list);
      while (async && stats.async_dispatches.load() == recorded) std::this_thread::yield();
      bool before = true;
      gpu.SendCommandSync([&] {
        before = cache.IsRegionRegistered(missed, 4);
        context.PrepareBda();
        context.RunGarbageCollector();
        scheduler.Flush();
      });
      open();
      Require(name, "missed page label", reaches(done, 1, Long), "a label was lost");
      finish();
      bool after = false;
      gpu.SendCommandSync([&] { after = cache.IsRegionRegistered(missed, 4); });
      Require(name, "missed page", !before && after,
              "a page that a shader missed was not reported beside the compute queue");
    }
    {
      // Two guest queues with such dispatches: the labels of each keep their order.
      volatile u32 label = 0, other = 0;
      store(1, 60);
      store(4, 80);
      List first, second, third;
      dispatch(first, cloth, 1, 2);
      release(first, &label, 1);
      dispatch(second, cloth, 4, 5);
      release(second, &other, 1);
      release(third, &label, 2);
      close();
      gpu.SubmitCompute(queue, first);
      gpu.SendCommandSync([] {});
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      gpu.SubmitCompute(queue + 1, second);
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      gpu.SubmitCompute(queue, third);
      if (async) {
        Require(name, "label order", !reaches(label, 2, Short) && label == 0,
                "a label overtook the dispatches before it");
      }
      open();
      Require(name, "second queue label", reaches(other, 1, Long), "a label was lost");
      finish();
      Require(name, "last label", label == 2, "an older label was stored last");
      check(2, 70, "first queue");
      check(5, 90, "second queue");
    }
    bool cut = false;
    for (u32 round = 0; round < 20 && !cut; ++round) {
      // The submission that CountWork makes right after a run of noted dispatches does not take over
      // what they write: a reader still waits for the compute queue.
      volatile u32 returned = 0;
      store(1, 110 + round);
      finish();
      const auto recorded = stats.async_dispatches.load();
      const auto noted = stats.dispatches_noted.load();
      const auto submits = stats.idle_submits.load();
      List list;
      // Opening the compute buffer submits behind the first. The card has done that once the pipeline of the
      // second, a new shader, is built, so CountWork submits behind the 16 from there on. Only the last one
      // writes what is read. A busy card may not be that far, then another round tries it.
      constexpr u32 Dispatches = 17;
      dispatch(list, cloth, 1, 2);
      dispatch(list, place(adds(11 + round), true), 1, 3);
      for (u32 i = 2; i < Dispatches; ++i) dispatch(list, cloth, 1, i + 1 == Dispatches ? 6 : 2);
      dispatch(list, cloth, 1, 2, 0); // Without groups it is not noted, and ends the run.
      close();
      gpu.SubmitCompute(queue, list);
      while (async && stats.async_dispatches.load() < recorded + Dispatches) std::this_thread::yield();
      u32 value = 0;
      std::jthread reader([&] {
        gpu.WaitForIdle();
        value = read(6);
        returned = 1;
      });
      if (async) {
        Require(name, "readback after a run", !reaches(returned, 1, Short),
                "a readback did not wait for noted dispatches of the compute queue");
      }
      open();
      reader.join();
      cut = stats.dispatches_noted.load() != noted && stats.idle_submits.load() != submits;
      Require(name, "readback of a run", value == 120 + round, "a readback missed the write: " + std::to_string(value));
    }
    Require(name, "noted run", !async || cut, "nothing was submitted right behind a run in 20 rounds");
    {
      // Both queues in turn, handed over at once, with the CPU's bytes changing in between.
      constexpr u32 Rounds = 200;
      std::vector<u32> to_compute(Rounds + 1), to_graphics(Rounds + 1);
      std::vector<List> compute(Rounds), graphics(Rounds);
      store(16, 0);
      for (u32 i = 0; i < Rounds; ++i) {
        if (i != 0) wait(compute[i], &to_compute[i], 1);
        dispatch(compute[i], i % 3u == 0 ? cloth_by_address : cloth, 16, 17);
        release(compute[i], &to_graphics[i], 1);
        wait(graphics[i], &to_graphics[i], 1);
        dispatch(graphics[i], plain, 17, 16);
        release(graphics[i], &to_compute[i + 1], 1);
      }
      for (u32 i = 0; i < Rounds; ++i) {
        gpu.SubmitCompute(queue, compute[i]);
        gpu.Submit(graphics[i]);
      }
      Require(name, "chain", reaches(to_compute[Rounds], 1, Long), "two guest queues lost a label");
      check(16, Rounds * 11u, "chain across both queues");
      for (u32 i = 0; i < 64; ++i) {
        volatile u32 done = 0;
        store(18, i);
        store(20, 1000 + i);
        List list;
        dispatch(list, cloth, 18, 19);
        dispatch(list, cloth_by_address, 20, 21);
        release(list, &done, 1);
        gpu.SubmitCompute(queue, list);
        Require(name, "uploads label", reaches(done, 1, Long), "a label was lost");
        store(18, 5000); // The guest may reuse them now.
        store(20, 5000);
        check(19, i + 10, "uploaded input");
        check(21, 1010 + i, "uploaded input by address");
      }
      finish();
    }

    {
      // The same mixed work on one queue and on two: a chain of long one-group dispatches of the async
      // list, and passes that fill the card, each behind the one before it.
      // The chain goes first: it would wait for passes that were recorded before it.
      volatile u32 begun = 0;
      List chain{KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 0, low(&begun), high(&begun), 1};
      List passes;
      wait(passes, &begun, 1);
      for (u32 i = 0; i < 8; ++i) {
        dispatch(chain, long_cloth, 0, 22);
        flush(chain);
        dispatch(passes, wide, 0, 23, 4096);
        flush(passes);
      }
      const auto measure = [&](bool with_chain, bool with_passes) {
        std::array<double, 9> runs{};
        for (auto &time : runs) {
          finish();
          begun = with_chain ? 0 : 1;
          const auto start = std::chrono::steady_clock::now();
          if (with_chain) gpu.SubmitCompute(queue, chain);
          if (with_passes) gpu.Submit(passes);
          finish();
          time = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }
        std::ranges::sort(runs);
        return runs[runs.size() / 2];
      };
      (void)measure(true, true); // Builds the pipelines and raises the clocks.
      std::printf("[gpu]     %-32s chain %.2f ms, passes %.2f ms, both %.2f ms\n", name,
                  measure(true, false), measure(false, true), measure(true, true));
    }
    {
      // Memory goes away, and the renderer with it, while dispatches still use it.
      store(1, 7);
      List list;
      dispatch(list, cloth, 1, 2);
      close();
      gpu.SubmitCompute(queue, list);
      gpu.SendCommandSync([] {});
      std::jthread later([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        open();
      });
      gpu.WaitForIdle();
      gpu.SendCommandSync([&] {
        CommandProcessor processor(context, 0);
        processor.BufferInit();
        context.UnmapMemory(base, size);
        scheduler.Finish();
      });
    }
    Require(name, "use", async ? stats.async_dispatches.load() > 100 : stats.async_dispatches.load() == 0,
            "dispatches ran on the wrong queue");
    LibKernel::Memory::InstallGpuResources(nullptr);
    context.ShutdownGpu();
    scheduler.GetGpuTimer().Print(stdout, 1.0, 1);
    g_async_compute_shaders = old_shaders;
    m_runtime_context.async_compute = false;
    m_device.destroySemaphore(gate, nullptr);
    Require(name, "release",
            LibKernel::Memory::KernelMunmap(base, size) == 0 &&
                LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
            "guest allocation release failed");
    std::printf("[gpu]     %-32s ok\n", name);
  }
