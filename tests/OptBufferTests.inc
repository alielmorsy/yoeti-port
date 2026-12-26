  // Repeated reads of a cached range skip its lookup, and must stop when the guest writes a page of
  // it, its buffer is replaced or an image appears at its address. Each case reads twice first, so
  // that the lookup is noted.
  void CheckBufferLookups() {
    constexpr const char *name = "BufferLookups";
    constexpr uintptr_t base = 0x0000000205800000ull;
    constexpr uint64_t size = 0x600000;
    EnsureRuntimeContext();
    int64_t physical = -1;
    Require(name, "allocate", LibKernel::Memory::KernelAllocateDirectMemory(
        0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &physical) == 0,
        "buffer lookup allocation failed");
    void *mapped = reinterpret_cast<void *>(base);
    Require(name, "map", LibKernel::Memory::KernelMapDirectMemory(
        &mapped, size, 0x33, 0x10, physical, 0x10000) == 0 && mapped == reinterpret_cast<void *>(base),
        "buffer lookup mapping failed");
    RenderContext context(m_runtime_context);
    context.InitializeGpu(nullptr);
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      context.MapMemory(base, size);
      auto &cache = context.GetBufferCache();
      auto &textures = context.GetTextureCache();
      auto &scheduler = context.GetCommandScheduler();
      constexpr auto never = std::numeric_limits<uint64_t>::max();
      BufferCacheTestAccess::SetGarbageCollectionThresholds(cache, never, never);

      const auto read = [&](uint64_t address, uint64_t bytes, bool texel = false) {
        return cache.ObtainBuffer(address, bytes, false, texel);
      };
      const auto read_twice = [&](uint64_t address, uint64_t bytes, bool texel = false) {
        const auto first = read(address, bytes, texel);
        Require(name, "repeated read", read(address, bytes, texel) == first,
                "the same read gave another buffer or offset");
        return first;
      };
      const auto write = [&](uint64_t address, u32 value) {
        Require(name, "guest write", context.InvalidateMemory(address, sizeof(value)),
                "the written page is not mapped");
        std::memcpy(reinterpret_cast<void *>(address), &value, sizeof(value));
      };
      const auto word = [&](const Libs::Graphics::Buffer &buffer, uint64_t offset) {
        auto readback = CreateHostBuffer(name, sizeof(u32), vk::BufferUsageFlagBits::eTransferDst, {0});
        scheduler.EndRendering();
        const auto command = scheduler.Current().Handle();
        const vk::MemoryBarrier before{.srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
                                       .dstAccessMask = vk::AccessFlagBits::eTransferRead};
        command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                                vk::PipelineStageFlagBits::eTransfer, {}, 1, &before, 0, nullptr, 0,
                                nullptr);
        const vk::BufferCopy copy{offset, 0, sizeof(u32)};
        command.copyBuffer(buffer.Handle(), readback.buffer, 1, &copy);
        const vk::MemoryBarrier after{.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                                      .dstAccessMask = vk::AccessFlagBits::eHostRead};
        command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
                                {}, 1, &after, 0, nullptr, 0, nullptr);
        scheduler.Finish();
        const auto value = ReadBuffer(name, readback, 1)[0];
        DestroyBuffer(&readback);
        return value;
      };

      // Ten tracker pages on both sides of a tracker region's end.
      constexpr uint64_t wide = base + 0x400000 - 0x5000;
      constexpr uint64_t wide_size = 0xa000;
      u32 value = 0x1000;
      for (const uint64_t offset : {0x0ull, 0x2ffcull, 0x4ffcull, 0x5000ull, 0x9ffcull}) {
        const auto [buffer, start] = read_twice(wide, wide_size);
        write(wide + offset, ++value);
        const auto after = read(wide, wide_size);
        Require(name, "guest write noticed",
                after.first == buffer && after.second == start &&
                    !cache.IsRegionCpuModified(wide, wide_size) &&
                    word(*after.first, after.second + offset) == value,
                "a read missed a guest write at offset " + std::to_string(offset));
      }
      (void)read_twice(wide, 0x100);
      write(wide, ++value);
      Require(name, "small range written",
              read(wide, 0x100).first == &cache.GetUtilityBuffer(MemoryUsage::Stream),
              "a small CPU-written range did not come from the stream ring");

      // A larger request joins the buffer into a new one.
      constexpr uint64_t joined = base + 0x10000;
      const auto *before = read_twice(joined, 0x8000).first;
      const auto large = cache.FindBuffer(joined, 0x10000);
      Require(name, "joined buffer",
              &cache.GetBuffer(large) != before && cache.FindBuffer(joined, 0x100) == large &&
                  read(joined, 0x8000).first == &cache.GetBuffer(large),
              "a read used a buffer that was joined into another");

      // Reads keep a buffer from the collector; without them it goes, and is found no more.
      constexpr uint64_t used = base + 0x40000;
      constexpr uint64_t unused = base + 0x60000;
      (void)read_twice(unused, 0x8000);
      for (u32 tick = 0; tick <= 160; ++tick) {
        (void)read_twice(used, 0x8000);
        cache.RunGarbageCollector();
      }
      BufferCacheTestAccess::SetGarbageCollectionThresholds(cache, 0, never);
      cache.RunGarbageCollector();
      BufferCacheTestAccess::SetGarbageCollectionThresholds(cache, never, never);
      Require(name, "collector",
              cache.IsRegionRegistered(used, 0x8000) && !cache.IsRegionRegistered(unused, 0x8000),
              "repeated reads did not keep a buffer, or an unused one stayed");
      const auto again = cache.FindBuffer(unused, 0x100);
      Require(name, "collected buffer",
              again && again == BufferCacheTestAccess::PageOwner(cache, unused),
              "a lookup found a collected buffer");

      (void)read_twice(used, 0x8000);
      context.UnmapMemory(used, 0x8000);
      context.MapMemory(used, 0x8000);
      std::memcpy(reinterpret_cast<void *>(used + 0x4000), &++value, sizeof(value));
      const auto remapped = read(used, 0x8000);
      Require(name, "mapped again", word(*remapped.first, remapped.second + 0x4000) == value,
              "a read missed the contents of memory mapped again");

      // Formatted reads take the texels of an image at their address, each time.
      constexpr uint64_t texels = base + 0x80000;
      (void)read_twice(texels, 0x8000, true);
      auto desc = MakeLinearDesc(texels, 0x4000, vk::Format::eR32Uint, Prospero::BufferFormat::k32UInt,
                                 Prospero::ImageType::kColor2D, {64, 64, 1}, 1, 4, 1);
      const auto image = textures.FindImage(desc);
      (void)textures.FindTexture(image, desc);
      for (u32 round = 0; round < 2; ++round) {
        vk::ClearValue clear{};
        clear.color.uint32[0] = ++value;
        TextureCacheTestAccess::ClearImage(textures, scheduler.Current(), image,
                                           {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}, clear);
        const auto [buffer, start] = read(texels, 0x8000, true);
        Require(name, "image at the address", word(*buffer, start) == value,
                "a formatted read missed what the GPU wrote to the image");
      }

      context.UnmapMemory(base, size);
      scheduler.Finish();
    });
    context.ShutdownGpu();
    Require(name, "release", LibKernel::Memory::KernelCheckedReleaseDirectMemory(physical, size) == 0,
            "buffer lookup release failed");
    std::printf("[gpu]     %-32s ok\n", name);
    CheckFrontCopyStores();
  }

  // Stores the emulator makes itself keep only their own bytes from being uploaded ahead of the
  // command buffer, and a signal counts only if something is recorded that it could be about.
  void CheckFrontCopyStores() {
    constexpr const char *name = "FrontCopyStores";
    constexpr uint64_t base = 0x0000000207b00000ull;
    constexpr uint64_t size = 0x100000, block = 0x8000;
    if (m_transfer_queue == nullptr) {
      std::printf("[gpu]     %-32s skipped: no transfer queue\n", name);
      return;
    }
    const auto saved = std::exchange(g_front_copies, 1);
    int64_t physical = -1;
    void *mapped = reinterpret_cast<void *>(base);
    Require(name, "allocation",
            LibKernel::Memory::KernelAllocateDirectMemory(
                0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &physical) == 0 &&
                LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, physical, 0x10000) == 0 &&
                mapped == reinterpret_cast<void *>(base),
            "guest allocation failed");
    std::memset(mapped, 0, size);
    RenderContext context(m_runtime_context);
    context.InitializeGpu(nullptr);
    LibKernel::Memory::InstallGpuResources(&context);
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      context.MapMemory(base, size);
      auto &cache = context.GetBufferCache();
      auto &scheduler = context.GetCommandScheduler();
      auto &stats = PerfDiag::GetStats();
      const auto slot = [&](u32 index) { return base + index * block; };
      const auto write = [&](u32 index, u32 value) {
        Require(name, "guest write", context.InvalidateMemory(slot(index), sizeof(value)),
                "the written page is not mapped");
        std::memcpy(reinterpret_cast<void *>(slot(index)), &value, sizeof(value));
      };
      const auto bind = [&](u32 index) { return cache.ObtainBuffer(slot(index), block, false); };
      const auto gained = [](std::atomic<uint64_t> &counter, auto &&work) {
        const auto before = counter.load();
        work();
        return counter.load() - before;
      };
      // Records a read of the slot's first word, as a draw or dispatch would.
      auto results = CreateHostBuffer(name, 8 * sizeof(u32), vk::BufferUsageFlagBits::eTransferDst,
                                      std::vector<u32>(8, 0xdeadbeefu));
      const auto read = [&](u32 index, u32 result) {
        const auto [buffer, offset] = bind(index);
        scheduler.EndRendering();
        const auto command = scheduler.Current().Handle();
        const vk::BufferCopy copy{offset, result * sizeof(u32), sizeof(u32)};
        command.copyBuffer(buffer->Handle(), results.buffer, 1, &copy);
        const vk::MemoryBarrier after{.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                                      .dstAccessMask = vk::AccessFlagBits::eHostRead};
        command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
                                {}, 1, &after, 0, nullptr, 0, nullptr);
      };
      for (u32 index = 0; index < 5; ++index) (void)bind(index); // Creates the buffers.

      // With nothing recorded, a signal is about older submissions only.
      scheduler.Finish();
      scheduler.NoteGuestSignal();
      write(0, 1);
      Require(name, "signal first", !scheduler.GuestSignalled() &&
                                        gained(stats.uploads_first, [&] { read(0, 0); }) == 1,
              "a signal before the first command kept an upload in place");
      scheduler.NoteGuestSignal();
      write(0, 2);
      Require(name, "signal after a read", scheduler.GuestSignalled() &&
                                               gained(stats.uploads_after_signal, [&] { read(0, 1); }) == 1,
              "an upload overtook work the guest may know to be done");

      // A fill in the place of a dispatch.
      scheduler.Finish();
      write(1, 3);
      read(1, 2);
      cache.FillBuffer(slot(1), sizeof(u32), 4, false);
      write(2, 5);
      Require(name, "beside a fill", gained(stats.uploads_first, [&] { (void)bind(2); }) == 1,
              "a fill kept the upload of other bytes in place");
      Require(name, "fill", gained(stats.uploads_over_writes, [&] { read(1, 3); }) == 1,
              "filled bytes were uploaded ahead of the commands before the fill");

      // The keys that a color clear leaves in its metadata once it is applied to the image.
      scheduler.Finish();
      read(3, 4); // The metadata of a cleared image, all zero.
      auto cleared = MakeLinearDesc(slot(4), 0x4000, vk::Format::eR8G8B8A8Unorm,
                                    Prospero::BufferFormat::k8_8_8_8UNorm, Prospero::ImageType::kColor2D,
                                    {64, 64, 1}, 1, 4, 1);
      cleared.info.metadata.kind = ImageMetadataKind::Dcc;
      cleared.info.metadata.range = {slot(3), 0x1000};
      (void)context.GetTextureCache().FindImage(cleared);
      u32 key = 0;
      Require(name, "applied clear",
              LibKernel::Memory::TryReadBacking(slot(3), &key, sizeof(key)) && key == 0xffffffffu,
              "the lookup did not apply the clear, so nothing was tested");
      write(2, 6);
      Require(name, "beside a color clear", gained(stats.uploads_first, [&] { (void)bind(2); }) == 1,
              "a color clear kept the upload of other bytes in place");
      Require(name, "color clear", gained(stats.uploads_over_writes, [&] { read(3, 5); }) == 1,
              "the new keys were uploaded ahead of the commands before the clear");

      // The full barrier before a fill or copy also serves the next writer.
      (void)scheduler.Current().Handle();
      cache.FillBuffer(0, sizeof(u32), 0, true);
      Require(name, "one barrier", scheduler.Current().IsSynced() == g_one_barrier,
              "a fill left the command buffer in the wrong state");

      scheduler.Finish();
      const auto words = ReadBuffer(name, results, 6);
      const std::vector<u32> expected{1, 2, 3, 4, 0, 0xffffffffu};
      for (u32 i = 0; i < expected.size(); ++i) {
        Require(name, "contents", words[i] == expected[i],
                "read " + std::to_string(i) + " gave " + std::to_string(words[i]) + " instead of " +
                    std::to_string(expected[i]));
      }
      DestroyBuffer(&results);
      context.UnmapMemory(base, size);
      scheduler.Finish();
    });
    g_front_copies = saved;
    LibKernel::Memory::InstallGpuResources(nullptr);
    context.ShutdownGpu();
    Require(name, "release",
            LibKernel::Memory::KernelMunmap(base, size) == 0 &&
                LibKernel::Memory::KernelReleaseDirectMemory(physical, size) == 0,
            "guest allocation release failed");
    std::printf("[gpu]     %-32s ok\n", name);
  }
