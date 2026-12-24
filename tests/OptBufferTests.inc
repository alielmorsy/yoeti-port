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
  }
