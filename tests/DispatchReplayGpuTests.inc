  // Runs dispatches of the game from a KYTY_DUMP_DISPATCH file twice, as the guest wrote them and
  // with ray queries over host structures, and compares what they store. Game data: local use only.
  struct ReplayDispatch {
    uint64_t hash = 0, frame = 0, args = 0;
    HW::ComputeShaderInfo regs{};
    u32 type = 0, code_size = 0, scratch = 0, mode = 0;
    std::array<u32, 3> groups{};
    std::vector<u32> srt;
    std::array<std::vector<std::vector<u32>>, 3> resources; // Buffers, images, samplers.
    std::vector<std::pair<uint64_t, uint64_t>> pages;       // Guest address, file offset.
  };

  static std::vector<ReplayDispatch> ReadReplay(std::FILE *file) {
    std::vector<ReplayDispatch> result;
    const auto get = [&](auto &value) {
      std::array<u32, (sizeof(value) + 3) / 4> words{};
      const bool ok = std::fread(words.data(), 4, words.size(), file) == words.size();
      std::memcpy(&value, words.data(), sizeof(value));
      return ok;
    };
    const auto list = [&](std::vector<u32> &words) {
      u32 count = 0;
      get(count);
      words.resize(count);
      std::fread(words.data(), 4, count, file);
    };
    ReplayDispatch d;
    while (get(d.hash)) {
      get(d.frame), get(d.regs), get(d.type), get(d.code_size), get(d.scratch), get(d.mode);
      get(d.groups), get(d.args);
      list(d.srt);
      for (auto &kind : d.resources) {
        u32 count = 0;
        get(count);
        kind.resize(count);
        for (auto &words : kind) list(words);
      }
      u32 pages = 0;
      get(pages);
      d.pages.resize(pages);
      for (auto &[address, offset] : d.pages) {
        get(address);
        offset = static_cast<uint64_t>(_ftelli64(file));
        _fseeki64(file, 0x4000, SEEK_CUR);
      }
      result.push_back(std::move(d));
      d = {};
    }
    return result;
  }

  void ReplayDispatches(const char *path) {
    constexpr const char *name = "DispatchReplay";
    constexpr uint64_t Page = 0x4000;
    EnsureRuntimeContext();
    m_runtime_context.robust_buffer_access_enabled = true;
    auto *file = std::fopen(path, "rb");
    Require(name, "file", file != nullptr, "cannot open the dump");
    const auto dispatches = ReadReplay(file);
    std::map<uint64_t, uint64_t> latest; // Page to the file offset it holds now.
    std::set<uint64_t> pages;
    for (const auto &d : dispatches) {
      for (const auto &[address, offset] : d.pages) pages.insert(address);
    }
    std::vector<std::pair<uint64_t, uint64_t>> runs;
    for (const auto page : pages) {
      if (!runs.empty() && runs.back().first + runs.back().second == page) {
        runs.back().second += Page;
      } else {
        runs.emplace_back(page, Page);
      }
    }
    std::printf("[gpu]     %zu dispatches, %zu pages in %zu ranges\n", dispatches.size(),
                pages.size(), runs.size());
    int64_t direct = 0;
    for (const auto &[address, size] : runs) {
      int64_t memory = -1;
      void *mapped = reinterpret_cast<void *>(address);
      const bool ok =
          LibKernel::Memory::KernelAllocateDirectMemory(
              direct, LibKernel::Memory::KernelGetDirectMemorySize(), size, Page, 0, &memory) == 0 &&
          LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, memory, Page) == 0 &&
          reinterpret_cast<uint64_t>(mapped) == address;
      if (!ok) std::printf("[gpu]     range 0x%llx + 0x%llx\n", (unsigned long long)address, (unsigned long long)size);
      Require(name, "mapping", ok, "a guest range could not be mapped at its address");
      direct = memory + static_cast<int64_t>(size);
    }
    std::vector<uint8_t> block(Page);
    const auto load = [&](uint64_t address, uint64_t offset) {
      _fseeki64(file, static_cast<int64_t>(offset), SEEK_SET);
      std::fread(block.data(), 1, Page, file);
      std::memcpy(reinterpret_cast<void *>(address), block.data(), Page);
    };
    const char *patch = std::getenv("REPLAY_PATCH");
    // Buffers by dispatch, then their bytes after it; software first.
    std::array<std::vector<std::map<uint64_t, std::vector<u32>>>, 2> stored;
    for (const bool native : {false, true}) {
      m_runtime_context.ray_query_enabled = native;
      RenderContext context(m_runtime_context);
      context.InitializeGpu(nullptr);
      LibKernel::Memory::InstallGpuResources(&context);
      context.GetGpu().SendCommandSync([&] {
        CommandProcessor processor(context, 0);
        processor.BufferInit();
        auto &scheduler = context.GetCommandScheduler();
        auto &cache = context.GetBufferCache();
        for (const auto &[address, size] : runs) context.MapMemory(address, size);
        latest.clear();
        for (const auto &d : dispatches) {
          for (const auto &[address, offset] : d.pages) {
            load(address, offset);
            latest[address] = offset;
          }
          ShaderMapUserData(d.regs.cs_regs.data_addr,
                            {.type = static_cast<Prospero::ShaderBinaryType>(d.type),
                             .code_size_bytes = d.code_size,
                             .scratch_size_dwords = d.scratch});
          if (patch != nullptr && d.hash == 0xd32c993b8a2f732eull) {
            // The last store gets t, instance, prim record word 1 and u or v of the hit.
            auto *code = reinterpret_cast<u32 *>(d.regs.cs_regs.data_addr);
            const auto move = [](u32 to, u32 from) { return 0x7e000300u | to << 17u | from; };
            code[0xdb0 / 4] = move(0, 37);
            code[0xdb4 / 4] = move(1, 47);
            code[0xdc0 / 4] = move(2, 56);
            code[0xdc4 / 4] = move(3, patch[0] == 'v' ? 26 : 25);
            ShaderMapUserData(d.regs.cs_regs.data_addr,
                              {.type = static_cast<Prospero::ShaderBinaryType>(d.type),
                               .code_size_bytes = d.code_size,
                               .scratch_size_dwords = d.scratch});
          }
          if (std::getenv("REPLAY_ALPHA") != nullptr) {
            // The game writes its atlas on the GPU as an image, which the dump lacks: spots of noise
            // for the alpha test instead.
            for (const auto &words : d.resources[1]) {
              const auto base = (words[0] | uint64_t{words[1] & 0xffu} << 32u) << 8u;
              // One byte a texel; the BVH lies right behind it.
              const uint64_t size = uint64_t{((words[1] >> 30u) | (words[2] & 0xfffu) << 2u) + 1u} *
                                    (((words[2] >> 14u) & 0x3fffu) + 1u);
              for (uint64_t at = 0; at < size; at += 8) {
                if (latest.contains((base + at) / Page * Page)) {
                  *reinterpret_cast<uint64_t *>(base + at) = (at >> 3u) * 0x9e3779b97f4a7c15ull >> 63u
                                                                 ? ~uint64_t{0}
                                                                 : uint64_t{0};
                }
              }
            }
          }
          for (const auto &[address, size] : runs) (void)cache.ObtainBuffer(address, size, false);
          auto &shaders = processor.GetShCtx();
          shaders.SetCsShader(d.regs.cs_regs);
          for (u32 i = 0; i < HW::UserSgprInfo::SGPRS_MAX; ++i) {
            shaders.SetCsUserSgpr(i, d.regs.cs_user_sgpr.value[i]);
          }
          double best = 1e9, last = 0;
          const u32 rounds = native ? 24 : 6;
          // The shader stores over its own ray list: every round starts from the game's bytes, kept
          // in a copy on the GPU. The direct buffers come before the entries of tables.
          struct Kept {
            uint64_t address, size, offset;
          };
          std::vector<Kept> kept;
          uint64_t kept_size = 0;
          for (size_t index = 0; index < std::min<size_t>(d.resources[0].size(), 16); ++index) {
            ShaderBufferResource buffer{};
            std::copy_n(d.resources[0][index].begin(), 4, buffer.fields);
            const auto begin = buffer.Base48() / 4 * 4, size = (buffer.GetSize() + 3) / 4 * 4;
            const bool known = std::ranges::any_of(kept, [&](const Kept &k) { return k.address == begin; });
            if (size == 0 || size > (64u << 20u) || known || !latest.contains(begin / Page * Page)) continue;
            kept.push_back({begin, size, kept_size});
            kept_size += size;
          }
          Libs::Graphics::Buffer copies(m_runtime_context, scheduler, MemoryUsage::DeviceLocal, 0,
                        vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst,
                        std::max<uint64_t>(kept_size, 4));
          const auto copy = [&](bool restore) {
            for (const auto &k : kept) {
              const auto [buffer, offset] = cache.ObtainBuffer(k.address, k.size, false);
              scheduler.EndRendering();
              const auto command = scheduler.Current().Handle();
              const vk::MemoryBarrier all{
                  .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
                  .dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite};
              const auto barrier = [&] {
                command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                                        vk::PipelineStageFlagBits::eAllCommands, {}, 1, &all, 0, nullptr,
                                        0, nullptr);
              };
              barrier();
              const vk::BufferCopy region{restore ? k.offset : offset, restore ? offset : k.offset, k.size};
              command.copyBuffer(restore ? copies.Handle() : buffer->Handle(),
                                 restore ? buffer->Handle() : copies.Handle(), 1, &region);
              barrier();
            }
          };
          copy(false);
          for (u32 round = 0; round < rounds; ++round) {
            if (round != 0) copy(true);
            scheduler.Finish();
            // The last rounds hold back structures, as for instances the scene just got.
            if (native && round + 6 >= rounds) {
              const auto *held = std::getenv("REPLAY_HOLD");
              RayTracingTestAccess::HoldBack(*context.GetRayTracing(),
                                             held != nullptr ? std::strtoul(held, nullptr, 10) : 0);
              best = round + 6 == rounds ? 1e9 : best;
            }
            const auto start = std::chrono::steady_clock::now();
            if (d.args != 0) {
              processor.DispatchIndirect(d.args, d.mode);
            } else {
              processor.DispatchDirect(d.groups[0], d.groups[1], d.groups[2], d.mode);
            }
            scheduler.Finish();
            last = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            best = std::min(best, last);
            cache.ProcessFaultBuffer();
          }
          std::printf("[gpu]     0x%016llx frame %llu %s: best %.2f ms, last %.2f ms (CPU wait)\n",
                      (unsigned long long)d.hash, (unsigned long long)d.frame,
                      native ? "ray query" : "software", best, last);
          if (native) {
            const auto left = RayTracingTestAccess::Left(*context.GetRayTracing());
            std::printf("[gpu]     last readbacks: traced %llu, partly %llu, walked %llu, instances left "
                        "%llu, new %llu, changed %llu\n", (unsigned long long)left[0],
                        (unsigned long long)left[1], (unsigned long long)left[2],
                        (unsigned long long)left[3], (unsigned long long)left[4],
                        (unsigned long long)left[5]);
            RayTracingTestAccess::HoldBack(*context.GetRayTracing(), 0);
          }
          if (native && d.hash == 0xd32c993b8a2f732eull) {
            double mirror = 1e9;
            for (u32 round = 0; round < 8; ++round) {
              const auto start = std::chrono::steady_clock::now();
              (void)context.GetRayTracing()->Prepare(d.srt[12] | uint64_t{d.srt[13]} << 32u);
              scheduler.Finish();
              mirror = std::min(mirror, std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - start).count());
            }
            const auto sizes = RayTracingTestAccess::Bytes(*context.GetRayTracing());
            std::printf("[gpu]     structures alone: best %.2f ms; MB: triangles %.1f, BLAS %.1f, TLAS "
                        "%.1f, instances %.1f, scratch %.1f\n", mirror, sizes[0] / 1e6, sizes[1] / 1e6,
                        sizes[2] / 1e6, sizes[3] / 1e6, sizes[4] / 1e6);
          }
          auto &outputs = stored[native].emplace_back();
          for (const auto &words : d.resources[0]) {
            ShaderBufferResource buffer{};
            std::copy_n(words.begin(), 4, buffer.fields);
            const auto size = buffer.GetSize() / 4 * 4;
            if (size == 0 || size > (64u << 20u) || !cache.HasGpuDirtyBytes(buffer.Base48(), size)) continue;
            cache.ReadMemory(buffer.Base48(), size);
            std::vector<u32> bytes(size / 4);
            if (LibKernel::Memory::TryReadBacking(buffer.Base48(), bytes.data(), size)) {
              outputs[buffer.Base48()] = std::move(bytes);
            }
          }
          std::fflush(stdout);
        }
        for (const auto &[address, size] : runs) context.UnmapMemory(address, size);
        scheduler.Finish();
      });
      LibKernel::Memory::InstallGpuResources(nullptr);
      context.ShutdownGpu();
      m_runtime_context.ray_query_enabled = false;
    }
    const char *out = std::getenv("REPLAY_OUT");
    for (size_t i = 0; i < dispatches.size(); ++i) {
      for (const auto &[address, software] : stored[0][i]) {
        const auto found = stored[1][i].find(address);
        const auto same = found != stored[1][i].end() && found->second == software;
        std::printf("[gpu]     dispatch %zu 0x%016llx buffer 0x%llx, %zu words: %s\n", i,
                    (unsigned long long)dispatches[i].hash, (unsigned long long)address,
                    software.size(), same ? "same" : "DIFFERENT");
        if (out == nullptr || found == stored[1][i].end()) continue;
        for (const bool native : {false, true}) {
          const auto &words = native ? found->second : software;
          const auto target = std::string(out) + "/" + std::to_string(i) + "_" +
                              std::to_string(address) + (native ? "_rq.bin" : "_sw.bin");
          if (auto *f = std::fopen(target.c_str(), "wb")) {
            std::fwrite(words.data(), 4, words.size(), f);
            std::fclose(f);
          }
        }
      }
    }
    std::fclose(file);
  }
