  // Files and sockets that fill guest pages which the page tracker has closed. The bytes must arrive,
  // and the pages must count as changed: a system call writes past the protection or fails on it.
  void CheckGuestInput() {
    namespace Files = LibKernel::FileSystem;
    constexpr const char *name = "GuestInput";
    constexpr uint64_t page = BufferCache::CACHING_PAGESIZE, size = 3 * page;
    EnsureRuntimeContext();
    int64_t direct = -1;
    void *mapped = nullptr;
    Require(name, "allocation",
            LibKernel::Memory::KernelAllocateDirectMemory(
                0, LibKernel::Memory::KernelGetDirectMemorySize(), size, page, 0, &direct) == 0 &&
                LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x3, 0, direct, page) == 0,
            "guest allocation failed");
    const auto base = reinterpret_cast<uint64_t>(mapped);
    std::memset(mapped, 1, size);
    std::vector<uint8_t> content(size);
    for (size_t i = 0; i < content.size(); ++i) content[i] = static_cast<uint8_t>(i * 31u + (i >> 8u));
    const auto directory = std::filesystem::temp_directory_path() / "kyty_guest_input_test";
    std::filesystem::create_directories(directory);
    {
      std::ofstream output(directory / "data.bin", std::ios::binary | std::ios::trunc);
      output.write(reinterpret_cast<const char *>(content.data()),
                   static_cast<std::streamsize>(content.size()));
    }
    Files::Initialize();
    Files::Mount(directory, "/input");
    const int file = Files::KernelOpen("/input/data.bin", 0, 0);
    Require(name, "open", file >= 0, "the test file did not open");
    {
      RenderContext context(m_runtime_context);
      auto &scheduler = context.GetCommandScheduler();
      auto &cache = context.GetBufferCache();
      HW::Context registers{};
      HW::UserConfig user_config{};
      HW::Shader shaders{};
      scheduler.Begin(registers, user_config, shaders);
      context.InitializeGpu(nullptr);
      LibKernel::Memory::InstallGpuResources(&context);
      // With a hole in the range, the calls cannot open the pages before they read.
      context.MapMemory(base, page);
      context.MapMemory(base + 2 * page, page);
      (void)cache.FindBuffer(base, size);
      uint32_t stamp = 0;
      const auto close = [&] {
        context.PrepareBda();
        stamp = LibKernel::Memory::WatchedPageStamp(base);
        Require(name, "close", stamp != 0 && !cache.IsRegionCpuModified(base, page),
                "the upload did not close the page");
      };
      const auto check = [&](const char *stage, int64_t got, uint64_t expected) {
        Require(name, stage, got == static_cast<int64_t>(expected) &&
                    std::memcmp(mapped, content.data(), expected) == 0,
                "the input did not arrive");
        Require(name, stage, LibKernel::Memory::WatchedPageStamp(base) != stamp &&
                    cache.IsRegionCpuModified(base, TRACKER_PAGE_SIZE),
                "the input changed a closed page unnoticed");
        std::memset(mapped, 1, size);
      };
      close();
      check("read", Files::KernelRead(file, mapped, size), size);
      close();
      check("pread", Files::KernelPread(file, mapped, size, 0), size);
      close();
      const Files::KernelIovec vector{mapped, size};
      check("preadv", Files::KernelPreadv(file, &vector, 1, 0), size);
      // What the guest may not write as a whole takes no byte and does not move the file.
      void *last = reinterpret_cast<void *>(base + 2 * page);
      const auto nowhere = reinterpret_cast<void *>(uint64_t{0x10});
      const auto rejected = [&](const char *stage, void *target, uint64_t length) {
        const Files::KernelIovec vectors[]{{mapped, page}, {target, length}};
        Require(name, stage,
                !LibKernel::Memory::CanGuestWrite(reinterpret_cast<uint64_t>(target), length) &&
                    Files::KernelLseek(file, 100, 0) == 100 &&
                    Files::KernelRead(file, target, length) == 0 && Files::KernelLseek(file, 0, 1) == 100 &&
                    Files::KernelPread(file, target, length, 0) == 0 &&
                    Files::KernelLseek(file, 0, 1) == 100 &&
                    Files::KernelPreadv(file, vectors, 2, 0) == static_cast<int64_t>(page),
                "a read into memory the guest may not write did not fail as before");
      };
      rejected("no memory", nowhere, 100);
      rejected("partly mapped", last, 2 * page);
      std::memset(mapped, 1, size);
      Require(name, "protect", LibKernel::Memory::KernelMprotect(last, page, 0x1) == 0, "mprotect failed");
      rejected("read-only", last, page);
      Require(name, "protect", LibKernel::Memory::KernelMprotect(last, page, 0x3) == 0, "mprotect failed");
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
      // The page closes while the call waits, after Winsock has locked it.
      namespace Net = Libs::Network::Net;
      constexpr uint64_t bytes = 1000;
      for (const int type : {1, 2}) {
        std::array<uint8_t, 16> address{16, 2, 0, 0, 127, 0, 0, 1};
        uint32_t address_size = address.size();
        int reader = Net::Socket(2, type, 0);
        const int writer = Net::Socket(2, type, 0);
        const int buffer_size = 1 << 20;
        Require(name, "sockets", reader >= 0 && writer >= 0 &&
                    Net::Setsockopt(reader, 0xffff, 0x1002, &buffer_size, sizeof(buffer_size)) == 0 &&
                    Net::Bind(reader, address.data(), address_size) == 0 &&
                    Net::Getsockname(reader, address.data(), &address_size) == 0,
                "no loopback socket");
        if (type == 1) {
          const int listener = reader;
          Require(name, "connect", Net::Listen(listener, 1) == 0 &&
                      Net::Connect(writer, address.data(), address_size) == 0,
                  "no loopback connection");
          reader = Net::Accept(listener, nullptr, nullptr);
          Require(name, "accept", reader >= 0 && Net::SocketClose(listener) == 0,
                  "no loopback connection");
        }
        int64_t received = 0;
        {
          std::jthread receiver([&] { received = Net::Recv(reader, mapped, bytes, 0); });
          std::this_thread::sleep_for(std::chrono::milliseconds(200));
          close();
          const auto sent = type == 1 ? Net::Send(writer, content.data(), bytes, 0)
                                      : Net::Sendto(writer, content.data(), bytes, 0,
                                                    address.data(), address_size);
          Require(name, "send", sent == static_cast<int64_t>(bytes), "nothing was sent");
        }
        check(type == 1 ? "stream" : "datagram", received, bytes);
        const auto failed = [&](int64_t result) {
          return result == -1 && *Posix::GetErrorAddr() == Posix::POSIX_EFAULT;
        };
        uint32_t option_size = sizeof(int);
        Require(name, "bad socket buffers", failed(Net::Recv(reader, nowhere, bytes, 0)) &&
                    failed(Net::Getsockopt(reader, 0xffff, 0x1002, nowhere, &option_size)),
                "a socket call into memory the guest may not write did not fail as before");
        if (type == 2) {
          Require(name, "bad datagram buffer",
                  Net::Sendto(writer, content.data(), bytes, 0, address.data(), address_size) ==
                          static_cast<int64_t>(bytes) &&
                      failed(Net::Recv(reader, last, 2 * page, 0) == static_cast<int64_t>(bytes)
                                 ? Net::Recv(reader, nowhere, bytes, 0) : 0),
                  "only waiting bytes need room, and without them the call fails");
        } else {
          // More than one internal buffer in one call, with and without WAITALL, and no wait for more.
          std::vector<uint8_t> sent(200000), got(sent.size() + 1);
          for (size_t i = 0; i < sent.size(); ++i) sent[i] = static_cast<uint8_t>(i * 7u + (i >> 8u));
          for (const auto &[amount, flags] : {std::pair{sent.size(), 0}, std::pair{size_t{65536}, 0},
                                              std::pair{sent.size(), 0x40}}) {
            std::jthread sender([&, count = amount] { (void)Net::Send(writer, sent.data(), count, 0); });
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            const auto length = flags != 0 ? amount : got.size();
            Require(name, "large stream", Net::Recv(reader, got.data(), length, flags) ==
                            static_cast<int64_t>(amount) &&
                        std::equal(sent.begin(), sent.begin() + static_cast<ptrdiff_t>(amount), got.begin()),
                    "one call did not return all that was waiting");
          }
          Require(name, "nothing left", Net::Recv(reader, got.data(), got.size(), 0x80) == -1 &&
                      *Posix::GetErrorAddr() == Posix::POSIX_EWOULDBLOCK,
                  "a call that may not wait did not say so");
        }
        Require(name, "socket close",
                Net::SocketClose(reader) == 0 && Net::SocketClose(writer) == 0, "close failed");
      }
#endif
      context.UnmapMemory(base, page);
      context.UnmapMemory(base + 2 * page, page);
      scheduler.Finish();
      LibKernel::Memory::InstallGpuResources(nullptr);
      context.ShutdownGpu();
    }
    Require(name, "file close", Files::KernelClose(file) == 0, "the test file did not close");
    Files::Shutdown();
    std::filesystem::remove_all(directory);
    Require(name, "release",
            LibKernel::Memory::KernelMunmap(base, size) == 0 &&
                LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
            "guest allocation release failed");
    std::printf("[gpu]     %-32s ok\n", name);
  }
