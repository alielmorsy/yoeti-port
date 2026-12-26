  // Image heap changes find the elements of an image and the slots of an element without a scan:
  // both lists must stay complete while descriptors, tables and images come, move and go.
  void CheckImageHeapChanges() {
    constexpr const char *name = "ImageHeapChanges";
    constexpr uintptr_t base = 0x0000000206800000ull;
    constexpr uint64_t allocation_size = 0x200000;
    constexpr uint64_t table = base + 0x100000;
    constexpr uint64_t second_table = base + 0x140000;
    constexpr uint64_t moved_table = base + 0x180000;
    constexpr uint64_t table_size = 0x10000;
    namespace IR = ShaderRecompiler::IR;
    using Format = Prospero::BufferFormat;
    using Words = std::array<uint32_t, 8>;
    EnsureRuntimeContext();
    int64_t direct_offset = -1;
    void *mapped = reinterpret_cast<void *>(base);
    Require(name, "direct mapping",
            Libs::LibKernel::Memory::KernelAllocateDirectMemory(
                0, Libs::LibKernel::Memory::KernelGetDirectMemorySize(),
                allocation_size, allocation_size, 0, &direct_offset) == 0 &&
                Libs::LibKernel::Memory::KernelMapDirectMemory(
                    &mapped, allocation_size, 0x3, 0x10, direct_offset,
                    allocation_size) == 0 &&
                mapped == reinterpret_cast<void *>(base),
            "image heap mapping failed");
    std::memset(mapped, 0, allocation_size);
    const auto texture = [](uint32_t index) { return base + 0x10000u + index * 0x1000u; };
    // A 4x4 linear 2D texture per index.
    const auto descriptor = [&](uint32_t index, uint32_t swizzle = DstSel(4, 5, 6, 7)) {
      Words words{};
      words[0] = static_cast<uint32_t>(texture(index) >> 8u);
      words[1] = static_cast<uint32_t>(texture(index) >> 40u) |
                 (static_cast<uint32_t>(Format::k8_8_8_8UNorm) << 20u);
      words[2] = 3u | (3u << 14u);
      words[3] = swizzle | (static_cast<uint32_t>(Prospero::ImageType::kColor2D) << 28u);
      return words;
    };
    const auto put = [&](uint64_t address, uint64_t probe, const Words &words) {
      std::memcpy(reinterpret_cast<void *>(address + probe * 32u), words.data(), sizeof(words));
    };
    // Texture 0 at three probes of both tables, texture 1 in between, texture 2 once.
    for (const auto address : {table, second_table}) {
      for (const uint64_t probe : {0u, 3u, 9u}) put(address, probe, descriptor(0));
      put(address, 4, descriptor(1));
    }
    put(table, 6, descriptor(2));
    {
      RenderContext context(m_runtime_context);
      auto &scheduler = context.GetCommandScheduler();
      HW::Context registers{};
      HW::UserConfig user_config{};
      HW::Shader shaders{};
      scheduler.Begin(registers, user_config, shaders);
      context.MapMemory(base, allocation_size);
      auto &heap = context.GetImageHeap();
      auto &executor = context.GetRenderExecutor();
      auto &textures = context.GetTextureCache();
      auto &device = context.GetGraphics().device;
      const vk::DescriptorSetLayoutCreateInfo empty_info{};
      vk::DescriptorSetLayout empty = nullptr;
      vk::PipelineLayout layout = nullptr;
      Require(name, "set 0 layout",
              device.createDescriptorSetLayout(&empty_info, nullptr, &empty) ==
                  vk::Result::eSuccess,
              "could not create the set 0 layout");
      const std::array set_layouts{empty, context.GetGraphics().image_heap_layout};
      vk::PipelineLayoutCreateInfo layout_info{};
      layout_info.setLayoutCount = 2;
      layout_info.pSetLayouts = set_layouts.data();
      Require(name, "pipeline layout",
              device.createPipelineLayout(&layout_info, nullptr, &layout) == vk::Result::eSuccess,
              "could not create a pipeline layout with the heap set");

      IR::ImageResource sampled{};
      sampled.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
      sampled.unfiltered_access_only = false;
      auto unfiltered = sampled;
      unfiltered.unfiltered_access_only = true;
      IR::ImageHeapView view{};
      const auto acquire = [&](const IR::ImageResource &root, uint64_t address,
                               uint64_t size = table_size) {
        return heap.Acquire({address, size, 32u, 0u, size / 32u, &root}, view);
      };
      // Each selected element lists as many slots as select it, each once, and those do.
      const auto complete = [&] {
        for (uint32_t index = 1; index < ImageHeapTestAccess::ElementCount(heap); ++index) {
          const auto &element = ImageHeapTestAccess::Element(heap, index);
          uint32_t places = 0;
          auto place = element.first;
          auto previous = decltype(place){};
          while (place.view != nullptr && places <= element.refs) {
            const auto &link = place.view->links[place.probe];
            const auto slot = (place.view->first + place.probe * place.view->step) / 4u;
            if (&ImageHeapTestAccess::Element(heap, place.view->slots[slot]) != &element ||
                link.previous.view != previous.view || link.previous.probe != previous.probe) {
              return false;
            }
            previous = place;
            place = link.next;
            ++places;
          }
          if (places != element.refs) return false;
        }
        return true;
      };
      const auto draw = [&] {
        heap.Rebind(executor);
        heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout);
        scheduler.Finish();
        heap.BeginDraw();
        Require(name, "complete lists", complete(), "an element's list of slots is wrong");
      };
      const auto write = [&](uint64_t address, uint64_t probe, const Words &words) {
        address += probe * 32u;
        Libs::LibKernel::Memory::WriteBacking(address, words.data(), sizeof(words));
        Require(name, "table write", context.InvalidateMemory(address, sizeof(words)),
                "the table was not mapped");
      };
      // Whether all the slots select one element whose registered image is not `old`.
      const auto renewed = [&](std::initializer_list<uint32_t> slots, ImageId old) {
        const auto image = ImageHeapTestAccess::ImageOf(heap, *slots.begin());
        return image && textures.GetImage(image).registered && image != old &&
               std::ranges::all_of(slots, [&](uint32_t slot) { return slot == *slots.begin(); });
      };

      Require(name, "tables",
              acquire(sampled, table) && acquire(unfiltered, table) && acquire(sampled, second_table),
              "a table was declined");
      draw();
      const auto &views = ImageHeapTestAccess::Views(heap);
      const auto &filtered = views[0]->slots;
      const auto &idle = views[1]->slots;
      const auto &second = ImageHeapTestAccess::Slots(heap, 1u);
      Require(name, "shared element",
              ImageHeapTestAccess::Element(heap, filtered[0]).refs == 9u && filtered[0] == idle[72] &&
                  filtered[0] == second[24],
              "equal descriptors did not share an element");

      // A freed image: all slots of its element move, in all views and tables, and no others.
      auto image = ImageHeapTestAccess::ImageOf(heap, filtered[0]);
      auto other = filtered[32];
      auto before = filtered[0];
      textures.UnmapMemory(texture(0), 0x1000u);
      Require(name, "freed", acquire(sampled, table), "the view was declined");
      draw();
      Require(name, "freed image",
              filtered[0] != before &&
                  renewed({filtered[0], filtered[24], filtered[72], idle[0], idle[24], idle[72],
                           second[0], second[24], second[72]}, image) &&
                  filtered[32] == other && idle[32] == other && second[32] == other,
              "a slot kept the element of a freed image or an unchanged one moved");

      // Descriptors that take the place of others, first, middle and last of their list.
      write(table, 3, descriptor(1));
      write(table, 5, descriptor(0));
      write(table, 0, {});
      write(second_table, 9, descriptor(1));
      Require(name, "changed tables",
              acquire(sampled, table) && acquire(sampled, second_table), "a table was declined");
      draw();
      image = ImageHeapTestAccess::ImageOf(heap, filtered[32]);
      before = filtered[40];
      textures.UnmapMemory(texture(1), 0x1000u);
      Require(name, "freed after changes", acquire(unfiltered, table), "the view was declined");
      draw();
      Require(name, "changed slots",
              renewed({filtered[24], filtered[32], idle[24], idle[32], second[32], second[72]}, image) &&
                  filtered[0] == 0u && idle[0] == 0u && filtered[40] == before &&
                  idle[40] == before && second[0] == before,
              "a changed table's slots were not all found or an old one was");

      // A rewritten table with few changes far apart looks up only those: not what lies between.
      const auto moves = std::exchange(g_heap_moves, 0);
      const auto probed = ImageHeapTestAccess::Probed(heap);
      const auto kept = filtered[40];
      std::vector<uint8_t> rewritten(table_size);
      std::memcpy(rewritten.data(), reinterpret_cast<void *>(table), table_size);
      const auto rewrite = [&](const Words &words) {
        for (const uint64_t probe : {1u, 1000u, 2047u})
          std::memcpy(rewritten.data() + probe * 32u, words.data(), sizeof(words));
        Libs::LibKernel::Memory::WriteBacking(table, rewritten.data(), table_size);
        Require(name, "table rewrite",
                context.InvalidateMemory(table, table_size) && acquire(sampled, table) &&
                    acquire(unfiltered, table),
                "the table was not mapped or declined");
        draw();
      };
      rewrite(descriptor(3));
      Require(name, "rewritten table",
              ImageHeapTestAccess::ImageOf(heap, filtered[8]) && filtered[8000] == filtered[8] &&
                  filtered[16376] == filtered[8] && idle[8] == filtered[8] &&
                  idle[8000] == filtered[8] && idle[16376] == filtered[8] && filtered[40] == kept,
              "a slot far from the others was missed or an unchanged one moved");
      g_heap_moves = 2; // Also compares all slots.
      rewrite({});
      Require(name, "restored table",
              filtered[8] == 0u && filtered[8000] == 0u && filtered[16376] == 0u &&
                  idle[8] == 0u && idle[8000] == 0u && idle[16376] == 0u && filtered[40] == kept,
              "a removed descriptor kept its slot");
      Require(name, "few lookups",
              ImageHeapTestAccess::Probed(heap) - probed <= 2u * 2u * 3u * 5u &&
                  ImageHeapTestAccess::WrongSlots(heap) == 0u,
              "unchanged descriptors were looked up again, or a slot is wrong");
      g_heap_moves = moves;

      // One image behind two elements.
      write(table, 7, descriptor(1, DstSel(5, 4, 6, 7)));
      Require(name, "second binding", acquire(sampled, table), "the view was declined");
      draw();
      image = ImageHeapTestAccess::ImageOf(heap, filtered[56]);
      before = filtered[56];
      other = filtered[32];
      Require(name, "shared image",
              image && before != other && ImageHeapTestAccess::ImageOf(heap, other) == image,
              "two bindings of one image did not share it");
      textures.UnmapMemory(texture(1), 0x1000u);
      Require(name, "freed shared image", acquire(sampled, table), "the view was declined");
      draw();
      Require(name, "both bindings",
              filtered[56] != before && filtered[32] != other &&
                  renewed({filtered[56]}, {}) && renewed({filtered[32], second[32]}, {}) &&
                  ImageHeapTestAccess::ImageOf(heap, filtered[56]) ==
                      ImageHeapTestAccess::ImageOf(heap, filtered[32]),
              "only one element of a freed image was renewed");

      // Texture 2's element leaves, another descriptor takes its index, and texture 2 comes back
      // with the same image. Freeing that must leave the element at the old index alone.
      const auto reused = filtered[48];
      image = ImageHeapTestAccess::ImageOf(heap, reused);
      write(table, 6, {});
      Require(name, "released element",
              acquire(sampled, table) && acquire(unfiltered, table), "the view was declined");
      draw();
      for (uint32_t probe = 20; probe < 40u && filtered[(probe - 1u) * 8u] != reused; ++probe) {
        write(table, probe, descriptor(probe));
        Require(name, "new element", acquire(sampled, table), "the view was declined");
        draw();
      }
      const auto taken = static_cast<size_t>(std::ranges::find(filtered, reused) - filtered.begin());
      Require(name, "reused index", taken < filtered.size(), "a released element was not used again");
      write(table, 6, descriptor(2));
      Require(name, "returned descriptor", acquire(sampled, table), "the view was declined");
      draw();
      before = filtered[48];
      Require(name, "kept image",
              before != reused && ImageHeapTestAccess::ImageOf(heap, before) == image,
              "a returned descriptor did not find its image");
      textures.UnmapMemory(texture(2), 0x1000u);
      Require(name, "freed again", acquire(sampled, table), "the view was declined");
      draw();
      Require(name, "old index", filtered[48] != before && filtered[taken] == reused,
              "a freed image renewed the element that took over an index of its former one");

      // The table grows and shrinks: slots past the end leave their lists.
      write(table, table_size / 32u + 2u, descriptor(0));
      Require(name, "grown table", acquire(sampled, table, table_size * 2u), "the table was declined");
      draw();
      before = filtered[40];
      Require(name, "grown slot", filtered[table_size / 4u + 16u] == before,
              "a grown table missed its new descriptor");
      textures.UnmapMemory(texture(0), 0x1000u);
      Require(name, "freed in grown table", acquire(sampled, table, table_size * 2u),
              "the table was declined");
      draw();
      Require(name, "grown table's slots",
              filtered[40] != before &&
                  renewed({filtered[40], filtered[table_size / 4u + 16u], idle[40], second[0]}, {}),
              "a slot of a grown table was not found");
      Require(name, "shrunk table", acquire(sampled, table), "the table was declined");
      draw();
      before = filtered[40];
      textures.UnmapMemory(texture(0), 0x1000u);
      Require(name, "freed in shrunk table", acquire(sampled, table), "the table was declined");
      draw();
      Require(name, "shrunk table's slots",
              filtered[40] != before && renewed({filtered[40], idle[40], second[0], second[24]}, {}),
              "a shrunk table lost a slot");

      // A copy that idled a frame moves to a new base with its slots.
      heap.RunGarbageCollector();
      heap.BeginDraw();
      Require(name, "only the first table", acquire(sampled, table), "the table was declined");
      draw();
      heap.RunGarbageCollector();
      heap.BeginDraw();
      std::memcpy(reinterpret_cast<void *>(moved_table), reinterpret_cast<void *>(second_table),
                  table_size);
      Require(name, "moved table",
              acquire(sampled, moved_table) && ImageHeapTestAccess::MemoryCount(heap) == 2u,
              "a republished table did not take over its idle copy");
      draw();
      before = filtered[40];
      textures.UnmapMemory(texture(0), 0x1000u);
      Require(name, "freed after a move", acquire(sampled, table), "the table was declined");
      draw();
      Require(name, "moved table's slots",
              filtered[40] != before && renewed({filtered[40], idle[40], second[0], second[24]}, {}),
              "a moved table's slot was not found");

      // An unmapped texture's slots turn to null in all tables and stay so.
      other = filtered[32];
      context.UnmapMemory(texture(0), 0x1000u);
      context.MapMemory(texture(0), 0x1000u);
      Require(name, "buried slots",
              complete() && filtered[40] == 0u && filtered[72] == 0u && idle[40] == 0u &&
                  second[0] == 0u && second[24] == 0u && filtered[32] == other && second[32] == other,
              "an unmapped texture kept a slot or took another one's");
      heap.BeginDraw();
      Require(name, "after the burial",
              acquire(sampled, table) && acquire(sampled, moved_table), "a table was declined");
      draw();
      Require(name, "dead slots", filtered[40] == 0u && second[0] == 0u,
              "an unmapped texture's descriptor was resolved again");

      // A table that leaves takes its slots out of lists the other table's slots stay in.
      heap.UnmapMemory(moved_table, table_size);
      Require(name, "dropped table",
              ImageHeapTestAccess::MemoryCount(heap) == 1u && complete() && filtered[32] == other,
              "a dropped table left slots in an element's list");
      textures.UnmapMemory(texture(1), 0x1000u);
      Require(name, "freed after a drop", acquire(sampled, table), "the table was declined");
      draw();
      Require(name, "remaining slots",
              filtered[32] != other && renewed({filtered[24], filtered[32], idle[24], idle[32]}, {}),
              "a remaining table's slot was not found");

      // A full heap waits for the GPU and uses the elements again that the same table just released.
      constexpr uint32_t many = 90;
      bool filled = false;
      for (const uint32_t first : {50u, 140u, 50u}) {
        for (uint32_t i = 0; i < many; ++i) write(second_table, 100u + i, descriptor(first + i));
        Require(name, "full heap", acquire(sampled, second_table), "a table was declined");
        draw();
        if (!filled) ImageHeapTestAccess::Fill(heap);
        filled = true;
        const auto &slots = ImageHeapTestAccess::Slots(heap, 1u);
        for (uint32_t i = 0; i < many; ++i) {
          const auto slot = slots[(100u + i) * 8u];
          Require(name, "elements used again",
                  ImageHeapTestAccess::ImageOf(heap, slot) &&
                      ImageHeapTestAccess::Element(heap, slot).key.value.dwords == descriptor(first + i) &&
                      ImageHeapTestAccess::ElementCount(heap) <= ImageHeapTestAccess::Capacity(heap),
                  "a full heap grew, or a slot selects another descriptor's image");
        }
      }

      context.UnmapMemory(base, allocation_size);
      scheduler.Finish();
      device.destroyPipelineLayout(layout, nullptr);
      device.destroyDescriptorSetLayout(empty, nullptr);
    }
    Require(name, "release",
            Libs::LibKernel::Memory::KernelMunmap(base, allocation_size) == 0 &&
                Libs::LibKernel::Memory::KernelReleaseDirectMemory(direct_offset,
                                                                   allocation_size) == 0,
            "image heap release failed");
    std::printf("[host]    %-32s ok\n", name);
  }
