  // What a compute queue beside the graphics queue gains on this GPU. Prints times and requires only
  // that all work completes: on one queue each load waits for the one before it, as the emulator's
  // barriers make it, on two they may run side by side.
  void CheckAsyncQueueOverlap() {
    constexpr const char *name = "AsyncQueueOverlap";
    if (m_compute_queue_family == UINT32_MAX) {
      std::printf("[gpu]     %-32s skipped, no compute-only queue family\n", name);
      return;
    }
    constexpr u32 Width = 2560, Height = 1440;
    constexpr double LoadMs = 4.0; // About what the game's long one-group dispatches take.
    enum Load : u32 { Draw, Wide, OneGroup, SmallDraw };
    constexpr std::array load_names{"full-screen draws", "wide dispatches", "one-group dispatches",
                                    "draws of 1/64 of the screen"};
    std::array<u32, 4> steps{16, 16, 4000, 16};

    const auto stages = vk::ShaderStageFlagBits::eCompute | vk::ShaderStageFlagBits::eFragment;
    const vk::DescriptorSetLayoutBinding binding{0, vk::DescriptorType::eStorageBuffer, 1, stages};
    vk::DescriptorSetLayoutCreateInfo descriptors{};
    descriptors.flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
    descriptors.bindingCount = 1;
    descriptors.pBindings = &binding;
    vk::DescriptorSetLayout descriptor_layout = nullptr;
    RequireVk(name, "descriptors",
              m_device.createDescriptorSetLayout(&descriptors, nullptr, &descriptor_layout),
              "vkCreateDescriptorSetLayout");
    const vk::PushConstantRange push{stages, 0, sizeof(u32)};
    vk::PipelineLayoutCreateInfo layout_info{};
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &descriptor_layout;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    vk::PipelineLayout layout = nullptr;
    RequireVk(name, "layout", m_device.createPipelineLayout(&layout_info, nullptr, &layout),
              "vkCreatePipelineLayout");

    const auto walk = CompileSPV(GPU_TEST_QUEUE_WALK_SPV, m_device);
    const auto vertex = CompileSPV(GPU_BLIT_FS_TRIANGLE_SPV, m_device);
    const auto fragment = CompileSPV(GPU_TEST_QUEUE_DRAW_SPV, m_device);
    vk::ComputePipelineCreateInfo compute_info{};
    compute_info.stage.stage = vk::ShaderStageFlagBits::eCompute;
    compute_info.stage.module = walk;
    compute_info.stage.pName = "main";
    compute_info.layout = layout;
    vk::Pipeline compute_pipeline = nullptr;
    RequireVk(name, "pipeline",
              m_device.createComputePipelines(nullptr, 1, &compute_info, nullptr, &compute_pipeline),
              "vkCreateComputePipelines");
    std::array<vk::PipelineShaderStageCreateInfo, 2> draw_stages{};
    draw_stages[0].stage = vk::ShaderStageFlagBits::eVertex;
    draw_stages[0].module = vertex;
    draw_stages[0].pName = "main";
    draw_stages[1].stage = vk::ShaderStageFlagBits::eFragment;
    draw_stages[1].module = fragment;
    draw_stages[1].pName = "main";
    vk::PipelineVertexInputStateCreateInfo vertex_input{};
    vk::PipelineInputAssemblyStateCreateInfo assembly{};
    assembly.topology = vk::PrimitiveTopology::eTriangleList;
    const vk::Viewport viewport{0.0f, 0.0f, float(Width), float(Height), 0.0f, 1.0f};
    const vk::Rect2D scissor{{0, 0}, {Width, Height}};
    vk::PipelineViewportStateCreateInfo viewport_state{};
    viewport_state.viewportCount = 1;
    viewport_state.pViewports = &viewport;
    viewport_state.scissorCount = 1;
    viewport_state.pScissors = &scissor;
    vk::PipelineRasterizationStateCreateInfo rasterization{};
    rasterization.lineWidth = 1.0f;
    vk::PipelineMultisampleStateCreateInfo multisample{};
    vk::PipelineColorBlendAttachmentState attachment{};
    attachment.colorWriteMask =
        vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
        vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
    vk::PipelineColorBlendStateCreateInfo blend{};
    blend.attachmentCount = 1;
    blend.pAttachments = &attachment;
    const auto target_format = vk::Format::eR8G8B8A8Unorm;
    vk::PipelineRenderingCreateInfo rendering_format{};
    rendering_format.colorAttachmentCount = 1;
    rendering_format.pColorAttachmentFormats = &target_format;
    vk::GraphicsPipelineCreateInfo draw_info{};
    draw_info.pNext = &rendering_format;
    draw_info.stageCount = static_cast<u32>(draw_stages.size());
    draw_info.pStages = draw_stages.data();
    draw_info.pVertexInputState = &vertex_input;
    draw_info.pInputAssemblyState = &assembly;
    draw_info.pViewportState = &viewport_state;
    draw_info.pRasterizationState = &rasterization;
    draw_info.pMultisampleState = &multisample;
    draw_info.pColorBlendState = &blend;
    const auto dynamic_scissor = vk::DynamicState::eScissor;
    vk::PipelineDynamicStateCreateInfo dynamic{};
    dynamic.dynamicStateCount = 1;
    dynamic.pDynamicStates = &dynamic_scissor;
    draw_info.pDynamicState = &dynamic;
    draw_info.layout = layout;
    vk::Pipeline draw_pipeline = nullptr;
    RequireVk(name, "pipeline",
              m_device.createGraphicsPipelines(nullptr, 1, &draw_info, nullptr, &draw_pipeline),
              "vkCreateGraphicsPipelines");
    auto target = CreateImage2D(name, Width, Height, target_format,
                                vk::ImageUsageFlagBits::eColorAttachment, {}, 1,
                                vk::ImageLayout::eTransferSrcOptimal);
    // One per side, so that the queues share no memory. The words read are never initialized: any
    // value makes a walk of the same length.
    std::array<Buffer, 2> words;
    for (auto &buffer : words) {
      buffer = CreateDeviceBuffer(name, (65536 + 1024) * sizeof(u32),
                                  vk::BufferUsageFlagBits::eStorageBuffer);
    }

    struct Host {
      vk::Queue queue;
      vk::CommandPool pool;
    };
    std::array<Host, 2> hosts{};
    hosts[0].queue = m_queue;
    m_device.getQueue(m_compute_queue_family, 0, &hosts[1].queue);
    for (u32 i = 0; i < hosts.size(); ++i) {
      vk::CommandPoolCreateInfo pool_info{};
      pool_info.queueFamilyIndex = i == 0 ? m_queue_family : m_compute_queue_family;
      RequireVk(name, "pool", m_device.createCommandPool(&pool_info, nullptr, &hosts[i].pool),
                "vkCreateCommandPool");
    }
    std::array<vk::Fence, 2> fences{};
    for (auto &fence : fences) {
      const vk::FenceCreateInfo fence_info{};
      RequireVk(name, "fence", m_device.createFence(&fence_info, nullptr, &fence), "vkCreateFence");
    }

    const auto barrier = [](vk::CommandBuffer cmd) {
      vk::MemoryBarrier memory{};
      memory.srcAccessMask = vk::AccessFlagBits::eMemoryWrite;
      memory.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
      cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                          vk::PipelineStageFlagBits::eAllCommands, {}, 1, &memory, 0, nullptr, 0,
                          nullptr);
    };
    // The buffers are submitted again and again, but never while they still run.
    const auto record = [&](const Host &host, u32 load, u32 side, u32 count, u32 passes = 1) {
      vk::CommandBufferAllocateInfo allocate{};
      allocate.commandPool = host.pool;
      allocate.level = vk::CommandBufferLevel::ePrimary;
      allocate.commandBufferCount = 1;
      vk::CommandBuffer cmd = nullptr;
      RequireVk(name, "record", m_device.allocateCommandBuffers(&allocate, &cmd),
                "vkAllocateCommandBuffers");
      const vk::CommandBufferBeginInfo begin{};
      RequireVk(name, "record", cmd.begin(&begin), "vkBeginCommandBuffer");
      barrier(cmd);
      const auto point =
          load == Draw || load == SmallDraw ? vk::PipelineBindPoint::eGraphics : vk::PipelineBindPoint::eCompute;
      const vk::DescriptorBufferInfo buffer{words[side].buffer, 0, VK_WHOLE_SIZE};
      vk::WriteDescriptorSet write{};
      write.descriptorCount = 1;
      write.descriptorType = vk::DescriptorType::eStorageBuffer;
      write.pBufferInfo = &buffer;
      cmd.pushDescriptorSetKHR(point, layout, 0, 1, &write);
      cmd.pushConstants(layout, stages, 0, sizeof(u32), &count);
      cmd.bindPipeline(point, load == Draw || load == SmallDraw ? draw_pipeline : compute_pipeline);
      for (u32 pass = 0; pass < passes; ++pass) {
      if (load == Draw || load == SmallDraw) {
        AddImageBarrier(cmd, target.image, vk::ImageLayout::eUndefined,
                        vk::ImageLayout::eColorAttachmentOptimal,
                        vk::PipelineStageFlagBits::eColorAttachmentOutput,
                        vk::PipelineStageFlagBits::eColorAttachmentOutput, {},
                        vk::AccessFlagBits::eColorAttachmentWrite);
        vk::RenderingAttachmentInfo color{};
        color.imageView = target.view;
        color.imageLayout = vk::ImageLayout::eColorAttachmentOptimal;
        color.loadOp = vk::AttachmentLoadOp::eDontCare;
        color.storeOp = vk::AttachmentStoreOp::eStore;
        vk::RenderingInfo rendering{};
        rendering.renderArea.extent = scissor.extent;
        if (load == SmallDraw) rendering.renderArea.extent = vk::Extent2D{Width / 8, Height / 8};
        cmd.setScissor(0, 1, &rendering.renderArea);
        rendering.layerCount = 1;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachments = &color;
        cmd.beginRendering(rendering);
        cmd.draw(3, 1, 0, 0);
        cmd.endRendering();
      } else {
        cmd.dispatch(load == Wide ? Width / 32 : 1, load == Wide ? Height : 1, 1);
      }
      barrier(cmd);
      }
      RequireVk(name, "record", cmd.end(), "vkEndCommandBuffer");
      return cmd;
    };
    // Median milliseconds until the first submission has finished, and until all have.
    using Work = std::pair<const Host *, vk::CommandBuffer>;
    const auto measure = [&](const std::vector<Work> &work) {
      std::array<std::array<double, 21>, 2> times{};
      for (u32 run = 0; run < times[0].size(); ++run) {
        const auto start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < work.size(); ++i) {
          vk::SubmitInfo submit{};
          submit.commandBufferCount = 1;
          submit.pCommandBuffers = &work[i].second;
          RequireVk(name, "submit", work[i].first->queue.submit(1, &submit, fences[i]),
                    "vkQueueSubmit");
        }
        for (size_t i = 0; i < work.size(); ++i) {
          RequireVk(name, "wait", m_device.waitForFences(1, &fences[i], true, UINT64_MAX),
                    "vkWaitForFences");
          times[i][run] = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - start).count();
        }
        RequireVk(name, "reset",
                  m_device.resetFences(static_cast<u32>(work.size()), fences.data()),
                  "vkResetFences");
      }
      for (auto &column : times) std::ranges::sort(column);
      return std::pair{times[0][10], times[1][10]};
    };

    // As the emulator submits: a small graphics submission, the compute work that waits for it, and the
    // graphics work, each signaling a timeline. Milliseconds until all is done.
    std::array<vk::Semaphore, 2> timelines{};
    std::array<uint64_t, 2> values{};
    for (auto &each : timelines) {
      vk::SemaphoreTypeCreateInfo type{};
      type.semaphoreType = vk::SemaphoreType::eTimeline;
      vk::SemaphoreCreateInfo info{};
      info.pNext = &type;
      RequireVk(name, "semaphore", m_device.createSemaphore(&info, nullptr, &each), "vkCreateSemaphore");
    }
    const auto ordered = [&](vk::CommandBuffer lead, vk::CommandBuffer compute, vk::CommandBuffer graphics,
                             bool waits) {
      std::array<double, 21> times{};
      const auto send = [&](vk::Queue queue, vk::CommandBuffer cmd, u32 signal, bool wait) {
        const vk::PipelineStageFlags stage = vk::PipelineStageFlagBits::eAllCommands;
        const uint64_t signaled = ++values[signal];
        vk::TimelineSemaphoreSubmitInfo ticks{};
        ticks.waitSemaphoreValueCount = 1;
        ticks.pWaitSemaphoreValues = &values[0];
        ticks.signalSemaphoreValueCount = 1;
        ticks.pSignalSemaphoreValues = &signaled;
        vk::SubmitInfo submit{};
        submit.pNext = &ticks;
        submit.waitSemaphoreCount = wait ? 1 : 0;
        submit.pWaitSemaphores = &timelines[0];
        submit.pWaitDstStageMask = &stage;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &timelines[signal];
        RequireVk(name, "submit", queue.submit(1, &submit, nullptr), "vkQueueSubmit");
      };
      for (auto &time : times) {
        const auto start = std::chrono::steady_clock::now();
        send(hosts[0].queue, lead, 0, false);
        send(hosts[1].queue, compute, 1, waits);
        send(hosts[0].queue, graphics, 0, false);
        vk::SemaphoreWaitInfo wait{};
        wait.semaphoreCount = 2;
        wait.pSemaphores = timelines.data();
        wait.pValues = values.data();
        RequireVk(name, "wait", m_device.waitSemaphores(&wait, UINT64_MAX), "vkWaitSemaphores");
        time = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      }
      std::ranges::sort(times);
      return std::pair{times[10], times[0]};
    };

    // More than once: the first rounds also raise the clocks.
    for (u32 round = 0; round < 3; ++round) {
      for (u32 load = 0; load < steps.size(); ++load) {
        const auto ms = measure({{&hosts[0], record(hosts[0], load, 0, steps[load])}}).first;
        steps[load] = std::max(1u, static_cast<u32>(steps[load] * LoadMs / ms));
      }
    }
    // Eight passes on each side, each behind the one before it, as cloth and draws are in a frame.
    constexpr u32 Passes = 8;
    for (const u32 graphics : {u32{Draw}, u32{SmallDraw}, u32{Wide}}) {
      const auto front = record(hosts[0], graphics, 0, std::max(1u, steps[graphics] / Passes), Passes);
      const auto same = record(hosts[0], OneGroup, 1, steps[OneGroup] / Passes, Passes);
      const auto other = record(hosts[1], OneGroup, 1, steps[OneGroup] / Passes, Passes);
      const auto alone = measure({{&hosts[0], front}}).first;
      const auto chain = measure({{&hosts[1], other}}).first;
      const auto one = measure({{&hosts[0], front}, {&hosts[0], same}}).second;
      const auto after = measure({{&hosts[0], front}, {&hosts[1], other}});
      const auto before = measure({{&hosts[1], other}, {&hosts[0], front}});
      std::printf("[gpu]     %-24s %s %.2f ms, %s %.2f ms: one queue %.2f ms, two queues %.2f ms with graphics "
                  "first (which ends at %.2f), %.2f ms with compute first (which ends at %.2f)\n",
                  name, load_names[graphics], alone, load_names[OneGroup], chain, one, after.second,
                  after.first, before.second, before.first);
      const auto lead = record(hosts[0], Wide, 0, 1);
      const auto free = ordered(lead, other, front, false), tied = ordered(lead, other, front, true);
      std::printf("[gpu]     %-24s   submitted as by the emulator %.2f ms (best %.2f), without the wait for "
                  "graphics %.2f ms (best %.2f)\n", name, tied.first, tied.second, free.first, free.second);
    }

    // What a wait for the other queue costs: nearly empty submissions, each after the last one.
    vk::SemaphoreTypeCreateInfo timeline{};
    timeline.semaphoreType = vk::SemaphoreType::eTimeline;
    vk::SemaphoreCreateInfo semaphore_info{};
    semaphore_info.pNext = &timeline;
    vk::Semaphore semaphore = nullptr;
    RequireVk(name, "semaphore", m_device.createSemaphore(&semaphore_info, nullptr, &semaphore),
              "vkCreateSemaphore");
    constexpr u32 Links = 128;
    uint64_t value = 0;
    std::array<double, 2> chain_us{};
    for (u32 queues = 1; queues <= 2; ++queues) {
      std::vector<vk::CommandBuffer> links;
      for (u32 i = 0; i < Links; ++i) {
        links.push_back(record(hosts[i % queues], OneGroup, i % queues, 1));
      }
      const auto start = std::chrono::steady_clock::now();
      for (u32 i = 0; i < Links; ++i) {
        const uint64_t before = value++;
        const vk::PipelineStageFlags stage = vk::PipelineStageFlagBits::eAllCommands;
        vk::TimelineSemaphoreSubmitInfo ticks{};
        ticks.waitSemaphoreValueCount = 1;
        ticks.pWaitSemaphoreValues = &before;
        ticks.signalSemaphoreValueCount = 1;
        ticks.pSignalSemaphoreValues = &value;
        vk::SubmitInfo submit{};
        submit.pNext = &ticks;
        submit.waitSemaphoreCount = 1;
        submit.pWaitSemaphores = &semaphore;
        submit.pWaitDstStageMask = &stage;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &links[i];
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &semaphore;
        RequireVk(name, "chain", hosts[i % queues].queue.submit(1, &submit, nullptr), "vkQueueSubmit");
      }
      vk::SemaphoreWaitInfo wait{};
      wait.semaphoreCount = 1;
      wait.pSemaphores = &semaphore;
      wait.pValues = &value;
      RequireVk(name, "chain", m_device.waitSemaphores(&wait, UINT64_MAX), "vkWaitSemaphores");
      chain_us[queues - 1] = std::chrono::duration<double, std::micro>(
                                 std::chrono::steady_clock::now() - start).count() / Links;
    }
    std::printf("[gpu]     %-32s each submission after the last: %.1f us on one queue, %.1f us from "
                "queue to queue\n", name, chain_us[0], chain_us[1]);

    m_device.destroySemaphore(semaphore, nullptr);
    for (const auto each : timelines) m_device.destroySemaphore(each, nullptr);
    for (const auto fence : fences) m_device.destroyFence(fence, nullptr);
    for (const auto &host : hosts) m_device.destroyCommandPool(host.pool, nullptr);
    for (auto &buffer : words) DestroyBuffer(&buffer);
    DestroyImage(&target);
    m_device.destroyPipeline(draw_pipeline, nullptr);
    m_device.destroyPipeline(compute_pipeline, nullptr);
    for (const auto module : {walk, vertex, fragment}) m_device.destroyShaderModule(module, nullptr);
    m_device.destroyPipelineLayout(layout, nullptr);
    m_device.destroyDescriptorSetLayout(descriptor_layout, nullptr);
    std::printf("[gpu]     %-32s ok\n", name);
  }
