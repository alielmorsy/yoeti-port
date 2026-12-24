// What a draw keeps from the one before, and what must outdate it: mapped shaders, the pixel
// stage's inputs, the pipeline and the samplers.
void CheckDrawState(VulkanHarness &vulkan) {
  constexpr const char *name = "DrawState";
  // Runs something that has to take a planted wrong value. Check mode must report exactly that one,
  // which then does not count.
  const auto with_planted = [&](auto &&run) {
    const auto result = run();
    return result;
  };
  // v_mov_b32 v0..v3, s0..s3; exp mrt0 v0..v3
  std::vector<u32> pixel{EncodeVop1(0x01, 0, 0), EncodeVop1(0x01, 1, 1),
                         EncodeVop1(0x01, 2, 2), EncodeVop1(0x01, 3, 3),
                         EncodeExp0(0x00, 0xf), EncodeExp1(0, 1, 2, 3), EncodeSopp(0x01)};
  auto other_pixel = pixel;
  other_pixel[3] = EncodeVop1(0x01, 3, 0);
  // v_mov_b32 v0, 0; exp pos0 v0, v0, v0, v0
  const std::vector<u32> vertex{EncodeVop1(0x01, 0, InlineU32(0)), EncodeExp0(0x0c, 0xf),
                                EncodeExp1(0, 0, 0, 0), EncodeSopp(0x01)};
  static ShaderUserData vertex_user_data{};
  const auto address = [](const std::vector<u32> &code) {
    return reinterpret_cast<uint64_t>(code.data());
  };
  const auto map = [&](const std::vector<u32> &code, Prospero::ShaderBinaryType type,
                       ShaderUserData *user_data = nullptr) {
    ShaderMapUserData(address(code),
                      {.type = type, .user_data = user_data,
                       .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
  };

  // Mapped shaders. Two programs 64 KiB apart share a place among the known ones.
  std::vector<u32> programs(0x4000 + 1, EncodeSopp(0x01));
  programs[0] = EncodeSopp(0x00);
  const auto map_word = [&](size_t word) {
    ShaderMapUserData(reinterpret_cast<uint64_t>(&programs[word]),
                      {.type = Prospero::ShaderBinaryType::kCs, .code_size_bytes = sizeof(u32)});
  };
  const auto hash = [&](size_t word) {
    HW::ComputeShaderInfo regs{};
    regs.cs_regs.data_addr = reinterpret_cast<uint64_t>(&programs[word]);
    ShaderComputeInputInfo input{};
    return PrepareProgram(regs, input).hash;
  };
  map_word(0);
  map_word(0x4000);
  const auto near_hash = hash(0), far_hash = hash(0x4000);
  Require(name, "known shaders", near_hash != far_hash && hash(0) == near_hash && hash(0) == near_hash,
          "a program was taken for another one");
  programs[0] = EncodeSopp(0x00, 1);
  map_word(0);
  Require(name, "remapped shader", hash(0) != near_hash && hash(0x4000) == far_hash,
          "a program mapped at the address of another one was not seen");

  // Only full-precision custom inputs that the registers enable are interpolated by the shader.
  std::array<ShaderSemantic, 3> semantics{};
  semantics[1].is_custom = semantics[2].is_custom = 1;
  semantics[2].is_f16 = 1;
  ShaderMapUserData(address(other_pixel),
                    {.type = Prospero::ShaderBinaryType::kPs, .input_semantics = semantics.data(),
                     .num_input_semantics = 3,
                     .code_size_bytes = static_cast<u32>(other_pixel.size() * sizeof(u32))});
  const auto custom_inputs = [&](u32 inputs) {
    HW::PixelShaderInfo regs{};
    regs.ps_regs.data_addr = address(other_pixel);
    HW::ShaderRegisters sh{};
    sh.ps_in_control = inputs;
    ShaderPixelInputInfo input{};
    (void)PrepareProgram(regs, sh, std::array<Prospero::ColorComponentMapping, 8>{}, input);
    return input.custom_interpolation_mask;
  };
  Require(name, "custom inputs", custom_inputs(3) == 2 && custom_inputs(1) == 0,
          "the custom inputs do not follow from the semantics and the input count");

  map(pixel, Prospero::ShaderBinaryType::kPs);
  map(other_pixel, Prospero::ShaderBinaryType::kPs);
  map(vertex, Prospero::ShaderBinaryType::kGs, &vertex_user_data);
  RenderContext context(vulkan.RuntimeContext());
  HW::Context registers{};
  HW::UserConfig user_config{};
  HW::Shader shaders{};
  auto &scheduler = context.GetCommandScheduler();
  scheduler.Begin(registers, user_config, shaders);
  auto &cache = context.GetPipelineCache();
  auto &last_pixel = PipelineCacheTestAccess::LastPixel(cache);
  HW::ColorInfo color{};
  color.format = Prospero::ChannelLayout::k8_8_8_8;
  registers.SetColorBase(0, {0x10000});
  registers.SetColorInfo(0, color);
  registers.SetRenderTargetMask(0xf);
  registers.SetShaderMask(0xf);
  registers.SetTargetOutputMode(0, 4);
  registers.SetPsInputEna(2);
  registers.SetPsInputAddr(2);
  registers.SetPsInControl(1);
  registers.SetViewportTransformControl(0x300);
  user_config.SetPrimitiveType(Prospero::PrimitiveType::kTriList);
  shaders.SetEsShaderBase(address(vertex));
  shaders.SetPsShaderBase(address(pixel));
  shaders.SetPsShaderResource2({.user_sgpr = 4});

  // The pipeline.
  const auto pipeline = [&](vk::PrimitiveTopology topology) {
    DrawRenderState state{.topology = topology};
    cache.GetGraphicsPrograms(scheduler.Current(), state);
    return cache.GetGraphicsPipeline(scheduler.Current(), state, {}).pipeline;
  };
  const auto list = pipeline(vk::PrimitiveTopology::eTriangleList);
  Require(name, "pipeline",
          list != nullptr && pipeline(vk::PrimitiveTopology::eTriangleList) == list &&
              pipeline(vk::PrimitiveTopology::eTriangleStrip) != list &&
              pipeline(vk::PrimitiveTopology::eTriangleList) == list,
          "a draw got the pipeline of another state");

  // The pixel stage.
  struct Stage {
    uint64_t module = 0;
    std::vector<u32> key, user_data;
    bool kills = false, per_sample = false;
    u32 shader_mask = 0;
    bool operator==(const Stage &) const = default;
  };
  const auto draw = [&] {
    DrawRenderState state{.topology = vk::PrimitiveTopology::eTriangleList};
    cache.GetGraphicsPrograms(scheduler.Current(), state);
    const auto &input = state.ps_input_info;
    Require(name, "pixel stage", state.ps_active && input.stage, "a draw had no pixel stage");
    Stage stage{.module = input.stage.module->id,
                .user_data = input.stage.resources->user_data,
                .kills = input.ps_pixel_kill_enable,
                .per_sample = input.ps_sample_shading,
                .shader_mask = input.target_shader_mask};
    BuildStageStaticKey(input, stage.key);
    return stage;
  };
  const auto first = draw();
  // Shows in the next draw if that takes the inputs of this one.
  last_pixel.info.ps_sample_shading = !first.per_sample;
  shaders.SetPsUserSgpr(1, 77);
  registers.SetStencilClearValue(9);
  auto expected = first;
  expected.per_sample = !first.per_sample;
  expected.user_data[1] = 77;
  Require(name, "same registers", with_planted(draw) == expected,
          "other user data did not reach the shader or its inputs were worked out again");
  last_pixel = {};

  const auto changes = [&](const char *what, auto &&change) {
    const auto before = draw();
    change();
    const auto after = draw();
    last_pixel = {};
    const auto full = draw();
    Require(name, what, full != before, "the change does not show in the pixel stage");
    Require(name, what, after == full, "the pixel stage was kept over the change");
  };
  changes("interpolator", [&] { registers.SetPsInputSettings(0, 0x400); });
  changes("input count", [&] { registers.SetPsInControl(2); });
  changes("system inputs", [&] {
    registers.SetPsInputEna(3);
    registers.SetPsInputAddr(3);
  });
  changes("front face", [&] { registers.SetBarycCntl(0x01000000u); });
  changes("output mode", [&] { registers.SetTargetOutputMode(0, 9); });
  changes("pixel kill", [&] { registers.SetDepthShaderControl({.shader_kill_enable = true}); });
  changes("early depth", [&] { registers.SetDepthShaderControl({.shader_z_behavior = 1}); });
  changes("alpha to mask", [&] { registers.SetAlphaToMaskEnable(true); });
  registers.SetAlphaToMaskEnable(false);
  changes("channel order", [&] {
    color.channel_order = Prospero::ChannelOrder::kReversed;
    registers.SetColorInfo(0, color);
  });
  changes("unbound target", [&] { registers.SetColorBase(0, {0}); });
  changes("bound target", [&] { registers.SetColorBase(0, {0x10000}); });
  constexpr auto source_alpha = static_cast<uint8_t>(Prospero::BlendFactor::kSrcAlpha);
  constexpr auto other_alpha = static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrcAlpha);
  changes("blend", [&] {
    registers.SetBlendControl(0, {.color_srcblend = source_alpha, .color_destblend = other_alpha,
                                  .separate_alpha_blend = false, .enable = true});
  });
  changes("blend bypass", [&] {
    color.blend_bypass = true;
    registers.SetColorInfo(0, color);
  });
  registers.SetBlendControl(0, {});
  changes("integer target", [&] {
    color.channel_type = Prospero::ChannelType::kUInt;
    registers.SetColorInfo(0, color);
  });
  changes("shader mask", [&] { registers.SetShaderMask(0xff); });
  registers.SetTargetOutputMode(1, 9);
  registers.SetColorBase(1, {0x20000});
  registers.SetColorInfo(1, color);
  changes("target mask", [&] { registers.SetRenderTargetMask(0xff); });
  changes("second target", [&] {
    color.channel_type = Prospero::ChannelType::kSInt;
    registers.SetColorInfo(1, color);
  });
  changes("provoking vertex", [&] { registers.SetModeControl({.provoking_vtx_last = true}); });
  changes("rectangle list", [&] {
    user_config.SetPrimitiveType(Prospero::PrimitiveType::kRectList);
  });
  user_config.SetPrimitiveType(Prospero::PrimitiveType::kTriList);
  changes("float mode", [&] { shaders.SetPsShaderResource1({.float_mode = 0x40}); });
  changes("user data count", [&] { shaders.SetPsShaderResource2({.user_sgpr = 5}); });
  changes("shader address", [&] { shaders.SetPsShaderBase(address(other_pixel)); });
  changes("shader mapped again", [&] {
    other_pixel[3] = EncodeVop1(0x01, 3, 1);
    map(other_pixel, Prospero::ShaderBinaryType::kPs);
  });

  // The samplers.
  ShaderModule module;
  module.id = 1;
  module.info.stage = ShaderType::Pixel;
  module.info.info.samplers.emplace_back();
  ShaderRecompiler::IR::ResourceSnapshot snapshot;
  auto &value = snapshot.samplers.emplace_back();
  value.dword_count = 4;
  const ShaderStageRuntime runtime{&module, &snapshot};
  PreparedBindings bindings;
  const auto sampler = [&](bool planted) {
    if (planted) bindings.samplers[0] = nullptr;
    context.GetRenderExecutor().PrepareBindings(runtime, bindings);
    Require(name, "sampler count", bindings.samplers.size() == 1, "a sampler is missing or left over");
    return bindings.samplers[0];
  };
  const auto wrapping = sampler(false);
  Require(name, "same sampler", wrapping != nullptr && with_planted([&] { return sampler(true); }) == nullptr,
          "an unchanged sampler was looked up again");
  value.dwords[0] = 1; // Mirrored in x.
  const auto mirrored = sampler(true);
  Require(name, "sampler words", mirrored != nullptr && mirrored != wrapping,
          "a changed S# kept its sampler");
  module.id = 2;
  Require(name, "sampler module", sampler(true) == mirrored, "another module kept the samplers");
  scheduler.Finish();
  std::printf("[gpu]     %-32s ok\n", name);
}
