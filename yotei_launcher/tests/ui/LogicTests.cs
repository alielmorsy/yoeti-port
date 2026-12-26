// The checks of logic.test.js, for the C# rules.
using System.Text.Json.Nodes;
using Avalonia.Input;
using Yotei;

static class LogicTests
{
    static void Same(object? a, object? b, string what = "") { if (!Equals(a, b)) throw new Exception($"{what}: got {a}, expected {b}"); }
    static void Yes(bool ok, string what) { if (!ok) throw new Exception(what); }

    static Dictionary<int, string> Bytes(JsonNode patch)
    {
        var all = new Dictionary<int, string>();
        foreach (var w in patch["mods"]!.AsArray().SelectMany(m => m!["memory"]!.AsArray()))
        {
            string offset = w!["offset"]!.ToString(), off = w["off"]!.ToString(), on = w["on"]!.ToString();
            Same(off.Length, on.Length, offset);
            for (var i = 0; i < on.Length; i += 2) if (off.Substring(i, 2) != on.Substring(i, 2)) all[Convert.ToInt32(offset, 16) + i / 2] = on.Substring(i, 2).ToUpperInvariant();
        }
        return all;
    }
    static Settings With(Action<Settings> change) { var s = new Settings(); change(s); return s; }

    public static string PatchFile(string name, string offset, string on, string version = Logic.GameVersion) =>
        $$"""{"name":"Ghost of Yotei","id":"PPSA26344","version":"{{version}}","process":"eboot.bin","mods":[{"name":"{{name}}","memory":[{"offset":"{{offset}}","off":"{{new string('9', on.Length)}}","on":"{{on}}"}]}]}""";

    static JsonObject Written(Settings s, JsonObject? over = null, string game = "", bool pad = true) { var to = over ?? []; Config.Write(to, s, game, pad); return Config.Parse(Config.Text(to))!; }

    static void ConfigFile()
    {
        // The start values are those of the contract.
        var plain = Written(new Settings());
        string At(JsonObject from, string path) => path.Split('.').Aggregate((JsonNode?)from, (at, part) => at?[part])?.ToJsonString() ?? "none";
        foreach (var (path, value) in new[]
        {
            ("game.folder", "\"game\""), ("game.patch", "\"game_patch.json\""), ("display.width", "2560"), ("display.height", "1440"), ("display.hideCursor", "true"), ("display.presentMode", "\"Mailbox\""),
            ("upscaling.dlss.enabled", "true"), ("upscaling.dlss.folder", "\"\""), ("upscaling.frameGeneration.maxPercent", "20"), ("graphics.skipTextureLevels", "1"), ("shaders.threads", "8"),
            ("shaders.pauseOnCompile.mode", "\"auto\""), ("shaders.pauseOnCompile.auto.waitWords", "90000"), ("shaders.pauseOnCompile.auto.sumWords", "270000"), ("shaders.pauseOnCompile.auto.skipNonPausing", "true"),
            ("audio.3d", "false"), ("controller.lightColor", "\"\""), ("controller.keymap.Square", "\"Mouse:Left\""), ("controller.keymap.MouseLook", "none"), ("log.output", "\"Silent\""), ("arguments", "[]"),
        }) Same(At(plain, path), value, path);
        Same(At(Written(new Settings(), pad: false), "controller.keymap.MouseLook"), "\"On\"", "mouse look without a controller");

        // Everything comes back as it was.
        var full = new Settings
        {
            EmulatorExe = "versions/0.3.0/kyty_emulator.exe", GameDir = "F:\\Spiele\\Yōtei", DlssDir = "D:\\d", FsrDir = "mine/fsr", Output = "1920x1080", Scale = "balanced", Upscaler = "game", DlssPreset = "K", Fps = 30, FrameGen = false, FrameGenMax = 55,
            RayTracing = false, Detail = "low", TextureSkip = 3, Fullscreen = false, Hdr = true, Stretch = true, PresentMode = "Fifo", Gpu = 1, MouseLook = "never", MouseSpeed = 1.3, LightMode = "mine", LightColor = "#112233", Vibration = 40, Speaker = 10,
            Backup = false, Minimize = false, Language = 4, Audio = "Headphones", Audio3d = true, SkipIntro = false, Overlay = false, Logs = true, TrophyNotice = false, TrophySeconds = 9, Above = true, Compile = "never", ShaderThreads = 15, AmdCpu = true,
            Extra = "--flush-draws 5 --mic \"My mic\"", CheckUpdates = false, Suggested = true, Patches = ["a.json"], WaitWords = 1000, DrawWords = 2000, SumWords = 3000, LeaveOutDraws = false, SkipNonPausing = false,
        };
        full.Keys = new(full.Keys) { ["Cross"] = "=", ["L1"] = "" };
        full.PadKeys = new(full.PadKeys) { ["Cross"] = "East", ["Circle"] = "South" };
        Same(Config.Read(Written(full)).ToJson(), full.ToJson(), "round trip through config.json");
        foreach (var look in new[] { "auto", "always", "never" }) foreach (var pad in new[] { false, true })
            Same(Config.Read(Written(With(x => x.MouseLook = look), pad: pad)).MouseLook, look, "mouse look with a controller: " + pad);
        var none = With(x => { x.Keys = x.Keys.ToDictionary(p => p.Key, _ => ""); x.PadKeys = x.PadKeys.ToDictionary(p => p.Key, _ => ""); });
        Yes(Config.Read(Written(none)) is var back && Logic.SameKeys(back.Keys, none.Keys) && Logic.SameKeys(back.PadKeys, none.PadKeys), "no keys at all");

        // An edit by hand counts, what nobody here knows stays, and one bad value does not touch the others.
        var hand = Config.Parse("""
            { // mine
              "future": {"a": [1, null]}, "game": {"folder": "D:/g", "userName": "Atsu"}, "display": {"width": 3840, "height": 2160, "fullscreen": true, "hideCursor": false, "gpu": "x", "hdr": true, "vblankFrequency": 120},
              "upscaling": 5, "graphics": {"asyncCompute": true, "asyncCompute": true}, "shaders": {"list": false, "threads": 900, "pauseOnCompile": {"mode": "sometimes", "auto": {"waitWords": 5000, "sumWords": "many"}}},
              "controller": {"keymap": {"Square": "J", "L1": 7, "MouseLook": "On", "TouchCursorImage": "x.png"}}, "log": {"output": "Console"}, "arguments": ["--mic", "a b"], "environment": {"KYTY_X": "1"},
            }
            """)!;
        var read = Config.Read(hand);
        Yes(read is { GameDir: "D:/g", Output: "3840x2160", Gpu: -1, Hdr: true, Upscaler: "dlss", FrameGenMax: 20, ShaderThreads: 64, Compile: "auto", WaitWords: 5000, SumWords: 270000, MouseLook: "always", Logs: true, Suggested: true, Extra: "--mic \"a b\"" }, "by hand: " + read.ToJson());
        Yes(read.Keys["Square"] == "J" && read.Keys["L1"] == "Q" && read.Keys["Cross"] == "" && read.PadKeys["Cross"] == "South", "keys by hand");
        read.Hdr = false;
        var kept = Written(read, hand);
        foreach (var (path, value) in new[]
        {
            ("future", """{"a":[1,null]}"""), ("game.userName", "\"Atsu\""), ("display.vblankFrequency", "120"), ("display.hideCursor", "false"), ("display.hdr", "false"), ("graphics.asyncCompute", "true"), ("shaders.list", "false"),
            ("controller.keymap.TouchCursorImage", "\"x.png\""), ("log.output", "\"Console\""), ("arguments", """["--mic","a b"]"""), ("environment", """{"KYTY_X":"1"}"""), ("upscaling.dlss.enabled", "true"),
        }) Same(At(kept, path), value, "kept " + path);
        Same(Config.Read(Config.Parse("""{"shaders":{"threads":0}}""")!).ShaderThreads, Math.Max(1.0, Environment.ProcessorCount - 1), "threads left to the emulator");
        read.Fullscreen = false;
        Same(At(Written(read, hand), "display.hideCursor"), "false", "pointer in a window");
        Same(Config.Read([]).ToJson(), With(x => x.Suggested = true).ToJson(), "an empty file");
    }

    // The folder itself: old settings, edits from outside, versions, the game, DLSS and FSR.
    static void Files()
    {
        string Root(string name) => Path.Combine(Emulator.Root, name);
        void Make(string name, string text = "") { Directory.CreateDirectory(Path.GetDirectoryName(Root(name))!); File.WriteAllText(Root(name), text); }
        var e = new Emulator();
        Yes(e.LoadSettings(out _) == null, "nothing there yet");
        Make("settings.json", """{"hdr":true,"gameDir":"F:\\g","emulatorDir":"G:\\e","compile":"never"}""");
        var old = e.LoadSettings(out _)!;
        Yes(old is { Hdr: true, GameDir: "F:\\g", Compile: "never", Suggested: true }, "settings of an older launcher");
        old.GameDir = "";
        e.SaveSettings(old, new Info(), false);
        Yes(!e.Edited && File.Exists(Emulator.PatchFile), "written");
        Make("settings.json", """{"hdr":false}""");
        Yes(new Emulator().LoadSettings(out _)!.Hdr, "taken over only once");
        File.SetLastWriteTimeUtc(Emulator.ConfigFile, DateTime.UtcNow.AddMinutes(-1));
        Yes(e.Edited, "an edit from outside is seen");
        var text = File.ReadAllText(Emulator.ConfigFile);
        Make("config.json", text.Replace("\"version\": 1", "\"version\": 1, \"new\": 7"));
        e.SaveSettings(old, new Info(), false);
        Yes(File.ReadAllText(Emulator.ConfigFile).Contains("\"new\": 7"), "a key added while the launcher is open stays");
        using (new FileStream(Emulator.ConfigFile, FileMode.Open, FileAccess.ReadWrite, FileShare.None)) Yes(new Emulator().LoadSettings(out _) == null, "locked settings");
        Make("config.json", "{oh");
        Yes(new Emulator().LoadSettings(out var broken) == null && broken && File.ReadAllText(Root("config.json.broken")) == "{oh", "a damaged file is kept");

        var s = new Settings();
        Yes(e.Look(s) is { Exes: [], GameOk: false, DlssDir: "", FsrDir: "" }, "an empty folder");
        Make("kyty_emulator_old.exe");
        Directory.CreateDirectory(Root("versions/0.9.0"));
        File.Copy(Environment.ProcessPath!, Root("versions/0.9.0/kyty_emulator.exe")); // has the version 1.0.0
        File.SetLastWriteTimeUtc(Root("versions/0.9.0/kyty_emulator.exe"), DateTime.UtcNow.AddYears(-1));
        Make("versions/empty/readme.txt");
        Yes(e.Look(s).Exes is [{ Name: "versions/0.9.0/kyty_emulator.exe", Version: "1.0.0", MouseLook: true }, { Name: "kyty_emulator_old.exe", Version: "" }], "versions");
        Make("versions/0.2.0/kyty_emulator.exe");
        Same(e.Look(s).Exes[^1].Name, "versions/0.2.0/kyty_emulator.exe", "an old one just installed is not the newest");

        void Game(string folder, string id = "PPSA26344") { Make(folder + "/eboot.bin"); Make(folder + "/sce_sys/param.json", $$"""{"titleId":"{{id}}","contentVersion":"01.512.000"}"""); }
        Game("game/A", "PPSA00000"); Game("game/B");
        Yes(e.Look(s) is { GameOk: true, GameVersion: "01.512.000" } found && found.GameDir == Root("game\\B"), "one folder deeper");
        Same(e.Fill(s, e.Look(s), false)["game"]!["folder"]!.ToString(), "game/B", "the emulator is told where");
        Same(e.Look(With(x => x.GameDir = "game/gone")).GameDir, Root("game\\B"), "renamed inside game");
        Game("other");
        Same(e.Look(With(x => x.GameDir = Root("other"))).GameDir, Root("other"), "chosen elsewhere");
        Yes(!e.Look(With(x => x.GameDir = "gone")).GameOk, "a chosen folder that is gone is not replaced silently");
        Same(e.Fill(With(x => x.GameDir = "new"), e.Look(s), false)["game"]!["folder"]!.ToString(), "new", "a choice made while the disk is still read");
        Game("game");
        Same(e.Look(s).GameDir, Root("game"), "the folder itself first");

        Make("nvngx_dlss.dll"); Make("amd_fidelityfx_loader_vk.dll");
        Yes(e.Look(s) is var a && a.DlssDir == Emulator.Root && a.FsrDir == Emulator.Root, "next to the launcher");
        Make("dlss/nvngx_dlss.dll"); Make("fsr/amd_fidelityfx_loader_vk.dll"); Make("own/nvngx_dlss.dll");
        Yes(e.Look(s) is var b && b.DlssDir == Root("dlss") && b.FsrDir == Root("fsr"), "their own folders first");
        Yes(e.Look(With(x => { x.DlssDir = "own"; x.FsrDir = "own"; })) is { FsrDir: "" } c && c.DlssDir == Root("own"), "a chosen folder is the only one");
        Same(Emulator.Short(Root("own\\x")), "own/x"); Same(Emulator.Short("C:\\x"), "C:\\x"); Same(Emulator.Short(Emulator.Root + "2"), Emulator.Root + "2");
    }

    static void ExtraPatches()
    {
        GamePatch[] files =
        [
            Patches.Read("a.json", PatchFile("Less fog", "0x100", "0011")), Patches.Read("b.json", PatchFile("No fog", "101", "00")), Patches.Read("c.json", PatchFile("Next to it", "102", "00")),
            Patches.Read("own.json", PatchFile("Lock", "D5E33D", "00")), Patches.Read("bad.json", PatchFile("Odd", "103", "0")), Patches.Read("not.json", "[]"), Patches.Read("v.json", PatchFile("V", "1", "00", "01.000.000")),
        ];
        Yes(files[0] is { Title: "Less fog", Fault: null } && files[4].Fault != null && files[5].Fault != null && files[6].Fault!.Contains("01.000.000"), "patch files");
        string[] Names(Settings s) => Patches.Combine(s, files).Patch["mods"]!.AsArray().Select(m => m!["name"]!.ToString()).ToArray();
        var none = new Settings();
        Same(Config.Text(Patches.Combine(none, files).Patch), Config.Text(Logic.BuildPatch(none)), "nothing chosen, nothing changed");
        Same(string.Join(",", Patches.Combine(none, files).Refused.Keys.Order()), "bad.json,not.json,own.json,v.json", "refused");
        var some = With(x => x.Patches = ["c.json", "b.json", "a.json", "own.json", "gone.json"]);
        Same(string.Join(",", Names(some).Except(Names(none))), "Less fog,Next to it", "merged");
        var (_, refused) = Patches.Combine(some, files);
        Yes(refused["b.json"].Contains("“Less fog”") && refused["own.json"].Contains("Picture page"), "the reason is said");
        // The files of the package all set size or detail, for use without the launcher.
        foreach (var p in Patches.Load(Path.Combine(AppContext.BaseDirectory, "game_patches"))) Yes(p is { Fault: null, Picture: true }, p.File + ": " + p.Fault);
        Yes(Patches.Load(Path.Combine(AppContext.BaseDirectory, "game_patches")).Length > 0, "the package's patches");
        GamePatch[] lod = [Patches.Read("l.json", PatchFile("Lod", "1F9BFC4", "00000000"))];
        Yes(lod[0].Picture && Patches.Combine(none, lod).Refused.Count == 1 && !files[0].Picture, "what the Picture page sets is never a patch too");
    }

    public static void Run()
    {
        var s = With(_ => { });
        var facts = new LaunchFacts("F:\\game\\X", "p.json", "C:\\d l", "C:\\f", true, true);

        // The default patch writes the same bytes as the file the owner plays with.
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        var patches = Environment.GetEnvironmentVariable("YOTEI_PATCHES") ?? "E:/Games/compressed/ghostofyoeti/game/tools/game_patches";
        if (Directory.Exists(patches))
        {
            Dictionary<int, string> Tested(string file) => Bytes(JsonNode.Parse(File.ReadAllText(Path.Combine(patches, file)))!);
            void Equal(Dictionary<int, string> a, Dictionary<int, string> b, string what) { Same(a.Count, b.Count, what); foreach (var (at, v) in a) Same(b.GetValueOrDefault(at), v, what + " " + at.ToString("X")); }
            Equal(Bytes(Logic.BuildPatch(s)), Tested("q60-res1440-render1792x1008.json"), "quality");
            Equal(Bytes(Logic.BuildPatch(With(x => x.Scale = "native"))), Tested("q60-res1440.json"), "native");
            var reduced = Bytes(Logic.BuildPatch(With(x => x.Detail = "reduced")));
            foreach (var (at, v) in Tested("res1440-level4.json")) if (at >= 0x1F9BFC0) Same(reduced.GetValueOrDefault(at), v, "reduced " + at.ToString("X"));
            var low = Bytes(Logic.BuildPatch(With(x => x.Detail = "low")));
            foreach (var (at, v) in Tested("res1440-strong.json")) if (at != 0xD5E33D && at >= 0x1A785E0) Same(low.GetValueOrDefault(at), v, "low " + at.ToString("X"));
        }
        else Console.WriteLine("SKIPPED: no tested patches at " + patches);
        foreach (var o in Logic.Outputs) foreach (var c in Logic.Scales)
        {
            var x = With(y => { y.Output = o.Id; y.Scale = c.Id; });
            var r = Logic.RenderSize(x);
            Yes(r.W <= o.W && r.W * 9 == r.H * 16, o.Id + c.Id);
            Bytes(Logic.BuildPatch(x));
        }
        Yes(JsonNode.Parse(Config.Text(Logic.BuildPatch(s)))!["id"]!.ToString() == "PPSA26344", "patch text");

        // Command line: folders with spaces stay one argument, off means absent.
        static bool Has(List<string> a, params string[] x) => a.IndexOf(x[0]) is >= 0 and var i && x.Select((v, n) => a[i + n] == v).All(v => v);
        var args = Logic.BuildLaunch(s, facts).Args;
        Yes(Has(args, "--game", "F:\\game\\X") && Has(args, "--dlss-folder", "C:\\d l") && Has(args, "--frame-generation-max", "20") && args.Contains("--native-rt"), "args 1");
        Yes(args.Contains("Square=Mouse:Left") && !args.Any(a => a.StartsWith("Pad:")) && !args.Contains("MouseLook=On") && !args.Contains("--controller-color"), "args 2");
        args = Logic.BuildLaunch(With(x => { x.FrameGen = false; x.Upscaler = "game"; x.RayTracing = false; x.LightMode = "mine"; }), facts with { PadConnected = false }).Args;
        Yes(!args.Contains("--frame-generation") && !args.Contains("--fsr3-to-dlss") && !args.Contains("--native-rt"), "args 3");
        Yes(Has(args, "--controller-color", "#F0AE14") && args.Contains("MouseLook=On"), "args 4");
        Yes(!Logic.BuildLaunch(s, facts with { PadConnected = false, MouseLookOption = false }).Args.Contains("MouseLook=On"), "args 5");
        Yes(Logic.BuildLaunch(With(x => x.Keys = x.Keys.ToDictionary(p => p.Key, _ => "")), facts).Args.Contains("Keyboard=Disabled"), "no keys");
        Yes(Logic.BuildLaunch(With(x => x.PadKeys = new(x.PadKeys) { ["Cross"] = "East", ["Circle"] = "South" }), facts).Args.Contains("Pad:Cross=East"), "pad keys");
        Yes(Has(Logic.BuildLaunch(With(x => x.MouseSpeed = 1.3), facts).Args, "MouseSensitivity=1.3"), "decimal point");
        Same(string.Join("|", Logic.SplitArgs("""--a "b c" d""")), "--a|b c|d");
        Same(string.Join("|", Logic.SplitArgs("""--keymap Cross="Left Shift" """)), "--keymap|Cross=Left Shift");

        // "Suggest for this PC" gives the owner's PC exactly the owner's settings, and never more than a small card can take.
        static Settings Best(string gpu, int vram, int w, int h) { var x = new Settings(); Logic.Suggest(x, new Info { Pc = new(gpu, "", vram, 32), Screen = new(w, h), Threads = 16, FsrDir = "x" }); return x; }
        Same(Best("NVIDIA GeForce RTX 3070 Ti", 8, 2560, 1440).ToJson(), new Settings().ToJson(), "owner");
        var small = Best("NVIDIA GeForce GTX 1060 6GB", 6, 2560, 1440);
        Yes(small.Output == "1920x1080" && small.Upscaler == "game" && !small.RayTracing && small.TextureSkip == 2, "small card");
        Yes(Best("AMD Radeon RX 6800 XT", 16, 3840, 2160).RayTracing, "RX 6800");
        Yes(Best("AMD Radeon RX 580 Series", 8, 1366, 768) is { Output: "1280x720", RayTracing: false }, "RX 580");

        // Every preset key is unique and allowed.
        foreach (var name in new[] { "mouse", "kyty", "pad" })
        {
            var used = Logic.Preset(name).Values.Where(v => v != "").ToArray();
            Same(used.Distinct().Count(), used.Length, name);
            Yes(!used.Any(Logic.Reserved.Contains), name);
        }
        foreach (var c in Logic.Controls) if (c.Pad is { Length: > 0 } pad) Yes(Enum.TryParse<PadButtons>(pad, out _), pad);
        var (map, lost) = Logic.Bind(new() { ["A"] = "Q", ["B"] = "E" }, "B", "Q");
        Yes(lost == "A" && map["A"] == "" && map["B"] == "Q", "bind");

        // Keys: Arabic layout falls back to the key's place, letters follow the layout otherwise.
        Same(Logic.KeyName(PhysicalKey.Q, "ض", false), "Q"); Same(Logic.KeyName(PhysicalKey.Q, "a", false), "A"); Same(Logic.KeyName(PhysicalKey.NumPad5, "5", false), "Keypad 5");
        Same(Logic.KeyName(PhysicalKey.ShiftRight, null, true), "Left Shift"); Same(Logic.KeyName(PhysicalKey.Semicolon, "ö", false), "ö"); Same(Logic.KeyName(PhysicalKey.Semicolon, "ك", false), ";");
        Same(Logic.KeyName(PhysicalKey.Digit3, "3", false), "3"); Same(Logic.KeyName(PhysicalKey.Enter, "\r", false), "Return"); Same(Logic.KeyName(PhysicalKey.F6, null, false), "F6");
        Same(Logic.KeyName(PhysicalKey.ArrowUp, null, false), "Up"); Same(Logic.KeyName(PhysicalKey.MetaLeft, null, false), ""); Same(Logic.KeyName(PhysicalKey.W, "\u0017", false), "W");

        // Damaged settings never stop the launcher, good ones survive a round trip.
        Same(Settings.Parse("\"x\"").ToJson(), new Settings().ToJson()); Same(Settings.Parse("{oh").ToJson(), new Settings().ToJson());
        var bad = Settings.Parse("""{"output":"9x9","frameGenMax":900,"keys":{"Cross":5,"L1":"X"},"fps":"60","lightColor":"red","hdr":1,"gpu":2.0,"textureSkip":null}""");
        Yes(bad is { Output: "2560x1440", FrameGenMax: 100, LightColor: "#F0AE14", Hdr: false, Fps: 60, Gpu: 2, TextureSkip: 1 } && bad.Keys["Cross"] == "Space" && bad.Keys["L1"] == "X", "damaged settings");
        var turned = With(x => { x.Hdr = true; x.MouseSpeed = 2.5; x.Keys = new(x.Keys) { ["Cross"] = "'" }; });
        Same(Settings.Parse(turned.ToJson()).ToJson(), turned.ToJson(), "round trip");

        ConfigFile();
        Files();
        ExtraPatches();

        // DualSense report: cross + L1 + right on the pad, left stick up, 80 % and charging. Cable, then Bluetooth.
        foreach (var wireless in new[] { false, true })
        {
            var report = new byte[78]; var at = wireless ? 2 : 1;
            report[at] = 128; report[at + 1] = 0; report[at + 2] = 128; report[at + 3] = 128; report[at + 7] = 0x22; report[at + 8] = 0x01; report[at + 52] = 0x18;
            report[at + 4] = 39; report[at + 5] = 240;
            var (state, input) = DualSense.Decode(report, wireless, "DualSense");
            Yes(input is { L2: 39, R2: 240 }, "analog trigger travel");
            Yes(state is { Battery: 85, Charging: true } && state.Wireless == wireless, "battery");
            Yes(input.Down == (PadButtons.South | PadButtons.LeftShoulder | PadButtons.DpadRight) && input is { LeftY: -1, LeftX: 0 }, "buttons " + input);
        }
        Same(Emulator.Quote("a b\\"), "\"a b\\\\\""); Same(Emulator.Quote("a\"b"), "\"a\\\"b\"");
        Console.WriteLine("logic OK");
    }
}
