using System.Globalization;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Avalonia.Input;

namespace Yotei;

public sealed record Output(string Id, int W, int H, string Name);
public sealed record Scale(string Id, string Name, double Ratio);
public sealed record Detail(string Id, string Name, float Lod = 0, int Sun = 0, bool Small = false);
/// One control of the game's controller: id for the emulator, button name, what it does in the default layout, and its key in each preset. Pad null: cannot be moved to another button.
public sealed record GameControl(string Id, string Button, string Action, string Mouse, string Kyty, string? Pad);
public readonly record struct Pixels(int W, int H)
{
    public override string ToString() => $"{W}\u00a0×\u00a0{H}";
}
public sealed record LaunchFacts(string GameDir, string PatchFile, string DlssDir, string FsrDir, bool PadConnected, bool MouseLookOption);

/// The buttons of a controller by the emulator's names.
[Flags]
public enum PadButtons
{
    None = 0, South = 1, East = 2, West = 4, North = 8, LeftShoulder = 16, RightShoulder = 32, LeftTrigger = 64, RightTrigger = 128,
    Back = 256, Start = 512, LeftStick = 1024, RightStick = 2048, DpadUp = 4096, DpadDown = 8192, DpadLeft = 16384, DpadRight = 32768, Guide = 65536, Touchpad = 131072,
}

/// Pure rules: settings in, game patch and the command line of older emulators out.
public static class Logic
{
    public const string TitleId = "PPSA26344", GameVersion = "01.512.000";

    public static readonly Output[] Outputs = [new("1280x720", 1280, 720, "720p"), new("1920x1080", 1920, 1080, "1080p"), new("2560x1440", 2560, 1440, "1440p"), new("3840x2160", 3840, 2160, "4K")];
    public static readonly Scale[] Scales = [new("native", "Native", 1), new("quality", "Quality", 0.7), new("balanced", "Balanced", 0.6), new("performance", "Performance", 0.5)];
    public static readonly Detail[] Details = [new("full", "Full"), new("reduced", "Reduced", 0.7f, 3), new("low", "Low", 0.2f, 2, true)];
    // Played for hours by the owner; every other pair is offered as untested.
    static readonly string[] Tested = ["2560x1440/quality", "2560x1440/native"];

    public static readonly GameControl[] Controls =
    [
        new("Square", "Square", "Quick attack", "Mouse:Left", "K", "West"),
        new("Triangle", "Triangle", "Heavy attack", "Mouse:Right", "I", "North"),
        new("L1", "L1", "Block, standoff", "Q", "Q", "LeftShoulder"),
        new("Circle", "Circle", "Dodge", "Left Ctrl", "L", "East"),
        new("R1", "R1", "Quickfire", "R", "E", "RightShoulder"),
        new("L2", "L2", "Aim (hold)", "Left Alt", "Z", "LeftTrigger"),
        new("R2", "R2", "Shoot, interact", "E", "C", "RightTrigger"),
        new("Down", "D-pad down", "Heal", "F", "Down", "DpadDown"),
        new("LeftStickUp", "Left stick up", "Walk forward", "W", "W", null),
        new("LeftStickDown", "Left stick down", "Walk back", "S", "S", null),
        new("LeftStickLeft", "Left stick left", "Walk left", "A", "A", null),
        new("LeftStickRight", "Left stick right", "Walk right", "D", "D", null),
        new("Cross", "Cross", "Jump, confirm", "Space", "J", "South"),
        new("L3", "L3", "Sprint", "Left Shift", "Left Shift", "LeftStick"),
        new("R3", "R3", "Crouch, listen (hold)", "C", "Left Ctrl", "RightStick"),
        new("RightStickUp", "Right stick up", "Look up", "Up", "T", null),
        new("RightStickDown", "Right stick down", "Look down", "Down", "G", null),
        new("RightStickLeft", "Right stick left", "Look left", "Left", "F", null),
        new("RightStickRight", "Right stick right", "Look right", "Right", "H", null),
        new("TouchPadSwipeUp", "Swipe up", "Guiding wind", "G", "", null),
        new("TouchPadSwipeDown", "Swipe down", "Touchpad gesture", "V", "", null),
        new("TouchPadSwipeLeft", "Swipe left", "Touchpad gesture", "B", "", null),
        new("TouchPadSwipeRight", "Swipe right", "Touchpad gesture", "N", "", null),
        new("TouchPad", "Touchpad press", "Touchpad press", "M", "Backspace", "Touchpad"),
        new("Options", "Options", "Menu", "Tab", "Return", "Start"),
        new("Up", "D-pad up", "D-pad up", "1", "Up", "DpadUp"),
        new("Left", "D-pad left", "D-pad left", "2", "Left", "DpadLeft"),
        new("Right", "D-pad right", "D-pad right", "3", "Right", "DpadRight"),
        new("TouchPadMode", "Draw on touchpad", "Draw with the mouse", "F6", "F6", ""),
        new("GyroToggle", "Tilt", "Tilt with the stick", "", "", "Back"),
        new("SpeakerVolume", "Speaker volume", "Change pad speaker volume", "", "1", ""),
        new("VibrationIntensity", "Vibration", "Change vibration strength", "", "2", ""),
        new("TriggerEffectIntensity", "Trigger strength", "Change trigger strength", "", "3", ""),
    ];
    /// Keys the emulator keeps for itself.
    public static readonly string[] Reserved = ["F1", "F2", "F7", "F8", "F11"];

    /// A ready layout: "mouse" (keyboard and mouse), "kyty" (keyboard only) or "pad".
    public static Dictionary<string, string> Preset(string name) => Controls.ToDictionary(c => c.Id, c => name switch { "mouse" => c.Mouse, "kyty" => c.Kyty, _ => c.Pad ?? "" });
    public static bool SameKeys(Dictionary<string, string> a, Dictionary<string, string> b) => Controls.All(c => a.GetValueOrDefault(c.Id, "") == b.GetValueOrDefault(c.Id, ""));

    public static Output OutputOf(Settings s) => Outputs.First(o => o.Id == s.Output);
    // Whole steps of 128x72, like the game's own size table.
    public static Pixels RenderSize(Settings s, string? scale = null)
    {
        var steps = (int)Math.Floor(OutputOf(s).W * Scales.First(x => x.Id == (scale ?? s.Scale)).Ratio / 128 + 0.5);
        return new(steps * 128, steps * 72);
    }
    public static bool IsTested(Settings s) => Tested.Contains(s.Output + "/" + s.Scale) && s.Detail == "full";

    /// A starting point from the card's name, its memory and the screen. A rule of thumb, not a measurement.
    public static void Suggest(Settings s, Info info)
    {
        var (gpu, vram) = (info.Pc.Gpu, info.Pc.Vram);
        var rtx = Regex.IsMatch(gpu, @"\bRTX\b", RegexOptions.IgnoreCase);
        var strong = vram >= 8;
        var fits = Outputs.Where(o => o.W <= info.Screen.W && o.H <= info.Screen.H && (o.W <= 1920 || strong) && (o.W <= 2560 || vram >= 16));
        s.Output = (fits.LastOrDefault() ?? Outputs[0]).Id;
        s.Scale = strong ? "quality" : vram >= 6 ? "balanced" : "performance";
        s.Upscaler = rtx ? "dlss" : "game";
        s.RayTracing = rtx || Regex.IsMatch(gpu, @"RX\s?(6[4-9]|7[4-9]|9[0-9])\d\d", RegexOptions.IgnoreCase) || Regex.IsMatch(gpu, @"\bArc\b", RegexOptions.IgnoreCase);
        s.Detail = strong ? "full" : "reduced";
        s.TextureSkip = vram >= 12 ? 0 : strong ? 1 : 2;
        s.FrameGen = info.FsrDir != "";
        s.FrameGenMax = 20;
        s.Fps = 60;
        s.ShaderThreads = Math.Max(1, info.Threads / 2);
    }

    // ---- game patch ----
    static string U32(int n) => Convert.ToHexString(BitConverter.GetBytes(n));
    static string F32(float n) => Convert.ToHexString(BitConverter.GetBytes(n));
    static string Table(IEnumerable<Pixels> sizes) => string.Concat(sizes.Select(p => U32(p.W) + U32(p.H)));

    public static JsonObject BuildPatch(Settings s)
    {
        static JsonObject Write(string offset, string off, string on) => new() { ["offset"] = offset, ["off"] = off, ["on"] = on };
        var mods = new JsonArray();
        void Mod(string name, params JsonNode?[] memory) => mods.Add((JsonNode)new JsonObject { ["name"] = name, ["memory"] = new JsonArray(memory) });

        var output = OutputOf(s);
        var render = RenderSize(s);
        var stock = Enumerable.Range(0, 16).Select(i => new Pixels(3840 - i * 128, 2160 - i * 72)).ToArray();
        var sizes = stock.Select(p => p.W > output.W ? new Pixels(output.W, output.H) : p).ToArray();
        var index = Array.FindLastIndex(sizes, p => p.W == render.W);
        if (index < 0) { index = 15; sizes[15] = render; }
        if (Table(sizes) != Table(stock)) Mod($"Size table: at most {output.W}x{output.H}", Write("1A785E0", Table(stock), Table(sizes)));
        if (output.W != 3840)
        {
            string w = U32(output.W), h = U32(output.H), w4 = U32(3840), h4 = U32(2160);
            Mod($"Output {output.W}x{output.H}",
                Write("D5C5D2", "48B9" + w4 + h4, "48B9" + w + h),
                Write("D5CA0A", "C705DC625A04" + h4, "C705DC625A04" + h),
                Write("D5CA14", "C70572EA2704" + w4, "C70572EA2704" + w),
                Write("D5E3C4", "817B24" + w4, "817B24" + w),
                Write("D5E3CD", "817B28" + h4, "817B28" + h),
                Write("D5E445", "48BA" + w4 + h4, "48BA" + w + h));
        }
        Mod($"Lock render size at {render.W}x{render.H}", Write("D5E33C", "8B8B48783200", "B9" + U32(index) + "90"));
        if (s.Fps == 60)
            Mod("Unlock 30 FPS flip rate in Quality mode (60 FPS)",
                Write("D5E86E", "0FB683077532008D740001", "0FB6830775320089C69090"),
                Write("D5E821", "0FB6B307753200FFC6", "0FB6B3077532009090"));
        var detail = Details.First(d => d.Id == s.Detail);
        if (detail.Lod != 0)
        {
            var memory = new List<JsonNode?> { Write("1F9BFC4", F32(1), F32(detail.Lod)), Write("1F9BFC8", U32(0), U32(detail.Sun - 4)) };
            if (detail.Small) memory.AddRange([Write("1F9BFCC", U32(0), F32(0.05f)), Write("1346B8C", "41BF0800000083F808", "41BF0200000083F802")]);
            Mod($"World detail: {detail.Name}", memory.ToArray());
        }
        return new JsonObject
        {
            ["name"] = "Ghost of Yotei", ["id"] = TitleId, ["version"] = GameVersion, ["process"] = "eboot.bin",
            ["credits"] = "Resolution lock and detail values from github.com/Erlou93/KytyPS5-Yotei (GPL-2.0, author Erlou)", ["mods"] = mods,
        };
    }

    // ---- command line, for an emulator that does not know config.json ----
    public static string[] SplitArgs(string text) => Regex.Matches(text, """(?:"[^"]*"|[^\s"])+""").Select(m => m.Value.Replace("\"", "")).ToArray();

    public static bool MouseLookOn(Settings s, bool padConnected) => s.MouseLook == "always" || (s.MouseLook == "auto" && !padConnected);
    static string Num(double n) => n.ToString(CultureInfo.InvariantCulture);

    /// "Control=Key" for everything the emulator's --keymap takes.
    public static List<string> Keymap(Settings s, bool mouseLook)
    {
        var entries = new List<string>();
        string Key(GameControl c) => s.Keys.GetValueOrDefault(c.Id, "");
        string Pad(GameControl c) => s.PadKeys.GetValueOrDefault(c.Id, "");
        entries.AddRange(Controls.Where(c => Key(c) != "").Select(c => $"{c.Id}={Key(c)}"));
        if (entries.Count == 0) entries.Add("Keyboard=Disabled");
        // Only sent when changed, so an untouched controller keeps the emulator's own layout.
        if (Controls.Any(c => Pad(c) != (c.Pad ?? "")))
        {
            var pad = Controls.Where(c => Pad(c) != "").Select(c => $"Pad:{c.Id}={Pad(c)}").ToArray();
            entries.AddRange(pad.Length > 0 ? pad : ["Pad=Disabled"]);
        }
        if (s.MouseSpeed != 1) entries.Add("MouseSensitivity=" + Num(s.MouseSpeed));
        if (mouseLook) entries.Add("MouseLook=On");
        return entries;
    }

    public static (List<string> Args, Dictionary<string, string> Env) BuildLaunch(Settings s, LaunchFacts facts)
    {
        var output = OutputOf(s);
        var args = new List<string> { "--game", facts.GameDir, "--game-patch", facts.PatchFile, "--screen-width", output.W.ToString(), "--screen-height", output.H.ToString() };
        void Flag(bool on, params string[] names) { if (on) args.AddRange(names); }
        Flag(s.Fullscreen, "--fullscreen", "--hide-cursor");
        Flag(s.Hdr, "--hdr");
        Flag(s.Stretch, "--stretch");
        Flag(s.PresentMode != "Mailbox", "--present-mode", s.PresentMode);
        Flag(s.Gpu >= 0, "--gpu", s.Gpu.ToString());
        Flag(s.SkipIntro, "--no-splash", "--skip-notice-screen");
        Flag(true, "--readback-linear-images", "--shader-cache", "--shader-list");
        Flag(s.Compile == "auto", "--auto-pause-on-compile");
        Flag(s.Compile == "always", "--pause-on-compile");
        Flag(s.Overlay, "--perf-overlay");
        Flag(s.RayTracing, "--native-rt");
        if (s.Upscaler == "dlss" && facts.DlssDir != "")
        {
            Flag(true, "--fsr3-to-dlss", "--dlss-folder", facts.DlssDir);
            Flag(s.DlssPreset != "", "--dlss-preset", s.DlssPreset);
        }
        Flag(s.FrameGen && facts.FsrDir != "", "--frame-generation", "--frame-generation-max", Num(s.FrameGenMax), "--fsr-folder", facts.FsrDir);
        Flag(s.TextureSkip != 1, "--skip-texture-levels", s.TextureSkip.ToString());
        Flag(s.LightMode == "mine", "--controller-color", s.LightColor);
        Flag(s.Vibration != 100, "--controller-vibration", Num(s.Vibration));
        Flag(s.Speaker != 50, "--controller-volume", Num(s.Speaker));
        Flag(s.Language != 1, "--console-language", s.Language.ToString());
        Flag(s.Audio != "TV", "--audio-output", s.Audio);
        Flag(s.Audio3d, "--audio-3d");
        Flag(!s.TrophyNotice, "--no-trophy-notifications");
        Flag(s.TrophyNotice && s.TrophySeconds != 6, "--trophy-duration", Num(s.TrophySeconds));
        Flag(s.AmdCpu, "--amd-cpu");
        // An old emulator does not start with Esc as a key.
        args.AddRange(Keymap(s, MouseLookOn(s, facts.PadConnected) && facts.MouseLookOption).Where(e => !e.EndsWith("=Escape")).SelectMany(e => new[] { "--keymap", e }));
        if (s.Logs) Flag(true, "--printf-direction", "File", "--printf-output-file", "_kyty_launcher.txt");
        else Flag(true, "--printf-direction", "Silent");
        args.AddRange(SplitArgs(s.Extra));
        var env = new Dictionary<string, string>
        {
            ["KYTY_PERF_LOG"] = s.Logs ? "1" : "0", ["KYTY_ASYNC_COMPUTE"] = "0", ["KYTY_GPU_PROFILE"] = "0", ["KYTY_READ_AHEAD"] = "1", ["KYTY_SHADER_THREADS"] = Num(s.ShaderThreads),
            ["KYTY_AUTO_PAUSE_WAIT_WORDS"] = Num(s.WaitWords), ["KYTY_AUTO_PAUSE_DRAW_WORDS"] = Num(s.DrawWords), ["KYTY_AUTO_PAUSE_SUM_WORDS"] = Num(s.SumWords),
        };
        if (!s.LeaveOutDraws) env["KYTY_AUTO_PAUSE_SKIP"] = "0";
        if (!s.SkipNonPausing) env["KYTY_ASYNC_SKIP_NONPAUSING"] = "0";
        return (args, env);
    }

    // ---- key names ----
    /// The emulator reads SDL key names. A non-Latin layout (Arabic, Japanese) falls back to the key's place. "" when the emulator does not know the key.
    public static string KeyName(PhysicalKey place, string? symbol, bool shift)
    {
        var code = place.ToString();
        if (code.StartsWith("NumPad"))
        {
            var rest = code[6..];
            if (rest.Length == 1 && char.IsDigit(rest[0])) return "Keypad " + rest;
            var sign = rest switch { "Enter" => "Enter", "Divide" => "/", "Multiply" => "*", "Subtract" => "-", "Add" => "+", "Decimal" => ".", "Equal" => "=", "Comma" => ",", _ => "" };
            return sign == "" ? "" : "Keypad " + sign;
        }
        if (code.StartsWith("Digit")) return code[5..];
        var named = place switch
        {
            PhysicalKey.Space or PhysicalKey.Backspace or PhysicalKey.Tab or PhysicalKey.Insert or PhysicalKey.Delete or PhysicalKey.Home or PhysicalKey.End or PhysicalKey.PageUp
                or PhysicalKey.PageDown or PhysicalKey.CapsLock or PhysicalKey.ScrollLock or PhysicalKey.Pause or PhysicalKey.PrintScreen or PhysicalKey.Escape => code,
            PhysicalKey.Enter => "Return", PhysicalKey.ArrowUp => "Up", PhysicalKey.ArrowDown => "Down", PhysicalKey.ArrowLeft => "Left", PhysicalKey.ArrowRight => "Right",
            PhysicalKey.ShiftLeft or PhysicalKey.ShiftRight => "Left Shift", PhysicalKey.ControlLeft or PhysicalKey.ControlRight => "Left Ctrl",
            PhysicalKey.AltLeft or PhysicalKey.AltRight => "Left Alt", PhysicalKey.NumLock => "Numlock", _ => "",
        };
        if (named != "") return named;
        if (Regex.IsMatch(code, @"^F\d{1,2}$")) return code;
        if (symbol is { Length: 1 } && char.IsAsciiLetter(symbol[0])) return symbol.ToUpperInvariant();
        if (code.Length == 1) return code;
        // Other Latin letters and marks by what they print: the emulator looks names up in the same layout.
        if (!shift && symbol is { Length: 1 } && (symbol[0] is > ' ' and <= '~' || (char.IsLetter(symbol[0]) && symbol[0] is >= '\u00aa' and <= '\u024f'))) return symbol;
        return place switch
        {
            PhysicalKey.Semicolon => ";", PhysicalKey.Quote => "'", PhysicalKey.Comma => ",", PhysicalKey.Period => ".", PhysicalKey.Slash => "/", PhysicalKey.Backslash => "\\",
            PhysicalKey.BracketLeft => "[", PhysicalKey.BracketRight => "]", PhysicalKey.Minus => "-", PhysicalKey.Equal => "=", PhysicalKey.Backquote => "`", _ => "",
        };
    }
    public static string MouseName(PointerUpdateKind kind) => kind switch
    {
        PointerUpdateKind.LeftButtonPressed => "Mouse:Left", PointerUpdateKind.MiddleButtonPressed => "Mouse:Middle", PointerUpdateKind.RightButtonPressed => "Mouse:Right",
        PointerUpdateKind.XButton1Pressed => "Mouse:X1", PointerUpdateKind.XButton2Pressed => "Mouse:X2", _ => "",
    };

    /// What a stored key or controller button is called on the screen.
    public static string Label(string input) => input switch
    {
        "Mouse:Left" => "Left click", "Mouse:Right" => "Right click", "Mouse:Middle" => "Middle click", "Mouse:X1" => "Mouse back", "Mouse:X2" => "Mouse forward",
        "Return" => "Enter", "Left Shift" => "Shift", "Left Ctrl" => "Ctrl", "Left Alt" => "Alt",
        "Up" => "Arrow up", "Down" => "Arrow down", "Left" => "Arrow left", "Right" => "Arrow right",
        "South" => "Cross", "East" => "Circle", "West" => "Square", "North" => "Triangle", "LeftShoulder" => "L1", "RightShoulder" => "R1", "LeftTrigger" => "L2", "RightTrigger" => "R2",
        "Back" => "Create", "Start" => "Options", "LeftStick" => "L3", "RightStick" => "R3", "DpadUp" => "D-pad up", "DpadDown" => "D-pad down", "DpadLeft" => "D-pad left",
        "DpadRight" => "D-pad right", "Guide" => "PS", _ => input,
    };

    /// One key does one thing: the control that had it loses it. Returns the new table and that control's id or "".
    public static (Dictionary<string, string> Map, string Lost) Bind(Dictionary<string, string> map, string id, string input)
    {
        var lost = input == "" ? "" : map.FirstOrDefault(p => p.Key != id && p.Value == input).Key ?? "";
        var next = new Dictionary<string, string>(map) { [id] = input };
        if (lost != "") next[lost] = "";
        return (next, lost);
    }
}
