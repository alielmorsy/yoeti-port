using System.ComponentModel;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace Yotei;

/// Everything the player can change. Config puts it into config.json; the names here are those of the old settings.json.
public sealed class Settings : INotifyPropertyChanged
{
    public event PropertyChangedEventHandler? PropertyChanged;

    void Set<T>(ref T field, T value, [CallerMemberName] string? name = null)
    {
        if (EqualityComparer<T>.Default.Equals(field, value)) return;
        field = value;
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));
    }

    string emulatorExe = "", gameDir = "", dlssDir = "", fsrDir = "", output = "2560x1440", scale = "quality", upscaler = "dlss", dlssPreset = "",
        detail = "full", presentMode = "Mailbox", mouseLook = "auto", lightMode = "game", lightColor = "#F0AE14", audio = "TV", compile = "auto", extra = "";
    bool frameGen = true, rayTracing = true, fullscreen = true, hdr, stretch, backup = true, minimize = true, audio3d, skipIntro = true, overlay = true, logs,
        trophyNotice = true, above, amdCpu, checkUpdates = true, suggested, leaveOutDraws = true, skipNonPausing = true;
    int fps = 60, textureSkip = 1, gpu = -1, language = 1;
    double frameGenMax = 20, mouseSpeed = 1, vibration = 100, speaker = 50, trophySeconds = 6, shaderThreads = 8, waitWords = 90000, drawWords = 90000, sumWords = 270000;
    string[] patches = [];
    Dictionary<string, string> keys = Logic.Preset("mouse"), padKeys = Logic.Preset("pad");

    public int Version { get; set; } = 1;
    /// One of Info.Exes by name, or "" for the newest.
    public string EmulatorExe { get => emulatorExe; set => Set(ref emulatorExe, value ?? ""); }
    /// This and the next two: "" is automatic. A relative path counts from Emulator.Root.
    public string GameDir { get => gameDir; set => Set(ref gameDir, value); }
    public string DlssDir { get => dlssDir; set => Set(ref dlssDir, value); }
    public string FsrDir { get => fsrDir; set => Set(ref fsrDir, value); }
    public string Output { get => output; set => Set(ref output, value ?? output); }
    public string Scale { get => scale; set => Set(ref scale, value ?? scale); }
    public string Upscaler { get => upscaler; set => Set(ref upscaler, value ?? upscaler); }
    public string DlssPreset { get => dlssPreset; set => Set(ref dlssPreset, value); }
    public int Fps { get => fps; set => Set(ref fps, value); }
    public bool FrameGen { get => frameGen; set => Set(ref frameGen, value); }
    public double FrameGenMax { get => frameGenMax; set => Set(ref frameGenMax, Math.Round(value)); }
    public bool RayTracing { get => rayTracing; set => Set(ref rayTracing, value); }
    public string Detail { get => detail; set => Set(ref detail, value ?? detail); }
    public int TextureSkip { get => textureSkip; set => Set(ref textureSkip, value); }
    public bool Fullscreen { get => fullscreen; set => Set(ref fullscreen, value); }
    public bool Hdr { get => hdr; set => Set(ref hdr, value); }
    public bool Stretch { get => stretch; set => Set(ref stretch, value); }
    public string PresentMode { get => presentMode; set => Set(ref presentMode, value ?? presentMode); }
    public int Gpu { get => gpu; set => Set(ref gpu, value); }
    /// Control id -> key or controller button. Replace the whole table to change it, so that everybody hears of it.
    public Dictionary<string, string> Keys { get => keys; set => Set(ref keys, value); }
    public Dictionary<string, string> PadKeys { get => padKeys; set => Set(ref padKeys, value); }
    public string MouseLook { get => mouseLook; set => Set(ref mouseLook, value ?? mouseLook); }
    public double MouseSpeed { get => mouseSpeed; set => Set(ref mouseSpeed, Math.Round(value, 1)); }
    public string LightMode { get => lightMode; set => Set(ref lightMode, value ?? lightMode); }
    public string LightColor { get => lightColor; set => Set(ref lightColor, value); }
    public double Vibration { get => vibration; set => Set(ref vibration, Math.Round(value)); }
    public double Speaker { get => speaker; set => Set(ref speaker, Math.Round(value)); }
    public bool Backup { get => backup; set => Set(ref backup, value); }
    public bool Minimize { get => minimize; set => Set(ref minimize, value); }
    public int Language { get => language; set => Set(ref language, value); }
    public string Audio { get => audio; set => Set(ref audio, value ?? audio); }
    public bool Audio3d { get => audio3d; set => Set(ref audio3d, value); }
    public bool SkipIntro { get => skipIntro; set => Set(ref skipIntro, value); }
    public bool Overlay { get => overlay; set => Set(ref overlay, value); }
    public bool Logs { get => logs; set => Set(ref logs, value); }
    public bool TrophyNotice { get => trophyNotice; set => Set(ref trophyNotice, value); }
    public double TrophySeconds { get => trophySeconds; set => Set(ref trophySeconds, Math.Round(value)); }
    public bool Above { get => above; set => Set(ref above, value); }
    public string Compile { get => compile; set => Set(ref compile, value ?? compile); }
    public double ShaderThreads { get => shaderThreads; set => Set(ref shaderThreads, Math.Round(value)); }
    public bool AmdCpu { get => amdCpu; set => Set(ref amdCpu, value); }
    public string Extra { get => extra; set => Set(ref extra, value ?? ""); }

    /// Look for new versions on the internet.
    public bool CheckUpdates { get => checkUpdates; set => Set(ref checkUpdates, value); }
    /// The settings were fitted to this PC once, or somebody chose them.
    public bool Suggested { get => suggested; set => Set(ref suggested, value); }
    /// File names from game_patches. Replace the whole list to change it.
    public string[] Patches { get => patches; set => Set(ref patches, value); }
    // When Compile is "auto": sizes in words of compiled shader code.
    public double WaitWords { get => waitWords; set => Set(ref waitWords, Math.Round(value)); }
    public double DrawWords { get => drawWords; set => Set(ref drawWords, Math.Round(value)); }
    public double SumWords { get => sumWords; set => Set(ref sumWords, Math.Round(value)); }
    public bool LeaveOutDraws { get => leaveOutDraws; set => Set(ref leaveOutDraws, value); }
    public bool SkipNonPausing { get => skipNonPausing; set => Set(ref skipNonPausing, value); }

    public JsonObject ToNode() => JsonSerializer.SerializeToNode(this, SettingsJson.Default.Settings)!.AsObject();
    public string ToJson() => JsonSerializer.Serialize(this, SettingsJson.Default.Settings);
    public Settings Copy() => Parse(ToJson());

    static readonly Dictionary<string, string[]> Allowed = new()
    {
        ["output"] = Logic.Outputs.Select(o => o.Id).ToArray(), ["scale"] = Logic.Scales.Select(o => o.Id).ToArray(), ["detail"] = Logic.Details.Select(o => o.Id).ToArray(),
        ["upscaler"] = ["dlss", "game"], ["presentMode"] = ["Fifo", "Mailbox", "Immediate"], ["mouseLook"] = ["auto", "always", "never"],
        ["lightMode"] = ["game", "mine"], ["compile"] = ["auto", "always", "never"], ["audio"] = ["TV", "Headphones", "SoundBar", "AVReceiver"],
    };
    static readonly Dictionary<string, (double Low, double High)> Ranges = new()
    {
        ["frameGenMax"] = (1, 100), ["textureSkip"] = (0, 4), ["mouseSpeed"] = (0.1, 5), ["vibration"] = (0, 100), ["speaker"] = (0, 100),
        ["shaderThreads"] = (1, 64), ["trophySeconds"] = (5, 10), ["language"] = (0, 30), ["gpu"] = (-1, 16),
        ["waitWords"] = (0, 1000000), ["drawWords"] = (0, 1000000), ["sumWords"] = (0, 1000000),
    };
    static readonly string[] Whole = ["textureSkip", "language", "gpu"];

    /// A damaged or older settings file must never stop the launcher: bad values fall back one by one.
    public static Settings Parse(string text) => Config.Parse(text) is { } saved ? Parse(saved) : new Settings();
    public static Settings Parse(JsonObject saved)
    {
        var merged = new Settings().ToNode();
        foreach (var (key, normal) in merged.ToArray())
        {
            if (saved[key] is not { } value || normal == null) continue;
            var kind = value.GetValueKind();
            if (normal is JsonObject table)
            {
                if (value is JsonObject given)
                    foreach (var (id, _) in table.ToArray()) if (given[id]?.GetValueKind() == JsonValueKind.String) table[id] = given[id]!.GetValue<string>();
            }
            else if (normal is JsonArray)
            {
                if (value is JsonArray list) merged[key] = new JsonArray(list.Where(x => x?.GetValueKind() == JsonValueKind.String).Select(x => x!.DeepClone()).ToArray());
            }
            else if (kind == JsonValueKind.String && normal.GetValueKind() == JsonValueKind.String)
            {
                var word = value.GetValue<string>();
                if (Allowed.TryGetValue(key, out var words) ? words.Contains(word) : !word.Contains('\0')) merged[key] = word;
            }
            else if (kind == JsonValueKind.Number && normal.GetValueKind() == JsonValueKind.Number)
            {
                var number = value.GetValue<double>();
                if (key == "fps") { if (number is 30 or 60) merged[key] = (int)number; }
                else if (Ranges.TryGetValue(key, out var range))
                {
                    number = Math.Clamp(number, range.Low, range.High);
                    if (Whole.Contains(key)) merged[key] = (int)number; else merged[key] = number;
                }
            }
            else if (kind is JsonValueKind.True or JsonValueKind.False && normal.GetValueKind() is JsonValueKind.True or JsonValueKind.False) merged[key] = kind == JsonValueKind.True;
        }
        var result = merged.Deserialize(SettingsJson.Default.Settings)!;
        if (!Regex.IsMatch(result.LightColor, "^#[0-9a-fA-F]{6}$")) result.LightColor = "#F0AE14";
        if (!Regex.IsMatch(result.DlssPreset, "^[A-O]?$")) result.DlssPreset = "";
        return result;
    }
}

[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
[JsonSerializable(typeof(Settings))]
partial class SettingsJson : JsonSerializerContext;
