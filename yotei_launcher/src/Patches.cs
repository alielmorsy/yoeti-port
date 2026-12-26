using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Yotei;

/// One file from game_patches. Fault: why it can never be used, or null. Picture: it changes what the Picture page sets.
public sealed record GamePatch(string File, string Title, string Text, JsonObject? Body, string? Fault, bool Picture = false);

/// The player's extra game patches, and one file out of them and the launcher's own.
public static class Patches
{
    sealed record Write(string Mod, ulong From, ulong To);

    public static GamePatch[] Load(string folder) => !Directory.Exists(folder) ? []
        : Directory.GetFiles(folder, "*.json").Order(StringComparer.OrdinalIgnoreCase).Select(f =>
        {
            try { return Read(Path.GetFileName(f), File.ReadAllText(f)); }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { return new(Path.GetFileName(f), Path.GetFileName(f), "", null, e.Message); }
        }).ToArray();

    // Every place the Picture page can write to, with any choice. Size, frame limit and detail have one switch, not two.
    static readonly List<Write> OfPicture = Writes(Logic.BuildPatch(new Settings { Output = "1920x1080", Fps = 60, Detail = "low" }))!;
    static bool Meet(Write a, Write b) => a.From < b.To && b.From < a.To;

    public static GamePatch Read(string file, string text)
    {
        var body = Config.Parse(text);
        string Of(string key) => body?[key]?.ToString() ?? "";
        var mods = body == null ? [] : Mods(body).Select(m => m["name"]?.ToString() ?? "").Where(n => n != "").ToArray();
        // Many files carry only the game's name there.
        var named = Of("name") != "" && Of("name").Replace('ō', 'o') != "Ghost of Yotei";
        var title = named ? Of("name") : mods.Length > 0 ? string.Join(", ", mods) : file;
        var fault = body == null || Writes(body) is not { } writes ? "This file is damaged."
            : Of("id") != Logic.TitleId || !Of("process").Equals("eboot.bin", StringComparison.OrdinalIgnoreCase) ? "This patch is for another game."
            : Of("version") != Logic.GameVersion ? $"This patch is for version {Of("version")} of the game."
            : writes.Count == 0 ? "Nothing in this file is turned on." : null;
        return new(file, title, named && mods.Length > 0 ? $"{file}: {string.Join(", ", mods)}" : file, body, fault, fault == null && Writes(body!)!.Any(w => OfPicture.Any(o => Meet(w, o))));
    }

    static IEnumerable<JsonObject> Mods(JsonObject body) => (body["mods"] as JsonArray ?? []).OfType<JsonObject>().Where(m => m["enabled"]?.GetValueKind() != JsonValueKind.False);

    // Null when something in it would make the emulator stop. shortcut: offsets count from the module's start, like the launcher's own;
    // a file made for another base is not recognised, add its base when such a patch turns up.
    static List<Write>? Writes(JsonObject body)
    {
        if (body["mods"] is not JsonArray) return null;
        var all = new List<Write>();
        foreach (var mod in Mods(body))
        {
            if (mod["name"]?.GetValueKind() != JsonValueKind.String || mod["memory"] is not JsonArray memory) return null;
            foreach (var entry in memory)
            {
                string Of(string key) => (entry as JsonObject)?[key]?.ToString() ?? "";
                string offset = Of("offset"), off = Of("off"), on = Of("on");
                if (offset.StartsWith("0x", StringComparison.OrdinalIgnoreCase)) offset = offset[2..];
                if (!ulong.TryParse(offset, NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out var from) || on == "" || on.Length % 2 != 0 || on.Length != off.Length || !(on + off).All(char.IsAsciiHexDigit)) return null;
                all.Add(new(mod["name"]!.ToString(), from, from + (ulong)on.Length / 2));
            }
        }
        return all;
    }

    /// The patch for this start, and for every file that cannot be used now the reason. Between two that do not fit together the first one in the list stays.
    public static (JsonObject Patch, Dictionary<string, string> Refused) Combine(Settings s, GamePatch[] files)
    {
        var patch = Logic.BuildPatch(s);
        var taken = Writes(patch)!.Select(w => (Write: w, By: "the launcher itself")).ToList();
        var refused = new Dictionary<string, string>();
        foreach (var file in files.OrderBy(f => !s.Patches.Contains(f.File)))
        {
            if (file.Fault != null) { refused[file.File] = file.Fault; continue; }
            if (file.Picture) { refused[file.File] = "Not used: the Picture page sets this."; continue; }
            var writes = Writes(file.Body!)!;
            if (taken.FirstOrDefault(t => writes.Any(w => Meet(w, t.Write))) is { Write: not null } hit)
            {
                refused[file.File] = $"Not used: it changes the same place in the game as “{hit.Write.Mod}”, set by {hit.By}.";
                continue;
            }
            if (!s.Patches.Contains(file.File)) continue;
            taken.AddRange(writes.Select(w => (w, "another patch you chose")));
            foreach (var mod in Mods(file.Body!)) patch["mods"]!.AsArray().Add((JsonNode)mod.DeepClone());
            if (file.Body!["credits"]?.ToString() is { Length: > 0 } credits) patch["credits"] = $"{patch["credits"]}; {file.File}: {credits}";
        }
        return (patch, refused);
    }
}
