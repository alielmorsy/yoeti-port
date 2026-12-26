using System.Diagnostics;
using System.IO.Compression;
using System.Security.Cryptography;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Yotei;

/// One published version of launcher and emulator.
public sealed record Release(Version Number, bool Pre, DateTime Date, Remote Package)
{
    public string Notes => $"https://github.com/{Updates.Home}/releases/tag/v{Number}";
}

/// Libraries of another company, fetched from that company's own repository. Main: the file whose version is shown.
public sealed record Kit(string Name, string Maker, string Repo, string Folder, (string From, string As)[] Files, string Main, string Licence, bool TagIsVersion);
public sealed record KitNews(string Tag, Remote[] Files);

/// New versions, the libraries of NVIDIA and AMD, and game patches.
/// Everything is first complete in root/_update/new, then "ready" is written, then the files change places. What was cut off after "ready" is finished at the next start.
public static class Updates
{
    public const string Home = "alielmorsy/yotei-port", EmulatorExe = "kyty_emulator.exe", LauncherExe = "YoteiLauncher.exe";

    public static readonly Kit Dlss = new("DLSS", "NVIDIA", "NVIDIA/DLSS", "dlss", [("lib/Windows_x86_64/rel/nvngx_dlss.dll", "nvngx_dlss.dll")],
        "nvngx_dlss.dll", "https://github.com/NVIDIA/DLSS/blob/main/LICENSE.txt", true);
    public static readonly Kit Fsr = new("FSR", "Advanced Micro Devices", "GPUOpen-LibrariesAndSDKs/FidelityFX-SDK", "fsr",
        [
            ("Kits/FidelityFX/signedbin/amd_fidelityfx_loader_vk.dll", "amd_fidelityfx_loader_vk.dll"),
            ("Kits/FidelityFX/signedbin/amd_fidelityfx_framegeneration_vk.dll", "amd_fidelityfx_framegeneration_vk.dll"),
            ("docs/license.md", "LICENSE-AMD-FidelityFX.md"),
        ],
        "amd_fidelityfx_framegeneration_vk.dll", "https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/main/docs/license.md", false);

    // What a package may never touch, besides every name with a _ in front.
    static readonly string[] Players = ["game", "dlss", "versions", "config.json", "game_patch.json"];
    const string Patches = "game_patches", Record = "_fetched.txt";

    // The tests put their own in here.
    internal static Func<bool> GameRuns = Emulator.AnyRunning;
    internal static Func<string, Version?> VersionOf = FileVersion;

    static Version? FileVersion(string file)
    {
        if (!File.Exists(file)) return null;
        var v = FileVersionInfo.GetVersionInfo(file);
        return (v.FileMajorPart, v.FileMinorPart, v.FileBuildPart) == (0, 0, 0) ? null
            : v.FilePrivatePart == 0 ? new(v.FileMajorPart, v.FileMinorPart, v.FileBuildPart) : new(v.FileMajorPart, v.FileMinorPart, v.FileBuildPart, v.FilePrivatePart);
    }

    /// The version in root. An emulator without a number of its own counts as the launcher's. Null: no emulator there.
    public static Version? Present(string root)
    {
        if (!File.Exists(Path.Combine(root, EmulatorExe))) return null;
        var v = VersionOf(Path.Combine(root, EmulatorExe)) ?? typeof(Updates).Assembly.GetName().Version!;
        return new(v.Major, v.Minor, v.Build);
    }

    /// The names in versions/ that hold an emulator, newest first.
    public static string[] Kept(string root)
    {
        var folder = new DirectoryInfo(Path.Combine(root, "versions"));
        return !folder.Exists ? [] : folder.GetDirectories().Where(d => File.Exists(Path.Combine(d.FullName, EmulatorExe))).Select(d => d.Name)
            .OrderByDescending(n => Version.TryParse(n.Split('_')[0], out var v) ? v : new()).ThenByDescending(n => n).ToArray();
    }

    // ---- questions to GitHub ----
    /// Newest first. Only those with a package for this launcher.
    public static async Task<Release[]> Releases(CancellationToken stop = default)
    {
        var found = new List<Release>();
        foreach (var r in await Downloads.Ask($"repos/{Home}/releases?per_page=100", stop) as JsonArray ?? [])
        {
            var tag = (string?)r?["tag_name"] ?? "";
            if (!Regex.IsMatch(tag, @"^v\d{1,5}\.\d{1,5}\.\d{1,5}\z") || (bool?)r!["draft"] == true) continue;
            if ((r["assets"] as JsonArray)?.FirstOrDefault(a => (string?)a?["name"] == $"yotei-port-{tag}-windows-x64.zip") is not { } file) continue;
            var digest = (string?)file["digest"] ?? "";
            found.Add(new(Version.Parse(tag[1..]), (bool?)r["prerelease"] == true, (DateTime?)r["published_at"] ?? default,
                new((string)file["name"]!, (long)file["size"]!, digest.StartsWith("sha256:") ? digest[7..] : "", (string)file["browser_download_url"]!)));
        }
        return found.OrderByDescending(r => r.Number).ToArray();
    }

    static async Task<Remote[]> Folder(string repo, string folder, string at, CancellationToken stop) =>
        (await Downloads.Ask($"repos/{repo}/contents/{folder}{(at == "" ? "" : "?ref=" + Uri.EscapeDataString(at))}", stop) as JsonArray ?? [])
            .Where(f => (string?)f?["type"] == "file").Select(f => new Remote((string)f!["name"]!, (long)f["size"]!, (string)f["sha"]!, (string)f["download_url"]!)).ToArray();

    public static async Task<KitNews> News(Kit kit, CancellationToken stop = default)
    {
        var tag = (string?)(await Downloads.Ask($"repos/{kit.Repo}/releases/latest", stop))?["tag_name"] ?? throw new InvalidDataException($"No version of {kit.Name} was found.");
        var files = new List<Remote>();
        foreach (var folder in kit.Files.GroupBy(f => Path.GetDirectoryName(f.From)!.Replace('\\', '/')))
        {
            var there = await Folder(kit.Repo, folder.Key, tag, stop);
            foreach (var (from, name) in folder)
                files.Add((there.FirstOrDefault(f => f.Name == Path.GetFileName(from)) ?? throw new InvalidDataException($"{kit.Name} {tag} has no {Path.GetFileName(from)}.")) with { Name = name });
        }
        return new(tag, files.ToArray());
    }

    public static Version? Have(string root, Kit kit) => VersionOf(Path.Combine(root, kit.Folder, kit.Main));

    /// The files in root are these, or newer ones.
    public static bool IsNewest(string root, Kit kit, KitNews news)
    {
        var folder = Path.Combine(root, kit.Folder);
        if (kit.TagIsVersion && Version.TryParse(news.Tag.TrimStart('v'), out var tag) && Have(root, kit) is { } have && have >= tag) return true;
        return news.Files.All(f => new FileInfo(Path.Combine(folder, f.Name)) is { Exists: true } file && file.Length == f.Size && Downloads.Blob(File.ReadAllBytes(file.FullName)) == f.Hash);
    }

    // ---- changing root ----
    static string Work(string root) => Path.Combine(root, "_update");
    static string New(string root) => Path.Combine(root, "_update", "new");
    static string Ready(string root) => Path.Combine(root, "_update", "ready");
    static void MustRest() { if (GameRuns()) throw new InvalidOperationException("Close the game first."); }

    /// One change of root from start to end: nothing in root has changed when it fails or is cancelled.
    static async Task Change(string root, Func<Task> prepare, CancellationToken stop, Action? swapping = null)
    {
        MustRest();
        if (File.Exists(Ready(root))) throw new InvalidOperationException("An earlier update was cut off. Start the launcher again to finish it.");
        Clean(root);
        if (Directory.Exists(New(root))) throw new IOException("The folder _update is in use by another program.");
        try
        {
            Directory.CreateDirectory(New(root));
            await prepare();
            stop.ThrowIfCancellationRequested();
            swapping?.Invoke();
            await Task.Run(() => { if (Files(New(root)).Length > 0) { MustRest(); WriteThrough(Ready(root), []); Swap(root, false); } }, CancellationToken.None);
        }
        finally { if (!File.Exists(Ready(root))) await Task.Run(() => Clean(root), CancellationToken.None); }
    }

    /// Finishes at the start of the launcher what was cut off. True: something was finished.
    public static bool Finish(string root)
    {
        if (!Directory.Exists(Work(root))) return false;
        var ready = File.Exists(Ready(root));
        if (ready) { if (GameRuns()) return false; Swap(root, true); }
        Clean(root);
        return ready;
    }

    /// A launcher that was just replaced still runs, so its old file stays until the next start.
    static void Clean(string root)
    {
        try { if (Directory.Exists(Work(root))) Directory.Delete(Work(root), true); }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException) { }
    }

    static string[] Files(string folder) => Directory.GetFiles(folder, "*", SearchOption.AllDirectories).Select(f => Path.GetRelativePath(folder, f)).ToArray();

    /// Only renames from here on: they need no room and work on running programs. The programs come last, the launcher at the very end, as it is the one that can finish this.
    static void Swap(string root, bool resumed)
    {
        var old = Enumerable.Range(1, 999).Select(i => Path.Combine(Work(root), "old" + i)).First(d => !Directory.Exists(d));
        var done = new List<(string File, bool Had)>();
        try
        {
            foreach (var file in Files(New(root)).OrderBy(f => f == LauncherExe ? 3 : f == EmulatorExe ? 1 : f.Contains('\\') ? 0 : 2))
            {
                string to = Path.Combine(root, file), aside = Path.Combine(old, file);
                Directory.CreateDirectory(Path.GetDirectoryName(to)!);
                Directory.CreateDirectory(Path.GetDirectoryName(aside)!);
                var had = File.Exists(to);
                if (had) Move(to, aside);
                done.Add((file, had));
                Move(Path.Combine(New(root), file), to);
            }
        }
        catch when (!resumed)
        {
            foreach (var (file, had) in Enumerable.Reverse(done))
            {
                var to = Path.Combine(root, file);
                if (File.Exists(to)) Move(to, Path.Combine(New(root), file));
                if (had) Move(Path.Combine(old, file), to);
            }
            File.Delete(Ready(root));
            throw;
        }
        File.Delete(Ready(root));
    }

    /// A virus scanner may hold a fresh file for a moment.
    static void Move(string from, string to)
    {
        for (var i = 0; ; i++)
            try { File.Move(from, to); return; }
            catch (Exception e) when (i < 10 && File.Exists(from) && !File.Exists(to) && e is IOException or UnauthorizedAccessException) { Thread.Sleep(100); }
    }

    static void WriteThrough(string file, byte[] data)
    {
        using var to = File.Create(file);
        to.Write(data);
        to.Flush(true);
    }

    static void Room(string root, long bytes)
    {
        long free;
        try { free = new DriveInfo(Path.GetPathRoot(root)!).AvailableFreeSpace; } catch (ArgumentException) { return; } // a network folder
        if (free < bytes + (64 << 20)) throw new IOException($"Not enough room: this needs {(bytes >> 20) + 64} MB, {free >> 20} MB are free.");
    }

    // ---- versions ----
    /// intoRoot: replaces the present version, which is kept in versions/. Otherwise the release is put into versions/ beside it.
    public static Task Install(string root, Release release, bool intoRoot, Action<long>? progress, Action? unpacking, CancellationToken stop) => Change(root, async () =>
    {
        if (release.Package.Hash.Length != 64) throw new InvalidDataException("GitHub gives no checksum for this file, so it is not installed.");
        Room(root, release.Package.Size * 2);
        var zip = Path.Combine(Work(root), "package.zip");
        await Downloads.Fetch(release.Package, zip, progress, stop);
        unpacking?.Invoke();
        var present = Present(root);
        var known = intoRoot && present != null ? await Known(root, present, stop) : [];
        await Task.Run(() =>
        {
            Unpack(root, zip, New(root), stop);
            File.Delete(zip);
            if (!intoRoot)
            {
                var place = Path.Combine(root, "versions", release.Number.ToString());
                if (Directory.Exists(place)) throw new IOException($"There is already a folder versions\\{release.Number}.");
                Directory.CreateDirectory(Path.GetDirectoryName(place)!);
                Directory.Move(New(root), place);
                Directory.CreateDirectory(New(root)); // nothing to change in root itself
                return;
            }
            if (present != null) Keep(root, present, stop);
            // Libraries that the player fetched later than this package was made stay.
            var fsr = Path.Combine(New(root), Fsr.Folder);
            if (Directory.Exists(fsr) && Have(root, Fsr) is { } have && VersionOf(Path.Combine(fsr, Fsr.Main)) is { } packed && have > packed) Directory.Delete(fsr, true);
            PlacePatches(root, known);
            foreach (var file in Files(New(root))) if (SameFile(Path.Combine(New(root), file), Path.Combine(root, file))) File.Delete(Path.Combine(New(root), file));
        }, stop);
    }, stop);

    static void Unpack(string root, string zip, string to, CancellationToken stop)
    {
        using var package = ZipFile.OpenRead(zip);
        Room(root, package.Entries.Sum(e => e.Length) * 2); // and as much again for the version that is kept
        var inside = Path.GetFullPath(to) + "\\";
        foreach (var entry in package.Entries)
        {
            stop.ThrowIfCancellationRequested();
            var name = entry.FullName.Replace('/', '\\');
            var file = Path.GetFullPath(Path.Combine(to, name));
            if (!file.StartsWith(inside, StringComparison.OrdinalIgnoreCase) || name.Contains(':')) throw new InvalidDataException("The package wants to write outside its folder. Nothing was changed.");
            if (file.EndsWith('\\') || IsPlayers(file[inside.Length..].Split('\\')[0])) continue;
            Directory.CreateDirectory(Path.GetDirectoryName(file)!);
            using var from = entry.Open();
            using var disk = new FileStream(file, FileMode.CreateNew);
            from.CopyTo(disk);
            if (disk.Length != entry.Length) throw new InvalidDataException("The package is damaged. Nothing was changed.");
            disk.Flush(true);
        }
        foreach (var needed in new[] { EmulatorExe, LauncherExe })
            if (!File.Exists(Path.Combine(to, needed))) throw new InvalidDataException($"The package has no {needed}. Nothing was changed.");
    }

    static bool IsPlayers(string top) => top.StartsWith('_') || Players.Contains(top, StringComparer.OrdinalIgnoreCase);

    /// Copies what belongs to the present version to versions/. The original stays until the swap.
    static void Keep(string root, Version present, CancellationToken stop)
    {
        var name = present.ToString();
        for (var i = 2; Directory.Exists(Path.Combine(root, "versions", name)); name = present + "_" + i++)
            if (SameFile(Path.Combine(root, "versions", name, EmulatorExe), Path.Combine(root, EmulatorExe))) return;
        var part = Path.Combine(Work(root), "keep");
        var tops = new DirectoryInfo(New(root)).GetFileSystemInfos().Select(f => f.Name).Concat(new DirectoryInfo(root).GetFiles("*.dll").Select(f => f.Name)).Distinct(StringComparer.OrdinalIgnoreCase);
        foreach (var top in tops)
        {
            var from = Path.Combine(root, top);
            foreach (var file in File.Exists(from) ? [top] : Directory.Exists(from) ? Files(from).Select(f => Path.Combine(top, f)) : [])
            {
                stop.ThrowIfCancellationRequested();
                var to = Path.Combine(part, file);
                Directory.CreateDirectory(Path.GetDirectoryName(to)!);
                File.Copy(Path.Combine(root, file), to);
            }
        }
        Directory.CreateDirectory(Path.Combine(root, "versions"));
        Directory.Move(part, Path.Combine(root, "versions", name));
    }

    static bool SameFile(string a, string b)
    {
        if (!File.Exists(a) || !File.Exists(b) || new FileInfo(a).Length != new FileInfo(b).Length) return false;
        using FileStream x = File.OpenRead(a), y = File.OpenRead(b);
        return SHA256.HashData(x).AsSpan().SequenceEqual(SHA256.HashData(y));
    }

    // ---- libraries of NVIDIA and AMD ----
    public static Task Install(string root, Kit kit, KitNews news, Action<long>? progress, CancellationToken stop) => Change(root, async () =>
    {
        Room(root, news.Files.Sum(f => f.Size));
        long before = 0;
        foreach (var file in news.Files)
        {
            var to = Path.Combine(New(root), kit.Folder, file.Name);
            await Downloads.Fetch(file, to, n => progress?.Invoke(before + n), stop);
            before += file.Size;
            if (to.EndsWith(".dll") && await Task.Run(() => Downloads.Signer(to)) is var by && by?.StartsWith(kit.Maker, StringComparison.OrdinalIgnoreCase) != true)
                throw new InvalidDataException($"{file.Name} is not signed by {kit.Maker}. Nothing was changed.");
        }
    }, stop);

    // ---- game patches ----
    /// Fetches the patches that are new or changed. Returns what was new, what was replaced and what now lies beside a file of the player's own.
    public static async Task<(int Added, int Changed, int Beside)> FetchPatches(string root, CancellationToken stop)
    {
        var result = (Added: 0, Changed: 0, Beside: 0);
        await Change(root, async () =>
        {
            var known = Present(root) is { } present ? await Known(root, present, stop) : ReadRecord(root);
            foreach (var patch in (await Folder(Home, Patches, "", stop)).Where(f => IsPatch(f.Name)))
                if (PatchPlace(root, patch.Name, patch.Hash, known) != null) await Downloads.Fetch(patch, Path.Combine(New(root), Patches, patch.Name), null, stop);
            result = PlacePatches(root, known);
        }, stop);
        return result;
    }

    static bool IsPatch(string name) => Regex.IsMatch(name, @"^[\w-][\w.-]*\.json\z");

    /// "name hash" of every patch that came from GitHub and not from the player: those of the present version and those fetched since.
    static async Task<HashSet<string>> Known(string root, Version present, CancellationToken stop)
    {
        var known = ReadRecord(root);
        foreach (var f in await Folder(Home, Patches, "v" + present, stop)) known.Add(f.Name + " " + f.Hash);
        return known;
    }
    static HashSet<string> ReadRecord(string root) => File.Exists(Path.Combine(root, Patches, Record)) ? [.. File.ReadAllLines(Path.Combine(root, Patches, Record))] : [];

    // Git stores plain line ends, a copy made on Windows may have others.
    static string[] Hashes(string file)
    {
        var data = File.ReadAllBytes(file);
        return [Downloads.Blob(data), Downloads.Blob(data.Where((b, i) => b != '\r' || i + 1 == data.Length || data[i + 1] != '\n').ToArray())];
    }

    /// The name under which a patch goes into game_patches: its own, or name.new.json beside a file that the player changed or added. Null: it is there already.
    static string? PatchPlace(string root, string name, string hash, HashSet<string> known)
    {
        for (var i = 0; ; i++)
        {
            var place = i == 0 ? name : Path.ChangeExtension(name, $".new{(i == 1 ? "" : i)}.json");
            var file = Path.Combine(root, Patches, place);
            if (!File.Exists(file)) return place;
            var have = Hashes(file);
            if (have.Contains(hash)) return null;
            if (have.Any(h => known.Contains(name + " " + h))) return place;
        }
    }

    /// Gives the patches in _update/new the names they get in root and writes them down as not the player's.
    static (int Added, int Changed, int Beside) PlacePatches(string root, HashSet<string> known)
    {
        var folder = Path.Combine(New(root), Patches);
        if (!Directory.Exists(folder)) return default;
        var (added, changed, beside) = (0, 0, 0);
        foreach (var file in Directory.GetFiles(folder, "*.json"))
        {
            var name = Path.GetFileName(file);
            var hash = Hashes(file)[1];
            var place = PatchPlace(root, name, hash, known);
            known.Add(name + " " + hash);
            if (place == null) File.Delete(file);
            else if (place != name) { beside++; File.Move(file, Path.Combine(folder, place)); }
            else if (File.Exists(Path.Combine(root, Patches, name))) changed++;
            else added++;
        }
        WriteThrough(Path.Combine(folder, Record), System.Text.Encoding.UTF8.GetBytes(string.Join("\n", known.Order()) + "\n"));
        return (added, changed, beside);
    }
}
