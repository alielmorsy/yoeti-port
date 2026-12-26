// updates                 everything about new versions and downloads, against a small GitHub of its own on this PC
// updates real            asks the real GitHub, fetches DLSS, FSR and the patches into a temporary folder (about 100 MB)
// updates shots <folder>  pictures of the Versions page
// updates victim ...      used by the first one: installs until it is killed
using System.Diagnostics;
using System.IO.Compression;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Threading;
using Yotei;

static class UpdatesTests
{
    static void Yes(bool ok, string what) { if (!ok) throw new Exception(what); }
    static void Same(string a, string b, string what) { if (a != b) throw new Exception($"{what}:\n{a}\nexpected\n{b}"); }

    /// Plays GitHub: a path and what it answers.
    sealed class Hub : IDisposable
    {
        public readonly Dictionary<string, Action<HttpListenerContext>> Pages = [];
        public readonly List<string> Agents = [];
        public readonly string Url;
        readonly HttpListener listener = new();
        public Hub()
        {
            var probe = new System.Net.Sockets.TcpListener(IPAddress.Loopback, 0);
            probe.Start(); var port = ((IPEndPoint)probe.LocalEndpoint).Port; probe.Stop();
            Url = $"http://localhost:{port}/";
            listener.Prefixes.Add(Url);
            listener.Start();
            _ = Task.Run(async () =>
            {
                while (true)
                {
                    HttpListenerContext c;
                    try { c = await listener.GetContextAsync(); } catch (Exception) { return; }
                    _ = Task.Run(() =>
                    {
                        lock (Agents) Agents.Add(c.Request.Headers["User-Agent"] + "|" + string.Join(",", c.Request.Headers.AllKeys.Order()));
                        try { if (Pages.TryGetValue(c.Request.RawUrl!.TrimStart('/'), out var page)) page(c); else { c.Response.StatusCode = 404; c.Response.Close(); } }
                        catch (Exception) { } // the launcher hung up
                    });
                }
            });
        }
        public void Json(string path, JsonNode body) { var text = body.ToJsonString(); Pages[path] = c => Send(c, Encoding.UTF8.GetBytes(text)); }
        public static void Send(HttpListenerContext c, byte[] data) { c.Response.ContentLength64 = data.Length; c.Response.OutputStream.Write(data); c.Response.Close(); }
        public void Dispose() => listener.Close();

        public static string Sha(byte[] data) => Convert.ToHexString(SHA256.HashData(data)).ToLowerInvariant();
        public JsonObject Release(string tag, byte[] zip, bool pre = false, string? sha = null, long? size = null)
        {
            var name = $"yotei-port-{tag}-windows-x64.zip";
            Pages.TryAdd("file/" + tag, c => Send(c, zip));
            return new()
            {
                ["tag_name"] = tag, ["draft"] = false, ["prerelease"] = pre, ["published_at"] = "2026-12-20T10:00:00Z",
                ["assets"] = new JsonArray(new JsonObject { ["name"] = name, ["size"] = size ?? zip.Length, ["digest"] = "sha256:" + (sha ?? Sha(zip)), ["browser_download_url"] = Url + "file/" + tag }),
            };
        }
        public void Releases(params JsonObject[] all) => Json($"repos/{Updates.Home}/releases?per_page=100", new JsonArray(all));
        public void Folder(string repo, string folder, string at, params (string Name, byte[] Data)[] files)
        {
            var list = new JsonArray(new JsonObject { ["name"] = "sub", ["type"] = "dir", ["size"] = 0, ["sha"] = "", ["download_url"] = null });
            foreach (var (name, data) in files)
            {
                var path = "raw/" + Downloads.Blob(data);
                Pages[path] = c => Send(c, data);
                list.Add((JsonNode)new JsonObject { ["name"] = name, ["type"] = "file", ["size"] = data.Length, ["sha"] = Downloads.Blob(data), ["download_url"] = Url + path });
            }
            Json($"repos/{repo}/contents/{folder}{(at == "" ? "" : "?ref=" + at)}", list);
        }
    }

    static byte[] Zip(params (string Name, string Text)[] files)
    {
        using var memory = new MemoryStream();
        using (var zip = new ZipArchive(memory, ZipArchiveMode.Create, true))
            foreach (var (name, text) in files) { using var to = zip.CreateEntry(name).Open(); to.Write(Encoding.UTF8.GetBytes(text)); }
        return memory.ToArray();
    }
    static (string, string)[] Package(string v, int assets = 3) =>
    [
        ("YoteiLauncher.exe", "launcher " + v), ("kyty_emulator.exe", "emulator " + v), ("libSkiaSharp.dll", "same in all"), ("libnew" + v + ".dll", "lib " + v),
        ("fsr/amd_fidelityfx_framegeneration_vk.dll", "fsr 2.0.0"), ("fsr/amd_fidelityfx_loader_vk.dll", "loader " + v),
        ("game_patches/a.json", "a " + v), ("game_patches/b.json", "b " + v), ("game_patches/README.md", "readme " + v),
        .. Enumerable.Range(0, assets).Select(i => ($"assets/deep/{i}.bin", $"asset {i} {v}")),
    ];

    static void Put(string root, params (string Name, string Text)[] files)
    {
        foreach (var (name, text) in files) { var file = Path.Combine(root, name); Directory.CreateDirectory(Path.GetDirectoryName(file)!); File.WriteAllText(file, text); }
    }
    static readonly (string, string)[] Players =
    [
        ("_SaveData/PPSA26344/a.sav", "save"), ("_SaveBackups/2026/a.sav", "old save"), ("_PipelineCache/x.shaderlist", "list"), ("_Trophies/t", "t"), ("_DownloadData/d", "d"), ("_TempData/t", "t"),
        ("config.json", "{\"launcher\":{}}"), ("game/PPSA/eboot.bin", "eboot"), ("dlss/nvngx_dlss.dll", "dlss 1.0.0"), ("notes.txt", "mine"),
    ];
    static string Root(string name, int assets = 3)
    {
        var root = Path.Combine(temp, name);
        if (Directory.Exists(root)) Directory.Delete(root, true);
        Put(root, [.. Package("0.3.0", assets), .. Players, ("game_patches/b.json", "b of the player"), ("game_patches/own.json", "own")]);
        return root;
    }
    static string temp = "";

    /// Every file with its content, so that two states can be compared.
    static string State(string root, Func<string, bool>? which = null) => string.Join("\n", Directory.GetFiles(root, "*", SearchOption.AllDirectories)
        .Select(f => Path.GetRelativePath(root, f).Replace('\\', '/')).Where(which ?? (_ => true)).Order(StringComparer.Ordinal).Select(f => f + " = " + File.ReadAllText(Path.Combine(root, f)).Trim()));
    static bool IsPlayers(string f) => Players.Any(p => p.Item1 == f) || f is "game_patches/own.json";

    static string Fails<T>(Func<Task> work) where T : Exception
    {
        try { work().GetAwaiter().GetResult(); } catch (T e) { return e.Message; }
        throw new Exception("expected " + typeof(T).Name);
    }
    static void Wait(Task work) => work.GetAwaiter().GetResult();
    static Release Find(string v) => Updates.Releases().GetAwaiter().GetResult().First(r => r.Number.ToString() == v);
    static Task Install(string root, Release r, bool into = true, CancellationToken stop = default, Action<long>? progress = null, Action? unpacking = null) => Updates.Install(root, r, into, progress, unpacking, stop);

    public static int Run(string[] args)
    {
        if (args is not [_, "victim", ..]) temp = Directory.CreateTempSubdirectory("yotei-updates-").FullName;
        if (args is [_, "real"]) return Task.Run(Real).GetAwaiter().GetResult();
        Updates.GameRuns = () => false;
        Updates.VersionOf = f => File.Exists(f) && Version.TryParse(File.ReadAllText(f).Split(' ')[^1], out var v) ? v : null;
        if (args is [_, "victim", var root, var api]) { Downloads.Api = api; Task.Run(() => Wait(Install(root, Find("0.4.0")))).Wait(); return 0; }
        using var hub = new Hub();
        Downloads.Api = hub.Url;
        if (args is [_, "shots", var folder]) return Shots(hub, folder);
        // Away from the window's thread, as in the launcher.
        Task.Run(() => { if (args.Length < 2) foreach (var part in new[] { Lists, Update, Older, Refusals, Locked, RunningLauncher, Killed, Kits, GamePatches }) { part(hub); Console.WriteLine(part.Method.Name + " OK"); } }).GetAwaiter().GetResult();
        PageWorks(hub);
        Directory.Delete(temp, true);
        Console.WriteLine("updates OK");
        return 0;
    }

    static void Lists(Hub hub)
    {
        Yes(Updates.Releases().GetAwaiter().GetResult().Length == 0, "no repository");
        // The state of 26 December 2026: one release without files.
        var bare = hub.Release("v0.1-alpha", []); bare["assets"] = new JsonArray();
        hub.Releases(bare);
        Yes(Updates.Releases().GetAwaiter().GetResult().Length == 0, "a release without files");
        var draft = hub.Release("v0.9.0", [1]); draft["draft"] = true;
        var other = hub.Release("v0.8.0", [1]); other["assets"]![0]!["name"] = "yotei-port-v0.7.0-windows-x64.zip";
        hub.Releases(hub.Release("v0.2.0", [1]), draft, other, hub.Release("v0.10.0", [1, 2], pre: true), hub.Release("v0.4.0", [1]));
        var all = Updates.Releases().GetAwaiter().GetResult();
        Same(string.Join(" ", all.Select(r => r.Number + (r.Pre ? "p" : ""))), "0.10.0p 0.4.0 0.2.0", "order and marks");
        Yes(hub.Agents.All(a => a == "YoteiLauncher|Accept,Host,User-Agent"), "what is sent: " + hub.Agents[0]);
        hub.Pages.Clear();
    }

    static readonly (string, string)[] Hostile = [("config.json", "bad"), ("_SaveData/PPSA26344/a.sav", "bad"), ("game/new.bin", "bad"), ("dlss/nvngx_dlss.dll", "bad"), ("versions/9.9.9/kyty_emulator.exe", "bad"), ("_New/x", "bad"), ("GAME_PATCH.JSON", "bad")];

    static void Update(Hub hub)
    {
        hub.Releases(hub.Release("v0.4.0", Zip([.. Package("0.4.0", 5), .. Hostile])));
        hub.Folder(Updates.Home, "game_patches", "v0.3.0", ("a.json", "a 0.3.0"u8.ToArray()), ("b.json", "b 0.3.0"u8.ToArray()));
        var root = Root("update");
        var (players, before) = (State(root, IsPlayers), State(root, f => !IsPlayers(f)));
        long seen = 0;
        Wait(Install(root, Find("0.4.0"), progress: n => seen = n));
        Yes(seen > 0, "progress");
        Same(State(root, IsPlayers), players, "the player's files");
        Same(State(root, f => !IsPlayers(f) && !f.StartsWith("versions/") && !f.StartsWith("game_patches/")),
            string.Join("\n", Package("0.4.0", 5).Append(("libnew0.3.0.dll", "lib 0.3.0")).Where(f => !f.Item1.StartsWith("game_patches")).OrderBy(f => f.Item1, StringComparer.Ordinal).Select(f => f.Item1 + " = " + f.Item2)), "root after the update");
        Same(State(Path.Combine(root, "game_patches"), f => f.EndsWith(".json")), "a.json = a 0.4.0\nb.json = b of the player\nb.new.json = b 0.4.0\nown.json = own", "patches");
        Same(State(Path.Combine(root, "versions", "0.3.0")), State(root, f => false) + string.Join("\n", before.Split('\n').Append("game_patches/own.json = own").Order(StringComparer.Ordinal)), "the kept version");
        Yes(!Directory.Exists(Path.Combine(root, "_update")), "left over");
        Yes(Updates.Present(root)!.ToString() == "0.4.0" && Updates.Kept(root) is ["0.3.0"], "versions");

        // A newer FSR of the player stays.
        root = Root("fsr");
        Put(root, ("fsr/amd_fidelityfx_framegeneration_vk.dll", "fsr 2.1.0"));
        Wait(Install(root, Find("0.4.0")));
        Same(File.ReadAllText(Path.Combine(root, "fsr/amd_fidelityfx_loader_vk.dll")), "loader 0.3.0", "newer FSR");

        // Nothing there but the launcher.
        root = Path.Combine(temp, "fresh");
        Put(root, ("YoteiLauncher.exe", "launcher 0.3.0"));
        Wait(Install(root, Find("0.4.0")));
        Yes(Updates.Present(root)!.ToString() == "0.4.0" && Updates.Kept(root).Length == 0, "first emulator");
    }

    static void Older(Hub hub)
    {
        hub.Pages.Clear();
        hub.Releases(hub.Release("v0.2.0", Zip([.. Package("0.2.0"), .. Hostile])));
        var root = Root("older");
        var before = State(root);
        Wait(Install(root, Find("0.2.0"), into: false));
        Same(State(root, f => !f.StartsWith("versions/")), before, "root stays");
        Same(State(Path.Combine(root, "versions/0.2.0")), string.Join("\n", Package("0.2.0").OrderBy(f => f.Item1, StringComparer.Ordinal).Select(f => f.Item1 + " = " + f.Item2)), "a whole package");
        Fails<IOException>(() => Install(root, Find("0.2.0"), into: false));
    }

    static void Refusals(Hub hub)
    {
        hub.Pages.Clear();
        var good = Zip(Package("0.4.0"));
        var root = Root("refused");
        var before = State(root);
        void No<T>(string what, string says, JsonObject release, CancellationToken stop = default, Action? unpacking = null) where T : Exception
        {
            hub.Releases(release);
            var r = Find("0.4.0");
            foreach (var into in new[] { true, false })
            {
                var message = Fails<T>(() => Install(root, r, into, stop, unpacking: unpacking));
                Yes(message.Contains(says), $"{what} says: {message}");
                Same(State(root), before, what);
                Yes(!Directory.Exists(Path.Combine(root, "_update")), what + ": left over");
            }
        }
        No<InvalidDataException>("wrong digest", "did not arrive", hub.Release("v0.4.0", good, sha: new string('0', 64)));
        No<InvalidDataException>("wrong size", "did not arrive", hub.Release("v0.4.0", good, size: good.Length + 1));
        No<InvalidDataException>("longer than told", "did not arrive", hub.Release("v0.4.0", good, size: good.Length - 1));
        No<InvalidDataException>("no digest", "no checksum", hub.Release("v0.4.0", good, sha: ""));
        No<IOException>("no room", "Not enough room", hub.Release("v0.4.0", good, size: 1L << 50));
        foreach (var name in new[] { "../evil.txt", "assets/../../evil.txt", "/evil.txt", "C:/evil.txt", "a.txt:stream", "..\\evil.txt" })
        {
            hub.Pages.Remove("file/v0.4.0");
            No<InvalidDataException>(name, "outside its folder", hub.Release("v0.4.0", Zip([.. Package("0.4.0"), (name, "evil")])));
            Yes(!File.Exists(Path.Combine(temp, "evil.txt")), name + " got out");
        }
        hub.Pages.Remove("file/v0.4.0");
        No<InvalidDataException>("half a package", "has no YoteiLauncher.exe", hub.Release("v0.4.0", Zip(("kyty_emulator.exe", "emulator 0.4.0"))));
        hub.Pages.Remove("file/v0.4.0");
        No<InvalidDataException>("not a zip", "", hub.Release("v0.4.0", [1, 2, 3]));
        hub.Pages["file/v0.4.0"] = c => { c.Response.ContentLength64 = good.Length; c.Response.OutputStream.Write(good, 0, good.Length / 2); c.Response.OutputStream.Flush(); c.Response.Abort(); };
        No<Offline>("connection breaks in the middle", "connection broke", hub.Release("v0.4.0", good));
        Downloads.Patience = TimeSpan.FromMilliseconds(300);
        hub.Pages["file/v0.4.0"] = c => { c.Response.ContentLength64 = good.Length; c.Response.OutputStream.Write(good, 0, good.Length / 2); c.Response.OutputStream.Flush(); Thread.Sleep(1500); };
        No<Offline>("server falls asleep", "connection broke", hub.Release("v0.4.0", good));
        Downloads.Patience = TimeSpan.FromSeconds(30);
        using (var stop = new CancellationTokenSource(200)) No<OperationCanceledException>("cancel while loading", "", hub.Release("v0.4.0", good), stop.Token);
        hub.Pages.Remove("file/v0.4.0");
        using (var stop = new CancellationTokenSource()) No<OperationCanceledException>("cancel while unpacking", "", hub.Release("v0.4.0", good), stop.Token, stop.Cancel);
        Updates.GameRuns = () => true;
        No<InvalidOperationException>("game runs", "Close the game", hub.Release("v0.4.0", good));
        // The game was started by hand during the download.
        var asked = 0;
        Updates.GameRuns = () => ++asked > 1;
        Yes(Fails<InvalidOperationException>(() => Install(root, Find("0.4.0"))).Contains("Close the game"), "game started meanwhile");
        Same(State(root, f => !f.StartsWith("versions/")), before, "game started meanwhile");
        Updates.GameRuns = () => false;

        hub.Pages[$"repos/{Updates.Home}/releases?per_page=100"] = c => { c.Response.StatusCode = 403; c.Response.Headers["x-ratelimit-reset"] = "1800000000"; c.Response.Close(); };
        Yes(Fails<Offline>(() => Updates.Releases()).Contains("Try again after"), "rate limit");
        hub.Pages[$"repos/{Updates.Home}/releases?per_page=100"] = c => Hub.Send(c, "<html>sign in to the hotel</html>"u8.ToArray());
        Yes(Fails<Offline>(() => Updates.Releases()).Contains("cannot be reached"), "not GitHub");
        Downloads.Api = "http://localhost:9/";
        Yes(Fails<Offline>(() => Updates.Releases()).Contains("cannot be reached"), "no network");
        Downloads.Api = hub.Url;
    }

    static void Locked(Hub hub)
    {
        hub.Pages.Clear();
        hub.Releases(hub.Release("v0.4.0", Zip(Package("0.4.0"))));
        var root = Root("locked");
        var before = State(root);
        // kyty_emulator.exe comes after the assets, so half of the files have already changed places.
        using (File.Open(Path.Combine(root, "kyty_emulator.exe"), FileMode.Open, FileAccess.Read, FileShare.Read)) Fails<IOException>(() => Install(root, Find("0.4.0")));
        Same(State(root, f => !f.StartsWith("versions/")), before, "a locked file");
        Yes(!Directory.Exists(Path.Combine(root, "_update")), "locked: left over");
        Wait(Install(root, Find("0.4.0")));
        Yes(Updates.Kept(root) is ["0.3.0"], "the version kept by the first try is used again: " + string.Join(",", Updates.Kept(root)));
    }

    static void RunningLauncher(Hub hub)
    {
        var root = Root("running");
        var exe = Path.Combine(root, "YoteiLauncher.exe");
        File.Copy(Path.Combine(Environment.SystemDirectory, "ping.exe"), exe, true);
        using var run = Process.Start(new ProcessStartInfo(exe, "-n 60 127.0.0.1") { UseShellExecute = false, RedirectStandardOutput = true, CreateNoWindow = true })!;
        try
        {
            Thread.Sleep(300);
            Wait(Install(root, Find("0.4.0")));
            Yes(!run.HasExited && File.ReadAllText(exe) == "launcher 0.4.0", "a running launcher is replaced");
            // The next change works although the old program still lies in _update.
            hub.Releases(hub.Release("v0.5.0", Zip(Package("0.5.0"))));
            Wait(Install(root, Find("0.5.0")));
            Yes(File.ReadAllText(exe) == "launcher 0.5.0", "twice without a restart");
        }
        finally { run.Kill(); run.WaitForExit(); }
        Yes(!Updates.Finish(root) && !Directory.Exists(Path.Combine(root, "_update")), "cleaned at the next start");
    }

    /// Kills a real process at any moment, many times. Afterwards everything is old or everything is new.
    static void Killed(Hub hub)
    {
        const int Assets = 150;
        hub.Pages.Clear();
        hub.Releases(hub.Release("v0.4.0", Zip(Package("0.4.0", Assets))));
        var (old, fresh, finished, half) = (0, 0, 0, 0);
        var random = new Random(1);
        for (var i = 0; i < 24; i++)
        {
            var root = Root("killed", Assets);
            bool Part(string f) => !f.StartsWith("versions/") && !f.StartsWith("game_patches/") && !f.StartsWith("libnew") && !f.StartsWith("_update/");
            var before = State(root, Part);
            var after = before.Replace(" 0.3.0", " 0.4.0");
            using var run = Process.Start(new ProcessStartInfo(Environment.ProcessPath!, ["updates", "victim", root, hub.Url]) { UseShellExecute = false, CreateNoWindow = true })!;
            // Two of three wait for the swap, the others end anywhere.
            var ready = Path.Combine(root, "_update", "ready");
            if (i % 3 != 0)
            {
                var wait = Stopwatch.StartNew();
                while (!File.Exists(ready) && !run.HasExited)
                {
                    if (wait.Elapsed > TimeSpan.FromSeconds(30))
                    {
                        if (!run.HasExited) run.Kill();
                        run.WaitForExit();
                        throw new TimeoutException("The update worker never reached the file swap.");
                    }
                    Thread.Sleep(1);
                }
            }
            else Thread.Sleep(random.Next(50, 900));
            var later = random.Next(0, 60);
            for (var spin = Stopwatch.StartNew(); i % 3 != 0 && spin.Elapsed.TotalMilliseconds < later;) { }
            var interrupted = false;
            try { if (!run.HasExited) { run.Kill(); interrupted = true; } }
            catch (InvalidOperationException) when (run.HasExited) { }
            run.WaitForExit();
            if (!interrupted && run.ExitCode != 0)
                throw new Exception($"Update worker exited unexpectedly ({run.ExitCode}). Stopping the stress test.");
            var now = State(root, Part);
            if (now != before && now != after) half++;
            if (Updates.Finish(root)) finished++;
            now = State(root, Part);
            Yes(now == before || now == after, "a mixture after a kill");
            if (now == before) old++; else fresh++;
            Same(State(root, IsPlayers), string.Join("\n", Players.Append(("game_patches/own.json", "own")).OrderBy(p => p.Item1, StringComparer.Ordinal).Select(p => p.Item1 + " = " + p.Item2)), "the player's files after a kill");
            Yes(now == before || Updates.Kept(root) is ["0.3.0"], "kept after a kill");
            Yes(!Directory.Exists(Path.Combine(root, "_update")), "left over after a kill");
        }
        Console.WriteLine($"killed 24 times: {half} times in the middle of the swap, {finished} finished at the next start; {old} old, {fresh} new");
        Yes(half > 0 && finished > 0 && old > 0, "the kills did not hit the swap");
    }

    static void Offer(Hub hub, Kit kit, string tag, params (string Name, byte[] Data)[] files)
    {
        hub.Json($"repos/{kit.Repo}/releases/latest", new JsonObject { ["tag_name"] = tag });
        foreach (var folder in kit.Files.GroupBy(f => f.From[..f.From.LastIndexOf('/')])) hub.Folder(kit.Repo, folder.Key, tag, files);
    }

    static void Kits(Hub hub)
    {
        hub.Pages.Clear();
        var root = Root("kits");
        var before = State(root);
        Offer(hub, Updates.Dlss, "v2.0.0", ("nvngx_dlss.dll", "dlss 2.0.0"u8.ToArray()));
        var news = Updates.News(Updates.Dlss).GetAwaiter().GetResult();
        Yes(!Updates.IsNewest(root, Updates.Dlss, news), "a newer DLSS");
        Yes(Fails<InvalidDataException>(() => Updates.Install(root, Updates.Dlss, news, null, default)).Contains("not signed by NVIDIA"), "unsigned");
        Same(State(root), before, "unsigned file refused");
        Yes(Fails<InvalidDataException>(() => Updates.Install(root, Updates.Dlss, news with { Files = [news.Files[0] with { Hash = new string('0', 40) }] }, null, default)).Contains("did not arrive"), "wrong git hash");
        Put(root, ("dlss/nvngx_dlss.dll", "dlss 3.0.0"));
        Yes(Updates.IsNewest(root, Updates.Dlss, news), "a DLSS newer than the repository's");
        // Windows' own signature is valid, but not the right company's.
        var windows = File.ReadAllBytes(Path.Combine(Environment.SystemDirectory, "ntdll.dll"));
        Offer(hub, Updates.Dlss, "v2.0.0", ("nvngx_dlss.dll", windows));
        Yes(Fails<InvalidDataException>(() => Updates.Install(root, Updates.Dlss, Updates.News(Updates.Dlss).GetAwaiter().GetResult(), null, default)).Contains("not signed by NVIDIA"), "another company");
        Offer(hub, Updates.Fsr, "v9", ("amd_fidelityfx_loader_dx12.dll", [1]));
        Yes(Fails<InvalidDataException>(() => Updates.News(Updates.Fsr)).Contains("has no amd_fidelityfx_loader_vk.dll"), "a version without the files");
    }

    static void GamePatches(Hub hub)
    {
        hub.Pages.Clear();
        var root = Root("patches");
        string All() => State(Path.Combine(root, "game_patches"), f => f.EndsWith(".json"));
        byte[] B(string s) => Encoding.UTF8.GetBytes(s);
        hub.Folder(Updates.Home, "game_patches", "v0.3.0", ("a.json", B("a 0.3.0")), ("b.json", B("b 0.3.0")));
        hub.Folder(Updates.Home, "game_patches", "", ("a.json", B("a\nnext")), ("b.json", B("b next")), ("c.json", B("c")), ("check.py", B("x")), ("..json", B("x")));
        Same(Updates.FetchPatches(root, default).GetAwaiter().GetResult().ToString(), "(1, 1, 1)", "fetched");
        Same(All(), "a.json = a\nnext\nb.json = b of the player\nb.new.json = b next\nc.json = c\nown.json = own", "patches");
        Same(Updates.FetchPatches(root, default).GetAwaiter().GetResult().ToString(), "(0, 0, 0)", "nothing new");
        // Windows line ends are no change of the player's; a real change is.
        Put(root, ("game_patches/a.json", "a\r\nnext"), ("game_patches/c.json", "c changed"));
        hub.Folder(Updates.Home, "game_patches", "", ("a.json", B("a third")), ("b.json", B("b third")), ("c.json", B("c third")));
        Same(Updates.FetchPatches(root, default).GetAwaiter().GetResult().ToString(), "(0, 1, 2)", "fetched again");
        Same(All(), "a.json = a third\nb.json = b of the player\nb.new.json = b third\nc.json = c changed\nc.new.json = c third\nown.json = own", "patches again");
        // The player changed the copy beside it too.
        Put(root, ("game_patches/b.new.json", "b changed again"));
        hub.Folder(Updates.Home, "game_patches", "", ("b.json", B("b fourth")));
        Wait(Updates.FetchPatches(root, default));
        Yes(All().Contains("b.new.json = b changed again\nb.new2.json = b fourth"), "two copies: " + All());
    }

    // ---- the page ----
    static string Words(MainWindow w) => string.Join(" | ", Avalonia.VisualTree.VisualExtensions.GetVisualDescendants(w).OfType<TextBlock>().Where(t => t.IsEffectivelyVisible).Select(t => t.Text));
    static MainWindow Open(string root, Hub hub, int width = 1280, int height = 800)
    {
        // The page works in Emulator.Root, which is fixed for this process.
        foreach (var d in Directory.GetDirectories(Emulator.Root)) Directory.Delete(d, true);
        foreach (var f in Directory.GetFiles(Emulator.Root)) File.Delete(f);
        foreach (var f in Directory.GetFiles(root, "*", SearchOption.AllDirectories)) { var to = Path.Combine(Emulator.Root, Path.GetRelativePath(root, f)); Directory.CreateDirectory(Path.GetDirectoryName(to)!); File.Copy(f, to); }
        var model = new Model();
        model.Info = model.Emulator.Look(model.S);
        var window = new MainWindow(model, live: false) { Width = width, Height = height };
        window.Show();
        window.Begin();
        window.Show("versions", null);
        // Checking is initially false while the installed versions are still being read.
        var startup = model.StartUpdates();
        Until(window, () => startup.IsCompleted, "the check ends");
        startup.GetAwaiter().GetResult();
        return window;
    }
    static void Until(MainWindow w, Func<bool> done, string what)
    {
        for (var end = Environment.TickCount64 + 15000; !done(); Tests.Settle(w, 60)) Yes(Environment.TickCount64 < end, "waited too long: " + what);
        Tests.Settle(w, 200);
    }
    static Button Button(MainWindow w, string text) => ClickTests.Find<Button>(w, b => b.Content as string == text);

    static void PageWorks(Hub hub)
    {
        Directory.CreateDirectory(Emulator.Root);
        hub.Pages.Clear();
        var root = Root("page");
        var w = Open(root, hub);
        Yes(Words(w).Contains("Nothing published yet."), "nothing published: " + Words(w));
        Yes(Words(w).Contains("You have 0.3.0"), "the present version: " + Words(w));
        w.Close();

        var go = new ManualResetEventSlim();
        var zip = Zip(Package("0.4.0"));
        hub.Releases(hub.Release("v0.5.0", [1], pre: true), hub.Release("v0.4.0", zip), hub.Release("v0.3.0", [1]), hub.Release("v0.2.0", Zip(Package("0.2.0"))));
        hub.Pages["file/v0.4.0"] = c => { c.Response.ContentLength64 = zip.Length; c.Response.OutputStream.Write(zip, 0, zip.Length / 2); c.Response.OutputStream.Flush(); go.Wait(); c.Response.OutputStream.Write(zip, zip.Length / 2, zip.Length - zip.Length / 2); c.Response.Close(); };
        w = Open(root, hub);
        var m = (Model)w.DataContext!;
        Yes(Words(w).Contains("Version 0.4.0 is out.") && Words(w).Contains("Pre-release"), "news: " + Words(w));
        Same(string.Join(" ", m.VersionLines.Select(l => l.Name + ":" + l.Do)), "0.5.0:Update 0.4.0:Update 0.3.0:In use 0.2.0:Install beside", "lines");
        ClickTests.Click(w, Avalonia.VisualTree.VisualExtensions.GetVisualDescendants(w).OfType<Button>().First(b => b.DataContext is VersionLine { Name: "0.4.0" } && b.Content as string == "Update"));
        Until(w, () => m.HasJob && m.JobPart > 0, "progress");
        Yes(!m.CanPlay && !m.MayFetch, "nothing else meanwhile");
        ClickTests.Click(w, Button(w, "Cancel"));
        Until(w, () => !m.HasJob, "cancel");
        Yes(Words(w).Contains("Cancelled. Nothing was changed.") && Updates.Present(Emulator.Root)!.ToString() == "0.3.0", "cancelled");
        go.Set();
        ClickTests.Click(w, Avalonia.VisualTree.VisualExtensions.GetVisualDescendants(w).OfType<Button>().First(b => b.DataContext is VersionLine { Name: "0.4.0" } && b.Content as string == "Update"));
        Until(w, () => !m.HasJob, "update");
        Yes(m.NeedsRestart && Words(w).Contains("Version 0.4.0 is in place.") && Words(w).Contains("You have 0.4.0"), "updated: " + Words(w));
        ClickTests.Click(w, Avalonia.VisualTree.VisualExtensions.GetVisualDescendants(w).OfType<Button>().First(b => b.DataContext is VersionLine { Name: "0.2.0" } && b.Content as string == "Install beside"));
        Until(w, () => !m.HasJob, "older");
        ClickTests.Click(w, Avalonia.VisualTree.VisualExtensions.GetVisualDescendants(w).OfType<Button>().First(b => b.DataContext is VersionLine { Name: "0.2.0" } && b.Content as string == "Play with it"));
        Until(w, () => m.S.EmulatorExe == "versions/0.2.0/kyty_emulator.exe" && m.Exe?.Name == m.S.EmulatorExe, "the older one is chosen");
        Same(string.Join(" ", m.VersionLines.Select(l => l.Name + ":" + l.Do)), "0.5.0:Update 0.4.0:Play with it 0.3.0:Play with it 0.2.0:In use", "lines afterwards");
        w.Close();

        // Without the files, the Picture page offers them where they are missing.
        foreach (var gone in new[] { "dlss", "fsr" }) Directory.Delete(Path.Combine(root, gone), true);
        Offer(hub, Updates.Dlss, "v2.0.0", ("nvngx_dlss.dll", "dlss 2.0.0"u8.ToArray()));
        w = Open(root, hub);
        m = (Model)w.DataContext!;
        w.Show("picture", "Upscaler");
        Tests.Settle(w, 300);
        Yes(!m.HasDlss && !m.HasFsr && ClickTests.Find<Button>(w, b => b.Name == "GetFsr").IsEffectivelyVisible, "the FSR button");
        Yes(Avalonia.VisualTree.VisualExtensions.FindAncestorOfType<Row>(w.FocusManager!.GetFocusedElement() as Avalonia.Visual, true)?.Name == "Upscaler", "the way to the row still works");
        ClickTests.Click(w, Button(w, "Download DLSS"));
        Until(w, () => !m.HasJob && m.JobFault != null, "the download from the Picture page");
        Yes(Words(w).Contains("not signed by NVIDIA") && !m.HasDlss && Button(w, "Download DLSS").IsEffectivelyEnabled, "refused, and can be tried again: " + Words(w));
        w.Close();
        // A folder of the player's own without the file does not stand in the way of the downloaded one.
        Put(Emulator.Root, ("dlss/nvngx_dlss.dll", "dlss 2.0.0"));
        w = new MainWindow(m = new Model(), live: false);
        m.S.DlssDir = "nowhere"; m.S.Upscaler = "game";
        m.Info = m.Emulator.Look(m.S);
        Yes(!m.HasDlss, "own folder without the file");
        var got = m.GetDlss();
        Until(w, () => got.IsCompleted, "get");
        got.GetAwaiter().GetResult();
        Yes(m.HasDlss && m.S is { DlssDir: "", Upscaler: "dlss" }, "used at once");
        w.Close();

        hub.Pages[$"repos/{Updates.Home}/releases?per_page=100"] = c => { c.Response.StatusCode = 429; c.Response.Close(); };
        w = Open(root, hub);
        Yes(Words(w).Contains("GitHub answers no more questions for now.") && !Words(w).Contains("is out."), "a quiet line: " + Words(w));
        w.Close();
    }

    static int Shots(Hub hub, string folder)
    {
        Directory.CreateDirectory(folder);
        Directory.CreateDirectory(Emulator.Root);
        var root = Root("shots");
        void Take(MainWindow w, string name) { Tests.Settle(w, 300); w.CaptureRenderedFrame()!.Save(Path.Combine(folder, name + ".png")); }
        var w = Open(root, hub);
        Take(w, "nothing"); w.Close();
        var big = new byte[40 << 20];
        hub.Releases(hub.Release("v0.5.0", big, pre: true), hub.Release("v0.4.0", big), hub.Release("v0.3.0", big), hub.Release("v0.2.0", big));
        hub.Pages["file/v0.4.0"] = c => { c.Response.ContentLength64 = big.Length; c.Response.OutputStream.Write(big, 0, 23 << 20); c.Response.OutputStream.Flush(); Thread.Sleep(4000); c.Response.Abort(); };
        Put(root, ("versions/0.2.0/kyty_emulator.exe", "emulator 0.2.0"));
        Offer(hub, Updates.Dlss, "v2.0.0", ("nvngx_dlss.dll", "dlss 2.0.0"u8.ToArray()));
        w = Open(root, hub);
        Take(w, "news");
        var m = (Model)w.DataContext!;
        var scroll = Avalonia.VisualTree.VisualExtensions.GetVisualDescendants(w).OfType<ScrollViewer>().First(s => s.Name == "Main");
        scroll.Offset = new(0, 9999); Take(w, "downloads");
        _ = m.Install(m.VersionLines.First(l => l.Name == "0.4.0").Release!);
        Until(w, () => m.JobPart > 50, "half");
        m.Refresh();
        Yes(scroll.Offset.Y < 200, "the progress is in sight");
        Take(w, "loading");
        Until(w, () => !m.HasJob, "broken");
        Take(w, "broken"); w.Close();
        w = Open(root, hub, 1040, 680);
        Take(w, "small"); w.Close();
        return 0;
    }

    static int Real()
    {
        var all = Updates.Releases().GetAwaiter().GetResult();
        Console.WriteLine($"yotei-port: {all.Length} versions with a package");
        var root = Directory.CreateDirectory(Path.Combine(temp, "real")).FullName;
        foreach (var kit in new[] { Updates.Dlss, Updates.Fsr })
        {
            var news = Updates.News(kit).GetAwaiter().GetResult();
            var time = Stopwatch.StartNew();
            Wait(Updates.Install(root, kit, news, null, default));
            foreach (var f in news.Files)
            {
                var file = Path.Combine(root, kit.Folder, f.Name);
                Console.WriteLine($"{kit.Name} {news.Tag} {f.Name}: {f.Size} bytes, signed by {Downloads.Signer(file) ?? "nobody"}, file version {FileVersionInfo.GetVersionInfo(file).FileVersion}");
            }
            Console.WriteLine($"  {time.Elapsed.TotalSeconds:0.0} s; shown as {Updates.Have(root, kit)}, newest: {Updates.IsNewest(root, kit, news)}");
            // One changed byte makes the signature worthless.
            var changed = File.ReadAllBytes(Path.Combine(root, kit.Folder, kit.Main));
            changed[changed.Length / 2] ^= 1;
            File.WriteAllBytes(Path.Combine(temp, "changed.dll"), changed);
            Yes(Downloads.Signer(Path.Combine(temp, "changed.dll")) == null, "a changed file still counts as signed");
        }
        Console.WriteLine("patches: " + Updates.FetchPatches(root, default).GetAwaiter().GetResult() + ", then " + Updates.FetchPatches(root, default).GetAwaiter().GetResult());
        Directory.Delete(temp, true);
        return 0;
    }
}
