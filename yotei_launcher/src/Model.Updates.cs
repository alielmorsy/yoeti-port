using Avalonia;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Threading;

namespace Yotei;

/// One line in the list of versions. Do: what its button says. Release: null when the version is only on this PC.
public sealed record VersionLine(string Name, bool Pre, string Note, string Do, bool Usable, Release? Release, string? Exe)
{
    public string Spoken => $"{Name}: {Do}";
}

/// DLSS or FSR: what lies in root and what its maker offers.
public sealed class KitState(Kit kit, string from)
{
    public Kit Kit { get; } = kit;
    public KitNews? News;
    public string? Fault;
    Version? have;
    bool newest;

    /// Reads the disk.
    public void Read(string root) { have = Updates.Have(root, Kit); newest = News != null && Updates.IsNewest(root, Kit, News); }
    public bool Wanted => !newest;
    public string Do => newest ? "Installed" : have == null ? "Download" : "Update";
    public string Help(string own)
    {
        var state = have == null ? "Not installed." : newest ? $"Installed: {have}, the newest." : $"Installed: {have}." + (News == null ? "" : Kit.TagIsVersion ? $" {News.Tag.TrimStart('v')} is available." : " A newer one is available.");
        return from + "\n" + state + (Fault == null ? "" : "\n" + Fault) + (own == "" ? "" : $"\nYou play with your own in {own}. It stays as it is, and this one is not used.");
    }
}

public sealed partial class Model
{
    static string Root => Emulator.Root;
    Release[]? releases; // null: not asked yet
    string? quiet; // why GitHub could not be asked
    Version? present;
    string[] kept = [];
    CancellationTokenSource? job;
    string jobName = "";
    long jobDone, jobSize;
    bool unpacking;
    readonly KitState dlss = new(Updates.Dlss, "Comes from NVIDIA, under NVIDIA's licence."), fsr = new(Updates.Fsr, "Comes from AMD, under AMD's licence.");

    public bool Checking { get; private set; }
    public bool MayCheck => !Checking && job == null;
    public bool NeedsRestart { get; private set; }
    /// The last job's fault, until the next one.
    public string? JobFault { get; private set; }

    // ---- what the page shows ----
    public string VersionHead => present == null ? "No emulator here yet" : $"You have {present}";
    public string VersionNews => Checking ? "Asking GitHub"
        : quiet ?? (releases == null ? "Not looked for new versions yet."
        : releases.Length == 0 ? "Nothing published yet."
        : Newer is { } n ? $"Version {n.Number} is out."
        : "You have the newest version.");
    Release? Newer => releases?.FirstOrDefault(r => !r.Pre && (present == null || r.Number > present));

    public VersionLine[] VersionLines
    {
        get
        {
            var used = Exe?.Name;
            var lines = new List<(Version Number, VersionLine Line)>();
            string Day(Release? r) => r == null ? "" : r.Date.ToLocalTime().ToString("d MMMM yyyy", System.Globalization.CultureInfo.InvariantCulture) + ". ";
            VersionLine Here(string name, Release? r, string place, string exe) => new(name, r?.Pre == true, Day(r) + place, used == exe ? "In use" : "Play with it", used != exe && job == null, r, exe);
            foreach (var r in releases ?? [])
                if (r.Number != present && !(kept.Contains(r.Number.ToString()) && r.Number < present))
                    lines.Add((r.Number, new(r.Number.ToString(), r.Pre, Day(r) + SaveLine.Megabytes(r.Package.Size), present == null ? "Install" : r.Number > present ? "Update" : "Install beside", job == null && Still, r, null)));
            if (present != null) lines.Add((present, Here(present.ToString(), releases?.FirstOrDefault(r => r.Number == present), "In the launcher's folder.", Updates.EmulatorExe)));
            foreach (var name in kept)
                lines.Add((Version.TryParse(name.Split('_')[0], out var v) ? v : new(), Here(name, releases?.FirstOrDefault(r => r.Number.ToString() == name), $"In versions/{name}.", $"versions/{name}/{Updates.EmulatorExe}")));
            return lines.OrderByDescending(l => l.Number).Select(l => l.Line).ToArray();
        }
    }

    /// The folder the player chose instead of the launcher's, or "".
    static string Own(string chosen, Kit kit) => Emulator.Full(chosen).Equals(Path.Combine(Root, kit.Folder), StringComparison.OrdinalIgnoreCase) ? "" : chosen;
    public string DlssHelp => dlss.Help(Own(S.DlssDir, Updates.Dlss));
    public string DlssDo => dlss.Do;
    public bool DlssWanted => dlss.Wanted && job == null && Still;
    public string FsrHelp => fsr.Help(Own(S.FsrDir, Updates.Fsr));
    public string FsrDo => fsr.Do;
    public bool FsrWanted => fsr.Wanted && job == null && Still;
    public bool MayFetch => job == null && Still;
    public string PatchHelp => "The newest from yotei-port. A file you changed or added is never replaced.";

    public bool HasJob => job != null;
    public bool JobStopping => job?.IsCancellationRequested == true;
    public string JobText => JobStopping ? "Cancelling" : unpacking ? $"{jobName}: unpacking and checking" : jobSize == 0 ? jobName : $"{jobName}: {Interlocked.Read(ref jobDone) >> 20} of {jobSize >> 20} MB";
    public double JobPart => jobSize == 0 || unpacking ? 0 : 100.0 * Interlocked.Read(ref jobDone) / jobSize;
    public bool JobVague => job != null && (jobSize == 0 || unpacking);

    // ---- what it does ----
    /// Called once, when the window is open and the settings are read.
    public async Task StartUpdates()
    {
        try
        {
            if (await Task.Run(() => Updates.Finish(Root)))
            {
                NeedsRestart = true;
                Toast("The update that was cut off is finished now.");
                await Look();
            }
        }
        catch (Exception e) { Toast("An update was cut off and could not be finished: " + e.Message); }
        await ReadVersions();
        if (!S.CheckUpdates) return;
        await Check();
        if (Newer is { } n && Game.Kind != GameKind.Running) Toast($"Version {n.Number} is out.", "Show", () => Go("versions"));
    }

    /// What lies in root now.
    async Task ReadVersions()
    {
        try { (present, kept) = await Task.Run(() => { dlss.Read(Root); fsr.Read(Root); return (Updates.Present(Root), Updates.Kept(Root)); }); }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException) { JobFault = e.Message; }
        Refresh();
    }

    public async Task Check()
    {
        if (Checking) return;
        Checking = true;
        Refresh();
        try
        {
            releases = await Updates.Releases();
            quiet = null;
            foreach (var kit in new[] { dlss, fsr }) await Learn(kit);
        }
        catch (Exception e) { quiet = e.Message; }
        Checking = false;
        await ReadVersions();
    }

    static async Task Learn(KitState kit, CancellationToken stop = default)
    {
        try { kit.News = await Updates.News(kit.Kit, stop); kit.Fault = null; }
        catch (InvalidDataException e) { kit.Fault = e.Message; }
    }

    /// One at a time, and no game meanwhile. work returns what to tell the player.
    async Task Job(string name, long size, Func<CancellationToken, Task<string>> work)
    {
        if (job != null || !Still) return;
        var stop = job = new();
        (jobName, jobSize, jobDone, unpacking, JobFault, Busy) = (name, size, 0, false, null, true);
        Refresh();
        var beat = new DispatcherTimer(TimeSpan.FromMilliseconds(250), DispatcherPriority.Background, (_, _) => Refresh());
        beat.Start();
        string? said = null;
        try { said = await Task.Run(() => work(stop.Token)); }
        catch (OperationCanceledException) { said = "Cancelled. Nothing was changed."; }
        catch (Offline e) { said = quiet = e.Message; }
        catch (Exception e) { said = JobFault = e.Message; }
        beat.Stop();
        (job, Busy) = (null, false);
        stop.Dispose();
        await Try(Look);
        await ReadVersions();
        Toast(said);
    }
    void Count(long done) => Interlocked.Exchange(ref jobDone, done);
    public void StopJob() { job?.Cancel(); Refresh(); }

    /// Newer than the present one: takes its place. Older: goes beside it.
    public Task Install(Release r)
    {
        var into = present == null || r.Number > present;
        return Job("Version " + r.Number, r.Package.Size, async stop =>
        {
            await Updates.Install(Root, r, into, Count, () => unpacking = true, stop);
            if (into) NeedsRestart = true;
            return into ? $"Version {r.Number} is in place." : $"Version {r.Number} is ready to play with.";
        });
    }

    public Task FetchDlss() => Fetch(dlss, Own(S.DlssDir, Updates.Dlss) != "");
    public Task FetchFsr() => Fetch(fsr, Own(S.FsrDir, Updates.Fsr) != "");
    Task Fetch(KitState kit, bool own) => Job(kit.Kit.Name, kit.News?.Files.Sum(f => f.Size) ?? 0, async stop =>
    {
        if (kit.News == null) await Learn(kit, stop);
        if (kit.News is not { } news) throw new InvalidDataException(kit.Fault);
        if (Updates.IsNewest(Root, kit.Kit, news)) return $"You have the newest {kit.Kit.Name}.";
        jobSize = news.Files.Sum(f => f.Size);
        await Updates.Install(Root, kit.Kit, news, Count, stop);
        return $"{kit.Kit.Name} is in the folder {kit.Kit.Folder}." + (own ? " You still play with your own." : "");
    });

    // The same from the Picture page: asked for there, so it is used at once.
    string Getting(KitState kit, string text) => job == null ? text : jobName == kit.Kit.Name ? jobSize == 0 ? "Downloading" : $"{Interlocked.Read(ref jobDone) >> 20} of {jobSize >> 20} MB" : text;
    public string GetDlssText => Getting(dlss, "Download DLSS");
    public string GetFsrText => Getting(fsr, "Download");
    public async Task GetDlss()
    {
        await FetchDlss();
        if (!HasDlss && S.DlssDir != "") { S.DlssDir = ""; await Try(Look); } // a chosen folder without the file
        if (HasDlss) S.Upscaler = "dlss";
    }
    public async Task GetFsr()
    {
        await FetchFsr();
        if (!HasFsr && S.FsrDir != "") { S.FsrDir = ""; await Try(Look); }
        if (HasFsr) S.FrameGen = true;
    }

    public Task Browse(string address) => Try(() => { System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(address) { UseShellExecute = true })?.Dispose(); return Task.CompletedTask; });

    public Task FetchPatches() => Job("Game patches", 0, async stop =>
    {
        var (added, changed, beside) = await Updates.FetchPatches(Root, stop);
        return added + changed + beside == 0 ? "You have all game patches."
            : $"Game patches: {added} new, {changed} changed." + (beside == 0 ? "" : $" {beside} beside a file of yours, with .new in the name.");
    });

    /// A second launcher only wakes the first, so the new one starts when this one is gone.
    public void Restart()
    {
        AppDomain.CurrentDomain.ProcessExit += (_, _) => System.Diagnostics.Process.Start(Path.Combine(Root, Updates.LauncherExe))?.Dispose();
        (Application.Current?.ApplicationLifetime as IClassicDesktopStyleApplicationLifetime)?.Shutdown();
    }
}
