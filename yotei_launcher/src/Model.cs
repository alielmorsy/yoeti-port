using System.ComponentModel;
using Avalonia.Media.Imaging;
using Avalonia.Threading;

namespace Yotei;

public enum GameKind { Idle, Running, Failed, Other }
/// Other: an emulator is running that this launcher did not start.
public sealed record GameState(GameKind Kind, DateTime Since = default, uint Code = 0, string Tail = "")
{
    public static readonly GameState Idle = new(GameKind.Idle);
}

/// One entry of a segmented control or a drop-down list. Sub is the small second line and may change.
public sealed class Choice(object value, string name, string? sub = null) : INotifyPropertyChanged
{
    public event PropertyChangedEventHandler? PropertyChanged;
    public object Value { get; } = value;
    public string Name { get; } = name;
    public string? Sub { get => sub; set { if (sub == value) return; sub = value; PropertyChanged?.Invoke(this, new(nameof(Sub))); } }
    public override string ToString() => Name;
}

/// The state behind all pages; lives on the window's thread. Every change tells the pages to read everything again.
/// A page that needs more derived values adds them as "partial class Model" in its own file.
public sealed partial class Model : INotifyPropertyChanged
{
    public event PropertyChangedEventHandler? PropertyChanged;
    /// Page name and, for a jump to one setting, the x:Name of its Row.
    public event Action<string, string?>? Went;
    public event Action<string, string?, Action?>? Toasted;
    /// Play was pressed: the leaves blow.
    public event Action? Starting;

    public Emulator Emulator { get; } = new();
    public Trophies Trophies { get; } = new();
    public Pads Pads { get; } = new();

    public Settings S { get; private set; } = new();
    public Info Info { get; set; } = new();
    public PadState? Pad { get; internal set; }
    public GameState Game { get; internal set; } = GameState.Idle;
    public bool Busy { get; private set; }
    /// The game's key picture, or null.
    public Bitmap? Art { get; set; }

    readonly DispatcherTimer saving = new() { Interval = TimeSpan.FromMilliseconds(250) };
    readonly DispatcherTimer watch = new() { Interval = TimeSpan.FromSeconds(3) };
    bool closed;
    readonly SemaphoreSlim looking = new(1);
    bool relight; // relight: the game leaves its own colour behind

    public Model()
    {
        Use(new Settings());
        saving.Tick += (_, _) => Save();
        watch.Tick += (_, _) => CheckOther();
        Pads.Changed += pad => Dispatcher.UIThread.Post(() =>
        {
            if (closed || Emulator.Running) return;
            var arrived = pad != null && Pad?.Name != pad.Name;
            Pad = pad;
            if (arrived || (relight && pad != null)) { relight = false; SendLight(); }
            Refresh();
        });
        Emulator.Exited += (code, tail) => Dispatcher.UIThread.Post(() =>
        {
            if (closed) return;
            Game = code == 0 ? GameState.Idle : new(GameKind.Failed, Code: code, Tail: tail);
            Refresh();
            if (code != 0) Go("play");
            Attend();
            _ = Try(Look);
        });
    }

    internal void Close()
    {
        closed = true;
        watch.Stop();
        SaveIfWaiting();
        S.PropertyChanged -= OnSetting;
        Pads.Dispose();
        Art?.Dispose();
        Art = null;
    }

    public void Refresh() => PropertyChanged?.Invoke(this, new(""));

    /// Takes over a whole set of settings, for the start and for Undo.
    public void Use(Settings next)
    {
        S.PropertyChanged -= OnSetting;
        S = next;
        S.PropertyChanged += OnSetting;
        Refresh();
    }
    void OnSetting(object? sender, PropertyChangedEventArgs e)
    {
        saving.Stop();
        saving.Start();
        if (e.PropertyName is nameof(Settings.LightMode) or nameof(Settings.LightColor)) SendLight();
        if (e.PropertyName == nameof(Settings.EmulatorExe)) _ = Try(Look); // what this version can do
        Refresh();
    }

    /// Writes the settings now.
    public void Save()
    {
        try { Write(); }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException) { Toast(e.Message); }
    }
    void Write()
    {
        saving.Stop();
        Emulator.SaveSettings(S, Info, Pad != null);
    }
    public void SaveIfWaiting() { if (saving.IsEnabled) Save(); }

    public async Task Load(Pixels screen)
    {
        Info.Screen = screen;
        Directory.CreateDirectory(Emulator.GameFolder);
        var taken = !File.Exists(Emulator.ConfigFile);
        var saved = Read();
        // Not over a file that is there but could not be read.
        Use(saved ?? new Settings { Suggested = !taken });
        await Look();
        if (taken && saved != null) Save();
    }
    Settings? Read()
    {
        var saved = Emulator.LoadSettings(out var broken);
        if (broken) Toast("config.json has a mistake in it and was not read. A copy is in config.json.broken.");
        return saved;
    }

    /// An edit of config.json by hand counts, also while the launcher is open.
    bool TakeEdit()
    {
        if (saving.IsEnabled || !File.Exists(Emulator.ConfigFile) || !Emulator.Edited || Read() is not { } edited) return false;
        Use(edited);
        return true;
    }
    /// The player comes back to the window, perhaps from the file manager.
    public async Task Return()
    {
        if (Still && (TakeEdit() || !Ready)) await Look();
    }

    /// Looks at the chosen folders again.
    public async Task Look()
    {
        // Folder changes, activation and Play can overlap. Keep emulator discovery
        // serialized and never publish a scan of a settings object that was replaced.
        await looking.WaitAsync();
        try
        {
            if (closed) return;
            var settings = S;
            var info = await Task.Run(() => Emulator.Look(settings));
            if (closed || settings != S) return;
            info.Screen = Info.Screen;
            Info = info;
            if (!S.Suggested && Ready) { S.Suggested = true; Logic.Suggest(S, info); }
            Refresh();
        }
        finally { looking.Release(); }
    }

    // ---- what the pages ask ----
    public Exe? Exe => Info.Exes.FirstOrDefault(e => e.Name == S.EmulatorExe) ?? Info.Exes.FirstOrDefault();
    public bool Ready => Exe != null && Info.GameOk;
    public bool CanPlay => Ready && Still;
    /// No game runs and none is starting.
    public bool Still => !Busy && Game.Kind is GameKind.Idle or GameKind.Failed;
    public string PlayText => Game.Kind == GameKind.Running ? "Playing" : "Play";
    public bool HasDlss => Info.DlssDir != "";
    public bool HasFsr => Info.FsrDir != "";
    /// The upscaler that will really run.
    public string UpscalerName => S.Upscaler == "dlss" && HasDlss ? "DLSS" : "FSR 3";
    public bool Generates => S.FrameGen && HasFsr;
    public Pixels OutputSize { get { var o = Logic.OutputOf(S); return new(o.W, o.H); } }
    public Pixels RenderSize => Logic.RenderSize(S);
    public LaunchFacts Facts => new(Info.GameDir, Emulator.PatchFile, Info.DlssDir, Info.FsrDir, Pad != null, Exe?.MouseLook == true);

    // ---- what the pages do ----
    public void Go(string page, string? row = null) => Went?.Invoke(page, row);
    public void Toast(string text, string? action = null, Action? run = null) => Toasted?.Invoke(text, action, run);
    /// Runs something that may fail and says so.
    public async Task Try(Func<Task> work)
    {
        try { await work(); }
        catch (Exception e) { Toast(e.Message); }
    }
    void SendLight() => Pads.SetLight(S.LightMode == "mine" ? S.LightColor : "");

    /// The controller belongs to the emulator while it runs.
    public void Attend()
    {
        if (closed || Emulator.Running) return;
        Pads.Start();
        CheckOther();
        watch.Start();
    }
    void CheckOther()
    {
        if (Emulator.Running) return;
        var other = Emulator.AnyRunning();
        if (other == (Game.Kind == GameKind.Other)) return;
        Game = other ? new(GameKind.Other) : GameState.Idle;
        Refresh();
    }

    public async Task Play()
    {
        if (!CanPlay) return;
        Busy = true;
        Game = GameState.Idle;
        Refresh();
        Go("play");
        Starting?.Invoke();
        try
        {
            TakeEdit();
            await Look(); // there may be a newer emulator by now
            if (closed) return;
            if (!Ready) throw new InvalidOperationException("The emulator or the game is not in its folder any more.");
            if (Emulator.AnyRunning()) throw new InvalidOperationException("The emulator is already running. Close it first.");
            Write();
            if (S.Backup) await Task.Run(Emulator.Backup);
            if (closed) return;
            var (args, env) = Launch;
            watch.Stop();
            relight = true;
            await Task.Run(Pads.Stop); // the emulator owns the controller's light from here on
            if (closed) return;
            Emulator.Start(Exe!.Name, args, env, S.Above);
            Game = new(GameKind.Running, DateTime.Now);
        }
        catch (Exception e) { Toast(e.Message); Attend(); }
        finally { Busy = false; if (!closed) Refresh(); }
    }

    /// An emulator with a version reads everything from config.json.
    public bool Modern => Exe is { Version: not "" };
    (List<string> Args, Dictionary<string, string> Env) Launch => Modern ? ([], []) : Logic.BuildLaunch(S, Facts);

    /// What Play runs, for reading: the command, or config.json.
    public string CommandText
    {
        get
        {
            if (Exe == null) return "There is no emulator yet.";
            if (Modern) return Config.Text(Emulator.Fill(S, Info, Pad != null)).Replace("\r", "");
            var (args, env) = Launch;
            return Exe.Name + string.Concat(args.Select(a => (a.StartsWith("--") ? "\n  " : " ") + Emulator.Quote(a))) + "\n\n" + string.Join("\n", env.Select(p => p.Key + "=" + p.Value));
        }
    }
}
