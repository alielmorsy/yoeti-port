using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Threading;

namespace Yotei;

public partial class PlayPage : Page
{
    readonly DispatcherTimer clock = new() { Interval = TimeSpan.FromSeconds(30) };
    public PlayPage() { InitializeComponent(); clock.Tick += (_, _) => Draw(); }
    public override void Shown() { M.PropertyChanged += Follow; clock.Start(); Draw(); }
    public override void Left() { M.PropertyChanged -= Follow; clock.Stop(); }
    // Scale hero type and measure cleanly from 1040x680 up to 2560x1440.
    protected override void OnSizeChanged(SizeChangedEventArgs e)
    {
        base.OnSizeChanged(e);
        var w = e.NewSize.Width;
        var titleSize = w > 1050 ? 106 : w < 640 ? 70 : 84;
        Title1.FontSize = Title2.FontSize = titleSize;
        Title2.Margin = new(-2, -Math.Round(titleSize * 0.45), 0, -Math.Round(titleSize * 0.14));
        PlayBtn.FontSize = w > 1050 ? 28 : w < 640 ? 22 : 25;
        PlayBtn.Padding = w > 1050 ? new(58, 22) : w < 640 ? new(42, 16) : new(48, 18);
    }
    void Follow(object? sender, System.ComponentModel.PropertyChangedEventArgs e) => Draw();

    void Draw()
    {
        var (s, info, game) = (M.S, M.Info, M.Game);
        Setup.IsVisible = !M.Ready;
        Intro.IsVisible = !M.Ready;
        Intro.Text = M.Exe == null ? "Two things are needed, then you can play." : "Put your game into the folder “game”.";
        Summary.IsVisible = M.Ready;
        var native = M.RenderSize == M.OutputSize;
        Scaler.Content = native ? "Native" : M.UpscalerName;
        SourceSize.Text = native ? "" : $"from {M.RenderSize}";
        Tracing.Content = s.RayTracing ? "On the graphics card" : "Without card support";
        Generation.Content = M.Generates ? $"On, up to {s.FrameGenMax} %" : "Off";
        InputDevice.Content = M.Pad?.Name ?? "Keyboard and mouse";
        var hasExe = M.Exe != null;
        ExeOk.IsVisible = hasExe; ExeFind.IsVisible = !hasExe; ExeText.Text = hasExe ? $"{M.Exe!.Label}, next to this launcher" : $"Download it under Versions, or put it next to this launcher, into {Emulator.Root}";
        GameOk.IsVisible = info.GameOk; GameFind.IsVisible = !info.GameOk; GameText.Text = info.GameOk ? info.GameDir : $"Put your own copy into {Emulator.GameFolder}. eboot.bin has to be in it or one folder deeper.";
        ExeFind.Classes.Set("ink", !hasExe); GameOpen.Classes.Set("ink", hasExe);
        StyleStep(ExeStep, ExeStepText, hasExe, "1");
        StyleStep(GameStep, GameStepText, info.GameOk, "2");
        var wrong = info.GameOk && info.GameVersion != Logic.GameVersion ? $"This is version {info.GameVersion}. The resolution patch only fits {Logic.GameVersion}." : M.PatchWarning;
        Wrong.IsVisible = wrong != null;
        Wrong.Text = wrong;

        (Line1.Text, Line2.Text) = !M.Ready ? (hasExe ? "The game is missing" : "Something is missing", "This page looks again when you come back to it")
            : M.Busy ? ("Starting", "The window can stay black for a moment")
            : game.Kind == GameKind.Running ? ($"Playing for {Since(DateTime.Now - game.Since)}", "Comes back when you quit")
            : game.Kind == GameKind.Other ? ("The emulator is already running.", "Close that one first")
            : (s.Backup ? "Your save is copied first." : "Your save is not copied first.", $"Game version {(info.GameVersion == "" ? "unknown" : info.GameVersion)}");

        PlayBtn.Classes.Set("playing", game.Kind == GameKind.Running);
        StateDot.IsVisible = M.Busy || game.Kind is GameKind.Running or GameKind.Other;
        StateDot.Fill = M.Busy ? Paint("Ginkgo") : game.Kind == GameKind.Running ? Paint("Good") : Paint("Warn");

        Problem.IsVisible = game.Kind == GameKind.Failed;
        var badKey = game.Tail.Contains("Invalid input mapping");
        var badConfig = game.Tail.Contains(": wrong value for "); // the emulator read config.json and stopped
        ProblemHead.Text = $"The game stopped with an error (code 0x{game.Code:X}).";
        ProblemText.Text = game.Tail == "" ? "The emulator wrote no message." : game.Tail;
        ProblemHelp.Text = badKey ? "One of your keys is not known to this emulator version. Set it again under Controls."
            : badConfig ? "Change that setting in config.json, in the launcher's folder, then play again."
            : s.Logs ? $"The log is in the launcher's folder, in {(M.Modern ? "_kyty.txt" : "_kyty_launcher.txt")}." : "Try once more. If it stops again, turn on logs to find out why.";
        ToKeys.IsVisible = badKey;
        Retry.IsVisible = !badKey && !badConfig && !s.Logs;
    }

    static string Since(TimeSpan t) => t.TotalMinutes < 1 ? "less than a minute" : t.TotalHours < 1 ? $"{(int)t.TotalMinutes} min" : $"{(int)t.TotalHours} h {t.Minutes} min";

    void OnOutput(object? sender, RoutedEventArgs e) => M.Go("picture", "Output");
    void OnScaler(object? sender, RoutedEventArgs e) => M.Go("picture", M.RenderSize == M.OutputSize ? "Scale" : "Upscaler");
    void OnTracing(object? sender, RoutedEventArgs e) => M.Go("picture", "RayTracing");
    void OnFrames(object? sender, RoutedEventArgs e) => M.Go("picture", "FrameGen");
    void OnInput(object? sender, RoutedEventArgs e) => M.Go("controls", M.Pad == null ? "keyboard" : "pad");

    void StyleStep(Border badge, TextBlock label, bool ok, string num)
    {
        badge.Background = Paint(ok ? "GoodBg" : "Sunk");
        label.Foreground = Paint(ok ? "Good" : "Text");
        label.Text = ok ? "✓" : num;
    }
    Avalonia.Media.IBrush? Paint(string key) => this.TryFindResource(key, ActualThemeVariant, out var b) ? b as Avalonia.Media.IBrush : null;

    async void OnPlay(object? sender, RoutedEventArgs e) => await M.Play();
    async void OnRetry(object? sender, RoutedEventArgs e) { M.S.Logs = true; await M.Play(); }
    void OnKeys(object? sender, RoutedEventArgs e) => M.Go("controls", "keyboard");
    async void OnCopy(object? sender, RoutedEventArgs e) => await Clipboards.Put(this, M, $"Code 0x{M.Game.Code:X}\n{M.Game.Tail}");
    async void OnFolder(object? sender, RoutedEventArgs e) => await M.Try(() => { M.Emulator.OpenFolder("emulator"); return Task.CompletedTask; });
    void OnGetExe(object? sender, RoutedEventArgs e) => M.Go("versions");
    async void OnGameFolder(object? sender, RoutedEventArgs e) => await M.Try(() => { M.Emulator.OpenFolder("game"); return Task.CompletedTask; });
    async void OnFindGame(object? sender, RoutedEventArgs e) => await M.Try(() => Folders.Choose(this, M, "gameDir"));
}
