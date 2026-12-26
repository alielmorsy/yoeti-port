using System.ComponentModel;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Controls.Documents;
using Avalonia.Input.Platform;
using Avalonia.Interactivity;
using Avalonia.Media;
using Avalonia.Threading;

namespace Yotei;

public partial class SystemPage : Page
{
    public static readonly Choice[] Holds = [new("auto", "Hold only for big ones"), new("always", "Always hold"), new("never", "Never hold")];
    public static readonly Choice[] Outputs = [new("TV", "TV or stereo speakers"), new("Headphones", "Headphones"), new("SoundBar", "Sound bar (5.1)"), new("AVReceiver", "Receiver (7.1)")];
    public static readonly Choice[] Languages =
    [
        new(0, "Japanese"), new(1, "English (US)"), new(2, "French"), new(3, "Spanish"), new(4, "German"), new(5, "Italian"), new(6, "Dutch"), new(7, "Portuguese"), new(8, "Russian"),
        new(9, "Korean"), new(10, "Chinese (traditional)"), new(11, "Chinese (simplified)"), new(16, "Polish"), new(17, "Portuguese (Brazil)"), new(18, "English (UK)"), new(19, "Turkish"),
        new(20, "Spanish (Latin America)"), new(21, "Arabic"),
    ];
    Info? known;
    string[] lines = [];
    readonly Dictionary<string, (Row Row, CheckBox Box)> patches = [];

    public SystemPage() => InitializeComponent();
    public override void Shown()
    {
        // A saved number above this PC's own must not be cut down just by looking at it.
        Threads.Maximum = Math.Max(Math.Max(1, M.Info.Threads - 1), M.S.ShaderThreads);
        M.PropertyChanged += Follow;
        Follow(null, null);
    }
    public override void Left() => M.PropertyChanged -= Follow;

    void Follow(object? sender, PropertyChangedEventArgs? e)
    {
        if (known != M.Info)
        {
            known = M.Info;
            Versions.ItemsSource = known.Exes.Select(x => new Choice(x.Name, x.Label)).Prepend(new("", "Always the newest")).ToArray();
            Cards.ItemsSource = known.Gpus.Select((name, i) => new Choice(i, $"{i}: {name}")).Prepend(new(-1, "Automatic")).ToArray();
            MakePatches(known.Patches.Where(p => !p.Picture).ToArray());
        }
        var refused = M.Refused;
        foreach (var (file, (row, box)) in patches)
        {
            row.Warn = refused.GetValueOrDefault(file);
            row.Usable = row.Warn == null || M.S.Patches.Contains(file); // one that stopped fitting can still be switched off
            box.IsChecked = M.S.Patches.Contains(file);
        }
        ShowCommand();
    }

    /// Made anew only when the files changed, so a switch keeps the focus.
    void MakePatches(GamePatch[] files)
    {
        if (PatchRows.Children.Count > 0 && files.Select(p => p.File + p.Title + p.Text).SequenceEqual(patches.Select(p => p.Key + p.Value.Row.Title + p.Value.Row.Help))) return;
        PatchRows.Children.Clear();
        patches.Clear();
        foreach (var p in files)
        {
            var box = new CheckBox();
            box.Click += (_, _) => M.S.Patches = box.IsChecked == true ? [.. M.S.Patches, p.File] : M.S.Patches.Where(f => f != p.File).ToArray();
            patches[p.File] = (new Row { Title = p.Title, Help = p.Text, Content = box }, box);
            AutomationProperties.SetName(box, p.Title);
            PatchRows.Children.Add(patches[p.File].Row);
        }
        if (files.Length == 0) PatchRows.Children.Add(new Row { Title = "None there", Help = "Put a .json file into game_patches and it appears here." });
        PatchRows.Children[^1].Classes.Add("last");
    }

    /// Lines that were not there before are marked and scrolled into view.
    void ShowCommand()
    {
        var next = M.CommandText.Split('\n');
        if (next.SequenceEqual(lines)) return;
        var before = lines;
        lines = next;
        var (inlines, at, mark) = (new InlineCollection(), 0, -1);
        foreach (var line in next)
        {
            var run = new Run(line);
            if (before.Length > 0 && line != "" && !before.Contains(line))
            {
                run.Background = Paint("Ginkgo");
                run.Foreground = Paint("Ink");
                if (mark < 0) mark = at;
            }
            if (at > 0) inlines.Add(new Run("\n"));
            inlines.Add(run);
            at += line.Length + 1;
        }
        Command.Inlines = inlines;
        if (mark >= 0) Dispatcher.UIThread.Post(() =>
        {
            if (lines == next) Scroller.Offset = new(0, Command.TextLayout.HitTestTextPosition(mark).Top + Command.Padding.Top - Scroller.Viewport.Height / 2);
        }, DispatcherPriority.Loaded);
    }
    IBrush? Paint(string name) => this.TryFindResource(name, out var brush) ? brush as IBrush : null;

    async void OnChoose(object? sender, RoutedEventArgs e) { var m = M; await m.Try(() => Folders.Choose(this, m, (string)((Button)sender!).Tag!)); }
    void OnAutomatic(object? sender, RoutedEventArgs e)
    {
        switch ((string)((Button)sender!).Tag!) { case "gameDir": M.S.GameDir = ""; break; case "dlssDir": M.S.DlssDir = ""; break; default: M.S.FsrDir = ""; break; }
        _ = M.Try(M.Look);
    }
    async void OnFolder(object? sender, RoutedEventArgs e) => await M.Try(() => { M.Emulator.OpenFolder("emulator"); return Task.CompletedTask; });
    void OnPauseReset(object? sender, RoutedEventArgs e)
    {
        var (m, before) = (M, M.S.Copy());
        m.StandardPause();
        m.Toast("The standard values are back.", "Undo", () => { m.Use(before); m.Save(); });
    }
    async void OnCopy(object? sender, RoutedEventArgs e) => await Clipboards.Put(this, M, M.CommandText);
}

public sealed partial class Model
{
    const string NotFound = "Not found";
    public string EmulatorPlace => "Launcher, emulator, saves and settings (config.json) are in\n" + Emulator.Root;
    public string? EmulatorMissing => Exe != null ? null : "There is no kyty_emulator.exe in it.";
    public string VersionHelp => $"Saves and prepared effects are the same for all. This launcher is {Emulator.LauncherVersion}.";
    public string GamePlace => Info.GameOk ? Info.GameDir : S.GameDir != "" ? Emulator.Full(S.GameDir) : "Belongs into " + Emulator.GameFolder;
    public string? GameMissing => Info.GameOk ? null : NotFound;
    public string DlssPlace => Place("NVIDIA's DLSS files", "dlss", S.DlssDir, Info.DlssDir);
    public string? DlssMissing => HasDlss ? null : NotFound;
    public string FsrPlace => Place("AMD's FidelityFX files", "fsr", S.FsrDir, Info.FsrDir);
    static string Place(string what, string folder, string chosen, string found) => chosen != "" ? $"{what} from the folder you chose.\n{Emulator.Full(chosen)}"
        : found != "" ? $"{what}, found by itself.\n{found}" : $"Download them under Versions. Your own belong into {Path.Combine(Emulator.Root, folder)}, or choose their folder.";
    public string? FsrMissing => HasFsr ? null : NotFound;
    public string ThreadsHelp => $"Your processor has {Info.Threads}.";
    public string CommandName => Modern ? "config.json" : "Command";
    public string CommandHelp => (Modern ? "The emulator reads this file. An edit by hand counts too." : "The command, as this older emulator does not know config.json.") + " Render size, frame limit and world detail go into game_patch.json.";

    // ---- the automatic pause ----
    public bool HoldsForBig => S.Compile == "auto";
    static readonly Settings Standard = new();
    public bool PauseChanged => (S.WaitWords, S.DrawWords, S.SumWords, S.LeaveOutDraws, S.SkipNonPausing) != (Standard.WaitWords, Standard.DrawWords, Standard.SumWords, Standard.LeaveOutDraws, Standard.SkipNonPausing);
    public string PauseTitle => PauseChanged ? "You changed these values" : "These are the standard values";
    public void StandardPause() => (S.WaitWords, S.DrawWords, S.SumWords, S.LeaveOutDraws, S.SkipNonPausing) = (Standard.WaitWords, Standard.DrawWords, Standard.SumWords, Standard.LeaveOutDraws, Standard.SkipNonPausing);

    // ---- extra game patches ----
    /// File name and the reason for every one that cannot be used now.
    public Dictionary<string, string> Refused => Patches.Combine(S, Info.Patches).Refused;
    /// Those the player wants and does not get.
    public string? PatchWarning
    {
        get
        {
            var refused = Refused;
            var lost = Info.Patches.Where(p => !p.Picture && S.Patches.Contains(p.File) && refused.ContainsKey(p.File)).Select(p => $"“{p.Title}”").ToArray();
            return lost.Length == 0 ? null : $"Without your game patch {string.Join(" and ", lost)}: it does not fit the present settings. System says why.";
        }
    }
    /// Also when a card is set that is gone, so that it can be changed back.
    public bool AskForGpu => Info.Gpus.Length > 1 || S.Gpu >= 0;
}
