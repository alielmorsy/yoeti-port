using System.Runtime.InteropServices;
using Avalonia;
using Avalonia.Animation;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Media.Imaging;
using Avalonia.Platform;
using Avalonia.Styling;
using Avalonia.Threading;
using Avalonia.VisualTree;

namespace Yotei;

public partial class MainWindow : Window
{
    public const string Name_ = "Yōtei Launcher";
    static readonly (string Id, string Name, Func<Page> Make)[] Pages =
    [
        ("play", "Play", () => new PlayPage()), ("picture", "Picture", () => new PicturePage()), ("controls", "Controls", () => new ControlsPage()),
        ("trophies", "Trophies", () => new TrophiesPage()), ("saves", "Saves", () => new SavesPage()), ("versions", "Versions", () => new VersionsPage()), ("system", "System", () => new SystemPage()),
    ];
    /// Where the dark stage begins. On a wide window it takes the room that the settings do not need.
    double Split => Math.Min(0.58, 960 / Math.Max(1, ClientSize.Width));

    readonly Model model;
    readonly DispatcherTimer toastTimer = new();
    string now = "play";
    Page? page; // null while the launcher rests during play
    readonly bool live;
    bool loaded, asked, closed, shortcutsArmed;

    bool RoomForHint => model.Pad?.CanShake == true &&
        (now is "play" or "controls" ? ClientSize.Width >= 1040 : ClientSize.Width * (1 - Split) >= 555);

    public MainWindow() : this(new Model()) { }
    /// live: look for folders, controllers and running games. Off in tests.
    public MainWindow(Model model, bool live = true)
    {
        this.live = live;
        this.model = model;
        DataContext = model;
        InitializeComponent();
        Icon = own;
        foreach (var (id, name, _) in Pages)
        {
            var button = new Button { Content = name, Classes = { "nav" }, Tag = id };
            button.Click += (_, _) => Show(id);
            Nav.Children.Add(button);
        }
        model.Went += Show;
        model.Toasted += Toast;
        model.Starting += () => Leaves.Blow();
        model.PropertyChanged += (_, _) => Follow();
        toastTimer.Tick += (_, _) => { toastTimer.Stop(); ToastBox.IsVisible = false; };
        Bar.PointerPressed += (_, e) => { if (e.GetCurrentPoint(this).Properties.IsLeftButtonPressed) BeginMoveDrag(e); };
        Bar.DoubleTapped += (_, e) => { if (e.Source == Bar) Turn(); };
        SizeChanged += (_, _) => Place();
        model.Pads.ButtonsChanged += OnButtons;
        Activated += async (_, _) =>
        {
            if (!live || !loaded) return;
            model.Pads.Navigating = true;
            await model.Try(model.Return);
        };
        Deactivated += (_, _) =>
        {
            if (closed) return;
            model.Pads.Navigating = false;
            shortcutsArmed = Shortcuts.IsVisible = false;
        };
        Follow();
    }

    protected override async void OnOpened(EventArgs e)
    {
        base.OnOpened(e);
        if (!live) return;
        if (Screens.ScreenFromWindow(this) is { } screen)
        {
            var room = screen.WorkingArea.Size.ToSize(screen.Scaling);
            if (room.Width < Width || room.Height < Height) { MinWidth = Math.Min(MinWidth, room.Width); MinHeight = Math.Min(MinHeight, room.Height); Width = Math.Min(Width, room.Width); Height = Math.Min(Height, room.Height); }
            // It was centred with its full size: on a small screen the top bar would be out of reach.
            Position = screen.WorkingArea.CenterRect(new PixelRect(PixelSize.FromSize(new Size(Width, Height), screen.Scaling))).Position;
            if (!loaded) await model.Try(() => model.Load(new(screen.Bounds.Width, screen.Bounds.Height)));
        }
        else if (!loaded) await model.Try(() => model.Load(new(1920, 1080)));
        if (closed) return;
        Begin();
        model.Pads.Navigating = IsActive;
        model.Attend();
        if (!asked) { asked = true; await model.Try(model.StartUpdates); }
    }

    /// Everything is known: show the first page.
    public void Begin() { loaded = true; Show(now); }

    protected override void OnClosed(EventArgs e)
    {
        closed = true;
        loaded = false;
        toastTimer.Stop();
        page?.Left();
        model.Pads.ButtonsChanged -= OnButtons;
        model.Went -= Show;
        model.Toasted -= Toast;
        model.Close();
        base.OnClosed(e);
    }

    // ---- pages ----
    void Show(string id) => Show(id, null);
    public void Show(string id, string? row)
    {
        // Starting from Play already has the right page. Keep the button and
        // artwork in place while the launch status changes.
        if (id == "play" && page is PlayPage && model.Busy && row == null) return;
        now = id;
        if (!loaded || WindowState == WindowState.Minimized) { model.Refresh(); return; }
        LoadIcon();
        LoadArt();
        page?.Left();
        page = Pages.First(p => p.Id == id).Make();
        page.DataContext = model;
        if (page.Stage is { } stage) { page.Stage = null; stage.DataContext = model; StageBox.Children.Clear(); StageBox.Children.Add(stage); }
        else StageBox.Children.Clear();
        PageBox.Child = page;
        Main.Offset = default;
        ArtLayer.IsVisible = id == "play";
        Night.Edge = id == "play" ? 1.02 : page.Full ? -0.1 : Split;
        MainScope.RequestedThemeVariant = NavScope.RequestedThemeVariant = page.Full ? ThemeVariant.Dark : ThemeVariant.Light;
        WinScope.RequestedThemeVariant = id == "play" ? ThemeVariant.Light : ThemeVariant.Dark;
        GoScope.IsVisible = id != "play";
        foreach (Button b in Nav.Children) b.Classes.Set("here", (string)b.Tag! == id);
        var shown = page; // the launcher may go to rest before the fade starts
        if (Motion.On)
        {
            page.Opacity = 0.35;
            page.Transitions = [new DoubleTransition { Property = OpacityProperty, Duration = TimeSpan.FromMilliseconds(190) }];
            Dispatcher.UIThread.Post(() => { if (shown == page) shown.Opacity = 1; });
        }
        Place();
        page.Shown();
        LaunchKey.IsVisible = now == "play" && model.CanPlay;
        if (row != null && !page.Open(row)) Dispatcher.UIThread.Post(() => { if (shown == page) Find(row); }, DispatcherPriority.Loaded);
    }

    void Find(string row)
    {
        if (page?.FindControl<Row>(row) is not { } found) return;
        found.BringIntoView(new Rect(0, -120, found.Bounds.Width, found.Bounds.Height + 240));
        found.Classes.Add("found");
        // A list of choices cannot have the focus itself, its chosen entry can.
        // A row can hold a panel: its control, or what stands in for it while files are missing.
        var shown = found.Content is Panel panel ? panel.Children.FirstOrDefault(c => c.IsVisible) : found.Content as Control;
        var target = shown is ListBox list ? list.ContainerFromIndex(Math.Max(0, list.SelectedIndex)) : shown is Panel inner ? inner.Children.LastOrDefault() : shown;
        target?.Focus(NavigationMethod.Tab);
    }

    void Place()
    {
        // Without the border that a maximized window hides outside the screen.
        var (width, height) = ClientSize.Deflate(OffScreenMargin);
        var full = page?.Full == true;
        var pane = now == "play" ? width * 0.62 : full ? width : width * Split;
        Main.Width = pane;
        PageBox.MinHeight = Math.Max(0, height - 58);

        // Keep readable measure on ultra-wide windows instead of stretching rows across 1400+ px.
        var side = width < 1140 ? 28 : width > 1700 ? 56 : 38;
        if (full)
        {
            PageBox.MaxWidth = double.PositiveInfinity;
            PageBox.HorizontalAlignment = Avalonia.Layout.HorizontalAlignment.Stretch;
            PageBox.Padding = new(side, 18, side, 36);
        }
        else if (now == "play")
        {
            PageBox.MaxWidth = double.PositiveInfinity;
            PageBox.HorizontalAlignment = Avalonia.Layout.HorizontalAlignment.Stretch;
            PageBox.Padding = new(side, 20, 32, height < 720 ? 8 : 44);
        }
        else
        {
            var max = now == "trophies" ? 900.0 : 820.0;
            PageBox.MaxWidth = max;
            PageBox.HorizontalAlignment = pane > max ? Avalonia.Layout.HorizontalAlignment.Left : Avalonia.Layout.HorizontalAlignment.Stretch;
            Night.Edge = Split;
            PageBox.Padding = new(side, 24, side, 48);
        }
        ShortcutHint.IsVisible = RoomForHint;
        Nav.Margin = new(side, 0, 0, 0); // the same on every page: tabs must not move under the pointer
        StageBox.Margin = new(width * Split + 84, 84, Math.Max(40, side), 104);
        GoScope.Margin = new(0, 0, Math.Max(40, side), 34);
    }

    readonly WindowIcon own = new(AssetLoader.Open(new Uri("avares://YoteiLauncher/launcher.ico")));
    string? artOf; // the file model.Art is from
    /// Follows the game: the picture of another folder shows at once.
    void LoadArt()
    {
        if (artOf != model.Info.Art && model.Art is { } old) { model.Art = null; model.Refresh(); old.Dispose(); }
        if (model.Art != null || model.Info.Art is not { } file) return;
        artOf = file;
        try { using var stream = File.OpenRead(file); model.Art = Bitmap.DecodeToWidth(stream, Math.Min(model.Info.Screen.W, 2560)); model.Refresh(); }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or InvalidOperationException) { model.Info.Art = null; }
    }

    /// The window and the taskbar show the game's own icon. It is read from the player's game, never shipped.
    string iconOf = "";
    void LoadIcon()
    {
        if (!model.Info.GameOk)
        {
            if (iconOf != "") { iconOf = ""; Icon = own; }
            return;
        }
        if (model.Info.GameDir == iconOf) return;
        iconOf = model.Info.GameDir;
        try { using var stream = File.OpenRead(Path.Combine(iconOf, "sce_sys", "icon0.png")); using var picture = Bitmap.DecodeToWidth(stream, 256); Icon = new WindowIcon(picture); }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or InvalidOperationException) { Icon = own; }
    }

    // ---- following the model ----
    GameKind before = GameKind.Idle;
    WindowState open; // normal or maximized, whichever it was last
    void Follow()
    {
        if (closed) return;
        var pad = model.Pad;
        var xbox = pad?.Name == "Xbox controller";
        ShortcutHint.Text = xbox ? "Hold Menu for shortcuts" : "Hold Options for shortcuts";
        ShortcutHint.IsVisible = RoomForHint;
        var hint = pad?.CanShake == true ? ShortcutHint.Text : "Open Controls";
        if (!Equals(ToolTip.GetTip(PadButton), hint)) ToolTip.SetTip(PadButton, hint);
        HomeKey.Text = xbox ? "B    Home" : "Circle    Home";
        LaunchKey.Text = xbox ? "A    Play" : "Cross    Play";
        LaunchKey.IsVisible = now == "play" && model.CanPlay;
        if (pad == null || !model.Still) shortcutsArmed = Shortcuts.IsVisible = false;
        PadDot.IsVisible = pad != null;
        PadText.Text = pad == null ? "No controller" : pad.Battery is { } battery ? $"{battery} %{(pad.Charging ? ", charging" : "")}" : pad.Name;
        AutomationProperties.SetName(PadButton, pad == null ? "No controller connected" : $"{pad.Name}, {PadText.Text}");
        GoButton.Classes.Set("playing", model.Game.Kind == GameKind.Running);
        if (loaded) LoadIcon();
        if (loaded && page != null) LoadArt();
        var kind = model.Game.Kind;
        if (kind == before) return;
        var ended = before == GameKind.Running;
        before = kind;
        if (kind == GameKind.Running) Rest(true);
        if (ended)
        {
            if (WindowState == WindowState.Minimized) WindowState = open;
            Wake();
        }
    }

    [DllImport("kernel32.dll")] static extern bool SetProcessWorkingSetSize(IntPtr process, nint min, nint max);

    /// The game needs the memory: minimize, drop the page and its pictures, hand everything back.
    async void Rest(bool minimize)
    {
        if (!model.S.Minimize || !model.Emulator.Running) return;
        var session = model.Game;
        await Task.Delay(2500); // let the leaves pass and an early failure show
        if (closed || session != model.Game || !model.Emulator.Running || !model.S.Minimize || page == null) return;
        if (minimize) WindowState = WindowState.Minimized;
        if (WindowState != WindowState.Minimized) return;
        page?.Left();
        page = null;
        PageBox.Child = null;
        StageBox.Children.Clear();
        var art = model.Art;
        model.Art = null;
        model.Refresh();
        art?.Dispose();
        await Task.Delay(300);
        if (closed || session != model.Game || page != null || !model.Emulator.Running) return;
        GC.Collect();
        GC.WaitForPendingFinalizers();
        SetProcessWorkingSetSize(-1, -1, -1);
    }
    void Wake() { if (loaded && page == null) Show(now, null); }

    protected override void OnPropertyChanged(AvaloniaPropertyChangedEventArgs change)
    {
        base.OnPropertyChanged(change);
        if (change.Property == OffScreenMarginProperty && loaded) Place(); // Windows tells the size first
        if (change.Property != WindowStateProperty) return;
        if (WindowState != WindowState.Minimized) open = WindowState;
        if (!loaded) return;
        if (WindowState == WindowState.Minimized) Rest(false); else Dispatcher.UIThread.Post(Wake);
    }

    // Only the foreground window handles shortcuts. An Options press used to
    // assign a binding cannot become a shortcut until it has been released.
    void OnButtons(PadButtons before, PadButtons down) => Dispatcher.UIThread.Post(() =>
    {
        if (!closed && IsActive && model.Pads.Navigating) HandleButtons(before, down);
    });

    internal void HandleButtons(PadButtons before, PadButtons down)
    {
        if (!down.HasFlag(PadButtons.Start))
        {
            shortcutsArmed = Shortcuts.IsVisible = false;
            return;
        }
        if (!model.Still || page == null || page is ControlsPage { Capturing: true })
        {
            shortcutsArmed = Shortcuts.IsVisible = false;
            return;
        }
        if (!before.HasFlag(PadButtons.Start))
        {
            shortcutsArmed = Shortcuts.IsVisible = down == PadButtons.Start;
            return;
        }
        if (!shortcutsArmed) return;
        var key = down & ~before;
        switch (key)
        {
            case PadButtons.DpadLeft:
            case PadButtons.DpadRight:
                var index = Array.FindIndex(Pages, p => p.Id == now);
                Show(Pages[(index + (key == PadButtons.DpadRight ? 1 : -1) + Pages.Length) % Pages.Length].Id);
                break;
            case PadButtons.DpadUp:
            case PadButtons.DpadDown:
                Main.Offset = new(0, Main.Offset.Y + Main.Viewport.Height * (key == PadButtons.DpadDown ? 0.7 : -0.7));
                break;
            case PadButtons.East when now != "play": Show("play"); break;
            case PadButtons.South when now == "play" && model.CanPlay:
                Shortcuts.IsVisible = false;
                _ = model.Play();
                break;
        }
    }

    // ---- small things ----
    void Toast(string text, string? action, Action? run)
    {
        ToastText.Text = text;
        ToastAction.IsVisible = action != null;
        ToastAction.Content = action;
        ToastAction.Command = action == null ? null : new Once(() => { ToastBox.IsVisible = false; run?.Invoke(); });
        ToastBox.IsVisible = true;
        toastTimer.Stop();
        toastTimer.Interval = TimeSpan.FromSeconds(action != null ? 8 : 4);
        toastTimer.Start();
    }
    sealed class Once(Action run) : System.Windows.Input.ICommand
    {
        public event EventHandler? CanExecuteChanged { add { } remove { } }
        public bool CanExecute(object? parameter) => true;
        public void Execute(object? parameter) => run();
    }

    void Turn() => WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;
    void OnMinimize(object? sender, RoutedEventArgs e) => WindowState = WindowState.Minimized;
    void OnMaximize(object? sender, RoutedEventArgs e) => Turn();
    void OnClose(object? sender, RoutedEventArgs e) => Close();
    void OnPad(object? sender, RoutedEventArgs e) => model.Go("controls", "pad");
    async void OnPlay(object? sender, RoutedEventArgs e) => await model.Play();
}
