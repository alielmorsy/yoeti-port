using System.ComponentModel;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Threading;
using Avalonia.VisualTree;

namespace Yotei;

/// The controller with what each part does and the key it is set to. One switch: set the keyboard and mouse, or the controller's own buttons.
public partial class ControlsPage : Page
{
    public static readonly Choice[] Devices = [new("keyboard", "Keyboard and mouse"), new("pad", "Controller")];
    public static readonly Choice[] Looks = [new("auto", "When no controller is on"), new("always", "Always"), new("never", "Never")];
    public static readonly Choice[] Lights = [new("game", "Game decides"), new("mine", "My colour")];
    static readonly (string Colour, string Name)[] Colours = [("#F0AE14", "Ginkgo"), ("#C8102E", "Maple"), ("#1F5BFF", "PlayStation blue"), ("#00A86B", "Pine"), ("#8A3FFC", "Wisteria"), ("#FFFFFF", "Snow")];
    static readonly Dictionary<string, string> Buttons = Logic.Preset("pad");

    public override bool Full => true;

    readonly PadView pad = new();
    readonly KeyLabel[] labels;
    readonly KeyChip[] chips;
    readonly StackPanel swipes = new() { Orientation = Orientation.Horizontal, Spacing = 2 };

    bool keyboard = true;
    string? waiting, pointed;
    internal bool Capturing => waiting != null;
    TopLevel? top;

    public ControlsPage()
    {
        InitializeComponent();
        static GameControl C(string id) => Logic.Controls.First(c => c.Id == id);
        // "Tilt" sits on the Create button.
        static KeyLabel One(string id, bool left) => new(C(id).Action, id == "GyroToggle" ? "Create" : C(id).Button, left, C(id));
        static KeyLabel Stick(string name, string side, bool left) => new(name, side + " stick", left, [.. new[] { "Up", "Left", "Down", "Right" }.Select(d => C(side + "Stick" + d))]);
        KeyLabel[] left = [One("L2", true), One("L1", true), One("GyroToggle", true), One("Up", true), One("Left", true), One("Down", true), One("Right", true), Stick("Walk", "Left", true), One("L3", true)];
        KeyLabel[] right = [One("R2", false), One("R1", false), One("Options", false), One("Triangle", false), One("Circle", false), One("Cross", false), One("Square", false), Stick("Look", "Right", false), One("R3", false)];

        // The touchpad's row has the same order as the marks on the drawing.
        string[] touch = ["TouchPadSwipeLeft", "TouchPadSwipeUp", "TouchPad", "TouchPadSwipeDown", "TouchPadSwipeRight"];
        var touchChips = touch.Select(id => new KeyChip(C(id), true) { Classes = { "free" } }).ToArray();
        for (var i = 0; i < 5; i++)
            swipes.Children.Add(new StackPanel
            {
                Spacing = 4, MinWidth = 76,
                Children = { new TextBlock { Text = i == 1 ? C(touch[i]).Action : C(touch[i]).Button, Classes = { "button" }, HorizontalAlignment = HorizontalAlignment.Center }, touchChips[i] },
            });

        // What only the emulator knows, out of the way between the grips.
        var extras = new Grid { ColumnDefinitions = new("Auto,Auto"), RowDefinitions = new("Auto,Auto,Auto,Auto"), ColumnSpacing = 14, RowSpacing = 2 };
        var extraChips = new[] { "TouchPadMode", "SpeakerVolume", "VibrationIntensity", "TriggerEffectIntensity" }.Select(id => new KeyChip(C(id), true) { Classes = { "free" } }).ToArray();
        for (var i = 0; i < 4; i++)
        {
            var word = new TextBlock { Text = extraChips[i].Control.Button, Classes = { "button" }, VerticalAlignment = VerticalAlignment.Center };
            Grid.SetRow(word, i); Grid.SetRow(extraChips[i], i); Grid.SetColumn(extraChips[i], 1);
            extras.Children.AddRange([word, extraChips[i]]);
        }

        labels = [.. left, .. right];
        chips = [.. labels.SelectMany(l => l.Chips), .. touchChips, .. extraChips];
        foreach (var chip in chips)
        {
            chip.Click += (_, _) => Wait(chip.Control.Id);
            chip.PointerEntered += (_, _) => Point(chip.Control.Id);
            chip.PointerExited += (_, _) => Point(null);
            // Whatever came last counts: a resting pointer must not outshine the Tab key.
            chip.GotFocus += (_, e) => { if (e.NavigationMethod != NavigationMethod.Pointer) pointed = null; Light(); };
            chip.LostFocus += (_, _) => Light();
        }
        pad.Pointed += Point;
        pad.Picked += Wait;
        Place.Children.Add(new ControlsMap(pad, left, right, swipes, touch, extras));

        foreach (var (colour, name) in Colours)
        {
            var b = new Button { Classes = { "colour" }, Content = new Avalonia.Controls.Shapes.Ellipse { Fill = Brush.Parse(colour) }, Tag = colour };
            AutomationProperties.SetName(b, name);
            ToolTip.SetTip(b, name);
            b.Click += (_, _) => { M.S.LightColor = colour; M.S.LightMode = "mine"; };
            Swatches.Children.Add(b);
        }
    }

    // ---- coming and going ----
    public override void Shown()
    {
        top = TopLevel.GetTopLevel(this)!;
        // Before anybody else, so that Tab, Space or a click can be a new key as well.
        top.AddHandler(KeyDownEvent, OnKey, RoutingStrategies.Tunnel);
        top.AddHandler(KeyUpEvent, OnKeyLeft, RoutingStrategies.Tunnel);
        top.AddHandler(PointerPressedEvent, OnPress, RoutingStrategies.Tunnel);
        top.AddHandler(PointerReleasedEvent, OnRelease, RoutingStrategies.Tunnel);
        if (top is WindowBase window) { window.Deactivated += OnAway; window.Activated += OnBack; }
        M.PropertyChanged += Follow;
        M.Pads.Input += OnPads;
        M.Pads.Live = true;
        Open(M.Pad != null ? "pad" : "keyboard");
    }
    public override void Left()
    {
        if (top == null) return;
        top.RemoveHandler(KeyDownEvent, OnKey);
        top.RemoveHandler(KeyUpEvent, OnKeyLeft);
        top.RemoveHandler(PointerPressedEvent, OnPress);
        top.RemoveHandler(PointerReleasedEvent, OnRelease);
        if (top is WindowBase window) { window.Deactivated -= OnAway; window.Activated -= OnBack; }
        M.PropertyChanged -= Follow;
        M.Pads.Input -= OnPads;
        M.Pads.Live = false;
        top = null;
    }
    public override bool Open(string part)
    {
        keyboard = part != "pad";
        waiting = null;
        Device.SelectedIndex = keyboard ? 0 : 1;
        Draw();
        return true;
    }
    void OnDevice(object? sender, SelectionChangedEventArgs e)
    {
        if (top != null && Device.SelectedIndex >= 0 && keyboard != (Device.SelectedIndex == 0)) Open(keyboard ? "pad" : "keyboard");
    }
    void Follow(object? sender, PropertyChangedEventArgs e) => Draw();

    // ---- drawing ----
    Dictionary<string, string> Map => keyboard ? M.S.Keys : M.S.PadKeys;
    bool Settable(GameControl c) => keyboard || c.Pad != null;

    void Draw()
    {
        var s = M.S;
        Hint.Text = waiting switch
        {
            null => keyboard ? "Click a key or a part, then press the new one." : "Press buttons to test. Click a part to remap it.",
            _ when !keyboard && M.Pad == null => "Connect a controller first.",
            _ when !keyboard && !M.Pad!.CanShake => "The buttons of this controller cannot be read here.",
            _ => $"{chips.First(c => c.Control.Id == waiting).Control.Action} · Press a {(keyboard ? "key or mouse button" : "button")}."
        };
        Hint.Classes.Set("waiting", waiting != null);
        WayOut.IsVisible = waiting != null;
        foreach (var chip in chips)
        {
            chip.Show(Map.GetValueOrDefault(chip.Control.Id, ""), waiting == chip.Control.Id);
            chip.IsVisible = Settable(chip.Control);
        }
        foreach (var l in labels) l.Settable = Settable(l.Chips[0].Control);
        foreach (StackPanel word in swipes.Children) word.IsVisible = word.Children[1].IsVisible;
        ((TextBlock)((StackPanel)swipes.Children[2]).Children[0]).Text = keyboard ? "Press" : "Touchpad press"; // on its own it needs the whole name
        DrawLayouts();

        pad.Keyboard = keyboard;
        pad.Light = Color.Parse(s.LightMode == "mine" ? s.LightColor : "#5F7DFF");
        ShowButtons();
        Light();

        MouseStrip.IsVisible = keyboard;
        PadStrip.IsVisible = !keyboard;
        LookWarn.IsVisible = M.Exe?.MouseLook != true;
        LookHelp.Text = M.Exe?.MouseLook != true ? "Press F7 once in the game." : Logic.MouseLookOn(s, M.Pad != null) ? "On from the first second. F7 lets the pointer go." : "Off at the start. F7 turns it on in the game.";

        PadName.Text = M.Pad?.Name ?? "No controller";
        PadPower.Text = M.Pad is not { } p ? "Connect one by cable or Bluetooth. It shows up by itself."
            : p.Battery is { } battery ? $"{battery} %{(p.Charging ? ", charging" : "")}\n{(p.Wireless ? "Bluetooth" : "Cable")}" : "It does not report its battery.";
        Shake.IsEnabled = M.Pad?.CanShake == true;
        foreach (Button b in Swatches.Children) b.Classes.Set("here", s.LightMode == "mine" && string.Equals((string)b.Tag!, s.LightColor, StringComparison.OrdinalIgnoreCase));
        if (HueColour(Hue.Value) != s.LightColor && Color.Parse(s.LightColor).ToHsv() is { S: > 0 } colour) { following = true; Hue.Value = colour.H; following = false; }
    }

    void DrawLayouts()
    {
        (string Id, string Name)[] ready = keyboard ? [("mouse", "Mouse layout"), ("kyty", "Keyboard only")] : [("pad", "Standard buttons")];
        if (Layouts.Children.Count == 0 || (string)Layouts.Children[0].Tag! != ready[0].Id)
        {
            Layouts.Children.Clear();
            foreach (var (id, name) in ready)
            {
                var tick = new Avalonia.Controls.Shapes.Path { Data = Geometry.Parse("M1 6l4 4 8-9"), StrokeThickness = 2, Width = 14, Height = 12, VerticalAlignment = VerticalAlignment.Center };
                var b = new Button { Classes = { "preset" }, Content = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8, Children = { tick, new TextBlock { Text = name } } }, Tag = id };
                tick.Stroke = Brush.Parse("#F2B01E");
                b.Click += (_, _) => Change(Logic.Preset(id), $"{name} is set.");
                Layouts.Children.Add(b);
            }
        }
        foreach (Button b in Layouts.Children)
        {
            var active = Logic.SameKeys(Logic.Preset((string)b.Tag!), Map);
            b.Classes.Set("active", active);
            var parts = ((StackPanel)b.Content!).Children;
            parts[0].Opacity = active ? 1 : 0;
            AutomationProperties.SetName(b, ((TextBlock)parts[1]).Text + (active ? ", in use" : ""));
        }
    }

    /// Which part and which chip are meant right now.
    void Light()
    {
        var id = waiting ?? pointed ?? chips.FirstOrDefault(c => c.IsFocused)?.Control.Id;
        pad.Waiting = waiting;
        pad.Hot = id;
        var on = new HashSet<string>(keysOn.Values.Concat(padOn));
        pad.On = on;
        foreach (var chip in chips) { chip.Classes.Set("hot", chip.Control.Id == id); chip.Classes.Set("on", on.Contains(chip.Control.Id)); }
        MoveSticks(on);
    }

    void MoveSticks(IReadOnlySet<string> on)
    {
        // A pressed key moves the drawn stick as well.
        double Push(string side, string plus, string minus) => (on.Contains(side + plus) ? 1 : 0) - (on.Contains(side + minus) ? 1 : 0);
        pad.Tilt(0, sticks.LeftX + Push("LeftStick", "Right", "Left"), sticks.LeftY + Push("LeftStick", "Down", "Up"));
        pad.Tilt(1, sticks.RightX + Push("RightStick", "Right", "Left"), sticks.RightY + Push("RightStick", "Down", "Up"));
    }
    void Point(string? id)
    {
        pointed = id != null && Settable(chips.First(c => c.Control.Id == id).Control) ? id : null;
        Light();
    }

    // ---- setting a key ----
    void Wait(string id)
    {
        var chip = chips.First(c => c.Control.Id == id);
        if (!Settable(chip.Control)) return;
        chip.Focus(NavigationMethod.Pointer);
        waiting = id;
        Draw();
    }
    void Stop() { waiting = null; Draw(); }
    void OnCancel(object? sender, RoutedEventArgs e) => Stop();
    void OnClear(object? sender, RoutedEventArgs e) { if (waiting != null) Set(""); }

    void Set(string input)
    {
        var id = waiting!;
        var (next, lost) = Logic.Bind(Map, id, input);
        waiting = null;
        Change(next, lost == "" ? null : $"{Logic.Label(input)} was used for \"{Logic.Controls.First(c => c.Id == lost).Action}\". That one is empty now.");
        Draw();
    }

    /// Puts a whole new table in, with a way back.
    void Change(Dictionary<string, string> next, string? say)
    {
        var model = M;
        var (s, forKeys, before) = (model.S, keyboard, Map);
        void Put(Dictionary<string, string> map) { if (forKeys) s.Keys = map; else s.PadKeys = map; }
        if (Logic.SameKeys(before, next)) return;
        Put(next);
        if (say != null) M.Toast(say, "Undo", () =>
        {
            if (ReferenceEquals(model.S, s) && ReferenceEquals(forKeys ? s.Keys : s.PadKeys, next)) Put(before);
            else model.Toast("The layout has changed since then.");
        });
    }

    // ---- keyboard and mouse ----
    // Keys held down and the control each one lights.
    readonly Dictionary<PhysicalKey, string> keysOn = [];
    // The key or click that ended the waiting must not do anything else until it is let go.
    readonly HashSet<PhysicalKey> eaten = [];
    bool eatClick;

    void OnKey(object? sender, KeyEventArgs e)
    {
        var name = Logic.KeyName(e.PhysicalKey, e.KeySymbol, e.KeyModifiers.HasFlag(KeyModifiers.Shift));
        var again = !keysOn.TryAdd(e.PhysicalKey, "");
        if (waiting == null)
        {
            if (eaten.Contains(e.PhysicalKey)) e.Handled = true;
            else if (!again && keyboard && name != "" && M.S.Keys.FirstOrDefault(p => p.Value == name).Key is { } id) { keysOn[e.PhysicalKey] = id; Light(); }
            return;
        }
        e.Handled = true;
        if (again) return; // still held from opening the chip
        eaten.Add(e.PhysicalKey);
        if (!keyboard)
        {
            if (name == "Escape") Stop();
            else if (name == "Delete") Set("");
        }
        else if (Logic.Reserved.Contains(name)) M.Toast($"{name} belongs to the emulator. Choose another key.");
        else if (name == "") M.Toast("The emulator does not know that key. Choose another one.");
        else Set(name);
    }
    void OnKeyLeft(object? sender, KeyEventArgs e)
    {
        if (eaten.Remove(e.PhysicalKey)) e.Handled = true;
        if (keysOn.Remove(e.PhysicalKey, out var id) && id != "") Light();
    }
    /// Another window has the keyboard now, so nobody will say that a key was let go.
    void OnAway(object? sender, EventArgs e)
    {
        M.Pads.Live = false;
        keysOn.Clear();
        eaten.Clear();
        eatClick = false;
        sticks = PadInput.Nothing;
        pad.Triggers(0, 0);
        pointed = null;
        Stop();
    }
    void OnBack(object? sender, EventArgs e) => M.Pads.Live = true;

    void OnPress(object? sender, PointerPressedEventArgs e)
    {
        eatClick = false;
        if (waiting == null || (e.Source as Avalonia.Visual)?.GetSelfAndVisualAncestors().Contains(WayOut) == true) return;
        if (keyboard)
        {
            var name = Logic.MouseName(e.GetCurrentPoint(this).Properties.PointerUpdateKind);
            if (name != "") Set(name);
        }
        else Stop();
        eatClick = e.Handled = true;
    }
    void OnRelease(object? sender, PointerReleasedEventArgs e) { if (eatClick) { eatClick = false; e.Handled = true; } }

    // ---- controller ----
    PadInput sticks = PadInput.Nothing;
    string[] padOn = [];

    void OnPads(PadInput input) => Dispatcher.UIThread.Post(() =>
    {
        if (top == null || !M.Pads.Live) return;
        var fresh = input.Down & ~sticks.Down;
        var changed = sticks.Down != input.Down;
        sticks = input;
        pad.Triggers(input.L2, input.R2);
        if (waiting != null && !keyboard && fresh != 0)
        {
            // A diagonal is two switches. Never silently choose the first one.
            if (!System.Numerics.BitOperations.IsPow2((uint)fresh))
            {
                M.Toast("Press one button at a time.");
            }
            else { Set(fresh.ToString()); return; }
        }
        if (changed) { ShowButtons(); Light(); }
        else MoveSticks(pad.On);
    });

    void ShowButtons()
    {
        // In keyboard mode a button lights itself, in controller mode what it is set to do.
        var by = keyboard ? Buttons : M.S.PadKeys;
        var down = sticks.Down;
        padOn = down == 0 ? [] : [.. by.Where(p => p.Value != "" && Enum.TryParse<PadButtons>(p.Value, out var b) && b != 0 && down.HasFlag(b)).Select(p => p.Key), .. down.HasFlag(PadButtons.Guide) ? new[] { "PS" } : []];
    }

    void OnShake(object? sender, RoutedEventArgs e) => M.Pads.Rumble(M.S.Vibration);

    // ---- light bar ----
    bool following;
    static string HueColour(double hue) => $"#{HsvColor.ToRgb(hue, 1, 1).ToUInt32() & 0xFFFFFF:X6}";
    void OnHue(object? sender, RangeBaseValueChangedEventArgs e)
    {
        if (following || top == null) return;
        M.S.LightColor = HueColour(e.NewValue);
        M.S.LightMode = "mine";
    }
}
