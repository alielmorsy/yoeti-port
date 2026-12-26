using System.Reflection;
using Avalonia;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Input;
using Avalonia.Threading;
using Avalonia.VisualTree;
using Yotei;

// The Controls page: every way to set a key, the drawing, the controller. Real clicks and keys, no window on the screen.
static class ControlsTests
{
    static MainWindow w = null!;
    static Model m = null!;
    static string folder = "";
    static int all, bad;
    static readonly List<string> toasts = [];
    static Action? undo;

    static void Settle(int ms = 60) { for (var end = Environment.TickCount64 + ms; Environment.TickCount64 < end; Thread.Sleep(5)) { Dispatcher.UIThread.RunJobs(); AvaloniaHeadlessPlatform.ForceRenderTimerTick(); } }
    static void Is(object? got, object? want, string what) { var ok = Equals(got, want); all++; if (!ok) bad++; if (!ok) Console.WriteLine($"FAIL {what}: got <{got}>, expected <{want}>"); }
    static Button Way(string text) => w.GetVisualDescendants().OfType<Button>().First(b => b.Content as string == text && b.IsEffectivelyVisible);
    static KeyChip Chip(string id) => w.GetVisualDescendants().OfType<KeyChip>().First(c => c.Control.Id == id);
    static PadView Pad => w.GetVisualDescendants().OfType<PadView>().First();
    static string Name(string id) => AutomationProperties.GetName(Chip(id))!;
    static string Waiting => string.Join(",", w.GetVisualDescendants().OfType<KeyChip>().Where(c => c.Classes.Contains("wait")).Select(c => c.Control.Id));
    static Point Mid(Control c) => c.TranslatePoint(new(c.Bounds.Width / 2, c.Bounds.Height / 2), w)!.Value;
    static void Click(Point p, MouseButton b = MouseButton.Left) { w.MouseMove(p); w.MouseDown(p, b); w.MouseUp(p, b); Settle(); }
    static void Key(PhysicalKey k, RawInputModifiers mod = 0) { w.KeyPressQwerty(k, mod); Settle(20); w.KeyReleaseQwerty(k, mod); Settle(20); }
    static void Shot(string name) { if (folder == "") return; Settle(300); w.CaptureRenderedFrame()!.Save(Path.Combine(folder, name + ".png")); }
    static void Input(PadInput i)
    {
        var field = typeof(Pads).GetField("Input", BindingFlags.Instance | BindingFlags.NonPublic)!;
        Task.Run(() => ((Action<PadInput>?)field.GetValue(m.Pads))?.Invoke(i)).Wait();
        Settle();
    }
    static Point Unit(double x, double y)
    {
        // drawing units to the window, through the view's own numbers
        var t = typeof(PadView);
        var scale = (double)t.GetField("scale", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(Pad)!;
        var middle = (Point)t.GetField("middle", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(Pad)!;
        return Pad.TranslatePoint(new(x * scale + middle.X, y * scale + middle.Y), w)!.Value;
    }

    /// to: a folder for pictures of the states, or "".
    public static int Run(string to)
    {
        folder = to;
        if (to != "") Directory.CreateDirectory(to);
        m = new Model();
        m.Toasted += (t, _, run) => { toasts.Add(t); undo = run; };
        w = new MainWindow(m, live: false) { Width = 1280, Height = 800 };
        w.Show(); w.Begin(); w.Show("controls", "keyboard"); Settle(400);

        Is(w.GetVisualDescendants().OfType<KeyChip>().Count(c => c.IsEffectivelyVisible), 33, "all 33 controls have a chip");
        Is(Name("Cross"), "Jump, confirm: Space", "name for screen readers");

        Click(Mid(Chip("Cross"))); Is(Waiting, "Cross", "click waits"); Shot("wait");
        Key(PhysicalKey.J); Is(m.S.Keys["Cross"], "J", "key is taken"); Is(Waiting, "", "waiting over");
        Click(Mid(Chip("Cross"))); Key(PhysicalKey.Q); Is(m.S.Keys["Cross"], "Q", "Q moved"); Is(m.S.Keys["L1"], "", "L1 lost it");
        Is(toasts[^1], "Q was used for \"Block, standoff\". That one is empty now.", "toast"); Shot("lost");
        undo!(); Settle(); Is((m.S.Keys["Cross"], m.S.Keys["L1"]), ("J", "Q"), "undo");

        Click(Mid(Chip("Cross"))); Click(Mid(Way("Cancel"))); Is((Waiting, m.S.Keys["Cross"]), ("", "J"), "Cancel, and the click is not taken as a mouse button");
        Click(Mid(Chip("Options"))); Key(PhysicalKey.Escape); Is((Waiting, m.S.Keys["Options"]), ("", "Escape"), "Esc can be used in the game");
        Click(Mid(Chip("Cross"))); Key(PhysicalKey.F7); Is((Waiting, toasts[^1]), ("Cross", "F7 belongs to the emulator. Choose another key."), "reserved key");
        Key(PhysicalKey.MetaLeft); Is((Waiting, toasts[^1]), ("Cross", "The emulator does not know that key. Choose another one."), "unknown key");
        Click(Mid(Way("Leave empty"))); Is((Waiting, m.S.Keys["Cross"]), ("", ""), "Leave empty clears");
        Click(Mid(Chip("Cross"))); Key(PhysicalKey.Delete); Is((Waiting, m.S.Keys["Cross"]), ("", "Delete"), "Delete can be used too");
        foreach (var (key, want) in new[] { (PhysicalKey.Tab, "Tab"), (PhysicalKey.Space, "Space"), (PhysicalKey.Enter, "Return"), (PhysicalKey.ArrowLeft, "Left"), (PhysicalKey.AltLeft, "Left Alt"), (PhysicalKey.ShiftRight, "Left Shift"), (PhysicalKey.F6, "F6"), (PhysicalKey.NumPad5, "Keypad 5") })
        {
            Click(Mid(Chip("Cross"))); Key(key); Is((m.S.Keys["Cross"], Waiting, Chip("Cross").IsFocused), (want, "", true), want + " is taken and does nothing else");
        }

        // mouse
        Click(Mid(Chip("L1"))); Click(Mid(Chip("Circle"))); Is((m.S.Keys["L1"], Waiting), ("Mouse:Left", ""), "left click on another chip is only taken");
        foreach (var (b, want) in new[] { (MouseButton.Right, "Mouse:Right"), (MouseButton.Middle, "Mouse:Middle"), (MouseButton.XButton1, "Mouse:X1"), (MouseButton.XButton2, "Mouse:X2") })
        { Click(Mid(Chip("L1"))); Click(Mid(Chip("L1")), b); Is((m.S.Keys["L1"], Waiting), (want, ""), want); }
        var play = w.GetVisualDescendants().OfType<Button>().First(b => b.Classes.Contains("nav") && (string)b.Tag! == "saves");
        Click(Mid(Chip("L1"))); Click(Mid(play)); Is((m.S.Keys["L1"], w.GetVisualDescendants().OfType<ControlsPage>().Any()), ("Mouse:Left", true), "a taken click opens no other page");
        Click(Mid(Chip("L2"))); Is(Waiting, "L2", "the next click works again"); Click(Mid(Way("Cancel")));

        // keyboard only: Tab to a chip, Enter or Space opens it, the held key is not taken
        Chip("L1").Focus(NavigationMethod.Tab); w.KeyPressQwerty(PhysicalKey.Enter, 0); w.KeyPressQwerty(PhysicalKey.Enter, 0); Settle(); Is(Waiting, "L1", "Enter opens, its repeat is ignored"); w.KeyReleaseQwerty(PhysicalKey.Enter, 0); Settle();
        Key(PhysicalKey.X); Is(m.S.Keys["L1"], "X", "then X is taken");
        Key(PhysicalKey.Space); Is(Waiting, "L1", "Space opens"); Key(PhysicalKey.Space); Is((m.S.Keys["L1"], Waiting), ("Space", ""), "Space is taken, letting go does not open it again");
        Key(PhysicalKey.Tab); Is(Chip("L1").IsFocused, false, "Tab moves on when nothing waits");
        var seen = new HashSet<string>(); for (var i = 0; i < 90; i++) { if (w.FocusManager!.GetFocusedElement() is KeyChip c) seen.Add(c.Control.Id); Key(PhysicalKey.Tab); } Is(seen.Count, 33, "Tab reaches all chips");
        w.MouseMove(new(5, 300)); w.MouseMove(Mid(Chip("L2"))); Settle(); Is(Pad.Hot, "L2", "pointer"); Chip("Circle").Focus(NavigationMethod.Tab); Settle(); Is(Pad.Hot, "Circle", "the keyboard focus wins over a resting pointer"); Shot("focus");

        // light up
        w.KeyPressQwerty(PhysicalKey.W, 0); w.KeyPressQwerty(PhysicalKey.F, 0); Settle(); Is(string.Join(",", Pad.On), "LeftStickUp,Down", "held keys light up"); Shot("held");
        w.KeyReleaseQwerty(PhysicalKey.W, 0); w.KeyReleaseQwerty(PhysicalKey.F, 0); Settle(); Is(Pad.On.Count, 0, "and go out");

        // the drawing
        foreach (var (x, y, id) in new (double, double, string)[] { (362, 261, "Cross"), (362, 101, "Triangle"), (442, 181, "Circle"), (282, 181, "Square"), (-362, 110, "Up"), (-420, 181, "Left"), (-300, 181, "Right"), (-362, 250, "Down"),
            (-162, 316, "L3"), (162, 316, "R3"), (-162, 262, "LeftStickUp"), (-216, 316, "LeftStickLeft"), (162, 370, "RightStickDown"), (216, 316, "RightStickRight"), (-269, 64, "GyroToggle"), (269, 64, "Options"),
            (-350, -50, "L2"), (350, -50, "R2"), (-350, -8, "L1"), (350, -8, "R1"), (0, 110, "TouchPad"), (-156, 110, "TouchPadSwipeLeft"), (-78, 110, "TouchPadSwipeUp"), (78, 110, "TouchPadSwipeDown"), (156, 110, "TouchPadSwipeRight") })
        {
            var p = Unit(x, y); w.MouseMove(p); Settle(20); var hot = Pad.Hot; w.MouseDown(p, MouseButton.Left); w.MouseUp(p, MouseButton.Left); Settle(20);
            Is((hot, Waiting), (id, id), "drawing: " + id); Click(Mid(Way("Cancel")));
        }
        w.MouseMove(Unit(-420, 400)); Settle(); Click(Unit(-420, 400)); Is(Waiting, "", "the plain shell does nothing");
        w.MouseMove(Unit(442, 181)); Settle(); Shot("hover");

        // ready layouts
        var before = m.S.Keys;
        var kyty = w.GetVisualDescendants().OfType<Button>().First(b => AutomationProperties.GetName(b) == "Keyboard only"); Click(Mid(kyty));
        Is(Logic.SameKeys(m.S.Keys, Logic.Preset("kyty")), true, "Keyboard only"); Is(AutomationProperties.GetName(kyty), "Keyboard only, in use", "is marked"); undo!(); Settle(); Is(ReferenceEquals(m.S.Keys, before), true, "undo brings the old one back");

        // controller
        m.Pad = new("DualSense", 82, true, false, true, true); w.Show("controls", "pad"); Settle(300);
        Is(w.GetVisualDescendants().OfType<KeyChip>().Count(c => c.IsEffectivelyVisible), Logic.Controls.Count(c => c.Pad != null), "controller mode shows what can be moved");
        Click(Mid(Chip("Cross"))); Key(PhysicalKey.K); Is(Waiting, "Cross", "keys do not count here");
        Input(new(PadButtons.East, 0, 0, 0, 0)); Is((m.S.PadKeys["Cross"], m.S.PadKeys["Circle"], Waiting), ("East", "", ""), "the button is taken"); Is(toasts[^1], "Circle was used for \"Dodge\". That one is empty now.", "toast"); undo!(); Settle(); Is(m.S.PadKeys["Circle"], "East", "undo");
        Input(PadInput.Nothing);
        Click(Mid(Chip("Cross"))); Key(PhysicalKey.Escape); Is(Waiting, "", "Esc cancels here too");
        Click(Mid(Chip("Cross"))); Click(Mid(Chip("Cross"))); Is(Waiting, "", "a click cancels");
        Input(new(PadButtons.East | PadButtons.LeftTrigger | PadButtons.Guide, -0.8, 0.4, 0.5, -0.9)); Is(string.Join(",", Pad.On.Order()), "Circle,L2,PS", "buttons light up"); Shot("pressed"); Input(PadInput.Nothing);
        Click(Unit(-162, 262)); Is(Waiting, "L3", "a stick is one part here"); Key(PhysicalKey.Escape);

        Click(Mid(Chip("Cross")));
        Input(new(PadButtons.DpadUp | PadButtons.DpadRight, 0, 0, 0, 0));
        Is(Waiting, "Cross", "a diagonal does not silently assign one button");
        Input(PadInput.Nothing);
        var menu = PadButtons.Start;
        w.HandleButtons(0, menu);
        Input(new(menu, 0, 0, 0, 0));
        Is(m.S.PadKeys["Cross"], "Start", "Options can be remapped");
        w.HandleButtons(menu, menu | PadButtons.DpadLeft);
        Is(w.GetVisualDescendants().OfType<ControlsPage>().Any(), true, "a remap cannot trigger navigation");
        w.HandleButtons(menu, 0);
        Input(PadInput.Nothing);
        undo!(); Settle();
        Input(new(PadButtons.LeftTrigger, 0.6, -0.4, 0, 0, 168, 65));
        Shot("travel");
        Input(PadInput.Nothing);
        Click(Mid(Chip("L1")));
        // The headless platform doesn't switch foreground windows automatically.
        void WindowEvent(string name)
        {
            var callback = typeof(Avalonia.Platform.IWindowBaseImpl).GetProperty(name, BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance)!;
            ((Action)callback.GetValue(w.PlatformImpl)!)();
            Settle();
        }
        WindowEvent("Deactivated");
        Is(Waiting, "", "focus loss cancels capture");
        Input(new(PadButtons.South, 0, 0, 0, 0));
        Is(m.S.PadKeys["L1"], "LeftShoulder", "an inactive window cannot rebind");
        WindowEvent("Activated");

        // light bar
        w.FindControl<Border>("ToastBox")!.IsVisible = false; Settle();
        var swatch = w.GetVisualDescendants().OfType<Button>().First(b => AutomationProperties.GetName(b) == "Pine"); Click(Mid(swatch)); Is((m.S.LightMode, m.S.LightColor), ("mine", "#00A86B"), "swatch");
        var hue = w.GetVisualDescendants().OfType<Slider>().First(s => s.Name == "Hue"); Click(Mid(hue) + new Vector(40, 0)); Is(hue.Value > 280 && m.S.LightColor != "#00A86B", true, "a click on the hue bar sets that colour"); hue.Focus(); Shot("light");

        // Shortcuts and leaving
        w.HandleButtons(0, menu);
        Is(w.FindControl<Border>("Shortcuts")!.IsVisible, true, "modifier shows hints");
        w.HandleButtons(menu, menu | PadButtons.DpadLeft); Settle();
        Is(w.GetVisualDescendants().OfType<PicturePage>().Any(), true, "previous tab");
        w.HandleButtons(menu, menu | PadButtons.DpadDown); Settle();
        Is(w.FindControl<ScrollViewer>("Main")!.Offset.Y > 0, true, "scroll");
        w.HandleButtons(menu, menu | PadButtons.East); Settle();
        Is(w.GetVisualDescendants().OfType<PlayPage>().Any(), true, "home");
        w.HandleButtons(menu, menu | PadButtons.DpadLeft); Settle();
        Is(w.GetVisualDescendants().OfType<SystemPage>().Any(), true, "tabs wrap");
        w.HandleButtons(menu, 0);
        Is(w.FindControl<Border>("Shortcuts")!.IsVisible, false, "release hides hints"); Is(m.Pads.Live, false, "leaving stops the reading"); Is(typeof(Pads).GetField("Input", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(m.Pads), null, "nobody listens any more");
        w.Close();
        Console.WriteLine(bad == 0 ? $"controls OK, {all} checks" : $"controls: {bad} of {all} FAILED");
        return bad;
    }
}
