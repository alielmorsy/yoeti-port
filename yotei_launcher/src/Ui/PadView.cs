using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using Avalonia.Media.Immutable;
using static Yotei.PadShapes;

namespace Yotei;

/// A line from a label to the parts it speaks of. From is where it leaves the label, in the view's own points. Span: the label is a row of chips this wide, the line leaves downwards.
public sealed record Lead(string[] Ids, Point From, double Span = 0);

/// The controller, seen from the front, and the lines to its labels. It redraws only what changed: body, sticks and lines are layers of their own.
public class PadView : Control
{
    static IBrush Flat(string c) => new ImmutableSolidColorBrush(Color.Parse(c));
    static IPen Ink(string c, double width, PenLineCap cap = PenLineCap.Round) => new ImmutablePen((IImmutableBrush)Flat(c), width, null, cap, PenLineJoin.Round);
    static IBrush Fall(double y0, double y1, params (double At, string Color)[] stops) =>
        new LinearGradientBrush { StartPoint = new(0, y0, RelativeUnit.Absolute), EndPoint = new(0, y1, RelativeUnit.Absolute), GradientStops = [.. stops.Select(s => new GradientStop(Color.Parse(s.Color), s.At))] }.ToImmutable();

    static readonly IBrush Haze = Flat("#DCE1E1"), Mist = Flat("#C4CBCD"), InnerMist = Flat("#E3E7E7"), SocketRim = Flat("#D3D8D9"), SocketDark = Flat("#B4BCBE"), Dark = Flat("#0D0F11"), WellDark = Flat("#090B0D"),
        Body = Fall(0, 840, (0, "#171B1E"), (0.36, "#272D32"), (0.62, "#21262A"), (1, "#2A3035")),
        Shell = Fall(0, 806, (0, "#F9FAF9"), (0.48, "#EFF2F1"), (1, "#E2E6E6")),
        Pad = Fall(0, 218, (0, "#FAFBFA"), (0.7, "#EFF2F1"), (1, "#E6E9E9")),
        KeyCap = Fall(-40, 40, (0, "#FDFDFC"), (0.55, "#F3F5F5"), (1, "#E4E8E9")),
        // Measured on each key by itself: over the whole cross the lower key would look switched off.
        DpadCap = new LinearGradientBrush { StartPoint = new(0, 0, RelativeUnit.Relative), EndPoint = new(0, 1, RelativeUnit.Relative), GradientStops = [new(Color.Parse("#FDFDFC"), 0), new(Color.Parse("#EEF1F1"), 1)] }.ToImmutable(),
        PadLip = Flat("#C7CDCE"), CollarFill = Fall(230, 400, (0, "#343C42"), (0.5, "#262C31"), (1, "#1D2226")), CollarInner = Flat("#121518"),
        TriggerFill = Fall(-75, 10, (0, "#414950"), (0.45, "#2C3237"), (1, "#181C1F")),
        BumperFill = Fall(-26, 48, (0, "#4A535A"), (0.42, "#32393E"), (1, "#1E2327")),
        StalkFill = Fall(-56, 56, (0, "#2A3035"), (1, "#121518")),
        Rubber = Fall(-63, 63, (0, "#464F55"), (0.5, "#363D42"), (1, "#272C31")),
        Dish = Fall(-46, 46, (0, "#1C2125"), (0.55, "#293035"), (1, "#394248")),
        MuteCap = Fall(398, 411, (0, "#505A61"), (1, "#32393E")), MuteLed = Flat("#808B92"),
        Ginkgo = Flat("#F2B01E"), Pale = Flat("#FFE5A8");
    static readonly IPen Symbol = Ink("#4A5358", 3.6), SymbolOn = Ink("#16181B", 4.0), Rim = Ink("#555F66", 1.8), RimDark = Ink("#0B0D0F", 6.5), RimSoft = Ink("#323A40", 1.8),
        BumperRidge = Ink("#69747C", 2.2), TriggerRidge = Ink("#5A646C", 2), PlateHighlight = Ink("#FFFFFF", 2.2), PlateEdgeSeam = Ink("#0D0F11", 3.5), ShoulderGap = Ink("#0D0F11", 4), ArchRim = Ink("#3A4248", 2.2),
        TouchTop = Ink("#FFFFFF", 2), CollarEdge = Ink("#454F57", 1.6),
        KeyRim = Ink("#ADB6B8", 1.6), KeyRimHot = Ink("#E29F12", 2.2), KeyRimLit = Ink("#9C6A00", 1.8), KeyInner = Ink("#DFE4E5", 1.2),
        StickOuter = Ink("#5C676F", 1.5), StickLip = new ImmutablePen((IImmutableBrush)Fall(-48, 48, (0, "#6E7A83"), (1, "#3A4248")), 1.6), Knurl = Ink("#1F2428", 1.4, PenLineCap.Flat),
        HoleRim = Ink("#30383E", 0.9), MuteRim = Ink("#636F77", 1.1),
        Mark = Ink("#717C82", 2.3), Quarter = Ink("#F2B01E", 12, PenLineCap.Flat), QuarterPale = Ink("#FFE2A0", 12, PenLineCap.Flat), Faint = Ink("#465058", 3.4), FaintDark = Ink("#7C878D", 3.2), Way = Ink("#F2B01E", 3.8), WayDark = Ink("#16181B", 3.8), Trim = Ink("#3B4349", 1.8);

    // Reuse the launcher landscape at one fixed resolution, cropped to the touch surface.
    Avalonia.Media.Imaging.RenderTargetBitmap? landscape;
    static readonly IBrush GripShade = Fall(300, 810, (0, "#00B4BCBE"), (0.66, "#32AAB5BB"), (1, "#90AAB5BB")),
        GoldMetal = Fall(-36, 35, (0, "#FFE9A7"), (0.48, "#F2B01E"), (1, "#B87908"));
    static readonly IPen GoldRim = Ink("#CE9013", 3.4);
    readonly Layer body, lines, pulse;
    readonly Layer[] sticks;

    public PadView()
    {
        body = new(DrawBody);
        sticks = [new(c => DrawStick(c, 0)), new(c => DrawStick(c, 1))];
        lines = new(DrawLines);
        pulse = new(DrawPulse) { IsHitTestVisible = false };
        VisualChildren.AddRange([body, .. sticks, lines, pulse]);
    }

    protected override void OnAttachedToVisualTree(VisualTreeAttachmentEventArgs e)
    {
        base.OnAttachedToVisualTree(e);
        landscape = new(new PixelSize(832, 226));
        using var context = landscape.CreateDrawingContext();
        new MistScene().Draw(context, new Size(832, 226));
        body.InvalidateVisual();
    }

    protected override void OnDetachedFromVisualTree(VisualTreeAttachmentEventArgs e)
    {
        landscape?.Dispose();
        landscape = null;
        base.OnDetachedFromVisualTree(e);
    }

    // ---- what the page tells it ----
    bool keyboard = true;
    /// The stick directions and swipes can only be set for the keyboard.
    public bool Keyboard { get => keyboard; set { if (keyboard == value) return; keyboard = value; Redraw(); } }
    string? hot, waiting;
    /// The control pointed at or focused, and the one that waits for its key.
    public string? Hot { get => hot; set { if (hot == value) return; hot = value; Redraw(); Trace(); } }
    public string? Waiting { get => waiting; set { if (waiting == value) return; waiting = value; Redraw(); } }
    IReadOnlySet<string> on = new HashSet<string>();
    /// Pressed right now.
    public IReadOnlySet<string> On { get => on; set { if (on.SetEquals(value)) return; on = value; Redraw(); } }
    Color light = Color.Parse("#5F7DFF");
    IPen[] glow = [];
    IBrush? playerLed;
    public Color Light { get => light; set { if (light == value) return; light = value; glow = []; playerLed = null; body.InvalidateVisual(); } }

    readonly byte[] pressure = new byte[2];
    internal void Triggers(byte left, byte right)
    {
        if (pressure[0] == left && pressure[1] == right) return;
        pressure[0] = left;
        pressure[1] = right;
        body.InvalidateVisual();
    }

    readonly Vector[] tilt = new Vector[2];
    /// 0 is the left stick; -1 to 1.
    public void Tilt(int side, double x, double y)
    {
        var next = new Vector(x, y);
        if (next.Length < 0.06) next = default; // ignore centre jitter in the preview
        if (next.Length > 1) next /= next.Length;
        if (tilt[side] == next) return;
        tilt[side] = next;
        sticks[side].InvalidateVisual();
    }

    IReadOnlyList<Lead> leads = [];
    double scale = 1;
    Point middle;
    /// Fits the drawing into a place, at its upper edge, and hangs the labels on it.
    public void Place(Rect room, IReadOnlyList<Lead> next)
    {
        var (size, at) = (Math.Min(room.Width / Area.Width, room.Height / Area.Height), new Point(room.Center.X, 0));
        at = at.WithY(room.Y - Area.Y * size);
        if (size == scale && at == middle && leads.SequenceEqual(next)) return;
        (scale, middle, leads) = (size, at, next);
        InvalidateArrange();
        Redraw();
    }

    void Redraw()
    {
        body.InvalidateVisual();
        foreach (var s in sticks) s.InvalidateVisual();
        lines.InvalidateVisual();
    }

    // ---- layers ----
    sealed class Layer(Action<DrawingContext> draw) : Control { public override void Render(DrawingContext c) => draw(c); }
    const double StickRoom = 96;

    protected override Size MeasureOverride(Size room) { foreach (Layer l in VisualChildren) l.Measure(room); return default; }
    protected override Size ArrangeOverride(Size size)
    {
        var place = new Rect(Area.X * scale + middle.X, Area.Y * scale + middle.Y, Area.Width * scale, Area.Height * scale);
        body.Arrange(place.Inflate(30 * scale));
        for (var i = 0; i < 2; i++) sticks[i].Arrange(new Rect(middle.X + ((i * 2 - 1) * StickX - StickRoom) * scale, middle.Y + (StickY - StickRoom) * scale, 2 * StickRoom * scale, 2 * StickRoom * scale));
        lines.Arrange(new Rect(size));
        pulse.Arrange(new Rect(size));
        return size;
    }
    Matrix Own => Matrix.CreateScale(scale, scale) * Matrix.CreateTranslation(middle);
    /// Drawing units inside a layer.
    Matrix In(Layer l) => Own * Matrix.CreateTranslation(-l.Bounds.X, -l.Bounds.Y);

    // ---- where things are ----
    static readonly string[] Face = ["Triangle", "Circle", "Cross", "Square"], Swipes = ["Left", "Up", "", "Down", "Right"];
    static readonly Vector[] Around = [new(0, -1), new(1, 0), new(0, 1), new(-1, 0)];
    static Point FaceAt(int i) => new Point(KeysX, KeysY) + Around[i] * 80;
    static Point SwipeAt(int i) => new((i - 2) * 78, 112);
    static Point StickAt(int side) => new((side * 2 - 1) * StickX, StickY);

    /// Where a control's line ends, and for some a corner before it that keeps the line clear of the neighbours.
    static (Point End, Point Corner) Anchor(string id)
    {
        static (Point, Point) To(double x, double y) => (new(x, y), new(x, y));
        return id switch
        {
            "TouchPadMode" => To(0, 180), "L2" => To(-414, -40), "L1" => To(-436, 12), "GyroToggle" => To(-279, 62), "R2" => To(414, -40), "R1" => To(436, 12), "Options" => To(279, 62),
            "Up" => (new(-394, 104), new(-442, 104)), "Left" => To(-456, 181), "Down" => To(-394, 258), "Right" => (new(-300, 214), new(-300, 262)),
            "Triangle" => (new(398, 104), new(436, 104)), "Circle" => To(482, 181), "Cross" => To(398, 258), "Square" => (new(282, 218), new(282, 262)),
            "L3" => To(-172, 358), "R3" => To(172, 358),
            _ when id.StartsWith("LeftStick") => To(-225, 326), _ when id.StartsWith("RightStick") => To(225, 326), _ => To(0, 40),
        };
    }

    string? At(Point p)
    {
        if (scale <= 0) return null;
        p = p.Transform(Own.Invert());
        for (var side = 0; side < 2; side++)
        {
            var d = (Vector)(p - StickAt(side));
            if (d.Length > 80) continue;
            if (d.Length < 34 || !keyboard) return side == 0 ? "L3" : "R3";
            return (side == 0 ? "LeftStick" : "RightStick") + (Math.Abs(d.X) > Math.Abs(d.Y) ? d.X > 0 ? "Right" : "Left" : d.Y > 0 ? "Down" : "Up");
        }
        for (var i = 0; i < 4; i++)
        {
            if (((Vector)(p - FaceAt(i))).Length < 40) return Face[i];
            if (Dpad[i].FillContains(p)) return Turns[i];
        }
        for (var i = 0; i < 2; i++) if (new Rect(-22, -34, 44, 66).Contains(p.Transform(Slit[i].Invert()))) return i == 0 ? "GyroToggle" : "Options";
        if (Touch.FillContains(p)) return !keyboard ? "TouchPad" : Math.Abs(p.X) < 39 ? "TouchPad" : "TouchPadSwipe" + Swipes[Math.Clamp((int)Math.Round(p.X / 78) + 2, 0, 4)];
        for (var i = 0; i < 2; i++)
        {
            if (Plate[i].FillContains(p)) return null;
            if (Bumper[i].FillContains(p)) return i == 0 ? "L1" : "R1";
            if (Trigger[i].FillContains(p)) return i == 0 ? "L2" : "R2";
        }
        return null;
    }

    // ---- pointing ----
    public event Action<string?>? Pointed;
    public event Action<string>? Picked;
    string? under;
    static readonly Cursor Hand = new(StandardCursorType.Hand);
    void Under(string? id) { if (under == id) return; under = id; Cursor = id == null ? null : Hand; Pointed?.Invoke(id); }
    /// Something has to be drawn everywhere, or the pointer would not be reported beside the controller.
    public override void Render(DrawingContext context) => context.FillRectangle(Brushes.Transparent, new Rect(Bounds.Size));
    protected override void OnPointerMoved(PointerEventArgs e) { base.OnPointerMoved(e); Under(At(e.GetPosition(this))); }
    protected override void OnPointerExited(PointerEventArgs e) { base.OnPointerExited(e); Under(null); }
    protected override void OnPointerReleased(PointerReleasedEventArgs e)
    {
        base.OnPointerReleased(e);
        if (e.InitialPressMouseButton == MouseButton.Left && At(e.GetPosition(this)) is { } id) Picked?.Invoke(id);
    }

    // ---- drawing ----
    bool Lit(string id) => on.Contains(id) || waiting == id;
    /// What a part is filled with: its own paper, or yellow while it is meant.
    IBrush Paper(string id, IBrush rest) => Lit(id) ? Ginkgo : hot == id ? Pale : rest;
    IPen Sign(string id) => Lit(id) || hot == id ? SymbolOn : Symbol;
    IPen Edge(string id) => Lit(id) ? KeyRimLit : hot == id ? KeyRimHot : KeyRim;

    void DrawBody(DrawingContext c)
    {
        using var _ = c.PushTransform(In(body));
        for (var i = 0; i < 2; i++)
        {
            string trigger = i == 0 ? "L2" : "R2", bumper = i == 0 ? "L1" : "R1";
            c.DrawGeometry(Paper(trigger, TriggerFill), Lit(trigger) || hot == trigger ? Edge(trigger) : Rim, Trigger[i]);
            if (!Lit(trigger) && hot != trigger) c.DrawGeometry(null, TriggerRidge, TriggerHi[i]);
            if (pressure[i] > 0)
            {
                // The physical travel stays on its own shoulder even with a custom binding.
                var x = (i == 0 ? -350 : 350) - 60;
                c.DrawRectangle(CollarInner, Rim, new Rect(x, -100, 120, 13), 6, 6);
                c.DrawRectangle(Ginkgo, null, new Rect(x, -100, 120 * pressure[i] / 255, 13), 6, 6);
            }
            // Mechanical gap separating L2/R2 behind L1/R1.
            c.DrawGeometry(null, RimDark, Bumper[i]);
            c.DrawGeometry(Paper(bumper, BumperFill), Lit(bumper) || hot == bumper ? Edge(bumper) : Rim, Bumper[i]);
            if (!Lit(bumper) && hot != bumper) c.DrawGeometry(null, BumperRidge, BumperHi[i]);
        }
        c.DrawGeometry(Body, null, Core);
        for (var i = 0; i < 2; i++) c.DrawGeometry(null, ArchRim, CoreArch[i]);
        // Sculpted chamfered stick collars on the dark core.
        for (var i = 0; i < 2; i++)
        {
            var at = StickAt(i);
            c.DrawEllipse(CollarFill, CollarEdge, at + new Vector(0, 4), 87, 87);
            c.DrawEllipse(CollarInner, null, at + new Vector(0, 6), 81, 81);
        }
        c.DrawGeometry(Dark, null, TouchWell);
        DrawLight(c);
        for (var i = 0; i < 2; i++)
        {
            c.DrawGeometry(null, ShoulderGap, ShoulderSeam[i]);
            c.DrawGeometry(null, PlateEdgeSeam, PlateSeam[i]);
            c.DrawGeometry(Shell, null, Plate[i]);
            using (c.PushGeometryClip(Plate[i]))
            {
                c.DrawGeometry(GripShade, null, Plate[i]);
                c.DrawGeometry(Haze, null, PlateMid[i]);
                c.DrawGeometry(Mist, null, PlateDeep[i]);
                c.DrawGeometry(InnerMist, null, PlateInner[i]);
            }
            c.DrawGeometry(null, PlateHighlight, PlateHi[i]);
        }

        // touchpad, sitting inside its dark recessed bezel with a thin lower edge
        using (c.PushTransform(Matrix.CreateTranslation(0, 3.5))) c.DrawGeometry(PadLip, null, Touch);
        c.DrawGeometry(Lit("TouchPad") || Lit("TouchPadMode") ? Ginkgo : hot is "TouchPad" or "TouchPadMode" ? Pale : Pad, null, Touch);
        if (!Lit("TouchPad") && !Lit("TouchPadMode") && hot is not ("TouchPad" or "TouchPadMode"))
        {
            using (c.PushGeometryClip(Touch))
            using (c.PushTransform(Matrix.CreateTranslation(-593, 0)))
                if (landscape != null) c.DrawImage(landscape, new Rect(0, 0, 832, 226));
            c.DrawGeometry(null, TouchTop, TouchHi);
        }
        if (keyboard) c.DrawRectangle(InnerMist, null, new Rect(-180, 89, 360, 46), 23, 23);
        if (keyboard)
            for (var i = 0; i < 5; i++)
            {
                var id = "TouchPad" + (i == 2 ? "" : "Swipe" + Swipes[i]);
                var at = SwipeAt(i);
                if (i != 2 && (Lit(id) || hot == id)) c.DrawEllipse(Paper(id, Pad), null, at, 22, 22);
                var pen = Lit(id) || hot == id ? SymbolOn : Faint;
                if (i == 2) c.DrawEllipse(null, pen, at, 7, 7);
                else using (c.PushTransform(Turn(Array.IndexOf(Turns, Swipes[i])) * Matrix.CreateTranslation(at))) c.DrawGeometry(null, pen, SwipeChevron);
            }

        // D-pad: recessed cross well with sculpted crystal-white directional caps
        for (var i = 0; i < 4; i++) c.DrawGeometry(SocketRim, null, DpadWell[i]);
        for (var i = 0; i < 4; i++)
        {
            var id = Turns[i];
            var press = Lit(id) ? 1.2 : 0;
            using (c.PushTransform(Matrix.CreateTranslation(0, 2.2))) c.DrawGeometry(SocketDark, null, Dpad[i]);
            using (c.PushTransform(Matrix.CreateTranslation(0, press)))
            {
                c.DrawGeometry(Paper(id, DpadCap), Edge(id), Dpad[i]);
                using (c.PushTransform(Turn(i) * Matrix.CreateTranslation(-KeysX, KeysY))) c.DrawGeometry(Sign(id).Brush, null, Tip);
            }
        }

        // Face buttons: recessed sockets with domed crystal caps and monochrome symbols
        for (var i = 0; i < 4; i++)
        {
            var id = Face[i];
            var at = FaceAt(i);
            var press = Lit(id) ? 1.2 : 0;
            c.DrawEllipse(SocketRim, null, at, 38.5, 38.5);
            c.DrawEllipse(SocketDark, null, at + new Vector(0, 2), 35.8, 35.8);
            using (c.PushTransform(Matrix.CreateTranslation(at + new Vector(0, press))))
            {
                c.DrawEllipse(Paper(id, KeyCap), Edge(id), default, 34.5, 34.5);
                if (!Lit(id) && hot != id) c.DrawEllipse(null, KeyInner, default, 29.5, 29.5);
                if (i == 1) c.DrawEllipse(null, Sign(id), default, 14.2, 14.2);
                else if (i == 3) c.DrawRectangle(null, Sign(id), new Rect(-12.5, -12.5, 25, 25));
                else c.DrawGeometry(null, Sign(id), i == 0 ? Triangle : Cross);
            }
        }

        // Create and Options: slim recessed tactile pills
        for (var i = 0; i < 2; i++)
            using (c.PushTransform(Slit[i]))
            {
                var id = i == 0 ? "GyroToggle" : "Options";
                var press = Lit(id) ? 1.0 : 0;
                c.DrawRectangle(SocketRim, null, new Rect(-13.5, -24, 27, 49.5), 13.5, 13.5);
                c.DrawRectangle(SocketDark, null, new Rect(-11, -21, 22, 44.5), 11, 11);
                c.DrawRectangle(Paper(id, KeyCap), Edge(id), new Rect(-10.5, -21.5 + press, 21, 43), 10.5, 10.5);
            }
        c.DrawGeometry(null, Mark, Icons);

        // Center: precision speaker grille, inlaid ginkgo home button, mute key, mic pinhole
        for (var i = 0; i < 9; i++)
        {
            var pt = new Point(i < 5 ? (i - 2) * 15.5 : (i - 6.5) * 15.5, i < 5 ? 254 : 268);
            c.DrawEllipse(null, HoleRim, pt + new Vector(0, 0.7), 3.8, 3.8);
            c.DrawEllipse(WellDark, null, pt, 3.8, 3.8);
        }
        using (c.PushTransform(Matrix.CreateScale(0.92, 0.92) * Matrix.CreateTranslation(0, 338))) c.DrawGeometry(WellDark, null, Leaf);
        using (c.PushTransform(Matrix.CreateScale(0.92, 0.92) * Matrix.CreateTranslation(0, 336))) c.DrawGeometry(on.Contains("PS") ? Pale : GoldMetal, null, Leaf);
        c.DrawRectangle(WellDark, null, new Rect(-30, 396, 60, 17), 8.5, 8.5);
        c.DrawRectangle(MuteCap, MuteRim, new Rect(-27, 398, 54, 13), 6.5, 6.5);
        c.DrawRectangle(MuteLed, null, new Rect(-11, 403.5, 22, 2), 1, 1);
        c.DrawRectangle(WellDark, HoleRim, new Rect(-8, 464, 16, 4.5), 2.25, 2.25);
    }

    void DrawLight(DrawingContext c)
    {
        if (glow.Length == 0)
        {
            static Color Blend(Color a, double white, double alpha) => Color.FromArgb(
                (byte)(alpha * 255),
                (byte)(a.R + (255 - a.R) * white),
                (byte)(a.G + (255 - a.G) * white),
                (byte)(a.B + (255 - a.B) * white));
            IPen Beam(double width, double white, double alpha) =>
                new ImmutablePen(new ImmutableSolidColorBrush(Blend(light, white, alpha)), width, null, PenLineCap.Round, PenLineJoin.Round);
            // Layered crisp strokes inside the channel: clean glow without processor-heavy blur.
            glow = [Beam(20, 0, 0.14), Beam(11, 0.12, 0.34), Beam(5, 0.25, 0.92), Beam(2, 0.65, 0.90)];
            playerLed = new ImmutableSolidColorBrush(Blend(light, 0.55, 0.85));
        }
        foreach (var strip in Strip) foreach (var pen in glow) c.DrawGeometry(null, pen, strip);
        c.DrawLine(Trim, new(-134, 227), new(134, 227));
        c.DrawRectangle(playerLed, null, new Rect(-18, 225.2, 36, 3.6), 1.8, 1.8);
    }

    static readonly Geometry Teeth = Geometry.Parse(string.Concat(Enumerable.Range(0, 72).Select(i =>
        FormattableString.Invariant($"M{49 * Math.Cos(i * Math.PI / 36):0.0} {49 * Math.Sin(i * Math.PI / 36):0.0}L{59.5 * Math.Cos(i * Math.PI / 36):0.0} {59.5 * Math.Sin(i * Math.PI / 36):0.0}"))));

    void DrawStick(DrawingContext c, int side)
    {
        using var _ = c.PushTransform(Matrix.CreateScale(scale, scale) * Matrix.CreateTranslation(StickRoom * scale, StickRoom * scale));
        string click = side == 0 ? "L3" : "R3", name = side == 0 ? "LeftStick" : "RightStick";
        c.DrawEllipse(WellDark, RimSoft, new Point(0, 6), 77, 77);
        var push = tilt[side] * 14;
        // Spherical stalk moves beneath the cap inside the deep well.
        using (c.PushTransform(Matrix.CreateTranslation(push * 0.42 + new Vector(0, 7))))
            c.DrawEllipse(StalkFill, null, default, 57, 57);
        using var __ = c.PushTransform(Matrix.CreateTranslation(push));
        c.DrawEllipse(WellDark, null, new Point(0, 5), 62, 62);
        c.DrawEllipse(Rubber, StickOuter, default, 63, 63);
        c.DrawGeometry(null, Knurl, Teeth);
        c.DrawEllipse(null, StickLip, default, 47.5, 47.5);
        if (tilt[side].Length > 0.08)
        {
            var v = tilt[side];
            using (c.PushTransform(Matrix.CreateRotation(Math.Atan2(v.X, -v.Y))))
                c.DrawGeometry(null, Quarter, Arc);
        }
        var clickLit = Lit(click) || hot == click;
        c.DrawEllipse(Paper(click, Dish), null, default, 45.5, 45.5);
        if (!keyboard) return;
        for (var i = 0; i < 4; i++)
        {
            var id = name + Turns[i];
            var meant = Lit(id) || hot == id;
            using (c.PushTransform(Turn(i)))
            {
                if (meant) c.DrawGeometry(null, Lit(id) ? Quarter : QuarterPale, Arc);
                using (c.PushTransform(Matrix.CreateTranslation(0, -29)))
                    c.DrawGeometry(null, meant ? (clickLit ? WayDark : Way) : (clickLit ? WayDark : FaintDark), Chevron);
            }
        }
    }

    // ---- lines ----
    static readonly IPen Thread = new ImmutablePen(0xFF636D74, 1), ThreadInk = new ImmutablePen(0xFF7D878B, 1), ThreadHot = new ImmutablePen(0xFFF2B01E, 2), ThreadHotInk = new ImmutablePen(0xFFB57B00, 2),
        DotHaloDark = new ImmutablePen(0xFF15171A, 1.5), DotHaloLight = new ImmutablePen(0xFFF6F7F6, 1.5);
    void DrawLines(DrawingContext c)
    {
        if (scale <= 0) return;
        Draw(false);
        // Where a line crosses the white paper it needs a darker ink.
        using (c.PushTransform(Own)) foreach (var white in (Geometry[])[.. Plate, Touch])
            using (c.PushGeometryClip(white)) using (c.PushTransform(Own.Invert())) Draw(true);

        void Draw(bool ink)
        {
            foreach (var lead in leads.OrderBy(l => Meant(l) != null))
            {
                var id = Meant(lead);
                var pen = (id != null, ink) switch { (true, false) => ThreadHot, (true, true) => ThreadHotInk, (false, false) => Thread, _ => ThreadInk };
                var (bend, over, to) = Route(lead, id ?? lead.Ids[0]);
                if (lead.Span > 0) c.DrawLine(pen, new(lead.From.X - lead.Span / 2, lead.From.Y), new(lead.From.X + lead.Span / 2, lead.From.Y));
                c.DrawLine(pen, lead.From, bend);
                c.DrawLine(pen, bend, over);
                if (over != to) c.DrawLine(pen, over, to);
                c.DrawEllipse(pen.Brush, id != null ? (ink ? DotHaloLight : DotHaloDark) : null, to, id != null ? 4.2 : 2.5, id != null ? 4.2 : 2.5);
            }
        }
    }
    (Point Bend, Point Corner, Point End) Route(Lead lead, string id)
    {
        var (end, corner) = Anchor(id);
        var (to, over) = (end.Transform(Own), corner.Transform(Own));
        if (lead.Span == 0 && Math.Abs(over.Y - lead.From.Y) < 9)
            (to, over) = (to.WithY(to.Y + lead.From.Y - over.Y), over.WithY(lead.From.Y));
        return (Bend(lead, over), over, to);
    }

    // One light travels from the binding to its button. The shell and lines stay cached.
    TimeSpan? began;
    bool scheduled;
    double progress = 1;
    void Trace()
    {
        began = null;
        progress = 1;
        pulse.InvalidateVisual();
        if (!Motion.On || hot == null || scheduled || TopLevel.GetTopLevel(this) is not { } top) return;
        scheduled = true;
        top.RequestAnimationFrame(Advance);
    }

    void Advance(TimeSpan now)
    {
        scheduled = false;
        if (!Motion.On || hot == null || TopLevel.GetTopLevel(this) is not { } top) return;
        progress = Math.Clamp((now - (began ??= now)).TotalMilliseconds / 270, 0, 1);
        pulse.InvalidateVisual();
        if (progress >= 1) return;
        scheduled = true;
        top.RequestAnimationFrame(Advance);
    }

    void DrawPulse(DrawingContext c)
    {
        if (progress >= 1 || hot == null || leads.FirstOrDefault(l => l.Ids.Contains(hot)) is not { } lead) return;
        var (a, b, end) = Route(lead, hot);
        var path = new[] { lead.From, a, b, end };
        static double Length(Point x, Point y) => ((Vector)(y - x)).Length;
        var distance = (Length(lead.From, a) + Length(a, b) + Length(b, end)) * (1 - Math.Pow(1 - progress, 2));
        for (int i = 1; i < path.Length; i++)
        {
            var length = Length(path[i - 1], path[i]);
            if (length > 0 && distance <= length)
            {
                var at = path[i - 1] + (Vector)(path[i] - path[i - 1]) * (distance / length);
                c.DrawEllipse(Pale, GoldRim, at, 4, 4);
                break;
            }
            distance -= length;
        }
    }

    string? Meant(Lead lead) => lead.Ids.FirstOrDefault(i => i == waiting) ?? lead.Ids.FirstOrDefault(i => i == hot || on.Contains(i));
    /// Straight out of the label, then at 45 degrees to the part.
    static Point Bend(Lead lead, Point to)
    {
        var (dx, dy) = (to.X - lead.From.X, to.Y - lead.From.Y);
        return lead.Span > 0 ? new(lead.From.X, to.Y - Math.Sign(dy) * Math.Min(Math.Abs(dx), Math.Abs(dy) - 8)) : new(to.X - Math.Sign(dx) * Math.Min(Math.Abs(dy), Math.Abs(dx) - 8), lead.From.Y);
    }
}
