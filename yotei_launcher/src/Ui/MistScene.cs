using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;

namespace Yotei;

/// Mount Yōtei in ink and mist, the Play page without a game's picture. Drawn once per size, nothing moves.
public class MistScene : Control
{
    static readonly Color Mist = Color.Parse("#E0E2E1"), Snow = Color.Parse("#F3F5F4"), Ink = Color.Parse("#16181B");
    static readonly IBrush Gold = new SolidColorBrush(Color.Parse("#F2B01E")).ToImmutable(), Deep = new SolidColorBrush(Color.Parse("#D99508")).ToImmutable();
    static readonly IPen Vein = new Pen(new SolidColorBrush(Color.Parse("#3C765000")), 0.8).ToImmutable();

    // Place (right of the text), size, turn, and how much the leaf is seen from the side.
    static readonly (double X, double Y, double Size, double Turn, double Tilt, bool Deep)[] Leaves =
    [
        (0.905, 0.62, 92, 28, 0.86, false), (0.63, 0.115, 58, -34, 1, false), (0.955, 0.17, 50, 64, 0.62, true), (0.545, 0.30, 30, 18, 0.8, false), (0.60, 0.80, 64, -58, 0.7, true),
        (0.835, 0.405, 26, 110, 0.9, false), (0.715, 0.655, 34, 40, 0.55, false), (0.785, 0.885, 46, 150, 0.95, false), (0.51, 0.565, 20, -20, 0.9, true), (0.985, 0.42, 34, -70, 0.9, false),
        (0.665, 0.47, 17, 75, 0.7, true), (0.80, 0.09, 20, -12, 0.85, false), (0.97, 0.90, 30, 12, 0.6, true), (0.69, 0.965, 24, -95, 0.9, false), (0.875, 0.27, 14, 50, 0.8, false),
    ];

    Size drawnFor;
    readonly List<(IBrush Brush, Geometry Shape)> layers = [];

    public MistScene() => IsHitTestVisible = false;

    static Color Fade(Color c, double alpha) => new((byte)Math.Round(255 * alpha), c.R, c.G, c.B);
    static Color Mix(Color a, Color b, double t) => new(255, (byte)(a.R + (b.R - a.R) * t), (byte)(a.G + (b.G - a.G) * t), (byte)(a.B + (b.B - a.B) * t));
    static IBrush Between(Point from, Point to, params (Color Color, double At)[] stops)
    {
        var brush = new LinearGradientBrush { StartPoint = new(from, RelativeUnit.Absolute), EndPoint = new(to, RelativeUnit.Absolute) };
        foreach (var (color, at) in stops) brush.GradientStops.Add(new(color, at));
        return brush.ToImmutable();
    }
    /// Smooth hills between -1 and 1, the same ones every time.
    static double Rough(double x, int seed)
    {
        static double At(int i, int seed) { var n = unchecked((uint)(i * 374761393 + seed * 668265263)); n = unchecked((n ^ (n >> 13)) * 1274126177); return (n ^ (n >> 16)) / (double)uint.MaxValue * 2 - 1; }
        double sum = 0, size = 0.55;
        for (var octave = 0; octave < 5; octave++, x *= 2.1, size *= 0.5)
        {
            var (i, t) = ((int)Math.Floor(x), x - Math.Floor(x));
            t = t * t * (3 - 2 * t);
            sum += size * (At(i, seed + octave) * (1 - t) + At(i + 1, seed + octave) * t);
        }
        return sum;
    }
    static Geometry Shape(Action<StreamGeometryContext> draw) { var shape = new StreamGeometry(); using (var g = shape.Open()) { g.SetFillRule(FillRule.NonZero); draw(g); } return shape; }
    static void Outline(StreamGeometryContext g, IEnumerable<Point> points) { var first = true; foreach (var p in points) { if (first) g.BeginFigure(p, true); else g.LineTo(p); first = false; } g.EndFigure(true); }

    void Build(double w, double h)
    {
        layers.Clear();
        void Add(IBrush brush, Geometry shape) => layers.Add((brush, shape));
        void Wisp(double x, double y, double wide, double high, Color color, double alpha)
        {
            var brush = new RadialGradientBrush { GradientStops = { new(Fade(color, alpha), 0), new(Fade(color, alpha * 0.72), 0.35), new(Fade(color, alpha * 0.22), 0.7), new(Fade(color, 0), 1) }, RadiusX = RelativeScalar.Middle, RadiusY = RelativeScalar.Middle };
            Add(brush.ToImmutable(), new EllipseGeometry(new Rect(x - wide, y - high, wide * 2, high * 2)));
        }
        void Ridge(double from, double height, double rough, double step, int seed, Color tone, double strength, double deep, double trees)
        {
            var random = new Random(seed);
            var line = new List<Point>();
            for (var x = w * from; x <= w + step; x += step)
            {
                var t = (x / w - from) / (1 - from);
                line.Add(new(x, h * (height - rough * Rough(t * 3.2, seed) - 0.05 * t * t) + h * 0.10 * Math.Pow(1 - t, 3)));
            }
            var top = line.Min(p => p.Y);
            Add(Between(new(0, top), new(0, top + h * deep), (Fade(tone, strength), 0), (Fade(tone, strength * 0.62), 0.4), (Fade(tone, 0), 1)), Shape(g =>
            {
                Outline(g, line.Append(new(w + step, h)).Append(new(w * from, h)));
                // Firs: a narrow pointed tree on every few steps of the line.
                if (trees > 0) foreach (var p in line)
                {
                    var tall = h * trees * (0.45 + random.NextDouble() * 0.75);
                    var at = p.X + random.NextDouble() * step;
                    if (random.NextDouble() < 0.86) Outline(g, [new(at, p.Y - tall), new(at + tall * 0.10, p.Y - tall * 0.55), new(at + tall * 0.07, p.Y - tall * 0.55), new(at + tall * 0.21, p.Y + tall * 0.3), new(at - tall * 0.21, p.Y + tall * 0.3), new(at - tall * 0.07, p.Y - tall * 0.55), new(at - tall * 0.10, p.Y - tall * 0.55)]);
                }
            }));
        }

        // The volcano: steep at the crater, wide at the foot. down: 0 at the crater, 1 at the foot; side: -1 to 1 from flank to flank.
        double topX = w * 0.745, topY = h * 0.185, tall = h * 0.58, crater = h * 0.066, wide = h * 1.02;
        double Half(double down) => crater + wide * Math.Pow(down, 1.36);
        Point On(double side, double down) => new(topX + side * Half(down) + h * 0.010 * Rough(down * 7, side < 0 ? 3 : 4) * Math.Min(1, down * 6), topY + tall * down);

        // A darker sky behind the peak, or its snow would not show.
        Wisp(topX, topY + h * 0.02, h * 1.00, h * 0.42, Mix(Ink, Mist, 0.55), 0.34);
        Ridge(0.30, 0.60, 0.045, h * 0.017, 11, Mix(Ink, Mist, 0.62), 0.42, 0.20, 0);

        var rim = Enumerable.Range(0, 13).Select(i => { var s = i / 6.0 - 1; return new Point(topX + s * crater, topY + h * (0.010 * (1 - s * s) + 0.011 * Rough(i * 0.55, 23) * (1 - s * s))); });
        var body = Shape(g => Outline(g, Enumerable.Range(0, 60).Select(i => On(-1, 1 - i / 60.0)).Concat(rim).Concat(Enumerable.Range(1, 60).Select(i => On(1, i / 60.0)))));
        Add(Between(new(0, topY), new(0, topY + tall), (Snow, 0), (Snow, 0.32), (Mix(Snow, Mist, 0.6), 0.6), (Fade(Mist, 0), 1)), body);
        // The light comes from the left, so the right flank lies in the shade.
        Add(new RadialGradientBrush
        {
            Center = new(new Point(topX + h * 0.36, topY + h * 0.27), RelativeUnit.Absolute), GradientOrigin = new(new Point(topX + h * 0.36, topY + h * 0.27), RelativeUnit.Absolute),
            RadiusX = new(h * 0.46, RelativeUnit.Absolute), RadiusY = new(h * 0.34, RelativeUnit.Absolute),
            GradientStops = { new(Fade(Ink, 0.30), 0), new(Fade(Ink, 0.24), 0.35), new(Fade(Ink, 0.10), 0.70), new(Fade(Ink, 0), 1) },
        }.ToImmutable(), body);

        // Gullies: brush strokes that run down from the crater, few in the snow, many below it.
        var r = new Random(5);
        foreach (var (count, start, length, thick, alpha) in new[] { (46, 0.015, 0.26, 0.0030, 0.34), (105, 0.15, 0.32, 0.0048, 0.26), (170, 0.34, 0.36, 0.0080, 0.15), (120, 0.50, 0.40, 0.0140, 0.09) })
            Add(Between(new(0, topY), new(0, topY + tall), (Fade(Ink, alpha), 0), (Fade(Ink, alpha), 0.45), (Fade(Ink, alpha * 0.45), 0.72), (Fade(Ink, 0), 0.98)), Shape(g =>
            {
                for (var n = 0; n < count; n++)
                {
                    var side = Math.Clamp(r.NextDouble() * 2 - 1 + (r.NextDouble() < 0.30 ? 0.35 : 0), -0.97, 0.97);
                    double from = start + r.NextDouble() * 0.26, to = Math.Min(0.99, from + length * (0.35 + 0.65 * r.NextDouble())), half = h * thick * (0.35 + r.NextDouble()), wave = r.NextDouble() * 50;
                    Point Mid(double t) { var d = from + (to - from) * t; var p = On(side, d); return new(p.X + h * 0.012 * Rough(d * 8 + wave, 41), p.Y); }
                    var steps = Enumerable.Range(0, 9).Select(i => i / 8.0).ToArray();
                    double Thick(double t) => half * Math.Pow(Math.Sin(Math.PI * Math.Pow(t, 0.7)), 0.8) + 0.15;
                    Outline(g, steps.Select(t => Mid(t) + new Point(-Thick(t), 0)).Concat(steps.Reverse().Select(t => Mid(t) + new Point(Thick(t) * 0.8, 0))));
                }
            }));

        Wisp(topX - h * 0.42, h * 0.635, h * 0.75, h * 0.085, Mist, 0.95);
        Wisp(topX + h * 0.40, h * 0.60, h * 0.62, h * 0.070, Mist, 0.90);
        Ridge(0.28, 0.735, 0.050, h * 0.0085, 17, Mix(Ink, Mist, 0.42), 0.62, 0.20, 0.020);
        Wisp(w * 0.66, h * 0.80, h * 0.80, h * 0.080, Mist, 0.92);
        Wisp(w * 0.98, h * 0.775, h * 0.45, h * 0.055, Mist, 0.80);
        Ridge(0.28, 0.900, 0.055, h * 0.0125, 26, Mix(Ink, Mist, 0.14), 0.86, 0.26, 0.046);
        Wisp(w * 0.74, h * 1.02, h * 1.05, h * 0.115, Mist, 0.94);
        // Calm ground for the text.
        Add(Between(new(w * 0.34, 0), new(w * 0.78, 0), (Mist, 0), (Fade(Mist, 0.82), 0.25), (Fade(Mist, 0.42), 0.50), (Fade(Mist, 0.13), 0.75), (Fade(Mist, 0), 1)), new RectangleGeometry(new Rect(0, 0, w, h)));
    }

    public override void Render(DrawingContext context)
    {
        Draw(context, Bounds.Size);
    }

    internal void Draw(DrawingContext context, Size sizeToDraw)
    {
        var (w, h) = sizeToDraw;
        if (w <= 0 || h <= 0) return;
        if (drawnFor != sizeToDraw) { Build(w, h); drawnFor = sizeToDraw; }
        foreach (var (brush, shape) in layers) context.DrawGeometry(brush, null, shape);
        foreach (var l in Leaves)
        {
            var size = l.Size * h / 800 / 40;
            using (context.PushTransform(Matrix.CreateTranslation(-20, -20) * Matrix.CreateScale(size * l.Tilt, size) * Matrix.CreateRotation(l.Turn * Math.PI / 180) * Matrix.CreateTranslation(w * l.X, h * l.Y)))
            {
                context.DrawGeometry(l.Deep ? Deep : Gold, null, Gust.Leaf);
                if (l.Size > 28) foreach (var x in new[] { 6.0, 13, 27, 34 }) context.DrawLine(Vein, new(20, 25), new(x, 13 - Math.Abs(x - 20) * -0.15));
            }
        }
    }
}
