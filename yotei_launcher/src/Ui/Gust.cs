using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;

namespace Yotei;

/// The wind that answers the Play button: ginkgo leaves cross the window once.
public class Gust : Control
{
    internal static readonly Geometry Leaf = Geometry.Parse("M20 38C19 31 18 28 17 25 11 26 4 22 1 15 6 8 13 4 19 3L20 9 22 3C29 4 35 9 39 16 35 23 28 26 21 25 21 29 21 33 22 38z");
    static readonly IBrush Colour = new SolidColorBrush(Color.Parse("#E9A00C"));
    record struct Flight(double Size, double Top, double Time, double Wait, double Fall, double Turn);
    Flight[] leaves = [];
    TimeSpan? begin;
    double at;

    public Gust() => IsHitTestVisible = false;

    public void Blow()
    {
        if (!Motion.On || TopLevel.GetTopLevel(this) is not { } top) return;
        var running = leaves.Length != 0;
        var r = Random.Shared;
        leaves = Enumerable.Range(0, 22).Select(_ => new Flight(18 + r.NextDouble() * 46, r.NextDouble() * 0.9, 1.1 + r.NextDouble() * 1.1, r.NextDouble() * 0.6, r.NextDouble() * 0.34 - 0.2, r.NextDouble() * 900 - 300)).ToArray();
        begin = null;
        at = 0;
        if (!running) top.RequestAnimationFrame(Step);
    }
    void Step(TimeSpan now)
    {
        at = (now - (begin ??= now)).TotalSeconds;
        if (at > 2.8 || !Motion.On) { leaves = []; begin = null; }
        InvalidateVisual();
        if (leaves.Length > 0) TopLevel.GetTopLevel(this)?.RequestAnimationFrame(Step);
    }
    public override void Render(DrawingContext context)
    {
        foreach (var f in leaves)
        {
            var t = Math.Clamp((at - f.Wait) / f.Time, 0, 1);
            if (t is <= 0 or >= 1) continue;
            t = t * t * (3 - 2 * t);
            var place = Matrix.CreateTranslation(-20, -20) * Matrix.CreateScale(f.Size / 40, f.Size / 40) * Matrix.CreateRotation(f.Turn * t * Math.PI / 180)
                * Matrix.CreateTranslation(Bounds.Width * (1.26 * t - 0.12), Bounds.Height * (f.Top + f.Fall * t));
            using (context.PushTransform(place)) context.DrawGeometry(Colour, null, Leaf);
        }
    }
}
