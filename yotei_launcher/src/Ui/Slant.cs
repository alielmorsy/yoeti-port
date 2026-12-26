using Avalonia;
using Avalonia.Animation;
using Avalonia.Animation.Easings;
using Avalonia.Controls;
using Avalonia.Media;

namespace Yotei;

/// The dark ground with its slanted left edge. Edge is where the edge meets the bottom, as a part of the width.
public class Slant : Control
{
    public const double Lean = 72;
    public static readonly StyledProperty<double> EdgeProperty = AvaloniaProperty.Register<Slant, double>(nameof(Edge), 1.1);
    public double Edge { get => GetValue(EdgeProperty); set => SetValue(EdgeProperty, value); }
    static readonly IBrush NightBrush = new SolidColorBrush(Color.Parse("#15171A")).ToImmutable();
    static Slant() => AffectsRender<Slant>(EdgeProperty);

    public Slant()
    {
        IsHitTestVisible = false;
        if (Motion.On) Transitions = [new DoubleTransition { Property = EdgeProperty, Duration = TimeSpan.FromMilliseconds(320), Easing = new ExponentialEaseOut() }];
    }

    public override void Render(DrawingContext context)
    {
        double w = Bounds.Width, h = Bounds.Height, x = Edge * w;
        if (x >= w) return;
        var shape = new StreamGeometry();
        using (var g = shape.Open())
        {
            g.BeginFigure(new(x + Lean, 0), true);
            g.LineTo(new(w, 0));
            g.LineTo(new(w, h));
            g.LineTo(new(x, h));
            g.EndFigure(true);
        }
        context.DrawGeometry(NightBrush, null, shape);
    }
}

static class Motion
{
    [System.Runtime.InteropServices.DllImport("user32.dll")] static extern bool SystemParametersInfo(uint what, uint a, out int value, uint b);
    /// False when "Animation effects" is off in Windows.
    public static TimeSpan SwitchDuration => On ? TimeSpan.FromMilliseconds(180) : TimeSpan.Zero;
    public static bool On = !SystemParametersInfo(0x1042, 0, out var on, 0) || on != 0;
}
