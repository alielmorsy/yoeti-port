using System.Globalization;
using Avalonia;
using Avalonia.Animation;
using Avalonia.Animation.Easings;
using Avalonia.Automation;
using Avalonia.Automation.Peers;
using Avalonia.Controls;
using Avalonia.Controls.Documents;
using Avalonia.Media;
using Avalonia.Media.Imaging;

namespace Yotei;

/// The game's picture as the screen shows it, with the part that is really drawn in yellow.
public class FrameView : Cover
{
    public static readonly StyledProperty<Pixels> DrawnProperty = AvaloniaProperty.Register<FrameView, Pixels>(nameof(Drawn));
    public static readonly StyledProperty<Pixels> WholeProperty = AvaloniaProperty.Register<FrameView, Pixels>(nameof(Whole));
    static readonly StyledProperty<double> RatioProperty = AvaloniaProperty.Register<FrameView, double>("Ratio", 1);
    public Pixels Drawn { get => GetValue(DrawnProperty); set => SetValue(DrawnProperty, value); }
    public Pixels Whole { get => GetValue(WholeProperty); set => SetValue(WholeProperty, value); }

    static readonly IBrush Empty = Brush("#24282C"), Snow = Brush("#ECEEED"), Ink = Brush("#16181B"), Ginkgo = Brush("#F2B01E"), Veil = Brush("#6BF2B01E");
    static readonly IPen Outline = new Pen(Snow, 1.5), Edge = new Pen(Ginkgo, 3);
    internal static IBrush Brush(string colour) => new SolidColorBrush(Color.Parse(colour)).ToImmutable();
    static FrameView() => AffectsRender<FrameView>(DrawnProperty, WholeProperty, RatioProperty);

    public FrameView()
    {
        RenderOptions.SetBitmapInterpolationMode(this, BitmapInterpolationMode.HighQuality);
        AutomationProperties.SetControlTypeOverride(this, AutomationControlType.Image);
        if (Motion.On) Transitions = [new DoubleTransition { Property = RatioProperty, Duration = TimeSpan.FromMilliseconds(350), Easing = new ExponentialEaseOut() }];
    }

    protected override void OnPropertyChanged(AvaloniaPropertyChangedEventArgs change)
    {
        base.OnPropertyChanged(change);
        if (change.Property != DrawnProperty && change.Property != WholeProperty || Whole.W == 0 || Drawn.W == 0) return;
        SetValue(RatioProperty, Math.Min(1, (double)Drawn.W / Whole.W));
        AutomationProperties.SetName(this, $"{Drawn} inside {Whole}");
    }

    protected override Size MeasureOverride(Size room)
    {
        var width = double.IsInfinity(room.Width) ? 400 : room.Width;
        return new(width, width * 9 / 16);
    }

    public override void Render(DrawingContext context)
    {
        var all = new Rect(Bounds.Size).Deflate(1.5);
        using (context.PushClip(new RoundedRect(all, 6)))
        {
            context.FillRectangle(Empty, all);
            using (context.PushOpacity(0.58)) base.Render(context);
            var part = all.Size * GetValue(RatioProperty);
            context.DrawRectangle(Veil, Edge, new Rect(all.BottomLeft - new Point(0, part.Height), part));
            Plate(context, Drawn, Ginkgo, Ink, size => all.BottomLeft + new Point(10, -10 - size.Height));
            if (Drawn != Whole) Plate(context, Whole, Ink, Snow, size => all.TopRight + new Point(-10 - size.Width, 10));
        }
        context.DrawRectangle(null, Outline, all, 6, 6);
    }

    void Plate(DrawingContext context, Pixels size, IBrush ground, IBrush colour, Func<Size, Point> place)
    {
        var text = new FormattedText(size.ToString(), CultureInfo.InvariantCulture, FlowDirection.LeftToRight, new Typeface(TextElement.GetFontFamily(this), weight: FontWeight.Bold), 14, colour);
        var box = new Rect(place(new(text.Width + 24, 26)), new Size(text.Width + 24, 26));
        context.DrawRectangle(ground, null, box, 5, 5);
        context.DrawText(text, new(box.X + 12, box.Center.Y - text.Height / 2));
    }
}

/// Thirty frames in a row: white ones are real, striped ones generated. Share: generated ones for every real one.
public class FrameStrip : Control
{
    public static readonly StyledProperty<double> ShareProperty = AvaloniaProperty.Register<FrameStrip, double>(nameof(Share));
    public double Share { get => GetValue(ShareProperty); set => SetValue(ShareProperty, value); }

    static readonly IBrush Real = FrameView.Brush("#ECEEED");
    static readonly IPen Edge = new Pen(FrameView.Brush("#F2B01E"));
    static readonly IBrush Made = new LinearGradientBrush
    {
        StartPoint = new(0, 0, RelativeUnit.Absolute), EndPoint = new(4.25, 4.25, RelativeUnit.Absolute), SpreadMethod = GradientSpreadMethod.Repeat,
        GradientStops = [new(Color.Parse("#F2B01E"), 0), new(Color.Parse("#F2B01E"), 0.5), new(Color.Parse("#00F2B01E"), 0.5), new(Color.Parse("#00F2B01E"), 1)],
    }.ToImmutable();
    static FrameStrip() => AffectsRender<FrameStrip>(ShareProperty);
    public FrameStrip() => Height = 44;

    public override void Render(DrawingContext context)
    {
        const int Count = 30, Gap = 4;
        double Left(int i) => Math.Round(i * (Bounds.Width + Gap) / Count);
        var owed = 0.0;
        for (var i = 0; i < Count; i++)
        {
            var box = new Rect(Left(i), 0, Math.Max(2, Left(i + 1) - Gap - Left(i)), Bounds.Height);
            if (owed > 0.999) { owed--; context.DrawRectangle(Made, Edge, box.Deflate(0.5), 3, 3); }
            else { owed += Share; context.DrawRectangle(Real, null, box, 3, 3); }
        }
    }
}
