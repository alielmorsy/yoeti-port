using Avalonia;
using Avalonia.Controls;
using Avalonia.Media.Imaging;

namespace Yotei;

/// A picture that fills its place and is cut off so that the point Focus stays in view (0 to 1).
public class Cover : Control
{
    public static readonly StyledProperty<Bitmap?> SourceProperty = AvaloniaProperty.Register<Cover, Bitmap?>(nameof(Source));
    public static readonly StyledProperty<Point> FocusProperty = AvaloniaProperty.Register<Cover, Point>("Focus", new(0.5, 0.5));
    public Bitmap? Source { get => GetValue(SourceProperty); set => SetValue(SourceProperty, value); }
    public Point FocusPoint { get => GetValue(FocusProperty); set => SetValue(FocusProperty, value); }
    static Cover() => AffectsRender<Cover>(SourceProperty, FocusProperty);

    public override void Render(Avalonia.Media.DrawingContext context)
    {
        if (Source is not { } picture || Bounds.Width <= 0 || Bounds.Height <= 0) return;
        var part = Bounds.Size / Math.Max(Bounds.Width / picture.Size.Width, Bounds.Height / picture.Size.Height);
        context.DrawImage(picture, new Rect(new Point((picture.Size.Width - part.Width) * FocusPoint.X, (picture.Size.Height - part.Height) * FocusPoint.Y), part), new Rect(Bounds.Size));
    }
}
