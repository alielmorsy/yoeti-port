using System.Globalization;
using Avalonia;
using Avalonia.Animation;
using Avalonia.Collections;
using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Media;

namespace Yotei;

/// One copy in the list.
public sealed record SaveLine(string Name, string When, string Size)
{
    public static string Megabytes(long bytes) => (bytes / 1048576.0).ToString("0.0", CultureInfo.InvariantCulture) + "\u00a0MB";
    public static SaveLine Of(SaveCopy c) => new(c.Name, DateTime.TryParseExact(c.Name[..Math.Min(19, c.Name.Length)], "yyyy-MM-dd_HH-mm-ss", CultureInfo.InvariantCulture, DateTimeStyles.None, out var at)
        ? at.ToString("ddd d MMMM 'at' HH:mm", CultureInfo.InvariantCulture) : c.Name, Megabytes(c.Bytes));
}

public partial class SavesPage : Page
{
    readonly AvaloniaList<SaveLine> lines = [];
    bool working;

    public SavesPage() { InitializeComponent(); List.ItemsSource = lines; }

    public override async void Shown() { var m = M; await m.Try(() => Reload(m)); Reading.IsVisible = false; }

    async Task Reload(Model m)
    {
        var copies = await Task.Run(m.Emulator.Backups);
        var next = copies.Select(SaveLine.Of).ToArray();
        // Lines that stay are not made anew, so the focus stays too.
        foreach (var gone in lines.Except(next).ToArray()) lines.Remove(gone);
        for (var i = 0; i < next.Length; i++) if (i >= lines.Count || lines[i] != next[i]) lines.Insert(i, next[i]);
        Empty.IsVisible = copies.Length == 0;
        Total.Text = copies.Length == 0 ? "No copies yet" : $"{copies.Length} {(copies.Length == 1 ? "copy" : "copies")}, {SaveLine.Megabytes(copies.Sum(c => c.Bytes))}";
    }

    /// One at a time: the second click of a double click must not hit the line that moved under the pointer.
    async Task Work(Action<Emulator> work, Func<string> done)
    {
        if (working) return;
        working = true;
        var m = M;
        await m.Try(async () => { await Task.Run(() => work(m.Emulator)); await Reload(m); m.Toast(done()); });
        working = false;
    }

    async void OnCopy(object? sender, RoutedEventArgs e)
    {
        var before = lines.Count;
        await Work(x => x.Backup(), () => lines.Count > before ? "Save copied." : "The game has not saved anything yet.");
    }
    async void OnBringBack(object? sender, RoutedEventArgs e)
    {
        if ((sender as Control)?.DataContext is SaveLine line) await Work(x => x.Restore(line.Name), () => $"Your save from {line.When} is back.");
    }
    async void OnFolder(object? sender, RoutedEventArgs e) => await M.Try(() => { M.Emulator.OpenFolder("backups"); return Task.CompletedTask; });
}

public sealed partial class Model
{
    public string NoCopies => "No copies yet." + (S.Backup ? " The first one is made when you press Play." : "");
}

/// The game's picture rising out of the dark half, cut along its slanted edge.
public class SaveArt : Cover
{
    static readonly IBrush Fade = new LinearGradientBrush
    {
        StartPoint = new(0, 0, RelativeUnit.Relative), EndPoint = new(0, 1, RelativeUnit.Relative),
        GradientStops = [new(Color.Parse("#15171A"), 0.24), new(Color.Parse("#CC15171A"), 0.42), new(Color.Parse("#0015171A"), 0.76)],
    }.ToImmutable();

    public SaveArt()
    {
        IsHitTestVisible = false;
        if (!Motion.On) return;
        // Waits for the dark ground to slide in below it.
        Opacity = 0;
        Transitions = [new DoubleTransition { Property = OpacityProperty, Duration = TimeSpan.FromMilliseconds(400), Delay = TimeSpan.FromMilliseconds(200) }];
        Loaded += (_, _) => Opacity = 1;
    }

    public override void Render(DrawingContext context)
    {
        if (Source == null) return;
        var dark = new StreamGeometry();
        using (var g = dark.Open())
        {
            g.BeginFigure(new(Slant.Lean, 0), true);
            g.LineTo(new(Bounds.Width, 0));
            g.LineTo(new(Bounds.Width, Bounds.Height));
            g.LineTo(new(0, Bounds.Height));
            g.EndFigure(true);
        }
        using (context.PushGeometryClip(dark))
        {
            base.Render(context);
            context.FillRectangle(Fade, new Rect(Bounds.Size));
        }
    }
}
