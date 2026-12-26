using System.ComponentModel;
using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Media;
using Avalonia.Media.Imaging;

namespace Yotei;

/// One trophy in the list. A hidden one is masked until the player opens it.
public sealed class Tile(Trophy trophy) : INotifyPropertyChanged
{
    static readonly Dictionary<string, (string Name, IBrush Colour)> Grades = new() { ["P"] = ("Platinum", Brush("#A9CBE6")), ["G"] = ("Gold", Brush("#E8B21C")), ["S"] = ("Silver", Brush("#C4C9CC")), ["B"] = ("Bronze", Brush("#A8673A")) };
    static IBrush Brush(string colour) => new SolidColorBrush(Color.Parse(colour)).ToImmutable();
    public static string GradeName(string grade) => Grades.TryGetValue(grade, out var g) ? g.Name : "";
    public static IBrush? GradeColour(string grade) => Grades.TryGetValue(grade, out var g) ? g.Colour : null;

    public event PropertyChangedEventHandler? PropertyChanged;
    public Trophy Trophy => trophy;
    public Bitmap? Icon { get; private set; }
    public bool Chosen { get; private set; }
    public bool Masked { get; private set; } = trophy.Hidden && !trophy.Unlocked;
    public string Name => Masked ? "Hidden trophy" : trophy.Name;
    public string Line => GradeName(trophy.Grade) + (trophy.Unlocked ? ", unlocked" : "");
    public string Spoken => $"{Name}, {Line}";
    public IBrush? Colour => Grades.TryGetValue(trophy.Grade, out var g) ? g.Colour : null;

    public void Choose(bool on) { Chosen = on; if (on) Masked = false; Changed(); }
    public void Show(Bitmap? icon) { Icon = icon; Changed(); }
    void Changed() => PropertyChanged?.Invoke(this, new(""));
}

public partial class TrophiesPage : Page
{
    public static readonly Choice[] Filters = [new("all", "All"), new("done", "Unlocked"), new("open", "Still to get")];
    Tile[] tiles = [];
    Tile? chosen;
    bool left;
    double progress;

    public TrophiesPage()
    {
        InitializeComponent();
        Filter.SelectionChanged += (_, _) => List();
        BarTrack.SizeChanged += (_, e) => UpdateBar(e.NewSize.Width);
        Tiles.SizeChanged += (_, e) => UpdateColumns(e.NewSize.Width);
        Tiles.LayoutUpdated += (_, _) => UpdateColumns(Tiles.Bounds.Width);
    }

    void UpdateBar(double trackWidth)
    {
        if (progress <= 0 || trackWidth <= 0) { BarFill.Width = 0; return; }
        BarFill.Width = Math.Max(6, Math.Round(trackWidth * progress));
    }

    void UpdateColumns(double width)
    {
        if (width > 0 && Tiles.ItemsPanelRoot is Avalonia.Controls.Primitives.UniformGrid grid)
            grid.Columns = width > 740 ? 3 : 2;
    }

    public override async void Shown()
    {
        var m = M;
        var (game, emulator, language) = (m.Info.GameDir, Emulator.Root, m.S.Language);
        await m.Try(async () => tiles = (await Task.Run(() => m.Trophies.Load(game, emulator, language))).Select(t => new Tile(t)).ToArray());
        if (left) return;
        Lead.Text = tiles.Length == 0 ? "No trophy list found. It comes from your game folder." : "Kept on this PC. No PlayStation account is involved.";
        if (tiles.Length == 0) { Count.Text = "No list loaded"; StageEmpty.IsVisible = true; return; }
        var done = tiles.Where(t => t.Trophy.Unlocked).ToArray();
        Count.Text = $"{done.Length} of {tiles.Length}";
        progress = tiles.Length > 0 ? (double)done.Length / tiles.Length : 0;
        BarTrack.IsVisible = true;
        UpdateBar(BarTrack.Bounds.Width);
        Grades.Children.Clear();
        foreach (var g in new[] { "P", "G", "S", "B" })
        {
            var row = new StackPanel { Orientation = Avalonia.Layout.Orientation.Horizontal, Spacing = 6 };
            row.Children.Add(new Avalonia.Controls.Shapes.Ellipse { Width = 10, Height = 10, Fill = Tile.GradeColour(g), VerticalAlignment = Avalonia.Layout.VerticalAlignment.Center });
            row.Children.Add(new TextBlock { Text = $"{Tile.GradeName(g)}\u00a0{done.Count(t => t.Trophy.Grade == g)}/{tiles.Count(t => t.Trophy.Grade == g)}", Classes = { "soft" }, FontSize = 13.5 });
            Grades.Children.Add(row);
        }
        Filter.IsVisible = true;
        // Never a hidden one: only the player may open those.
        if ((done.MaxBy(t => t.Trophy.At) ?? tiles.FirstOrDefault(t => !t.Masked)) is { } first) Choose(first);
        List();
        UpdateColumns(Tiles.Bounds.Width);
        foreach (var tile in tiles) if (!tile.Masked) await Paint(tile);
    }

    public override void Left()
    {
        left = true;
        Tiles.ItemsSource = null;
        (Big.Source as Bitmap)?.Dispose();
        Big.Source = null;
        foreach (var tile in tiles) { var icon = tile.Icon; tile.Show(null); icon?.Dispose(); }
        tiles = [];
    }

    void List()
    {
        if ((Filter.SelectedItem as Choice)?.Value is not string filter) return;
        var shown = tiles.Where(t => filter == "all" || t.Trophy.Unlocked == (filter == "done")).ToArray();
        Tiles.ItemsSource = shown;
        Nothing.IsVisible = tiles.Length > 0 && shown.Length == 0;
    }

    async void OnTile(object? sender, RoutedEventArgs e)
    {
        if ((sender as Control)?.DataContext is not Tile tile || tile == chosen) return;
        Choose(tile);
        await Paint(tile);
    }

    async void Choose(Tile tile)
    {
        chosen?.Choose(false);
        chosen = tile;
        tile.Choose(true);
        var t = tile.Trophy;
        One.IsVisible = true;
        OneName.Text = t.Name;
        OneText.Text = t.Detail;
        OneState.Text = t.Unlocked ? "Unlocked" + t.At?.ToString(" d MMMM yyyy 'at' HH:mm", CultureInfo.InvariantCulture)
            : t.Hidden ? "The game keeps this one hidden. You chose to look." : "Not unlocked yet";
        StatePill.Background = PaintStage(t.Unlocked ? "GoodBg" : "Raised");
        OneState.Foreground = PaintStage(t.Unlocked ? "Good" : "Soft");
        var picture = await Picture(t, 196);
        if (left || chosen != tile) { picture?.Dispose(); return; }
        (Big.Source as Bitmap)?.Dispose();
        Big.Source = picture;
    }
    IBrush? PaintStage(string key) => StatePill.TryFindResource(key, StatePill.ActualThemeVariant, out var b) ? b as IBrush : null;

    async Task Paint(Tile tile)
    {
        if (left || tile.Icon != null) return;
        var icon = await Picture(tile.Trophy, 52);
        if (left || tile.Icon != null) icon?.Dispose(); else tile.Show(icon);
    }

    /// Decoded away from the window's thread, no larger than it is shown.
    Task<Bitmap?> Picture(Trophy t, int width)
    {
        var (trophies, pixels) = (M.Trophies, (int)Math.Ceiling(width * (TopLevel.GetTopLevel(this)?.RenderScaling ?? 1)));
        return Task.Run(() =>
        {
            try { return trophies.Icon(t.Id) is { } png ? Decode(png, pixels, !t.Unlocked) : null; }
            catch (Exception) { return null; } // the list is still useful without one picture
        });
    }

    /// locked: grey and faded.
    internal static unsafe Bitmap Decode(byte[] png, int width, bool locked)
    {
        using var stream = new MemoryStream(png);
        if (!locked) return Bitmap.DecodeToWidth(stream, width);
        var picture = WriteableBitmap.DecodeToWidth(stream, width);
        using var frame = picture.Lock();
        var bytes = new Span<byte>((void*)frame.Address, frame.RowBytes * frame.Size.Height);
        for (var i = 0; i + 3 < bytes.Length; i += 4)
        {
            // Colours come multiplied with the alpha, so all four fade alike. Red and blue count the same: their order does not matter.
            bytes[i] = bytes[i + 1] = bytes[i + 2] = (byte)((bytes[i] * 2 + bytes[i + 1] * 6 + bytes[i + 2] * 2) * 6 / 100);
            bytes[i + 3] = (byte)(bytes[i + 3] * 6 / 10);
        }
        return picture;
    }
}
