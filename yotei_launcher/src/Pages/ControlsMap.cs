using Avalonia;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Media;

namespace Yotei;

/// The key of one control: a button that shows it and waits for a new one when pressed.
sealed class KeyChip : Button
{
    protected override Type StyleKeyOverride => typeof(Button);
    readonly TextBlock text = new() { TextAlignment = TextAlignment.Center, TextWrapping = TextWrapping.Wrap };
    public GameControl Control { get; }
    readonly bool small;

    public KeyChip(GameControl control, bool small = false)
    {
        (Control, this.small) = (control, small);
        MinHeight = 0;
        Classes.Add("chip");
        Classes.Set("small", small);
        // A long name gets smaller instead of being cut.
        Content = new Viewbox { StretchDirection = StretchDirection.DownOnly, Child = text };
    }

    public void Show(string input, bool waiting)
    {
        var label = waiting ? "Press now" : input == "" ? "Not set" : Logic.Label(input);
        AutomationProperties.SetName(this, Control.Action + ": " + (waiting ? "press the new one now" : label));
        ToolTip.SetTip(this, small ? $"{Control.Action}: {label}" : null);
        text.Text = small && !waiting ? input switch { "" => "–", "Up" => "↑", "Down" => "↓", "Left" => "←", "Right" => "→", _ => label } : label;
        var tight = small && text.Text.Length > 2;
        var folds = tight && text.Text.Contains(' ') && !Classes.Contains("free");
        text.FontSize = tight ? 11.5 : 14;
        text.LineHeight = folds ? 12.5 : double.NaN;
        text.MaxWidth = folds ? 44 : 200;
        Classes.Set("none", input == "" && !waiting);
        Classes.Set("wait", waiting);
    }
}

/// One label: what a control does, what it is called, and its chip. A stick has four, laid out like the arrow keys.
sealed class KeyLabel : Panel
{
    const double Gap = 12;
    public KeyChip[] Chips { get; }
    public string[] Ids { get; }
    readonly Panel keys;
    readonly StackPanel words;
    readonly bool left;

    public KeyLabel(string name, string button, bool left, params GameControl[] controls)
    {
        this.left = left;
        Ids = [.. controls.Select(c => c.Id)];
        Chips = [.. controls.Select(c => new KeyChip(c, controls.Length > 1))];
        words = new() { VerticalAlignment = VerticalAlignment.Center };
        words.Children.Add(new TextBlock { Text = name, Classes = { "name" }, TextAlignment = left ? TextAlignment.Right : TextAlignment.Left });
        if (button != name) words.Children.Add(new TextBlock { Text = button, Classes = { "button" }, TextAlignment = left ? TextAlignment.Right : TextAlignment.Left });
        if (Chips.Length == 1) { keys = new Panel(); keys.Children.Add(Chips[0]); }
        else
        {
            keys = new Grid { RowDefinitions = new("Auto,Auto"), ColumnDefinitions = new("Auto,Auto,Auto"), RowSpacing = 4, ColumnSpacing = 4 };
            for (var i = 0; i < 4; i++)
            {
                Chips[i].Width = 48;
                Chips[i].Height = 28;
                Chips[i].Padding = new Thickness(2, 0);
                Grid.SetRow(Chips[i], i == 0 ? 0 : 1);
                Grid.SetColumn(Chips[i], i == 0 ? 1 : i - 1);
                keys.Children.Add(Chips[i]);
            }
        }
        keys.VerticalAlignment = VerticalAlignment.Center;
        Children.AddRange([words, keys]);
    }

    public bool Settable { set => keys.IsVisible = value; }
    protected override Size MeasureOverride(Size room)
    {
        keys.Measure(room);
        words.Measure(new(Math.Max(0, room.Width - Need), room.Height));
        return new(Need + words.DesiredSize.Width, Math.Max(keys.DesiredSize.Height, words.DesiredSize.Height));
    }
    double Need => keys.IsVisible ? keys.DesiredSize.Width + Gap : 0;
    protected override Size ArrangeOverride(Size size)
    {
        keys.Arrange(new Rect(left ? size.Width - keys.DesiredSize.Width : 0, 0, keys.DesiredSize.Width, size.Height));
        words.Arrange(new Rect(left ? 0 : Need, 0, size.Width - Need, size.Height));
        return size;
    }
    /// Where its line begins.
    public Point Edge => new(left ? Bounds.Width + 6 : -6, Bounds.Height / 2);
}

/// Puts the labels around the controller and tells the drawing where their lines begin.
sealed class ControlsMap : Panel
{
    const double Top = 72, MinRow = 39.5, MaxRow = 64, StickRow = 1.5;
    // Where each label would like to stand, in the drawing's units. The third one must not stand lower, or its line would cross the keys below it.
    static readonly double[] Wish = [-34, 20, 52, 106, 181, 262, 330, 400, 480];
    const int Fixed = 2;
    readonly PadView pad;
    readonly KeyLabel[] left, right;
    readonly Panel top;
    readonly Control below;
    readonly string[] topIds;

    public ControlsMap(PadView pad, KeyLabel[] left, KeyLabel[] right, Panel top, string[] topIds, Control below)
    {
        (this.pad, this.left, this.right, this.top, this.topIds, this.below) = (pad, left, right, top, topIds, below);
        Children.AddRange([pad, .. left, top, .. right, below]);
    }

    static double Weight(int row) => row == 7 ? StickRow : 1;
    static readonly double Rest = Enumerable.Range(Fixed, 9 - Fixed).Sum(Weight) - 0.5;
    static double Column(double width) => Math.Clamp(width * 0.23, 242, 290);
    static double Gap(double width) => Math.Clamp(width * 0.038, 30, 60);
    static double Scale(double width) => (width - 2 * (Column(width) + Gap(width))) / PadShapes.Area.Width;
    static double Y(double units, double scale) => Top + (units - PadShapes.Area.Y) * scale;

    protected override Size MeasureOverride(Size room)
    {
        foreach (var l in (KeyLabel[])[.. left, .. right]) l.Measure(new(Column(room.Width), double.PositiveInfinity));
        top.Measure(Size.Infinity);
        below.Measure(Size.Infinity);
        pad.Measure(room);
        return new(0, Y(Wish[Fixed], Math.Min(Scale(room.Width), 0.36)) + Rest * MinRow);
    }

    protected override Size ArrangeOverride(Size size)
    {
        var scale = Math.Min(Scale(size.Width), (size.Height - Top) / PadShapes.Area.Height);
        var (column, wide, middle) = (Column(size.Width), PadShapes.Area.Width * scale, size.Width / 2);
        // On a wide window the labels come closer, so the lines stay short.
        var inset = Math.Max(0, (size.Width - wide) / 2 - column - 110);

        var y = new double[9];
        y[Fixed] = Y(Wish[Fixed], scale);
        var row = Math.Clamp(Math.Min(y[Fixed] / (Fixed + 0.5), (size.Height - y[Fixed]) / Rest), MinRow, MaxRow);
        double Step(int i) => row * (Weight(i) + Weight(i + 1)) / 2;
        for (var i = Fixed - 1; i >= 0; i--) y[i] = Math.Min(Y(Wish[i], scale), y[i + 1] - Step(i));
        for (var i = Fixed + 1; i < 9; i++) y[i] = Math.Max(Y(Wish[i], scale), y[i - 1] + Step(i - 1));
        for (var i = 0; i < 9; i++)
        {
            var high = Weight(i) * row;
            left[i].Arrange(new(inset, y[i] - high / 2, column, high));
            right[i].Arrange(new(size.Width - inset - column, y[i] - high / 2, column, high));
        }
        top.Arrange(new(middle - top.DesiredSize.Width / 2, 0, top.DesiredSize.Width, top.DesiredSize.Height));
        below.Arrange(new(middle - below.DesiredSize.Width / 2, Math.Min(Y(530, scale), size.Height - below.DesiredSize.Height), below.DesiredSize.Width, below.DesiredSize.Height));

        // The line under the touchpad's row ends below its outer chips.
        var span = top.DesiredSize.Width - top.Children[2].DesiredSize.Width + 46;
        pad.Place(new(middle - wide / 2, Top, wide, PadShapes.Area.Height * scale),
            [.. left.Concat(right).Select(l => new Lead(l.Ids, l.Bounds.Position + l.Edge)), new Lead(topIds, new(middle, top.DesiredSize.Height + 5), span)]);
        pad.Arrange(new(size));
        return size;
    }
}
