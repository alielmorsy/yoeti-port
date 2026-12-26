using System.Globalization;
using Avalonia;
using Avalonia.Controls;

namespace Yotei;

/// A slider that moves in steps and says its value.
public class Slide : Slider
{
    public static readonly StyledProperty<double> StepProperty = AvaloniaProperty.Register<Slide, double>(nameof(Step), 1);
    public static readonly StyledProperty<string> UnitProperty = AvaloniaProperty.Register<Slide, string>(nameof(Unit), "");
    public static readonly DirectProperty<Slide, string> TextProperty = AvaloniaProperty.RegisterDirect<Slide, string>(nameof(Text), s => s.Text);
    string text = "";
    public double Step { get => GetValue(StepProperty); set => SetValue(StepProperty, value); }
    /// Written right behind the number.
    public string Unit { get => GetValue(UnitProperty); set => SetValue(UnitProperty, value); }
    public string Text { get => text; private set => SetAndRaise(TextProperty, ref text, value); }

    public Slide() { IsSnapToTickEnabled = true; Follow(); }
    void Follow()
    {
        TickFrequency = SmallChange = Step;
        LargeChange = Step * 10;
        Text = Math.Round(Value, 2).ToString("#,0.##", CultureInfo.InvariantCulture) + Unit;
    }
    protected override void OnPropertyChanged(AvaloniaPropertyChangedEventArgs change)
    {
        base.OnPropertyChanged(change);
        if (change.Property == ValueProperty || change.Property == StepProperty || change.Property == UnitProperty) Follow();
    }
}
