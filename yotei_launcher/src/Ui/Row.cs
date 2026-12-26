using Avalonia;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Controls.Metadata;

namespace Yotei;

/// One setting: title and explanation on the left, its control on the right (Tall: below).
[PseudoClasses(":tall")]
public class Row : ContentControl
{
    public static readonly StyledProperty<string> TitleProperty = AvaloniaProperty.Register<Row, string>(nameof(Title), "");
    public static readonly StyledProperty<string?> HelpProperty = AvaloniaProperty.Register<Row, string?>(nameof(Help));
    public static readonly StyledProperty<string?> WarnProperty = AvaloniaProperty.Register<Row, string?>(nameof(Warn));
    public static readonly StyledProperty<bool> TallProperty = AvaloniaProperty.Register<Row, bool>(nameof(Tall));
    public static readonly StyledProperty<bool> UsableProperty = AvaloniaProperty.Register<Row, bool>(nameof(Usable), true);

    public string Title { get => GetValue(TitleProperty); set => SetValue(TitleProperty, value); }
    public string? Help { get => GetValue(HelpProperty); set => SetValue(HelpProperty, value); }
    /// A red line above the help text. Null or "" hides it.
    public string? Warn { get => GetValue(WarnProperty); set => SetValue(WarnProperty, value); }
    public bool Tall { get => GetValue(TallProperty); set => SetValue(TallProperty, value); }
    /// False makes the control itself unavailable, its explanation stays readable.
    public bool Usable { get => GetValue(UsableProperty); set => SetValue(UsableProperty, value); }

    protected override void OnPropertyChanged(AvaloniaPropertyChangedEventArgs change)
    {
        base.OnPropertyChanged(change);
        if (change.Property == TallProperty) PseudoClasses.Set(":tall", Tall);
        if ((change.Property == ContentProperty || change.Property == TitleProperty) && Content is Control c and not Button && !c.IsSet(AutomationProperties.NameProperty))
            AutomationProperties.SetName(c, Title);
    }
}
