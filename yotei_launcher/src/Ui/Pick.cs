using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Data;

namespace Yotei;

/// ui:Pick.Value binds the Value of the chosen Choice in a ListBox (Classes="seg") or ComboBox. Never writes "nothing chosen" back.
public sealed class Pick : AvaloniaObject
{
    static readonly object Unset = new();
    public static readonly AttachedProperty<object?> ValueProperty = AvaloniaProperty.RegisterAttached<Pick, SelectingItemsControl, object?>("Value", Unset, defaultBindingMode: BindingMode.TwoWay);
    public static object? GetValue(SelectingItemsControl c) => c.GetValue(ValueProperty);
    public static void SetValue(SelectingItemsControl c, object? value) => c.SetValue(ValueProperty, value);

    static Pick()
    {
        ValueProperty.Changed.AddClassHandler<SelectingItemsControl>((c, _) => Show(c));
        ItemsControl.ItemsSourceProperty.Changed.AddClassHandler<SelectingItemsControl>((c, _) => Show(c));
        SelectingItemsControl.SelectedItemProperty.Changed.AddClassHandler<SelectingItemsControl>((c, e) =>
        {
            if (GetValue(c) == Unset) return;
            if (e.NewValue is Choice choice) c.SetCurrentValue(ValueProperty, choice.Value);
            else if (c.ItemsSource != null) Avalonia.Threading.Dispatcher.UIThread.Post(() => Show(c)); // Ctrl+click took the choice away
        });
    }
    static void Show(SelectingItemsControl c)
    {
        if (GetValue(c) == Unset || c.ItemsSource == null) return;
        var item = c.ItemsSource.OfType<Choice>().FirstOrDefault(x => Equals(x.Value, GetValue(c)));
        if (item != null) c.SelectedItem = item;
    }
}
