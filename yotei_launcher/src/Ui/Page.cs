using Avalonia;
using Avalonia.Controls;

namespace Yotei;

/// One page of the launcher. The window makes a fresh one on every visit and sets the Model as its DataContext.
public class Page : UserControl
{
    public static readonly StyledProperty<Control?> StageProperty = AvaloniaProperty.Register<Page, Control?>(nameof(Stage));
    /// What the dark half shows. It is moved out of the page, so page-level Styles and Resources do not reach it.
    public Control? Stage { get => GetValue(StageProperty); set => SetValue(StageProperty, value); }
    /// The page takes the whole window on the dark ground and has no stage.
    public virtual bool Full => false;
    // The highlight of a row reaches a little over the page's edge.
    public Page() => ClipToBounds = false;
    protected Model M => (Model)DataContext!;
    /// On the screen, DataContext set. Good place to load things.
    public virtual void Shown() { }
    /// A link led to this part of the page. False: the window looks for a Row of that name.
    public virtual bool Open(string part) => false;
    /// About to be dropped.
    public virtual void Left() { }
}
