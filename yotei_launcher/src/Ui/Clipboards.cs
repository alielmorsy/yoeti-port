using Avalonia;
using Avalonia.Controls;

namespace Yotei;

static class Clipboards
{
    /// Copies a text so that it can still be pasted after the launcher is closed.
    public static Task Put(Visual from, Model m, string text) => m.Try(async () =>
    {
        var clipboard = TopLevel.GetTopLevel(from)!.Clipboard!;
        await clipboard.SetTextAsync(text);
        await clipboard.FlushAsync();
        m.Toast("Copied.");
    });
}
