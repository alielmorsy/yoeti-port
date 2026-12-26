using System.Runtime.InteropServices;
using Avalonia;

namespace Yotei;

static class Program
{
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern IntPtr FindWindow(string? cls, string title);
    [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr window);
    [DllImport("user32.dll")] static extern bool ShowWindow(IntPtr window, int how);

    [STAThread]
    static void Main(string[] args)
    {
        using var once = new Mutex(true, "YoteiLauncher", out var first);
        if (!first)
        {
            var window = FindWindow(null, MainWindow.Name_);
            ShowWindow(window, 9);
            SetForegroundWindow(window);
            return;
        }
        BuildAvaloniaApp().StartWithClassicDesktopLifetime(args);
    }

    // Drawn by the processor: the graphics card's memory belongs to the game.
    public static AppBuilder BuildAvaloniaApp() => AppBuilder.Configure<App>().UseWin32().UseSkia()
        .With(new Win32PlatformOptions { RenderingMode = [Win32RenderingMode.Software] });
}
