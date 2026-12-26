// logic                                 rules, settings, controller reports
// clicks                                clicks and keys through all pages
// controls [folder]                     the Controls page in detail, with pictures of its states if there is a folder
// updates [real|shots <folder>]         new versions and downloads, see UpdatesTests.cs
// shots <folder> <page>[@WxH][+flag]... pictures of pages, without a window on the screen. Flags: pad fresh empty (no emulator either) old (an emulator without a version) patches (three, one chosen, one that does not fit) running failed other
//                                       Reads the folders in the player's own settings, writes only into a temporary folder.
using System.Text.Json.Nodes;
using Avalonia;
using Avalonia.Headless;
using Avalonia.Input;
using Avalonia.Threading;
using Avalonia.VisualTree;
using Yotei;

static class Tests
{
    static string mine = "";

    [STAThread]
    static int Main(string[] args)
    {
        // Report test failures to the invoking terminal, including in the
        // background processes used by the interrupted-update test.
        try { return Run(args); }
        catch (Exception error)
        {
            Console.Error.WriteLine($"Failed {args.FirstOrDefault() ?? "logic"}: {error}");
            return 1;
        }
    }

    static int Run(string[] args)
    {
        if (args is ["updates", "victim", var sandbox, _])
        {
            // This worker only installs into the parent's throwaway folder.
            // It needs neither Avalonia nor a reset of the parent's data.
            Environment.SetEnvironmentVariable("YOTEI_LAUNCHER_DATA", sandbox);
            return UpdatesTests.Run(args);
        }
        mine = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "YoteiLauncher", "settings.json");
        var root = Path.Combine(Path.GetTempPath(), "yotei-tests-" + (args.FirstOrDefault() ?? "logic"));
        if (Directory.Exists(root)) Directory.Delete(root, true);
        Directory.CreateDirectory(root);
        Environment.SetEnvironmentVariable("YOTEI_LAUNCHER_DATA", root);
        if (args is [] or ["logic"]) { LogicTests.Run(); return 0; }
        AppBuilder.Configure<App>().UseSkia().UseHeadless(new AvaloniaHeadlessPlatformOptions { UseHeadlessDrawing = false }).SetupWithoutStarting();
        Motion.On = false;
        if (args is ["motion", var destination]) return MotionShots(destination);
        if (args is ["shots", var folder, .. var pages]) return Shots(folder, pages);
        if (args[0] == "updates") return UpdatesTests.Run(args);
        if (args[0] == "controls") return ControlsTests.Run(args.ElementAtOrDefault(1) ?? "");
        ClickTests.Run();
        return 0;
    }

    // Capture the same live interaction with and without Windows animation effects.
    static int MotionShots(string folder)
    {
        foreach (var animate in new[] { true, false })
        {
            Motion.On = animate;
            var path = Directory.CreateDirectory(Path.Combine(folder, animate ? "normal" : "reduced")).FullName;
            var window = Open(1280, 800, "fresh", "pad");
            window.Show("controls", "pad");
            Settle(window);
            var key = window.GetVisualDescendants().OfType<KeyChip>().First(c => c.Control.Id == "Cross");
            var pad = window.GetVisualDescendants().OfType<PadView>().Single();
            var frames = new List<(long Time, Avalonia.Media.Imaging.Bitmap Frame)>();
            var clock = System.Diagnostics.Stopwatch.StartNew();
            frames.Add((0, window.CaptureRenderedFrame()!));
            window.MouseMove(key.TranslatePoint(new(10, 10), window)!.Value);
            foreach (var ms in new[] { 15, 65, 130, 210, 380 })
            {
                Settle(window, (int)Math.Max(1, ms - clock.ElapsedMilliseconds));
                frames.Add((clock.ElapsedMilliseconds, window.CaptureRenderedFrame()!));
            }
            if (pad.Hot != "Cross") throw new Exception("Binding did not highlight");
            foreach (var (time, frame) in frames) using (frame) frame.Save(Path.Combine(path, $"trace-{time:000}.png"));
            window.MouseMove(new(4, 4));
            Settle(window, 350);
            if (pad.Hot != null) throw new Exception("Highlight did not clear");
            window.CaptureRenderedFrame()!.Save(Path.Combine(path, "exit.png"));
            window.Close();
        }
        return 0;
    }

    static int Shots(string folder, string[] pages)
    {
        Directory.CreateDirectory(folder);
        foreach (var spec in pages)
        {
            var flags = spec.Split('+')[1..];
            var place = spec.Split('+')[0].Split('@');
            var size = place.Length > 1 ? place[1].Split('x').Select(int.Parse).ToArray() : [1280, 800];
            var window = Open(size[0], size[1], flags);
            window.Show(place[0], flags.FirstOrDefault(f => f.StartsWith("row="))?[4..]);
            Settle(window);
            var file = Path.Combine(folder, spec.Replace('@', '_').Replace('+', '_').Replace('=', '-') + ".png");
            window.CaptureRenderedFrame()!.Save(file);
            Console.WriteLine(file);
            window.Close();
        }
        return 0;
    }

    public static MainWindow Open(int width, int height, params string[] flags)
    {
        // Only a file with a version (this program's own), or without one.
        var exe = Path.Combine(Emulator.Root, "kyty_emulator.exe");
        if (flags.Contains("empty")) File.Delete(exe); else if (flags.Contains("old")) File.WriteAllText(exe, ""); else File.Copy(Environment.ProcessPath!, exe, true);
        if (flags.Contains("patches"))
        {
            var folder = Directory.CreateDirectory(Path.Combine(Emulator.Root, "game_patches")).FullName;
            foreach (var (file, name, at) in new[] { ("fog.json", "Less fog", "100"), ("no_fog.json", "No fog", "100"), ("lock.json", "Render at 1280x720", "D5E33C") }) File.WriteAllText(Path.Combine(folder, file), LogicTests.PatchFile(name, at, "0011"));
        }
        var model = new Model();
        if (!flags.Contains("empty") && !flags.Contains("fresh") && File.Exists(mine)) model.Use(Settings.Parse(File.ReadAllText(mine)));
        if (flags.Contains("patches")) model.S.Patches = ["fog.json", "lock.json"];
        model.Info = model.Emulator.Look(model.S);
        model.Info.Screen = new(2560, 1440);
        if (flags.Contains("pad")) model.Pad = new("DualSense", 82, false, true, true, true);
        if (flags.Contains("running")) model.Game = new(GameKind.Running, DateTime.Now.AddMinutes(-12));
        if (flags.Contains("other")) model.Game = new(GameKind.Other);
        if (flags.Contains("failed")) model.Game = new(GameKind.Failed, Code: 1, Tail: "Invalid input mapping: Cross=Spcae");
        var window = new MainWindow(model, live: false) { Width = width, Height = height };
        window.Show();
        window.Begin();
        return window;
    }

    /// Lets background loading, layout and rendering finish.
    public static void Settle(MainWindow window, int ms = 600)
    {
        for (var end = Environment.TickCount64 + ms; Environment.TickCount64 < end; Thread.Sleep(15)) { Dispatcher.UIThread.RunJobs(); AvaloniaHeadlessPlatform.ForceRenderTimerTick(); }
    }
}
