// Real clicks and keys in a window that is never shown.
using Avalonia;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Input;
using Avalonia.Media.Imaging;
using Avalonia.VisualTree;
using Yotei;

static class ClickTests
{
    static void Yes(bool ok, string what) { if (!ok) throw new Exception(what); }
    public static T Find<T>(MainWindow w, Func<T, bool> which) where T : Control => w.GetVisualDescendants().OfType<T>().First(c => c.IsEffectivelyVisible && which(c));
    public static void Click(MainWindow w, Control c)
    {
        var at = c.TranslatePoint(new Point(c.Bounds.Width / 2, c.Bounds.Height / 2), w)!.Value;
        w.MouseMove(at); w.MouseDown(at, MouseButton.Left); w.MouseUp(at, MouseButton.Left);
        Tests.Settle(w, 120);
    }
    static string Text(MainWindow w) => string.Join(" ", w.GetVisualDescendants().OfType<TextBlock>().Where(t => t.IsEffectivelyVisible).Select(t => t.Text));

    // The real buttons, on a made-up emulator folder.
    static void CopyAndBringBack()
    {
        if (Emulator.AnyRunning()) { Console.WriteLine("SKIPPED copying saves: an emulator is running"); return; }
        var folder = Emulator.Root;
        var file = Path.Combine(Directory.CreateDirectory(Path.Combine(folder, "_SaveData", "PPSA26344")).FullName, "a.txt");
        File.WriteAllText(file, "first");
        var w = Tests.Open(1280, 800);
        var m = (Model)w.DataContext!;
        w.Show("saves", null);
        Tests.Settle(w, 300);
        Click(w, Find<Button>(w, b => b.Content as string == "Copy now"));
        Tests.Settle(w, 500);
        Yes(m.Emulator.Backups().Length == 1, "copy now");
        File.WriteAllText(file, "second");
        Click(w, Find<Button>(w, b => b.Content as string == "Bring back"));
        Tests.Settle(w, 500);
        Yes(File.ReadAllText(file) == "first", "the copy is back");
        var stored = Directory.GetFiles(Path.Combine(folder, "_SaveBackups"), "a.txt", SearchOption.AllDirectories).Select(File.ReadAllText).Order().ToArray();
        Yes(stored is ["first", "second"], "the save it replaced was kept: " + string.Join(",", stored));
        w.Close();
    }

    static Row RowOf(MainWindow w, string name) => w.GetVisualDescendants().OfType<Row>().First(r => r.Name == name);
    static void ClickIn(MainWindow w, Row row, Func<Control, bool> which)
    {
        row.BringIntoView();
        Tests.Settle(w, 60);
        Click(w, row.GetVisualDescendants().OfType<Control>().First(c => c.IsEffectivelyVisible && which(c)));
    }

    // The nested pause values, automatic folders and extra game patches, on the System page.
    static void SystemPage()
    {
        var patches = Directory.CreateDirectory(Path.Combine(Emulator.Root, "game_patches")).FullName;
        File.WriteAllText(Path.Combine(patches, "a.json"), LogicTests.PatchFile("Less fog", "100", "0011"));
        File.WriteAllText(Path.Combine(patches, "b.json"), LogicTests.PatchFile("No fog", "101", "00"));
        var w = Tests.Open(1280, 800);
        var m = (Model)w.DataContext!;
        w.Show("system", null);
        Tests.Settle(w, 200);

        Yes(RowOf(w, "WaitWords").IsEffectivelyVisible, "auto shows its values");
        m.S.Compile = "always"; Tests.Settle(w, 60);
        Yes(!RowOf(w, "WaitWords").IsEffectivelyVisible, "always hides them");
        m.S.Compile = "auto"; Tests.Settle(w, 60);
        ClickIn(w, RowOf(w, "LeaveOutDraws"), c => c is CheckBox);
        Yes(!m.S.LeaveOutDraws && !RowOf(w, "DrawWords").Usable && m.PauseChanged, "a switch of the pause");
        ClickIn(w, RowOf(w, "PauseReset"), c => c is Button);
        Yes(m.S.LeaveOutDraws && !m.PauseChanged, "back to standard");

        m.S.DlssDir = "C:\\"; Tests.Settle(w, 60);
        ClickIn(w, RowOf(w, "DlssDir"), c => c is Button { Content: "Automatic" });
        Yes(m.S.DlssDir == "", "back to automatic");

        Row Patch(string title) => w.GetVisualDescendants().OfType<Row>().First(r => r.Title == title);
        ClickIn(w, Patch("Less fog"), c => c is CheckBox);
        Yes(m.S.Patches is ["a.json"] && !Patch("No fog").Usable && Patch("No fog").Warn!.Contains("Less fog"), "the second patch for one place is refused");
        ClickIn(w, Patch("Less fog"), c => c is CheckBox);
        Yes(m.S.Patches.Length == 0 && Patch("No fog").Usable, "and free again");
        w.Close();
    }

    // Every long page can be scrolled to its end, with the wheel anywhere on it and with the bar.
    static void Scrolling()
    {
        var patches = Directory.CreateDirectory(Path.Combine(Emulator.Root, "game_patches")).FullName;
        foreach (var f in Directory.GetFiles(patches)) File.Delete(f);
        File.WriteAllText(Path.Combine(patches, "size.json"), LogicTests.PatchFile("Render at 1280x720", "D5E33C", "0011"));
        for (var i = 0; i < 11; i++) File.WriteAllText(Path.Combine(patches, $"p{i}.json"), LogicTests.PatchFile("Patch " + i, "10" + i.ToString("X") + "0", "0011"));
        foreach (var (width, height) in new[] { (1280, 800), (1040, 680) })
            foreach (var page in new[] { "system", "picture" })
            {
                var w = Tests.Open(width, height);
                w.Show(page, null);
                Tests.Settle(w, 300);
                if (page == "system") Yes(w.GetVisualDescendants().OfType<Row>().Count(r => r.Title.StartsWith("Patch ")) == 11 && !w.GetVisualDescendants().OfType<Row>().Any(r => r.Title == "Render at 1280x720"), "a patch for the render size is not listed");
                var main = w.GetVisualDescendants().OfType<ScrollViewer>().First(v => v.Name == "Main");
                double End() => main.Extent.Height - main.Viewport.Height;
                foreach (var x in new[] { 60.0, main.Bounds.Width / 2, main.Bounds.Width - 80 })
                {
                    main.Offset = default;
                    for (var i = 0; i < 25; i++) { w.MouseWheel(new(x, height / 2), new(0, -4)); Tests.Settle(w, 5); }
                    Yes(main.Offset.Y > End() - 2, $"{page} {width}: the wheel at x {x:0} stops at {main.Offset.Y:0} of {End():0}");
                }
                main.Offset = default;
                Tests.Settle(w, 100);
                var thumb = main.GetVisualDescendants().OfType<Avalonia.Controls.Primitives.ScrollBar>().First(b => b.Orientation == Avalonia.Layout.Orientation.Vertical && b.IsEffectivelyVisible && b.TemplatedParent == main).GetVisualDescendants().OfType<Avalonia.Controls.Primitives.Thumb>().First();
                var at = thumb.TranslatePoint(new(thumb.Bounds.Width / 2, thumb.Bounds.Height / 2), w)!.Value;
                w.MouseMove(at); w.MouseDown(at, MouseButton.Left);
                for (var y = at.Y; y < height + 100; y += 3) { w.MouseMove(new(at.X, y)); Tests.Settle(w, 1); }
                w.MouseUp(new(at.X, height + 100), MouseButton.Left);
                Tests.Settle(w, 100);
                Yes(main.Offset.Y > End() - 2, $"{page} {width}: dragging the bar stops at {main.Offset.Y:0} of {End():0}, thumb {thumb.Bounds} at {at}");
                w.Close();
            }
        foreach (var f in Directory.GetFiles(patches)) File.Delete(f);
    }

    // A game that is put there or chosen while the launcher is open shows its picture at once.
    static void PictureAtOnce()
    {
        string Game(string name, bool picture)
        {
            var folder = Directory.CreateDirectory(Path.Combine(Emulator.Root, name, "sce_sys")).FullName;
            File.WriteAllText(Path.Combine(folder, "param.json"), """{"titleId":"PPSA26344","contentVersion":"01.512.000"}""");
            File.WriteAllText(Path.Combine(Emulator.Root, name, "eboot.bin"), "");
            if (picture) foreach (var file in new[] { "pic0.png", "icon0.png" })
            {
                using var drawn = new RenderTargetBitmap(new(640, 360));
                using (var c = drawn.CreateDrawingContext()) c.FillRectangle(Avalonia.Media.Brushes.Teal, new(0, 0, 640, 360));
                drawn.Save(Path.Combine(folder, file));
            }
            return Path.Combine(Emulator.Root, name);
        }
        var w = Tests.Open(1280, 800, "fresh");
        var m = (Model)w.DataContext!;
        Tests.Settle(w, 60);
        var plain = w.Icon;
        Yes(m.Art == null && !m.Ready, "no game yet");
        void Wait(Task work) { while (!work.IsCompleted) Tests.Settle(w, 20); work.GetAwaiter().GetResult(); Tests.Settle(w, 60); }
        var game = Game("game", true);
        Wait(m.Return());
        Yes(m.Ready && m.Art != null && w.Icon != plain, "found when the player comes back");
        var first = m.Art;
        m.S.GameDir = Game("bare", false);
        Wait(m.Look());
        Yes(m.Ready && m.Art == null && w.Icon == plain, "another game without a picture");
        m.S.GameDir = Game("second", true);
        Wait(m.Look());
        Yes(m.Art != null && m.Art != first, "a chosen one");
        w.Close();
        Directory.Delete(game, true);
    }

    public static void Run()
    {
        foreach (var flags in new[] { new string[] { }, ["pad"], ["fresh"], ["empty"], ["old"], ["running"] })
        {
            var w = Tests.Open(1280, 800, flags);
            var m = (Model)w.DataContext!;
            var before = m.S.ToJson();
            foreach (var page in new[] { "Picture", "Controls", "Trophies", "Saves", "System", "Play" })
            {
                Click(w, Find<Button>(w, b => b.Classes.Contains("nav") && b.Content as string == page));
                Yes(Find<Button>(w, b => b.Classes.Contains("here")).Content as string == page, "tab " + page);
            }
            Yes(m.S.ToJson() == before, "opening pages changed a setting, with " + string.Join("+", flags));
            w.Close();
        }

        var window = Tests.Open(1280, 800);
        Tests.Settle(window, 200);
        var model = (Model)window.DataContext!;
        Click(window, Find<Button>(window, b => b.Classes.Contains("link") && b.Content as string == model.UpscalerName));
        Tests.Settle(window, 200);
        var focus = window.FocusManager!.GetFocusedElement() as Visual;
        Yes(focus?.FindAncestorOfType<Row>(true)?.Name == "Upscaler", "the DLSS link leads to its row, got " + focus);

        var failed = Tests.Open(1280, 800, "failed");
        Tests.Settle(failed, 200);
        Click(failed, Find<Button>(failed, b => b.Content as string == "Copy message"));
        Tests.Settle(failed, 200);
        Yes(Text(failed).Contains("Copied."), "copy message");
        failed.Close();

        var undone = false;
        model.Toast("Something happened.", "Undo", () => undone = true);
        Tests.Settle(window, 100);
        Click(window, Find<Button>(window, b => b.Content as string == "Undo"));
        Yes(undone && !Text(window).Contains("Something happened."), "undo in the message");

        model.S.Hdr = !model.S.Hdr;
        window.Close();
        Yes(Config.Read(Config.Parse(File.ReadAllText(Emulator.ConfigFile))!).Hdr == model.S.Hdr, "a change right before closing is saved");
        SystemPage();
        Scrolling();
        PictureAtOnce();
        CopyAndBringBack();
        Console.WriteLine("clicks OK");
    }
}
