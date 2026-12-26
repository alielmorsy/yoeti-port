using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Win32;
using Microsoft.Win32.SafeHandles;

namespace Yotei
{
    /// Name: its place in the folder, like versions/0.4.0/kyty_emulator.exe. Version "": an old one that does not know config.json.
    public sealed record Exe(string Name, string Version, bool MouseLook)
    {
        public string Label => Version == "" ? Name : Name == "kyty_emulator.exe" ? Version : $"{Version} ({Name})";
    }
    public sealed record Pc(string Gpu, string Cpu, int Vram, int Ram);
    public sealed record SaveCopy(string Name, long Bytes);

    /// What was found on this PC for the chosen folders.
    public sealed class Info
    {
        public Exe[] Exes = [];
        public string GameDir = "", DlssDir = "", FsrDir = "", GameVersion = "";
        public string AskedGame = ""; // the setting that GameDir was looked up for
        public GamePatch[] Patches = [];
        public bool GameOk;
        public string? Art; // the game's own key picture
        public string[] Gpus = [];
        public Pc Pc = new("", "", 0, 0);
        public int Threads = Environment.ProcessorCount;
        public Pixels Screen = new(1920, 1080);
    }

    /// Finds, starts and watches the emulator, and looks after config.json and the saves. Never writes into the game.
    public sealed class Emulator
    {
        /// The folder with the launcher, the emulator and everything they share. YOTEI_LAUNCHER_DATA is for tests.
        public static readonly string Root = Path.TrimEndingDirectorySeparator(Path.GetFullPath(Environment.GetEnvironmentVariable("YOTEI_LAUNCHER_DATA") is { Length: > 0 } own ? own : AppContext.BaseDirectory));
        public static readonly string LauncherVersion = typeof(Emulator).Assembly.GetName().Version!.ToString(3);
        public static string ConfigFile => Path.Combine(Root, "config.json");
        public static string PatchFile => Path.Combine(Root, "game_patch.json");
        public static string GameFolder => Path.Combine(Root, "game");
        static string ErrorFile => Path.Combine(Root, "last_run.txt");
        // Of launchers that did not live in the emulator's folder. Only read.
        static string OldSettings => Environment.GetEnvironmentVariable("YOTEI_LAUNCHER_DATA") is { Length: > 0 } ? Path.Combine(Root, "settings.json")
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "YoteiLauncher", "settings.json");
        const string Stamp = "yyyy-MM-dd_HH-mm-ss";

        public event Action<uint, string>? Exited;
        public volatile bool Running;
        readonly Dictionary<string, bool> mouseLook = new Dictionary<string, bool>();
        JsonObject config = new(); // as last read or written, with the keys nobody here knows
        DateTime seen;             // when that was, by the file's own time

        public static string Full(string path) => path == "" ? "" : Path.GetFullPath(path, Root);
        /// Inside the folder without its place on the disk, so that it can be moved.
        public static string Short(string path)
        {
            var inside = path == "" ? "" : Path.GetRelativePath(Root, path);
            return inside == ".." || inside.StartsWith("..\\") || Path.IsPathRooted(inside) ? path : inside.Replace('\\', '/');
        }

        /// Somebody else wrote config.json since it was read or written here.
        public bool Edited => File.GetLastWriteTimeUtc(ConfigFile) != seen;

        bool ReadConfig(out bool broken)
        {
            broken = false;
            var time = File.GetLastWriteTimeUtc(ConfigFile);
            using var file = new StreamReader(new FileStream(ConfigFile, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete));
            if (Config.Parse(file.ReadToEnd()) is { } read) config = read;
            // Keep it for a look.
            else { File.Copy(ConfigFile, ConfigFile + ".broken", true); broken = true; }
            seen = time;
            return !broken;
        }

        /// Null when there are none yet or they cannot be read. Without config.json the settings of an older launcher are taken.
        public Settings? LoadSettings(out bool broken)
        {
            broken = false;
            try
            {
                if (File.Exists(ConfigFile)) return ReadConfig(out broken) ? Config.Read(config) : null;
                if (File.Exists(OldSettings) && Config.Parse(File.ReadAllText(OldSettings)) is { } old)
                {
                    var taken = Settings.Parse(old);
                    taken.Suggested = taken.GameDir != "";
                    return taken;
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { }
            return null;
        }

        /// config.json as it would be written now.
        public JsonObject Fill(Settings s, Info info, bool padConnected)
        {
            var next = config.DeepClone().AsObject();
            Config.Write(next, s, info.AskedGame == s.GameDir ? Short(info.GameDir) : "", padConnected);
            return next;
        }

        /// Writes config.json and the game patch that belongs to it.
        public void SaveSettings(Settings s, Info info, bool padConnected)
        {
            if (File.Exists(ConfigFile) && Edited) ReadConfig(out _); // for the keys that are not ours
            var next = Fill(s, info, padConnected);
            Put(PatchFile, Config.Text(Patches.Combine(s, info.Patches).Patch));
            Put(ConfigFile, Config.Text(next));
            config = next;
            seen = File.GetLastWriteTimeUtc(ConfigFile);
        }
        // Never leaves half a file.
        static void Put(string file, string text)
        {
            var fresh = file + ".new";
            File.WriteAllText(fresh, text);
            // A writable folder can still disallow copying file metadata. Keep the
            // atomic replacement, and let actual write/lock failures reach the UI.
            if (File.Exists(file)) File.Replace(fresh, file, null, ignoreMetadataErrors: true);
            else File.Move(fresh, file);
        }

        public static bool AnyRunning()
        {
            var all = Process.GetProcesses();
            try { return all.Any(p => p.ProcessName.StartsWith("kyty_emulator", StringComparison.OrdinalIgnoreCase)); }
            finally { foreach (var p in all) p.Dispose(); }
        }

        /// kyty_emulator*.exe next to the launcher and in versions/<version>, newest first.
        static (Exe Exe, FileInfo File)[] Exes()
        {
            var versions = Path.Combine(Root, "versions");
            var files = new DirectoryInfo(Root).GetFiles("kyty_emulator*.exe").Concat(!Directory.Exists(versions) ? []
                : new DirectoryInfo(versions).GetDirectories().Select(d => new FileInfo(Path.Combine(d.FullName, "kyty_emulator.exe"))).Where(f => f.Exists));
            return files.Select(f => (File: f, Version: VersionOf(f.FullName)))
                // One without a number: its folder says it, and what lies next to the launcher came with it.
                .OrderByDescending(f => f.Version ?? (Version.TryParse(f.File.Directory!.Name.Split('_')[0], out var said) ? said : Version.Parse(LauncherVersion))).ThenByDescending(f => f.File.LastWriteTimeUtc)
                .Select(f => (new Exe(Short(f.File.FullName), f.Version?.ToString(3) ?? "", f.Version != null), f.File)).ToArray();
        }
        // An emulator without a version is from before config.json. Compilers can write 0.0.0.0 by themselves.
        static Version? VersionOf(string file)
        {
            var v = FileVersionInfo.GetVersionInfo(file);
            return v.FileMajorPart + v.FileMinorPart + v.FileBuildPart == 0 ? null : new(v.FileMajorPart, v.FileMinorPart, v.FileBuildPart);
        }

        /// The folder itself or one in it, whichever holds the game. "" when none does.
        static string FindGame(string folder, out string version)
        {
            version = "";
            string[] inside = [];
            try { if (Directory.Exists(folder)) inside = Directory.GetDirectories(folder); }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { }
            foreach (var d in inside.Order().Prepend(folder)) if (File.Exists(Path.Combine(d, "eboot.bin")) && ReadGame(d, out version)) return d;
            version = "";
            return "";
        }

        /// Reads the disk: call it away from the window's thread.
        public Info Look(Settings s) { lock (mouseLook) return LookNow(s); }
        Info LookNow(Settings s)
        {
            var info = new Info { AskedGame = s.GameDir };
            info.Exes = Exes().Select((x, i) => x.Exe.Version == "" && (i == 0 || x.Exe.Name == s.EmulatorExe) && KnowsMouseLook(x.File) ? x.Exe with { MouseLook = true } : x.Exe).ToArray();

            var chosen = Full(s.GameDir);
            if (chosen != "") info.GameDir = FindGame(chosen, out info.GameVersion);
            // A renamed folder inside game/ is found again.
            if (info.GameDir == "" && (chosen + "\\").StartsWith(chosen == "" ? "" : GameFolder + "\\", StringComparison.OrdinalIgnoreCase)) info.GameDir = FindGame(GameFolder, out info.GameVersion);
            info.GameOk = info.GameDir != "";
            var art = Path.Combine(info.GameDir, "sce_sys", "pic0.png");
            if (info.GameOk && File.Exists(art)) info.Art = art;

            // A chosen folder is the only place, as for the emulator.
            string First(string file, string own, string usual) => (own != "" ? [Full(own)] : new[] { Path.Combine(Root, usual), Root }).FirstOrDefault(p => File.Exists(Path.Combine(p, file))) ?? "";
            info.DlssDir = First("nvngx_dlss.dll", s.DlssDir, "dlss");
            info.FsrDir = First("amd_fidelityfx_loader_vk.dll", s.FsrDir, "fsr");
            info.Patches = Patches.Load(Path.Combine(Root, "game_patches"));
            info.Gpus = Gpus();
            info.Pc = FindPc(info.Gpus);
            return info;
        }

        static bool ReadGame(string folder, out string version)
        {
            version = "";
            try
            {
                var data = JsonNode.Parse(File.ReadAllText(Path.Combine(folder, "sce_sys", "param.json")));
                version = data?["contentVersion"]?.ToString() ?? "";
                return data?["titleId"]?.ToString() == Logic.TitleId;
            }
            catch (Exception e) when (e is IOException or JsonException or InvalidOperationException or UnauthorizedAccessException) { return false; }
        }

        // An older emulator ends with an error on an option it does not know, so look for it in the program first.
        bool KnowsMouseLook(FileInfo exe)
        {
            var key = exe.FullName + exe.LastWriteTimeUtc.Ticks;
            if (mouseLook.TryGetValue(key, out var known)) return known;
            try { known = File.ReadAllBytes(exe.FullName).AsSpan().IndexOf("MouseLook=On"u8) >= 0; }
            catch (IOException) { return false; }
            return mouseLook[key] = known;
        }

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        struct DisplayDevice
        {
            public int size;
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 32)] public string name;
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string text;
            public int flags;
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string id;
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string key;
        }
        [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern bool EnumDisplayDevices(string? device, uint index, ref DisplayDevice data, uint flags);

        static string[] Gpus()
        {
            var names = new List<string>();
            var d = new DisplayDevice { size = Marshal.SizeOf<DisplayDevice>() };
            for (uint i = 0; EnumDisplayDevices(null, i, ref d, 0); i++) if (!names.Contains(d.text)) names.Add(d.text);
            return names.ToArray();
        }

        [StructLayout(LayoutKind.Sequential)]
        struct MemoryStatus { public int size, load; public ulong total, free, totalPage, freePage, totalVirtual, freeVirtual, extended; }
        [DllImport("kernel32.dll")] static extern bool GlobalMemoryStatusEx(ref MemoryStatus status);

        static Pc FindPc(string[] gpus)
        {
            var memory = new MemoryStatus { size = Marshal.SizeOf<MemoryStatus>() };
            GlobalMemoryStatusEx(ref memory);
            // The card with the most memory of its own is the one the game should use.
            var best = "";
            long vram = 0;
            using (var cards = Registry.LocalMachine.OpenSubKey(@"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"))
                foreach (var name in cards?.GetSubKeyNames().Where(n => n.StartsWith('0')) ?? [])
                    using (var card = cards!.OpenSubKey(name))
                        if (card?.GetValue("DriverDesc") is string text && gpus.Contains(text) && card.GetValue("HardwareInformation.qwMemorySize") is long size && size > vram) { best = text; vram = size; }
            var cpu = Registry.GetValue(@"HKEY_LOCAL_MACHINE\HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString", "") as string ?? "";
            return new(best != "" ? best : gpus.FirstOrDefault() ?? "", cpu.Trim(), (int)Math.Round(vram / 1073741824.0), (int)Math.Round(memory.total / 1073741824.0));
        }

        // ---- saves ----
        static string Saves => Path.Combine(Root, "_SaveData");
        static string Store => Path.Combine(Root, "_SaveBackups");

        static void CopyFolder(string from, string to)
        {
            Directory.CreateDirectory(to);
            foreach (var d in Directory.GetDirectories(from, "*", SearchOption.AllDirectories)) Directory.CreateDirectory(to + d.Substring(from.Length));
            foreach (var f in Directory.GetFiles(from, "*", SearchOption.AllDirectories)) File.Copy(f, to + f.Substring(from.Length));
        }

        string FreshName()
        {
            var name = DateTime.Now.ToString(Stamp);
            for (var i = 2; Directory.Exists(Path.Combine(Store, name)); i++) name = DateTime.Now.ToString(Stamp) + "_" + i;
            return name;
        }

        // Copying, bringing back and starting never overlap: a second one is refused, not queued.
        int saving;
        void Alone(Action work)
        {
            if (Interlocked.Exchange(ref saving, 1) == 1) throw new InvalidOperationException("The saves are being copied. Try again in a moment.");
            try
            {
                // A copy made while the game writes would mix two saves, and could make the game's own save fail.
                if (Running || AnyRunning()) throw new InvalidOperationException("Close the game first.");
                work();
            }
            finally { Volatile.Write(ref saving, 0); }
        }

        public void Backup() => Alone(CopySave);
        void CopySave()
        {
            if (!Directory.Exists(Saves)) return; // nothing saved yet
            Directory.CreateDirectory(Store);
            // Copy under another name first: a half copy never looks like a finished one.
            var name = FreshName();
            var part = Path.Combine(Store, "part_" + name);
            CopyFolder(Saves, part);
            Directory.Move(part, Path.Combine(Store, name));
        }

        public SaveCopy[] Backups() => !Directory.Exists(Store) ? []
            : new DirectoryInfo(Store).GetDirectories("2*").OrderByDescending(d => d.Name)
                .Select(d => new SaveCopy(d.Name, d.GetFiles("*", SearchOption.AllDirectories).Sum(f => f.Length))).ToArray();

        public void Restore(string name) => Alone(() => BringBack(name));
        void BringBack(string name)
        {
            var source = new DirectoryInfo(Store).GetDirectories().FirstOrDefault(d => d.Name == name) ?? throw new InvalidOperationException("That copy is gone.");
            var fresh = Path.Combine(Root, "_SaveData_restoring_" + DateTime.Now.ToString(Stamp));
            CopyFolder(source.FullName, fresh);
            // The present save moves into the list of copies, then the finished copy takes its place.
            var kept = Path.Combine(Store, FreshName());
            var had = Directory.Exists(Saves);
            if (had) Directory.Move(Saves, kept);
            try { Directory.Move(fresh, Saves); }
            catch { if (had) Directory.Move(kept, Saves); throw; }
        }

        public void OpenFolder(string what)
        {
            var folder = what == "backups" && Directory.Exists(Store) ? Store : what == "game" ? GameFolder : Root;
            Process.Start("explorer.exe", "\"" + folder + "\"")?.Dispose();
        }

        // ---- start ----
        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        struct StartupInfo
        {
            public int size; public string? reserved, desktop, title; public int x, y, w, h, cw, ch, fill, flags; public short show, reserved2;
            public IntPtr reserved3, input, output, error;
        }
        [StructLayout(LayoutKind.Sequential)] struct ProcessInfo { public IntPtr process, thread; public int pid, tid; }
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        static extern bool CreateProcess(string app, StringBuilder line, IntPtr pa, IntPtr ta, bool inherit, uint flags, string env, string folder, ref StartupInfo info, out ProcessInfo made);
        [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);
        [DllImport("kernel32.dll")] static extern uint WaitForSingleObject(IntPtr handle, uint ms);
        [DllImport("kernel32.dll")] static extern bool GetExitCodeProcess(IntPtr handle, out uint code);
        [DllImport("kernel32.dll")] static extern bool SetHandleInformation(SafeFileHandle handle, uint mask, uint flags);

        // The rules of CommandLineToArgvW.
        public static string Quote(string arg)
        {
            if (arg != "" && arg.IndexOfAny(new[] { ' ', '\t', '"' }) < 0) return arg;
            var text = new StringBuilder("\"");
            var slashes = 0;
            foreach (var c in arg)
            {
                if (c == '\\') { slashes++; continue; }
                text.Append('\\', c == '"' ? slashes * 2 + 1 : slashes).Append(c);
                slashes = 0;
            }
            return text.Append('\\', slashes * 2).Append('"').ToString();
        }

        /// Output goes to a file and not a pipe, so the game keeps running when the launcher is closed.
        public void Start(string exe, IList<string> args, IDictionary<string, string> extra, bool above) => Alone(() => Launch(exe, args, extra, above));
        void Launch(string exe, IList<string> args, IDictionary<string, string> extra, bool above)
        {
            if (!Directory.Exists(Saves) && Directory.GetDirectories(Root, "_SaveData_restoring_*").Length > 0)
                throw new InvalidOperationException("Bringing back a save was interrupted. Do it again under Saves, then play.");
            var path = Exes().FirstOrDefault(x => x.Exe.Name == exe).File?.FullName ?? throw new InvalidOperationException("The emulator is not in its folder any more.");

            var vars = new SortedDictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            foreach (System.Collections.DictionaryEntry e in Environment.GetEnvironmentVariables()) vars[(string)e.Key] = (string?)e.Value ?? "";
            foreach (var e in extra) vars[e.Key] = e.Value;
            var block = string.Concat(vars.Select(v => v.Key + "=" + v.Value + "\0")) + "\0";
            var line = new StringBuilder(string.Join(" ", new[] { path }.Concat(args).Select(Quote)));

            using (var log = new FileStream(ErrorFile, FileMode.Create, FileAccess.Write, FileShare.ReadWrite))
            {
                SetHandleInformation(log.SafeFileHandle, 1, 1);
                var handle = log.SafeFileHandle.DangerousGetHandle();
                var start = new StartupInfo { flags = 0x100, output = handle, error = handle };
                start.size = Marshal.SizeOf<StartupInfo>();
                const uint NoWindow = 0x08000000, UnicodeEnv = 0x400, AboveNormal = 0x8000;
                if (!CreateProcess(path, line, IntPtr.Zero, IntPtr.Zero, true, NoWindow | UnicodeEnv | (above ? AboveNormal : 0), block, Root, ref start, out var made))
                    throw new Win32Exception(Marshal.GetLastWin32Error());
                CloseHandle(made.thread);
                Running = true;
                Task.Factory.StartNew(() =>
                {
                    WaitForSingleObject(made.process, uint.MaxValue);
                    GetExitCodeProcess(made.process, out var code);
                    CloseHandle(made.process);
                    Running = false;
                    Exited?.Invoke(code, code == 0 ? "" : Tail());
                }, TaskCreationOptions.LongRunning);
            }
        }

        static string Tail()
        {
            try
            {
                using (var file = new FileStream(ErrorFile, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
                {
                    file.Seek(-Math.Min(file.Length, 1500), SeekOrigin.End);
                    return new StreamReader(file).ReadToEnd().Trim();
                }
            }
            catch (IOException) { return ""; }
        }
    }
}
