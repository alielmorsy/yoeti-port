using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Yotei
{
    /// Grade: P, G, S or B. At: when it was unlocked, 0 if not known.
    public sealed record Trophy(string Id, string Grade, bool Hidden, string Name, string Detail, bool Unlocked, DateTime? At);

    /// The game's trophy list (sce_sys/trophy2/trophy00.ucp) joined with what the emulator has unlocked. Read only.
    public sealed class Trophies
    {
        const long UnixEpochTick = 62135596800000000L; // microseconds, as the emulator writes them
        static readonly Dictionary<int, string> Locales = new Dictionary<int, string>
        {
            [0] = "ja-JP", [1] = "en-US", [2] = "fr-FR", [3] = "es-ES", [4] = "de-DE", [5] = "it-IT", [6] = "nl-NL", [7] = "pt-PT", [8] = "ru-RU",
            [9] = "ko-KR", [10] = "zh-Hant", [11] = "zh-Hans", [16] = "pl-PL", [17] = "pt-BR", [18] = "en-GB", [19] = "tr-TR", [20] = "es-419", [21] = "ar-AE",
        };
        volatile Dictionary<string, KeyValuePair<long, int>> files = new Dictionary<string, KeyValuePair<long, int>>();
        volatile string package = "";

        static ulong Big(byte[] data, int at, int size)
        {
            ulong value = 0;
            for (var i = 0; i < size; i++) value = value << 8 | data[at + i];
            return value;
        }

        static byte[] Read(Stream file, long at, int size)
        {
            var data = new byte[size];
            file.Position = at;
            for (int got = 0, n; got < size; got += n) if ((n = file.Read(data, got, size - got)) <= 0) throw new InvalidDataException("The trophy file is cut short.");
            return data;
        }

        void Open(string path)
        {
            if (package == path) return;
            using (var file = File.OpenRead(path))
            {
                var head = Read(file, 0, 0x40);
                var count = (int)Big(head, 0x10, 4);
                if (Big(head, 0, 4) != 0xB228C60A || count < 0 || count > 4096) throw new InvalidDataException("The trophy file has an unknown format.");
                var list = Read(file, (long)Big(head, 0x14, 4) + 0x20, count * 0x40);
                var found = new Dictionary<string, KeyValuePair<long, int>>();
                for (var i = 0; i < count; i++)
                {
                    ulong at = Big(list, i * 0x40 + 0x20, 8), size = Big(list, i * 0x40 + 0x28, 8);
                    if (at > (ulong)file.Length || size > (ulong)file.Length - at || size > 1 << 26) throw new InvalidDataException("The trophy file is damaged.");
                    found[Encoding.ASCII.GetString(list, i * 0x40, 0x20).Split('\0')[0]] = new KeyValuePair<long, int>((long)at, (int)size);
                }
                files = found;
                package = path;
            }
        }

        // Never in the emulator's way: it replaces this file when a trophy is unlocked.
        static string ReadShared(string path)
        {
            using (var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
            using (var text = new StreamReader(file)) return text.ReadToEnd();
        }

        byte[]? Entry(string name)
        {
            if (!files.TryGetValue(name, out var place)) return null;
            using (var file = File.OpenRead(package)) return Read(file, place.Key, place.Value);
        }

        /// The picture of a trophy, as a PNG file.
        public byte[]? Icon(string id) => id.Length == 4 && id.All(char.IsDigit) ? Entry("trop" + id + ".png") : null;

        static JsonNode? Parse(byte[]? data) => data == null ? null : JsonNode.Parse(Encoding.UTF8.GetString(data).TrimStart('\uFEFF'));
        static string Str(JsonNode? from, string key) => from?[key]?.ToString() ?? "";

        public Trophy[] Load(string gameDir, string emulatorDir, int language)
        {
            var path = Path.Combine(gameDir, "sce_sys", "trophy2", "trophy00.ucp");
            if (gameDir == "" || !File.Exists(path)) return [];
            Open(path);
            var conf = Parse(Entry("tropconf.json")) ?? throw new InvalidDataException("The trophy file has no list.");
            Locales.TryGetValue(language, out var locale);
            var meta = Parse(Entry("tropmeta_" + locale + ".json")) ?? Parse(Entry("tropmeta_" + Str(conf, "defaultLanguage") + ".json"));
            var texts = (meta?["metadata"]?["trophyMetadata"] as JsonArray ?? []).ToDictionary(x => Str(x, "id"));

            var done = new Dictionary<int, DateTime?>();
            var folder = Path.Combine(emulatorDir, "_Trophies", Logic.TitleId);
            var saved = emulatorDir == "" || !Directory.Exists(folder) ? null : new DirectoryInfo(folder).GetFiles("trophies_*_0.json").OrderByDescending(f => f.LastWriteTimeUtc).FirstOrDefault();
            if (saved != null)
            {
                var unlocks = JsonNode.Parse(ReadShared(saved.FullName));
                foreach (var id in unlocks?["unlockedTrophies"] as JsonArray ?? [])
                    done[int.Parse(id!.ToString())] = long.TryParse(Str(unlocks!["unlockedAt"], id.ToString()), out var tick) ? DateTimeOffset.FromUnixTimeMilliseconds((tick - UnixEpochTick) / 1000).LocalDateTime : null;
            }
            return (conf["trophies"] as JsonArray ?? []).Select(x =>
            {
                var id = Str(x, "id");
                var text = texts.GetValueOrDefault(id);
                return new Trophy(id, Str(x, "grade"), x?["hidden"]?.GetValueKind() == JsonValueKind.True, Str(text, "name"), Str(text, "detail"), done.TryGetValue(int.Parse(id), out var when), when);
            }).ToArray();
        }
    }
}
