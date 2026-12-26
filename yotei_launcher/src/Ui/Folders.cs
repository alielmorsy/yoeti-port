using Avalonia;
using Avalonia.Controls;
using Avalonia.Platform.Storage;

namespace Yotei;

/// Asks for one of the three folders by letting the player point at the file that must be in it.
static class Folders
{
    /// key: gameDir, dlssDir or fsrDir
    public static async Task Choose(Visual from, Model m, string key)
    {
        var (title, name, pattern, missing) = key switch
        {
            "gameDir" => ("Choose eboot.bin in the folder of your game", "Game", "eboot.bin", "No eboot.bin of Ghost of Yōtei in that folder."),
            "dlssDir" => ("Choose nvngx_dlss.dll", "DLSS", "nvngx_dlss.dll", "No nvngx_dlss.dll in that folder."),
            _ => ("Choose amd_fidelityfx_loader_vk.dll", "FidelityFX", "amd_fidelityfx_loader_vk.dll", "No FidelityFX files in that folder."),
        };
        var start = key switch { "gameDir" => m.Info.GameDir, "dlssDir" => m.Info.DlssDir, _ => m.Info.FsrDir };
        var storage = TopLevel.GetTopLevel(from)!.StorageProvider;
        var files = await storage.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = title, FileTypeFilter = [new FilePickerFileType(name) { Patterns = [pattern] }],
            SuggestedStartLocation = start == "" ? null : await storage.TryGetFolderFromPathAsync(start),
        });
        if (files.Count == 0 || Path.GetDirectoryName(files[0].TryGetLocalPath()) is not { } folder) return;
        folder = Emulator.Short(folder);
        switch (key) { case "gameDir": m.S.GameDir = folder; break; case "dlssDir": m.S.DlssDir = folder; break; default: m.S.FsrDir = folder; break; }
        await m.Look();
        if (!(key switch { "gameDir" => m.Info.GameOk, "dlssDir" => m.HasDlss, _ => m.HasFsr })) m.Toast(missing);
    }
}
