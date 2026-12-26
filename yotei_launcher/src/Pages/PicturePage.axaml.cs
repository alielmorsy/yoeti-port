using System.ComponentModel;
using System.Text.RegularExpressions;
using Avalonia.Interactivity;

namespace Yotei;

public partial class PicturePage : Page
{
    public static readonly Choice[] Outputs = Logic.Outputs.Select(o => new Choice(o.Id, o.Name, new Pixels(o.W, o.H).ToString())).ToArray();
    public static readonly Choice[] Scales = Logic.Scales.Select(x => new Choice(x.Id, x.Name)).ToArray();
    public static readonly Choice[] Upscalers = [new("dlss", "DLSS"), new("game", "FSR 3")];
    public static readonly Choice[] Limits = [new(30, "30"), new(60, "60")];
    public static readonly Choice[] Syncs = [new("Mailbox", "Mailbox"), new("Fifo", "Fifo (V-Sync)"), new("Immediate", "Immediate")];
    public static readonly Choice[] Details = Logic.Details.Select(d => new Choice(d.Id, d.Name)).ToArray();
    public static readonly Choice[] Textures = [new(0, "Full"), new(1, "Sharp (standard)"), new(2, "Medium"), new(3, "Soft"), new(4, "Very soft")];

    public PicturePage() => InitializeComponent();
    public override void Shown() { M.PropertyChanged += Follow; Follow(null, null); }
    public override void Left() => M.PropertyChanged -= Follow;

    void Follow(object? sender, PropertyChangedEventArgs? e)
    {
        foreach (var c in Scales) c.Sub = Logic.RenderSize(M.S, (string)c.Value).ToString();
    }

    async void OnGetDlss(object? sender, RoutedEventArgs e) => await M.GetDlss();
    async void OnGetFsr(object? sender, RoutedEventArgs e) => await M.GetFsr();
    async void OnLicence(object? sender, RoutedEventArgs e) { if ((sender as Avalonia.Controls.Control)?.Tag is Kit kit) await M.Browse(kit.Licence); }

    void OnSuggest(object? sender, RoutedEventArgs e)
    {
        var (m, before) = (M, M.S.Copy());
        Logic.Suggest(m.S, m.Info);
        m.Toast("Set from your card and screen. An estimate, not a test.", "Undo", () => { m.Use(before); m.Save(); });
    }
}

public sealed partial class Model
{
    public string PcLine
    {
        get
        {
            var (pc, parts) = (Info.Pc, new List<string>());
            if (pc.Gpu != "") parts.Add(pc.Gpu + (pc.Vram > 0 ? $" with {pc.Vram}\u00a0GB" : ""));
            if (pc.Cpu != "") parts.Add(Regex.Replace(pc.Cpu, @"\s+\d+-Core Processor.*|\s+CPU @.*", "", RegexOptions.IgnoreCase));
            if (pc.Ram > 0) parts.Add($"{pc.Ram}\u00a0GB\u00a0memory");
            parts.Add($"{Info.Screen}\u00a0screen");
            return string.Join(", ", parts);
        }
    }
    public string OutputHelp => "What you see on the screen. " + (Info.Screen == OutputSize ? "The same as your screen." : $"Your screen is {Info.Screen}.");
    public string? ScaleWarn => Logic.IsTested(S) ? null : "Nobody has tested this combination yet.";
    public string? UpscalerWarn => HasDlss ? null : "DLSS is not here yet, so FSR 3 is used.";
    public string UpscalerHelp => HasDlss ? "DLSS needs an NVIDIA RTX card. FSR 3 is the game's own and runs on every card." : "Needs an NVIDIA RTX card. Comes from NVIDIA, under NVIDIA's licence.";
    public string? FrameGenWarn => HasFsr ? null : "Its files from AMD are not here yet.";
    public string FrameGenHelp => HasFsr ? "Puts calculated frames between real ones. Looks smoother, but input reacts half a frame later." : "Puts calculated frames between real ones. Comes from AMD, under AMD's licence.";

    // What really runs is shown. The player's own choice stays saved for the day the files are there.
    public string RealUpscaler { get => HasDlss ? S.Upscaler : "game"; set { if (HasDlss) S.Upscaler = value; } }
    public bool RealFrameGen { get => Generates; set { if (HasFsr) S.FrameGen = value; } }

    // ---- the stage ----
    bool Native => RenderSize == OutputSize;
    public string DrawnHead => Native ? "Every pixel is drawn" : $"{100.0 * RenderSize.W * RenderSize.H / (OutputSize.W * OutputSize.H):0}\u00a0% of the pixels are drawn";
    public string DrawnText => Native ? "The sharpest and the slowest choice." : $"{UpscalerName} works out the rest.";
    public double MadeShare => Generates ? S.FrameGenMax / 100 : 0;
    public string FramesText => Generates ? $"40 real frames can become up to {Math.Floor(40 + 0.4 * S.FrameGenMax)} on the screen." : "Only real frames.";
    public string FramesNote => Generates ? "White frames are real, striped ones are generated." : HasFsr ? "Turn on frame generation for smoother motion." : "Generated ones need the FidelityFX files.";
}
