using System.Runtime.InteropServices;

namespace Yotei;

/// Battery null: this controller does not report it.
public sealed record PadState(string Name, int? Battery, bool Charging, bool Wireless, bool HasLight, bool CanShake);
/// Sticks go from -1 to 1, down and right are positive.
public sealed record PadInput(PadButtons Down, double LeftX, double LeftY, double RightX, double RightY, byte L2 = 0, byte R2 = 0)
{
    public static readonly PadInput Nothing = new(PadButtons.None, 0, 0, 0, 0);
}

/// Finds the player's controller: a DualSense by its own protocol, Xbox style ones through XInput, any other one only as "there is one". The events come from its own thread.
public sealed class Pads : IDisposable
{
    public event Action<PadState?>? Changed;
    public event Action<PadInput>? Input;

    internal event Action<PadButtons, PadButtons>? ButtonsChanged;
    readonly object lifecycle = new();
    readonly DualSense sony = new();
    readonly AutoResetEvent wake = new(false);
    Thread? thread;
    CancellationTokenSource? end;
    volatile bool live, navigating;
    bool disposed;
    uint slot = None;
    string? pendingLight;
    int pendingRumble = -1;
    int stream;
    const uint None = uint.MaxValue;

    // Request a fresh first sample when the page, focus or controller changes.
    public bool Live { get => live; set { live = value; ResetStream(); } }
    internal bool Navigating { get => navigating; set { navigating = value; ResetStream(); } }
    void ResetStream() { Interlocked.Increment(ref stream); wake.Set(); }

    public void Start()
    {
        lock (lifecycle)
        {
            if (disposed || thread is { IsAlive: true }) return;
            end?.Dispose();
            end = new();
            var over = end.Token;
            thread = new Thread(() => Loop(over)) { IsBackground = true };
            thread.Start();
        }
    }

    /// Release the controller before starting the game. Only the worker touches device handles.
    public void Stop()
    {
        lock (lifecycle)
        {
            if (thread == null) return;
            end!.Cancel();
            wake.Set();
            if (!thread.Join(2500)) return;
            thread = null;
            end.Dispose();
            end = null;
        }
    }
    public void Dispose()
    {
        lock (lifecycle)
        {
            if (disposed) return;
            disposed = true;
            Stop();
            if (thread == null) wake.Dispose();
        }
    }

    void Loop(CancellationToken over)
    {
        var until = 0L;
        PadState? state = null;
        PadInput? input = null;
        var lastStream = -1;
        PadButtons? prior = null;
        var first = true;
        var look = 0L;
        try
        {
            while (!over.IsCancellationRequested)
            {
                var currentStream = Volatile.Read(ref stream);
                (PadState State, PadInput Input)? now = null;
                try
                {
                    var search = Environment.TickCount64 >= look;
                    if (search) look = Environment.TickCount64 + 3000;
                    if (!sony.Open && search) sony.Find(() => over.IsCancellationRequested);
                    if (sony.Open && (now = sony.Read()) == null) sony.Close();
                    if (now == null) now = Xbox(search) ?? Other(search);
                }
                catch (Exception e) when (e is IOException or ObjectDisposedException) { sony.Close(); }
                if (over.IsCancellationRequested) break;
                if (first || now?.State != state)
                {
                    if (state?.Name != now?.State.Name) { input = null; prior = null; }
                    Changed?.Invoke(state = now?.State);
                }
                first = false;
                if (currentStream != lastStream) { input = null; lastStream = currentStream; }
                var next = now?.Input ?? PadInput.Nothing;
                if (currentStream == Volatile.Read(ref stream))
                {
                    if (navigating && prior is { } before && before != next.Down) ButtonsChanged?.Invoke(before, next.Down);
                    prior = navigating ? next.Down : null;
                    if (live && next != input) Input?.Invoke(next);
                    input = next;
                }

                // Collapse bursts from the hue slider. A second test extends the current pulse.
                if (Interlocked.Exchange(ref pendingLight, null) is { } colour) sony.SetLight(colour);
                var power = Interlocked.Exchange(ref pendingRumble, -1);
                if (power >= 0)
                {
                    Shake(power / 100.0);
                    until = power > 0 ? Environment.TickCount64 + 500 : 0;
                }
                if (until > 0 && Environment.TickCount64 >= until) { Shake(0); until = 0; }
                var delay = state == null ? 100 : live ? 12 : navigating ? 24 : 3000;
                if (until > 0) delay = Math.Min(delay, (int)Math.Max(0, until - Environment.TickCount64));
                wake.WaitOne(delay);
            }
        }
        finally
        {
            if (until > 0) Shake(0);
            pendingRumble = -1;
            sony.Close();
            slot = None;
        }
    }

    public void SetLight(string color)
    {
        lock (lifecycle)
        {
            if (disposed) return;
            Interlocked.Exchange(ref pendingLight, color);
            wake.Set();
        }
    }

    public void Rumble(double power)
    {
        lock (lifecycle)
        {
            if (disposed || thread == null || end!.IsCancellationRequested) return;
            Interlocked.Exchange(ref pendingRumble, (int)Math.Clamp(power, 0, 100));
            wake.Set();
        }
    }

    void Shake(double strength)
    {
        if (sony.Open) { sony.Shake(strength); return; }
        var motors = new Motors { low = (ushort)(strength * 65535), high = (ushort)(strength * 65535) };
        if (slot != None) XInputSetState(slot, ref motors);
    }

    // ---- Xbox style ----
    static readonly PadButtons[] XBits =
    [
        PadButtons.DpadUp, PadButtons.DpadDown, PadButtons.DpadLeft, PadButtons.DpadRight, PadButtons.Start, PadButtons.Back, PadButtons.LeftStick, PadButtons.RightStick,
        PadButtons.LeftShoulder, PadButtons.RightShoulder, PadButtons.None, PadButtons.None, PadButtons.South, PadButtons.East, PadButtons.West, PadButtons.North,
    ];

    (PadState, PadInput)? Xbox(bool search)
    {
        // Asking an empty slot is slow, so only look for a new one now and then.
        for (uint i = slot != None ? slot : 0; i < 4 && (slot != None || search); i++)
        {
            if (XInputGetState(i, out var x) != 0) { slot = None; continue; }
            slot = i;
            var down = PadButtons.None;
            for (var b = 0; b < 16; b++) if ((x.buttons & 1 << b) != 0) down |= XBits[b];
            if (x.left > 100) down |= PadButtons.LeftTrigger;
            if (x.right > 100) down |= PadButtons.RightTrigger;
            static double Axis(int v) => Math.Round(v / 32768.0, 2);
            return (new("Xbox controller", null, false, false, false, true), new(down, Axis(x.lx), -Axis(x.ly), Axis(x.rx), -Axis(x.ry), x.left, x.right));
        }
        return null;
    }

    // ---- anything else ----
    // Some keyboards and wheels also report as a game controller, so it only counts once a button was pressed. Its buttons have no known order.
    int other = -1, filled; // filled: one bit for each place that had something at the last search. Asking an empty one takes 8 ms.
    (PadState, PadInput)? Other(bool search)
    {
        for (var i = 0; i < 4; i++)
        {
            if (!search && (filled & 1 << i) == 0) continue;
            var joy = new Joy { size = Marshal.SizeOf<Joy>(), flags = 0x80 };
            if (joyGetPosEx(i, ref joy) != 0) { filled &= ~(1 << i); if (other == i) other = -1; continue; }
            filled |= 1 << i;
            if (other != i && joy.buttons == 0) continue;
            other = i;
            return (new("Controller", null, false, false, false, false), PadInput.Nothing);
        }
        return null;
    }

    [StructLayout(LayoutKind.Sequential)] struct XState { public uint packet; public ushort buttons; public byte left, right; public short lx, ly, rx, ry; }
    [StructLayout(LayoutKind.Sequential)] struct Motors { public ushort low, high; }
    [StructLayout(LayoutKind.Sequential)] struct Joy { public int size, flags, x, y, z, r, u, v, buttons, number, pov, a, b; }
    [DllImport("xinput1_4.dll")] static extern uint XInputGetState(uint slot, out XState state);
    [DllImport("xinput1_4.dll")] static extern uint XInputSetState(uint slot, ref Motors motors);
    [DllImport("winmm.dll")] static extern int joyGetPosEx(int id, ref Joy info);
}
