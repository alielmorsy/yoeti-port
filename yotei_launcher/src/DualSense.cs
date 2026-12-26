using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace Yotei
{
    /// Buttons, battery, light bar and a test vibration of a DualSense, over its own HID reports (layout as in Linux hid-playstation).
    sealed class DualSense
    {
        readonly object gate = new object();
        SafeFileHandle? device;
        bool wireless;
        int outputSize, sequence;
        byte[]? light;

        public bool Open => device != null;
        public void Close() { lock (gate) { device?.Dispose(); device = null; } }

        string model = "DualSense";
        /// "over" is asked last: the emulator may own the controller by now.
        public void Find(Func<bool> over)
        {
            HidD_GetHidGuid(out var hid);
            var set = SetupDiGetClassDevs(ref hid, null, IntPtr.Zero, 0x12);
            try
            {
                var item = new InterfaceData { size = Marshal.SizeOf<InterfaceData>() };
                for (uint i = 0; SetupDiEnumDeviceInterfaces(set, IntPtr.Zero, ref hid, i, ref item); i++)
                {
                    var detail = new InterfaceDetail { size = 8 };
                    if (!SetupDiGetDeviceInterfaceDetail(set, ref item, ref detail, 1024, out _, IntPtr.Zero)) continue;
                    var path = detail.path.ToLowerInvariant();
                    if (path.IndexOf("054c", StringComparison.Ordinal) < 0) continue;
                    var handle = CreateFile(detail.path, 0xC0000000, 3, IntPtr.Zero, 3, 0x40000000, IntPtr.Zero);
                    if (handle.IsInvalid) { handle.Dispose(); continue; }
                    var id = new Attributes { size = Marshal.SizeOf<Attributes>() };
                    if (HidD_GetAttributes(handle, ref id) && id.vendor == 0x054C && (id.product == 0x0CE6 || id.product == 0x0DF2)
                        && HidD_GetPreparsedData(handle, out var parsed))
                    {
                        HidP_GetCaps(parsed, out var caps);
                        HidD_FreePreparsedData(parsed);
                        if (caps.usagePage == 1 && caps.usage == 5)
                        {
                            // Bluetooth sends short reports until the calibration report was asked for.
                            var calibration = new byte[Math.Max(41, (int)caps.feature)];
                            calibration[0] = 5;
                            wireless = caps.input > 64;
                            if (wireless) HidD_GetFeature(handle, calibration, calibration.Length);
                            outputSize = caps.output;
                            model = id.product == 0x0DF2 ? "DualSense Edge" : "DualSense";
                            lock (gate)
                            {
                                if (over()) { handle.Dispose(); return; }
                                device = handle;
                            }
                            if (light != null) Write(null, light);
                            return;
                        }
                    }
                    handle.Dispose();
                }
            }
            finally { SetupDiDestroyDeviceInfoList(set); }
        }

        static readonly PadButtons[] Dpad =
        [
            PadButtons.DpadUp, PadButtons.DpadUp | PadButtons.DpadRight, PadButtons.DpadRight, PadButtons.DpadRight | PadButtons.DpadDown,
            PadButtons.DpadDown, PadButtons.DpadDown | PadButtons.DpadLeft, PadButtons.DpadLeft, PadButtons.DpadLeft | PadButtons.DpadUp,
        ];
        // Bit by bit, in the order of the report's second and third button byte.
        static readonly PadButtons[] Bits =
        [
            PadButtons.LeftShoulder, PadButtons.RightShoulder, PadButtons.LeftTrigger, PadButtons.RightTrigger, PadButtons.Back, PadButtons.Start, PadButtons.LeftStick, PadButtons.RightStick,
            PadButtons.Guide, PadButtons.Touchpad,
        ];

        /// The present state, or null when the controller does not answer any more.
        public (PadState State, PadInput Input)? Read()
        {
            var report = new byte[wireless ? 78 : 64];
            var open = device;
            if (open == null) return null;
            HidD_FlushQueue(open); // the oldest waiting report could be seconds old
            for (var tries = 0; tries < 5; tries++)
            {
                if (!Transfer(false, report)) return null;
                if (report[0] != (wireless ? 0x31 : 0x01)) continue;
                return Decode(report, wireless, model);
            }
            return null;
        }

        public static (PadState, PadInput) Decode(byte[] report, bool wireless, string model)
        {
            var at = wireless ? 2 : 1;
            int status = report[at + 52], state = status >> 4;
            var face = report[at + 7];
            var down = (face & 15) < 8 ? Dpad[face & 15] : PadButtons.None;
            if ((face & 16) != 0) down |= PadButtons.West;
            if ((face & 32) != 0) down |= PadButtons.South;
            if ((face & 64) != 0) down |= PadButtons.East;
            if ((face & 128) != 0) down |= PadButtons.North;
            var rest = report[at + 8] | report[at + 9] << 8;
            for (var i = 0; i < Bits.Length; i++) if ((rest & 1 << i) != 0) down |= Bits[i];
            double Axis(int i) => Math.Round((report[at + i] - 127.5) / 127.5, 2);
            return (new(model, state == 2 ? 100 : Math.Min((status & 15) * 10 + 5, 100), state == 1, wireless, true, true), new(down, Axis(0), Axis(1), Axis(2), Axis(3), report[at + 4], report[at + 5]));
        }

        public void SetLight(string color)
        {
            light = color.Length == 7 ? new[] { Convert.ToByte(color.Substring(1, 2), 16), Convert.ToByte(color.Substring(3, 2), 16), Convert.ToByte(color.Substring(5, 2), 16) } : null;
            // "Game decides": back to the console's blue until the game speaks.
            Write(null, light ?? [0, 0, 64]);
        }

        /// 0 to 1; goes on until 0 is written.
        public void Shake(double strength) => Write((byte)(strength * 255), null);

        void Write(byte? motor, byte[]? rgb)
        {
            lock (gate)
            {
                if (device == null) return;
                var report = new byte[wireless ? 78 : Math.Max(48, outputSize)];
                var at = wireless ? 3 : 1;
                report[0] = (byte)(wireless ? 0x31 : 0x02);
                if (wireless) { report[1] = (byte)(sequence++ % 16 << 4); report[2] = 0x10; }
                if (motor != null) { report[at] = 3; report[at + 2] = report[at + 3] = motor.Value; }
                if (rgb != null)
                {
                    report[at + 1] = 4;            // light bar colour is valid
                    report[at + 38] = 2;           // light bar setup is valid
                    report[at + 41] = 2;           // end the blue fade of a fresh Bluetooth connection
                    Array.Copy(rgb, 0, report, at + 44, 3);
                }
                if (wireless) BitConverter.GetBytes(Crc(report, 74)).CopyTo(report, 74);
                try { Transfer(true, report); } catch (IOException) { /* unplugged: the loop notices */ }
            }
        }

        public static uint Crc(byte[] data, int count)
        {
            var crc = 0xFFFFFFFFu;
            void Add(byte b) { crc ^= b; for (var i = 0; i < 8; i++) crc = (crc >> 1) ^ (0xEDB88320u & (uint)-(int)(crc & 1)); }
            Add(0xA2);
            for (var i = 0; i < count; i++) Add(data[i]);
            return ~crc;
        }

        // One read or write that gives up after a second, so a sleeping controller cannot hang the launcher.
        bool Transfer(bool write, byte[] data)
        {
            var handle = device;
            if (handle == null) return false;
            using (var done = new ManualResetEvent(false))
            {
                var pin = GCHandle.Alloc(data, GCHandleType.Pinned);
                var state = Marshal.AllocHGlobal(Marshal.SizeOf<NativeOverlapped>());
                try
                {
                    Marshal.StructureToPtr(new NativeOverlapped { EventHandle = done.SafeWaitHandle.DangerousGetHandle() }, state, false);
                    var ok = write ? WriteFile(handle, pin.AddrOfPinnedObject(), data.Length, IntPtr.Zero, state) : ReadFile(handle, pin.AddrOfPinnedObject(), data.Length, IntPtr.Zero, state);
                    if (!ok && Marshal.GetLastWin32Error() != 997) return false;
                    if (!done.WaitOne(1000)) CancelIoEx(handle, state);
                    return GetOverlappedResult(handle, state, out var count, true) && count == data.Length;
                }
                catch (ObjectDisposedException) { return false; }
                finally { Marshal.FreeHGlobal(state); pin.Free(); }
            }
        }

        [StructLayout(LayoutKind.Sequential)] struct InterfaceData { public int size; public Guid cls; public int flags; public IntPtr reserved; }
        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        struct InterfaceDetail { public int size; [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 510)] public string path; }
        [StructLayout(LayoutKind.Sequential)] struct Attributes { public int size; public ushort vendor, product, version; }
        [StructLayout(LayoutKind.Sequential)]
        struct Caps { public ushort usage, usagePage, input, output, feature; [MarshalAs(UnmanagedType.ByValArray, SizeConst = 27)] public ushort[] rest; }
        [DllImport("hid.dll")] static extern void HidD_GetHidGuid(out Guid guid);
        [DllImport("hid.dll")] [return: MarshalAs(UnmanagedType.U1)] static extern bool HidD_GetAttributes(SafeFileHandle h, ref Attributes a);
        [DllImport("hid.dll")] [return: MarshalAs(UnmanagedType.U1)] static extern bool HidD_GetPreparsedData(SafeFileHandle h, out IntPtr data);
        [DllImport("hid.dll")] [return: MarshalAs(UnmanagedType.U1)] static extern bool HidD_FreePreparsedData(IntPtr data);
        [DllImport("hid.dll")] static extern int HidP_GetCaps(IntPtr data, out Caps caps);
        [DllImport("hid.dll")] [return: MarshalAs(UnmanagedType.U1)] static extern bool HidD_GetFeature(SafeFileHandle h, byte[] data, int size);
        [DllImport("hid.dll")] [return: MarshalAs(UnmanagedType.U1)] static extern bool HidD_FlushQueue(SafeFileHandle h);
        [DllImport("setupapi.dll", CharSet = CharSet.Unicode)] static extern IntPtr SetupDiGetClassDevs(ref Guid cls, string? e, IntPtr w, int flags);
        [DllImport("setupapi.dll")] static extern bool SetupDiEnumDeviceInterfaces(IntPtr set, IntPtr info, ref Guid cls, uint index, ref InterfaceData data);
        [DllImport("setupapi.dll", CharSet = CharSet.Unicode)] static extern bool SetupDiGetDeviceInterfaceDetail(IntPtr set, ref InterfaceData data, ref InterfaceDetail detail, int size, out int need, IntPtr info);
        [DllImport("setupapi.dll")] static extern bool SetupDiDestroyDeviceInfoList(IntPtr set);
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)] static extern SafeFileHandle CreateFile(string name, uint access, uint share, IntPtr sec, uint how, uint flags, IntPtr template);
        [DllImport("kernel32.dll", SetLastError = true)] static extern bool ReadFile(SafeFileHandle h, IntPtr data, int size, IntPtr got, IntPtr state);
        [DllImport("kernel32.dll", SetLastError = true)] static extern bool WriteFile(SafeFileHandle h, IntPtr data, int size, IntPtr got, IntPtr state);
        [DllImport("kernel32.dll", SetLastError = true)] static extern bool GetOverlappedResult(SafeFileHandle h, IntPtr state, out int got, bool wait);
        [DllImport("kernel32.dll")] static extern bool CancelIoEx(SafeFileHandle h, IntPtr state);
    }
}
