# Ghost of Yōtei PC Port

> [!IMPORTANT]
> Please note this still very early in development contributing is very very welcomed. If you don't know what to do here, I suggest you to tell your claude probably to find what parts of the draw calls can be optimized (Yes still GPU is the issue after all these edits)
> 
Ghost of Yōtei PC port, written on top of KytyPS5 with custom patches.

> [!IMPORTANT]
> Unofficial fan project, not affiliated with Sony Interactive Entertainment or Sucker Punch Productions. This repository contains no game files. You need your own legally obtained copy of the game (PPSA26344, version 01.512.000).

## Status

Work in progress. Tested on one PC: RTX 3070 Ti 8 GB, Ryzen 7 5700X3D, 32 GB RAM, Quality mode, rendered at 1792x1008, output 2560x1440.

- Calm scenes: about 27 FPS, up to 30
- Heavy scenes (fire, many effects): about 10 FPS
- The first start and new areas pause while shaders are built
- Some shadows and effects can still be wrong

## What is different from KytyPS5

- Shadow maps and stencil buffers that the game clears or writes in unusual ways are handled.
- The renderer's Vulkan commands are recorded and submitted on a thread of their own.
- A helper thread can read shader tables ahead of the GPU thread (`KYTY_READ_AHEAD=1`).
- Shader variants that differ only in their tables share modules, and a shader list with pause-on-compile is available.
- The finest level of large compressed textures is left out to save video memory (`--skip-texture-levels 0` turns this off).
- DLSS can run in place of the game's FSR 3 (`--fsr3-to-dlss`).

## Running it

Build as described in [Building](#building) below. Then, on Windows:

```powershell
$env:KYTY_READ_AHEAD = "1"
.\kyty_emulator.exe --game "<path to your game>" --game-patch game_patches/res1440-render1792x1008-quality.json --no-splash --skip-notice-screen --readback-linear-images --shader-cache --shader-list --pause-on-compile
```

The other patches are described in [game_patches](game_patches/README.md).

For DLSS add `--fsr3-to-dlss` (NVIDIA GPU). NVIDIA's `nvngx_dlss.dll` is not included: get it yourself and put it in a `dlss` folder next to the executable, or name its folder with `--dlss-folder <folder>`.

## Credits and license

[GPL-2.0](LICENSE), like KytyPS5. Based on [KytyPS5](https://github.com/KytyPS5/KytyPS5) and [Kyty](https://github.com/InoriRus/Kyty).

- [Erlou93/KytyPS5-Yotei](https://github.com/Erlou93/KytyPS5-Yotei) (Erlou): the command recorder and the resolution and performance patches.
- [KytyPS5-GTA](https://github.com/simnJS/KytyPS5-GTA) (TheCruZ and contributors): `rangeSet.h`.
- Ideas and findings from AnyKyty (Jan Slegl, Simon), AnyPS5 (TheBlenDed, Simon), Jetsku/KytyPS5 and others. The commit messages and source comments name them in each place.

