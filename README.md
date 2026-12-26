# Ghost of Yōtei PC Port

> [!IMPORTANT]
> Please note this still very early in development contributing is very very welcomed. If you don't know what to do here, I suggest you to tell your claude probably to find How to optimize output shaders
> 
Ghost of Yōtei PC port, written on top of KytyPS5 with custom patches.

> [!IMPORTANT]
> Unofficial fan project, not affiliated with Sony Interactive Entertainment or Sucker Punch Productions. This repository contains no game files. You need your own legally obtained copy of the game (PPSA26344, version 01.512.000).

## Status

Work in progress, but playable. Tested on one PC: RTX 3070 Ti 8 GB, Ryzen 7 5700X3D, 32 GB RAM, Quality mode, rendered at 1792x1008, output 2560x1440, with ray tracing and DLSS.

- Calm scenes: about 28 to 40 FPS
- Busy scenes and fights: about 17 to 24 FPS
- The first start and new areas stop or hitch while new shaders are built. They are kept, so it gets better the more you play.
- Visuals are soo clear at the moment

These are real frames, without generated ones, from our own play sessions. Your numbers will differ.

## Features

**Picture**
- DLSS in place of the game's FSR 3 (`--fsr3-to-dlss`)
- Ray tracing on the GPU's own hardware (`--native-rt`)
- Frame generation with AMD FidelityFX (`--frame-generation`)
- Patches for the resolution and the 30 FPS cap of the Quality mode, see [game_patches](game_patches/README.md)
- Shadow maps and stencil buffers that the game clears or writes in unusual ways are handled

**Shaders**
- Shaders, pipelines and the driver's cache are kept between starts (`--shader-cache`)
- A list of every shader met, which rebuilds missing ones before the game starts (`--shader-list`)
- An automatic pause that holds the game only for large shaders (`--auto-pause-on-compile`)

**Speed**
- Vulkan commands are recorded and submitted on a thread of their own, and other threads prepare draws and dispatches ahead
- Compute work such as cloth can run on a separate queue of the card (`KYTY_ASYNC_COMPUTE=1`)
- The card reads many values itself that the CPU used to wait for
- The game's copies, command packets and bone matrices are written without an exception for each protected page
- The finest level of large compressed textures is left out to save video memory (`--skip-texture-levels 0` turns this off)

**Stability**
- Broken texture descriptions are shown as empty textures instead of ending the game
- A controller can be switched on before or after the start

## Running it

1. Download the zip from the [releases](https://github.com/alielmorsy/yotei-port/releases) and unpack it into a folder of its own.
2. Start `YoteiLauncher.exe`. Put your game into the empty `game` folder beside it, or choose the folder where you have it.
3. With an NVIDIA RTX card, get DLSS with the button on the launcher's Versions page. It comes from NVIDIA and is not part of the zip.
4. Press Play.

Everything stays in that one folder:

| Name | What it is |
|---|---|
| `YoteiLauncher.exe` | The launcher. It also finds new versions and can install older ones. |
| `kyty_emulator.exe` | The emulator. It can be started without the launcher and uses the same settings. |
| `config.json` | All settings, see [docs/config.md](docs/config.md) |
| `game` | Your game |
| `game_patches` | Extra patches, see [game_patches](game_patches/README.md) |
| `fsr`, `dlss` | AMD's and NVIDIA's libraries |
| `versions` | Other versions of the emulator |
| `_SaveData`, `_PipelineCache` | Your saves; compiled shaders and the list of shaders. All versions share them. |

### Without the launcher

`kyty_emulator.exe` reads `config.json` in the folder it is started in. Environment variables win over that file, and options on the command line win over both. For example:

```powershell
.\kyty_emulator.exe --game "<path to your game>" --no-fullscreen
```

### Options

| Option | What it does |
|---|---|
| `--config <file>` | Another settings file than `config.json` |
| `--game <folder>` | The game's folder |
| `--game-patch <file>` | One of the files in [game_patches](game_patches/README.md) |
| `--fsr3-to-dlss` | Runs DLSS in place of the game's FSR 3 |
| `--dlss-preset <A-O>` | DLSS preset, the model's own by default |
| `--native-rt` | Uses the GPU's ray tracing hardware |
| `--frame-generation` | Shows generated frames between real ones. Delays the picture by half a frame. |
| `--frame-generation-max <1-100>` | At most this many generated frames per 100 real ones, 20 by default |
| `--shader-cache` | Keeps compiled shaders and pipelines |
| `--shader-list` | Remembers shaders and rebuilds missing ones at the start |
| `--auto-pause-on-compile` | Holds the game for large shaders only. Small ones can cause a hitch, or an object that shows up late. |
| `--pause-on-compile` | Holds the game for every shader, so nothing is missed |
| `--skip-texture-levels <0-4>` | How many of the finest levels of large textures are left out, 1 by default. 0 is the sharpest and needs the most video memory. |
| `--readback-linear-images` | Lets the CPU see images the card wrote. Recommended for this game. |
| `--no-splash`, `--skip-notice-screen` | Skip the splash screen and the logos at the start |
| `--fullscreen`, `--hdr` | Borderless full screen, HDR10 output |
| `--perf-overlay` | Shows FPS and transfers |
| `--printf-direction <Silent, Console or File>` | The game's own log, off by default. It gets large. |

`--help` lists all of them. Every on/off option has an opposite, such as `--no-fullscreen`.

Keys: `F2` shows or hides the overlay, `Shift+F2` its details. `F7` lets the mouse move the camera, `F8` changes which player the keyboard controls.

### Environment variables

Most speed-ups are on by default. These are worth knowing:

| Variable | Default | What it does |
|---|---|---|
| `KYTY_READ_AHEAD=1` | off | A helper thread reads shader tables ahead. Recommended. |
| `KYTY_ASYNC_COMPUTE=1` | off | Cloth and similar work on a separate compute queue. Recommended. |
| `KYTY_AUTO_PAUSE_WAIT_WORDS` | 20000 | From which size on a shader pauses the game. Higher means fewer pauses and more hitches; we use 90000. |
| `KYTY_AUTO_PAUSE_DRAW_WORDS` | 60000 | The same for draws that can be left out until their shader is ready; we use 90000. |
| `KYTY_AUTO_PAUSE_SUM_WORDS` | 30000 per build thread | The same for all shaders that are waited for at once; we use 270000. |
| `KYTY_PERF_LOG=0` | on | Turns off the statistics that are written to stderr every two seconds |
| `KYTY_FAST_WRITES=0` | on | Goes back to exceptions for the game's copies. Try it if objects flicker. |
| `KYTY_FULL_ROWS=0` | on | Lets the CPU read which table rows the tile shaders use. Try it if light is wrong. |
| `KYTY_IMAGE_FILLS=1` | off | Clears images directly instead of loading them. Gives right motion vectors, but the game's UI flickers together with frame generation. |

### Known problems

- With frame generation, the game's UI is part of the generated picture.
- 8 GB of video memory is only just enough. Textures can be reloaded when the scene changes.
- The first minutes after a start are slower.

## Building

Windows, 64 bit. You need:

- Visual Studio 2022 or its Build Tools with **Desktop development with C++**
- LLVM with `clang-cl` (`cl.exe` is not supported), CMake and Ninja
- `glslang` in the `PATH`, for example with `vcpkg install "glslang[tools,opt]:x64-windows"`

In an **x64 Native Tools Command Prompt for VS 2022**:

```bat
git clone --recursive https://github.com/alielmorsy/yotei-port.git
cd yotei-port
cmake -S . -B _Build/windows -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl -DKYTY_BUILD_LAUNCHER=OFF -DKYTY_ENABLE_LTO=ON
cmake --build _Build/windows --parallel --target kyty_emulator
cmake --install _Build/windows --prefix _Build/package
```

The emulator is in `_Build/package`.

The launcher is a C# program in `yotei_launcher` with targets of its own. It needs the .NET SDK 8 or newer:

```bat
cmake --build _Build/windows --target yotei_launcher
cmake --build _Build/windows --target run_yotei_launcher
```

The first builds it next to `kyty_emulator.exe`, the second builds both and starts it. In Git Bash, `tools/package.sh _Build/windows <new folder>` makes the complete folder and the zip.

## Credits and license

[GPL-2.0](LICENSE), like KytyPS5. Based on [KytyPS5](https://github.com/KytyPS5/KytyPS5) and [Kyty](https://github.com/InoriRus/Kyty).

- [Erlou93/KytyPS5-Yotei](https://github.com/Erlou93/KytyPS5-Yotei) (Erlou): the command recorder and the resolution and performance patches.
- [KytyPS5-GTA](https://github.com/simnJS/KytyPS5-GTA) (TheCruZ and contributors): `rangeSet.h`.
- Ideas and findings from AnyKyty (Jan Slegl, Simon), AnyPS5 (TheBlenDed, Simon), Jetsku/KytyPS5 and others. The commit messages and source comments name them in each place.
