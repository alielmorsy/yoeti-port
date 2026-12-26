# Yōtei Launcher

Starts your own copy of Ghost of Yōtei (PPSA26344, version 1.512) in the KytyPS5 emulator. No typing.

- **Play** shows the picture settings and input device. Click an underlined value to change it. The launcher backs up your save before each start unless you turn that off.
- **Picture**: a suggestion for your PC, output resolution, render size, DLSS or FSR 3, frame generation (on/off and how many), ray tracing, detail, HDR, full screen.
- **Controls**: the controller with every button's job around it. Click one and press the key, mouse button or controller button you want. Ready layouts, mouse camera, light bar colour, vibration, speaker, battery, button test.
- **Trophies**: the game's list with what you have unlocked. Hidden ones stay hidden until you click them.
- **Saves**: copies, and bringing one back. Nothing is ever deleted.
- **Versions**: new versions of launcher and emulator, older ones to play with, DLSS, FSR and game patches.
- **System**: folders, emulator version, loading with the values of the automatic pause, language, extra game patches, and the config.json that Play uses.

## Controller shortcuts

With the launcher active, hold **Options** on a DualSense or **Menu** on an Xbox controller to see the shortcuts. Keep holding it and tap another button.

| Button | Action |
| --- | --- |
| D-pad left or right | Previous or next tab |
| D-pad up or down | Scroll the page |
| Circle or B | Return to Play |
| Cross or A | Start the game from the Play tab |

These shortcuts use physical buttons and pause while you assign a binding. In Controls, press buttons to see their assignments, move a stick to see its direction, or squeeze a trigger to see its travel above the shoulder. Click a binding to change it. Esc or switching to another window cancels capture. The slight dead zone in the stick preview has no effect on gameplay.

## First start
Launcher and emulator share one folder. The launcher makes the folder `game` in it: put your game there, so that `eboot.bin` is in `game` or in one folder inside. A game that lies elsewhere can be chosen. Windows 10 or 11, nothing else to install.

## The folder
| | |
| --- | --- |
| `config.json` | Every setting, for launcher and emulator. An edit by hand counts, also while the launcher is open; settings the launcher does not know stay. The part `launcher` is only for the launcher, the rest is described in `docs/config.md` of the emulator. |
| `game/` | Your game. |
| `game_patches/` | Extra game patches. System switches them on. Those for resolution, frame limit or world detail are not listed: Picture sets that. Two that change the same place cannot be on together. |
| `game_patch.json` | Written by the launcher together with config.json: size, frame limit, world detail and the extra patches. |
| `dlss/`, `fsr/` | Found by themselves, also right in the folder. A folder you choose wins, "Automatic" goes back. |
| `versions/<version>/` | Other emulator versions. All use the same saves, shader list and pipeline cache. |
| `_SaveData/`, `_SaveBackups/` | Your save and its copies. |

An emulator without a version number in its file is too old for config.json. It still gets the same settings, as a long command line.

Settings of a launcher that did not live in the emulator's folder (`%LOCALAPPDATA%\YoteiLauncher\settings.json`) are taken over once, when there is no config.json. That file stays as it is. Saves are not moved.

## Good to know
- 2560 × 1440 has been played for hours. The other output sizes use the same patch addresses but are marked "not tested".
- Mouse camera: F7 turns it on in the game. An emulator that knows `MouseLook=On` starts with it on.
- The emulator reserves F1, F2, F7, F8 and F11.
- Battery, light and button test work with a DualSense; buttons and vibration also with Xbox style controllers. Others play fine, but are only shown as "Controller" after you press a button on the Controls page.

## Build and test
C# with Avalonia 11.3, .NET SDK 8 or newer. The native build also needs the C++ tools of Visual Studio.

With the emulator's CMake: the target `yotei_launcher` puts the launcher next to `kyty_emulator.exe`, `run_yotei_launcher` builds both and starts it. By hand:

    dotnet publish src/YoteiLauncher.csproj -c Release      native program
    dotnet run --project tests/ui -- logic                  rules, settings, controller reports
    dotnet run --project tests/ui -- controls               binding, preview and shortcut checks
    dotnet run --project tests/ui -- motion <folder>        capture the highlight with motion on and off
    dotnet run --project tests/ui -- clicks                 clicks and keys through all pages, no window
    dotnet run --project tests/ui -- updates                new versions and downloads
    dotnet run --project tests/ui -- shots <folder> play picture controls+pad play@1040x680

The launcher takes its version from the top `CMakeLists.txt`. `tests/build.sh` and `tests/publish.sh` build with the output outside this folder. `tests/real/run.py` starts the finished program with two stand-in emulators, with and without a version, and measures memory. `YOTEI_LAUNCHER_DATA` sets another folder than the program's own, for tests.

The size and detail patch values come from github.com/Erlou93/KytyPS5-Yotei (GPL-2.0, author Erlou). Fonts: Dela Gothic One and Zen Kaku Gothic New (SIL Open Font License), reduced to Latin letters.
