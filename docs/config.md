# config.json

One file holds the settings of the emulator and the launcher. The emulator reads `config.json` in its working directory, or the file given with `--config <file>`. With a game set there, or a game in the folder `game`, it starts without any option.

Later sources win:

1. built-in defaults
2. `config.json`
3. environment variables named `KYTY_...`
4. the command line

An option without a value can also be turned off on the command line: `--no-fullscreen`, `--no-shader-cache`. `--splash` and `--trophy-notifications` undo `--no-splash` and `--no-trophy-notifications`. `kyty_emulator --help` lists all options.

## Rules

- Every setting is optional. `""` means "not set".
- Relative paths count from the folder of `config.json`.
- In paths, write `/` or `\\`, not a single `\`.
- Unknown settings give one warning and are left out.
- A wrong value stops the start with exit code 1 and names the setting.

## Example with every setting

These are the launcher's settings, not the built-in defaults.

```json
{
  "version": 1,
  "game": { "folder": "game", "patch": "game_patch.json", "addContentFolder": "", "language": 1, "skipIntro": true, "userName": "Kyty" },
  "display": { "width": 2560, "height": 1440, "fullscreen": true, "hideCursor": true, "hdr": false, "stretch": false, "presentMode": "Mailbox", "gpu": -1, "vblankFrequency": 60, "overlay": true },
  "upscaling": {
    "dlss": { "enabled": true, "folder": "", "preset": "" },
    "fsr": { "folder": "" },
    "frameGeneration": { "enabled": true, "maxPercent": 20 }
  },
  "graphics": { "rayTracing": true, "skipTextureLevels": 1, "readbackLinearImages": true, "asyncCompute": false, "tessellation": false, "occlusionQueries": false, "relaxedShaderFloat": false },
  "shaders": {
    "cache": true, "list": true, "threads": 8, "readAhead": true,
    "pauseOnCompile": { "mode": "auto", "auto": { "waitWords": 90000, "drawWords": 90000, "sumWords": 270000, "leaveOutDraws": true, "skipNonPausing": true } }
  },
  "audio": { "output": "TV", "3d": false, "microphone": "" },
  "controller": { "lightColor": "", "vibration": 100, "speakerVolume": 50, "keyboardPlayer": 0, "keymap": { "Square": "Mouse:Left", "Pad:Square": "West", "MouseLook": "On" } },
  "trophies": { "notifications": true, "seconds": 6 },
  "cpu": { "amd": false },
  "log": { "output": "Silent", "file": "_kyty.txt", "performance": false },
  "arguments": [],
  "environment": {},
  "launcher": {}
}
```

## Notes

| Setting | Meaning |
| --- | --- |
| `game.folder` | Game folder, ELF or ZArchive. Not set: the folder `game`, if it holds `eboot.bin`. |
| `game.patch` | Patch file. It must exist. |
| `game.skipIntro` | Skips the emulator's splash screen and the game's logos and notices. |
| `display.presentMode` | `Fifo`, `Mailbox` or `Immediate`. |
| `display.gpu` | Number of the graphics card, `-1` for automatic. |
| `upscaling.dlss` | Runs DLSS in place of the game's FSR3. `preset`: a letter from `A` to `O`. |
| `upscaling.dlss.folder` | Folder with `nvngx_dlss.dll`. Not set: `dlss`, then the folder of `config.json`, then `dlss` next to the program. |
| `upscaling.fsr.folder` | Folder with `amd_fidelityfx_loader_vk.dll`. Not set: `fsr`, then the folder of `config.json`, then `fsr` next to the program. |
| `shaders.threads` | Threads that build shaders. `0`: one less than the processor has. |
| `shaders.pauseOnCompile.mode` | `auto` holds the game only for large shaders, `always` for all, `never` for none. |
| `shaders.pauseOnCompile.auto` | Sizes in SPIR-V words above which `auto` holds the game: for a shader the game waits for (`waitWords`), for a draw (`drawWords`), and for everything being built (`sumWords`). `leaveOutDraws` leaves small draws out until their shader is there. `skipNonPausing` does so for more of the draws, those whose shader is too small to pause for (up to `waitWords`). |
| `audio.output` | `TV`, `AVReceiver`, `SoundBar` or `Headphones`. |
| `controller.lightColor` | `#RRGGBB`. Not set: the game chooses. |
| `controller.keymap` | Same names as `--keymap`. |
| `log.output` | `Silent`, `Console` or `File`. |
| `log.performance` | Prints performance statistics. |
| `arguments` | Any other command line option, one list entry per word: `["--gpu-assisted-validation"]`. |
| `environment` | Any other `KYTY_` variable: `{ "KYTY_GPU_PROFILE": "1" }`. |
| `launcher` | Only for the launcher; the emulator skips it. |

If DLSS or frame generation is on but its DLL is missing, the emulator prints a warning and runs without it.
