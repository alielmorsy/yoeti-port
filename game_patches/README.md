# Game patches for Ghost of Yōtei (PPSA26344, version 01.512.000)

Pass one with `--game-patch <file>`. Only one file at a time. Leave the option out to undo it.

"Output 2560x1440" below means the game's output is 2560x1440 instead of 4K.

| File | What it does |
|---|---|
| `res1440-render1792x1008-quality.json` | Renders at 1792x1008, output 2560x1440. |
| `res1440-render1664x936-quality.json` | Renders at 1664x936, output 2560x1440. |
| `res1440.json` | Renders at 2560x1440, output 2560x1440. |
| `res1440-render-only.json` | Renders at 2560x1440; output is not changed. |
| `res1080-render-only.json` | Renders at 1920x1080; output is not changed. |
| `q60-res1440-render1792x1008.json` | Like `res1440-render1792x1008-quality.json`, and removes the 30 FPS cap of the Quality mode (up to 60). |
| `q60-res1440-render2560x1440.json` | Like `res1440.json`, and removes the 30 FPS cap of the Quality mode (up to 60). |
| `q60-res1440.json` | The same content as `q60-res1440-render2560x1440.json`. |
| `res1440-lod04.json` | Renders at 2560x1440, LOD scale 0.4; output is not changed. |
| `res1440-level4.json` | Renders at 2560x1440, LOD scale 0.7, 3 sun shadow views instead of 4; output is not changed. |
| `res1440-strong.json` | Renders at 2560x1440, LOD scale 0.2, 2 sun shadow views, no shadows from very small objects, at most 2 lamp shadows instead of 8; output is not changed. |
| `make_perf_patches.py` | Writes the `lod04`, `level4` and `strong` files. |
| `check_patch.py`, `check_perf_patch.py` | Check patch files against your own `eboot.bin`. |

## Origin

The resolution lock and the performance values come from
[Erlou93/KytyPS5-Yotei](https://github.com/Erlou93/KytyPS5-Yotei) (GPL-2.0, author Erlou). The
removal of the 30 FPS cap is our own work. The `credits` field of each file names the exact commit.
