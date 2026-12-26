#!/bin/bash
# Puts launcher, emulator, patches and AMD's FSR libraries into one folder, and the zip for a release beside it: tools/package.sh <CMake build folder> <new output folder>
# Never put in: DLSS (NVIDIA's licence), game files, shader lists and caches (they hold the game's shaders).
set -euo pipefail
[ $# = 2 ] || { echo "usage: tools/package.sh <CMake build folder> <new output folder>"; exit 2; }
repo="$(cd "$(dirname "$0")/.." && pwd)"; build="$(cd "$1" && pwd)"
[ ! -e "$2" ] || [ -z "$(ls -A "$2")" ] || { echo "$2 is not empty"; exit 2; }
mkdir -p "$2"; out="$(cd "$2" && pwd)"

cmake --build "$build" --target kyty_emulator yotei_launcher
cmake --install "$build" --prefix "$out"
cp "$repo/LICENSE" "$repo/README.md" "$out/"
mkdir -p "$out/licenses" "$out/game_patches" "$out/fsr" "$out/docs"
cp "$repo/docs/config.md" "$out/docs/"
cp -r "$repo/LICENSES/." "$out/licenses/"
cp "$repo"/game_patches/*.json "$repo/game_patches/README.md" "$out/game_patches/"

amd=https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/v2.4.0
fetch() { curl -fsSL --retry 3 -o "$out/fsr/$2" "$amd/$1"; }
fetch Kits/FidelityFX/signedbin/amd_fidelityfx_loader_vk.dll amd_fidelityfx_loader_vk.dll & a=$!
fetch Kits/FidelityFX/signedbin/amd_fidelityfx_framegeneration_vk.dll amd_fidelityfx_framegeneration_vk.dll & b=$!
fetch docs/license.md LICENSE-AMD-FidelityFX.md & c=$!
wait $a; wait $b; wait $c
(cd "$out/fsr" && sha256sum -c - <<'SUMS'
38a56a01fb3565c0757d9f5c1e4e69de4b65e5f2e5769b323b200dc1f142bab9  amd_fidelityfx_loader_vk.dll
d002dabff8c5e71eaa715fc99438cd4dc81230262a7897b16bc402efec3498b4  amd_fidelityfx_framegeneration_vk.dll
SUMS
)

for f in YoteiLauncher.exe av_libglesv2.dll libHarfBuzzSharp.dll libSkiaSharp.dll kyty_emulator.exe libwinpthread-1.dll assets/fonts/NotoSans-Regular.ttf fsr/LICENSE-AMD-FidelityFX.md game_patches/res1440.json; do
	[ -s "$out/$f" ] || { echo "missing in the package: $f"; exit 1; }
done
if find "$out" \( -iname 'nvngx*' -o -name '*.shaderlist' -o -name '*.shaders' -o -name 'eboot.bin' -o -name '*.pdb' -o -name '_*' \) | grep .; then echo "must not be in the package"; exit 1; fi
if [ -n "${USERNAME:-}" ] && grep -rlaF -- "$USERNAME" "$out" | grep .; then echo "the files above name this PC's user"; exit 1; fi

# The launcher looks for exactly this name in the release with the tag v<version>.
version="$(sed -nE 's/^project\(.* VERSION ([0-9]+\.[0-9]+\.[0-9]+)\)$/\1/p' "$repo/CMakeLists.txt")"
[ -n "$version" ] || { echo "no version x.y.z in CMakeLists.txt"; exit 1; }
zip="$(dirname "$out")/yotei-port-v$version-windows-x64.zip"
[ ! -e "$zip" ] || { echo "$zip exists already"; exit 1; }
(cd "$out" && /c/Windows/System32/tar.exe -a -cf "$(cygpath -w "$zip")" *)
echo "package: $out"; echo "for the release v$version: $zip"
