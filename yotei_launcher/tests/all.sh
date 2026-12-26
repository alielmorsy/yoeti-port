#!/bin/bash
# Every check, the native program, and the native program with a stand-in emulator. On a PC that others use too: bash tests/real/quiet_turn.sh bash tests/all.sh <output folder>
here="$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)"; out="${1:-G:/Games/yotei_launcher/test/out}"
bash "$here/build.sh" "$here/ui/Tests.csproj" "$out/build" || exit 1
T="$out/build/bin/Tests/release_win-x64/Tests.exe"; jobs=()
for part in logic clicks controls updates; do "$T" $part & jobs+=($!); done
"$T" shots "$out/shots" play play+fresh play+empty picture controls controls+pad trophies saves versions system system+old system+row=PauseReset & jobs+=($!)
bash "$here/publish.sh" "$out/app" "$out/build-aot" & jobs+=($!)
bad=0; for j in "${jobs[@]}"; do wait "$j" || bad=1; done
[ $bad = 0 ] && python "$here/real/run.py" "$out/app/YoteiLauncher.exe" "$out/real"
