#!/bin/bash
# usage: build.sh [project] [output folder]   Restores only when a project file changed, prints errors and warnings once.
here="$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)"
project="${1:-$here/src/YoteiLauncher.csproj}"
export UseArtifactsOutput=true ArtifactsPath="${2:-G:/Games/yotei_launcher/build}"
name="$(basename "$project" .csproj)"
a="$ArtifactsPath/obj/$name/project.assets.json"
restore=--no-restore; [ "$a" -nt "$project" ] && [ "$a" -nt "$here/src/YoteiLauncher.csproj" ] || restore=
dotnet build "$project" -c Release -v q --nologo -nodeReuse:false $restore 2>&1 | grep -E "error|warning|Elapsed" | sed 's/ \[[^]]*csproj\]//' | sort -u
exit "${PIPESTATUS[0]}"
