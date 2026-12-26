#!/bin/bash
# The program for players: one native exe with three libraries. usage: publish.sh [folder] [build folder]
cd "$(dirname "$0")/../src"
export UseArtifactsOutput=true ArtifactsPath="${2:-G:/Games/yotei_launcher/build-aot}" PATH="/c/Program Files (x86)/Microsoft Visual Studio/Installer:$PATH"
dotnet publish YoteiLauncher.csproj -c Release -v q --nologo -nodeReuse:false -o "${1:-G:/Games/yotei_launcher/app-avalonia}" 2>&1 | grep -E "error|warning|Elapsed" | sed 's/ \[[^]]*csproj\]//' | sort -u | cut -c1-400
exit "${PIPESTATUS[0]}"
