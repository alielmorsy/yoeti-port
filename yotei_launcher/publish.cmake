# cmake -D DOTNET=... -D PROJECT=... -D WORK=... -D OUT=... [-D ICON=...] -P publish.cmake
set(ENV{UseArtifactsOutput} true)
set(ENV{ArtifactsPath} "${WORK}")
# The native compiler finds Visual Studio with vswhere.exe, but only looks for it in the PATH.
set(ENV{PATH} "$ENV{ProgramFiles\(x86\)}\\Microsoft Visual Studio\\Installer;$ENV{PATH}")
set(icon "")
if(ICON)
	set(icon "-p:ApplicationIcon=${ICON}")
endif()
execute_process(COMMAND "${DOTNET}" publish "${PROJECT}" -c Release -v minimal --nologo -nodeReuse:false ${icon} -o "${OUT}"
	COMMAND_ERROR_IS_FATAL ANY)
