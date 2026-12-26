# The C# launcher, built by the .NET SDK. Targets of their own, not part of "all", so the emulator builds without .NET:
#   yotei_launcher       puts YoteiLauncher.exe next to kyty_emulator.exe
#   run_yotei_launcher   builds both and starts the launcher
find_program(KYTY_DOTNET dotnet)
if(NOT WIN32 OR NOT KYTY_DOTNET)
	message(STATUS "Yotei launcher: left out, it needs Windows and the .NET SDK 8 or newer")
	return()
endif()

set(launcher_dir "$<TARGET_FILE_DIR:kyty_emulator>")
# KYTY_APP_ICON gives the launcher the emulator's icon. Its intermediate files stay apart, dotnet does not notice a changed icon.
set(launcher_work "${CMAKE_CURRENT_BINARY_DIR}/dotnet")
set(launcher_icon "")
if(KYTY_ICON_FILE)
	string(APPEND launcher_work "_icon")
	set(launcher_icon "${PROJECT_BINARY_DIR}/${KYTY_ICON_FILE}")
endif()
# dotnet finds out by itself what is up to date.
add_custom_target(yotei_launcher
	COMMAND "${CMAKE_COMMAND}" -D "DOTNET=${KYTY_DOTNET}" -D "PROJECT=${CMAKE_CURRENT_SOURCE_DIR}/src/YoteiLauncher.csproj"
		-D "WORK=${launcher_work}" -D "OUT=${launcher_dir}" -D "ICON=${launcher_icon}" -P "${CMAKE_CURRENT_SOURCE_DIR}/publish.cmake"
	USES_TERMINAL VERBATIM)

if(KYTY_ICON_FILE)
	add_dependencies(yotei_launcher kyty_emulator_resource) # makes the icon file
endif()

add_custom_target(run_yotei_launcher
	COMMAND "${CMAKE_COMMAND}" -E chdir "${launcher_dir}" "${launcher_dir}/YoteiLauncher.exe"
	DEPENDS yotei_launcher kyty_emulator
	USES_TERMINAL VERBATIM)

# Optional: an install without the launcher target built is an emulator only.
install(PROGRAMS "${launcher_dir}/YoteiLauncher.exe" "${launcher_dir}/av_libglesv2.dll" "${launcher_dir}/libHarfBuzzSharp.dll" "${launcher_dir}/libSkiaSharp.dll"
	DESTINATION . OPTIONAL)
