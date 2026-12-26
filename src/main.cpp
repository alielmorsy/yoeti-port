#include "common/archive.h"
#include "common/common.h"
#include "common/configFile.h"
#include "common/file.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "emulator.h"
#include "kytyGitVersion.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fmt/ranges.h>
#include <string_view>
#include <vector>
#include <magic_enum.hpp>

using namespace Common;
using namespace Emulator;

static void PrintUsage() {
	::printf("%s, %s, ver = %s, git = %s, date = %s\n",
	         KYTY_BUILD == KYTY_BUILD_DEBUG ? "Debug" : "Release", KYTY_TOOLCHAIN, KYTY_VERSION,
	         KYTY_GIT_VERSION, __DATE__);
	::printf("kyty_emulator --game <dir|elf|zar> [options]\n\n");
	::printf("Settings come from config.json (docs/config.md), then from KYTY_* variables, then from\n"
	         "these options; later ones win. Without --game and game.folder, the folder \"game\" is\n"
	         "loaded. Every option without a value also has a --no-<option> that turns it off, such as\n"
	         "--no-fullscreen, and --splash and --trophy-notifications undo their --no- options.\n\n");
	::printf("Options:\n");
	::printf("  --config <json>                      Settings file. Default: config.json in the working\n"
	         "                                       directory, if there is one.\n");
	::printf("  --game <dir|elf|zar>                 Game directory, ELF, or ZArchive to load.\n");
	::printf("  --game-patch <json>                  ETAHen cheat file.\n");
	::printf("  --addcont-dir <dir>                  Add-ons (DLC) folder (default: none).\n");
	::printf(
	    "  --addcont <label>[=<dir>]            Add-on (DLC) by entitlement label with its data in\n"
	    "                                       <dir>, or license only without <dir>. Repeatable.\n");
	::printf("  --screen-width <num>                 Window width. Default: 1280.\n");
	::printf("  --screen-height <num>                Window height. Default: 720.\n");
	::printf(
	    "  --user-name <name>                   Local user name (1-16 bytes). Default: Kyty.\n");
	::printf("  --user-id <num>                      Local user ID. Default: %d.\n",
	         Config::DEFAULT_USER_ID);
	::printf("  --mic <name>                        Capture from this microphone; omit for silence.\n");
	::printf("  --audio-3d                          Enable 3D audio support for games.\n");
	::printf("  --audio-output <value>              Report TV, AVReceiver (7.1), SoundBar (5.1),\n"
	         "                                      or Headphones to games. Default: TV.\n");
	::printf("  --controller-color <#RRGGBB>        Override the controller lightbar color.\n");
	::printf("  --controller-volume <0-100>         DualSense speaker volume. Default: 50.\n");
	::printf("  --controller-vibration <0-100>      DualSense vibration intensity. Default: 100.\n");
	::printf("  --keyboard-player <0-4>             Keyboard player; 0 shares player 1 with the gamepad. Default: 0.\n");
	::printf(
	    "  --present-mode <value>               Fifo, Mailbox, or Immediate. Default: Mailbox.\n");
	::printf(
	    "  --gpu <index>                        Vulkan physical device index. Default: -1, auto.\n");
	::printf("  --fullscreen                         Run in borderless desktop fullscreen.\n");
	::printf("  --hdr                                Enable HDR10 output when supported.\n");
	::printf(
	    "  --hide-cursor                        Hide the cursor after 2 s idle. Default: off.\n");
	::printf(
	    "  --stretch                            Stretch the image to the window. Default: off.\n");
	::printf("  --no-splash                          Disable the startup splash screen.\n");
	::printf("  --vr                                 Enable the virtual VR headset.\n");
	::printf("  --trinity                            Enable experimental PS5 Pro mode for\n"
	         "                                       supported titles. Default: off.\n");
	::printf("  --pssr-upscaler <value>              With --trinity, upscale PSSR with Linear,\n"
	         "                                       DLSS, or FSR. Default: Linear.\n");
	::printf("  --fsr3-to-dlss                       Run DLSS in place of the game's own FSR3,\n"
	         "                                       in games whose FSR3 shaders are known.\n");
	::printf("  --dlss-folder <folder>               DLSS model folder. Default: dlss, else the folder\n"
	         "                                       of config.json, else dlss next to the program.\n");
	::printf("  --dlss-preset <A-O>                  DLSS preset. Default: the model's own.\n");
	::printf("  --frame-generation                   Show generated frames between real ones, in\n"
	         "                                       games whose FSR3 shaders are known. Needs\n"
	         "                                       AMD's FidelityFX DLLs and delays the image\n"
	         "                                       by half a frame. Default: off.\n");
	::printf("  --frame-generation-max <1-100>       At most this many generated frames per 100\n"
	         "                                       real ones. Default: 20.\n");
	::printf("  --fsr-folder <folder>                FidelityFX DLL folder (Windows). Default: fsr, else\n"
	         "                                       the folder of config.json, else fsr next to the\n"
	         "                                       program.\n");
	::printf("  --skip-texture-levels <0-4>          Finest levels of large compressed textures\n"
	         "                                       to leave out, to save video memory.\n"
	         "                                       0 loads all. Default: 1.\n");
	::printf("  --amd-cpu                            Apply AMD CPU instruction patches.\n");
	::printf("  --guest-tsc                          Run the guest TSC at the PS5's 1.6 GHz.\n");
	::printf("  --vblank-frequency <num>             Virtual vblank frequency. Default: 60.\n");
	::printf("  --console-language <0-%u>            Console language. Default: 1 (English US).\n",
	         Config::MAX_CONSOLE_LANGUAGE);
	::printf("  --vulkan-validation                  Enable Vulkan validation.\n");
	::printf("  --network-connected                  Use the host local network.\n");
	::printf("  --emulate-psn                        Simulate PSN sign-in for compatibility.\n");
	::printf("  --gpu-assisted-validation            Bounds-check shader accesses on the GPU.\n"
	         "                                       Implies --vulkan-validation; very slow.\n");
	::printf("  --shader-validation                  Enable shader validation.\n");
	::printf("  --shader-cache                       Keep compiled shaders and pipelines between boots.\n");
	::printf("  --shader-list                        List the shaders met, and on later boots rebuild\n"
	         "                                       those missing from the cache before the game starts.\n");
	::printf("  --pause-on-compile                   Hold the game while shaders compile, so no scene is missed.\n");
	::printf("  --auto-pause-on-compile              Hold the game only for large shaders. Small ones\n"
	         "                                       compile while it runs, and objects can show up\n"
	         "                                       a few frames late. Wins over --pause-on-compile.\n"
	         "                                       --no-pause-on-compile turns both off.\n");
	::printf("  --tessellation                      Draw tessellation patches; skipped by default.\n");
	::printf("  --occlusion-queries                  Count occlusion query samples on the GPU.\n");
	::printf("  --relaxed-shader-float               Native GPU float ops in shaders; faster, can be inaccurate.\n");
	::printf("  --native-rt                          Use native RT on the GPU.\n");
	::printf("  --lod-stats                          Report bound textures in mip statistics.\n");
	::printf("  --shader-log-direction <value>       Silent, Console, or File.\n");
	::printf("  --shader-log-folder <path>           Shader log output folder.\n");
	::printf("  --command-buffer-dump                Enable command buffer dumps.\n");
	::printf("  --command-buffer-dump-folder <path>  Command buffer dump folder.\n");
	::printf("  --graphics-debug-dump                Enable graphics debug dumps.\n");
	::printf("  --printf-direction <value>           Silent, Console, or File.\n");
	::printf("  --printf-output-file <path>          Guest printf output file.\n");
	::printf("  --profile                            Enable the Tracy profiler.\n");
	::printf("  --spirv-debug-printf                 Enable SPIR-V debug printf.\n");
	::printf("  --readback-linear-images             Read back writable linear images on submit.\n");
	::printf("  --readback-tiled-images              Read back small writable tiled images on submit.\n");
	::printf("  --readback-storage-images            Read back storage images on GL2 writeback.\n");
	::printf("  --sync-raw-image-buffers             Synchronize raw reads of GPU images.\n");
	::printf(
	    "  --flush-draws <num>                  Submit GPU work every <num> draws; 0 is off.\n");
	::printf("  --no-trophy-notifications            Disable trophy unlock toasts and their sound.\n");
	::printf(
	    "  --trophy-duration <seconds>          Trophy toast duration, 5-10. Default: 6.\n");
	::printf("  --perf-overlay                       Show the performance panel (F2 or Cmd+P).\n");
	::printf("  --playgo-hack                        Report 1000 PlayGo chunks without chunk metadata.\n");
	::printf("  --skip-notice-screen                 Skip startup logos and notices in supported games.\n");
	::printf("  --launch-activity <id>               Launch into this activity (1-32 printable ASCII chars).\n");
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	::printf("  --redzone                            Protect the guest SysV red zone.\n");
#endif
	::printf("  --keymap <Control=Input>             DualSense mapping; may be repeated.\n"
	         "                                       MouseLook=On starts with the mouse camera (F7) on.\n");
	::printf("  --rd                                 Enable RenderDoc capture.\n");
}

static bool NextArg(const std::vector<std::string>& args, size_t& index, std::string& out) {
	if (index + 1 >= args.size()) {
		return false;
	}

	index++;
	out = args[index];
	return true;
}

template <typename E>
static bool ParseEnum(const std::string& value, E& out) {
	auto enum_value = magic_enum::enum_cast<E>(value, magic_enum::case_insensitive);
	if (!enum_value.has_value()) {
		return false;
	}

	out = enum_value.value();
	return true;
}

static bool ParseConsoleLanguage(const std::string& value, uint32_t& out) {
	uint32_t language = 0;
	auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), language);
	if (error != std::errc {} || end != value.data() + value.size() ||
	    language > Config::MAX_CONSOLE_LANGUAGE) {
		return false;
	}
	out = language;
	return true;
}

static bool ParseUint32(const std::string& value, uint32_t& out) {
	uint32_t number   = 0;
	auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), number);
	if (error != std::errc {} || end != value.data() + value.size()) {
		return false;
	}
	out = number;
	return true;
}

static bool ParseControllerColor(const std::string& value, Config::ControllerColor& out) {
	if (value.size() != 7 || value[0] != '#') {
		return false;
	}
	uint32_t rgb = 0;
	auto [end, error] = std::from_chars(value.data() + 1, value.data() + value.size(), rgb, 16);
	if (error != std::errc {} || end != value.data() + value.size()) {
		return false;
	}
	out = {static_cast<uint8_t>(rgb >> 16), static_cast<uint8_t>(rgb >> 8),
	       static_cast<uint8_t>(rgb)};
	return true;
}

static bool ParseInt32(const std::string& value, int32_t& out) {
	int32_t number    = 0;
	auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), number);
	if (error != std::errc {} || end != value.data() + value.size()) {
		return false;
	}
	out = number;
	return true;
}

static bool ParseUserId(const std::string& value, int32_t& out) {
	int32_t user_id   = 0;
	auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), user_id);
	if (error != std::errc {} || end != value.data() + value.size() ||
	    !Config::IsConfiguredUserIdValid(user_id)) {
		return false;
	}
	out = user_id;
	return true;
}

using Config::ConfigOptions;

struct Flag {
	std::string_view name;
	bool ConfigOptions::* field;
	bool                  value = true;
};

static constexpr Flag FLAGS[] = {
    {"--rd", &ConfigOptions::renderdoc_enabled},
    {"--fullscreen", &ConfigOptions::fullscreen_enabled},
    {"--audio-3d", &ConfigOptions::audio_3d_enabled},
    {"--hdr", &ConfigOptions::hdr_enabled},
    {"--hide-cursor", &ConfigOptions::hide_cursor_enabled},
    {"--stretch", &ConfigOptions::stretch_enabled},
    {"--no-splash", &ConfigOptions::splash_enabled, false},
    {"--vr", &ConfigOptions::vr_enabled},
    {"--trinity", &ConfigOptions::pro_enabled},
    {"--fsr3-to-dlss", &ConfigOptions::fsr3_to_dlss},
    {"--frame-generation", &ConfigOptions::frame_generation},
    {"--amd-cpu", &ConfigOptions::amd_cpu_enabled},
    {"--guest-tsc", &ConfigOptions::guest_tsc_enabled},
    {"--network-connected", &ConfigOptions::network_connected},
    {"--emulate-psn", &ConfigOptions::psn_emulation_enabled},
    {"--vulkan-validation", &ConfigOptions::vulkan_validation_enabled},
    {"--gpu-assisted-validation", &ConfigOptions::gpu_assisted_validation_enabled},
    {"--shader-validation", &ConfigOptions::shader_validation_enabled},
    {"--shader-cache", &ConfigOptions::shader_cache_enabled},
    {"--shader-list", &ConfigOptions::shader_list_enabled},
    {"--pause-on-compile", &ConfigOptions::pause_on_compile_enabled},
    {"--auto-pause-on-compile", &ConfigOptions::auto_pause_on_compile},
    {"--tessellation", &ConfigOptions::tessellation_enabled},
    {"--occlusion-queries", &ConfigOptions::occlusion_queries_enabled},
    {"--relaxed-shader-float", &ConfigOptions::relaxed_shader_float},
    {"--native-rt", &ConfigOptions::native_rt},
    {"--lod-stats", &ConfigOptions::lod_stats_enabled},
    {"--command-buffer-dump", &ConfigOptions::command_buffer_dump_enabled},
    {"--graphics-debug-dump", &ConfigOptions::graphics_debug_dump_enabled},
    {"--profile", &ConfigOptions::profiler_enabled},
    {"--spirv-debug-printf", &ConfigOptions::spirv_debug_printf_enabled},
    {"--readback-linear-images", &ConfigOptions::readback_linear_images},
    {"--readback-tiled-images", &ConfigOptions::readback_tiled_images},
    {"--readback-storage-images", &ConfigOptions::readback_storage_images},
    {"--sync-raw-image-buffers", &ConfigOptions::sync_raw_image_buffers},
    {"--no-trophy-notifications", &ConfigOptions::trophy_enabled, false},
    {"--perf-overlay", &ConfigOptions::perf_overlay_enabled},
    {"--playgo-hack", &ConfigOptions::playgo_hack_enabled},
    {"--skip-notice-screen", &ConfigOptions::skip_notice_screen},
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
    {"--redzone", &ConfigOptions::red_zone_protection_enabled},
#endif
};

static const Flag* FindFlag(std::string_view name) {
	const auto* flag = std::ranges::find(FLAGS, name, &Flag::name);
	return flag != std::end(FLAGS) ? flag : nullptr;
}

// Relative paths count from base; an empty one is the working directory.
static bool ParseArgs(const std::vector<std::string>& args, const std::filesystem::path& base,
                      RunOptions& options, bool& show_help) {
	for (size_t i = 0; i < args.size(); i++) {
		const std::string& arg = args[i];
		std::string        value;

		if (arg == "--help" || arg == "-h") {
			show_help = true;
			continue;
		}

		if (const auto* flag = FindFlag(arg); flag != nullptr) {
			options.config.*flag->field = flag->value;
			continue;
		}
		// The opposite: --no-fullscreen for --fullscreen, --splash for --no-splash.
		if (const auto* flag = FindFlag(arg.starts_with("--no-")  ? "--" + arg.substr(5)
		                                : arg.starts_with("--") ? "--no-" + arg.substr(2)
		                                                        : arg);
		    flag != nullptr) {
			options.config.*flag->field = !flag->value;
			if (flag->field == &ConfigOptions::pause_on_compile_enabled) {
				options.config.auto_pause_on_compile = false;
			}
			continue;
		}

		if (!arg.starts_with("--")) {
			::printf("game input must be provided with --game\n");
			return false;
		}

		if (!NextArg(args, i, value)) {
			::printf("missing value for %s\n", arg.c_str());
			return false;
		}

		if (arg == "--config") {
			// LoadConfig has read it already.
			if (!base.empty()) {
				::printf("--config only works on the command line\n");
				return false;
			}
		} else if (arg == "--game") {
			if (!options.app0_dir.empty()) {
				::printf("--game can only be specified once\n");
				return false;
			}

			value           = Common::FixFilenameSlash(value);
			const auto path = base / Common::PathFromUtf8(value);

			if (Common::File::IsDirectoryExisting(path)) {
				if (!Common::File::IsFileExisting(path / "eboot.bin")) {
					::printf("The game folder does not contain eboot.bin: %s\n",
					         Common::PathToString(path).c_str());
					return false;
				}
				options.app0_dir = path;
				options.elf      = "/app0/eboot.bin";
			} else if (Common::IsSupportedArchive(path) && Common::File::IsFileExisting(path)) {
				const auto root = Common::MakeArchivePath(path);
				if (!Common::File::IsFileExisting(root / "eboot.bin")) {
					::printf("Archive does not contain eboot.bin: %s\n", value.c_str());
					return false;
				}
				options.app0_dir = root;
				options.elf      = "/app0/eboot.bin";
			} else if (Common::File::IsFileExisting(path)) {
				options.app0_dir = path.parent_path();

				if (options.app0_dir.empty()) {
					options.app0_dir = ".";
				}

				options.elf = std::filesystem::path("/app0") / path.filename();
			} else {
				::printf("--game must point to an existing directory, ELF, or archive: %s\n",
				         value.c_str());
				return false;
			}
		} else if (arg == "--guest-exec") {
			options.elf = Common::PathFromUtf8(Common::FixFilenameSlash(value));
			options.config.guest_arguments.assign(
			    args.begin() + static_cast<std::ptrdiff_t>(i) + 1, args.end());
			break;
		} else if (arg == "--game-patch") {
			if (!options.game_patch.empty()) {
				::printf("--game-patch can only be specified once\n");
				return false;
			}
			value           = Common::FixFilenameSlash(value);
			const auto path = base / Common::PathFromUtf8(value);

			if (!Common::File::IsFileExisting(path)) {
				::printf("--game-patch must point to an existing file: %s\n", value.c_str());
				return false;
			}
			options.game_patch = path;
		} else if (arg == "--addcont-dir") {
			if (!options.addcont_dir.empty()) {
				::printf("--addcont-dir can only be specified once\n");
				return false;
			}
			options.addcont_dir = base / Common::PathFromUtf8(Common::FixFilenameSlash(value));
		} else if (arg == "--addcont") {
			if (const auto split = value.find('='); !base.empty() && split != std::string::npos) {
				value = value.substr(0, split + 1) +
				        Common::PathToString(base / Common::PathFromUtf8(value.substr(split + 1)));
			}
			auto entry = Common::ParseAddContent(value);
			if (!entry) {
				::printf("--addcont needs <16-character A-Z/0-9 label>[=<existing folder>]: %s\n",
				         value.c_str());
				return false;
			}
			options.addcont.push_back(std::move(*entry));
		} else if (arg == "--screen-width") {
			if (!ParseUint32(value, options.config.screen_width) ||
			    options.config.screen_width == 0) {
				::printf("invalid screen width: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--screen-height") {
			if (!ParseUint32(value, options.config.screen_height) ||
			    options.config.screen_height == 0) {
				::printf("invalid screen height: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--user-name") {
			if (value.empty() || value.size() > Config::MAX_USER_NAME_LENGTH) {
				::printf("invalid user name: must contain 1-%zu bytes\n",
				         Config::MAX_USER_NAME_LENGTH);
				return false;
			}
			options.config.user_name = value;
		} else if (arg == "--launch-activity") {
			if (value.empty() || value.size() > 32 ||
			    !std::ranges::all_of(value, [](char c) { return c >= ' ' && c <= '~'; })) {
				::printf("invalid activity ID: must contain 1-32 printable ASCII characters\n");
				return false;
			}
			options.config.launch_activity = value;
		} else if (arg == "--user-id") {
			if (!ParseUserId(value, options.config.user_id)) {
				::printf("invalid user ID: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--mic") {
			options.config.audio_input_device = value;
		} else if (arg == "--audio-output") {
			if (!ParseEnum(value, options.config.audio_output)) {
				::printf("invalid audio output: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--controller-color") {
			Config::ControllerColor color {};
			if (!ParseControllerColor(value, color)) {
				::printf("invalid controller color (expected #RRGGBB): %s\n", value.c_str());
				return false;
			}
			options.config.controller_color = color;
		} else if (arg == "--controller-volume") {
			if (!ParseUint32(value, options.config.controller_speaker_volume) ||
			    options.config.controller_speaker_volume > 100) {
				::printf("invalid controller volume: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--controller-vibration") {
			if (!ParseUint32(value, options.config.controller_vibration_intensity) ||
			    options.config.controller_vibration_intensity > 100) {
				::printf("invalid controller vibration intensity: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--keyboard-player") {
			if (!ParseUint32(value, options.config.keyboard_player) ||
			    options.config.keyboard_player > static_cast<uint32_t>(Config::MAX_PLAYERS)) {
				::printf("invalid keyboard player: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--present-mode") {
			if (!ParseEnum(value, options.config.present_mode)) {
				::printf("invalid present mode: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--pssr-upscaler") {
			if (!ParseEnum(value, options.config.pssr_upscaler)) {
				::printf("invalid PSSR upscaler: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--dlss-folder") {
			options.config.dlss_folder = base / Common::PathFromUtf8(value);
		} else if (arg == "--dlss-preset") {
			if (value.size() != 1 || value[0] < 'A' || value[0] > 'O') {
				::printf("invalid DLSS preset: %s\n", value.c_str());
				return false;
			}
			options.config.dlss_preset = static_cast<uint32_t>(value[0] - 'A' + 1);
		} else if (arg == "--skip-texture-levels") {
			if (value.size() != 1 || value[0] < '0' || value[0] > '4') {
				::printf("invalid number of texture levels: %s\n", value.c_str());
				return false;
			}
			options.config.skip_texture_levels = static_cast<uint32_t>(value[0] - '0');
		} else if (arg == "--frame-generation-max") {
			if (!ParseUint32(value, options.config.frame_generation_max) ||
			    options.config.frame_generation_max < 1 ||
			    options.config.frame_generation_max > 100) {
				::printf("invalid frame generation limit: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--fsr-folder") {
			options.config.fsr_folder = base / Common::PathFromUtf8(value);
		} else if (arg == "--gpu") {
			if (!ParseInt32(value, options.config.gpu_index)) {
				::printf("invalid gpu index: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--vblank-frequency") {
			if (!ParseUint32(value, options.config.vblank_frequency)) {
				::printf("invalid vblank frequency: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--flush-draws") {
			if (!ParseUint32(value, options.config.flush_draws)) {
				::printf("invalid draw count: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--trophy-duration") {
			if (!ParseUint32(value, options.config.trophy_duration_seconds)) {
				::printf("invalid trophy duration: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--console-language") {
			if (!ParseConsoleLanguage(value, options.config.console_language)) {
				::printf("invalid console language: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--shader-log-direction") {
			if (!ParseEnum(value, options.config.shader_log_direction)) {
				::printf("invalid shader log direction: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--shader-log-folder") {
			options.config.shader_log_folder = base / Common::PathFromUtf8(value);
		} else if (arg == "--command-buffer-dump-folder") {
			options.config.command_buffer_dump_folder = base / Common::PathFromUtf8(value);
		} else if (arg == "--printf-direction") {
			if (!ParseEnum(value, options.config.printf_direction)) {
				::printf("invalid printf direction: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--printf-output-file") {
			options.config.printf_output_file = base / Common::PathFromUtf8(value);
		} else if (arg == "--keymap") {
			const auto split = value.find('=');
			if (split == std::string::npos || split == 0 || split + 1 == value.size()) {
				::printf("invalid keymap: %s\n", value.c_str());
				return false;
			}
			options.config.keymap.push_back(value);
		} else {
			::printf("unknown option: %s\n", arg.c_str());
			return false;
		}
	}

	return true;
}

static const Config::File* g_config_file = nullptr;

// Reads the file of --config, else config.json in the working directory if there is one.
static void LoadConfig(const std::vector<std::string>& args) {
	std::filesystem::path path  = "config.json";
	bool                  given = false;
	for (size_t i = 0; i + 1 < args.size() && args[i] != "--guest-exec"; i++) {
		if (args[i] == "--config") {
			path  = Common::PathFromUtf8(args[i + 1]);
			given = true;
		}
	}
	g_config_file = given || Common::File::IsFileExisting(path)
	                    ? new Config::File(Config::LoadFile(path))
	                    : nullptr;
}

static bool ApplyConfig(const Config::File& file, const RunOptions& command_line,
                        RunOptions& options, bool& show_help) {
	const auto name = Common::PathToString(file.path);
	if (!file.error.empty()) {
		::printf("%s: %s\n", name.c_str(), file.error.c_str());
		return false;
	}
	if (!file.unknown.empty()) {
		::printf("%s: unknown settings left out: %s\n", name.c_str(),
		         fmt::format("{}", fmt::join(file.unknown, ", ")).c_str());
	}
	for (const auto& [key, arguments]: file.settings) {
		// These must exist, unless the command line names another one.
		if ((key == "game.folder" && !command_line.app0_dir.empty()) ||
		    (key == "game.patch" && !command_line.game_patch.empty())) {
			continue;
		}
		if (!ParseArgs(arguments, file.path.parent_path(), options, show_help)) {
			::printf("%s: wrong value for %s\n", name.c_str(), key.c_str());
			return false;
		}
	}
	return true;
}

// The folder named after the feature, else the root itself.
static void FindUpscaler(std::filesystem::path& folder, const std::filesystem::path& root,
                         const char* name, const char* dll) {
	if (!folder.empty()) {
		return;
	}
	for (const auto& path: {root / name / dll, root / dll}) {
		if (Common::File::IsFileExisting(path)) {
			std::error_code ec;
			folder = std::filesystem::absolute(path, ec).parent_path();
			return;
		}
	}
}

static int Main(const std::vector<std::string>& args) {
	InitializeThreads();

	RunOptions options;
	RunOptions command_line;
	bool       show_help = false;

	if (!ParseArgs(args, {}, command_line, show_help)) {
		PrintUsage();
		return 1;
	}

	std::filesystem::path root; // Of config.json, else the working directory.
	if (g_config_file != nullptr) {
		if (!ApplyConfig(*g_config_file, command_line, options, show_help)) {
			return 1;
		}
		root = g_config_file->path.parent_path();
	}

	// These may be given once, and the command line's win.
	if (!command_line.app0_dir.empty()) {
		options.app0_dir.clear();
	} else if (options.app0_dir.empty() && Common::File::IsFileExisting(root / "game/eboot.bin")) {
		options.app0_dir = root / "game";
		options.elf      = "/app0/eboot.bin";
	}
	if (!command_line.game_patch.empty()) {
		options.game_patch.clear();
	}
	if (!command_line.addcont_dir.empty()) {
		options.addcont_dir.clear();
	}
	if (command_line.config.pause_on_compile_enabled) {
		options.config.auto_pause_on_compile = false;
	}
	(void)ParseArgs(args, {}, options, show_help); // Passed before.

	if (options.config.gpu_assisted_validation_enabled) {
		options.config.vulkan_validation_enabled = true;
	}
	FindUpscaler(options.config.dlss_folder, root, "dlss", "nvngx_dlss.dll");
	FindUpscaler(options.config.fsr_folder, root, "fsr", "amd_fidelityfx_loader_vk.dll");

	if (show_help) {
		PrintUsage();
		return 0;
	}
	if (options.app0_dir.empty()) {
		PrintUsage();
		return args.empty() ? 0 : 1;
	}

	Run(options);

	return 0;
}

// Static initializers read many KYTY_* variables (KYTY_ASYNC_COMPUTE, for one), so config.json has to
// set them before those run.
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS

static std::vector<std::string> Utf8Args(int argc, wchar_t* argv[]) {
	std::vector<std::string> args;
	for (int index = 1; index < argc; index++) {
		const std::wstring_view wide(argv[index]);
		args.push_back(Common::Utf16ToUtf8(std::u16string(wide.begin(), wide.end())));
	}
	return args;
}

#ifdef _MSC_VER
#pragma init_seg(lib)
[[maybe_unused]] static const bool g_config_loaded = [] {
	LoadConfig(Utf8Args(__wargv != nullptr ? __argc : 0, __wargv));
	return true;
}();
#else
__attribute__((constructor(101))) static void LoadConfigEarly() {
	LoadConfig(Utf8Args(__wargv != nullptr ? __argc : 0, __wargv));
}
#endif

int wmain(int argc, wchar_t* argv[]) {
	return Main(Utf8Args(argc, argv));
}

#else

// macOS and glibc pass the arguments. On macOS the order is that of the link, where main.cpp is first.
__attribute__((constructor(101))) static void LoadConfigEarly(int argc, char* argv[]) {
	LoadConfig({argv + 1, argv + argc});
}

int main(int argc, char* argv[]) {
	return Main({argv + 1, argv + argc});
}

#endif
