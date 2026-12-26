#include "common/configFile.h"

#include "common/common.h"
#include "common/file.h"

#include <cstdlib>
#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <string_view>

namespace Config {

namespace {

// Keeps the order of the file, which decides between key bindings that exclude each other.
using Json = nlohmann::ordered_json;

enum class Kind { Text, Number, Flag };

struct Key {
	std::string_view name;
	Kind             kind;
	std::string_view target; // Command line option or KYTY_* variable. A false flag is --no-<option>.
};

constexpr Key KEYS[] = {
    {"game.folder", Kind::Text, "--game"},
    {"game.patch", Kind::Text, "--game-patch"},
    {"game.addContentFolder", Kind::Text, "--addcont-dir"},
    {"game.language", Kind::Number, "--console-language"},
    {"game.skipIntro", Kind::Flag, "--no-splash"},
    {"game.skipIntro", Kind::Flag, "--skip-notice-screen"},
    {"game.userName", Kind::Text, "--user-name"},
    {"display.width", Kind::Number, "--screen-width"},
    {"display.height", Kind::Number, "--screen-height"},
    {"display.fullscreen", Kind::Flag, "--fullscreen"},
    {"display.hideCursor", Kind::Flag, "--hide-cursor"},
    {"display.hdr", Kind::Flag, "--hdr"},
    {"display.stretch", Kind::Flag, "--stretch"},
    {"display.presentMode", Kind::Text, "--present-mode"},
    {"display.gpu", Kind::Number, "--gpu"},
    {"display.vblankFrequency", Kind::Number, "--vblank-frequency"},
    {"display.overlay", Kind::Flag, "--perf-overlay"},
    {"upscaling.dlss.enabled", Kind::Flag, "--fsr3-to-dlss"},
    {"upscaling.dlss.folder", Kind::Text, "--dlss-folder"},
    {"upscaling.dlss.preset", Kind::Text, "--dlss-preset"},
    {"upscaling.fsr.folder", Kind::Text, "--fsr-folder"},
    {"upscaling.frameGeneration.enabled", Kind::Flag, "--frame-generation"},
    {"upscaling.frameGeneration.maxPercent", Kind::Number, "--frame-generation-max"},
    {"graphics.rayTracing", Kind::Flag, "--native-rt"},
    {"graphics.skipTextureLevels", Kind::Number, "--skip-texture-levels"},
    {"graphics.readbackLinearImages", Kind::Flag, "--readback-linear-images"},
    {"graphics.asyncCompute", Kind::Flag, "KYTY_ASYNC_COMPUTE"},
    {"graphics.tessellation", Kind::Flag, "--tessellation"},
    {"graphics.occlusionQueries", Kind::Flag, "--occlusion-queries"},
    {"graphics.relaxedShaderFloat", Kind::Flag, "--relaxed-shader-float"},
    {"shaders.cache", Kind::Flag, "--shader-cache"},
    {"shaders.list", Kind::Flag, "--shader-list"},
    {"shaders.threads", Kind::Number, "KYTY_SHADER_THREADS"},
    {"shaders.readAhead", Kind::Flag, "KYTY_READ_AHEAD"},
    {"shaders.pauseOnCompile.auto.waitWords", Kind::Number, "KYTY_AUTO_PAUSE_WAIT_WORDS"},
    {"shaders.pauseOnCompile.auto.drawWords", Kind::Number, "KYTY_AUTO_PAUSE_DRAW_WORDS"},
    {"shaders.pauseOnCompile.auto.sumWords", Kind::Number, "KYTY_AUTO_PAUSE_SUM_WORDS"},
    {"shaders.pauseOnCompile.auto.leaveOutDraws", Kind::Flag, "KYTY_AUTO_PAUSE_SKIP"},
    {"shaders.pauseOnCompile.auto.skipNonPausing", Kind::Flag, "KYTY_ASYNC_SKIP_NONPAUSING"},
    {"audio.output", Kind::Text, "--audio-output"},
    {"audio.3d", Kind::Flag, "--audio-3d"},
    {"audio.microphone", Kind::Text, "--mic"},
    {"controller.lightColor", Kind::Text, "--controller-color"},
    {"controller.vibration", Kind::Number, "--controller-vibration"},
    {"controller.speakerVolume", Kind::Number, "--controller-volume"},
    {"controller.keyboardPlayer", Kind::Number, "--keyboard-player"},
    {"trophies.notifications", Kind::Flag, "--trophy-notifications"},
    {"trophies.seconds", Kind::Number, "--trophy-duration"},
    {"cpu.amd", Kind::Flag, "--amd-cpu"},
    {"log.output", Kind::Text, "--printf-direction"},
    {"log.file", Kind::Text, "--printf-output-file"},
    {"log.performance", Kind::Flag, "KYTY_PERF_LOG"},
};

bool Fail(File& file, std::string_view name, std::string_view text) {
	file.error = fmt::format("{} {}", name, text);
	return false;
}

bool AddKey(const Key& key, const Json& value, File& file) {
	const bool variable = key.target.starts_with("KYTY_");
	if (key.kind == Kind::Flag) {
		if (!value.is_boolean()) {
			return Fail(file, key.name, "must be true or false");
		}
		const bool on = value.get<bool>();
		if (variable) {
			file.variables.emplace_back(key.target, on ? "1" : "0");
		} else {
			file.settings.push_back(
			    {std::string(key.name),
			     {on ? std::string(key.target) : fmt::format("--no-{}", key.target.substr(2))}});
		}
		return true;
	}
	if (key.kind == Kind::Text && !value.is_string()) {
		return Fail(file, key.name, "must be a text in quotes");
	}
	if (key.kind == Kind::Number &&
	    !(variable ? value.is_number_unsigned() : value.is_number_integer())) {
		return Fail(file, key.name, variable ? "must be a whole number from 0" : "must be a whole number");
	}
	auto text = value.is_string() ? value.get<std::string>() : value.dump();
	if (variable) {
		file.variables.emplace_back(key.target, std::move(text));
	} else {
		file.settings.push_back({std::string(key.name), {std::string(key.target), std::move(text)}});
	}
	return true;
}

bool AddPauseMode(std::string_view name, const Json& value, File& file) {
	for (const auto& [mode, option]: {std::pair {"auto", "--auto-pause-on-compile"},
	                                  std::pair {"always", "--pause-on-compile"},
	                                  std::pair {"never", "--no-pause-on-compile"}}) {
		if (value == mode) {
			file.settings.push_back({std::string(name), {option}});
			return true;
		}
	}
	return Fail(file, name, "must be \"auto\", \"always\" or \"never\"");
}

bool AddKeymap(std::string_view name, const Json& value, File& file) {
	if (!value.is_object()) {
		return Fail(file, name, "must be a group in {}");
	}
	for (const auto& [control, input]: value.items()) {
		const auto full = fmt::format("{}.{}", name, control);
		if (!input.is_string()) {
			return Fail(file, full, "must be a text in quotes");
		}
		if (const auto text = input.get<std::string>(); !text.empty()) {
			file.settings.push_back({full, {"--keymap", fmt::format("{}={}", control, text)}});
		}
	}
	return true;
}

bool AddEnvironment(std::string_view name, const Json& value, File& file) {
	if (!value.is_object()) {
		return Fail(file, name, "must be a group in {}");
	}
	for (const auto& [variable, setting]: value.items()) {
		const auto full = fmt::format("{}.{}", name, variable);
		if (!variable.starts_with("KYTY_")) {
			return Fail(file, full, "is not a KYTY_ variable");
		}
		if (!setting.is_string() && !setting.is_number()) {
			return Fail(file, full, "must be a text in quotes or a number");
		}
		if (const auto text = setting.is_string() ? setting.get<std::string>() : setting.dump();
		    !text.empty()) {
			// In front: a variable named here wins over the setting that stands for it.
			file.variables.insert(file.variables.begin(), {variable, text});
		}
	}
	return true;
}

bool AddArguments(std::string_view name, const Json& value, std::vector<std::string>& arguments,
                  File& file) {
	if (!value.is_array()) {
		return Fail(file, name, "must be a list in []");
	}
	for (const auto& argument: value) {
		if (!argument.is_string()) {
			return Fail(file, name, "must hold texts in quotes");
		}
		arguments.push_back(argument.get<std::string>());
	}
	return true;
}

// The keys of one group; prefix is its name with a dot, or empty.
bool AddGroup(const Json& group, const std::string& prefix, std::vector<std::string>& arguments,
              File& file) {
	for (const auto& [key, value]: group.items()) {
		const auto name = prefix + key;
		if (name == "version" || name == "launcher" || value == "") {
			continue;
		}
		if (name == "environment") {
			if (!AddEnvironment(name, value, file)) {
				return false;
			}
			continue;
		}
		if (name == "arguments") {
			if (!AddArguments(name, value, arguments, file)) {
				return false;
			}
			continue;
		}
		if (name == "controller.keymap") {
			if (!AddKeymap(name, value, file)) {
				return false;
			}
			continue;
		}
		if (name == "shaders.pauseOnCompile.mode") {
			if (!AddPauseMode(name, value, file)) {
				return false;
			}
			continue;
		}
		bool known    = false;
		bool is_group = false;
		for (const auto& entry: KEYS) {
			if (entry.name == name) {
				known = true;
				if (!AddKey(entry, value, file)) {
					return false;
				}
			}
			is_group = is_group || entry.name.starts_with(name + ".");
		}
		if (is_group) {
			if (!value.is_object()) {
				return Fail(file, name, "must be a group in {}");
			}
			if (!AddGroup(value, name + ".", arguments, file)) {
				return false;
			}
		} else if (!known) {
			file.unknown.push_back(name);
		}
	}
	return true;
}

void SetVariable(const std::string& name, const std::string& value) {
	if (std::getenv(name.c_str()) != nullptr) {
		return;
	}
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	(void)_putenv_s(name.c_str(), value.c_str());
#else
	(void)setenv(name.c_str(), value.c_str(), 0);
#endif
}

} // namespace

File LoadFile(const std::filesystem::path& path) {
	std::error_code ec;
	File            file;
	file.path = std::filesystem::absolute(path, ec);

	Common::File stream;
	if (!Common::File::IsFileExisting(file.path) ||
	    !stream.Open(file.path, Common::File::Mode::Read)) {
		file.error = "cannot be read";
		return file;
	}
	const auto bytes = stream.ReadWholeBuffer();
	const auto text  = std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
	const auto json  = Json::parse(text, nullptr, false);
	if (!json.is_object()) {
		file.error = "is not valid JSON; look for a missing comma, quote or bracket, and write \\ in "
		             "paths as \\\\ or /";
		return file;
	}

	std::vector<std::string> arguments;
	if (!AddGroup(json, "", arguments, file)) {
		return file;
	}
	if (!arguments.empty()) { // Last, so they win over the other settings.
		file.settings.push_back({"arguments", std::move(arguments)});
	}
	for (const auto& [name, value]: file.variables) {
		SetVariable(name, value);
	}
	return file;
}

} // namespace Config
