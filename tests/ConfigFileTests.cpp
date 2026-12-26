// Runs the emulator's own command line code, with the game start replaced.
#define wmain KytyMain
#define main KytyMain
#include "main.cpp"
#undef main
#undef wmain

#include <fstream>
#include <gtest/gtest.h>
#include <optional>

#ifdef _MSC_VER
#pragma init_seg(user) // main.cpp chose an earlier one.
#endif

namespace {

std::optional<Emulator::RunOptions> g_run;

// As the emulator's static initializers read theirs.
const bool g_early = std::getenv("KYTY_TEST_EARLY") != nullptr;

void SetVariable(const char* name, const char* value) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	_putenv_s(name, value);
#else
	*value != '\0' ? setenv(name, value, 1) : unsetenv(name);
#endif
}

std::string Variable(const char* name) {
	const char* value = std::getenv(name);
	return value != nullptr ? value : "";
}

class ConfigFile: public testing::Test {
protected:
	void SetUp() override {
		std::filesystem::remove_all(m_root);
		AddFile("game/eboot.bin");
		std::filesystem::current_path(m_root);
		for (const char* name: {"KYTY_ASYNC_COMPUTE", "KYTY_SHADER_THREADS", "KYTY_READ_AHEAD",
		                        "KYTY_AUTO_PAUSE_WAIT_WORDS", "KYTY_AUTO_PAUSE_DRAW_WORDS",
		                        "KYTY_AUTO_PAUSE_SUM_WORDS", "KYTY_AUTO_PAUSE_SKIP",
		                        "KYTY_ASYNC_SKIP_NONPAUSING", "KYTY_PERF_LOG", "KYTY_LAZY_LRU"}) {
			SetVariable(name, "");
		}
	}
	void TearDown() override {
		std::filesystem::current_path(m_start);
		std::filesystem::remove_all(m_root);
	}

	void AddFile(const std::filesystem::path& name, std::string_view text = "") {
		std::filesystem::create_directories((m_root / name).parent_path());
		std::ofstream(m_root / name, std::ios::binary) << text;
	}

	// The exit code; the options are in g_run if the game would have started.
	int Launch(const std::vector<std::string>& args = {}) {
		g_run.reset();
		LoadConfig(args);
		testing::internal::CaptureStdout();
		const int code = Main(args);
		m_output       = testing::internal::GetCapturedStdout();
		return code;
	}
	int LaunchWith(std::string_view config, const std::vector<std::string>& args = {}) {
		AddFile("config.json", config);
		return Launch(args);
	}
	bool Printed(std::string_view text) const { return m_output.find(text) != std::string::npos; }

	const std::filesystem::path m_start = std::filesystem::current_path();
	const std::filesystem::path m_root =
	    std::filesystem::temp_directory_path() / "kyty_config_file_tests";
	std::string m_output;
};

TEST(ConfigFileEarly, VariablesAreSetBeforeStaticInitializers) {
	if (!std::filesystem::exists("config.json")) {
		GTEST_SKIP() << "needs the working directory of the CMake test";
	}
	EXPECT_TRUE(g_early);
}

TEST_F(ConfigFile, FullExample) {
	AddFile("game_patch.json", "{}");
	ASSERT_EQ(LaunchWith(R"({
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
  "launcher": { "anything": [1, 2] }
})"),
	          0);
	EXPECT_EQ(m_output, "");
	ASSERT_TRUE(g_run.has_value());
	const auto& config = g_run->config;
	EXPECT_TRUE(std::filesystem::equivalent(g_run->app0_dir, m_root / "game"));
	EXPECT_TRUE(std::filesystem::equivalent(g_run->game_patch, m_root / "game_patch.json"));
	EXPECT_EQ(g_run->elf, "/app0/eboot.bin");
	EXPECT_EQ(config.screen_width, 2560u);
	EXPECT_EQ(config.gpu_index, -1);
	EXPECT_TRUE(config.fullscreen_enabled && config.fsr3_to_dlss && config.native_rt);
	EXPECT_TRUE(config.skip_notice_screen && !config.splash_enabled && config.trophy_enabled);
	EXPECT_TRUE(config.auto_pause_on_compile && !config.hdr_enabled);
	EXPECT_EQ(config.keymap, (Config::Keymap {"Square=Mouse:Left", "Pad:Square=West", "MouseLook=On"}));
	EXPECT_EQ(Variable("KYTY_ASYNC_COMPUTE"), "0");
	EXPECT_EQ(Variable("KYTY_SHADER_THREADS"), "8");
	EXPECT_EQ(Variable("KYTY_READ_AHEAD"), "1");
	EXPECT_EQ(Variable("KYTY_AUTO_PAUSE_WAIT_WORDS"), "90000");
	EXPECT_EQ(Variable("KYTY_AUTO_PAUSE_DRAW_WORDS"), "90000");
	EXPECT_EQ(Variable("KYTY_AUTO_PAUSE_SUM_WORDS"), "270000");
	EXPECT_EQ(Variable("KYTY_AUTO_PAUSE_SKIP"), "1");
	EXPECT_EQ(Variable("KYTY_ASYNC_SKIP_NONPAUSING"), "1");
	EXPECT_EQ(Variable("KYTY_PERF_LOG"), "0");
}

TEST_F(ConfigFile, LaterSourcesWin) {
	AddFile("other/eboot.bin");
	AddFile("other.json", "{}");
	SetVariable("KYTY_SHADER_THREADS", "3");
	// The file's own game and patch are gone, which only matters without the command line's.
	const std::string_view config = R"({
		"game": { "folder": "gone", "patch": "gone.json", "addContentFolder": "add" },
		"display": { "width": 1920, "height": 1080, "fullscreen": true },
		"trophies": { "notifications": false },
		"shaders": { "threads": 8, "readAhead": true },
		"environment": { "KYTY_READ_AHEAD": 2, "KYTY_LAZY_LRU": "0" },
		"arguments": ["--screen-height", "1200", "--vr"] })";
	ASSERT_EQ(LaunchWith(config, {"--game", "other", "--game-patch", "other.json", "--addcont-dir",
	                              "mine", "--screen-width", "800", "--no-fullscreen",
	                              "--trophy-notifications"}),
	          0);
	ASSERT_TRUE(g_run.has_value());
	EXPECT_EQ(g_run->app0_dir, "other");
	EXPECT_EQ(g_run->game_patch, "other.json");
	EXPECT_EQ(g_run->addcont_dir, "mine");
	EXPECT_EQ(g_run->config.screen_width, 800u);
	EXPECT_EQ(g_run->config.screen_height, 1200u);
	EXPECT_EQ(g_run->config.vblank_frequency, 60u);
	EXPECT_TRUE(!g_run->config.fullscreen_enabled && g_run->config.vr_enabled);
	EXPECT_TRUE(g_run->config.trophy_enabled);
	EXPECT_EQ(Variable("KYTY_SHADER_THREADS"), "3");
	EXPECT_EQ(Variable("KYTY_READ_AHEAD"), "2");
	EXPECT_EQ(Variable("KYTY_LAZY_LRU"), "0");

	EXPECT_EQ(Launch(), 1);
	EXPECT_TRUE(Printed("wrong value for game.folder"));
	// A guest program's arguments are not the emulator's.
	EXPECT_EQ(Launch({"--game", "other", "--game-patch", "other.json", "--guest-exec",
	                  "/app0/b.elf", "--config", "x"}),
	          0);
	ASSERT_TRUE(g_run.has_value());
	EXPECT_EQ(g_run->elf, "/app0/b.elf");
	EXPECT_EQ(g_run->config.guest_arguments, (std::vector<std::string> {"--config", "x"}));
}

TEST_F(ConfigFile, EveryFlagCanBeUndone) {
	for (const auto& flag: FLAGS) {
		const std::string name(flag.name);
		const auto opposite = flag.value ? "--no-" + name.substr(2) : "--" + name.substr(5);
		ASSERT_EQ(Launch({name, opposite}), 0) << name;
		EXPECT_EQ(g_run->config.*flag.field, !flag.value) << name;
	}
	EXPECT_EQ(Launch({"--no-screen-width"}), 1);
}

TEST_F(ConfigFile, RelativePathsCountFromTheFile) {
	AddFile("there/games/yotei/eboot.bin");
	AddFile("there/dlss/nvngx_dlss.dll");
	AddFile("there/amd_fidelityfx_loader_vk.dll");
	AddFile("there/settings.json", R"({ "game": { "folder": "games/yotei" },
		"log": { "file": "logs/a.txt" }, "arguments": ["--shader-log-folder", "s"] })");
	const std::vector<std::string> args {"--config", "there/settings.json"};
	ASSERT_EQ(Launch(args), 0);
	const auto there = std::filesystem::absolute("there");
	EXPECT_EQ(g_run->app0_dir, there / "games/yotei");
	EXPECT_EQ(g_run->config.printf_output_file, there / "logs/a.txt");
	EXPECT_EQ(g_run->config.shader_log_folder, there / "s");
	EXPECT_EQ(g_run->config.dlss_folder, there / "dlss");
	EXPECT_EQ(g_run->config.fsr_folder, there);

	AddFile("there/settings.json", R"({ "upscaling": { "dlss": { "folder": "mine" } } })");
	EXPECT_EQ(Launch(args), 1) << "no game beside that file";
	AddFile("there/game/eboot.bin");
	ASSERT_EQ(Launch(args), 0);
	EXPECT_EQ(g_run->app0_dir, there / "game");
	EXPECT_EQ(g_run->config.dlss_folder, there / "mine");
}

TEST_F(ConfigFile, StartsWithoutArguments) {
	EXPECT_EQ(Launch(), 0);
	ASSERT_TRUE(g_run.has_value());
	EXPECT_EQ(g_run->app0_dir, "game");
	std::filesystem::remove(m_root / "game/eboot.bin");
	EXPECT_EQ(Launch(), 0);
	EXPECT_FALSE(g_run.has_value());
	EXPECT_TRUE(Printed("Options:"));
	EXPECT_EQ(LaunchWith(R"({ "game": { "folder": "game" } })"), 1);
	EXPECT_TRUE(Printed("eboot.bin") && Printed("game.folder"));
	EXPECT_EQ(Launch({"--config", "gone.json"}), 1);
	EXPECT_TRUE(Printed("gone.json: cannot be read"));
}

TEST_F(ConfigFile, UnknownKeysWarn) {
	EXPECT_EQ(LaunchWith(R"({ "future": { "a": 1 }, "display": { "Width": 5, "height": 900 } })"), 0);
	ASSERT_TRUE(g_run.has_value());
	EXPECT_TRUE(Printed("future, display.Width"));
	EXPECT_EQ(g_run->config.screen_width, 1280u);
	EXPECT_EQ(g_run->config.screen_height, 900u);
}

TEST_F(ConfigFile, WrongValuesNameTheKey) {
	const std::pair<const char*, const char*> cases[] = {
	    {R"({ "display": { "width": "wide" } })", "display.width"},
	    {R"({ "display": { "width": 0 } })", "display.width"},
	    {R"({ "display": { "width": 1.5 } })", "display.width"},
	    {R"({ "display": { "fullscreen": 1 } })", "display.fullscreen"},
	    {R"({ "display": { "presentMode": "Fast" } })", "display.presentMode"},
	    {R"({ "display": 5 })", "display must"},
	    {R"({ "game": { "patch": "gone.json" } })", "game.patch"},
	    {R"({ "upscaling": { "dlss": { "preset": "Z" } } })", "upscaling.dlss.preset"},
	    {R"({ "shaders": { "threads": -1 } })", "shaders.threads"},
	    {R"({ "shaders": { "pauseOnCompile": { "mode": "on" } } })", "shaders.pauseOnCompile.mode"},
	    {R"({ "controller": { "keymap": { "Cross": 3 } } })", "controller.keymap.Cross"},
	    {R"({ "environment": { "PATH": "x" } })", "environment.PATH"},
	    {R"({ "arguments": ["--no-such-option", "1"] })", "arguments"},
	    {R"({ "arguments": "--vr" })", "arguments"},
	    {R"({ "display": )", "not valid JSON"},
	    {R"([])", "not valid JSON"},
	};
	for (const auto& [config, text]: cases) {
		EXPECT_EQ(LaunchWith(config), 1) << config;
		EXPECT_FALSE(g_run.has_value()) << config;
		EXPECT_TRUE(Printed(text)) << config << m_output;
		EXPECT_FALSE(Printed("Options:")) << config;
	}
}

TEST_F(ConfigFile, PauseOnCompile) {
	const auto pause = [this](const char* mode, const std::vector<std::string>& args) {
		EXPECT_EQ(LaunchWith(fmt::format(R"({{ "shaders": {{ "pauseOnCompile": {{ "mode": "{}" }} }} }})",
		                                 mode),
		                     args),
		          0);
		return g_run->config.auto_pause_on_compile      ? "auto"
		       : g_run->config.pause_on_compile_enabled ? "always"
		                                                : "never";
	};
	EXPECT_STREQ(pause("", {}), "never");
	EXPECT_STREQ(pause("auto", {}), "auto");
	EXPECT_STREQ(pause("always", {}), "always");
	EXPECT_STREQ(pause("never", {}), "never");
	EXPECT_STREQ(pause("auto", {"--pause-on-compile"}), "always");
	EXPECT_STREQ(pause("always", {"--auto-pause-on-compile"}), "auto");
	EXPECT_STREQ(pause("never", {"--auto-pause-on-compile", "--pause-on-compile"}), "auto");
	EXPECT_STREQ(pause("auto", {"--no-pause-on-compile"}), "never");
	EXPECT_STREQ(pause("auto", {"--no-auto-pause-on-compile"}), "never");
	EXPECT_STREQ(pause("always", {"--no-pause-on-compile"}), "never");
}

} // namespace

namespace Emulator {
void Run(const RunOptions& options) {
	g_run = options;
}
} // namespace Emulator

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
