#ifndef KYTY_COMMON_CONFIG_FILE_H_
#define KYTY_COMMON_CONFIG_FILE_H_

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace Config {

// config.json, see docs/config.md. Its settings are kept as the command line options they stand for,
// so both are checked by the same code.
struct File {
	struct Setting {
		std::string              key; // Full name, for messages: "display.width".
		std::vector<std::string> arguments;
	};

	std::filesystem::path                            path;
	std::vector<Setting>                             settings;
	std::vector<std::pair<std::string, std::string>> variables;
	std::vector<std::string>                         unknown; // Full names of keys without a meaning.
	std::string                                      error;   // Empty if the file is usable.
};

// Reads the file and sets the KYTY_* variables it names, except those the environment has already.
File LoadFile(const std::filesystem::path& path);

} // namespace Config

#endif /* KYTY_COMMON_CONFIG_FILE_H_ */
