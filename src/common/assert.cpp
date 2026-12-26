#include "common/assert.h"

#include "common/subsystems.h"
#include "kytyGitVersion.h"

#include <cstdio>
#include <cstdlib>
#include <fmt/format.h>

namespace Common {

thread_local bool             t_checks_throw    = false;
thread_local const CheckNote* CheckNote::t_last = nullptr;

std::string CheckNote::All() {
	std::string text;
	for (const auto* note = t_last; note != nullptr; note = note->m_outer) {
		text += note->m_text(note->m_data) + "\n";
	}
	return text;
}

[[noreturn]] static void DbgReport(const char* title, std::string_view text, const char* file,
                                   int line) {
	if (t_checks_throw) {
		throw CheckFailed {file, line};
	}
	Log::WriteToConsoleAndLog(fmt::format("--- Build ---\n{}\n{}\n{}\n{} in {}:{}\n", KYTY_BUILD_LABEL,
	                                      title, text, CheckNote::All(), file, line));
	Subsystems::EmergencyShutdownActive();
	std::fflush(nullptr);
	std::_Exit(321);
}

void DbgExitIfHandler(const char* expr, const char* file, int line) {
	DbgReport("--- Fatal Error ---", fmt::format("Error: condition ({}) is true", expr), file,
	          line);
}

void DbgNotImplementedHandler(const char* expr, const char* file, int line) {
	DbgReport("--- Fatal Error ---", fmt::format("Not implemented ({})", expr), file, line);
}

void DbgExitHandler(const char* file, int line, std::string_view text) {
	DbgReport("--- Error ---", text, file, line);
}

} // namespace Common
