#ifndef KYTY_COMMON_ASSERT_H_
#define KYTY_COMMON_ASSERT_H_

#include "common/common.h"
#include "common/logging/log.h"

#include <optional>
#include <string_view>
#include <utility>

namespace Common {

// Set on a thread whose work can be given up: a check that fails there throws CheckFailed instead of
// ending the emulator.
struct CheckFailed {
	const char* file = "";
	int         line = 0;
};
extern thread_local bool t_checks_throw;

// Runs fn, which must not hold on to anything when a check in it fails, and gives that check. For what
// the guest may get wrong without harm.
template <typename Fn>
std::optional<CheckFailed> FailedCheck(Fn&& fn) {
	const bool                 last = std::exchange(t_checks_throw, true);
	std::optional<CheckFailed> failed;
	try {
		fn();
	} catch (const CheckFailed& check) {
		failed = check;
	}
	t_checks_throw = last;
	return failed;
}

[[noreturn]] void DbgExitHandler(char const* file, int line, std::string_view text);
[[noreturn]] void DbgExitIfHandler(char const* expr, char const* file, int line);
[[noreturn]] void DbgNotImplementedHandler(char const* expr, char const* file, int line);

} // namespace Common

#ifndef KYTY_FINAL
#define EXIT_IF(x) ((x) ? Common::DbgExitIfHandler(#x, __FILE__, __LINE__) : (void)0)
#else
#define EXIT_IF(x) ((void)(false && (x)))
#endif
#define EXIT(...) Common::DbgExitHandler(__FILE__, __LINE__, ::fmt::sprintf(__VA_ARGS__))
#define EXIT_NOT_IMPLEMENTED(x)                                                                    \
	((x) ? Common::DbgNotImplementedHandler(#x, __FILE__, __LINE__) : (void)0)

#endif /* KYTY_COMMON_ASSERT_H_ */
