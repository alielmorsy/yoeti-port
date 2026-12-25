#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_DISPATCHFAST_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_DISPATCHFAST_H_

#include <cstdlib>

namespace Libs::Graphics {

// The short ways of dispatches. KYTY_DISPATCH_FAST=0 at start takes the long ones instead.
inline const bool g_dispatch_fast = [] {
	const char* value = std::getenv("KYTY_DISPATCH_FAST");
	return value == nullptr || value[0] != '0';
}();

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_DISPATCHFAST_H_
