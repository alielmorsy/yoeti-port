#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_ACTIVEVALUEFORWARDING_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_ACTIVEVALUEFORWARDING_H_

#include "graphics/shader/recompiler/ir/ShaderIR.h"

namespace Libs::Graphics::ShaderRecompiler::IR {

// Every VGPR write selects between the new and the old value by EXEC. A value that a lane only
// uses while it is active needs no such select: this pass finds the predicates each use depends on
// and forwards the selected value past the selects they decide.
void ForwardActiveValues(Program& program);

} // namespace Libs::Graphics::ShaderRecompiler::IR

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_ACTIVEVALUEFORWARDING_H_ */
