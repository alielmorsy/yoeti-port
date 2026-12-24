#pragma once

#include "graphics/shader/recompiler/ir/Block.h"

namespace Libs::Graphics::ShaderRecompiler::IR {

// Whether every lane ends with the same values and writes however the lanes of a wave are grouped.
// Expects a program without operations between lanes other than branch votes. A vote is fine if all
// lanes agree on it, or if a lane that votes no gets nothing out of the code the vote runs: it writes
// nothing there and arrives at the skip target with the values it would have had by skipping.
bool LanesIgnoreGrouping(const BlockList& blocks);

} // namespace Libs::Graphics::ShaderRecompiler::IR
