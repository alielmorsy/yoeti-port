#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SRTWALKER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SRTWALKER_H_

#include "common/abi.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <array>
#include <span>

namespace Libs::Graphics::ShaderRecompiler::IR {

using SrtMemoryReader = bool (*)(void* userdata, uint64_t address, std::span<uint32_t> values);

// Image descriptors at base + first + k * step, k < count, within size bytes that a sampled
// root selects by GPU-computed byte offset. The host keeps them resident instead of
// materializing them.
struct ImageHeapRequest {
	uint64_t             base  = 0;
	uint64_t             size  = 0;
	uint64_t             step  = 0;
	uint64_t             first = 0;
	uint64_t             count = 0;
	const ImageResource* root  = nullptr;
};

struct ImageHeapView {
	uint64_t                         slots      = 0; // Device address of one slot per heap dword.
	uint32_t                         slot_count = 0; // Keys past it select a trailing null slot.
	std::span<const DescriptorValue> kinds; // One representative descriptor per kind.
};

class ImageHeapSource {
public:
	// False when the host does not keep the table resident.
	virtual bool Acquire(const ImageHeapRequest& request, ImageHeapView& view) = 0;

protected:
	~ImageHeapSource() = default;
};

// Completes the running walker's load of address at rip without touching the page. Returns its
// value, or SrtLoadUnserved when the load has to be made.
using SrtLoadServer = uint64_t KYTY_SYSV_ABI (*)(uint64_t rip, uint64_t address);
inline constexpr uint64_t SrtLoadUnserved = UINT64_MAX;
// Neither the guest nor the host maps anything below this address: loads there read zero.
inline constexpr uint64_t SrtNullPageEnd = 0x10000;

// As page_watchers, sends every load to serve_load, which must then serve it.
inline const void* const SrtServeAll = reinterpret_cast<const void*>(uintptr_t {1});

struct SrtRuntime {
	std::span<const uint32_t> user_data;
	uint64_t                  shader_base                = 0;
	void*                     userdata                   = nullptr;
	SrtMemoryReader           read_specialization_memory = nullptr;
	std::span<const uint32_t> workgroup_counts;
	uint64_t                  indirect_args_address = 0;
	// Of indirect arguments that count threads: what makes groups of them.
	std::array<uint32_t, 3>   indirect_group_size {1, 1, 1};
	ImageHeapSource*          image_heap            = nullptr;
	// Whether binding a buffer range is harmless even if the shader never reaches it. Without it,
	// zero-tested values are read (SrtLoadZeroTest).
	bool (*can_bind_unreached)(uint64_t address, uint64_t size, bool written) = nullptr;
	// PageManager::Watchers. With it, loads of null and from pages that trap reads go to serve_load;
	// without it every load is made, and the exception handler completes those that trap.
	const void*   page_watchers = nullptr;
	SrtLoadServer serve_load    = nullptr;
};

class SrtReadCapture {
public:
	SrtReadCapture(SrtRuntime source, std::vector<std::pair<uint64_t, uint64_t>>& ranges):
	    m_source(source), m_ranges(ranges) {}
	SrtRuntime ObservedRuntime();

private:
	static bool Read(void* userdata, uint64_t address, std::span<uint32_t> values);

	SrtRuntime                                  m_source;
	std::vector<std::pair<uint64_t, uint64_t>>& m_ranges;
};

// Reads of GPU-written words the host needs for shader inputs. They wait for the GPU, except in a
// probe (ProbeResources), which lists the ranges and goes on with zeros.
struct SrtReadbacks {
	bool                                        needed  = false; // A read had to wait since the last reset.
	std::vector<std::pair<uint64_t, uint64_t>>* missing = nullptr; // Only during a probe.
	uint32_t uses = 0; // Diagnostics: SrtLoadUse bits of the walker's loads the last probe missed.
};
inline thread_local SrtReadbacks t_srt_readbacks;
// To call before reading GPU-written bytes. True in a probe: they count as zero then.
bool MissSrtRead(uint64_t address, uint64_t size);

enum class RuntimeValueType { Any, Integer, ImmutableInteger };

bool ValidateRuntimeValue(const ResourcePlan& program, Value value,
                          RuntimeValueType type = RuntimeValueType::Any);
// Uniform across a compute wave, including values derived from its workgroup ID.
// This does not imply that the host can evaluate the value.
bool ValidateWaveUniformValue(const ResourcePlan& program, Value value);
// Compiles the plan's x86 walker. Without values it walks the plan's resources; otherwise it
// only evaluates the values, with every block reachable.
void CompileSrtWalker(ResourcePlan& plan, std::span<const Value> values = {});
// Runs the walker. flat receives the scalar reads of reachable blocks and reads, when non-null,
// one DWORD range per guest load. False when a reachable read is unknown. gpu_words, when
// non-null, lets DeferSrtWalkerLoad leave words to the GPU.
bool WalkSrt(const ResourcePlan& plan, const SrtRuntime& runtime, std::vector<uint32_t>& flat,
             std::vector<std::pair<uint64_t, uint64_t>>* reads,
             std::vector<std::pair<uint32_t, uint64_t>>* gpu_words = nullptr);
// Results of the last walk; false when unknown.
bool WalkedValue(const ResourcePlan& plan, Value value, uint32_t& result);
bool WalkedDescriptor(const ResourcePlan& plan, uint32_t source, DescriptorValue& result);
bool WalkedActive(const ResourcePlan& plan, uint32_t source);
bool WalkedImageActive(const ResourcePlan& plan, uint32_t image);
// Length of the guest load at rip if it belongs to the walker running on this thread, else 0.
// The exception handler completes such a load from the backing, else as a zero read.
uint32_t SrtWalkerLoadLength(uint64_t rip);
// Leaves the running walker's load of address at rip to the GPU, and returns true, if nothing on
// the host uses its value or conditions only test it for zero against values the host cannot know.
// The load must then complete with a nonzero value, for which the walk follows both successors.
// WalkSrt walks again with the real value if a buffer that activates must not be bound unproven.
// only: sorted flattened words; other loads and zero tests are not left out.
bool DeferSrtWalkerLoad(uint64_t rip, uint64_t address, const std::vector<uint32_t>* only = nullptr);
// Whether this thread's last walk left such a zero-tested value to the GPU, so the shader may do
// nothing at all.
bool LastWalkAssumedNonzero();
// Makes the results of a walk another thread did count as this thread's last walk, one that left
// nothing to the GPU.
void SetLastWalk(const ResourcePlan& plan);
// Diagnostics: the shader of this thread's last walk, and why the host needs its load at rip.
enum SrtLoadUse : uint32_t {
	SrtLoadPointer    = 1u << 0u,
	SrtLoadCondition  = 1u << 1u,
	SrtLoadDescriptor = 1u << 2u,
	SrtLoadSelector   = 1u << 3u,
	SrtLoadComputed   = 1u << 4u, // Arithmetic into a flattened word.
	SrtLoadZeroTest   = 1u << 5u, // Only whether it is zero decides a condition.
};
uint64_t LastWalkedShader();
uint32_t SrtWalkerLoadUses(uint64_t rip);

// Nonnegative affine coefficients: element zero is constant, remaining elements are
// caller-selected leaves. Runtime range proofs must additionally exclude U32 wrap.
template <size_t Size>
std::optional<std::array<uint64_t, Size>> AffineIndex(
    Value value, const auto& resolve, const auto& leaf, uint32_t depth = 0) {
	value = resolve(value);
	if (depth > 32u || value.GetType() != Type::U32) return {};
	std::array<uint64_t, Size> result {};
	if (value.IsImmediate()) {
		result[0] = value.U32();
		return result;
	}
	if (const auto index = leaf(value)) {
		result[*index] = 1u;
		return result;
	}
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) return {};
	const auto op = inst->GetOpcode();
	if (op != ValueOpcode::IAdd32 && op != ValueOpcode::IMul32 &&
	    op != ValueOpcode::ShiftLeftLogical32) return {};
	auto left = AffineIndex<Size>(inst->Arg(0), resolve, leaf, depth + 1u);
	auto right = AffineIndex<Size>(inst->Arg(1), resolve, leaf, depth + 1u);
	if (!left || !right) return {};
	const auto constant = [](const auto& coefficients) {
		return std::ranges::all_of(std::span(coefficients).subspan(1u),
		                          [](uint64_t coefficient) { return coefficient == 0u; });
	};
	if (op == ValueOpcode::IMul32 && !constant(*right)) std::swap(left, right);
	if (op != ValueOpcode::IAdd32 && !constant(*right)) return {};
	if (op == ValueOpcode::ShiftLeftLogical32) {
		if ((*right)[0] >= 32u) return {};
		(*right)[0] = uint64_t {1} << (*right)[0];
	}
	for (size_t index = 0; index < Size; ++index) {
		(*left)[index] = op == ValueOpcode::IAdd32
		    ? (*left)[index] + (*right)[index] : (*left)[index] * (*right)[0];
		if ((*left)[index] > UINT32_MAX) return {};
	}
	return left;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SRTWALKER_H_ */
