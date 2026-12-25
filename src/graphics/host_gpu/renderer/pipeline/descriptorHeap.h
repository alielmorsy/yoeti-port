#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORHEAP_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORHEAP_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <deque>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
class MasterSemaphore;

class DescriptorHeap {
public:
	DescriptorHeap(GraphicContext& graphics, MasterSemaphore& master_semaphore);
	~DescriptorHeap();
	KYTY_CLASS_NO_COPY(DescriptorHeap);

	// A set for the work that is being recorded. Its contents are undefined.
	[[nodiscard]] vk::DescriptorSet Commit(vk::DescriptorSetLayout layout);

private:
	static constexpr uint32_t DescriptorSetBatch = 32;
	// Sets are used again once the GPU is done with them. A layout that is no longer used keeps its
	// sets, so this many pools are the most before all start over.
	static constexpr size_t   MaxPools           = 12;

	struct Batch {
		std::array<vk::DescriptorSet, DescriptorSetBatch> sets {};
		uint32_t                                          size = 0;
		// Sets handed out, the oldest first, with the tick they were used in.
		std::deque<std::pair<vk::DescriptorSet, uint64_t>> used;
	};

	[[nodiscard]] vk::DescriptorSet Use(Batch& batch, vk::DescriptorSet set);
	// The oldest set of the layout if the GPU is done with it, else null.
	[[nodiscard]] vk::DescriptorSet UseAgain(Batch& batch);
	void CreateDescriptorPool();

	GraphicContext&                                     m_graphics;
	MasterSemaphore&                                    m_master_semaphore;
	vk::DescriptorPool                                  m_current_pool = nullptr;
	std::vector<vk::DescriptorPool>                     m_full_pools; // Their sets are still in use.
	std::deque<std::pair<vk::DescriptorPool, uint64_t>> m_pending_pools;
	std::unordered_map<vk::DescriptorSetLayout, Batch>  m_sets;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORHEAP_H_
