#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"

#include "common/assert.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"

#include <algorithm>
#include <cstdlib>

namespace Libs::Graphics {
namespace {

constexpr uint32_t   DescriptorHeapCount = 2048;
constexpr std::array DescriptorPoolSizes = {
    vk::DescriptorPoolSize {vk::DescriptorType::eStorageBuffer, 32768},
    vk::DescriptorPoolSize {vk::DescriptorType::eUniformBuffer, 16384},
    vk::DescriptorPoolSize {vk::DescriptorType::eSampledImage, 65536},
    vk::DescriptorPoolSize {vk::DescriptorType::eStorageImage, 4096},
    vk::DescriptorPoolSize {vk::DescriptorType::eSampler, 8192},
};

// KYTY_REUSE_SETS=0 allocates every set anew and resets the pools, as before.
const bool g_reuse_sets = [] {
	const char* value = std::getenv("KYTY_REUSE_SETS");
	return value == nullptr || value[0] != '0';
}();

} // namespace

DescriptorHeap::DescriptorHeap(GraphicContext& graphics, MasterSemaphore& master_semaphore)
    : m_graphics(graphics), m_master_semaphore(master_semaphore) {
	CreateDescriptorPool();
}

DescriptorHeap::~DescriptorHeap() {
	m_graphics.device.destroyDescriptorPool(m_current_pool, nullptr);
	for (const auto pool: m_full_pools) {
		m_graphics.device.destroyDescriptorPool(pool, nullptr);
	}
	for (const auto& [pool, tick]: m_pending_pools) {
		m_master_semaphore.Wait(tick);
		m_graphics.device.destroyDescriptorPool(pool, nullptr);
	}
}

vk::DescriptorSet DescriptorHeap::Use(Batch& batch, vk::DescriptorSet set) {
	if (g_reuse_sets) [[likely]] {
		batch.used.emplace_back(set, m_master_semaphore.CurrentTick());
	}
	return set;
}

vk::DescriptorSet DescriptorHeap::UseAgain(Batch& batch) {
	if (batch.used.empty() || !m_master_semaphore.IsFree(batch.used.front().second)) {
		return nullptr;
	}
	const auto set = batch.used.front().first;
	batch.used.pop_front();
	return Use(batch, set);
}

vk::DescriptorSet DescriptorHeap::Commit(vk::DescriptorSetLayout layout) {
	KYTY_PROFILER_FUNCTION();
	auto& batch = m_sets[layout];
	if (const auto set = UseAgain(batch); set) [[likely]] {
		return set;
	}
	if (batch.size != 0) {
		return Use(batch, batch.sets[--batch.size]);
	}
	if (!batch.used.empty()) {
		m_master_semaphore.Refresh();
		if (const auto set = UseAgain(batch); set) {
			return set;
		}
	}

	std::array<vk::DescriptorSetLayout, DescriptorSetBatch> layouts;
	layouts.fill(layout);
	vk::DescriptorSetAllocateInfo allocate {};
	allocate.descriptorPool     = m_current_pool;
	// Most layouts need a few sets only, and keep them.
	allocate.descriptorSetCount =
	    g_reuse_sets ? std::clamp<uint32_t>(static_cast<uint32_t>(batch.used.size()), 1u, DescriptorSetBatch)
	                 : DescriptorSetBatch;
	allocate.pSetLayouts        = layouts.data();
	const auto result = m_graphics.device.allocateDescriptorSets(&allocate, batch.sets.data());
	if (result == vk::Result::eSuccess) {
		batch.size = allocate.descriptorSetCount;
		return Use(batch, batch.sets[--batch.size]);
	}
	EXIT_IF(result != vk::Result::eErrorOutOfPoolMemory &&
	        result != vk::Result::eErrorFragmentedPool);

	// A failed multi-set allocation can leave a pool unable to allocate even one set until it is
	// reset, so the rest of this pool and a fresh one are filled one set per call.
	const auto fill = [&](Batch& target) {
		while (target.size < DescriptorSetBatch &&
		       m_graphics.device.allocateDescriptorSets(&allocate, &target.sets[target.size]) ==
		           vk::Result::eSuccess) {
			target.size++;
		}
		return target.size != 0;
	};
	allocate.descriptorSetCount = 1;
	if (fill(batch)) {
		return Use(batch, batch.sets[--batch.size]);
	}

	m_full_pools.push_back(m_current_pool);
	const bool starts_over = !g_reuse_sets || m_full_pools.size() >= MaxPools;
	if (starts_over) {
		for (const auto pool: m_full_pools) {
			m_pending_pools.emplace_back(pool, m_master_semaphore.CurrentTick());
		}
		m_full_pools.clear();
	}
	m_master_semaphore.Refresh();
	if (!m_pending_pools.empty() && m_master_semaphore.IsFree(m_pending_pools.front().second)) {
		m_current_pool = m_pending_pools.front().first;
		m_pending_pools.pop_front();
		const CommandRecorder::FinishedWork finished;
		EXIT_IF(m_graphics.device.resetDescriptorPool(m_current_pool, {}) != vk::Result::eSuccess);
	} else {
		CreateDescriptorPool();
	}

	if (starts_over) {
		m_sets.clear();
	}
	auto& fresh_batch       = m_sets[layout];
	allocate.descriptorPool = m_current_pool;
	EXIT_IF(!fill(fresh_batch));
	return Use(fresh_batch, fresh_batch.sets[--fresh_batch.size]);
}

void DescriptorHeap::CreateDescriptorPool() {
	vk::DescriptorPoolCreateInfo create {};
	create.maxSets       = DescriptorHeapCount;
	create.poolSizeCount = static_cast<uint32_t>(DescriptorPoolSizes.size());
	create.pPoolSizes    = DescriptorPoolSizes.data();
	EXIT_IF(m_graphics.device.createDescriptorPool(&create, nullptr, &m_current_pool) !=
	        vk::Result::eSuccess);
}

} // namespace Libs::Graphics
