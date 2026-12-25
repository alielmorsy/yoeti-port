#include "graphics/host_gpu/renderer/commandScheduler.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <functional>
#include <optional>
#include <type_traits>

namespace Libs::Graphics {

namespace {

[[nodiscard]] bool ReadSchedulerEnvFlag(const char* name) {
	const char* value = std::getenv(name);
	return value != nullptr && value[0] != '\0' && value[0] != '0';
}

[[nodiscard]] bool ReadSchedulerEnvFlagOff(const char* name) {
	const char* value = std::getenv(name);
	return value != nullptr && value[0] == '0';
}

[[nodiscard]] vk::PipelineStageFlags2 ToStageFlags2(vk::PipelineStageFlags stage) {
	return static_cast<vk::PipelineStageFlags2>(
	    static_cast<VkPipelineStageFlags2>(static_cast<VkPipelineStageFlags>(stage)));
}

struct QueuedSubmit {
	GraphicContext*                  graphics;
	void*                            scratch; // CommandScheduler::SubmitScratch*
	SubmitInfo                       submit;
	uint64_t                         tick;
	PageManager*                     pages;
	uint64_t                         closes; // PageManager::Closes() when the commands ended.
};
static_assert(std::is_trivially_copyable_v<QueuedSubmit>);

} // namespace

// Also called by the CommandRecorder's thread.
void CommandScheduler::QueueSubmit2(const void* data, const vk::CommandBuffer* buffers,
                                    uint32_t count) {
	const auto& work = *static_cast<const QueuedSubmit*>(data);
	auto&       scratch = *static_cast<SubmitScratch*>(work.scratch);
	// Once the GPU is done, completion labels tell the guest of what it wrote.
	work.pages->FinishCloses(work.closes);

	scratch.cmd_infos.clear();
	scratch.cmd_infos.reserve(count);
	for (uint32_t i = 0; i < count; ++i) {
		if (buffers[i] != nullptr) {
			vk::CommandBufferSubmitInfo cmd_info {};
			cmd_info.commandBuffer = buffers[i];
			scratch.cmd_infos.push_back(cmd_info);
		}
	}

	scratch.wait_infos.clear();
	scratch.wait_infos.reserve(work.submit.num_wait_semaphores);
	for (uint32_t i = 0; i < work.submit.num_wait_semaphores; ++i) {
		vk::SemaphoreSubmitInfo wait_info {};
		wait_info.semaphore = work.submit.wait_semaphores[i];
		wait_info.value     = work.submit.wait_ticks[i];
		wait_info.stageMask = ToStageFlags2(work.submit.wait_stages[i]);
		scratch.wait_infos.push_back(wait_info);
	}

	scratch.signal_infos.clear();
	scratch.signal_infos.reserve(work.submit.num_signal_semaphores);
	for (uint32_t i = 0; i < work.submit.num_signal_semaphores; ++i) {
		vk::SemaphoreSubmitInfo signal_info {};
		signal_info.semaphore = work.submit.signal_semaphores[i];
		signal_info.value     = work.submit.signal_ticks[i];
		signal_info.stageMask = vk::PipelineStageFlagBits2::eAllCommands;
		scratch.signal_infos.push_back(signal_info);
	}

	vk::SubmitInfo2 submit_info {};
	submit_info.waitSemaphoreInfoCount = static_cast<uint32_t>(scratch.wait_infos.size());
	submit_info.pWaitSemaphoreInfos =
	    scratch.wait_infos.empty() ? nullptr : scratch.wait_infos.data();
	submit_info.commandBufferInfoCount = static_cast<uint32_t>(scratch.cmd_infos.size());
	submit_info.pCommandBufferInfos =
	    scratch.cmd_infos.empty() ? nullptr : scratch.cmd_infos.data();
	submit_info.signalSemaphoreInfoCount = static_cast<uint32_t>(scratch.signal_infos.size());
	submit_info.pSignalSemaphoreInfos =
	    scratch.signal_infos.empty() ? nullptr : scratch.signal_infos.data();

	vk::Result result;
	{
		Common::LockGuard lock(work.graphics->queue_mutex);
		result = work.graphics->queue.submit2(1, &submit_info, nullptr);
	}
	if (result != vk::Result::eSuccess) {
		EXIT("vkQueueSubmit2 failed: %s, tick=%" PRIu64 ", buffers=%u\n",
		     vk::to_string(result).c_str(), work.tick, count);
	}
}

static thread_local CommandScheduler* g_deferred_callback_scheduler = nullptr;

CommandScheduler::CommandPool::PoolSlot
CommandScheduler::CommandPool::CreateSlot(vk::CommandPoolCreateFlags flags) {
	EXIT_IF(m_graphics.queue_family == static_cast<uint32_t>(-1));
	PoolSlot                  slot {};
	vk::CommandPoolCreateInfo create {};
	create.queueFamilyIndex = m_graphics.queue_family;
	create.flags            = flags;
	const auto result       = m_graphics.device.createCommandPool(&create, nullptr, &slot.pool);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || slot.pool == nullptr);
	GrowSlot(slot);
	return slot;
}

void CommandScheduler::CommandPool::GrowSlot(PoolSlot& slot) {
	const auto first = slot.buffers.size();
	const auto add   = first == 0 ? InitialSlotBuffers : first;
	slot.buffers.resize(first + add);

	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = slot.pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = static_cast<uint32_t>(add);
	EXIT_IF(m_graphics.device.allocateCommandBuffers(&allocate, slot.buffers.data() + first) !=
	        vk::Result::eSuccess);
}

void CommandScheduler::CommandPool::GrowThreadPool(ThreadPool& tp) {
	const auto first = tp.buffers.size();
	tp.buffers.resize(first + GrowStep);

	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = tp.pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = static_cast<uint32_t>(GrowStep);
	EXIT_IF(m_graphics.device.allocateCommandBuffers(&allocate, tp.buffers.data() + first) !=
	        vk::Result::eSuccess);
}

CommandScheduler::CommandPool::CommandPool(GraphicContext& graphics, MasterSemaphore& master,
                                           bool use_slots, bool recorded)
    : m_graphics(graphics), m_master(master), m_use_slots(use_slots), m_recorded(recorded) {
	EXIT_IF(graphics.queue_family == static_cast<uint32_t>(-1));
	if (m_use_slots) {
		m_slots.reserve(InitialSlots);
		for (size_t i = 0; i < InitialSlots; ++i) {
			m_slots.push_back(CreateSlot(vk::CommandPoolCreateFlagBits::eTransient));
		}
		return;
	}
	vk::CommandPoolCreateInfo create {};
	create.queueFamilyIndex = graphics.queue_family;
	create.flags            = vk::CommandPoolCreateFlagBits::eTransient |
	                          vk::CommandPoolCreateFlagBits::eResetCommandBuffer;
	const auto result       = graphics.device.createCommandPool(&create, nullptr, &m_pool);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || m_pool == nullptr);
}

CommandScheduler::CommandPool::~CommandPool() {
	if (m_use_slots) {
		for (auto& slot: m_slots) {
			for (auto& tp: slot.thread_pools) {
				if (tp.pool != nullptr) {
					m_graphics.device.destroyCommandPool(tp.pool, nullptr);
				}
			}
			if (slot.pool != nullptr) {
				m_graphics.device.destroyCommandPool(slot.pool, nullptr);
			}
		}
		return;
	}
	m_graphics.device.destroyCommandPool(m_pool, nullptr);
}

size_t CommandScheduler::CommandPool::Grow() {
	const auto first = m_ticks.size();
	m_ticks.resize(first + GrowStep);
	m_buffers.resize(first + GrowStep);

	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = m_pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = static_cast<uint32_t>(GrowStep);
	EXIT_IF(m_graphics.device.allocateCommandBuffers(&allocate, m_buffers.data() + first) !=
	        vk::Result::eSuccess);
	return first;
}

void CommandScheduler::CommandPool::AdvanceFrameSlot(uint64_t submitted_tick) {
	if (!m_use_slots) {
		return;
	}
	auto& current = m_slots[m_active_slot];
	bool  used    = current.next > 0;
	if (!used) {
		for (const auto& tp: current.thread_pools) {
			if (tp.next > 0) {
				used = true;
				break;
			}
		}
	}
	if (!used) {
		return;
	}
	current.last_tick = std::max(current.last_tick, submitted_tick);

	auto       gpu_tick  = m_master.KnownGpuTick();
	const auto find_free = [this, &gpu_tick]() -> std::optional<size_t> {
		for (size_t offset = 1; offset <= m_slots.size(); ++offset) {
			const size_t candidate = (m_active_slot + offset) % m_slots.size();
			if (m_slots[candidate].last_tick == 0 || gpu_tick >= m_slots[candidate].last_tick) {
				return candidate;
			}
		}
		return std::nullopt;
	};

	auto found = find_free();
	if (!found) {
		m_master.Refresh();
		gpu_tick = m_master.KnownGpuTick();
		found    = find_free();
	}
	if (!found) {
		if (m_slots.size() < MaxSlots) {
			m_slots.push_back(CreateSlot(vk::CommandPoolCreateFlagBits::eTransient));
			found = m_slots.size() - 1;
		} else {
			// All slots are in-flight and at cap: wait for the oldest submitted slot so we
			// never leak pools or deadlock (every slot's last_tick <= submitted_tick).
			size_t   oldest_idx  = 0;
			uint64_t oldest_tick = UINT64_MAX;
			for (size_t i = 0; i < m_slots.size(); ++i) {
				if (m_slots[i].last_tick < oldest_tick) {
					oldest_tick = m_slots[i].last_tick;
					oldest_idx  = i;
				}
			}
			m_master.Wait(oldest_tick);
			found = oldest_idx;
		}
	}

	m_active_slot = *found;
	auto& next    = m_slots[m_active_slot];
	if (next.next > 0) {
		if (m_recorded) {
			CommandRecorder::ResetCommandPool(m_graphics.device, next.pool);
		} else {
			const auto reset_result =
			    m_graphics.device.resetCommandPool(next.pool, vk::CommandPoolResetFlags {});
			EXIT_NOT_IMPLEMENTED(reset_result != vk::Result::eSuccess);
		}
		next.next = 0;
	}

	for (auto& tp: next.thread_pools) {
		if (tp.pool != nullptr && tp.next > 0) {
			if (m_recorded) {
				CommandRecorder::ResetCommandPool(m_graphics.device, tp.pool);
			} else {
				const auto tp_reset =
				    m_graphics.device.resetCommandPool(tp.pool, vk::CommandPoolResetFlags {});
				EXIT_NOT_IMPLEMENTED(tp_reset != vk::Result::eSuccess);
			}
			tp.next = 0;
		}
	}
	next.last_tick = 0;
}

void CommandScheduler::CommandPool::MaybeAdvanceSlot(uint64_t submitted_tick) {
	if (m_use_slots && m_slots[m_active_slot].next >= MaxBuffersPerSlot) {
		AdvanceFrameSlot(submitted_tick);
	}
}

vk::CommandBuffer CommandScheduler::CommandPool::AcquireThreadBuffer(uint32_t thread_index) {
	EXIT_IF(!m_use_slots);
	auto& slot = m_slots[m_active_slot];
	if (thread_index >= slot.thread_pools.size()) {
		slot.thread_pools.resize(static_cast<size_t>(thread_index) + 1);
	}
	auto& tp = slot.thread_pools[thread_index];
	if (tp.pool == nullptr) {
		vk::CommandPoolCreateInfo create {};
		create.queueFamilyIndex = m_graphics.queue_family;
		create.flags            = vk::CommandPoolCreateFlagBits::eTransient;
		const auto result       = m_graphics.device.createCommandPool(&create, nullptr, &tp.pool);
		EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || tp.pool == nullptr);
	}
	if (tp.next >= tp.buffers.size()) {
		GrowThreadPool(tp);
	}
	slot.last_tick = std::max(slot.last_tick, m_master.CurrentTick());
	return tp.buffers[tp.next++];
}

vk::CommandBuffer CommandScheduler::CommandPool::Commit() {
	if (m_use_slots) {
		auto& slot = m_slots[m_active_slot];
		if (slot.next >= slot.buffers.size()) {
			GrowSlot(slot);
		}
		slot.last_tick = std::max(slot.last_tick, m_master.CurrentTick());
		return slot.buffers[slot.next++];
	}
	auto       gpu_tick = m_master.KnownGpuTick();
	const auto search   = [this, &gpu_tick](size_t begin, size_t end) -> std::optional<size_t> {
		for (size_t index = begin; index < end; ++index) {
			if (gpu_tick >= m_ticks[index]) {
				m_ticks[index] = m_master.CurrentTick();
				return index;
			}
		}
		return std::nullopt;
	};

	auto found = search(m_hint, m_ticks.size());
	if (!found) {
		m_master.Refresh();
		gpu_tick = m_master.KnownGpuTick();
		found    = search(m_hint, m_ticks.size());
	}
	if (!found) {
		found = search(0, m_hint);
	}
	if (!found) {
		found           = Grow();
		m_ticks[*found] = m_master.CurrentTick();
	}

	m_hint = (*found + 1) % m_ticks.size();
	return m_buffers[*found];
}

bool CommandScheduler::InDeferredOperation() noexcept {
	return g_deferred_callback_scheduler != nullptr;
}

CommandScheduler::CommandScheduler(RenderContext& context, GraphicContext& graphics)
    : m_master(graphics), m_context(context), m_graphics(graphics),
      m_coalesce_submit(ReadSchedulerEnvFlag("KYTY_COALESCE_SUBMIT")),
      m_pool_reuse(!ReadSchedulerEnvFlagOff("KYTY_POOL_REUSE") &&
                   this == &context.GetCommandScheduler()),
      m_parallel_cp(ReadSchedulerEnvFlag("KYTY_PARALLEL_CP")),
      m_early_submit(!ReadSchedulerEnvFlagOff("KYTY_EARLY_SUBMIT") && !m_coalesce_submit &&
                     !m_parallel_cp),
      m_recorded(CommandRecorder::Enabled() && this == &context.GetCommandScheduler() &&
                 !m_parallel_cp),
      m_command_pool(graphics, m_master,
                     m_pool_reuse || (m_parallel_cp && this == &context.GetCommandScheduler()),
                     m_recorded),
      m_command(*this), m_gpu_timer(*this),
      m_priority_thread([this](std::stop_token stop) { PriorityOperationsThread(stop); }) {
	m_pending_buffers.reserve(8);
	m_submit_scratch.cmd_infos.reserve(8);
	m_submit_scratch.wait_infos.reserve(SubmitInfo::MaxSemaphores);
	m_submit_scratch.signal_infos.reserve(SubmitInfo::MaxSemaphores);
	m_retire_scratch.reserve(32);
}

CommandScheduler::~CommandScheduler() {
	Shutdown();
}

GpuTimer::~GpuTimer() {
	m_scheduler.Graphics().device.destroyQueryPool(m_pool, nullptr);
}

bool GpuTimer::ProfileEnabled() {
	static const bool enabled = ReadSchedulerEnvFlag("KYTY_GPU_PROFILE");
	return enabled;
}

void GpuTimer::BeginBuffer() {
	auto& graphics = m_scheduler.Graphics();
	if (m_spans == 0) {
		const auto families = graphics.physical_device.getQueueFamilyProperties();
		if (families[graphics.queue_family].timestampValidBits < 64) {
			return; // Shorter counters wrap.
		}
		m_spans = ProfileEnabled() ? SpansPerRun : 1;
		const vk::QueryPoolCreateInfo info {.queryType  = vk::QueryType::eTimestamp,
		                                    .queryCount = Blocks * m_spans * 2};
		RequireVulkanSuccess(graphics.device.createQueryPool(&info, nullptr, &m_pool),
		                     "create GPU timestamp queries");
	}
	auto& block = m_blocks[m_next];
	if (block.tick != 0) {
		Collect();
	}
	if (block.tick != 0) {
		m_skipped++;
		return;
	}
	const auto command = m_scheduler.Current().Native();
	const auto first   = m_next * m_spans * 2;
	command.resetQueryPool(m_pool, first, m_spans * 2);
	command.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, m_pool, first);
	block.spans.assign(1, {});
	s_between = 0;
	m_open    = true;
}

void GpuTimer::EndBuffer() {
	if (!m_open) {
		return;
	}
	m_open = false;
	m_scheduler.EndRendering();
	auto& block = m_blocks[m_next];
	m_scheduler.Current()
	    .Handle(PerfDiag::ComputeBarrier::Submit)
	    .writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, m_pool, m_next * m_spans * 2 + 1);
	block.spans[0].between = std::exchange(s_between, 0u);
	block.tick             = m_scheduler.CurrentTick();
	m_next                 = (m_next + 1) % Blocks;
}

// KYTY_GPU_LABELS=1 names each draw and dispatch by shader hash for Nsight Graphics.
static bool LabelsEnabled() {
	static const bool enabled = ReadSchedulerEnvFlag("KYTY_GPU_LABELS");
	return enabled;
}

uint32_t GpuTimer::BeginSpan(uint64_t shader, bool compute) {
	if (LabelsEnabled()) {
		char name[24];
		std::snprintf(name, sizeof(name), "0x%016llx", static_cast<unsigned long long>(shader));
		vk::DebugUtilsLabelEXT label {};
		label.pLabelName = name;
		m_scheduler.Current().Native().beginDebugUtilsLabelEXT(&label);
	}
	if (!m_open || m_blocks[m_next].spans.size() >= m_spans) {
		m_untimed += ProfileEnabled() ? 1u : 0u;
		return 0;
	}
	auto&      spans = m_blocks[m_next].spans;
	const auto span  = static_cast<uint32_t>(spans.size());
	spans.push_back({shader, std::exchange(s_between, 0u), compute});
	m_scheduler.Current().Native().writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, m_pool,
	                                              (m_next * m_spans + span) * 2);
	return span;
}

void GpuTimer::EndSpan(uint32_t span) {
	if (LabelsEnabled()) {
		m_scheduler.Current().Native().endDebugUtilsLabelEXT();
	}
	if (span != 0) {
		m_scheduler.Current().Native().writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe,
		                                              m_pool, (m_next * m_spans + span) * 2 + 1);
	}
}

void GpuTimer::Collect() {
	std::vector<uint64_t> times;
	for (; m_blocks[m_oldest].tick != 0 && m_scheduler.IsFree(m_blocks[m_oldest].tick);
	     m_oldest = (m_oldest + 1) % Blocks) {
		auto& block = m_blocks[m_oldest];
		times.resize(block.spans.size() * 2);
		RequireVulkanSuccess(m_scheduler.Graphics().device.getQueryPoolResults(
		                         m_pool, m_oldest * m_spans * 2, static_cast<uint32_t>(times.size()),
		                         times.size() * sizeof(uint64_t), times.data(), sizeof(uint64_t),
		                         vk::QueryResultFlagBits::e64),
		                     "read GPU timestamps");
		// A submission can start before the last one ends, so count the overlap once.
		const auto begin = std::max(times[0], m_last_end);
		m_busy += times[1] > begin ? times[1] - begin : 0;
		auto done = begin;
		const auto until = [&](uint64_t time) {
			const auto ticks = time > done ? time - done : 0;
			done += ticks;
			return ticks;
		};
		m_last_end = std::max(m_last_end, times[1]);
		m_buffers++;
		for (size_t index = 1; index < block.spans.size(); ++index) {
			const auto& span = block.spans[index];
			m_between[span.between] += until(times[index * 2]);
			const auto own = until(times[index * 2 + 1]);
			for (auto* total: {&m_shaders[span.shader], &m_stages[span.compute ? 1 : 0]}) {
				total->first += own;
				total->second++;
			}
		}
		if (ProfileEnabled()) {
			m_between[block.spans[0].between] += until(times[1]);
		}
		block.tick = 0;
	}
}

void GpuTimer::Print(FILE* out, double seconds, uint64_t frames) {
	if (m_spans == 0) {
		return;
	}
	Collect();
	const auto period = m_scheduler.Graphics().physical_device_properties.limits.timestampPeriod;
	const auto ms     = [&](uint64_t ticks) { return static_cast<double>(ticks) * period / 1e6; };
	const auto busy   = ms(m_busy);
	std::fprintf(out,
	             "  GPU_TIME: busy=%.1f ms/s (%.1f ms/frame) | submits=%.1f/s (avg %.2f ms/submit) | "
	             "untimed=%llu\n",
	             busy / seconds, frames != 0 ? busy / static_cast<double>(frames) : 0.0,
	             static_cast<double>(m_buffers) / seconds,
	             m_buffers != 0 ? busy / static_cast<double>(m_buffers) : 0.0,
	             static_cast<unsigned long long>(m_skipped));
	if (!m_shaders.empty()) {
		const auto per_frame = [&](uint64_t ticks) {
			return frames != 0 ? ms(ticks) / static_cast<double>(frames) : ms(ticks);
		};
		std::fprintf(out,
		             "  GPU_SPLIT ms/frame (adds up to busy): draws %.2f in %u, dispatches %.2f in %u, "
		             "untimed spans %llu\n",
		             per_frame(m_stages[0].first), m_stages[0].second, per_frame(m_stages[1].first),
		             m_stages[1].second, static_cast<unsigned long long>(m_untimed));
		std::vector<std::pair<uint64_t, uint32_t>> between;
		for (const auto& [work, ticks]: m_between) between.emplace_back(ticks, work);
		std::ranges::sort(between, std::greater {});
		constexpr std::array names {"buffer copies", "image uploads", "image readbacks",
		                            "image copies",  "clears",        "ray tracing"};
		for (const auto& [ticks, work]: between) {
			std::string label = work == 0 ? "barriers only" : "";
			for (uint32_t bit = 0; bit < names.size(); ++bit) {
				if ((work >> bit & 1u) == 0) continue;
				if (!label.empty()) label += " + ";
				label += names[bit];
			}
			std::fprintf(out, "    between: %7.2f %s\n", per_frame(ticks), label.c_str());
		}
		std::vector<std::pair<uint64_t, uint64_t>> top; // Ticks, shader.
		for (const auto& [shader, time]: m_shaders) {
			top.emplace_back(time.first, shader);
		}
		std::ranges::sort(top, std::greater {});
		uint64_t rest = 0;
		for (size_t index = 40; index < top.size(); ++index) rest += top[index].first;
		std::fprintf(out, "  GPU_PROFILE of %zu shaders, %.2f ms/frame in those not listed:\n", top.size(),
		             per_frame(rest));
		top.resize(std::min<size_t>(top.size(), 40));
		for (const auto& [ticks, shader]: top) {
			std::fprintf(out, "    0x%016llx: %7.2f ms/frame in %u spans\n",
			             static_cast<unsigned long long>(shader),
			             per_frame(ticks),
			             m_shaders[shader].second);
		}
	}
	m_busy = m_buffers = m_skipped = m_untimed = 0;
	m_stages                                   = {};
	m_between.clear();
	m_shaders.clear();
}

void CommandScheduler::Shutdown() {
	{
		std::unique_lock lock(m_operation_mutex);
		if (m_operation_state == OperationState::Closed) {
			return;
		}
		if (g_deferred_callback_scheduler == this) {
			EXIT_IF(m_operation_state == OperationState::Open);
			// A priority callback cannot join its own runner, while a normal callback can be
			// executing inside the shutdown owner's final PopPendingOperations. The owning
			// thread will finish shutdown after this callback returns.
			return;
		}
		if (m_operation_state == OperationState::Draining) {
			m_operation_available.wait(
			    lock, [this] { return m_operation_state == OperationState::Closed; });
			return;
		}
		m_operation_state = OperationState::Draining;
	}
	if (!m_command.IsInvalid() || !m_pending_buffers.empty()) {
		Submit();
	}
	m_master.Wait(CurrentTick() - 1);
	PopPendingOperations();
	DrainPriorityOperations();
	m_priority_thread.request_stop();
	m_operation_available.notify_all();
	if (m_priority_thread.joinable()) {
		m_priority_thread.join();
	}
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(!m_pending_operations.empty() || !m_priority_operations.empty() ||
		        m_priority_active_tick != 0);
		m_operation_state = OperationState::Closed;
	}
	m_operation_available.notify_all();
}

void CommandScheduler::Begin(HW::Context& registers, HW::UserConfig& user_config,
                             HW::Shader& shaders) {
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(m_operation_state != OperationState::Open);
	}
	m_command.Bind(registers, user_config, shaders);

	if (m_command.IsInvalid()) {
		BeginNext();
	}
}

void CommandScheduler::Flush() {
	SubmitInfo submit;
	Flush(submit);
}

void CommandScheduler::Flush(SubmitInfo& submit) {
	Submit(submit);
	BeginNext();
}

void CommandScheduler::FlushFrame() {
	const auto tick = Submit();
	m_command_pool.AdvanceFrameSlot(tick);
	BeginNext();
}

vk::CommandBuffer CommandScheduler::AcquireThreadCommandBuffer(uint32_t thread_index) {
	return m_command_pool.AcquireThreadBuffer(thread_index);
}

void CommandScheduler::EnqueueRecordedBuffers(std::span<const vk::CommandBuffer> buffers) {
	m_pending_buffers.insert(m_pending_buffers.end(), buffers.begin(), buffers.end());
}

void CommandScheduler::QueueBuffer() {
	if (!m_coalesce_submit && !m_parallel_cp) {
		Flush();
		return;
	}
	EXIT_IF(m_command.IsInvalid());
	m_gpu_timer.EndBuffer();
	m_command.End();
	m_pending_buffers.push_back(m_command.m_buffer);
	m_command.m_buffer = nullptr;
	BeginNext();
}

void CommandScheduler::CountWork() {
	constexpr uint32_t WorkPerCheck = 16;
	if (!m_early_submit) {
		return;
	}
	if (const auto tick = CurrentTick(); m_work_tick != tick) {
		m_work_tick = tick;
		m_work      = 0;
	}
	if (m_work != 0 && m_work % WorkPerCheck == 0) {
		if (m_command.OpenPass() != 0) {
			return;
		}
		if (IsFree(m_work_tick - 1)) {
			PerfDiag::GetStats().idle_submits.fetch_add(1, std::memory_order_relaxed);
			Flush();
			m_work_tick = CurrentTick();
			m_work      = 0;
		}
	}
	m_work++;
}

void CommandScheduler::SubmitRecorded() {
	constexpr uint32_t MinimumWork = 1;
	// KYTY_FEWER_HOT_SUBMITS=1: not while more than one submission is ahead of it; CountWork submits it
	// once the GPU gets there. In a heavy place of Ghost of Yotei that left 55 of 370 per frame, but the
	// waits for the results got longer and the frames no shorter, so it is off.
	static const bool fewer = ReadSchedulerEnvFlag("KYTY_FEWER_HOT_SUBMITS");
	if (m_early_submit && m_work_tick == CurrentTick() && m_work >= MinimumWork &&
	    (!fewer || m_work_tick < 2 || IsFree(m_work_tick - 2))) {
		PerfDiag::GetStats().hot_submits.fetch_add(1, std::memory_order_relaxed);
		Flush();
	}
}

void CommandScheduler::Finish() {
	CheckActive();
	if (!m_command.IsInvalid() || !m_pending_buffers.empty()) {
		Submit();
	}
	const auto wait_tick = CurrentTick() - 1;
	{
		PerfDiag::ScopedWaitReasonIfUnknown scope(PerfDiag::WaitReason::Finish);
		m_master.Wait(wait_tick);
	}
	m_command_pool.AdvanceFrameSlot(wait_tick);
	BeginNext();
	PopPendingOperations();
}

void CommandScheduler::Wait(uint64_t tick) {
	EXIT_IF(tick > CurrentTick());
	if (tick == CurrentTick()) {
		CheckActive();
		// A stream-buffer wrap can wait while a draw is being prepared through a reference to
		// Current(). The wrapper stays stable while its pooled Vulkan buffer is retired. Deferred
		// resources are released only at the next GPU operation boundary.
		const auto submitted_tick = Submit();
		EXIT_IF(submitted_tick != tick);
		m_master.Wait(tick);
		BeginNext();
	} else {
		m_master.Wait(tick);
	}
}

void CommandScheduler::PopPendingOperations() {
	if (g_deferred_callback_scheduler == this) {
		return;
	}
	const CommandRecorder::FinishedWork finished(m_recorded);
	std::lock_guard                     retire_lock(m_retire_mutex);

	uint64_t max_tick = 0;
	m_retire_scratch.clear();
	// Returns whether operations are left.
	const auto take_finished = [&] {
		const auto      gpu_tick = m_master.KnownGpuTick();
		std::lock_guard lock(m_operation_mutex);
		while (!m_pending_operations.empty() && gpu_tick >= m_pending_operations.front().tick) {
			max_tick = std::max(max_tick, m_pending_operations.front().tick);
			m_retire_scratch.push_back(std::move(m_pending_operations.front()));
			m_pending_operations.pop();
		}
		return !m_pending_operations.empty();
	};
	// The known tick can be old, so what is left may be finished too. Refresh outside
	// m_operation_mutex, so that QueueOperation and PriorityOperationsThread never wait for the driver.
	if (take_finished()) {
		m_master.Refresh();
		(void)take_finished();
	}
	if (m_retire_scratch.empty()) {
		return;
	}

	WaitPriorityOperations(max_tick);
	for (auto& op: m_retire_scratch) {
		RunOperation(std::move(op.callback));
	}
	m_retire_scratch.clear();
}

void CommandScheduler::DeferOperation(Common::UniqueFunction<void>&& operation) {
	QueueOperation(std::move(operation), false);
}

void CommandScheduler::DeferPriorityOperation(Common::UniqueFunction<void>&& operation) {
	QueueOperation(std::move(operation), true);
}

void CommandScheduler::QueueOperation(Common::UniqueFunction<void>&& operation, bool priority) {
	CheckActive();
	EXIT_IF(!operation);
	std::unique_lock lock(m_operation_mutex);
	if (m_operation_state == OperationState::Open) {
		auto& queue = priority ? m_priority_operations : m_pending_operations;
		queue.push({std::move(operation), CurrentTick()});
		lock.unlock();
		if (priority) {
			m_operation_available.notify_one();
		}
		return;
	}
	if (g_deferred_callback_scheduler != this) {
		m_operation_available.wait(lock,
		                           [this] { return m_operation_state == OperationState::Closed; });
	}
	lock.unlock();
	operation();
}

bool CommandScheduler::HasPendingPriorityOperations() {
	std::lock_guard lock(m_operation_mutex);
	return !m_priority_operations.empty() || m_priority_active_tick != 0;
}

void CommandScheduler::PriorityOperationsThread(std::stop_token stop) {
	const CommandRecorder::FinishedWork finished(m_recorded);
	while (!stop.stop_requested()) {
		PendingOperation operation;
		{
			std::unique_lock lock(m_operation_mutex);
			m_operation_available.wait(lock, [this, &stop] {
				return stop.stop_requested() || !m_priority_operations.empty();
			});
			if (stop.stop_requested()) {
				return;
			}
			operation = std::move(m_priority_operations.front());
			m_priority_operations.pop();
			m_priority_active_tick = operation.tick;
		}
		{
			PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::PriorityThread);
			m_master.Wait(operation.tick);
		}
		if (!stop.stop_requested()) {
			RunOperation(std::move(operation.callback));
		}
		{
			std::lock_guard lock(m_operation_mutex);
			m_priority_active_tick = 0;
		}
		m_operation_available.notify_all();
	}
}

void CommandScheduler::DrainPriorityOperations() {
	EXIT_IF(g_deferred_callback_scheduler == this);
	std::unique_lock lock(m_operation_mutex);
	m_operation_available.wait(
	    lock, [this] { return m_priority_operations.empty() && m_priority_active_tick == 0; });
}

void CommandScheduler::WaitPriorityOperations(uint64_t tick) {
	EXIT_IF(g_deferred_callback_scheduler == this);
	std::unique_lock lock(m_operation_mutex);
	m_operation_available.wait(lock, [this, tick] {
		const bool active_before_or_at =
		    m_priority_active_tick != 0 && m_priority_active_tick <= tick;
		const bool queued_before_or_at =
		    !m_priority_operations.empty() && m_priority_operations.front().tick <= tick;
		return !active_before_or_at && !queued_before_or_at;
	});
}

void CommandScheduler::RunOperation(Common::UniqueFunction<void>&& operation) {
	auto* previous                = g_deferred_callback_scheduler;
	g_deferred_callback_scheduler = this;
	operation();
	g_deferred_callback_scheduler = previous;
}

bool CommandScheduler::IsFree(uint64_t tick) {
	if (m_master.IsFree(tick)) {
		return true;
	}
	m_master.Refresh();
	return m_master.IsFree(tick);
}

void CommandScheduler::CheckActive() const {
	EXIT_IF(!Active());
}

CommandBuffer& CommandScheduler::Current() {
	EXIT_IF(m_command.IsInvalid());
	return m_command;
}

CommandBuffer& CommandScheduler::BeginCommand() {
	EXIT_IF(!m_command.IsInvalid());
	m_command.m_buffer = m_command_pool.Commit();
	if (m_recorded) {
		CommandRecorder::Route(m_command.m_buffer);
	}
	m_command.Begin();
	m_dynamic_state.Invalidate();
	m_gpu_timer.BeginBuffer();
	return m_command;
}

uint64_t CommandScheduler::Submit(SubmitInfo submit) {
	if (!m_command.IsInvalid()) {
		m_gpu_timer.EndBuffer();
		m_command.End();
		m_pending_buffers.push_back(m_command.m_buffer);
		m_command.m_buffer = nullptr;
	}
	if (const auto first = RecordFirst(); first) {
		m_pending_buffers.insert(m_pending_buffers.begin(), first);
	}
	EXIT_IF(m_pending_buffers.empty() && submit.num_wait_semaphores == 0 &&
	        submit.num_signal_semaphores == 0);
	EXIT_IF(m_graphics.queue == nullptr);

	// Only one thread at a time submits a scheduler's work, so ticks follow the order of submission.
	const auto tick = m_master.NextTick();
	submit.AddSignal(m_master.Handle(), tick);
	auto&              pages = m_context.GetPageManager();
	const QueuedSubmit work {
	    &m_graphics, &m_submit_scratch, submit, tick, &pages, pages.Closes()};
	if (m_recorded) {
		CommandRecorder::EnqueueSubmit(&QueueSubmit2, &work, sizeof(work), m_pending_buffers);
	} else {
		// A presented frame was drawn by the submissions before it.
		if (submit.after_recorded) {
			CommandRecorder::SyncQueue();
		}
		QueueSubmit2(&work, m_pending_buffers.data(),
		             static_cast<uint32_t>(m_pending_buffers.size()));
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::QueueSubmits);

	m_pending_buffers.clear();
	m_command_pool.MaybeAdvanceSlot(tick);
	return tick;
}

vk::CommandBuffer CommandScheduler::RecordFirst() {
	if (m_first_barriers.empty()) {
		return nullptr;
	}
	const auto buffer = m_command_pool.Commit();
	// The recorder's thread records the main buffer, of the same pool. It gets this one after that.
	if (m_recorded) {
		CommandRecorder::Route(buffer);
	}
	const vk::CommandBufferBeginInfo begin {.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
	RequireVulkanSuccess(buffer.begin(&begin), "begin first commands");
	vk::DependencyInfo dependency {};
	dependency.imageMemoryBarrierCount = static_cast<uint32_t>(m_first_barriers.size());
	dependency.pImageMemoryBarriers    = m_first_barriers.data();
	buffer.pipelineBarrier2(dependency);
	RequireVulkanSuccess(buffer.end(), "end first commands");
	m_first_barriers.clear();
	return buffer;
}

void CommandScheduler::BeginNext() {
	CheckActive();
	BeginCommand();
}

} // namespace Libs::Graphics
