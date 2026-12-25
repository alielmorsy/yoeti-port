#ifndef KYTY_COMMON_PARALLELFOR_H_
#define KYTY_COMMON_PARALLELFOR_H_

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <thread>
#include <vector>

namespace Common {

// Hardware threads minus one (minimum 1), with optional KYTY_SHADER_THREADS override.
inline size_t ParallelThreads() {
	const size_t hw = std::thread::hardware_concurrency();
	const size_t default_threads = hw > 1 ? hw - 1 : 1;
	if (const char* env = std::getenv("KYTY_SHADER_THREADS"); env != nullptr && env[0] != '\0') {
		const long parsed = std::strtol(env, nullptr, 10);
		if (parsed > 0) {
			return static_cast<size_t>(parsed);
		}
	}
	return default_threads;
}

// Threads that build pipelines while the game runs. The GPU thread and the recording thread go on
// meanwhile, and the driver takes much memory for a large pipeline.
inline size_t PipelineBuildThreads() {
	return std::clamp<size_t>(ParallelThreads(), 3, 10) - 2;
}

// Calls job(i) for every i below count on up to ParallelThreads() threads, the caller included.
template <typename Job>
void ParallelFor(size_t count, const Job& job) {
	std::atomic_size_t next = 0;
	const auto         work = [&] {
		for (auto i = next++; i < count; i = next++) {
			job(i);
		}
	};
	std::vector<std::jthread> helpers;
	for (auto i = std::min(count, ParallelThreads()); i > 1; i--) {
		helpers.emplace_back(work);
	}
	work();
}

} // namespace Common

#endif // KYTY_COMMON_PARALLELFOR_H_
