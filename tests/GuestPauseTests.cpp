#include "common/guestPause.h"

#include <atomic>
#include <cstdint>
#include <gtest/gtest.h>
#include <thread>

namespace {

using Common::GuestPause::CompileStall;
using Common::GuestPause::GuestClock;

constexpr uint64_t MS = 1'000'000;

TEST(GuestPause, ClockStandsStillWhileHeldAndGoesOnFromThere) {
	uint64_t   host = 1000;
	const auto now  = [&host] { return host; };
	GuestClock clock;
	EXPECT_EQ(clock.Read(now), 1000u);
	clock.Hold(now);
	host = 5000;
	EXPECT_EQ(clock.Read(now), 1000u);
	EXPECT_EQ(clock.Release(now), 4000u);
	EXPECT_EQ(clock.Read(now), 1000u);
	host = 5500;
	EXPECT_EQ(clock.Read(now), 1500u);

	clock.Hold(now);
	host = 6000;
	EXPECT_EQ(clock.Release(now), 500u);
	host = 6001;
	EXPECT_EQ(clock.Read(now), 1501u);
}

TEST(GuestPause, ClockNeverGoesBackWhilePausesComeAndGo) {
	GuestClock        clock;
	const auto        host = Common::GuestPause::HostTsc;
	std::atomic<bool> done {false};
	std::thread       pauses([&] {
		for (int i = 0; i < 20000; i++) {
			clock.Hold(host);
			clock.Release(host);
		}
		done.store(true);
	});
	uint64_t last      = 0;
	bool     monotonic = true;
	while (!done.load()) {
		const auto now = clock.Read(host);
		monotonic &= now >= last;
		last = now;
	}
	pauses.join();
	EXPECT_TRUE(monotonic);
}

TEST(GuestPause, OnlyALongCompilePauses) {
	CompileStall stall;
	uint64_t     now = 10'000 * MS;
	EXPECT_EQ(stall.NextChange(false), UINT64_MAX);
	stall.Begin(now);
	EXPECT_TRUE(stall.IsNew());
	EXPECT_EQ(stall.NextChange(false), now + CompileStall::THRESHOLD_NS);
	stall.End(now + 100 * MS);
	EXPECT_EQ(stall.NextChange(false), UINT64_MAX);

	// After the gap the count starts again.
	now += 100 * MS + CompileStall::GAP_NS;
	stall.Begin(now);
	EXPECT_EQ(stall.NextChange(false), now + CompileStall::THRESHOLD_NS);
}

TEST(GuestPause, BackToBackCompilesAreOneStall) {
	CompileStall stall;
	uint64_t     now = 10'000 * MS;
	for (int i = 0; i < 3; i++) {
		stall.Begin(now);
		EXPECT_EQ(stall.IsNew(), i == 0);
		stall.End(now + 60 * MS);
		now += 70 * MS;
	}
	stall.Begin(now);
	EXPECT_EQ(stall.NextChange(false), now + CompileStall::THRESHOLD_NS - 180 * MS);

	// Paused: the end is one gap after the last compile, and a new compile puts it off.
	EXPECT_EQ(stall.NextChange(true), UINT64_MAX);
	now += 500 * MS;
	stall.End(now);
	EXPECT_EQ(stall.NextChange(true), now + CompileStall::GAP_NS);
	stall.Begin(now + 10 * MS);
	EXPECT_EQ(stall.NextChange(true), UINT64_MAX);
	stall.End(now + 20 * MS);
	EXPECT_EQ(stall.NextChange(true), now + 20 * MS + CompileStall::GAP_NS);
}

TEST(GuestPause, NestedCompilesEndWithTheLast) {
	CompileStall stall;
	stall.Begin(1000 * MS);
	stall.Begin(1100 * MS);
	stall.End(1200 * MS);
	EXPECT_EQ(stall.NextChange(true), UINT64_MAX);
	stall.End(1300 * MS);
	EXPECT_EQ(stall.NextChange(true), 1300 * MS + CompileStall::GAP_NS);
}

} // namespace

int main(int argc, char** argv) {
	::testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
