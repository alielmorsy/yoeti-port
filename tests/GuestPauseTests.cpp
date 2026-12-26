#include "common/guestPause.h"
#include "graphics/host_gpu/renderer/leaveOut.h"

#include <atomic>
#include <cstdint>
#include <gtest/gtest.h>
#include <thread>

namespace {

using Common::GuestPause::AutoStall;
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

constexpr AutoStall::Limits LIMITS {.draw_words = 60'000, .wait_words = 20'000, .sum_words = 240'000};

TEST(AutoPause, SizeDecidesWhetherOneCompilePauses) {
	struct Case {
		uint64_t words;
		bool     draw;
		bool     pauses;
	};
	for (const auto [words, draw, pauses]: {Case {20'000, false, false}, Case {20'001, false, true},
	                                        Case {60'000, true, false}, Case {60'001, true, true},
	                                        Case {1'000'000, true, true}, Case {0, false, false}}) {
		AutoStall stall(LIMITS);
		stall.Begin(1, words, draw, "CS 1 ", 1000 * MS);
		EXPECT_EQ(stall.NextChange(false) == 1000 * MS + AutoStall::IMMEDIATE_GRACE_NS, pauses)
		    << words << (draw ? " draw" : " compute");
		if (pauses) {
			EXPECT_EQ(stall.Reason(), "CS 1 of " + std::to_string(words) + " words");
			EXPECT_EQ(stall.NextChange(true), UINT64_MAX);
		}
		stall.End(1, 3000 * MS);
		EXPECT_EQ(stall.NextChange(false), UINT64_MAX);
		if (pauses) {
			EXPECT_EQ(stall.NextChange(true), 3000 * MS + CompileStall::GAP_NS);
		}
	}
}

TEST(AutoPause, ADrawPipelineThatIsAwaitedCountsLikeCompute) {
	AutoStall stall(LIMITS);
	stall.Begin(1, 50'000, true, "PS 1 ", 1000 * MS);
	EXPECT_EQ(stall.NextChange(false), UINT64_MAX);
	stall.Await(1, 1100 * MS);
	stall.Await(1, 1200 * MS);
	EXPECT_EQ(stall.NextChange(false), 1100 * MS + AutoStall::IMMEDIATE_GRACE_NS);
	// The one that is only left out does not keep the game paused.
	stall.Begin(2, 50'000, true, "PS 2 ", 1300 * MS);
	stall.End(1, 1400 * MS);
	EXPECT_EQ(stall.NextChange(true), 1400 * MS + CompileStall::GAP_NS);
	stall.End(2, 1500 * MS);
	stall.Await(2, 1600 * MS); // Too late to matter.
	EXPECT_EQ(stall.NextChange(true), 1400 * MS + CompileStall::GAP_NS);
}

TEST(AutoPause, OptionalDrawsDoNotTriggerSumPause) {
	AutoStall stall(LIMITS);
	for (uint64_t id = 1; id <= 6; id++) {
		stall.Begin(id, 60'000, true, "PS ", 1000 * MS);
	}
	EXPECT_EQ(stall.NextChange(false), UINT64_MAX);
	// A single small compute compile alongside optional draws still does not exceed sum_words.
	stall.Begin(7, 1'000, false, "CS ", 1000 * MS);
	EXPECT_EQ(stall.NextChange(false), 1000 * MS + AutoStall::THRESHOLD_NS);
	for (uint64_t id = 1; id <= 7; id++) {
		stall.End(id, 1005 * MS);
	}
	EXPECT_EQ(stall.NextChange(false), UINT64_MAX);
}

TEST(AutoPause, ManySmallWaitedOnesTogetherPauseAfterGrace) {
	constexpr AutoStall::Limits small_sum {
	    .draw_words = 60'000, .wait_words = 20'000, .sum_words = 50'000};
	AutoStall stall(small_sum);
	for (uint64_t id = 1; id <= 2; id++) {
		stall.Begin(id, 20'000, false, "CS ", 1000 * MS);
	}
	EXPECT_EQ(stall.NextChange(false), 1000 * MS + AutoStall::THRESHOLD_NS);
	stall.Begin(3, 15'000, false, "CS ", 1010 * MS);
	EXPECT_EQ(stall.NextChange(false), 1010 * MS + AutoStall::IMMEDIATE_GRACE_NS);
	EXPECT_EQ(stall.Reason(), "3 compiles of 55000 words together");
	// Finishing within the grace period clears the immediate pause (e.g., 0 ms driver cache hit).
	stall.End(3, 1011 * MS);
	EXPECT_EQ(stall.NextChange(false), 1000 * MS + AutoStall::THRESHOLD_NS);
	EXPECT_EQ(stall.NextChange(true), UINT64_MAX);
	stall.End(2, 1012 * MS);
	stall.End(1, 1013 * MS);
	EXPECT_EQ(stall.NextChange(false), UINT64_MAX);
	EXPECT_EQ(stall.NextChange(true), 1013 * MS + CompileStall::GAP_NS);
}

TEST(AutoPause, SmallOnesInARowPauseInTheEnd) {
	AutoStall stall(LIMITS);
	uint64_t  now = 1000 * MS;
	for (uint64_t id = 1; id <= 4; id++) {
		stall.Begin(id, 10'000, false, "CS ", now);
		EXPECT_EQ(stall.NextChange(false), now + AutoStall::THRESHOLD_NS - (id - 1) * 100 * MS);
		now += 100 * MS;
		stall.End(id, now);
	}
	EXPECT_EQ(stall.Reason(), "small compiles one after the other");
}

TEST(LeaveOut, HistoryKnowsTargetsOfEveryFrame) {
	Libs::Graphics::LeaveOut::History history;
	EXPECT_FALSE(history.In(0));
	for (uint64_t frame = 100; frame < 104; frame++) {
		EXPECT_FALSE(history.Usual(frame));
		history.Note(frame);
		history.Note(frame);
		EXPECT_TRUE(history.In(frame));
	}
	EXPECT_TRUE(history.Usual(104));
	EXPECT_FALSE(history.In(104));
	EXPECT_TRUE(history.Usual(108));
	EXPECT_FALSE(history.Usual(109));
	EXPECT_FALSE(history.Usual(100'000));
	// Two targets that take turns.
	for (uint64_t frame = 200; frame < 220; frame += 2) {
		history.Note(frame);
	}
	EXPECT_TRUE(history.Usual(219));
	EXPECT_TRUE(history.Usual(220));
}

TEST(LeaveOut, EveryOtherDrawWaits) {
	using namespace Libs::Graphics::LeaveOut;
	const Draw scene {.words = 60'000, .has_color = true, .depth_test = true, .depth_write = true,
	                  .compare = vk::CompareOp::eGreaterOrEqual, .vertices = 7,
	                  .target = {2560, 1440}, .drawable = {1792, 1008}, .redrawn = true};
	const auto why = [&](auto&& change) {
		auto draw = scene;
		change(draw);
		return WhyWait(draw, 60'000);
	};
	EXPECT_EQ(why([](Draw&) {}), Wait::None);
	EXPECT_EQ(why([](Draw& d) { d.depth_write = false; d.blends = true; }), Wait::None);
	EXPECT_EQ(why([](Draw& d) { d.words++; }), Wait::Size);
	EXPECT_EQ(why([](Draw& d) { d.words = 0; }), Wait::Size);
	EXPECT_EQ(why([](Draw& d) { d.counted = true; }), Wait::Query);
	EXPECT_EQ(why([](Draw& d) { d.writes_memory = true; }), Wait::Memory);
	EXPECT_EQ(why([](Draw& d) { d.has_color = false; }), Wait::DepthOnly);
	EXPECT_EQ(why([](Draw& d) { d.depth_test = false; }), Wait::NoDepthTest);
	EXPECT_EQ(why([](Draw& d) { d.clears_depth = true; }), Wait::NoDepthTest);
	EXPECT_EQ(why([](Draw& d) { d.compare = vk::CompareOp::eAlways; }), Wait::NoDepthTest);
	EXPECT_EQ(why([](Draw& d) { d.compare = vk::CompareOp::eEqual; }), Wait::EarlierDepth);
	EXPECT_EQ(why([](Draw& d) { d.depth_write = false; }), Wait::EarlierDepth);
	EXPECT_EQ(why([](Draw& d) { d.after_depth_pass = true; }), Wait::EarlierDepth);
	EXPECT_EQ(why([](Draw& d) { d.vertices = 6; }), Wait::FewVertices);
	EXPECT_EQ(why([](Draw& d) { d.vertices = 0; }), Wait::FewVertices);
	EXPECT_EQ(why([](Draw& d) { d.reads_target = true; }), Wait::OwnTarget);
	EXPECT_EQ(why([](Draw& d) { d.read_back = true; }), Wait::ReadBack);
	EXPECT_EQ(why([](Draw& d) { d.layers = 6; }), Wait::SmallTarget);
	EXPECT_EQ(why([](Draw& d) { d.target = {2048, 2048}; }), Wait::SmallTarget);
	EXPECT_EQ(why([](Draw& d) { d.target = {512, 256}; }), Wait::SmallTarget);
	EXPECT_EQ(why([](Draw& d) { d.drawable.width = 1280; }), Wait::PartOfTarget);
	EXPECT_EQ(why([](Draw& d) { d.redrawn = false; }), Wait::NotEveryFrame);
}

} // namespace

int main(int argc, char** argv) {
	::testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
