// The main loop's frame by task group (decomp/tasks/runner.cpp), for the
// reports and the plugins: what each of the 76 groups took, and callbacks
// before and after them (decomp/tasks/groups.h names them).
//
// A frame here is from the end of one walk over the game's list to the end of
// the next, without the frame cap's wait. Each of its moments belongs to one
// entry: a group, or one of the four after them.
#pragma once

#include "decomp/tasks/groups.h"

#include <cstdint>
#include <string>

constexpr int kTaskOthers = kTaskGroups;       // a group we do not know
constexpr int kTaskCalls = kTaskGroups + 1;    // the plugins' callbacks: on_frame's, on_task's
constexpr int kTaskBetween = kTaskGroups + 2;  // from one walk to the next: the frame-time manager
constexpr int kTaskList = kTaskGroups + 3;     // the list itself
constexpr int kTaskEntries = kTaskGroups + 4;

// Everything since the start, by entry, in milliseconds.
struct TaskLoopTotals {
    std::uint64_t frames = 0;
    std::uint64_t tasks[kTaskEntries] = {};
    double ms[kTaskEntries] = {};       // with what was waited
    double waited[kTaskEntries] = {};   // of a group's: the main thread's waits (host/frame_stats.h counts them when asked)
    double longest[kTaskEntries] = {};  // the longest in one frame
    double capped = 0;                  // the frame cap's wait, in none of the above
};
// False while the game's version of the list is in place.
bool task_loop_totals(TaskLoopTotals* out);

// The `n` entries that took most between two of them, in ms a frame:
// "MoveMapStep 3.85, AdhocDraw 2.83". Empty without a frame between them.
std::string task_loop_most(const TaskLoopTotals& from, const TaskLoopTotals& to, int n);

// The longest frame of the main loop among those that ended in the last `ms`
// milliseconds (64 frames are kept), in words: "134.2 ms: MoveMapStep 120.3,
// GameSceneDraw 6.1". Empty when there is none.
std::string task_loop_longest(double ms);

// The frame cap's wait, and what the plugins' callbacks between two walks
// took (on_frame), in ticks of the processor's clock (__rdtsc). On the main
// thread, both from the frame-time manager, which the game calls before each
// walk: the limiter (engine/frame_rate.cpp) and plugins_frame
// (host/plugins.cpp).
void task_loop_capped(std::uint64_t ticks);
void task_loop_called(std::uint64_t ticks);

// Those ticks a millisecond, by the host's clock.
double task_loop_ticks_per_ms();

// The points of a frame: before a group's first task and after its last one,
// once a frame each, whether or not the group has any task in it. `fn` is
// called on the game's main thread at the points asked for, with the frame's
// step in seconds; it is set once, before any point is asked for.
using TaskPointFn = void (*)(int group, bool after, float step);
void task_loop_points(TaskPointFn fn);
// Ask for a point, or no longer. False for a group there is not, or with the
// game's version of the list in place, which has no points.
bool task_loop_point(int group, bool after, bool on);
