// The main loop's frame by task group (decomp/tasks/runner.cpp), for the
// reports and the plugins: what each of the 76 groups took, and callbacks
// before and after them. The groups are bb::SprjTaskGroupIndex
// (bbhost/engine/sprj/task.hpp).
#pragma once

#include <cstdint>
#include <string>

constexpr int kTaskGroups = 76;

// Everything since the start, by group; the last entry is for a group we do
// not know. In milliseconds.
struct TaskLoopTotals {
    std::uint64_t frames = 0;
    std::uint64_t tasks[kTaskGroups + 1] = {};
    double ms[kTaskGroups + 1] = {};       // a group's tasks, with what they waited but without the frame cap's wait
    double waited[kTaskGroups + 1] = {};   // of it the main thread's waits (host/frame_stats.h counts them when asked)
    double longest[kTaskGroups + 1] = {};  // the longest in one frame
    double capped = 0;                     // the frame cap's wait (task_loop_capped)
    double walk = 0;                       // the list's own cost
    double between = 0;                    // from one frame's list to the next
};
// False while the game's version of the list is in place.
bool task_loop_totals(TaskLoopTotals* out);

// The `n` groups that took most between two of them, in ms a frame:
// "MoveMapStep 3.85, AdhocDraw 2.83". Empty without a frame between them.
std::string task_loop_most(const TaskLoopTotals& from, const TaskLoopTotals& to, int n);

// The longest frame of the main loop among those that ended in the last `ms`
// milliseconds (64 frames are kept), in words: "134.2 ms: MoveMapStep 120.3,
// GameSceneDraw 6.1". Without the frame cap's wait. Empty when there is none.
std::string task_loop_longest(double ms);

// The frame cap's wait, in ticks of the processor's clock (__rdtsc): called on
// the main thread by the limiter (engine/frame_rate.cpp), which waits inside
// a task of the last group.
void task_loop_capped(std::uint64_t ticks);

// fn(user) on the game's main thread before the first task of the group
// (after = false) or after its last one, once a frame, whether or not the
// group has any task this frame. For good: there is no taking it back. False
// for a group out of range or with the game's version of the list in place.
bool task_loop_hook(int group, bool after, void (*fn)(void* user), void* user);
