// The frame's runner (docs/decomp.md): FD4's task list, which is the game's
// main loop. A frame is one walk over a timeline of task groups, always in
// the same order (bbhost/engine/sprj/task.hpp names them): the files, the
// pad, the menus, the map with its characters and event scripts, physics,
// the camera, sound, cloth, the drawing, the flip. Each group has a queue,
// filled before the walk with the tasks registered for it; the walk takes
// them out and calls them, one after the other.
//
// An entry of the timeline is a group's id and how its queue is run:
//   1, 3  up to three tasks, one at each of the entry's three phases
//   2     all of them: the first phase lasts until the queue is empty
//   4     none: a meeting point for several runners (one alone passes it)
//   0     none
// Between two entries the tasks registered meanwhile go into their queues,
// so one that is registered during the frame for a later group still runs in
// it. The game's timeline has 128 entries: the 76 groups, all run the second
// way, in the order of their numbers but for group 2, which comes after the
// drawing (72), and then empty ones. FD4 can walk the list with several
// runners at once, which meet at the entries that say so; this game has one,
// the main thread, and any other goes to the game's own version.
//
// Ours is the walk with a clock: what each group took, with the main
// thread's waits apart, and callbacks before and after a group. A log then
// says which part of the game a slow frame spent its time in. It leaves out
// one thing the game's does: the name of each group, made into a string at
// every entry for a debugger - nothing in the game reads it.
//
// A leaf: entered from the game's code on the game's thread, it calls the
// tasks as the game does. Its tables are globals, written by the main thread
// and read by the reports.
#include "decomp/tasks/runner.h"

#include "decomp/decomp.h"
#include "decomp/guest.h"

#include "core/thunk.h"
#include "host/frame_stats.h"
#include "log.h"

#include <x86intrin.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>

using namespace decomp;

// tests/decomp/task_runner_test.cpp builds this file with mutants: small
// wrong turns it switches on one at a time and must catch.
#ifdef DECOMP_TASK_RUNNER_MUTANTS
extern int g_runner_mutant;
#define MUTANT(n) (g_runner_mutant == (n))
#else
#define MUTANT(n) false
#endif

namespace {

constexpr u64 kWalk = 0x143d040;            // (walk, runner*): the frame's list
constexpr u64 kLateTasks = 0x1389330;       // (FD4TaskManager): the tasks registered meanwhile, into their queues
constexpr u64 kTaskManager = 0x58b2e30;     // FD4TaskManager, a pointer
constexpr u64 kTaskDataVtable = 0x56efd40;  // FD4TaskData's
constexpr u64 kFrameStep = 0x58b7e08;       // the frame's step in seconds: read at every task
constexpr u64 kScheduler = 0x58b7df8;       // a pointer to it: a runner's 20 bytes from +0x30, its count of tasks at +0x44
constexpr u64 kTaskGroupSlot = 0x5940518;   // SprjTaskGroup, a pointer: the groups from +0x8, a group's id at +0x5c

// push rbp; mov rbp, rsp; push r15; push r14; push r13; push r12; push rbx;
// sub rsp, 0x98 (20 bytes, whole instructions).
constexpr std::uint8_t kWalkEntry[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                       0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0x98, 0x00, 0x00, 0x00};

// The walk's object: the queues by group id at +0x8, the timeline at +0x10,
// the last entry wanted at +0x18 (-1: all; the game never asks for less).
struct Walk {
    u64 vtable, queues, timeline;
    s32 last;
};
static_assert(offsetof(Walk, last) == 0x18);

// The timeline.
struct Timeline {
    u64 vtable;
    s32 count, pad0;
    u64 entries;  // of 8 bytes: a group's id, how its queue is run
    s32 at;       // the entry the walk is at, -1 outside a walk
    s32 phase;    // 1 and 2: the entry's; 3: to the next one; 4: the end; 0: outside a walk
    u32 busy;     // phase 1 lasts while it is set
    u32 meeting;  // phase 2 lasts while it is set
};
static_assert(offsetof(Timeline, at) == 0x18 && offsetof(Timeline, meeting) == 0x24);
constexpr u64 kTurns = 0x64;  // a runner's count of turns

// What a task is handed: bb::FD4TaskDataPrefix and the two words after it.
struct TaskData {
    u64 vtable;
    u32 step;  // a float's bits
    u32 zero;
    u32 group_id;
    u32 runner;
};
static_assert(sizeof(TaskData) == 0x18);

using TaskFn = GUEST_ABI void (*)(u64 task, const TaskData* data);
using LateFn = GUEST_ABI void (*)(u64 manager);
using WalkFn = GUEST_ABI void (*)(Walk* walk, const s32* runner);
WalkFn g_original = nullptr;

// ---- The clock --------------------------------------------------------------

std::atomic<bool> g_points[kTaskOthers + 1][2];  // [group][after]: asked for (task_loop_point)
std::atomic<TaskPointFn> g_point_fn{nullptr};
using PointFn = GUEST_ABI void (*)(u32 group, u32 after, u32 step);
PointFn g_point = nullptr;  // point(), through a thunk

struct Entry {
    std::atomic<u64> tasks{0}, ticks{0}, waited{0}, longest{0};
};
Entry g_entries[kTaskEntries];
std::atomic<u64> g_frames{0};
std::atomic<u64> g_capped{0};  // task_loop_capped

// The last frames, for the word about a long one: the main thread fills
// g_ring[g_frames % 64] and then counts the frame.
constexpr u64 kRing = 64;
struct Frame {
    std::atomic<u64> end{0}, length{0};
    std::atomic<u32> ticks[kTaskEntries];  // in 16s, so that a long one fits
};
Frame g_ring[kRing];

// The frame being walked: the main thread's alone.
u32 g_ids[kTaskGroups];  // the groups' ids, from the game's table
int g_last_group = 0;    // the last one found: the next is most often its neighbour
u64 g_now[kTaskEntries];  // this frame's ticks
u64 g_walk_end = 0;       // the end of the frame before, and g_capped then
u64 g_capped_then = 0;

const std::atomic<u64>* g_waits = nullptr;  // host/frame_stats.h's three counters of the main thread's waits
u64 g_tsc0 = 0;
std::chrono::steady_clock::time_point g_t0;

// One writer, the main thread: no locked instruction.
inline void add(std::atomic<u64>& a, u64 n) { a.store(a.load(std::memory_order_relaxed) + n, std::memory_order_relaxed); }

inline u64 waited_ns() {
    u64 n = 0;
    if (g_waits)
        for (int k = 0; k < 3; ++k) n += g_waits[k].load(std::memory_order_relaxed);
    return n;
}

// An id's group, from the game's table; read again for one not seen before.
int group_of(u32 id) {
    for (int turn = 0; turn < 2; ++turn) {
        if (turn) {
            const u64 table = load<u64>(game_address(kTaskGroupSlot));
            if (!table) break;
            for (int g = 0; g < kTaskGroups; ++g) {
                const u64 group = load<u64>(table + 8 + 8 * static_cast<u64>(g));
                g_ids[g] = group ? load<u32>(group + 0x5c) : 0;
            }
        }
        for (int i = 0; i < kTaskGroups; ++i) {
            const int g = g_last_group + i < kTaskGroups ? g_last_group + i : g_last_group + i - kTaskGroups;
            if (g_ids[g] == id) return g_last_group = g;
        }
    }
    return kTaskOthers;
}

inline u64 less(u64 a, u64 b) { return a - std::min(a, b); }

// 11 seconds or more, by the processor: the machine slept, and its clock went
// on meanwhile or began anew (which is less than nothing). In no sum.
constexpr u64 kSlept = 1ull << 36;

// From the clock's start to now, without the frame cap's wait in between.
struct Clock {
    u64 t0 = __rdtsc(), c0 = g_capped.load(std::memory_order_relaxed);
    u64 ticks() const { return less(less(__rdtsc(), t0), g_capped.load(std::memory_order_relaxed) - c0); }
};

// The walk has ended: it took `walk` ticks, and the way to it from the end of
// the one before `between` and the callbacks' `called`. What no group and no
// callback of the walk took is the list's own. Into the totals and the ring.
void end_frame(u64 between, u64 called, u64 walk) {
    const u64 n = g_frames.load(std::memory_order_relaxed), length = between + called + walk;
    u64 in_walk = g_now[kTaskCalls] - called;
    for (int g = 0; g <= kTaskOthers; ++g) in_walk += g_now[g];
    g_now[kTaskList] = less(walk, in_walk);
    g_now[kTaskBetween] = between;
    Frame& f = g_ring[n % kRing];
    f.end.store(__rdtsc(), std::memory_order_relaxed);
    f.length.store(length, std::memory_order_relaxed);
    for (int g = 0; g < kTaskEntries; ++g) {
        const u64 t = std::exchange(g_now[g], 0);
        f.ticks[g].store(static_cast<u32>(std::min<u64>(t >> 4, 0xffffffffu)), std::memory_order_relaxed);
        if (!t || length >= kSlept) continue;
        Entry& s = g_entries[g];
        add(s.ticks, t);
        if (t > s.longest.load(std::memory_order_relaxed)) s.longest.store(t, std::memory_order_relaxed);
    }
    g_walk_end = f.end.load(std::memory_order_relaxed);
    g_capped_then = g_capped.load(std::memory_order_relaxed);
    g_frames.store(n + 1, std::memory_order_release);
}

// The group the walk is in: the points before and after it, and its time
// between them.
struct InGroup {
    int group = -1;
    u64 w0 = 0, tasks = 0;
    Clock clock;
    void point(u32 after) {
        if (!g_points[group][after].load(std::memory_order_relaxed)) return;
        const Clock call;
        g_point(static_cast<u32>(group), after, load<u32>(game_address(kFrameStep)));
        g_now[kTaskCalls] += call.ticks();
    }
    void enter(u32 id) {
        if (id == 0) return;  // an empty entry
        group = group_of(id);
        point(0);
        w0 = waited_ns();
        tasks = 0;
        clock = Clock();
    }
    void leave() {
        if (group < 0) return;
        g_now[group] += clock.ticks();
        Entry& s = g_entries[group];
        if (tasks) add(s.tasks, tasks);
        if (const u64 w = waited_ns() - w0) add(s.waited, w);
        point(1);
        group = -1;
    }
};

// ---- The list -----------------------------------------------------------------

inline u32 entry_word(const Timeline* t, s32 at, u64 which) {
    return t->entries && at >= 0 && at < t->count ? load<u32>(t->entries + 8 * static_cast<u64>(at) + 4 * which) : 0;
}

// sub_143c4b0 for the one runner: the entry's phases, then the next entry.
inline s32 advance(Timeline* t) {
    ++ref<u32>(reinterpret_cast<u64>(t) + kTurns);
    if (t->entries) {
        if (t->phase == 1) {
            if (t->busy == 0) t->phase = 2;
        } else if (t->phase == 2) {
            if (t->meeting == 0) t->phase = 3;
        } else if (t->phase == 3) {
            if (++t->at >= t->count) {
                t->phase = 4;
                t->at = -1;
            } else {
                t->busy = t->meeting = 0;
                const u32 how = entry_word(t, t->at, 1);
                if (how == 4) t->meeting |= 1;
                else if (how == 2 && !MUTANT(4)) t->busy |= 1;
                t->phase = 1;
                if (!MUTANT(5)) game_function<LateFn>(kLateTasks)(load<u64>(game_address(kTaskManager)));
            }
        }
    }
    return t->at;
}

// sub_143f720: a group's queue, from the map's red-black tree.
inline u64 queue_of(u64 map, u32 id) {
    if (id == 0) return 0;
    const u64 head = load<u64>(map + 0x18);
    u64 found = head;
    for (u64 node = load<u64>(head + 8); !load<u8>(node + 0x19);) {
        if (load<u32>(node + 0x20) < id) node = load<u64>(node + 0x10);
        else found = node, node = load<u64>(node);
    }
    return found == head || load<u32>(found + 0x20) > id ? 0 : load<u64>(found + 0x28);
}

// sub_143ee10: the queue's next task, two words. Under its lock.
inline bool pop(u64 queue, u64 (&task)[2]) {
    const u64 lock = queue + 0x90;
    reinterpret_cast<GUEST_ABI int (*)(u64, s32)>(static_cast<std::uintptr_t>(load<u64>(load<u64>(lock) + 0x18)))(lock, -1);
    const bool any = load<u64>(queue + 0x78) != 0;
    if (any) {
        const u64 ring = load<u64>(load<u64>(queue + 0x58));
        const u64 slot = load<u64>(load<u64>(ring + 8) + 8 * (load<u64>(queue + 0x70) & (load<u64>(ring + 0x10) - 1)));
        task[0] = load<u64>(slot);
        task[1] = load<u64>(slot + 8);
        const u64 left = load<u64>(queue + 0x78) - 1;
        store<u64>(queue + 0x78, left);
        if (left) ++ref<u64>(queue + 0x70);
        else if (!MUTANT(6)) store<u64>(queue + 0x70, 0);
    }
    reinterpret_cast<GUEST_ABI int (*)(u64)>(static_cast<std::uintptr_t>(load<u64>(load<u64>(lock) + 0x28)))(lock);
    return any;
}

// sub_143d3b0: a task's call, with the frame's step. The scheduler is read
// before it and its count of the runner's tasks raised after it.
inline void call_task(const u64 (&task)[2], u32 group_id, u32 runner) {
    const u64 scheduler = load<u64>(game_address(kScheduler));
    TaskData data;
    data.vtable = game_address(kTaskDataVtable);
    data.step = MUTANT(1) ? 0 : load<u32>(game_address(kFrameStep));
    data.zero = 0;
    data.group_id = group_id;
    data.runner = runner;
    // The second word, where there is one, is the object whose slot 2 runs the
    // task; else the first one's slot 3.
    const u64 object = task[1] && !MUTANT(2) ? task[1] : task[0];
    const u64 slot = task[1] ? 0x10 : 0x18;
    reinterpret_cast<TaskFn>(static_cast<std::uintptr_t>(load<u64>(load<u64>(object) + slot)))(object, &data);
    if (!MUTANT(3)) ++ref<u32>(scheduler + static_cast<u64>(static_cast<s64>(static_cast<s32>(runner))) * 20 + 0x44);
}

// sub_143d040.
DECOMP_LEAF void task_walk(Walk* walk, const s32* runner) {
    if (*runner != 0) return g_original(walk, runner);
    Timeline* t = reinterpret_cast<Timeline*>(static_cast<std::uintptr_t>(walk->timeline));
    if (walk->last >= 0 && t->at > walk->last) return;
    const u64 called = g_now[kTaskCalls];
    const u64 since = g_walk_end ? less(less(__rdtsc(), g_walk_end), g_capped.load(std::memory_order_relaxed) - g_capped_then) : 0;
    const Clock clock;
    InGroup in;
    s32 entry = -1;
    u32 id = 0, how = 0;
    u64 queue = 0, task[2];
    s32 at = advance(t);
    while (t->phase != 4) {
        if (walk->last >= 0 && t->at > walk->last) break;
        if (t->at == at) {
            if (entry != at) {
                in.leave();
                entry = at;
                id = entry_word(t, entry, 0);
                how = entry_word(t, entry, 1);
                queue = queue_of(walk->queues, id);
                in.enter(id);
            }
            if (how == 1 || how == 2 || how == 3 || (how == 4 && t->busy != 0)) {
                if (pop(queue, task)) {
                    call_task(task, id, 0);
                    ++in.tasks;
                } else if (how == 2) {
                    if (t->at == entry) t->busy &= ~1u;
                }
            } else if (how == 4) {
                if (t->at == entry) t->meeting &= ~1u;
            }
        }
        at = advance(t);
    }
    in.leave();
    end_frame(less(since, called), called, clock.ticks());
}

GUEST_ABI void point(u32 group, u32 after, u32 step) {
    if (const TaskPointFn fn = g_point_fn.load(std::memory_order_acquire)) fn(static_cast<int>(group), after != 0, std::bit_cast<float>(step));
}

// ---- The reports ---------------------------------------------------------------

// The processor's clock by the host's, for good once a second of both has
// gone by: later on the machine may have slept, which only one of them counts.
std::atomic<double> g_per_ms{0};
double ticks_per_ms() {
    if (const double kept = g_per_ms.load(std::memory_order_relaxed); kept > 0) return kept;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g_t0).count();
    const double now = ms > 0 ? static_cast<double>(__rdtsc() - g_tsc0) / ms : 1;
    if (ms >= 1000) g_per_ms.store(now, std::memory_order_relaxed);
    return now;
}

const char* entry_name(int g) {
    return g < kTaskGroups     ? task_group_name(g)
           : g == kTaskCalls   ? "plugins' callbacks"
           : g == kTaskBetween ? "between two frames"
           : g == kTaskList    ? "the list itself"
                               : "others";
}

void report() {
    TaskLoopTotals t;
    if (!task_loop_totals(&t) || !t.frames) return;
    const double n = static_cast<double>(t.frames);
    double all = 0;
    for (const double ms : t.ms) all += ms;
    host_log("decomp: the main loop by task group, ms a frame over %llu frames: %.2f, of it %s; the list itself %.4f; the frame cap's wait %.2f",
             static_cast<ull>(t.frames), all / n, task_loop_most({}, t, 12).c_str(), t.ms[kTaskList] / n, t.capped / n);
}

}  // namespace

bool task_loop_totals(TaskLoopTotals* out) {
    if (decomp_placed("sub_143d040") != 1) return false;
    const double k = 1 / ticks_per_ms();
    out->frames = g_frames.load(std::memory_order_acquire);
    for (int g = 0; g < kTaskEntries; ++g) {
        const Entry& s = g_entries[g];
        out->tasks[g] = s.tasks.load(std::memory_order_relaxed);
        out->ms[g] = static_cast<double>(s.ticks.load(std::memory_order_relaxed)) * k;
        out->waited[g] = static_cast<double>(s.waited.load(std::memory_order_relaxed)) / 1e6;
        out->longest[g] = static_cast<double>(s.longest.load(std::memory_order_relaxed)) * k;
    }
    out->capped = static_cast<double>(g_capped.load(std::memory_order_relaxed)) * k;
    return true;
}

std::string task_loop_most(const TaskLoopTotals& from, const TaskLoopTotals& to, int n) {
    if (to.frames <= from.frames) return "";
    const double frames = static_cast<double>(to.frames - from.frames);
    double ms[kTaskEntries];
    int order[kTaskEntries];
    for (int g = 0; g < kTaskEntries; ++g) order[g] = g, ms[g] = (to.ms[g] - from.ms[g]) / frames;
    std::sort(order, order + kTaskEntries, [&](int a, int b) { return ms[a] > ms[b]; });
    std::string s;
    char b[48];
    for (int i = 0; i < n && i < kTaskEntries && ms[order[i]] >= 0.005; ++i) {
        const int g = order[i];
        std::snprintf(b, sizeof b, " %.2f", ms[g]);
        s += std::string(s.empty() ? "" : ", ") + entry_name(g) + b;
        if (const double w = (to.waited[g] - from.waited[g]) / frames; w >= 0.005) {
            std::snprintf(b, sizeof b, " (%.2f of it waiting)", w);
            s += b;
        }
    }
    return s;
}

std::string task_loop_longest(double ms) {
    const u64 frames = g_frames.load(std::memory_order_acquire);
    const double per_ms = ticks_per_ms();
    const u64 now = __rdtsc(), since = static_cast<u64>(ms * per_ms);
    const Frame* best = nullptr;
    u64 longest = 0;
    for (u64 i = 1; i < kRing && i <= frames; ++i) {
        const Frame& f = g_ring[(frames - i) % kRing];
        const u64 e = f.end.load(std::memory_order_relaxed), n = f.length.load(std::memory_order_relaxed);
        if (now > e && now - e > since) break;
        if (n > longest) longest = n, best = &f;
    }
    if (!best) return "";
    const auto ticks = [&](int g) { return best->ticks[g].load(std::memory_order_relaxed); };
    int order[kTaskEntries];
    for (int g = 0; g < kTaskEntries; ++g) order[g] = g;
    std::partial_sort(order, order + 4, order + kTaskEntries, [&](int a, int b) { return ticks(a) > ticks(b); });
    char b[32];
    std::snprintf(b, sizeof b, "%.1f ms", static_cast<double>(longest) / per_ms);
    std::string s = b;
    for (int i = 0; i < 4; ++i) {
        const double t = static_cast<double>(static_cast<u64>(ticks(order[i])) << 4) / per_ms;
        if (t < 0.05) break;
        std::snprintf(b, sizeof b, " %.1f", t);
        s += std::string(i ? ", " : ": ") + entry_name(order[i]) + b;
    }
    return s;
}

void task_loop_capped(std::uint64_t ticks) {
    if (ticks < kSlept) add(g_capped, ticks);
    ticks_per_ms();  // once a frame from the start on: settled within its second
}
void task_loop_called(std::uint64_t ticks) {
    if (ticks < kSlept) g_now[kTaskCalls] += ticks;
}
double task_loop_ticks_per_ms() { return ticks_per_ms(); }

void task_loop_points(TaskPointFn fn) { g_point_fn.store(fn, std::memory_order_release); }
bool task_loop_point(int group, bool after, bool on) {
    if (group < 0 || group >= kTaskGroups || decomp_placed("sub_143d040") != 1) return false;
    g_points[group][after].store(on, std::memory_order_release);
    return true;
}

void decomp_task_runner_add() {
    g_point = reinterpret_cast<PointFn>(thunk_wrap(reinterpret_cast<void*>(&point)));
    g_waits = main_thread_waited_counters();
    g_tsc0 = __rdtsc();
    g_t0 = std::chrono::steady_clock::now();
    DecompFunction fn{"sub_143d040", "tasks", kWalk, kWalkEntry, sizeof(kWalkEntry), reinterpret_cast<void*>(&task_walk),
                      DecompKind::Leaf};
    fn.original = reinterpret_cast<void**>(&g_original);
    fn.report = &report;
    decomp_add(fn);
}
