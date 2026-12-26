// The frame's runner (decomp/tasks/runner.cpp) with the game's own code
// (tests/decomp/eboot_kit.h).
//
//   - The walk (0x143d040): the game's version and ours over the same random
//     lists - every way an entry is run, queues empty and full and wrapped
//     around, ids with no queue, a last entry wanted, a walk begun by the
//     game's own function or resumed anywhere; tasks and late registrations
//     that put tasks into queues, move the list's position or set its flags
//     while it runs - make the same calls in the same order with the same
//     data and leave every byte the same: the list, the queues, the runner's
//     counts.
//   - The clock around it: every group's tasks, time and waits are its own,
//     the time between two frames is counted, the frame cap's wait is no
//     group's, the ring names the longest frame, a group we do not know lands
//     among the others, ids that change are found again; a frame in which the
//     machine slept, its clock going on or beginning anew, is in no sum.
//   - Callbacks: before and after their group, once a frame, also for a group
//     with no task, in the order they were asked for, one added on the way.
//   - Any runner but the first goes to the game's version.
//
// Six deliberate mistakes must be caught, and the entry holds the
// instructions written against. Skips without the 1.09 eboot.
#include <x86intrin.h>
static unsigned long long g_clock_jump = 0;  // how far the processor's clock is from itself
static unsigned long long g_hand_clock = 0;  // the clock's test has one of its own, which a busy machine takes nothing of; 0: the processor's
static inline unsigned long long jumped_rdtsc() { return g_hand_clock ? g_hand_clock += 25 : __rdtsc() + g_clock_jump; }
#undef __rdtsc
#define __rdtsc() jumped_rdtsc()

#define DECOMP_TASK_RUNNER_MUTANTS
int g_runner_mutant = 0;
#include "decomp/tasks/runner.cpp"

#include "eboot_kit.h"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

void* thunk_wrap(void* fn) { return fn; }
int decomp_placed(const char* name) { return std::strcmp(name, "sub_143d040") == 0; }
static std::atomic<std::uint64_t> g_fake_waits[3];
const std::atomic<std::uint64_t>* main_thread_waited_counters() { return g_fake_waits; }

namespace {

const char* const kTest = "task_runner_test";
int g_failed = 0;
bool g_quiet = false;
#define CHECK(c)                                                                    \
    do {                                                                            \
        if (!(c)) {                                                                 \
            ++g_failed;                                                             \
            if (!g_quiet) std::printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); \
        }                                                                           \
    } while (0)

constexpr u64 kBegin = 0x143c360, kName = 0x1389070, kWide = 0x2bc0e00, kNarrow = 0x2da2a50;

// ---- What the game keeps ------------------------------------------------------
constexpr int kQueues = 100, kRingSize = 16, kTasks = 64, kEntries = 100;
struct Node {
    u64 left, parent, right;
    u8 colour, nil, pad[6];
    u32 key, pad2;
    u64 queue;
};
static_assert(offsetof(Node, nil) == 0x19 && offsetof(Node, key) == 0x20 && offsetof(Node, queue) == 0x28);
struct Ring {
    u64 proxy, table, capacity;
};
struct Queue {
    u8 pad[0x58];
    u64 ring;  // of a pointer to the ring
    u8 pad2[0x10];
    u64 head, count;
    u8 pad3[0x10];
    u64 lock;  // the lock's vtable
};
static_assert(offsetof(Queue, head) == 0x70 && offsetof(Queue, count) == 0x78 && offsetof(Queue, lock) == 0x90);
struct Task {  // an object with a vtable
    u64 vtable, what;
    s64 a, b;
};
// Everything a walk reads or writes, so that two walks can start the same.
struct World {
    alignas(16) u8 walk[0x60];
    alignas(16) u8 list[0x100];
    u32 entries[kEntries][2];
    u64 map[4];
    Node nodes[kQueues + 1];  // the last is the head
    Queue queues[kQueues];
    Ring rings[kQueues];
    u64 ring_at[kQueues];
    u64 tables[kQueues][kRingSize];
    u64 pairs[kQueues][kRingSize][2];
    Task first[kTasks], second[kTasks];
    u8 scheduler[2][0x200];
    u64 late[2];  // what the next late registrations put in
    u32 lates, pushes;
} g_w;

struct Event {
    u64 kind, a, b, c, d;
    bool operator==(const Event& o) const { return kind == o.kind && a == o.a && b == o.b && c == o.c && d == o.d; }
};
std::vector<Event> g_events;
void (*g_inside)(u64 what) = nullptr;

Timeline* list() { return reinterpret_cast<Timeline*>(g_w.list); }

void push(u64 q, int first, int second) {
    Queue& queue = g_w.queues[q % kQueues];
    if (queue.count >= kRingSize) return;
    u64* pair = g_w.pairs[q % kQueues][(queue.head + queue.count) % kRingSize];
    pair[0] = reinterpret_cast<u64>(&g_w.first[first % kTasks]);
    pair[1] = second < 0 ? 0 : reinterpret_cast<u64>(&g_w.second[second % kTasks]);
    ++queue.count;
}

// A task's work: 0 nothing, 1 a task into a queue, 2 the position moved,
// 3 the entry's flag turned over, 4 another scheduler and another step from
// here on, 5 the first phase's flag taken back. A walk always ends: a flag
// stays set only in the kind of entry that takes it back, and the tasks a
// walk adds are counted.
void work(const Task& t) {
    switch (t.what) {
        case 1:
            if (g_w.pushes++ < 40) push(static_cast<u64>(t.a), static_cast<int>(t.b), t.b % 3 ? static_cast<int>(t.b) : -1);
            break;
        case 2:
            list()->at += static_cast<s32>(t.a % 3);
            if (entry_word(list(), list()->at, 1) != 2) list()->busy = 0;
            if (entry_word(list(), list()->at, 1) != 4) list()->meeting = 0;
            break;
        case 3:
            if (entry_word(list(), list()->at, 1) == 2) list()->busy ^= 1;
            break;
        case 5: list()->busy = 0; break;
        case 4:
            store<u64>(game_address(kScheduler), reinterpret_cast<u64>(g_w.scheduler[1]));
            store<u32>(game_address(kFrameStep), static_cast<u32>(t.b));
            break;
        default: break;
    }
}
void note(u64 object, const TaskData* d, u64 slot) {
    const u64 counts = load<u32>(g_w.scheduler[0], 0x44) + (static_cast<u64>(load<u32>(g_w.scheduler[1], 0x44)) << 32);
    g_events.push_back({slot, object, d->vtable, d->step | static_cast<u64>(d->group_id) << 32, d->runner ^ counts});
    if (g_inside) g_inside(d->group_id);
    work(*reinterpret_cast<const Task*>(static_cast<std::uintptr_t>(object)));
}
GUEST_ABI void slot_wrong() { g_events.push_back({99, 0, 0, 0, 0}); }
GUEST_ABI void slot2(u64 object, const TaskData* d) { note(object, d, 2); }
GUEST_ABI void slot3(u64 object, const TaskData* d) { note(object, d, 3); }
void ends() {
    if (g_events.size() > 20000) std::printf("%s: a walk without an end\n", kTest), std::fflush(stdout), std::_Exit(1);
}
GUEST_ABI int lock(u64 object, s32 wait) { return g_events.push_back({10, object, static_cast<u64>(static_cast<s64>(wait)), 0, 0}), ends(), 0; }
GUEST_ABI int unlock(u64 object) { return g_events.push_back({11, object, 0, 0, 0}), 0; }
GUEST_ABI void late(u64 manager) {
    g_events.push_back({12, manager, static_cast<u64>(static_cast<s64>(list()->at)), list()->phase | static_cast<u64>(list()->busy) << 32, 0});
    if (g_w.lates++ % 5 == 1 && g_w.late[1]) push(g_w.late[0] + g_w.lates, static_cast<int>(g_w.late[1] % kTasks), -1);
}
GUEST_ABI const char16_t* name(u64, u32) { return u"name"; }
// The string the game makes of the name: seven characters fit in it.
GUEST_ABI void wide(u64 string, const char16_t*) {
    store<u16>(string + 8, 0);
    store<u64>(string + 0x18, 0);
    store<u64>(string + 0x20, 7);
    store<u64>(string + 0x28, 0);
}
GUEST_ABI void narrow() {}

u64 g_first_vtable[7], g_second_vtable[7], g_lock_vtable[7];

// A tree over ids[lo, hi), sorted; `skew` leans it over.
u64 tree(const std::vector<std::pair<u32, u64>>& ids, std::size_t lo, std::size_t hi, u64 parent, int skew) {
    const u64 head = reinterpret_cast<u64>(&g_w.nodes[kQueues]);
    if (lo >= hi) return head;
    const std::size_t mid = skew == 1 ? lo : skew == 2 ? hi - 1 : (lo + hi) / 2;
    Node& n = g_w.nodes[mid];
    n = {};
    n.key = ids[mid].first;
    n.queue = ids[mid].second;
    n.parent = parent;
    n.left = tree(ids, lo, mid, reinterpret_cast<u64>(&n), skew);
    n.right = tree(ids, mid + 1, hi, reinterpret_cast<u64>(&n), skew);
    return reinterpret_cast<u64>(&n);
}

void clear_world() {
    std::memset(&g_w, 0, sizeof g_w);
    for (int q = 0; q < kQueues; ++q) {
        Queue& queue = g_w.queues[q];
        g_w.rings[q] = {0, reinterpret_cast<u64>(g_w.tables[q]), kRingSize};
        g_w.ring_at[q] = reinterpret_cast<u64>(&g_w.rings[q]);
        queue.ring = reinterpret_cast<u64>(&g_w.ring_at[q]);
        queue.lock = reinterpret_cast<u64>(g_lock_vtable);
        for (int i = 0; i < kRingSize; ++i) g_w.tables[q][i] = reinterpret_cast<u64>(g_w.pairs[q][i]);
    }
    for (int i = 0; i < kTasks; ++i) {
        g_w.first[i].vtable = reinterpret_cast<u64>(g_first_vtable);
        g_w.second[i].vtable = reinterpret_cast<u64>(g_second_vtable);
    }
    Walk* w = reinterpret_cast<Walk*>(g_w.walk);
    w->queues = reinterpret_cast<u64>(g_w.map);
    w->timeline = reinterpret_cast<u64>(g_w.list);
    w->last = -1;
    store<u64>(reinterpret_cast<u64>(g_w.walk) + 0x40, 15);  // the name: a string of 15 at most, in place
    Timeline* t = list();
    t->entries = reinterpret_cast<u64>(g_w.entries);
    t->at = -1;
    store<u64>(game_address(kScheduler), reinterpret_cast<u64>(g_w.scheduler[0]));
    store<u64>(game_address(kTaskManager), 0x1122334455667788ull);
}

void set_map(std::vector<std::pair<u32, u64>> ids, int skew) {
    std::sort(ids.begin(), ids.end());
    Node& head = g_w.nodes[kQueues];
    head = {};
    head.nil = 1;
    head.parent = tree(ids, 0, ids.size(), reinterpret_cast<u64>(&head), skew);
    head.left = head.right = reinterpret_cast<u64>(&head);
    g_w.map[3] = reinterpret_cast<u64>(&head);
}

// ---- The game's walk against ours ----------------------------------------------
struct Counts {
    u64 walks = 0, tasks = 0, entries = 0, late = 0;
};
int differential(int turns, std::uint64_t seed, Counts* counts = nullptr) {
    const int before = g_failed;
    eboot_kit::Rng rng(seed);
    const WalkFn game = eboot_kit::fn<WalkFn>(kWalk);
    const auto begin = eboot_kit::fn<GUEST_ABI void (*)(Timeline*)>(kBegin);
    static World start, after;
    for (int i = 0; i < turns; ++i) {
        clear_world();
        const int queues = rng.range(1, 12), entries = rng.range(0, 14);
        std::vector<std::pair<u32, u64>> ids;
        for (int q = 0; q < queues; ++q) ids.push_back({rng.u32() | 1u << q, reinterpret_cast<u64>(&g_w.queues[q])});
        const bool wild = rng.chance(0.3);  // tasks that reach into the list
        for (int k = 0; k < kTasks; ++k)
            for (Task* t : {&g_w.first[k], &g_w.second[k]}) {
                t->what = rng.chance(0.25) ? 1 : wild && rng.chance(0.15) ? static_cast<u64>(rng.range(2, 4)) : 0;
                t->a = rng.range(0, 100);
                t->b = rng.range(0, 1000);
            }
        for (int q = 0; q < queues; ++q) {
            g_w.queues[q].head = static_cast<u64>(rng.chance(0.5) ? 0 : rng.range(0, 1000));
            for (int k = rng.chance(0.3) ? 0 : rng.range(1, 6); k > 0; --k) push(static_cast<u64>(q), rng.range(0, kTasks - 1), rng.chance(0.5) ? -1 : rng.range(0, kTasks - 1));
        }
        set_map(ids, rng.range(0, 3));
        Timeline* t = list();
        t->count = entries;
        if (entries == 0 && rng.chance(0.5)) t->entries = 0;
        for (int e = 0; e < entries; ++e) {
            const u32 how = rng.chance(0.55) ? 2u : static_cast<u32>(rng.range(0, 5));
            // A group without a queue has none of a queue's ways.
            const bool none = (how == 0 || how == 4 || how == 5) && !wild && rng.chance(0.5);
            g_w.entries[e][0] = none ? 0 : ids[static_cast<std::size_t>(rng.range(0, queues - 1))].first;
            g_w.entries[e][1] = how;
        }
        for (int s = 0; s < 2; ++s)
            for (u8& b : g_w.scheduler[s]) b = static_cast<u8>(rng.u32());
        g_w.late[0] = rng.next() % kQueues, g_w.late[1] = rng.next() % kTasks;
        g_w.list[0x60] = rng.chance(0.5) ? 1 : 0;  // other runners there: nothing to the first
        if (rng.chance(0.2)) reinterpret_cast<Walk*>(g_w.walk)->last = rng.range(-3, entries + 1);
        const u32 step = rng.u32();
        store<u32>(game_address(kFrameStep), step);
        if (t->entries == 0) t->phase = 4;  // nothing would end it
        else if (rng.chance(0.8)) begin(t);
        else {
            t->at = rng.range(0, std::max(0, entries - 1));
            t->phase = rng.range(1, 4);
            t->busy = rng.chance(0.5) ? 1 : 0;
            t->meeting = rng.chance(0.3) ? 1 : 0;
            const u32 how = entries ? g_w.entries[t->at][1] : 0;
            if (how != 2) t->busy = 0;
            if (how != 4) t->meeting = 0;
            if (how == 4 && t->phase == 1 && rng.chance(0.7)) {
                // A meeting point still busy runs its queue; one of its tasks takes the flag back.
                g_w.first[7].what = 5;
                Queue* queue = nullptr;
                for (const auto& [id, at] : ids)
                    if (id == g_w.entries[t->at][0]) queue = reinterpret_cast<Queue*>(static_cast<std::uintptr_t>(at));
                if (queue) {
                    t->busy = 1;
                    push(static_cast<u64>(queue - g_w.queues), 7, -1);
                }
            }
        }
        std::memcpy(&start, &g_w, sizeof g_w);
        const s32 runner = 0;
        std::vector<Event> events;
        for (int ours = 0; ours < 2; ++ours) {
            std::memcpy(&g_w, &start, sizeof g_w);
            store<u32>(game_address(kFrameStep), step);
            store<u64>(game_address(kScheduler), reinterpret_cast<u64>(g_w.scheduler[0]));
            g_events.clear();
            if (ours) {
                task_walk(reinterpret_cast<Walk*>(g_w.walk), &runner);
                CHECK(events == g_events);
                CHECK(std::memcmp(&after, &g_w, sizeof g_w) == 0);
            } else {
                game(reinterpret_cast<Walk*>(g_w.walk), &runner);
                std::memcpy(&after, &g_w, sizeof g_w);
                events = g_events;
            }
        }
        if (counts) {
            ++counts->walks;
            counts->entries += static_cast<u64>(entries);
            for (const Event& e : events) counts->tasks += e.kind == 2 || e.kind == 3, counts->late += e.kind == 12;
        }
        if (g_quiet && g_failed != before) break;
    }
    return g_failed - before;
}

// ---- The clock -------------------------------------------------------------------
alignas(16) u8 g_group_objects[kTaskGroups][0x60];
u64 g_group_table[1 + kTaskGroups];

// The game's own shape: every group in turn, its tasks run one after the other.
// tasks[g] are put into group g's queue at each frame().
int g_tasks[kTaskGroups];
void game_list(u32 base) {
    clear_world();
    std::vector<std::pair<u32, u64>> ids;
    for (int g = 0; g < kTaskGroups; ++g) {
        const u32 id = base + static_cast<u32>(g) * 7;
        g_group_table[1 + g] = reinterpret_cast<u64>(g_group_objects[g]);
        store<u32>(g_group_table[1 + g] + 0x5c, id);
        ids.push_back({id, reinterpret_cast<u64>(&g_w.queues[g])});
        g_w.entries[g][0] = id;
        g_w.entries[g][1] = 2;
        g_tasks[g] = 0;
    }
    // One entry of a group the game's table does not hold.
    ids.push_back({5, reinterpret_cast<u64>(&g_w.queues[kTaskGroups])});
    g_w.entries[kTaskGroups][0] = 5;
    g_w.entries[kTaskGroups][1] = 2;
    list()->count = kEntries;  // empty ones after them, as in the game
    set_map(ids, 0);
    store<u64>(game_address(kTaskGroupSlot), reinterpret_cast<u64>(g_group_table));
}
void frame() {
    for (int g = 0; g < kTaskGroups; ++g)
        for (int k = 0; k < g_tasks[g]; ++k) push(static_cast<u64>(g), k, -1);
    list()->phase = 0;
    eboot_kit::fn<GUEST_ABI void (*)(Timeline*)>(kBegin)(list());
    const s32 runner = 0;
    g_events.clear();
    task_walk(reinterpret_cast<Walk*>(g_w.walk), &runner);
}

TaskLoopTotals totals() {
    TaskLoopTotals t;
    CHECK(task_loop_totals(&t));
    return t;
}
u64 g_us = 1;
void spin(u64 us) {
    if (g_hand_clock) {
        g_hand_clock += us * g_us;
        return;
    }
    for (const u64 t0 = __rdtsc(); __rdtsc() - t0 < us * g_us;) _mm_pause();
}

void cap(u64 us) {
    const u64 t0 = __rdtsc();
    spin(us);
    task_loop_capped(__rdtsc() - t0);
}

u64 all_ticks() {
    u64 n = 0;
    for (const Entry& e : g_entries) n += e.ticks.load();
    return n;
}

int g_frame_no = 0;
void the_clock() {
    const double rate = g_per_ms.exchange(2.5e6);
    const u64 began = __rdtsc();
    g_hand_clock = began;
    g_us = static_cast<u64>(ticks_per_ms() / 1000);
    CHECK(g_us == 2500);
    game_list(1000);
    // Before the game has made its table every group is one of the others.
    store<u64>(game_address(kTaskGroupSlot), 0);
    g_tasks[3] = 2;
    const TaskLoopTotals none = totals();
    frame();
    CHECK(totals().tasks[kTaskOthers] == none.tasks[kTaskOthers] + 2 && totals().frames == none.frames + 1);
    // Ten frames: two tasks in group 0, one of 300 us in the map's with a wait noted, one in the last; the map's of
    // the fourth frame lasts 5 ms. 200 us between two frames, and 150 us of a plugin's; 100 us of another's before the
    // map's. The frame cap waits 5 ms between two frames, as the game has it, and 1 ms in the last group's task.
    game_list(1000);
    g_tasks[0] = 2, g_tasks[18] = 1, g_tasks[75] = 1;
    push(kTaskGroups, 0, -1);  // the unknown group's, once
    g_inside = [](u64 id) {
        if (id == 1000 + 75 * 7) cap(1000);
        if (id != 1000 + 18 * 7) return;
        spin(g_frame_no == 3 ? 5000 : 300);
        g_fake_waits[g_frame_no % 3].fetch_add(1000000, std::memory_order_relaxed);
    };
    task_loop_points([](int group, bool after, float) {
        CHECK(group == 18 && !after);
        spin(100);
    });
    CHECK(task_loop_point(18, false, true));
    frame();
    const TaskLoopTotals a = totals();
    const u64 end = g_walk_end, capped = g_capped.load(), ticks = all_ticks();
    game_list(1000);
    g_tasks[0] = 2, g_tasks[18] = 1, g_tasks[75] = 1;
    push(kTaskGroups, 0, -1);
    for (g_frame_no = 0; g_frame_no < 10; ++g_frame_no) {
        spin(200);
        cap(5000);
        const u64 t0 = __rdtsc();
        spin(150);
        task_loop_called(__rdtsc() - t0);
        frame();
    }
    g_inside = nullptr;
    CHECK(task_loop_point(18, false, false));
    const TaskLoopTotals b = totals();
    // Every moment is one entry's, but for the few ticks between two looks at the clock.
    const u64 took = g_walk_end - end - (g_capped.load() - capped), said = all_ticks() - ticks;
    CHECK(said <= took && took - said < 50 * g_us);
    CHECK(b.frames - a.frames == 10);
    CHECK(b.tasks[0] - a.tasks[0] == 20 && b.tasks[18] - a.tasks[18] == 10 && b.tasks[75] - a.tasks[75] == 10);
    CHECK(b.tasks[kTaskOthers] - a.tasks[kTaskOthers] == 1 && b.tasks[42] == a.tasks[42]);
    const double map = b.ms[18] - a.ms[18], between = b.ms[kTaskBetween] - a.ms[kTaskBetween];
    const double calls = b.ms[kTaskCalls] - a.ms[kTaskCalls], list = b.ms[kTaskList] - a.ms[kTaskList];
    CHECK(map >= 7.7 && map < 7.8);
    CHECK(b.ms[0] - a.ms[0] < 0.1 && b.ms[75] - a.ms[75] < 0.1 && list < 0.1);
    CHECK(b.waited[18] - a.waited[18] > 9.99 && b.waited[18] - a.waited[18] < 10.01 && b.waited[0] == a.waited[0]);
    CHECK(b.longest[18] >= 5 && b.longest[18] < 5.1);
    CHECK(between >= 2 && between < 2.1);
    CHECK(calls >= 2.5 && calls < 2.6);
    CHECK(b.capped - a.capped >= 60 && b.capped - a.capped < 60.1 && b.longest[75] < 0.1);
    const std::string word = task_loop_longest(1000);
    CHECK(word.find(" ms: MoveMapStep ") != std::string::npos);
    CHECK(task_loop_longest(0).empty());
    if (!g_quiet)
        std::printf("%s: ten frames: the map %.3f ms, between them %.3f, the callbacks %.3f, the cap's wait %.3f, the list itself %.4f a frame, "
                    "unsaid %.4f in all; the longest: %s\n",
                    kTest, map, between, calls, b.capped - a.capped, list / 10,
                    static_cast<double>(took - said) / static_cast<double>(g_us) / 1000, word.c_str());
    // The processor's clock again, from where the test's stands.
    const u64 ended = g_hand_clock;
    g_hand_clock = 0;
    const u64 behind = ended - __rdtsc();
    g_clock_jump += behind;
    g_tsc0 += behind;
    g_per_ms.store(rate);
    g_us = static_cast<u64>(ticks_per_ms() / 1000);
    // Another table (the ids change): found again.
    game_list(50000);
    g_tasks[40] = 1;
    const TaskLoopTotals c = totals();
    frame();
    const TaskLoopTotals d = totals();
    CHECK(d.tasks[40] - c.tasks[40] == 1 && d.tasks[kTaskOthers] == c.tasks[kTaskOthers]);
    // More frames than the ring keeps.
    for (int f = 0; f < 200; ++f) frame();
    CHECK(totals().frames - d.frames == 200 && !task_loop_longest(1000).empty());
}

// The machine sleeps in a group's task, in the frame cap's wait and in a
// callback: an hour by the processor's clock, or that begins anew.
void a_sleep() {
    while (g_per_ms.load() == 0) {
        spin(1000);
        ticks_per_ms();
    }
    const double rate = ticks_per_ms();
    const u64 hour = static_cast<u64>(rate * 3600e3);
    static u64 jump;
    static int where;
    g_inside = [](u64 id) {
        if (id == 1000 + 18 * 7 && where == 0) g_clock_jump += jump;
    };
    for (where = 0; where < 3; ++where) {
        for (const bool anew : {false, true}) {
            game_list(1000);
            g_tasks[18] = 1;
            jump = 0;
            frame();
            const TaskLoopTotals a = totals();
            jump = anew ? 1000 - __rdtsc() : hour;
            const u64 t0 = __rdtsc();
            if (where) g_clock_jump += jump;
            if (where == 1) task_loop_capped(__rdtsc() - t0);
            if (where == 2) task_loop_called(__rdtsc() - t0);
            frame();
            const TaskLoopTotals b = totals();
            CHECK(b.frames == a.frames + 1 && b.tasks[18] == a.tasks[18] + 1 && b.capped == a.capped);
            for (int g = 0; g < kTaskEntries; ++g) CHECK(b.ms[g] - a.ms[g] < 1000 && b.longest[g] < 1000);
            const std::string word = task_loop_longest(1e9);
            if (anew) {
                CHECK(std::atof(word.c_str()) < 1000);
            } else {
                for (int g = 0; g < kTaskEntries; ++g) CHECK(b.ms[g] == a.ms[g]);
                // The ring says what it was in: 2^36 ticks of it, which its word can hold.
                CHECK(word.rfind("3600", 0) == 0 && word.find(where ? ": between two frames " : ": MoveMapStep ") != std::string::npos);
                CHECK(std::atof(word.c_str() + word.find_last_of(' ')) > static_cast<double>(kSlept) / rate * 0.99);
            }
            jump = 0;
            frame();
            const TaskLoopTotals c = totals();
            CHECK(c.ms[18] > b.ms[18] && c.ms[18] - b.ms[18] < 1000 && c.longest[18] < 1000);  // and on as before
            CHECK(ticks_per_ms() == rate);
            for (u64 i = 0; i < kRing; ++i) frame();
        }
    }
    g_inside = nullptr;
}

int g_to_original = 0;
GUEST_ABI void original(Walk*, const s32*) { ++g_to_original; }
void several_runners() {
    game_list(1000);
    g_original = &original;
    const u64 frames = totals().frames;
    const s32 second = 1;
    task_walk(reinterpret_cast<Walk*>(g_w.walk), &second);
    CHECK(g_to_original == 1 && totals().frames == frames);
}

// A group's number before it, 100 more after it; 0 for a task of group 48, -1 for one of another.
std::vector<int> g_order;
void points() {
    game_list(1000);
    store<float>(game_address(kFrameStep), 0.0123f);
    task_loop_points([](int group, bool after, float step) {
        g_order.push_back(group + (after ? 100 : 0));
        CHECK(step == 0.0123f);
    });
    CHECK(task_loop_point(48, false, true) && task_loop_point(48, true, true) && task_loop_point(50, true, true));
    CHECK(!task_loop_point(-1, false, true) && !task_loop_point(kTaskGroups, false, true));
    g_tasks[47] = 1, g_tasks[48] = 2;
    g_inside = [](u64 id) { g_order.push_back(id == 1000 + 48 * 7 ? 0 : -1); };
    g_order.clear();
    frame();
    CHECK((g_order == std::vector<int>{-1, 48, 0, 0, 148, 150}));  // group 50 has no task: its point is reached all the same
    // One no longer asked for and another asked for while the list runs.
    g_inside = [](u64 id) {
        g_order.push_back(id == 1000 + 48 * 7 ? 0 : -1);
        if (id == 1000 + 47 * 7) task_loop_point(48, false, false), task_loop_point(49, false, true);
    };
    g_order.clear();
    frame();
    CHECK((g_order == std::vector<int>{-1, 0, 0, 148, 49, 150}));
    g_inside = nullptr;
    // The names: the game's, and the short ones, each of one group.
    for (int g = 0; g < kTaskGroups; ++g) {
        CHECK(task_group_index(task_group_name(g)) == g && task_group_index(bb::SPRJ_TASK_GROUP_NAMES[g]) == g);
        for (int h = 0; h < g; ++h) CHECK(std::strcmp(task_group_name(g), task_group_name(h)) != 0);
    }
    CHECK(task_group_index("MoveMapStep") == 18 && task_group_index("RemoStep") == 17 && task_group_index("movemapstep") == -1);
    CHECK(task_group_index("") == -1 && task_group_index(nullptr) == -1);
}

}  // namespace

int main() {
    alarm(100);  // a walk that never ends
    eboot_kit::load(kTest);
    for (int i = 0; i < 7; ++i) g_first_vtable[i] = g_second_vtable[i] = g_lock_vtable[i] = reinterpret_cast<u64>(&slot_wrong);
    g_first_vtable[3] = reinterpret_cast<u64>(&slot3);
    g_second_vtable[2] = reinterpret_cast<u64>(&slot2);
    g_lock_vtable[3] = reinterpret_cast<u64>(&lock);
    g_lock_vtable[5] = reinterpret_cast<u64>(&unlock);
    eboot_kit::stub(kLateTasks, reinterpret_cast<const void*>(&late));
    eboot_kit::stub(kName, reinterpret_cast<const void*>(&name));
    eboot_kit::stub(kWide, reinterpret_cast<const void*>(&wide));
    eboot_kit::stub(kNarrow, reinterpret_cast<const void*>(&narrow));
    CHECK(std::memcmp(eboot_kit::file_at(kTest, kWalk), kWalkEntry, sizeof kWalkEntry) == 0);
    decomp_task_runner_add();
    store<u64>(game_address(kTaskGroupSlot), 0);
    Counts n;
    const int bad = differential(100000, 1, &n);
    std::printf("%s: %llu walks of the game's and ours, %llu entries, %llu tasks, %llu late registrations: %d differences\n", kTest,
                static_cast<ull>(n.walks), static_cast<ull>(n.entries), static_cast<ull>(n.tasks), static_cast<ull>(n.late), bad);
    CHECK(n.tasks > 100000 && n.late > 100000);
    the_clock();
    a_sleep();
    several_runners();
    points();
    report();
    int caught = 0;
    const int real = g_failed;
    g_quiet = true;
    constexpr int kMutants = 6;
    for (g_runner_mutant = 1; g_runner_mutant <= kMutants; ++g_runner_mutant) {
        if (differential(3000, 7)) ++caught;
        else std::printf("%s: mistake %d was not caught\n", kTest, g_runner_mutant);
    }
    g_runner_mutant = 0;
    g_failed = real + (caught == kMutants ? 0 : 1);
    std::printf("%s: %d of %d deliberate mistakes caught; %s\n", kTest, caught, kMutants, g_failed ? "FAILED" : "ok");
    return g_failed ? 1 : 0;
}
