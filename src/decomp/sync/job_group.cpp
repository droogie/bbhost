// The work pools' job groups (docs/decomp.md): what the game waits on for the
// jobs it has queued (decomp/sync/ez_work.cpp runs them). A group is 0x38
// bytes, made by sub_2432f40(holder) - most likely the CSEzWorkSyncObject that
// Dark Souls III's RTTI names beside CSEzWork: a reference count (+0x8), a
// Dantelion2 event (+0x10: its vtable, a mutex, a condition variable and, at
// +0x18 of it, a word - 1 made, 2 set, 4 somebody waits) and the jobs left
// (+0x30). A job queued into the group counts them up; one that has run counts
// them down and, as the last, sets the event; whoever wants the jobs done
// calls the event's wait (slot 3 of its vtable) without a limit.
//
// The event is reset when the group is made and never again. So whenever all
// the jobs queued so far have run before the next one is queued - quick jobs,
// queued one at a time while the pool's threads are awake - the event is set
// with jobs still to come and stays set, and the wait for the group returns at
// once however many of them are still running. The queueing functions that
// hold a count of their own meanwhile are safe; those that don't are the ones
// every frame uses for the characters (sub_1e64e80, sub_1e65020, sub_1e651c0,
// sub_1e652d0: a job a character) and for the menus' movies (sub_235b140: an
// Advance a movie; a count is held there for each job, not for all). The main
// thread then goes on beside jobs it takes for done.
//
// What it most likely did to us: a loading screen on a Steam Deck that never
// ended. The wait for the menus' movies had ended with a new HUD's first
// Advance still running, the main thread went on into the same movie - making
// the HUD's item is sixty look-ups in it, under no lock - and the list of
// Scaleform's garbage collector became a circle, which its collection never
// leaves.
//
// Ours makes the wait what its callers take it for. The group is the game's,
// made by the game's function; then its event gets a vtable of ours, the
// class's own but for two slots:
//
//   - the wait (slot 3) ends when the event is set and no job is left. With
//     jobs left it takes the event back, reads the count again and waits
//     again: a job counts down before it sets, so a count above zero after the
//     reset has its set still to come. At the end the event is left set, as
//     the game's is.
//   - the poll (slot 4: 0 when set) says so only when no job is left.
//
// The waiter has the pool's threads woken before every wait (by the queueing,
// sub_24320b0, or with sub_2432200), so waiting for all the jobs ends. Bounded
// all the same: after thirty seconds it goes on as the game's wait does, and
// the log says so - longer than a job waits for a lock itself (the HUD's
// update for its movie's: ten seconds, engine/sf_text_layout.cpp), so that
// what the job works on is not taken down while it waits.
// BBHOST_JOB_GROUP_WAIT=0: the game's wait; the exit report counts the waits
// that ended early either way.
//
// Leaves: the maker is entered from the game's code and the event's slots are
// called through its vtable, on the game's threads - they call the game's own
// functions and count in globals. Only the word about a bound that ran out
// goes through a thunk.
#include "decomp/decomp.h"
#include "decomp/guest.h"

#include "core/thunk.h"
#include "log.h"

#include <immintrin.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using namespace decomp;

// tests/decomp/job_group_test.cpp builds this file with mutants: small wrong
// turns it switches on one at a time and must catch.
#ifdef DECOMP_JOB_GROUP_MUTANTS
extern int g_group_mutant;
#define MUTANT(n) (g_group_mutant == (n))
#else
#define MUTANT(n) false
#endif

namespace {

constexpr u64 kMakeGroup = 0x2432f40;    // (holder): a new group into it, the old one's reference given back
constexpr u64 kEventSet = 0x247e780;     // (event, 1 set or 0 reset): wakes who waits
constexpr u64 kEventVtable = 0x56b97a0;  // the event's class: two words before it, both 0, and six slots
constexpr int kSlotsBefore = 2, kSlots = 6;
constexpr int kWaitSlot = 3, kPollSlot = 4;

// push rbp; mov rbp, rsp; push r15; push r14; push rbx; push rax;
// mov r14, rdi (13 bytes, whole instructions; a rip-relative lea follows).
constexpr std::uint8_t kEntry[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x49, 0x89, 0xfe};

constexpr u64 kGroupEvent = 0x10;  // the group's event
constexpr u64 kEventLeft = 0x20;   // from the event: the group's count of jobs left (group + 0x30)

constexpr u32 kForever = 0xffffffff;   // a wait's microseconds: no limit (what every caller passes)
constexpr u32 kNotSet = 0xfffffffe;    // the poll's "not yet"
constexpr u32 kStepUs = 100000;        // a wait without a limit goes on in steps of this ...
u32 g_most_steps = 300;                // ... and after so many that ran out it ends as the game's does

using MakeFn = GUEST_ABI u64 (*)(u64 holder);
using WaitFn = GUEST_ABI u32 (*)(u64 event, u32 us);
using PollFn = GUEST_ABI u32 (*)(u64 event);
using SetFn = GUEST_ABI u64 (*)(u64 event, u32 on);
using SayFn = GUEST_ABI void (*)(u64 at, u64 left);

bool g_wait_for_all = [] {
    const char* e = std::getenv("BBHOST_JOB_GROUP_WAIT");
    return !(e && *e == '0');
}();

void* g_make = nullptr;     // the game's maker
SayFn g_gave_up = nullptr;  // the word about a bound that ran out, for the log (a thunk)

// The event's vtable for the groups: the class's own, slots 3 and 4 ours.
// Made by the first group's maker.
alignas(64) u64 g_table[kSlotsBefore + kSlots + 2];
std::atomic<u32> g_table_state{0};  // 0 none yet, 1 being made, 2 there
WaitFn g_event_wait = nullptr;      // the class's wait and poll, from its table
PollFn g_event_poll = nullptr;

// What the exit report says: of every place that waits, how often, how often
// with jobs left at the end of the game's wait, how many, how long ours went on.
struct Place {
    std::atomic<u64> at{0};  // the return address of the wait's call
    std::atomic<u64> waits{0}, early{0}, left{0}, ticks{0}, longest{0};
};
constexpr int kPlaces = 24;
Place g_places[kPlaces];
std::atomic<u64> g_groups{0}, g_strange{0}, g_polls_early{0}, g_gave_up_times{0};
u64 g_tsc0 = 0;
std::chrono::steady_clock::time_point g_t0;

inline s32 jobs_left(u64 event) {
    return reinterpret_cast<std::atomic<s32>*>(static_cast<std::uintptr_t>(event + kEventLeft))->load(std::memory_order_seq_cst);
}

Place* place_of(u64 at) {
    for (Place& p : g_places) {
        u64 have = p.at.load(std::memory_order_relaxed);
        if (have == at) return &p;
        if (have == 0 && (p.at.compare_exchange_strong(have, at) || have == at)) return &p;
    }
    return nullptr;
}

DECOMP_LEAF __attribute__((noinline)) u32 group_wait(u64 event, u32 us) {
    Place* const place = place_of(reinterpret_cast<u64>(__builtin_return_address(0)));
    if (place) place->waits.fetch_add(1, std::memory_order_relaxed);
    u32 r = g_event_wait(event, us);
    s32 left = jobs_left(event);
    if (r != 0 || left <= 0) return r;
    // Set with jobs left.
    if (place) {
        place->early.fetch_add(1, std::memory_order_relaxed);
        place->left.fetch_add(static_cast<u64>(left), std::memory_order_relaxed);
    }
    if (!g_wait_for_all) return r;
    const u64 t0 = __rdtsc();
    const SetFn set = game_function<SetFn>(kEventSet);
    for (u32 steps = 0;;) {
        if (!MUTANT(1)) set(event, 0);
        if (!MUTANT(2) && jobs_left(event) <= 0) break;
        r = g_event_wait(event, us == kForever ? kStepUs : us);
        left = jobs_left(event);
        if (left <= 0) break;
        if (r == 0) continue;  // set again with jobs left, or woken for nothing
        if (us != kForever) return r;
        if (++steps < g_most_steps) continue;
        g_gave_up_times.fetch_add(1, std::memory_order_relaxed);
        if (g_gave_up) g_gave_up(place ? place->at.load(std::memory_order_relaxed) : 0, static_cast<u64>(left));
        break;
    }
    if (!MUTANT(3)) set(event, 1);
    if (place) {
        const u64 ticks = __rdtsc() - t0;
        place->ticks.fetch_add(ticks, std::memory_order_relaxed);
        u64 longest = place->longest.load(std::memory_order_relaxed);
        while (ticks > longest && !place->longest.compare_exchange_weak(longest, ticks, std::memory_order_relaxed)) {
        }
    }
    return 0;
}

DECOMP_LEAF __attribute__((noinline)) u32 group_poll(u64 event) {
    const u32 r = g_event_poll(event);
    if (r != 0 || jobs_left(event) <= 0) return r;
    g_polls_early.fetch_add(1, std::memory_order_relaxed);
    return g_wait_for_all && !MUTANT(4) ? kNotSet : r;
}

// The table, made once: every later group finds it there.
inline u64 table() {
    if (g_table_state.load(std::memory_order_acquire) != 2) {
        u32 none = 0;
        if (g_table_state.compare_exchange_strong(none, 1, std::memory_order_acq_rel)) {
            const u64 from = game_address(kEventVtable) - 8 * kSlotsBefore;
            for (int i = 0; i < kSlotsBefore + kSlots; ++i) g_table[i] = load<u64>(from + 8 * static_cast<u64>(i));
            g_event_wait = reinterpret_cast<WaitFn>(static_cast<std::uintptr_t>(g_table[kSlotsBefore + kWaitSlot]));
            g_event_poll = reinterpret_cast<PollFn>(static_cast<std::uintptr_t>(g_table[kSlotsBefore + kPollSlot]));
            g_table[kSlotsBefore + kWaitSlot] = reinterpret_cast<u64>(&group_wait);
            g_table[kSlotsBefore + kPollSlot] = reinterpret_cast<u64>(&group_poll);
            g_table_state.store(2, std::memory_order_release);
        } else {
            while (g_table_state.load(std::memory_order_acquire) != 2) _mm_pause();
        }
    }
    return reinterpret_cast<u64>(&g_table[kSlotsBefore]);
}

// sub_2432f40(holder): the game's, then the new group's event given ours. Its
// destructor (sub_24339b0) writes the class's own table back first.
DECOMP_LEAF u64 make_group(u64 holder) {
    const u64 r = reinterpret_cast<MakeFn>(g_make)(holder);
    const u64 group = load<u64>(holder);
    if (!group) return r;  // no memory: the holder is empty, and its callers look
    const u64 event = group + kGroupEvent;
    if (load<u64>(event) == game_address(kEventVtable)) {
        store<u64>(event, table());
        g_groups.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_strange.fetch_add(1, std::memory_order_relaxed);
    }
    return r;
}

GUEST_ABI void say_gave_up(u64 at, u64 left) {
    static std::atomic<int> said{0};
    if (said.fetch_add(1, std::memory_order_relaxed) < 8)
        host_log("decomp: a wait for a group of jobs (at 0x%llx) went on for %llu s with %llu of them left and goes on without "
                 "them, as the game's does (BBHOST_JOB_GROUP_WAIT)",
                 static_cast<ull>(at ? at - g_decomp_slide + 0x400000 : 0), static_cast<ull>(g_most_steps) * kStepUs / 1000000,
                 static_cast<ull>(left));
}

void report() {
    u64 waits = 0, early = 0, left = 0, ticks = 0, longest = 0;
    for (const Place& p : g_places) {
        waits += p.waits.load();
        early += p.early.load();
        left += p.left.load();
        ticks += p.ticks.load();
        if (p.longest.load() > longest) longest = p.longest.load();
    }
    if (!waits && !g_groups.load()) return;
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - g_t0).count();
    const double per_us = us > 0 ? static_cast<double>(__rdtsc() - g_tsc0) / us : 1;
    char extra[160] = "";
    if (g_wait_for_all)
        std::snprintf(extra, sizeof extra, "; they went on until the jobs were done, %.1f us each on average, the longest %.2f ms, %llu after the bound",
                      early ? static_cast<double>(ticks) / per_us / static_cast<double>(early) : 0.0,
                      static_cast<double>(longest) / per_us / 1000, static_cast<ull>(g_gave_up_times.load()));
    host_log("decomp: the job groups' waits%s: %llu groups made%s, %llu waits, %llu of them with the event set early and jobs left "
             "(%.2f on average)%s; polls that found it so: %llu",
             g_wait_for_all ? "" : " as the game has them (BBHOST_JOB_GROUP_WAIT=0)", static_cast<ull>(g_groups.load()),
             g_strange.load() ? " (some with an event of another class, left alone)" : "", static_cast<ull>(waits),
             static_cast<ull>(early), early ? static_cast<double>(left) / static_cast<double>(early) : 0.0, extra,
             static_cast<ull>(g_polls_early.load()));
    for (const Place& p : g_places) {
        if (!p.early.load()) continue;
        const double n = static_cast<double>(p.early.load());
        host_log("decomp: the job groups' waits: at 0x%llx %llu waits, %llu early, %.2f jobs left on average, %.1f us more each, "
                 "the longest %.2f ms",
                 static_cast<ull>(p.at.load() - g_decomp_slide + 0x400000), static_cast<ull>(p.waits.load()),
                 static_cast<ull>(p.early.load()), static_cast<double>(p.left.load()) / n,
                 static_cast<double>(p.ticks.load()) / per_us / n, static_cast<double>(p.longest.load()) / per_us / 1000);
    }
}

}  // namespace

void decomp_job_group_add() {
    g_gave_up = reinterpret_cast<SayFn>(thunk_wrap(reinterpret_cast<void*>(&say_gave_up)));
    g_tsc0 = __rdtsc();
    g_t0 = std::chrono::steady_clock::now();
    DecompFunction fn{"sub_2432f40", "sync", kMakeGroup, kEntry, sizeof(kEntry), reinterpret_cast<void*>(&make_group),
                      DecompKind::Leaf};
    fn.original = &g_make;
    fn.report = &report;
    decomp_add(fn);
}
