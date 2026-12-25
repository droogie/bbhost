// The characters' frame (docs/decomp.md): sub_1d173b0, the part of the main
// loop in which every character of the world acts, moves and is posed, called
// by WorldChrMan's update once a frame. It first puts each character on one
// of three lists:
//
//   its turn   updated whole this frame: every frame at an update interval of
//              0, every n-th frame at n, and then by n frames at once
//   waiting    its interval has it wait for another frame
//   away       without an interval (below 0), not loaded, its part of the map
//              not active, or marked as not updated
//
// (The update before it, sub_1d15320, gives the intervals out by distance;
// engine/chr_rate.h has the rule.) Then it chooses, among those whose turn it
// is, the ones whose cloth moves, and takes the lists through these steps:
//
//   begin       how long this frame is for the character: the frame's step,
//               slowed, held or quickened by a hit stop; falls and throws
//   act         its manipulator - the pad, the AI or the network - and its
//               action, stamina and effects
//   knock-back  into the physics' motion
//   the others  the small update of those waiting and away
//   animate     Havok Behavior, every character at once
//   pose        the model's bones, out of the behaviour graph
//   move        collision, turning, damage, effects
//   tidy        the garbage of the AI's Lua scripts, every 15th frame
//   end
//
// Act, move, the others and tidy run on the game's character threads
// (CSChrThread): the main thread queues a job for each character, wakes the
// threads and waits for them before the step that needs the result - for
// tidy, before the next frame's first. Later in the frame, after the
// physics, sub_1d190a0 runs a last step for those whose turn it was and gives
// the lists' memory back.
//
// Ours is the first function, with a clock: what each step took on the main
// thread, its waits for the character threads apart, and how many characters
// were on each list. Of the second it only takes the time; the work is the
// game's. Two things are different. Before the first of those whose turn it is
// begins, plugins may change how long the frame is for each of them
// (chr_frame.h). And the list of those whose cloth may move grew in memory
// from the game's temporary heap, and is a buffer of ours: with more places in
// the world than it holds, or without one of the game's objects, the game's
// version runs.
//
// Leaves, on the main thread. The counts have one writer, and the report
// reads them.
#include "decomp/chr/chr_frame.h"
#include "decomp/decomp.h"
#include "decomp/guest.h"

#include "bbhost/engine/cs/chr_thread.hpp"
#include "bbhost/engine/sprj/camera.hpp"
#include "bbhost/engine/sprj/chr_ins.hpp"
#include "bbhost/engine/sprj/chr_module.hpp"
#include "bbhost/engine/sprj/cloth.hpp"
#include "bbhost/engine/sprj/session_manager.hpp"
#include "bbhost/engine/sprj/world_chr_man.hpp"
#include "core/thunk.h"
#include "decomp/tasks/runner.h"
#include "log.h"

#include <x86intrin.h>

#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace decomp;

// tests/decomp/chr_frame_test.cpp builds this file with mutants: small wrong
// turns it switches on one at a time and must catch.
#ifdef DECOMP_CHR_FRAME_MUTANTS
extern int g_chr_frame_mutant;
#define MUTANT(n) (g_chr_frame_mutant == (n))
#else
#define MUTANT(n) false
#endif

namespace {

using World = bb::WorldChrMan;
using Chr = bb::ChrIns;
using Set = bb::ChrSet<bb::ChrIns>;
using Entry = bb::WorldChrManCharacterUpdateEntry;
using List = bb::WorldChrManCharacterUpdateList;
using Threads = bb::CSChrThread;

constexpr u64 kFrame = bb::WORLD_CHR_MAN_BUILD_CHARACTER_UPDATE_LISTS_FN.bn();       // sub_1d173b0
constexpr u64 kFrameEnd = 0x1d186b4;                                                 // its two jump tables follow
constexpr u64 kFinish = bb::WORLD_CHR_MAN_FINALIZE_CHARACTER_UPDATE_LISTS_FN.bn();   // sub_1d190a0

// push rbp; mov rbp, rsp; push r15; push r14; push r13; push r12; push rbx;
// sub rsp, 0xc8 (20 bytes, whole instructions).
constexpr u8 kFrameEntry[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                              0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0xc8, 0x00, 0x00, 0x00};
// push rbp; mov rbp, rsp; push r15; push r14; push r13; push r12; push rbx;
// push rax; mov r12, rdi (17).
constexpr u8 kFinishEntry[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41,
                               0x55, 0x41, 0x54, 0x53, 0x50, 0x49, 0x89, 0xfc};
static_assert(kFrame == 0x1d173b0 && kFinish == 0x1d190a0);

// The game's objects: pointers in its data.
constexpr u64 kDebug = bb::WorldChrManDbg::SINGLETON_PTR.bn();
constexpr u64 kSession = bb::SPRJ_SESSION_MANAGER_SINGLETON_PTR.bn();
constexpr u64 kCloth = bb::SprjCloth::SINGLETON_PTR.bn();
constexpr u64 kBehavior = 0x5940210;       // SprjBehavior
constexpr u64 kHavokBehavior = 0x59401f8;  // SprjHkBehManager
constexpr u64 kHeap = 0x5940428, kSecondHeap = 0x5940408;  // where the lists' memory comes from
constexpr u64 kOnThreads = 0x5528342;      // a byte, 1 in the eboot: act, move, the others and tidy are jobs
constexpr u64 kTaskDataVtable = 0x56efd40;  // FD4TaskData's

// SprjHkBehManager, as far as the frame's animation goes.
struct HavokBehavior {
    bb::Unknown<0x08> _unk00;
    u64* world;                // hkbWorld's holder, or null
    u64 jobs;                  // its job queue
    bb::Unknown<0x08> _unk18;
    u64 pool;                  // its thread pool
    bb::Unknown<0x18> _unk28;
    u64 after;                 // what is run after the step
    bb::Unknown<0x10> _unk48;
    u8 threaded;
};
static_assert(offsetof(HavokBehavior, world) == 0x08 && offsetof(HavokBehavior, jobs) == 0x10 && offsetof(HavokBehavior, pool) == 0x20 &&
              offsetof(HavokBehavior, after) == 0x40 && offsetof(HavokBehavior, threaded) == 0x58);

// A task's argument, as far as the step after Havok's reads it.
struct TaskData {
    u64 vtable;
    float step;
    u32 zero[3];
};

// The game's functions.
using FrameFn = GUEST_ABI void (*)(World*, float step);
using ThreadsFn = GUEST_ABI void (*)(Threads*);
using QueueFn = GUEST_ABI void (*)(Threads*, Chr*);
using ClothStateFn = GUEST_ABI void (*)(Chr*, s32 state);
using ShareClothFn = GUEST_ABI void (*)(bb::SprjClothCandidates*);
using ShortFrameFn = GUEST_ABI void (*)(bb::ChrCtrl*, float step);
using AnimateFn = GUEST_ABI void (*)(u64 world, u64 jobs, u64 pool, float step);
using HavokJobsFn = GUEST_ABI void (*)(u64 jobs, s32);
using HavokPoolFn = GUEST_ABI void (*)(u64 pool);
using AfterAnimateFn = GUEST_ABI void (*)(u64, const TaskData*);
using AllocateFn = GUEST_ABI u64 (*)(u64 heap, u64 size, u64 align);
constexpr u64 kQueueAct = bb::CS_CHR_THREAD_QUEUE_CHR_VIRTUAL_D0_FN.bn(), kQueueMove = bb::CS_CHR_THREAD_QUEUE_CHR_VIRTUAL_E8_FN.bn();
constexpr u64 kQueueWaiting = bb::CS_CHR_THREAD_QUEUE_CHR_CALLBACK_FN.bn(), kQueueAway = bb::CS_CHR_THREAD_QUEUE_CHR_VIRTUAL_108_FN.bn();
constexpr u64 kQueueTargets = bb::CS_CHR_THREAD_QUEUE_TARGET_BANK_FN.bn();  // the lock-on targets, beside the others
constexpr u64 kQueueTidy = bb::CS_CHR_THREAD_QUEUE_WORLD_AI_FN.bn();
constexpr u64 kWake = bb::CS_CHR_THREAD_WAKE_WORKERS_FN.bn();
constexpr u64 kWaitAndClear = bb::CS_CHR_THREAD_WAIT_AND_CLEAR_COMPLETION_FN.bn();  // nothing to wait for: returns at once
constexpr u64 kSetClothState = bb::CHR_INS_SET_CLOTH_STATE_FN.bn(), kShareCloth = bb::SPRJ_CLOTH_SHARE_OUT_FN.bn();
constexpr u64 kShortFrame = 0x1915630;       // what a waiting character's job calls
constexpr u64 kAnimateThreaded = 0xd4c490;   // hkbWorld's step, on Havok's threads
constexpr u64 kAnimate = 0xd4c160;           // and on this one
constexpr u64 kHavokJobsDone = 0x820880, kAfterAnimate = 0x21ddcb0;

// A character's virtual functions, by their place in its vtable. The begin,
// the others' begin and what they take are the game's signatures.
using StepFn = GUEST_ABI void (*)(Chr*, float step);
using ChrFn = GUEST_ABI void (*)(Chr*);
using OthersFn = GUEST_ABI void (*)(Chr*, s32 zero, float step);
using ManipulatorFn = GUEST_ABI void (*)(Chr*, s32 local);
using AskFn = GUEST_ABI u8 (*)(Chr*);
constexpr u64 kBegin = 0xc8, kAct = 0xd0, kKnockBack = 0xd8, kPose = 0xe0, kMove = 0xe8, kEnd = 0xf8;
constexpr u64 kOthersBegin = 0x100, kAwayFrame = 0x108, kOthersEnd = 0x110;
constexpr u64 kChooseManipulator = 0x128, kIsFirst = 0x1b8, kHasCloth = 0x468;
constexpr u64 kAllocate = 0x58;  // a heap's

template <class F>
inline F method(const void* object, u64 slot) {
    return reinterpret_cast<F>(static_cast<std::uintptr_t>(load<u64>(load<u64>(object, 0) + slot)));
}
template <class T>
inline T* object_at(u64 bn) {
    return reinterpret_cast<T*>(static_cast<std::uintptr_t>(load<u64>(game_address(bn))));
}

FrameFn g_original = nullptr, g_original_finish = nullptr;

// ---- The plugins' point (chr_frame.h) -------------------------------------------

std::atomic<ChrTurnsFn> g_turns_fn{nullptr};
std::atomic<bool> g_turns_asked{false};

// From the leaf, through a thunk.
GUEST_ABI void turns(World* w) {
    if (const ChrTurnsFn fn = g_turns_fn.load(std::memory_order_acquire)) fn(w);
}
using TurnsFn = GUEST_ABI void (*)(World*);
TurnsFn g_turns = nullptr;

// ---- The clock ----------------------------------------------------------------

// What a step whose work is done on the character threads takes here is the
// queueing alone.
enum Lap : int { kListsLap, kClothLap, kAskedLap, kBeginLap, kKnockBackLap, kOthersLap, kAnimateLap, kPoseLap, kEndLap, kWaitLap, kFinishLap, kLaps };
constexpr const char* kLapNames[kLaps] = {"the lists", "cloth", "the plugins", "begin and act", "knock-back", "the others", "animate",
                                          "pose and move", "end", "waiting for the character threads", "after the physics"};
enum Count : int { kFrames, kEveryFrame, kItsTurn, kWaiting, kAway, kHandedOver, kCounts };

std::atomic<u64> g_ticks[kLaps];
std::atomic<u64> g_counts[kCounts];

// One writer, the main thread: no locked instruction.
inline void add(std::atomic<u64>& a, u64 n) { a.store(a.load(std::memory_order_relaxed) + n, std::memory_order_relaxed); }

// 11 seconds or more, by the processor: the machine slept, and its clock went
// on meanwhile or began anew (which is less than nothing). In no sum.
constexpr u64 kSlept = 1ull << 36;

// The main thread's way through the frame, a lap at a time.
struct Laps {
    u64 at = __rdtsc();
    void end(Lap lap) {
        const u64 now = __rdtsc(), took = now - at;
        at = now;
        if (took < kSlept) add(g_ticks[lap], took);
    }
};

// ---- The lists ----------------------------------------------------------------

// Those whose turn it is, for the cloth: the main thread's alone.
constexpr s32 kMostNear = 4096;
Chr* g_near[kMostNear];

// Which list a character belongs on.
enum class Place { Turn, Waiting, Away };

// It is loaded, and its part of the map active.
inline bool updated(const Chr* c) { return c->chr_set_entry->updated(); }

// Those of one interval take turns, by their slots in their set.
inline Place place_of(const Chr* c, s32 slot, u32 frame) {
    const s32 interval = c->update_interval;
    if (!updated(c) || interval < 0 || (c->chr_module->data->flags & bb::CHR_DATA_MODULE_NOT_UPDATED_BIT) != 0) return Place::Away;
    if (interval == 0) return Place::Turn;
    return slot % interval == static_cast<s32>((frame + (MUTANT(1) ? 1 : 0)) % static_cast<u32>(interval)) ? Place::Turn : Place::Waiting;
}
// How long its frame is when its turn comes.
inline float step_of(const Chr* c, float step) {
    return c->update_interval > 0 && !MUTANT(2) ? static_cast<float>(c->update_interval) * step : step;
}

inline void append(List& list, Entry* e) {
    if (!list.head) list.head = e;
    if (list.tail) list.tail->next = e;
    list.tail = e;
}
inline void put_first(List& list, Entry* e) {
    if (MUTANT(3)) return append(list, e);
    e->next = list.head;
    list.head = e;
    if (!list.tail) list.tail = e;
}

inline s32 sets_of(const World* w) { return w->active_chr_set_count; }
inline Set* set_at(const World* w, s32 i) { return reinterpret_cast<Set*>(w->unknown_handle_entries[i].ptr); }
inline s32 slots_of(const Set* s) { return static_cast<s32>(s->capacity); }

// An entry for every slot of every set, all of them empty. sub_1d190a0 frees
// them.
inline void make_entries(World* w) {
    const s32 sets = sets_of(w);
    for (s32 i = 0; i < sets; ++i) {
        const s32 slots = slots_of(set_at(w, i));
        Entry* entries = nullptr;
        if (slots > 0) {
            const u64 size = static_cast<u64>(slots) * sizeof(Entry);
            const auto from = [size](u64 heap) {
                void* const h = object_at<void>(heap);
                return method<AllocateFn>(h, kAllocate)(reinterpret_cast<u64>(h), size, 8);
            };
            u64 p = from(kHeap);
            if (!p) p = from(kSecondHeap);
            entries = reinterpret_cast<Entry*>(static_cast<std::uintptr_t>(p));
            for (s32 k = 0; k < slots; ++k) entries[k] = {};
        }
        w->character_update_arrays[i] = entries;
    }
}

// The cloth of a character that isn't updated whole rests; counted by state.
inline void rest_cloth(Chr* c, s32 state) {
    bb::SprjCloth* const cloth = object_at<bb::SprjCloth>(kCloth);
    game_function<ClothStateFn>(kSetClothState)(c, state);
    if (updated(c) && method<AskFn>(c, kHasCloth)(c)) {
        switch (c->cloth_state) {
            case -3: break;
            case -2: ++cloth->state_2_count; return;
            case -1: ++cloth->state_1_count; return;
            case 0: ++cloth->state_0_count; return;
            default: return;
        }
    }
    ++cloth->state_3_count;
}

// Who steers a character of the map: this machine, or another player's. Alone
// in the session, this one.
inline void choose_manipulator(Chr* c, bool alone) {
    const auto* slot = c->chr_set_entry;
    const bool local = alone || slot->backread_group_active() || slot->area_backread_managed() ||
                       (bb::at<u8>(c->chr_module->action_flag, 0x1ac) & 1) != 0;
    method<ManipulatorFn>(c, kChooseManipulator)(c, local ? 1 : 0);
}

// Every character onto its list; those whose turn it is into g_near as well.
// Returns how many.
inline s32 make_lists(World* w, float step) {
    make_entries(w);
    bb::WorldChrManDbg* const debug = object_at<bb::WorldChrManDbg>(kDebug);
    const void* const session = object_at<void>(kSession);
    const s32 sets = sets_of(w), of_the_map = static_cast<s32>(w->entity_lookup_count);  // the map's come first
    const bool alone = static_cast<s32>((load<u64>(session, 0x100) - load<u64>(session, 0xf8)) >> 5) < 2;
    s32 near = 0;
    u64 every = 0, waiting = 0, away = 0;
    for (s32 i = 0; i < sets; ++i) {
        const Set* const set = set_at(w, i);
        const s32 slots = slots_of(set);
        for (s32 k = 0; k < slots; ++k) {
            Chr* const c = set->entries[k].chr;
            if (!c) continue;
            if (i < of_the_map) choose_manipulator(c, alone);
            Entry* const e = &w->character_update_arrays[i][k];
            e->actor = c;
            e->delta_time = step;
            const s32 interval = c->update_interval;
            const Place place = place_of(c, k, w->update_counter);
            if (place == Place::Away) {
                append(w->other_update_list, e);
                rest_cloth(c, MUTANT(4) ? -3 : -2);
                ++away;
                continue;
            }
            if (place == Place::Turn) {
                e->delta_time = step_of(c, step);
                if (interval == 0 && method<AskFn>(c, kIsFirst)(c)) put_first(w->full_update_list, e);
                else append(w->full_update_list, e);
                w->standing_ground_check |= c->chr_module->physics->standing_flags & 1;
                if (interval == 0 && w->collision_transition_ready[0]) {
                    c->map_collision_transition_state[0] = 1;
                    c->map_collision_transition_state[1] = w->collision_transition_ready[1];
                }
                g_near[near++] = c;
                every += interval == 0;
            } else {
                append(w->skipped_update_list, e);
                rest_cloth(c, interval == 2 || interval == 5 || interval == 30 ? -2 : -3);
                ++waiting;
            }
            s32& count = interval == 0   ? debug->interval_0_count
                         : interval == 2 ? debug->interval_2_count
                         : interval == 5 ? debug->interval_5_count
                                         : debug->other_interval_count;
            ++count;
        }
    }
    add(g_counts[kFrames], 1);
    add(g_counts[kEveryFrame], every);
    add(g_counts[kItsTurn], static_cast<u64>(near) - every);
    add(g_counts[kWaiting], waiting);
    add(g_counts[kAway], away);
    return near;
}

// ---- The steps ------------------------------------------------------------------

// Where the player stands, or the character the debug camera follows: the
// cloth nearest to it moves.
inline void cloth_centre(const World* w, float (&at)[4]) {
    const Chr* c = object_at<bb::WorldChrManDbg>(kDebug)->camera_follow_override;
    if (!c) c = reinterpret_cast<const Chr*>(w->main_player);
    const auto& from = c->chr_ctrl->owner->chr_module->physics->position;
    for (int i = 0; i < 4; ++i) at[i] = from[i];
}

inline bool on_threads() { return load<u8>(game_address(kOnThreads)) != 0; }

inline void wake(World* w) {
    if (!MUTANT(5)) game_function<ThreadsFn>(kWake)(w->chr_thread);
}
inline void wait(World* w, Laps& laps) {
    game_function<ThreadsFn>(kWaitAndClear)(w->chr_thread);
    laps.end(kWaitLap);
}
// The end of a step: its jobs, where it queued any, are begun and waited for.
inline void end_with_jobs(World* w, Laps& laps, Lap lap) {
    const bool jobs = on_threads();
    if (jobs) wake(w);
    laps.end(lap);
    if (jobs) wait(w, laps);
}

// fn(character, its step) for a list from `e` on. The next entry is read after
// the call, as in the game.
template <class Fn>
inline void each(const Entry* e, Fn&& fn) {
    for (; e; e = e->next)
        if (Chr* const c = e->actor) fn(c, e->delta_time);
}

// The small update of those waiting and those away.
inline void others(World* w) {
    each(w->skipped_update_list.head, [w](Chr* c, float step) {
        method<OthersFn>(c, kOthersBegin)(c, 0, step);
        if (on_threads()) game_function<QueueFn>(kQueueWaiting)(w->chr_thread, c);
        else game_function<ShortFrameFn>(kShortFrame)(c->chr_ctrl, MUTANT(6) ? step : c->update_step);
    });
    each(w->other_update_list.head, [w](Chr* c, float step) {
        method<OthersFn>(c, kOthersBegin)(c, 0, step);
        if (on_threads()) game_function<QueueFn>(kQueueAway)(w->chr_thread, c);
        else method<ChrFn>(c, kAwayFrame)(c);
    });
}

// Havok Behavior's step, and the game's tasks that wait for it.
inline void animate(float step) {
    const HavokBehavior* h = object_at<HavokBehavior>(kHavokBehavior);
    if (h->world) {
        if (h->threaded) game_function<AnimateFn>(kAnimateThreaded)(*h->world, h->jobs, h->pool, step);
        else game_function<AnimateFn>(kAnimate)(*h->world, 0, 0, step);
    }
    TaskData data{game_address(kTaskDataVtable), step, {}};
    h = object_at<HavokBehavior>(kHavokBehavior);
    if (h->threaded) {
        game_function<HavokJobsFn>(kHavokJobsDone)(h->jobs, 1);
        void* const pool = reinterpret_cast<void*>(static_cast<std::uintptr_t>(h->pool));
        method<HavokPoolFn>(pool, 0x40)(h->pool);
    }
    game_function<AfterAnimateFn>(kAfterAnimate)(h->after, &data);
}

// The game's objects are there, and g_near holds every character.
inline bool ready(const World* w) {
    for (const u64 slot : {kDebug, kSession, kCloth, kBehavior, kHavokBehavior})
        if (!object_at<void>(slot)) return false;
    s64 slots = 0;
    const s32 sets = sets_of(w);
    for (s32 i = 0; i < sets; ++i)
        if (const s32 n = slots_of(set_at(w, i)); n > 0) slots += n;
    return slots <= kMostNear;
}

}  // namespace

// sub_1d173b0.
DECOMP_LEAF void chr_frame(World* w, float step) {
    if (!ready(w)) {
        add(g_counts[kHandedOver], 1);
        return g_original(w, step);
    }
    Laps laps;
    w->standing_ground_check = 0;
    bb::SprjClothCandidates cloth{};
    cloth_centre(w, cloth.from);
    const s32 near = make_lists(w, step);
    if (near) {
        cloth.begin = g_near;
        cloth.end = cloth.capacity = g_near + near;
    }
    laps.end(kListsLap);
    game_function<ShareClothFn>(kShareCloth)(&cloth);
    if (!MUTANT(7)) w->collision_transition_ready[0] = w->collision_transition_ready[1] = 0;
    laps.end(kClothLap);

    if (on_threads()) wait(w, laps);  // tidy, of the frame before
    if (g_turns_asked.load(std::memory_order_relaxed)) {
        g_turns(w);
        laps.end(kAskedLap);
    }
    each(w->full_update_list.head, [w](Chr* c, float own) {
        method<StepFn>(c, kBegin)(c, own);
        if (on_threads()) game_function<QueueFn>(kQueueAct)(w->chr_thread, c);
        else method<ChrFn>(c, kAct)(c);
    });
    end_with_jobs(w, laps, kBeginLap);
    each(w->full_update_list.head, [](Chr* c, float) { method<ChrFn>(c, kKnockBack)(c); });
    laps.end(kKnockBackLap);

    // On the threads the others run beside the animation, whose step wakes them.
    if (on_threads()) {
        game_function<ThreadsFn>(kQueueTargets)(w->chr_thread);
        others(w);
        laps.end(kOthersLap);
    }
    animate(step);
    laps.end(kAnimateLap);
    if (on_threads()) wait(w, laps);

    each(w->full_update_list.head, [w](Chr* c, float) {
        method<ChrFn>(c, kPose)(c);
        if (on_threads()) game_function<QueueFn>(kQueueMove)(w->chr_thread, c);
        else method<ChrFn>(c, kMove)(c);
    });
    end_with_jobs(w, laps, kPoseLap);
    if (on_threads()) {
        game_function<ThreadsFn>(kQueueTidy)(w->chr_thread);
        wake(w);
    } else {
        others(w);
        laps.end(kOthersLap);
    }

    each(w->full_update_list.head, [](Chr* c, float) { method<ChrFn>(c, kEnd)(c); });
    each(w->skipped_update_list.head, [](Chr* c, float) { method<ChrFn>(c, kOthersEnd)(c); });
    each(w->other_update_list.head, [](Chr* c, float) { method<ChrFn>(c, kOthersEnd)(c); });
    laps.end(kEndLap);
}

// sub_1d190a0: the game's, timed.
DECOMP_LEAF void chr_frame_finish(World* w, float step) {
    Laps laps;
    g_original_finish(w, step);
    laps.end(kFinishLap);
}

// ---- The compare, the report, the list ------------------------------------------

namespace {

DecompCompare g_compare;

// The lists ours would make: each character with its step's bits, in order.
struct Expected {
    struct One {
        const Chr* chr;
        u32 step;
        bool operator==(const One&) const = default;
    };
    std::vector<One> turn, waiting, away;
    u8 ground = 0;
};

// `ask(fn, character)` puts the game's question to a character.
template <class Ask>
Expected expected_lists(const World* w, float step, Ask&& ask) {
    Expected all;
    for (s32 i = 0; i < sets_of(w); ++i) {
        const Set* const set = set_at(w, i);
        for (s32 k = 0; k < slots_of(set); ++k) {
            const Chr* const c = set->entries[k].chr;
            if (!c) continue;
            const Place place = place_of(c, k, w->update_counter);
            const Expected::One one{c, std::bit_cast<u32>(place == Place::Turn ? step_of(c, step) : step)};
            if (place == Place::Turn) {
                const bool first = c->update_interval == 0 && ask(method<void*>(c, kIsFirst), c);
                all.turn.insert(first ? all.turn.begin() : all.turn.end(), one);
                all.ground |= c->chr_module->physics->standing_flags & 1;
            } else {
                (place == Place::Waiting ? all.waiting : all.away).push_back(one);
            }
        }
    }
    return all;
}

bool same_list(const List& list, const std::vector<Expected::One>& want) {
    std::size_t n = 0;
    for (const Entry* e = list.head; e; e = e->next, ++n)
        if (n >= want.size() || !(want[n] == Expected::One{e->actor, std::bit_cast<u32>(e->delta_time)})) return false;
    return n == want.size() && (n != 0 || !list.tail);
}
bool same_lists(const World* w, const Expected& want) {
    return same_list(w->full_update_list, want.turn) && same_list(w->skipped_update_list, want.waiting) &&
           same_list(w->other_update_list, want.away) && w->standing_ground_check == want.ground;
}

// The stand-in for a compare run: the game's frame, and its lists against ours.
GUEST_ABI void compare_frame(World* w, float step) {
    const Expected want = expected_lists(w, step, [](void* fn, const Chr* c) { return hle_call_guest<u8>(fn, c) != 0; });
    GuestCallRegs r{};
    r.fn = reinterpret_cast<void*>(g_original);
    r.ints[0] = reinterpret_cast<u64>(w);
    r.xmm[0] = std::bit_cast<u32>(step);
    hle_call_guest_regs(&r);
    g_compare.calls.fetch_add(1, std::memory_order_relaxed);
    if (!same_lists(w, want) && g_compare.differ.fetch_add(1, std::memory_order_relaxed) < 8)
        host_log("decomp: the characters' lists differ from ours: %zu whose turn it is, %zu waiting, %zu away expected",
                 want.turn.size(), want.waiting.size(), want.away.size());
}

void report() {
    const auto count = [](Count n) { return static_cast<double>(g_counts[n].load(std::memory_order_relaxed)); };
    const double frames = count(kFrames);
    if (decomp_placed("sub_1d173b0") != 1 || frames == 0) return;
    std::string steps;
    for (int i = 0; i < kLaps; ++i) {
        const u64 ticks = g_ticks[i].load(std::memory_order_relaxed);
        if (i == kAskedLap && !ticks) continue;  // no plugin asked
        char b[64];
        const double ms = static_cast<double>(ticks) / task_loop_ticks_per_ms() / frames;
        std::snprintf(b, sizeof b, "%s%s %.3f", i ? ", " : "", kLapNames[i], ms);
        steps += b;
    }
    host_log("decomp: the characters' frame, ms on the main thread over %.0f frames: %s; characters a frame: %.1f updated every frame, "
             "%.1f in their turn, %.1f waiting for it, %.1f away; frames left to the game's version: %.0f",
             frames, steps.c_str(), count(kEveryFrame) / frames, count(kItsTurn) / frames, count(kWaiting) / frames, count(kAway) / frames,
             count(kHandedOver));
}

}  // namespace

void chr_frame_turns(ChrTurnsFn fn) { g_turns_fn.store(fn, std::memory_order_release); }

bool chr_frame_ask(bool on) {
    if (decomp_placed("sub_1d173b0") != 1) return false;
    g_turns_asked.store(on, std::memory_order_release);
    return true;
}

// The body is the one ours was written against, but for two reads of the
// thread's memory, which the loader may have rewritten (core/tls_rewrite.h).
bool chr_frame_body_ok(const std::uint8_t* entry) {
    constexpr u64 kThreadReads[] = {0x1d174e1, 0x1d174fe};
    constexpr u64 kThreadReadSize = 9;
    constexpr u64 kBodyHash = 0x01467f175dbfbdefull;  // FNV-1a of the rest
    u64 h = 0xcbf29ce484222325ull;
    for (u64 a = kFrame; a < kFrameEnd; ++a) {
        if (a - kThreadReads[0] < kThreadReadSize || a - kThreadReads[1] < kThreadReadSize) continue;
        h = (h ^ entry[a - kFrame]) * 0x100000001b3ull;
    }
    return h == kBodyHash;
}

void decomp_chr_frame_add() {
    g_turns = reinterpret_cast<TurnsFn>(thunk_wrap(reinterpret_cast<void*>(&turns)));
    DecompFunction frame{"sub_1d173b0", "chr", kFrame, kFrameEntry, sizeof(kFrameEntry), reinterpret_cast<void*>(&chr_frame),
                         DecompKind::Leaf, reinterpret_cast<void**>(&g_original), reinterpret_cast<void*>(&compare_frame), &g_compare};
    frame.report = &report;
    frame.body_ok = &chr_frame_body_ok;
    decomp_add(frame);
    decomp_add({"sub_1d190a0", "chr", kFinish, kFinishEntry, sizeof(kFinishEntry), reinterpret_cast<void*>(&chr_frame_finish),
                DecompKind::Leaf, reinterpret_cast<void**>(&g_original_finish)});
}
