// The characters' frame (decomp/chr/chr_frame.cpp) with the game's own code
// (tests/decomp/eboot_kit.h).
//
//   - The frame (0x1d173b0): the game's version and ours over the same random
//     worlds - sets with empty slots, empty sets and none; characters loaded
//     or not, their part of the map active or not, of every update interval;
//     the player's put first; cloth or none; alone or with others; the steps
//     on the character threads or not, with job groups to wait for that are
//     let go or kept; Havok's step on its threads or not; and characters whose
//     functions change what is read after them - make the same calls in the
//     same order with the same arguments and leave every byte the same.
//   - The same with the last step (0x1d190a0) after it, which gives the lists'
//     memory back.
//   - A compare run's reading of the lists agrees with what the game made, and
//     disagrees with a list that is changed.
//   - Without one of the game's objects, or with more places than the cloth's
//     list holds, the game's version is handed the frame.
//   - The plugins' point (decomp/chr/chr_frame.h): asked for, it is called once
//     in each frame of ours, after the last frame's jobs are waited for and
//     right before the first character begins. The steps it writes do what they
//     do in the game's version when its lists hold them.
//   - The clock's steps add up to the frame, and the counts to its characters.
//
// Seven deliberate mistakes must be caught, and the entries and the body are
// the ones ours was written against. Skips without the 1.09 eboot.
#define DECOMP_CHR_FRAME_MUTANTS
int g_chr_frame_mutant = 0;
#include "decomp/chr/chr_frame.cpp"

#include "eboot_kit.h"

#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

// What the host gives the file under test: here a call into the game is a call.
double task_loop_ticks_per_ms() { return 1e6; }
int g_placed = 1;
int decomp_placed(const char* name) { return std::strcmp(name, "sub_1d173b0") == 0 ? g_placed : 0; }
void* thunk_wrap(void* fn) { return fn; }
extern "C" GUEST_ABI std::int64_t hle_call_guest6(void* fn, std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3, std::int64_t a4,
                                                  std::int64_t a5) {
    return reinterpret_cast<GUEST_ABI std::int64_t (*)(std::int64_t, std::int64_t, std::int64_t, std::int64_t, std::int64_t, std::int64_t)>(fn)(
        a0, a1, a2, a3, a4, a5);
}
extern "C" GUEST_ABI void hle_call_guest_regs(GuestCallRegs* r) {
    reinterpret_cast<FrameFn>(r->fn)(reinterpret_cast<World*>(r->ints[0]), std::bit_cast<float>(static_cast<u32>(r->xmm[0])));
}

namespace {

const char* const kTest = "chr_frame_test";
int g_failed = 0;
bool g_quiet = false;
#define CHECK(c)                                                                    \
    do {                                                                            \
        if (!(c)) {                                                                 \
            ++g_failed;                                                             \
            if (!g_quiet) std::printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); \
        }                                                                           \
    } while (0)

// ---- What the game keeps --------------------------------------------------------

constexpr int kSets = 6, kSlots = 12, kPeople = 40, kGroups = 8;

// What a character's functions do besides being called, by chance in a wild
// world: to itself or to the world, always the same for the same call.
enum class Deed : u8 { None, Unload, Load, Interval, Cloth, OwnStep, Threads, Ground, NextOff };

struct Person {
    alignas(16) Chr chr;
    bb::ChrInsModuleContainer modules;
    bb::SprjChrDataModule data;
    bb::SprjChrPhysicsModule physics;
    bb::SprjChrActionFlagModule action;
    bb::ChrCtrl ctrl;
    bb::ChrBackreadGroupBinding binding;
    u8 first, has_cloth, deed_at;
    Deed deed;
    s32 cloth_given;  // what the cloth's state becomes: the one asked for, or this
    u8 cloth_other;
};
struct Slots {
    bb::ChrSetEntry<Chr> slot[kSlots];
};
struct Group {  // a job group: the game's reads its first 0x18 bytes
    u64 vtable;
    s32 refs, pad;
    u64 event_vtable;
};
struct Object {  // an object known by its vtable
    u64 vtable, more[8];
};
// Everything a frame reads or writes, so that two can start the same.
struct Scene {
    alignas(16) World world;
    Set sets[kSets];
    Slots slots[kSets];
    Person people[kPeople];
    bb::WorldChrManDbg debug;
    bb::SprjCloth cloth;
    u8 session[0x120];
    HavokBehavior havok;
    u64 havok_world;  // what hkbWorld's holder holds
    Object havok_pool;
    Threads threads;
    u64 holder;  // the character threads' job group
    Group groups[kGroups];
    u32 groups_made, group_refs;
    Object heaps[2], runtime;
    u8 first_heap_has_none, dirty;
    u32 memory_used;
    u8 last_allocator[0x18];
    alignas(16) u8 memory[kSets * kSlots * sizeof(Entry) + 64];
} g_s;
Chr* g_vector[kSets * kSlots];  // the game's own list for the cloth

struct Event {
    int kind;
    u64 a, b, c;
    bool operator==(const Event&) const = default;
};
std::vector<Event> g_events;

u64 of(const void* p) { return reinterpret_cast<u64>(p); }
Person* person(const Chr* c) { return reinterpret_cast<Person*>(const_cast<Chr*>(c)); }
u32 bits(float f) { return std::bit_cast<u32>(f); }

// The one behind a character leaves its list.
void next_off(const Chr* c) {
    const World& w = g_s.world;
    for (const List* l : {&w.full_update_list, &w.skipped_update_list, &w.other_update_list})
        for (Entry* e = l->head; e; e = e->next)
            if (e->actor == c && e->next) e->next = e->next->next;
}

void deed(Chr* c, int at) {
    Person* p = person(c);
    if (p->deed_at != at) return;
    switch (p->deed) {
        case Deed::Unload: c->chr_set_entry->load_state = 1; break;
        case Deed::Load: c->chr_set_entry->load_state = 4; break;
        case Deed::Interval: c->update_interval = (c->update_interval + 1) % 4; break;
        case Deed::Cloth: c->cloth_state = p->cloth_given; break;
        case Deed::OwnStep: c->update_step *= 0.5f; break;
        case Deed::Threads: store<u8>(game_address(kOnThreads), load<u8>(game_address(kOnThreads)) ^ 1); break;
        case Deed::Ground: p->physics.standing_flags ^= 1; break;
        case Deed::NextOff: next_off(c); break;
        default: break;
    }
}

// ---- The recorders ----------------------------------------------------------------

enum Kind : int {
    kPanicked, kMemory, kPushed, kWaited, kLetGo, kGroupGone, kWoken, kQueued, kQueuedAll, kClothSet, kClothShared, kNear, kShortFrameRun,
    kAnimated, kJobsDone, kPoolDone, kAfter, kFreed, kPoint, kCall = 0x1000
};

GUEST_ABI void panicked(u64, s32 line, u64 text) { g_events.push_back({kPanicked, static_cast<u64>(line), text, 0}); }
// A character's functions, by their slots.
template <int kSlot>
GUEST_ABI void chr_called(Chr* c) {
    g_events.push_back({kCall + kSlot, of(c), bits(c->update_step), 0});
    deed(c, kSlot & 0xff);
}
GUEST_ABI void chr_begin(Chr* c, float step) {
    c->update_step = person(c)->has_cloth ? step : step * 0.25f;  // a hit stop's
    g_events.push_back({kCall + 0xc8, of(c), bits(step), 0});
    deed(c, 0xc8);
}
GUEST_ABI void chr_others(Chr* c, s32 zero, float step) {
    g_events.push_back({kCall + 0x100, of(c), bits(step), static_cast<u64>(static_cast<s64>(zero))});
    deed(c, 0x00);
}
GUEST_ABI void chr_manipulator(Chr* c, s32 local) {
    g_events.push_back({kCall + 0x128, of(c), static_cast<u64>(static_cast<s64>(local)), 0});
    deed(c, 0x28);
}
GUEST_ABI u64 chr_first(Chr* c) {
    g_events.push_back({kCall + 0x1b8, of(c), 0, 0});
    deed(c, 0xb8);
    return 0xabcdef00ull | person(c)->first;  // the answer is a byte
}
GUEST_ABI u64 chr_has_cloth(Chr* c) {
    g_events.push_back({kCall + 0x468, of(c), 0, 0});
    deed(c, 0x68);
    return 0x12345600ull | person(c)->has_cloth;
}
GUEST_ABI void wrong_slot() { g_events.push_back({kPanicked, 99, 0, 0}); }

GUEST_ABI void set_cloth_state(Chr* c, s32 state) {
    g_events.push_back({kClothSet, of(c), static_cast<u64>(static_cast<s64>(state)), 0});
    c->cloth_state = person(c)->cloth_other ? person(c)->cloth_given : state;
}
// What plugins do to the steps: at their point in ours, and here, where the
// lists are made as well and nobody has begun, in the game's version.
bool g_steps_change = false;
void change_steps(World* w) {
    constexpr float kTimes[] = {1, 0.25f, 0, 2, 0.5f};
    for (Entry* e = w->full_update_list.head; e; e = e->next)
        e->delta_time *= kTimes[(of(e->actor) - of(g_s.people)) / sizeof(Person) % std::size(kTimes)];
}
void point(World* w) {
    g_events.push_back({kPoint, of(w), 0, 0});
    change_steps(w);
}
GUEST_ABI void share_cloth(bb::SprjClothCandidates* all) {
    u64 at[2];
    std::memcpy(at, all->from, sizeof at);
    g_events.push_back({kClothShared, at[0], at[1], static_cast<u64>(all->end - all->begin) | (of(all) % 16) << 32});
    for (Chr** c = all->begin; c != all->end; ++c) g_events.push_back({kNear, of(*c), 0, 0});
    std::reverse(all->begin, all->end);  // the game's sorts them in place
    if (g_steps_change) change_steps(&g_s.world);
}
// The game's own list of them grows here instead of in its temporary heap.
GUEST_ABI void push_back(u64 vector, Chr* const* c) {
    if (!load<u64>(vector + 0x08)) {
        store<u64>(vector + 0x08, of(g_vector));
        store<u64>(vector + 0x10, of(g_vector));
        store<u64>(vector + 0x18, of(g_vector + std::size(g_vector)));
    }
    Chr** end = reinterpret_cast<Chr**>(static_cast<std::uintptr_t>(load<u64>(vector + 0x10)));
    *end++ = *c;
    store<u64>(vector + 0x10, of(end));
}
GUEST_ABI void allocator_flags(u64* out, u64, u64) { *out = 0x20; }
GUEST_ABI void allocator_free(u64, u64) {}
GUEST_ABI void runtime_missing() { g_events.push_back({kPanicked, 98, 0, 0}); }

GUEST_ABI u64 allocate(Object* heap, u64 size, u64 align) {
    const bool first = heap == &g_s.heaps[0];
    g_events.push_back({kMemory, first, size, align});
    if (first && g_s.first_heap_has_none && g_s.memory_used % 2 == 0) return 0;
    const u64 at = of(g_s.memory) + g_s.memory_used;
    g_s.memory_used += static_cast<u32>(size);
    return at;
}
GUEST_ABI void give_back(u64 allocator, u64 p) { g_events.push_back({kFreed, allocator, p, 0}); }
GUEST_ABI u64 allocator_of(u64) { return of(g_s.last_allocator); }

// A job queued where no group is waited for yet begins one, as in the game.
void group_begun() {
    if (g_s.holder) return;
    Group& g = g_s.groups[g_s.groups_made++ % kGroups];
    g.refs = g_s.group_refs >> (g_s.groups_made % 8) & 1 ? 2 : 1;
    g_s.holder = of(&g);
}
template <u64 kWhich>
GUEST_ABI void queue_one(Threads* t, Chr* c) {
    g_events.push_back({kQueued, kWhich, of(t), of(c)});
    group_begun();
}
template <u64 kWhich>
GUEST_ABI void queue_all(Threads* t) {
    g_events.push_back({kQueuedAll, kWhich, of(t), 0});
    group_begun();
}
GUEST_ABI u64 wait_event(u64 event, s32 ms) { return g_events.push_back({kWaited, event, static_cast<u64>(static_cast<s64>(ms)), 0}), 1; }
GUEST_ABI void delete_group(u64 group) { g_events.push_back({kGroupGone, group, 0, 0}); }
GUEST_ABI void wake_pool(u64 pool) { g_events.push_back({kWoken, pool, 0, 0}); }

GUEST_ABI void short_frame(bb::ChrCtrl* ctrl, float step) { g_events.push_back({kShortFrameRun, of(ctrl), bits(step), 0}); }
template <u64 kWhich>
GUEST_ABI void animated(u64 world, u64 jobs, u64 pool, float step) {
    g_events.push_back({kAnimated, kWhich ^ world, jobs ^ pool << 8, bits(step)});
    if (g_s.dirty & 1) g_s.havok.threaded ^= 1;  // read again after it
}
GUEST_ABI void jobs_done(u64 jobs, s32 one) { g_events.push_back({kJobsDone, jobs, static_cast<u64>(static_cast<s64>(one)), 0}); }
GUEST_ABI void pool_done(u64 pool) { g_events.push_back({kPoolDone, pool, 0, 0}); }
GUEST_ABI void after_animate(u64 what, const TaskData* data) { g_events.push_back({kAfter, what, data->vtable, bits(data->step)}); }

u64 g_chr_vtable[0x480 / 8], g_heap_vtable[16], g_runtime_vtable[16], g_event_vtable[8], g_group_vtable[4], g_pool_vtable[16], g_last_vtable[16];

template <std::size_t N>
void vtable(u64 (&table)[N], std::initializer_list<std::pair<int, const void*>> slots) {
    for (u64& s : table) s = of(reinterpret_cast<const void*>(&wrong_slot));
    for (const auto& [at, fn] : slots) table[at / 8] = of(fn);
}
template <class F>
const void* f(F* fn) {
    return reinterpret_cast<const void*>(fn);
}

void make_stubs() {
    vtable(g_chr_vtable, {{0xc8, f(&chr_begin)}, {0xd0, f(&chr_called<0xd0>)}, {0xd8, f(&chr_called<0xd8>)}, {0xe0, f(&chr_called<0xe0>)},
                          {0xe8, f(&chr_called<0xe8>)}, {0xf8, f(&chr_called<0xf8>)}, {0x100, f(&chr_others)}, {0x108, f(&chr_called<0x108>)},
                          {0x110, f(&chr_called<0x110>)}, {0x120, f(&chr_called<0x120>)}, {0x128, f(&chr_manipulator)}, {0x1b8, f(&chr_first)},
                          {0x468, f(&chr_has_cloth)}});
    vtable(g_heap_vtable, {{0x58, f(&allocate)}});
    vtable(g_runtime_vtable, {{0x20, f(&allocator_flags)}, {0x70, f(&allocator_free)}});
    vtable(g_last_vtable, {{0x70, f(&give_back)}});
    vtable(g_event_vtable, {{0x18, f(&wait_event)}});
    vtable(g_group_vtable, {{0x00, f(&delete_group)}});
    vtable(g_pool_vtable, {{0x40, f(&pool_done)}});
    using eboot_kit::stub;
    stub(0x24b55b0, f(&panicked));
    stub(0x247d250, f(&runtime_missing));
    stub(0x1ceb3b0, f(&push_back));
    stub(0x247b720, f(&allocator_of));
    stub(0x2432200, f(&wake_pool));
    stub(kSetClothState, f(&set_cloth_state));
    stub(kShareCloth, f(&share_cloth));
    stub(kQueueAct, f(&queue_one<kQueueAct>));
    stub(kQueueMove, f(&queue_one<kQueueMove>));
    stub(kQueueWaiting, f(&queue_one<kQueueWaiting>));
    stub(kQueueAway, f(&queue_one<kQueueAway>));
    stub(kQueueTargets, f(&queue_all<kQueueTargets>));
    stub(kQueueTidy, f(&queue_all<kQueueTidy>));
    stub(kShortFrame, f(&short_frame));
    stub(kAnimateThreaded, f(&animated<kAnimateThreaded>));
    stub(kAnimate, f(&animated<kAnimate>));
    stub(kHavokJobsDone, f(&jobs_done));
    stub(kAfterAnimate, f(&after_animate));
}

// A thread's word of the game's, by the offset's place in its data.
u64& thread_word(u64 offset_at, u64 more = 0) { return ref<u64>(of(eboot_kit::tcb()) + load<u64>(game_address(offset_at)) + more); }

// ---- The scenes ---------------------------------------------------------------------

void fill(void* p, std::size_t n, eboot_kit::Rng& rng) {
    for (std::size_t i = 0; i + 8 <= n; i += 8) store<u64>(of(p) + i, rng.next());
}

// Whether it is a wild one: its characters' functions change things.
bool make_scene(eboot_kit::Rng& rng, float* step) {
    fill(&g_s, sizeof g_s, rng);
    World& w = g_s.world;
    const bool wild = rng.chance(0.4);
    const int sets = rng.chance(0.03) ? rng.range(-2, 0) : rng.range(1, kSets);
    w.active_chr_set_count = sets;
    w.entity_lookup_count = static_cast<u32>(rng.range(-1, kSets));
    w.chr_thread = &g_s.threads;
    w.update_counter = rng.chance(0.1) ? 0xffffffffu - static_cast<u32>(rng.range(0, 40)) : static_cast<u32>(rng.range(0, 100000));
    w.collision_transition_ready[0] = static_cast<u8>(rng.chance(0.6) ? 0 : rng.range(1, 255));
    w.full_update_list = w.skipped_update_list = w.other_update_list = {};
    int who = 0;
    const auto next_person = [&](bb::ChrSetEntry<Chr>* slot) {
        Person& p = g_s.people[who++];
        Chr& c = p.chr;
        c.vftable = g_chr_vtable;
        c.chr_set_entry = slot;
        c.chr_ctrl = &p.ctrl;
        c.chr_module = &p.modules;
        c.update_step = rng.uniform(0, 0.1f);
        constexpr s32 kIntervals[] = {-1, -3, 0, 0, 0, 0, 1, 2, 2, 2, 3, 5, 5, 7, 30, 30};
        c.update_interval = kIntervals[rng.range(0, 15)];
        c.cloth_state = rng.range(-4, 2);
        p.ctrl.owner = &c;
        p.modules.data = &p.data;
        p.modules.physics = &p.physics;
        p.modules.action_flag = &p.action;
        if (rng.chance(0.9)) p.data.flags &= static_cast<u16>(~bb::CHR_DATA_MODULE_NOT_UPDATED_BIT);
        if (rng.chance(0.7)) p.physics.standing_flags &= 0xfe;
        p.first = rng.chance(0.12) ? 1 : 0;
        p.has_cloth = rng.chance(0.5) ? 1 : 0;
        p.cloth_given = rng.range(-5, 2);
        p.cloth_other = rng.chance(0.2) ? 1 : 0;
        constexpr u8 kAt[] = {0x28, 0xb8, 0x68, 0xc8, 0xd0, 0xd8, 0xe0, 0x00, 0xe8, 0x08};
        p.deed_at = kAt[rng.range(0, 9)];
        p.deed = wild && rng.chance(0.3) ? static_cast<Deed>(rng.range(1, 8)) : Deed::None;
        if (slot) {
            slot->chr = &c;
            slot->load_state = rng.chance(0.85) ? 4 : rng.range(0, 6);
            slot->transition_state_flags = (slot->transition_state_flags & ~7ull) | (rng.chance(0.07) ? 1 : 0) | (rng.chance(0.4) ? 2 : 0);
            slot->backread_group_binding = rng.chance(0.2) ? nullptr : &p.binding;
            p.binding.active_flags = static_cast<u8>((p.binding.active_flags & ~1) | (rng.chance(0.8) ? 1 : 0));
        }
        return &c;
    };
    for (int i = 0; i < kSets; ++i) {
        Set& set = g_s.sets[i];
        w.unknown_handle_entries[i].ptr = of(&set);
        const s32 slots = rng.chance(0.15) ? rng.range(-1, 0) : rng.range(1, kSlots);
        set.capacity = static_cast<decltype(set.capacity)>(slots);
        set.entries = g_s.slots[i].slot;
        const double holes = rng.uniform(0, 0.8f);
        for (int k = 0; k < kSlots; ++k) {
            set.entries[k].chr = nullptr;
            if (who < kPeople - 2 && !rng.chance(holes)) next_person(&set.entries[k]);
        }
    }
    w.main_player = reinterpret_cast<bb::PlayerIns*>(next_person(nullptr));
    g_s.debug.camera_follow_override = rng.chance(0.2) ? next_person(nullptr) : nullptr;
    g_s.threads.chr_thread = reinterpret_cast<bb::CSEzWork*>(0x1111222233334444ull);
    g_s.threads.chr_thread_state = reinterpret_cast<bb::CSEzWorkCompletionHolder*>(rng.chance(0.05) ? nullptr : &g_s.holder);
    for (Group& g : g_s.groups) g = {of(g_group_vtable), rng.range(1, 3), 0, of(g_event_vtable)};
    g_s.groups_made = 1;
    g_s.holder = rng.chance(0.8) ? of(&g_s.groups[0]) : 0;
    const u64 begin = 0x100000 + rng.next() % 1000 * 0x20;
    store<u64>(of(g_s.session) + 0xf8, begin);
    store<u64>(of(g_s.session) + 0x100, begin + static_cast<u64>(rng.range(0, 4)) * 0x20);
    g_s.havok.world = rng.chance(0.9) ? &g_s.havok_world : nullptr;
    g_s.havok.pool = of(&g_s.havok_pool);
    g_s.havok.threaded = static_cast<u8>(rng.chance(0.5) ? rng.range(1, 255) : 0);
    g_s.havok_pool.vtable = of(g_pool_vtable);
    g_s.dirty = static_cast<u8>(rng.chance(0.1) ? 1 : 0);
    for (Object& h : g_s.heaps) h.vtable = of(g_heap_vtable);
    g_s.runtime.more[4] = of(g_runtime_vtable);  // its allocator, at +0x28
    g_s.first_heap_has_none = rng.chance(0.15) ? 1 : 0;
    g_s.memory_used = 0;
    store<u64>(of(g_s.last_allocator), of(g_last_vtable));
    *step = rng.chance(0.5) ? 1.0f / 30 : rng.uniform(0, 0.2f);
    return wild;
}

void begin_run(u8 threads, u64 last_allocator) {
    store<u8>(game_address(kOnThreads), threads);
    store<u64>(game_address(kDebug), of(&g_s.debug));
    store<u64>(game_address(kSession), of(g_s.session));
    store<u64>(game_address(kCloth), of(&g_s.cloth));
    store<u64>(game_address(kBehavior), 1);
    store<u64>(game_address(kHavokBehavior), of(&g_s.havok));
    store<u64>(game_address(kHeap), of(&g_s.heaps[0]));
    store<u64>(game_address(kSecondHeap), of(&g_s.heaps[1]));
    thread_word(0x57e4568) = of(&g_s.runtime);
    thread_word(0x57e44a8, 0x10) = last_allocator;
    g_events.clear();
}

struct Counts {
    u64 scenes = 0, people = 0, turns = 0, waiting = 0, away = 0, events = 0, compared = 0;
};
int listed(const List& l) {
    int n = 0;
    for (const Entry* e = l.head; e; e = e->next) ++n;
    return n;
}

bool is_point(const Event& e) { return e.kind == kPoint; }
bool is_begin(const Event& e) { return e.kind == kCall + 0xc8; }

// `plugins`: with the point asked for, against the game's version with the same steps.
int differential(int scenes, std::uint64_t seed, Counts* counts = nullptr, bool plugins = false) {
    const int before = g_failed;
    eboot_kit::Rng rng(seed);
    static Scene start, after, lists;
    for (int i = 0; i < scenes; ++i) {
        float step;
        const bool wild = make_scene(rng, &step);
        const u8 threads = static_cast<u8>(rng.chance(0.7) ? rng.range(1, 255) : 0);
        const u64 allocator = rng.chance(0.5) ? of(g_s.last_allocator) : 0;
        std::memcpy(&start, &g_s, sizeof g_s);
        // The game's frame and its last step, through the compare stand-in where nothing changes under its reading.
        g_original = eboot_kit::fn<FrameFn>(kFrame);
        g_original_finish = eboot_kit::fn<FrameFn>(kFinish);
        begin_run(threads, allocator);
        const u64 differ = g_compare.differ.load();
        g_steps_change = plugins;
        if (wild || plugins) {
            g_original(&g_s.world, step);
        } else {
            // Its questions come before the frame's calls: only those are the frame's own.
            compare_frame(&g_s.world, step);
            CHECK(g_compare.differ.load() == differ);
            std::size_t asked = 0;
            while (asked < g_events.size() && g_events[asked].kind == kCall + 0x1b8) ++asked;
            g_events.erase(g_events.begin(), g_events.begin() + static_cast<std::ptrdiff_t>(asked));
        }
        g_steps_change = false;
        std::memcpy(&lists, &g_s, sizeof g_s);
        const u8 threads_after = load<u8>(game_address(kOnThreads));
        const std::vector<Event> frame = g_events;
        g_events.clear();
        g_original_finish(&g_s.world, step);
        std::memcpy(&after, &g_s, sizeof g_s);
        const std::vector<Event> finish = g_events;

        std::memcpy(&g_s, &start, sizeof g_s);
        begin_run(threads, allocator);
        chr_frame(&g_s.world, step);
        CHECK(std::count_if(g_events.begin(), g_events.end(), is_point) == (plugins ? 1 : 0));
        if (const auto at = std::find_if(g_events.begin(), g_events.end(), is_point); at != g_events.end()) {
            const auto begin = std::find_if(g_events.begin(), g_events.end(), is_begin);
            CHECK(at->a == of(&g_s.world) && (begin == g_events.end() || begin == at + 1));
            g_events.erase(at);
        }
        CHECK(g_events == frame);
        CHECK(std::memcmp(&lists, &g_s, sizeof g_s) == 0);
        CHECK(load<u8>(game_address(kOnThreads)) == threads_after);
        g_events.clear();
        chr_frame_finish(&g_s.world, step);
        CHECK(g_events == finish);
        CHECK(std::memcmp(&after, &g_s, sizeof g_s) == 0);
        for (const Event& e : frame) CHECK(e.kind != kPanicked);

        if (counts) {
            ++counts->scenes;
            counts->turns += static_cast<u64>(listed(lists.world.full_update_list));
            counts->waiting += static_cast<u64>(listed(lists.world.skipped_update_list));
            counts->away += static_cast<u64>(listed(lists.world.other_update_list));
            counts->events += frame.size() + finish.size();
            counts->compared += !wild;
        }
        if (g_quiet && g_failed != before) break;
    }
    return g_failed - before;
}

// ---- The rest -------------------------------------------------------------------------

// A changed list is not what the compare expects.
void the_compare() {
    eboot_kit::Rng rng(5);
    int told = 0, tried = 0;
    for (int i = 0; i < 400; ++i) {
        float step;
        if (make_scene(rng, &step)) continue;
        begin_run(1, 0);
        const auto ask = [](void*, const Chr* c) { return person(c)->first != 0; };
        const Expected want = expected_lists(&g_s.world, step, ask);
        eboot_kit::fn<FrameFn>(kFrame)(&g_s.world, step);
        World& w = g_s.world;
        CHECK(same_lists(&w, want));
        List* const all[] = {&w.full_update_list, &w.skipped_update_list, &w.other_update_list};
        List& l = *all[rng.range(0, 2)];
        const int how = rng.range(0, 4);
        if (how == 0) {
            w.standing_ground_check ^= 1;
        } else if (!l.head) {
            static Entry extra;
            extra = {&g_s.people[0].chr, step, 0, nullptr};
            l.head = l.tail = &extra;
        } else if (how == 1) {
            l.head = l.head->next;  // one missing
            if (!l.head) l.tail = nullptr;
        } else if (how == 2) {
            l.head->delta_time *= 2;
        } else if (how == 3) {
            l.head->actor = w.main_player ? reinterpret_cast<Chr*>(w.main_player) : nullptr;
        } else {
            if (l.head == l.tail) continue;
            Entry* const second = l.head->next;  // two the other way round
            std::swap(l.head->actor, second->actor);
            if (bits(l.head->delta_time) == bits(second->delta_time) && l.head->actor == second->actor) continue;
        }
        ++tried;
        if (!same_lists(&w, want)) ++told;
        else if (!g_quiet) std::printf("a list changed in way %d was taken for the game's\n", how);
    }
    CHECK(tried > 100 && told == tried);
}

int g_handed = 0;
World* g_handed_world;
float g_handed_step;
GUEST_ABI void handed(World* w, float step) { ++g_handed, g_handed_world = w, g_handed_step = step; }

void handed_over() {
    eboot_kit::Rng rng(9);
    float step;
    do make_scene(rng, &step);
    while (g_s.world.active_chr_set_count < 1);
    g_original = &handed;
    begin_run(1, 0);
    CHECK(chr_frame_ask(true));  // (no frame of ours, no point)
    const u64 frames = g_counts[kFrames].load(), left = g_counts[kHandedOver].load();
    int expected = 0;
    for (const u64 slot : {kDebug, kSession, kCloth, kBehavior, kHavokBehavior}) {
        const u64 had = load<u64>(game_address(slot));
        store<u64>(game_address(slot), 0);
        chr_frame(&g_s.world, step);
        store<u64>(game_address(slot), had);
        CHECK(g_handed == ++expected && g_handed_world == &g_s.world && g_handed_step == step);
    }
    // More places than the cloth's list holds, though none is taken.
    static bb::ChrSetEntry<Chr> many[kMostNear + 1];
    static Entry entries[kMostNear + 1];
    static Set large;
    large.entries = many;
    g_s.world.active_chr_set_count = 1;
    g_s.world.unknown_handle_entries[0].ptr = of(&large);
    large.capacity = kMostNear + 1;
    chr_frame(&g_s.world, step);
    CHECK(g_handed == ++expected && g_events.empty() && g_counts[kFrames].load() == frames);
    CHECK(g_counts[kHandedOver].load() - left == static_cast<u64>(expected));
    CHECK(chr_frame_ask(false));
    // As many as it holds, all taken.
    static Person one;
    one = g_s.people[0];
    one.chr.update_interval = 0;
    one.data.flags = 0;
    one.modules.data = &one.data;
    one.modules.physics = &one.physics;
    one.chr.chr_module = &one.modules;
    one.deed = Deed::None;
    many[0].load_state = 4;
    one.chr.chr_set_entry = &many[0];
    for (auto& s : many) s.chr = &one.chr;
    large.capacity = kMostNear;
    g_s.world.entity_lookup_count = 0;
    static u64 heap_vtable[16];
    heap_vtable[0x58 / 8] = of(f(+[](u64, u64, u64) GUEST_ABI -> u64 { return of(entries); }));
    g_s.heaps[0].vtable = of(heap_vtable);
    g_s.world.full_update_list = {};
    chr_frame(&g_s.world, step);
    CHECK(g_handed == expected && g_counts[kFrames].load() == frames + 1 && listed(g_s.world.full_update_list) == kMostNear);
    CHECK(g_counts[kHandedOver].load() - left == static_cast<u64>(expected));
}

// (A line is held until the log is decided on.)
std::string reported() {
    const std::size_t held = host_log_detail::g_hold_n;
    report();
    return std::string(host_log_detail::g_hold + held, host_log_detail::g_hold_n - held);
}

// The point is there while it is asked for, and with our version in place.
void the_point() {
    eboot_kit::Rng rng(33);
    g_original = &handed;
    const auto called = [&] {
        float step;
        make_scene(rng, &step);
        begin_run(1, 0);
        const int before = g_handed;
        chr_frame(&g_s.world, step);
        CHECK(g_handed == before && !g_events.empty());
        return std::count_if(g_events.begin(), g_events.end(), is_point);
    };
    CHECK(called() == 0);
    for (const int other : {0, 2}) {  // the game's version, or both in a compare run
        g_placed = other;
        CHECK(!chr_frame_ask(true) && called() == 0 && reported().empty());
    }
    g_placed = 1;
    CHECK(called() == 0 && reported().find("the plugins") == std::string::npos);
    CHECK(chr_frame_ask(true) && called() == 1 && called() == 1);
    chr_frame_turns(nullptr);
    CHECK(called() == 0);
    chr_frame_turns(&point);
    CHECK(called() == 1 && chr_frame_ask(false) && called() == 0);
    CHECK(reported().find(", the plugins 0.") != std::string::npos);
    CHECK(chr_frame_ask(true));
    Counts n;
    const int bad = differential(20000, 3, &n, true);
    CHECK(chr_frame_ask(false));
    std::printf("%s: %llu frames with the plugins' point and the game's with the same steps, %llu characters in their turn: %d differences\n",
                kTest, static_cast<ull>(n.scenes), static_cast<ull>(n.turns), bad);
    CHECK(n.turns > 50000);
}

// Each step's time is its own, and together they are the frame's.
void the_clock() {
    eboot_kit::Rng rng(21);
    u64 took = 0, said = 0, turns = 0, waiting = 0, away = 0;
    u64 counts[kCounts];
    for (int i = 0; i < kCounts; ++i) counts[i] = g_counts[i].load();
    for (int i = 0; i < 300;) {
        float step;
        if (make_scene(rng, &step)) continue;  // (in a wild one the lists lose some again)
        begin_run(static_cast<u8>(i++ % 2), 0);
        u64 all = 0;
        for (const auto& t : g_ticks) all += t.load();
        const u64 t0 = __rdtsc();
        chr_frame(&g_s.world, step);
        took += __rdtsc() - t0;
        for (const auto& t : g_ticks) said += t.load();
        said -= all;
        turns += static_cast<u64>(listed(g_s.world.full_update_list));
        waiting += static_cast<u64>(listed(g_s.world.skipped_update_list));
        away += static_cast<u64>(listed(g_s.world.other_update_list));
    }
    CHECK(said <= took && said > took / 2);
    CHECK(g_counts[kFrames].load() - counts[kFrames] == 300);
    CHECK(g_counts[kEveryFrame].load() + g_counts[kItsTurn].load() - counts[kEveryFrame] - counts[kItsTurn] == turns);
    CHECK(g_counts[kWaiting].load() - counts[kWaiting] == waiting && g_counts[kAway].load() - counts[kAway] == away);
    const std::string line = reported();
    CHECK(line.starts_with("[bbhost] decomp: the characters' frame, ms on the main thread over "));
    CHECK(line.ends_with(" away; frames left to the game's version: " + std::to_string(g_counts[kHandedOver].load()) + "\n"));
    std::printf("%s", line.c_str());
}

}  // namespace

int main() {
    alarm(300);
    eboot_kit::load(kTest);
    CHECK(std::memcmp(eboot_kit::file_at(kTest, kFrame), kFrameEntry, sizeof kFrameEntry) == 0);
    CHECK(std::memcmp(eboot_kit::file_at(kTest, kFinish), kFinishEntry, sizeof kFinishEntry) == 0);
    // As the file has it, as loaded here (its thread's memory read another way), and with one byte changed.
    std::vector<u8> body(eboot_kit::at(kFrame), eboot_kit::at(kFrameEnd));
    CHECK(chr_frame_body_ok(eboot_kit::file_at(kTest, kFrame)) && chr_frame_body_ok(body.data()));
    CHECK(std::memcmp(body.data(), eboot_kit::file_at(kTest, kFrame), body.size()) != 0);
    for (const u64 at : {u64{0}, u64{0x130}, u64{0x13a}, u64{0x14d}, u64{0x157}, kFrameEnd - kFrame - 1}) {
        body[at] ^= 1;
        CHECK(!chr_frame_body_ok(body.data()));
        body[at] ^= 1;
    }
    make_stubs();
    decomp_chr_frame_add();
    chr_frame_turns(&point);
    Counts n;
    const int bad = differential(40000, 1, &n);
    std::printf("%s: %llu frames of the game's and ours, %llu characters in their turn, %llu waiting, %llu away, %llu calls: %d differences; "
                "%llu read by the compare\n",
                kTest, static_cast<ull>(n.scenes), static_cast<ull>(n.turns), static_cast<ull>(n.waiting), static_cast<ull>(n.away),
                static_cast<ull>(n.events), bad, static_cast<ull>(n.compared));
    CHECK(n.turns > 100000 && n.waiting > 50000 && n.away > 50000 && n.compared > 10000);
    the_compare();
    handed_over();
    the_clock();
    the_point();
    int caught = 0;
    const int real = g_failed;
    g_quiet = true;
    constexpr int kMutants = 7;
    for (g_chr_frame_mutant = 1; g_chr_frame_mutant <= kMutants; ++g_chr_frame_mutant) {
        if (differential(2000, 7)) ++caught;
        else std::printf("%s: mistake %d was not caught\n", kTest, g_chr_frame_mutant);
    }
    g_chr_frame_mutant = 0;
    g_failed = real + (caught == kMutants ? 0 : 1);
    std::printf("%s: %d of %d deliberate mistakes caught; %s\n", kTest, caught, kMutants, g_failed ? "FAILED" : "ok");
    return g_failed ? 1 : 0;
}
