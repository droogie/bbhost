// A world for the game's event scripts, for the tests that run them
// (event_interpreter_test.cpp, event_own_lines_test.cpp) with the game's own
// interpreter or with ours, decomp/events/interpreter.cpp, which this
// includes. The interpreter's eight functions take the game's place at their
// entries for "ours" and give it back for "the game's", so every caller -
// the game's own code included - reaches the version under test, as in the
// game. Everything they touch lives in one arena (the events, their scripts,
// a fake heap, the EMK system, the flag store), so a step can be run twice
// from the same bytes, and what the two leave compared.
//
// The game's Advance, Clear, AddCondition, the conditions' own updates and
// the behaviour digit run as they are; the heap, the event-sync broadcast,
// the restart queue and DL_PANIC are fakes that record, and so is each bank's
// function, which carries out a few instructions of its own (script()).
//
// The including file names itself first: #define EVENT_WORLD_TEST "name".
#pragma once

#include "decomp/events/interpreter.cpp"

#include "eboot_kit.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <sys/mman.h>

// What the decomp file links against in the game.
void* thunk_wrap(void* fn) { return fn; }
extern "C" GUEST_ABI std::int64_t hle_call_guest6(void* fn, std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3,
                                                  std::int64_t a4, std::int64_t a5) {
    return reinterpret_cast<GUEST_ABI std::int64_t (*)(std::int64_t, std::int64_t, std::int64_t, std::int64_t, std::int64_t,
                                                       std::int64_t)>(fn)(a0, a1, a2, a3, a4, a5);
}

namespace {

using eboot_kit::at;

const char* const kTest = EVENT_WORLD_TEST;
int g_bad = 0;

// ---- The image: entries placed and restored -------------------------------

void writable(std::uint64_t bn, std::size_t n) {
    const std::uint64_t lo = bn & ~0xfffull, hi = (bn + n + 0xfff) & ~0xfffull;
    if (mprotect(reinterpret_cast<void*>(lo), hi - lo, PROT_READ | PROT_WRITE | PROT_EXEC) != 0) {
        std::printf("%s: cannot unprotect 0x%llx\n", kTest, static_cast<unsigned long long>(bn));
        std::exit(1);
    }
}

void jump(std::uint64_t bn, const void* to) {
    writable(bn, 14);
    std::uint8_t* p = at(bn);
    const auto d = reinterpret_cast<std::uint64_t>(to);
    p[0] = 0xff;
    p[1] = 0x25;
    std::memset(p + 2, 0, 4);
    std::memcpy(p + 6, &d, 8);
}

struct Entry {
    std::uint64_t bn;
    const std::uint8_t* bytes;
    std::size_t len;
    const void* ours;
};
const Entry kEntries[] = {
    {0x1bb93a0, kDispatchEntry, sizeof(kDispatchEntry), reinterpret_cast<const void*>(&emevd_dispatch_instruction)},
    {0x16ecdc0, kUpdateEntry, sizeof(kUpdateEntry), reinterpret_cast<const void*>(&SprjEmkEventIns_Update)},
    {0x16ed100, kEndEntry, sizeof(kEndEntry), reinterpret_cast<const void*>(&SprjEmkEventIns_EndOrRestart)},
    {0x16ec380, kHolderUpdateEntry, sizeof(kHolderUpdateEntry), reinterpret_cast<const void*>(&SprjEmkConditionHolder_Update)},
    {0x16ec4a0, kLatchEntry, sizeof(kLatchEntry), reinterpret_cast<const void*>(&SprjEmkConditionHolder_LatchGroupBits)},
    {0x16ec5a0, kQueryGroupEntry, sizeof(kQueryGroupEntry), reinterpret_cast<const void*>(&SprjEmkConditionHolder_QueryGroup)},
    {0x16ec660, kQueryMainEntry, sizeof(kQueryMainEntry), reinterpret_cast<const void*>(&SprjEmkConditionHolder_QueryMain)},
    {0x16ebcf0, kGroupQueryEntry, sizeof(kGroupQueryEntry), reinterpret_cast<const void*>(&SprjEmkConditionGroup_Query)},
};

void place_ours() {
    for (const Entry& e : kEntries) jump(e.bn, e.ours);
}

void place_game() {
    for (const Entry& e : kEntries) {
        writable(e.bn, e.len);
        std::memcpy(at(e.bn), e.bytes, e.len);
    }
}

// ---- The arena ------------------------------------------------------------

constexpr std::size_t kArena = 1u << 20, kFixed = 64 * 1024;
alignas(64) std::uint8_t g_arena[kArena];
std::vector<std::uint8_t> g_snap, g_theirs, g_ours;

// Its fixed part: the heap's top, the log, the fakes.
struct Fixed {
    std::uint64_t top;  // the heap's next free byte (an arena offset)
    std::uint64_t log_n;
    std::uint64_t log[4096];
    alignas(16) std::uint8_t heap_object[16];
    alignas(16) std::uint8_t system[0x78];
    alignas(16) std::uint8_t dispatcher[0x78];
    alignas(16) std::uint8_t flag_man[0x40];
    alignas(16) std::uint8_t map_head[0x40];
    alignas(16) std::uint8_t map_node[0x40];
    alignas(16) std::uint8_t flags[1024];
};
static_assert(sizeof(Fixed) <= kFixed, "the fixed part fits");
Fixed& fx() { return *reinterpret_cast<Fixed*>(g_arena); }

void log(std::uint64_t a, std::uint64_t b = 0, std::uint64_t c = 0, std::uint64_t d = 0) {
    Fixed& f = fx();
    if (f.log_n + 4 > std::size(f.log)) return;
    f.log[f.log_n++] = a;
    f.log[f.log_n++] = b;
    f.log[f.log_n++] = c;
    f.log[f.log_n++] = d;
}

std::uint64_t used() { return fx().top; }

// The bytes up to the heap's top; beyond it, a fill both runs start from.
[[maybe_unused]] void snapshot() {
    g_snap.assign(g_arena, g_arena + used());
    const std::size_t pad = std::min<std::size_t>(64 * 1024, kArena - g_snap.size());
    std::memset(g_arena + g_snap.size(), 0xcd, pad);
}
[[maybe_unused]] void restore() {
    std::memcpy(g_arena, g_snap.data(), g_snap.size());
    const std::size_t pad = std::min<std::size_t>(64 * 1024, kArena - g_snap.size());
    std::memset(g_arena + g_snap.size(), 0xcd, pad);  // beyond the top, the same for both
}
[[maybe_unused]] void capture(std::vector<std::uint8_t>& out) { out.assign(g_arena, g_arena + used()); }

[[maybe_unused]] bool same(const char* what, int a, int b) {
    if (g_theirs == g_ours) return true;
    std::size_t k = 0;
    while (k < g_theirs.size() && k < g_ours.size() && g_theirs[k] == g_ours[k]) ++k;
    if (++g_bad <= 12) {
        std::printf("%s (%d, %d): the arenas differ at +0x%zx (sizes 0x%zx, 0x%zx): the game's %02x, ours %02x\n", what, a, b, k,
                    g_theirs.size(), g_ours.size(), k < g_theirs.size() ? g_theirs[k] : 0, k < g_ours.size() ? g_ours[k] : 0);
    }
    return false;
}

// The heap: a bump allocator in the arena; frees are logged.
GUEST_ABI void* heap_alloc(void*, std::uint64_t size, std::uint64_t align) {
    Fixed& f = fx();
    const std::uint64_t a = align < 8 ? 8 : align;
    const std::uint64_t off = (f.top + a - 1) & ~(a - 1);
    if (off + size > kArena) {
        std::printf("%s: the arena is full\n", kTest);
        std::exit(1);
    }
    f.top = off + size;
    std::memset(g_arena + off, 0xab, size);
    log(1, off, size, align);
    return g_arena + off;
}
GUEST_ABI void heap_free(void*, void* p) { log(2, static_cast<std::uint8_t*>(p) - g_arena); }
void* g_heap_vtable[32];
GUEST_ABI void* heap_of(void*) { return fx().heap_object; }

// The game's helpers that reach the world, as recorders.
GUEST_ABI void broadcast(Ev* ev) { log(3, static_cast<std::uint64_t>(ev->core.event_id), static_cast<std::uint32_t>(ev->core.conditions.current_instruction), *ev->core.state); }
GUEST_ABI void enqueue_restart(void* system, const std::uint8_t* rec) {
    std::uint64_t args = 0;
    const std::uint8_t* copy;
    std::memcpy(&copy, rec + 0x10, 8);
    std::uint32_t size;
    std::memcpy(&size, rec + 0x18, 4);
    for (std::uint32_t i = 0; i < size && i < 8; ++i) args |= static_cast<std::uint64_t>(copy[i]) << (8 * i);
    std::uint64_t a, b;
    std::memcpy(&a, rec, 8);
    std::memcpy(&b, rec + 0x18, 8);
    std::uint64_t rd;
    std::memcpy(&rd, rec + 0x20, 8);
    log(4, a, b, args ^ rd ^ reinterpret_cast<std::uint64_t>(system));
}
GUEST_ABI void dl_panic(const char* file, int line, const char* fmt, const char* what) {
    std::printf("%s: DL_PANIC %s:%d %s\n", kTest, file, line, what);
    std::exit(1);
}

// ---- The bank functions ---------------------------------------------------

constexpr std::uint64_t kBanks[] = {0x1bc7160, 0x1bc8630, 0x1bbd1d0, 0x1bb9c50, 0x1bc40d0, 0x1bc2f60, 0x1bc75b0, 0x1bc8a90,
                                    0x1bbedd0, 0x1bc43f0, 0x1bc8030, 0x1bc53b0, 0x1bc0420, 0x1bba6a0, 0x1bc46e0, 0x1bc64e0,
                                    0x1bc37a0, 0x1bb97d0, 0x1bc5d90, 0x1bc6ad0, 0x1bc31e0, 0x16eb3b0};
bool g_scripted = false;
// Where a test wants another constant condition than the line's second byte: the
// object's last eight bytes, the first of them the value.
std::uint64_t (*g_constant_field)(const std::uint8_t* args) = nullptr;
constexpr std::uint64_t kConstantVt = 0x5786210, kTimerVt = 0x572d470, kGroupStateVt = 0x572ca70;

const std::uint8_t* instruction_args(const Ev* ev) {
    if (ev->instruction_arguments) return ev->instruction_arguments;
    const std::uint8_t* image = ev->instruction_source->data;
    std::int64_t blob;
    std::memcpy(&blob, image + 0x78, 8);
    return image + blob + ev->instruction->arguments_offset;
}

// A producer, as the game's condition instructions build theirs: allocated
// from the default heap, the prefix set, updated once with no time, added.
void add_condition(Ev* ev, std::int8_t group, std::uint64_t vtable, const std::uint8_t* fields, std::size_t n) {
    void* heap = *reinterpret_cast<void**>(at(kDefaultHeapSlot));
    auto* c = static_cast<std::uint8_t*>(virt<AllocFn>(heap, 0x58)(heap, 0x30, 8));
    std::memset(c, 0, 0x30);
    const std::uint64_t vt = vtable;
    std::memcpy(c, &vt, 8);
    const std::int32_t minus1 = -1;
    std::memcpy(c + 0x14, &minus1, 4);
    std::memcpy(c + 0x28, fields, n);
    const bb::FD4Time zero{0, 0.0f};
    virt<GroupUpdateFn>(c, 0x10)(reinterpret_cast<Group*>(c), &zero, ev);
    reinterpret_cast<GUEST_ABI void (*)(Holder*, std::uint32_t, void*)>(kAddCondition)(&ev->core.conditions,
                                                                                       static_cast<std::uint8_t>(group), c);
}

std::uint8_t script(int bank_index, void* d, Ev* ev, float dt) {
    const std::int32_t bank = ev->instruction->bank, id = ev->instruction->instruction_id;
    std::uint32_t dt_bits;
    std::memcpy(&dt_bits, &dt, 4);
    log(5, static_cast<std::uint64_t>(bank_index) << 32 | static_cast<std::uint32_t>(id),
        reinterpret_cast<std::uint64_t>(d) ^ reinterpret_cast<std::uint64_t>(ev), dt_bits);
    if (!g_scripted) return static_cast<std::uint8_t>(0x40 + bank_index);
    const std::uint8_t* a = instruction_args(ev);
    if (bank == 0 && id == 1) {  // a constant
        std::uint8_t v[8] = {static_cast<std::uint8_t>(a[1] & 1)};
        if (g_constant_field) {
            const std::uint64_t field = g_constant_field(a);
            std::memcpy(v, &field, 8);
        }
        add_condition(ev, static_cast<std::int8_t>(a[0]), kConstantVt, v, 8);
    } else if (bank == 0 && id == 0) {  // a group's state: mode 0, desired, first update, target
        const std::uint8_t f[8] = {0, static_cast<std::uint8_t>(a[1] & 1), 0, 1, a[2], 0, 0, 0};
        add_condition(ev, static_cast<std::int8_t>(a[0]), kGroupStateVt, f, 8);
    } else if (bank == 1 && id == 0) {  // a timer
        float seconds = static_cast<float>(a[1] % 4) * 0.0333333351f;
        std::uint8_t f[8] = {};
        std::memcpy(f, &seconds, 4);
        f[4] = 1;
        add_condition(ev, static_cast<std::int8_t>(a[0]), kTimerVt, f, 8);
    } else if (bank == 1000 && id == 3) {  // skip
        ev->instruction_delta = static_cast<std::int32_t>(a[0] % 3) + 1;
    } else if (bank == 1000 && id == 4) {  // end
        virt<EndFn>(ev, 0x30)(ev, 0);
    } else if (bank == 1000 && id == 2) {  // restart
        virt<EndFn>(ev, 0x30)(ev, 1);
    } else if (bank == 2000 && id == 3) {  // the latched bits cleared
        *ev->core.state = 0;
    } else if (bank == 5 && id == 0) {  // the next broadcast suppressed
        ev->suppress_callback_once = 1;
    } else if (bank == 11 && id == 0) {  // yield
        ev->continue_update = 0;
    }
    return static_cast<std::uint8_t>(a[0] & 1);
}

template <int I>
GUEST_ABI std::uint8_t bank_stub(void* d, Ev* ev, float dt) {
    return script(I, d, ev, dt);
}
template <int... I>
void stub_banks(std::integer_sequence<int, I...>) {
    (jump(kBanks[I], reinterpret_cast<const void*>(&bank_stub<I>)), ...);
}
GUEST_ABI std::uint64_t draw_stub(std::int32_t id, std::uint32_t on) {
    log(6, static_cast<std::uint32_t>(id), on);
    return 0x77;
}

// ---- The world the events see ---------------------------------------------

constexpr std::uint32_t kBlockSize = 8192;

void reset_arena() {
    std::memset(g_arena, 0, kArena);
    Fixed& f = fx();
    f.top = kFixed;
    const void* vt = g_heap_vtable;
    std::memcpy(f.heap_object, &vt, 8);
    // SprjEmkSystem: the dispatcher at +0x38, debug off (+0x70).
    void* d = f.dispatcher;
    std::memcpy(f.system + 0x38, &d, 8);
    // SprjEventFlagMan: one block (0) of 8192 flags, stored by pointer.
    std::memcpy(f.flag_man + 0x1c, &kBlockSize, 4);
    void* head = f.map_head;
    std::memcpy(f.flag_man + 0x38, &head, 8);
    void* node = f.map_node;
    std::memcpy(f.map_head + 8, &node, 8);
    f.map_head[0x19] = 1;  // the head is nil
    std::memcpy(f.map_node + 0x00, &head, 8);  // left
    std::memcpy(f.map_node + 0x10, &head, 8);  // right
    f.map_node[0x19] = 0;
    const std::uint32_t block = 0, kind = 2;
    std::memcpy(f.map_node + 0x20, &block, 4);
    std::memcpy(f.map_node + 0x28, &kind, 4);
    void* storage = f.flags;
    std::memcpy(f.map_node + 0x30, &storage, 8);
}

void set_globals() {
    Fixed& f = fx();
    void* p = f.heap_object;
    std::memcpy(at(kDefaultHeapSlot), &p, 8);
    p = f.system;
    std::memcpy(at(kEmkSystemSlot), &p, 8);
    p = f.flag_man;
    std::memcpy(at(kEventFlagManSlot), &p, 8);
}

// ---- An event ---------------------------------------------------------------

struct Who {
    std::int32_t event_id;
    std::int16_t slot;
    std::uint32_t map_id;
};

[[maybe_unused]] Who random_who(eboot_kit::Rng& rng) {
    Who w;
    w.event_id = rng.chance(0.1) ? -rng.range(1, 5) : rng.range(50, 160);
    w.slot = static_cast<std::int16_t>(rng.chance(0.1) ? -1 : rng.range(0, 3));
    w.map_id = rng.u32();
    return w;
}

Ev* new_event(const Who& who) {
    auto* ev = reinterpret_cast<Ev*>(heap_alloc(nullptr, sizeof(Ev), 16));
    std::memset(ev, 0, sizeof(Ev));
    const std::uint64_t vt = 0x5766810;  // SprjEmkEventIns
    std::memcpy(ev, &vt, 8);
    ev->core.state = ev->core.inline_state;
    ev->core.event_id = who.event_id;
    ev->core.slot = who.slot;
    ev->core.conditions.current_instruction = -1;
    ev->core.conditions.remote_instruction = -1;
    ev->core.network_source = 10000;
    ev->core.map_id = who.map_id;
    ev->flag_78 = 1;
    return ev;
}

struct Op {
    std::int32_t bank, id;
    int weight;
};
const Op kOps[] = {{0, 1, 6},    {0, 0, 2},   {1, 0, 2},  {1000, 3, 2}, {1000, 4, 1},    {1000, 2, 1}, {2000, 3, 1}, {5, 0, 1},
                   {11, 0, 2},   {1014, 7, 1}, {7, 0, 1}, {2012, 1, 1}, {2012, 0, 1},    {2001, 0, 1}, {3, 0, 1}};

// An event's script, which can be built more than once.
struct Line {
    std::int32_t bank, id;
    std::uint8_t a[8];
    std::uint32_t size = 8;  // how many of them it has
};
struct Script {
    Who who;
    std::vector<Line> lines;
    std::uint32_t behavior = 0;
    bool own_arguments = false;  // the event's own, one byte of them replacing a line's first
    std::uint8_t arguments[8] = {};
    std::uint32_t replaced_line = 0;
    std::uint64_t replaced_from = 0;
    bool retired = false;
};

[[maybe_unused]] Script random_script(eboot_kit::Rng& rng, const Op* ops, std::size_t kinds, int most) {
    Script s;
    s.who = random_who(rng);
    const int n = rng.range(1, most);
    int total = 0;
    for (std::size_t i = 0; i < kinds; ++i) total += ops[i].weight;
    for (int i = 0; i < n; ++i) {
        int pick = rng.range(0, total - 1);
        const Op* op = ops;
        while (pick >= op->weight) pick -= (op++)->weight;
        Line l{op->bank, op->id, {}};
        l.a[0] = static_cast<std::uint8_t>(rng.chance(0.4) ? 0 : rng.range(-4, 4));
        l.a[1] = static_cast<std::uint8_t>(rng.u32());
        l.a[2] = static_cast<std::uint8_t>(rng.range(-3, 3));
        l.a[4] = static_cast<std::uint8_t>(rng.u32() & 1);
        s.lines.push_back(l);
    }
    static const std::uint32_t kCodes[] = {0, 1, 2, 11, 21, 10};
    s.behavior = kCodes[rng.range(0, 5)];
    if (rng.chance(0.4)) {
        s.own_arguments = true;
        for (std::uint8_t& a : s.arguments) a = static_cast<std::uint8_t>(rng.range(-4, 4));
        s.replaced_line = static_cast<std::uint32_t>(rng.range(0, n - 1));
        s.replaced_from = static_cast<std::uint64_t>(rng.range(0, 7));
    }
    s.retired = rng.chance(0.05);
    return s;
}

// The event, with an EMEVD image of its own.
[[maybe_unused]] Ev* build(const Script& s) {
    Ev* ev = new_event(s.who);
    const std::size_t n = s.lines.size();
    auto* image = static_cast<std::uint8_t*>(heap_alloc(nullptr, 0x80 + 0x20 * n + 16 * n + 0x60, 16));
    std::memset(image, 0, 0x80);
    const std::int64_t table = 0x80, blob = 0x80 + 0x20 * static_cast<std::int64_t>(n), repl = blob + 16 * static_cast<std::int64_t>(n);
    std::memcpy(image + 0x28, &table, 8);
    std::memcpy(image + 0x78, &blob, 8);
    std::memcpy(image + 0x58, &repl, 8);
    for (std::size_t i = 0; i < n; ++i) {
        auto* in = reinterpret_cast<bb::SprjEmkInstructionRecord*>(image + table + 0x20 * i);
        std::memset(in, 0, 0x20);
        in->bank = s.lines[i].bank;
        in->instruction_id = s.lines[i].id;
        in->argument_size = s.lines[i].size;
        in->arguments_offset = static_cast<std::int64_t>(16 * i);
        std::memcpy(image + blob + 16 * i, s.lines[i].a, 8);
    }
    // The event record: n instructions, maybe its own arguments and a
    // replacement of the first argument byte of some instruction.
    auto* rec = reinterpret_cast<bb::SprjEmkEventRecord*>(heap_alloc(nullptr, 0x30, 8));
    std::memset(rec, 0, 0x30);
    rec->event_id = ev->core.event_id;
    rec->instruction_count = static_cast<std::uint32_t>(n);
    rec->instructions_offset = 0;
    rec->behavior_code = s.behavior;
    rec->argument_replacements_offset = -1;
    if (s.own_arguments) {
        ev->argument_size = 8;
        ev->arguments = static_cast<std::uint8_t*>(heap_alloc(nullptr, 8, 16));
        std::memcpy(ev->arguments, s.arguments, 8);
        rec->argument_replacement_count = 1;
        rec->argument_replacements_offset = 0;
        std::uint8_t* r = image + repl;
        std::memset(r, 0, 0x20);
        const std::uint64_t dst = 0;
        const std::uint32_t size = 1;
        std::memcpy(r, &s.replaced_line, 4);
        std::memcpy(r + 8, &dst, 8);
        std::memcpy(r + 0x10, &s.replaced_from, 8);
        std::memcpy(r + 0x18, &size, 4);
    }
    auto* rd = reinterpret_cast<bb::SprjEvdRuntimeData*>(heap_alloc(nullptr, 0x38, 8));
    std::memset(rd, 0, 0x38);
    rd->data = image;
    ev->runtime_data = rd;
    ev->event = rec;
    ev->instruction_index = 0;
    ev->instruction_delta = 0;
    ev->continue_update = 1;
    if (s.retired) ev->core.flags = 1;
    // The first instruction, as the constructor takes it.
    std::uint8_t more = 1;
    reinterpret_cast<AdvanceFn>(kAdvance)(&ev->runtime_data, &more);
    return ev;
}

// The image's entries checked, the fakes in place. After eboot_kit::load().
[[maybe_unused]] void event_world_setup() {
    for (const Entry& e : kEntries) {
        if (std::memcmp(at(e.bn), e.bytes, e.len) != 0) {
            std::printf("%s: 0x%llx does not hold the entry the decomp expects\n", kTest, static_cast<unsigned long long>(e.bn));
            std::exit(1);
        }
    }
    g_heap_vtable[0x58 / 8] = reinterpret_cast<void*>(&heap_alloc);
    g_heap_vtable[0x70 / 8] = reinterpret_cast<void*>(&heap_free);
    jump(0x247b720, reinterpret_cast<const void*>(&heap_of));
    jump(kBroadcast, reinterpret_cast<const void*>(&broadcast));
    jump(kEnqueueRestart, reinterpret_cast<const void*>(&enqueue_restart));
    jump(kDlPanic, reinterpret_cast<const void*>(&dl_panic));
    jump(kSetDrawEnable, reinterpret_cast<const void*>(&draw_stub));
    stub_banks(std::make_integer_sequence<int, static_cast<int>(std::size(kBanks))>{});
    reset_arena();
    set_globals();
}

}  // namespace
