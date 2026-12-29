// The CPU particles' random kicks between whole effect steps
// (decomp/sfx/step_gate.cpp, sfx_cpu_particles over sub_2cba4b0) against the
// game's own code (tests/decomp/eboot_kit.h): a CPU particle system with the
// game's binder, update (sub_2cbb9c0) and motions - the four classes that
// kick their particles every few updates (0x56dc180, 0x56dc2c0, 0x56dc220,
// 0x56dc270) and the two that never do -, only its emitter, its bounds and
// the FX RNG's place the test's.
//   - Frames at 60, 120, 144, 240 and jittered rates with the effects in
//     whole 1/30 or 1/60 s steps: after every whole step the system, its
//     motion, the count and the FX RNG to the bit as one update of the game's
//     a whole step leaves them, every particle's place and velocity within a
//     rounding of theirs (the game's update by a step of 0 takes a velocity
//     apart into its direction and length and puts it together again, which
//     moves its last bit); between whole steps the count as it was and no
//     draw from the RNG.
//   - The same under the smooth steps, the particles moving by each frame's
//     own time and nothing but kicks acting on their velocities: the count,
//     the RNG and the velocities.
//   - What is the game's stays the game's, every byte and every call: a frame
//     that is not held, the game's own still frame, a pre-roll's item on a
//     held frame, an item of another kind or generation, none, a binder
//     without a system, a system without one of its parts, a motion that
//     counts nothing.
//   - The two stand-ins a pre-roll is told by are the ones its code
//     (sub_2c500e0) makes, and the binder's table holds the function ours
//     takes the place of.
// And each of the source's mutants of it caught. Skips without the 1.09 eboot.
#define DECOMP_SFX_STEP_GATE_MUTANTS
int g_sfx_gate_mutant = 0;
#include "decomp/sfx/step_gate.cpp"

#include "eboot_kit.h"

#include "engine/sfx_schedule.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace {

eboot_kit::Rng g_rng(0x56dc180);
bool g_quiet = false;  // the mutant runs: only whether they differ

std::vector<std::vector<u8>> g_blocks;
u64 block(std::size_t n) {
    g_blocks.emplace_back(n + 64, 0);
    return (reinterpret_cast<u64>(g_blocks.back().data()) + 63) & ~63ull;
}
float uni(float lo, float hi) { return g_rng.uniform(lo, hi); }

// The FX RNG (0x2c6d580 gives its state) at a place of the test's, and a draw from it as the game's code makes one.
alignas(16) u8 g_fx[0x20];
GUEST_ABI u64 stub_fx_rng() { return reinterpret_cast<u64>(g_fx); }
u32 fx_draw() {
    const u64 s = reinterpret_cast<u64>(g_fx);
    const u32 a = load<u32>(s + 4), d = load<u32>(s + 0x10), t = a ^ (a << 11);
    store<u32>(s + 4, load<u32>(s + 8));
    store<u32>(s + 8, load<u32>(s + 0xc));
    store<u32>(s + 0xc, d);
    store<u32>(s + 0x10, d ^ (d >> 19) ^ t ^ (t >> 8));
    return load<u32>(s + 0x10);
}

// The scratch memory an update brackets its work with (a thread's own in the game).
alignas(64) u8 g_scratch[1 << 12];
GUEST_ABI u64 stub_mark() { return 0; }
GUEST_ABI u64 stub_scratch(u64, u64) { return reinterpret_cast<u64>(g_scratch); }
GUEST_ABI void stub_nothing() {}

// The emitter's create (vtable +0x18: (emitter, the system's +0x30, scratch, count) -> made): each new particle's place
// and velocity from the FX RNG, as the game's emitters draw theirs.
GUEST_ABI u32 stub_create(u64, u64 set, u64, u32 n) {
    const u32 live = load<u32>(set + 0xa0);
    for (u32 j = 0; j < n; ++j)
        for (u64 k = 0; k < 6; ++k)
            store<float>(load<u64>(set + 0xb0 + 8 * k) + 4 * (live + j),
                         (static_cast<float>(fx_draw() >> 8) / 16777216.0f - 0.499f) * (k < 3 ? 10.0f : 4.0f));
    return n;
}
GUEST_ABI void stub_swap(u64, u32, u32) {}
GUEST_ABI void stub_bounds(u64 out, u64, u64, u64, u32) { std::memset(reinterpret_cast<void*>(out), 0, 32); }
alignas(64) u8 g_emitter_vt[0x40], g_bounds_vt[0x40];

// What a binder does with the items that are no update: their calls.
struct Call {
    int what;
    u64 a, b, c, d;
    bool operator==(const Call& o) const { return what == o.what && a == o.a && b == o.b && c == o.c && d == o.d; }
};
std::vector<Call> g_calls;
bool g_made = false;  // what a call of kind 4 answers
// Each leaves the system with a motion made anew, its count at 0 at both places one can lie.
void motion_anew(u64 system) {
    if (const u64 m = load<u64>(system + 0x20)) store<u32>(m + 0x20, 0), store<u32>(m + 0x38, 0);
}
GUEST_ABI u8 stub_make(u64 system, u64 a, u64 b, u64 c, u64 d, const float* x) {
    g_calls.push_back({4, system, a ^ (b << 1), c ^ (d << 1), static_cast<u64>(load<u32>(reinterpret_cast<u64>(x)))});
    motion_anew(system);
    return g_made;
}
GUEST_ABI void stub_take(u64 system, u64 payload) {
    g_calls.push_back({2, system, payload, 0, 0});
    motion_anew(system);
}
GUEST_ABI void stub_other_generation(u64 system) {
    g_calls.push_back({5, system, 0, 0, 0});
    motion_anew(system);
}
GUEST_ABI void stub_other_kind(u64 binder, u64, u64 payload) {
    g_calls.push_back({6, binder, payload, 0, 0});
    motion_anew(load<u64>(binder + 0x10));
}
alignas(64) u8 g_binder_vt[0x80];

// The six motion classes: the four that kick, then the two that do not.
constexpr u64 kMotions[] = {0x56dc180, 0x56dc2c0, 0x56dc220, 0x56dc270, 0x56dc130, 0x56dc1d0};
constexpr u64 kBinderTable = 0x56e3090;

struct World {
    u64 binder = 0, draw = 0, item = 0, payload = 0, system = 0, motion = 0, definition = 0;
    u64 count = 0;  // the motion's count, 0: it keeps none
    u32 capacity = 0;
    std::vector<std::pair<u64, std::size_t>> watched;  // the particles' six arrays, their places and velocities, last
    std::size_t exact = 0;                             // the bytes before those
};

// A curve of the definition: a table of one value, or of two with the second from `at` on.
void curve(u64 place, float v) {
    const u64 t = block(0x10);
    store<s32>(t, 1);
    store<float>(t + 4, 0.0f);
    store<float>(t + 8, v);
    store<u32>(place, 0);
    store<u64>(place + 8, t);
}
void curve(u64 place, float v, float at, float w) {
    const u64 t = block(0x20);
    store<s32>(t, 2);
    store<float>(t + 4, 0.0f);
    store<float>(t + 8, at);
    store<float>(t + 0xc, v);
    store<float>(t + 0x10, w);
    store<u32>(place, 0);
    store<u64>(place + 8, t);
}

// A turn about the y axis and a place, as three rows.
void rows(u64 at, float turn, float x, float y, float z) {
    const float c = std::cos(turn), s = std::sin(turn);
    const float m[12] = {c, 0, s, x, 0, 1, 0, y, -s, 0, c, z};
    std::memcpy(reinterpret_cast<void*>(at), m, sizeof m);
}

// `calm`: nothing but the kicks acts on a particle, and none ends (the smooth cases compare velocities bit by bit).
World make_world(int kind, bool calm) {
    World w;
    w.capacity = static_cast<u32>(g_rng.range(4, 40));
    const u32 room = ((w.capacity + 3) & ~3u) * 4;  // the motions work in groups of four
    auto watched = [&](std::size_t n) {
        const u64 b = block(n);
        w.watched.push_back({b, n});
        return b;
    };
    w.system = watched(0x120);
    w.motion = watched(0x90);
    w.binder = watched(0x20);
    w.draw = watched(0x20);
    w.item = block(0x80);
    w.payload = w.item + 0x10;
    const u64 s = w.system;
    const u64 none = block(0x20), life = block(0x40), holder = block(0x60), owner = block(0x60), emitter = block(0x10), bounds = block(0x10);
    store<u64>(emitter, reinterpret_cast<u64>(g_emitter_vt));
    store<u64>(bounds, reinterpret_cast<u64>(g_bounds_vt));
    store<u64>(s + 8, none);  // three lists of buffers, none asked for
    store<u64>(s + 0x10, none);
    store<u64>(s + 0x18, emitter);
    store<u64>(s + 0x20, w.motion);
    store<u64>(s + 0x28, bounds);
    store<u64>(holder + 0x58, owner);
    store<u32>(owner + 4, g_rng.u32() & 0xffff);
    store<u64>(s + 0x30, holder);
    store<u64>(s + 0x38, life);
    store<u32>(s + 0x40, w.capacity);
    const float t = calm ? uni(0, 4) : uni(0, 20);
    store<float>(s + 0x48, t);
    store<float>(s + 0x4c, t);
    rows(s + 0xa0, uni(-3, 3), uni(-5, 5), uni(-5, 5), uni(-5, 5));
    store<u64>(s + 0xd8, watched(room));  // their births' times
    if (g_rng.chance(0.6)) store<u64>(s + 0x110, watched(room));
    if (g_rng.chance(0.3)) store<u64>(s + 0x118, watched(room));
    // a particle's life: L k1 + L k2 x its draw + c
    store<float>(life + 0x28, calm ? 1e6f : uni(0.1f, 1.5f));
    store<float>(life + 0x2c, uni(0.5f, 1.5f));
    store<float>(life + 0x30, uni(0.0f, 0.8f));
    store<float>(life + 0x34, uni(0.0f, 0.2f));
    store<u32>(life + 0x38, 1);
    // the motion
    const u64 def = w.definition = block(0xa0);
    curve(def + 0x28, calm ? 0.0f : uni(-1, 1));  // the share of gravity
    curve(def + 0x38, calm ? 0.0f : uni(-2, 2));  // accelerations along the velocity
    curve(def + 0x48, calm ? 0.0f : uni(-1, 1));
    store<float>(def + 0x5c, uni(0, 1));  // the wind's share (no wind here)
    if (calm) curve(def + 0x60, uni(0.1f, 3.0f));
    else curve(def + 0x60, uni(0, 3), uni(0, 25), uni(0, 3));  // the kick's strength over the system's time
    curve(def + 0x78, uni(0, 1));                              // the share of the emitter's move
    const u64 m = w.motion;
    store<u64>(m, reinterpret_cast<u64>(eboot_kit::at(kMotions[kind])));
    store<u64>(m + 8, def);
    if (g_rng.chance(0.7)) store<u64>(m + 0x18, watched(room));
    if (kind == 2 || kind == 3 || kind == 5)
        for (u64 k = 0; k < 3; ++k) store<u64>(m + 0x20 + 8 * k, watched(room));
    w.count = kind < 2 ? m + 0x20 : kind < 4 ? m + 0x38 : 0;
    for (const auto& [at, n] : w.watched) w.exact += n;
    for (u64 k = 0; k < 6; ++k) store<u64>(s + 0xe0 + 8 * k, watched(room));
    // the binder and what it is handed
    store<u64>(w.binder, reinterpret_cast<u64>(g_binder_vt));
    store<u64>(w.binder + 0x10, s);
    const u32 generation = g_rng.u32();
    store<u32>(w.binder + 0x18, generation);
    store<u32>(w.draw + 0x18, generation);
    store<u64>(w.draw, reinterpret_cast<u64>(g_binder_vt));  // no pre-roll's
    rows(w.payload, uni(-3, 3), uni(-5, 5), uni(-5, 5), uni(-5, 5));
    store<float>(w.payload + 0x3c, 1.0f);
    for (u64 k = 4; k < 0x14; k += 4) store<u32>(reinterpret_cast<u64>(g_fx) + k, g_rng.u32() | 1);
    return w;
}

std::vector<u8> snap(const World& w) {
    std::vector<u8> v;
    for (const auto& [at, n] : w.watched) v.insert(v.end(), reinterpret_cast<u8*>(at), reinterpret_cast<u8*>(at) + n);
    v.insert(v.end(), g_fx, g_fx + sizeof g_fx);
    return v;
}
void put(const World& w, const std::vector<u8>& v) {
    std::size_t i = 0;
    for (const auto& [at, n] : w.watched) {
        std::memcpy(reinterpret_cast<void*>(at), v.data() + i, n);
        i += n;
    }
    std::memcpy(g_fx, v.data() + i, sizeof g_fx);
}

void an_update(const World& w, float step, u32 births) {
    store<u32>(w.item, 0);
    store<float>(w.payload + 0x60, step);
    store<u32>(w.payload + 0x64, births);
}
void the_game(const World& w) { reinterpret_cast<CpuParticlesFn>(g_game_cpu_particles)(w.binder, w.draw, w.item); }

struct Seen {
    long cases = 0, frames = 0, steps = 0, kicks = 0, due = 0, every = 0, ended = 0;
    long kinds[4] = {0, 0, 0, 0};
    float off = 0;  // the furthest a place or velocity lay from the game's
};
constexpr float kNear = 2e-4f;  // of places within some 30 and velocities within some 20; a kick moves one by its strength, 0.1 to 3

int check_frames(int cases, u64 sfx, bool smooth, Seen& seen) {
    store<u32>(sfx + 0x8c, 0);
    int bad = 0;
    for (int c = 0; c < cases; ++c) {
        g_blocks.clear();
        const int kind = g_rng.range(0, 3);
        const World w = make_world(kind, smooth);
        const s32 period = g_rng.chance(0.88) ? g_rng.range(0, 7) : g_rng.chance(0.5) ? -g_rng.range(1, 5) : INT32_MIN;
        store<s32>(w.definition + 0x70, period);
        const int rate = smooth || g_rng.chance(0.6) ? 30 : 60;
        const float h = 1.0f / static_cast<float>(rate);
        // the system some way into its life: the game's updates, the first with no particle yet (it takes the place in)
        for (int k = g_rng.range(1, 9); k > 0; --k) {
            an_update(w, h, static_cast<u32>(g_rng.range(0, 8)));
            the_game(w);
        }
        std::vector<u8> at30 = snap(w), ours = at30;
        double carry = uni(0, h);
        const int rate_kind = g_rng.range(0, 4), frames = g_rng.range(6, 90);
        float turn = uni(-3, 3), x = uni(-5, 5), y = uni(-5, 5), z = uni(-5, 5);
        const char* why = nullptr;
        int at = -1;
        ++seen.cases;
        ++seen.kinds[kind];
        seen.every += period < 0;
        for (int f = 0; f < frames && !why; ++f) {
            const double dt = rate_kind == 0   ? 1.0 / 60
                              : rate_kind == 1 ? 1.0 / 120
                              : rate_kind == 2 ? 1.0 / 144
                              : rate_kind == 3 ? 1.0 / 240
                                               : static_cast<double>(uni(1.0f / 250, 1.0f / 40));
            const sfx_schedule::Frame fr = sfx_schedule::next(carry, dt, rate);
            const bool between = fr.whole == 0;
            decomp_sfx_gate_frame(between);
            decomp_sfx_step_frame(between);
            const u32 births = between || g_rng.chance(0.5) ? 0u : static_cast<u32>(g_rng.range(1, 4));
            if (!between && !smooth && g_rng.chance(0.7)) {  // the emitter moves on
                turn += uni(-0.3f, 0.3f), x += uni(-0.5f, 0.5f), y += uni(-0.5f, 0.5f), z += uni(-0.5f, 0.5f);
                rows(w.payload, turn, x, y, z);
            }
            // ours, every frame
            put(w, ours);
            const s32 before = load<s32>(w.count);
            const u32 live = load<u32>(w.system + 0xd0);
            seen.due += between && before > period;
            u8 fx[sizeof g_fx];
            std::memcpy(fx, g_fx, sizeof fx);
            an_update(w, smooth ? fr.frame : fr.seconds, births);
            sfx_cpu_particles(w.binder, w.draw, w.item);
            ours = snap(w);
            ++seen.frames;
            const u32 left = load<u32>(w.system + 0xd0);
            seen.ended += static_cast<long>(live) + births - left;
            if (between) {
                if (load<s32>(w.count) != before) why = "between whole steps: the count";
                else if (std::memcmp(fx, g_fx, sizeof fx) != 0) why = "between whole steps: the FX RNG, a kick";
            } else {
                // the game, one update a whole step
                const s32 count = load<s32>(w.count);
                std::memcpy(fx, g_fx, sizeof fx);
                std::vector<float> v[6];
                for (u64 k = 0; k < 6; ++k)
                    for (u32 i = 0; i < left; ++i) v[k].push_back(load<float>(load<u64>(w.system + 0xe0 + 8 * k) + 4 * i));
                put(w, at30);
                const s32 was = load<s32>(w.count);
                an_update(w, fr.seconds, births);
                the_game(w);
                at30 = snap(w);
                ++seen.steps;
                seen.kicks += load<s32>(w.count) != was + 1;
                if (load<s32>(w.count) != count) why = "after a whole step: the count";
                else if (std::memcmp(fx, g_fx, sizeof fx) != 0) why = "after a whole step: the FX RNG";
                else if (load<u32>(w.system + 0xd0) != left) why = "after a whole step: how many are alive";
                if (!why && !smooth && !std::equal(at30.begin(), at30.begin() + static_cast<std::ptrdiff_t>(w.exact), ours.begin()))
                    why = "after a whole step: a byte of the system";
                for (u64 k = smooth ? 3 : 0; k < 6 && !why; ++k)
                    for (u32 i = 0; i < left; ++i) {
                        const float off = std::fabs(load<float>(load<u64>(w.system + 0xe0 + 8 * k) + 4 * i) - v[k][i]);
                        if (!(off <= kNear)) why = k < 3 ? "after a whole step: a particle's place" : "after a whole step: a particle's velocity";
                        else seen.off = std::max(seen.off, off);
                    }
            }
            if (why) at = f;
        }
        if (why && ++bad <= 6 && !g_quiet)
            std::printf("kick case %d (class 0x%llx, period %d, 1/%d s steps, rate kind %d%s): %s differs at frame %d\n", c,
                        static_cast<unsigned long long>(kMotions[kind]), period, rate, rate_kind, smooth ? ", smooth" : "", why, at);
    }
    decomp_sfx_gate_frame(false);
    decomp_sfx_step_frame(false);
    return bad;
}

long g_seen_game[9] = {};
int check_the_games(int cases, u64 sfx) {
    static const char* const kWhat[] = {"a frame that is not held", "the game's own still frame", "a pre-roll's item", "an item of another kind",
                                        "another generation", "no item", "no system", "a system without a part", "a motion without kicks"};
    int bad = 0;
    for (int c = 0; c < cases; ++c) {
        g_blocks.clear();
        const int what = g_rng.range(0, 8);
        ++g_seen_game[what];
        World w = make_world(what == 8 ? g_rng.range(4, 5) : g_rng.range(0, 3), false);
        store<s32>(w.definition + 0x70, g_rng.chance(0.9) ? g_rng.range(0, 6) : -1);
        const float h = 1.0f / 30.0f;
        for (int k = g_rng.range(1, 12); k > 0; --k) {
            an_update(w, h, static_cast<u32>(g_rng.range(0, 8)));
            the_game(w);
        }
        decomp_sfx_gate_frame(what != 0);
        decomp_sfx_step_frame(what != 0 || g_rng.chance(0.5));
        store<u32>(sfx + 0x8c, what == 1 ? 1u : 0u);
        an_update(w, what == 0 || what == 2 ? h : 0.0f, what == 0 || what == 2 ? static_cast<u32>(g_rng.range(0, 4)) : 0u);
        if (what == 2) store<u64>(w.draw, reinterpret_cast<u64>(eboot_kit::at(kPrerollDraw)));
        if (what == 3) {
            store<u32>(w.item, static_cast<u32>(g_rng.range(1, 6)));
            for (u64 k = 0; k < 4; ++k) store<u64>(w.payload + 8 * k, g_rng.chance(0.9) ? g_rng.next() | 1 : 0);
            g_made = g_rng.chance(0.5);
        }
        if (what == 4) store<u32>(w.draw + 0x18, load<u32>(w.binder + 0x18) + 1);
        if (what == 5) w.item = 0;
        if (what == 6) store<u64>(w.binder + 0x10, 0);
        if (what == 7) store<u64>(w.system + 0x18 + 8 * static_cast<u64>(g_rng.range(0, 2)), 0);
        const std::vector<u8> before = snap(w);
        bool same = true;
        for (int k = g_rng.range(1, 6); k > 0 && same; --k) {  // a pre-roll's run of them; the rest as often
            const std::vector<u8> from = snap(w);
            g_calls.clear();
            the_game(w);
            const std::vector<u8> want = snap(w);
            const std::vector<Call> calls = g_calls;
            put(w, from);
            g_calls.clear();
            sfx_cpu_particles(w.binder, w.draw, w.item);
            same = snap(w) == want && g_calls == calls;
        }
        if (!same && ++bad <= 6 && !g_quiet) std::printf("the game's own, case %d (%s): ours differs\n", c, kWhat[what]);
    }
    decomp_sfx_gate_frame(false);
    decomp_sfx_step_frame(false);
    store<u32>(sfx + 0x8c, 0);
    return bad;
}

// The address a `lea reg, [rip + d]; add reg, 0x10` at `bn` makes, 0 when it is none.
u64 lea_plus_0x10(u64 bn) {
    const u8* p = eboot_kit::at(bn);
    if ((p[0] & 0xfb) != 0x48 || p[1] != 0x8d || (p[2] & 0xc7) != 0x05) return 0;
    s32 d;
    std::memcpy(&d, p + 3, 4);
    const bool rax = p[7] == 0x48 && p[8] == 0x83 && p[9] == 0xc0 && p[10] == 0x10;
    const bool r14 = p[7] == 0x49 && p[8] == 0x83 && p[9] == 0xc6 && p[10] == 0x10;
    return rax || r14 ? bn + 7 + static_cast<u64>(static_cast<std::int64_t>(d)) + 0x10 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    eboot_kit::load("decomp_sfx_particle_kicks");
    const int cases = argc > 1 ? std::atoi(argv[1]) : 20000;
    if (std::memcmp(eboot_kit::at(kCpuParticles), kCpuParticlesEntry, sizeof kCpuParticlesEntry) != 0) {
        std::printf("decomp_sfx_particle_kicks: the binder's entry is not where the gate expects it\n");
        return 1;
    }
    if (load<u64>(reinterpret_cast<u64>(eboot_kit::at(kBinderTable)) + 0x10) != reinterpret_cast<u64>(eboot_kit::at(kCpuParticles)) ||
        lea_plus_0x10(0x2c501c2) != kPrerollDraw || lea_plus_0x10(0x2c501b0) != kPrerollContext) {
        std::printf("decomp_sfx_particle_kicks: the binder's table or the pre-roll's two stand-ins are not the ones the gate names\n");
        return 1;
    }
    alignas(64) static u8 sfx_mem[0xa0];
    const u64 sfx = reinterpret_cast<u64>(sfx_mem);
    store<u64>(reinterpret_cast<u64>(eboot_kit::at(kSprjSfx)), sfx);
    store<float>(reinterpret_cast<u64>(eboot_kit::at(0x5ac8540)) + 4, -9.8f);  // the effects' gravity
    store<u64>(reinterpret_cast<u64>(g_emitter_vt) + 0x10, reinterpret_cast<u64>(&stub_swap));
    store<u64>(reinterpret_cast<u64>(g_emitter_vt) + 0x18, reinterpret_cast<u64>(&stub_create));
    store<u64>(reinterpret_cast<u64>(g_bounds_vt) + 0x10, reinterpret_cast<u64>(&stub_swap));
    store<u64>(reinterpret_cast<u64>(g_bounds_vt) + 0x18, reinterpret_cast<u64>(&stub_bounds));
    store<u64>(reinterpret_cast<u64>(g_binder_vt) + 0x38, reinterpret_cast<u64>(&stub_other_kind));
    eboot_kit::stub(0x2c6d580, reinterpret_cast<const void*>(&stub_fx_rng));
    eboot_kit::stub(0x247d5b0, reinterpret_cast<const void*>(&stub_mark));
    eboot_kit::stub(0x247d4b0, reinterpret_cast<const void*>(&stub_scratch));
    eboot_kit::stub(0x247d5f0, reinterpret_cast<const void*>(&stub_nothing));
    eboot_kit::stub(0x2cbb200, reinterpret_cast<const void*>(&stub_make));
    eboot_kit::stub(0x2cbc730, reinterpret_cast<const void*>(&stub_take));
    eboot_kit::stub(0x2cbc5f0, reinterpret_cast<const void*>(&stub_other_generation));
    g_game_cpu_particles = eboot_kit::at(kCpuParticles);

    Seen seen, seen_smooth;
    const int bad = check_frames(cases, sfx, false, seen);
    std::printf("decomp_sfx_particle_kicks: %d particle systems between whole steps (classes %ld, %ld, %ld, %ld; %ld frames, %ld whole steps, %ld "
                "kicks, one due on %ld of the frames between; %ld systems kicked on every update; %ld particles ended; places and velocities within "
                "%.2g), %d differ\n",
                cases, seen.kinds[0], seen.kinds[1], seen.kinds[2], seen.kinds[3], seen.frames, seen.steps, seen.kicks, seen.due, seen.every,
                seen.ended, static_cast<double>(seen.off), bad);
    const int sbad = check_frames(cases / 2, sfx, true, seen_smooth);
    std::printf("decomp_sfx_particle_kicks: %d under the smooth steps (%ld frames, %ld whole steps, %ld kicks, one due on %ld of the frames between; "
                "velocities within %.2g), %d differ\n",
                cases / 2, seen_smooth.frames, seen_smooth.steps, seen_smooth.kicks, seen_smooth.due, static_cast<double>(seen_smooth.off), sbad);
    const int gbad = check_the_games(cases, sfx);
    std::printf("decomp_sfx_particle_kicks: %d the game's own (not held %ld, its still frame %ld, a pre-roll's %ld, another kind %ld, another generation "
                "%ld, no item %ld, no system %ld, a part missing %ld, no kicks %ld), %d differ\n",
                cases, g_seen_game[0], g_seen_game[1], g_seen_game[2], g_seen_game[3], g_seen_game[4], g_seen_game[5], g_seen_game[6], g_seen_game[7],
                g_seen_game[8], gbad);
    if (bad || sbad || gbad) return 1;
    if (!seen.due || !seen_smooth.due || !seen.every || !seen.ended) {
        std::printf("decomp_sfx_particle_kicks: a case the test is for never came up\n");
        return 1;
    }

    // The source's mutants: 65 nothing held, 66 the count only put back, 68 two of the four classes forgotten, 69 the count
    // not put back; 67 a pre-roll's items held too, 70 an item of another kind or generation, 1 the still frame.
    int missed = 0;
    g_quiet = true;
    for (const int m : {65, 66, 68, 69, 67, 70, 1}) {
        g_sfx_gate_mutant = m;
        const bool frames = m == 65 || m == 66 || m == 68 || m == 69;
        const int caught = frames ? check_frames(2000, sfx, false, seen) : check_the_games(4000, sfx);
        const int caught_smooth = frames ? check_frames(2000, sfx, true, seen) : 1;
        if (!caught || !caught_smooth) {
            std::printf("decomp_sfx_particle_kicks: mutant %d not caught%s\n", m, caught ? " under the smooth steps" : "");
            ++missed;
        }
    }
    g_sfx_gate_mutant = 0;
    if (missed) return 1;
    std::printf("decomp_sfx_particle_kicks: ok, the 7 mutants caught\n");
    return 0;
}
