// A move's distance at any frame rate (decomp/chr/move_blend.cpp) beside the
// game's own fade from one move into the next - the update (0xd93a10) and the
// generate (0xd92bb0, with generateInternal and the tracks' blend) of Havok
// Behavior's blending transition effect, run in the loaded eboot on
// transitions, outputs and a character in test memory.
//   - One frame: on generated transitions - any curve, any share run, any of
//     the transition's flags, turns the short way and the long way round,
//     scales, zeros, denormals, infinities and NaNs - ours' blend of the place
//     and of the motion at the game's weight is the game's to the bit; and
//     where ours has no say (at 30, no time passed, a time ahead asked for,
//     one move only, no pose in the character) every byte is the game's.
//     Nothing but the place and the motion ever is ours: not the place where
//     the flags take it from one move or a bone lines the moves up, not the
//     motion where the output has none.
//   - Played: fades of 1/30 to 1/3 s and any length between, of moves whose
//     speed changes each 1/30 s, from start to end at 30 by the game's own
//     and at other rates by ours. At 60, 90, 120, 240 and 960 the way and the
//     turn made - the motion's and the place's - are those at 30; at 100, 144,
//     165 and under a 45-240 jitter,
//     whose frames lie across the 1/30 borders, within a small share of what
//     the game's own misses there. A character at half its time as well.
// Each of the source's mutants caught; the function's bytes the ones ours
// runs around; and the list takes it where the frame clock is published,
// unless BBHOST_MOVE_BLEND_STEP=0. Skips without the 1.09 eboot.
#define DECOMP_CHR_MOVE_BLEND_MUTANTS
int g_move_blend_mutant = 0;
#include "decomp/chr/move_blend.cpp"

#include "eboot_kit.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// What the source's add function put on the list (the kit's weak decomp_add
// stands aside for this one).
int g_added = 0;
const char* g_added_name = nullptr;
void decomp_add(const DecompFunction& fn) {
    ++g_added;
    g_added_name = fn.name;
}

namespace {

eboot_kit::Rng g_rng(0xd92bb0);

using Update = GUEST_ABI void (*)(u64 self, u64 context, float step);
Update g_update = nullptr;
Generate g_game = nullptr;

// An output: the pointer to its header, the header's tracks, and their data.
constexpr u64 kPlaceData = 0x100, kMotionData = 0x140;
struct alignas(16) Output {
    u64 header;
    u64 pad;
    u8 bytes[0x200];
    void make(int tracks) {
        std::memset(this, 0, sizeof *this);
        header = reinterpret_cast<u64>(bytes);
        put<s32>(0, sizeof bytes);
        put<s32>(kTracks, tracks);
        for (int t = 0; t < tracks; ++t) put<s16>(0x10 + 0x20 * t + 2, t < 2 ? 1 : 0);
        put<s32>(0x14, static_cast<s32>(kPlaceData));
        put<s32>(kMotionAt, static_cast<s32>(kMotionData));
        put<s32>(0x54, 0x180);
    }
    template <class T>
    void put(u64 at, T v) {
        std::memcpy(bytes + at, &v, sizeof v);
    }
    float* data(u64 at) { return reinterpret_cast<float*>(bytes + at); }
};

struct Memory {
    alignas(16) u8 effect[0x140];
    alignas(16) u8 sync[0xb0];
    alignas(16) u8 character[0x100];
    alignas(16) u8 setup[0x40];
    u64 context[4];
    u64 children[2];
    Output from, to, out, own;
};
Memory g_mem;
u8 g_heap[1 << 16];
u64 g_stream[8], g_heap_state[8];

u64 at(void* p) { return reinterpret_cast<u64>(p); }
template <class T>
void put(void* base, u64 offset, T v) {
    std::memcpy(static_cast<u8*>(base) + offset, &v, sizeof v);
}
template <class T>
T get(const void* base, u64 offset) {
    T v;
    std::memcpy(&v, static_cast<const u8*>(base) + offset, sizeof v);
    return v;
}

// The game's thread variables the blend reads: the profiler's stream, full,
// and the thread's stack-like heap.
void make_thread() {
    g_heap_state[2] = sizeof g_heap;  // the largest piece
    g_heap_state[3] = at(g_heap);
    g_heap_state[4] = at(g_heap + sizeof g_heap);
    u8* tcb = static_cast<u8*>(eboot_kit::tcb());
    put<u64>(tcb - 0x740, 0, at(g_stream));
    put<u64>(tcb - 0x748, 0, at(g_heap_state));
}

void make(s32 kind, float whole) {
    std::memset(&g_mem, 0, sizeof g_mem);
    g_mem.from.make(2);
    g_mem.to.make(2);
    g_mem.out.make(2);
    g_mem.own.make(3);
    g_mem.children[0] = at(&g_mem.to);
    g_mem.children[1] = at(&g_mem.from);
    g_mem.context[0] = at(g_mem.character);
    put<u64>(g_mem.character, kCharacterOutput, at(&g_mem.own));
    put<u64>(g_mem.character, 0x78, at(g_mem.setup));
    put<u64>(g_mem.effect, 0x78, at(g_mem.sync));
    put<u64>(g_mem.effect, kFrom, 0x1000);
    put<u64>(g_mem.effect, kTo, 0x2000);
    put<s8>(g_mem.effect, kCurve, static_cast<s8>(kind));
    put<s16>(g_mem.effect, 0xac, -1);  // no bone of its own to blend about
    put<float>(g_mem.effect, kLeft, whole);
}

int g_failed = 0;
bool g_quiet = false;
void fail(int c, const char* what) {
    if (++g_failed <= 40 && !g_quiet) std::printf("FAIL: case %d: %s\n", c, what);
}

void any_motion(float* m, bool specials) {
    g_rng.specials = specials;
    for (int i = 0; i < 4; ++i) m[i] = g_rng.value(-2.0f, 2.0f);
    float q[4], n = 0;
    for (float& v : q) v = g_rng.uniform(-1.0f, 1.0f), n += v * v;
    for (int i = 0; i < 4; ++i) m[4 + i] = specials && g_rng.chance(0.1) ? g_rng.value(-1.0f, 1.0f) : q[i] / std::sqrt(n);
    for (int i = 0; i < 4; ++i) m[8 + i] = g_rng.chance(0.7) ? 1.0f : g_rng.value(-1.5f, 1.5f);
    g_rng.specials = false;
}

void generate(bool ours, float ahead = 0.0f) {
    (ours ? &move_blend_generate : g_game)(at(g_mem.effect), at(g_mem.context), at(g_mem.children), at(&g_mem.out), ahead);
}

// One frame of a generated transition.
long frames(int cases) {
    long n = 0;
    static const float kSteps[] = {1.0f / 45, 1.0f / 60, 1.0f / 90, 1.0f / 120, 1.0f / 144, 1.0f / 165, 1.0f / 240, 1.0f / 960};
    for (int c = 0; c < cases; ++c, ++n) {
        const float whole = g_rng.uniform(0.01f, 0.6f);
        make(g_rng.range(-1, 4), whole);
        for (Output* o : {&g_mem.from, &g_mem.to})
            for (u64 d : {kPlaceData, kMotionData}) any_motion(o->data(d), true);
        any_motion(g_mem.out.data(kPlaceData), false);
        any_motion(g_mem.out.data(kMotionData), false);
        const float run = g_rng.uniform(0.0f, 1.2f) * whole, step = kSteps[g_rng.range(0, 7)];
        put<float>(g_mem.effect, kRun, run);
        put<float>(g_mem.effect, kLeft, whole - run);
        put<float>(g_mem.character, kCharacterStep, step);
        frame_clock::publish(step);
        static const u8 kSomeFlags[] = {0, 0, 0, 2, kPlaceOfTo, kPlaceOfFrom, kTurnOfFrom, kTurnOfFrom | 2, kPlaceOfTo | kTurnOfFrom, 0xf};
        const u8 flags = kSomeFlags[g_rng.range(0, 9)];
        put<u8>(g_mem.effect, kFlags, flags);
        // What leaves the place and the motion to the game: all but the last two, which leave the motion only.
        const int alone = g_rng.range(0, 11);
        float ahead = 0.0f;
        switch (alone) {
        case 0: frame_clock::publish(frame_clock::kThirtieth); break;
        case 1: put<float>(g_mem.character, kCharacterStep, 0.0f); break;
        case 2: ahead = 0.01f; break;
        case 3: put<u64>(g_mem.effect, kTo, 0x1000); break;
        case 4: g_mem.own.put<u8>(kPoseFlags, kNoData); break;
        case 5: g_mem.own.put<s32>(kTracks, 2); break;
        case 6: g_mem.out.put<u8>(kMotionFlags, kNoData); break;
        case 7: g_mem.out.put<s32>(kTracks, 1); break;
        default: break;
        }
        const bool place = alone > 5 && !(flags & (kPlaceOfTo | kPlaceOfFrom)), motion = alone > 7;
        const Memory before = g_mem;
        generate(false, ahead);
        const Memory game = g_mem;
        g_mem = before;
        const u64 differ = g_differ.load(), compared = g_compared.load();
        generate(true, ahead);
        if (g_differ.load() != differ) fail(c, "the blend at the game's weight is not the game's");
        if (run > 0.0f && g_compared.load() - compared != (place ? 1u : 0u) + (motion ? 1u : 0u)) fail(c, "ours had a say where the game's stays, or none where it should");
        // All but what ours has a say in the game's.
        Memory rest = g_mem;
        if (place) std::memcpy(rest.out.data(kPlaceData), const_cast<Memory&>(game).out.data(kPlaceData), 0x30);
        if (motion) std::memcpy(rest.out.data(kMotionData), const_cast<Memory&>(game).out.data(kMotionData), 0x30);
        if (std::memcmp(&rest, &game, sizeof rest) != 0) fail(c, "the game's to every byte was asked");
    }
    frame_clock::publish(frame_clock::kThirtieth);
    return n;
}

// A move's own motion: its speed and its turning, new each 1/30 s.
struct Clip {
    std::vector<float> speed[3], turning;
    void make(int pieces) {
        for (std::vector<float>* v : {&speed[0], &speed[1], &speed[2], &turning}) {
            v->clear();
            float x = g_rng.uniform(-6.0f, 6.0f);
            for (int i = 0; i < pieces; ++i) v->push_back(x), x += g_rng.uniform(-2.0f, 2.0f);
        }
    }
    static float over(const std::vector<float>& v, double a, double b) {
        double sum = 0;
        for (std::size_t i = 0; i < v.size(); ++i) {
            const double lo = std::max(a, static_cast<double>(i) / 30), hi = std::min(b, static_cast<double>(i + 1) / 30);
            if (hi > lo) sum += (hi - lo) * v[i];
        }
        return static_cast<float>(sum);
    }
    void motion(double a, double b, float* m) const {
        for (int i = 0; i < 3; ++i) m[i] = over(speed[i], a, b);
        m[3] = 0;
        const float angle = over(turning, a, b) * 0.3f;
        m[4] = m[6] = 0;
        m[5] = std::sin(angle / 2);
        m[7] = std::cos(angle / 2);
        for (int i = 8; i < 12; ++i) m[i] = 1;
    }
};

// The way gone by an output's motions, and by its places: a character is given its place as the origin.
struct Way {
    double sum[2][4] = {};
    void add(int track, const float* m) {
        for (int i = 0; i < 3; ++i) sum[track][i] += m[i];
        sum[track][3] += 2 * std::atan2(m[5], m[7]);
    }
    double off(const Way& o) const {
        double d = 0;
        for (int t = 0; t < 2; ++t)
            for (int i = 0; i < 4; ++i) d = std::max(d, std::fabs(sum[t][i] - o.sum[t][i]));
        return d;
    }
};

// A fade: of which moves, how long, by which curve and flags, at which pace of time.
struct Fade {
    Clip from, to;
    s32 kind;
    u8 flags;
    float whole, pace;
};

// The fade played from its start for `time`, by frames of `rate` (0: any between 45 and 240).
Way play(const Fade& f, double time, int rate, bool ours) {
    make(f.kind, f.whole);
    put<u8>(g_mem.effect, kFlags, f.flags);
    Way w;
    double t = 0;
    while (t < time - 1e-7) {
        const float dt = rate == 30 ? frame_clock::kThirtieth : rate ? 1.0f / static_cast<float>(rate) : 1.0f / g_rng.uniform(45.0f, 240.0f);
        const float step = dt * f.pace;
        const double end = std::min(time, t + step);
        frame_clock::publish(dt);
        put<float>(g_mem.character, kCharacterStep, step);
        for (const u64 d : {kMotionData, kPlaceData}) {
            f.from.motion(t, end, g_mem.from.data(d));
            f.to.motion(t, end, g_mem.to.data(d));
        }
        g_update(at(g_mem.effect), at(g_mem.context), step);
        generate(ours);
        w.add(0, g_mem.out.data(kPlaceData));
        w.add(1, g_mem.out.data(kMotionData));
        t = end;
    }
    return w;
}

// Whole transitions against the game's own at 30: at rates whose frames fill 1/30 s, and at others beside what the
// game's own misses. Fills in the largest and the summed misses.
struct Misses {
    double even = 0, uneven = 0, uneven_sum = 0, game_even = 0, game_sum = 0;
    long n = 0;
};
Misses played(int cases) {
    Misses r;
    for (int c = 0; c < cases; ++c) {
        static const u8 kSomeFlags[] = {0, 0, 0, 0, kPlaceOfTo, kPlaceOfFrom, kTurnOfFrom, kPlaceOfTo | kTurnOfFrom};
        const int thirds = g_rng.range(1, 10);
        Fade f;
        f.whole = g_rng.chance(0.7) ? static_cast<float>(thirds) / 30 : g_rng.uniform(0.02f, 0.33f);
        f.pace = g_rng.chance(0.2) ? 0.5f : 1.0f;
        f.from.make(16);
        f.to.make(16);
        f.kind = g_rng.chance(0.6) ? 0 : g_rng.range(1, 3);
        f.flags = kSomeFlags[g_rng.range(0, 7)];
        const double time = (std::ceil(f.whole / f.pace * 30 - 1e-3) + 2) / 30 * f.pace;
        const Way want = play(f, time, 30, false);
        for (const int rate : {60, 90, 120, 240, 960}) {
            r.even = std::max(r.even, play(f, time, rate, true).off(want));
            r.game_even = std::max(r.game_even, play(f, time, rate, false).off(want));
        }
        for (const int rate : {100, 144, 165, 0}) {
            const double off = play(f, time, rate, true).off(want);
            r.uneven = std::max(r.uneven, off);
            r.uneven_sum += off;
            r.game_sum += play(f, time, rate, false).off(want);
        }
        ++r.n;
    }
    frame_clock::publish(frame_clock::kThirtieth);
    return r;
}

constexpr double kEvenMiss = 2e-3, kUnevenShare = 0.1;
bool good(const Misses& m) { return m.even < kEvenMiss && m.uneven_sum < kUnevenShare * m.game_sum; }

bool caught(int mutant) {
    const int before = g_failed;
    g_move_blend_mutant = mutant;
    g_quiet = true;
    frames(3000);
    const Misses m = played(60);
    g_quiet = false;
    g_move_blend_mutant = 0;
    const bool found = g_failed > before || !good(m);
    g_failed = before;
    return found;
}

}  // namespace

int main(int argc, char** argv) {
    const int cases = argc > 1 ? std::atoi(argv[1]) : 100000;
    eboot_kit::load("chr_move_blend_test");
    if (!move_blend_body_ok(eboot_kit::at(kGenerate))) fail(-1, "the function's bytes are not those ours runs around");
    make_thread();
    g_game = eboot_kit::fn<Generate>(kGenerate);
    g_update = eboot_kit::fn<Update>(0xd93a10);
    // On the list where the clock is published, unless its own switch is 0.
    for (int clock = 0; clock < 2; ++clock) {
        for (int pub = 0; pub < 2; ++pub) {
            for (int sw = 0; sw < 3; ++sw) {
                frame_clock::set_on(clock != 0);
                frame_clock::set_publishing(pub != 0);
                if (sw == 0) unsetenv("BBHOST_MOVE_BLEND_STEP");
                else setenv("BBHOST_MOVE_BLEND_STEP", sw == 1 ? "0" : "1", 1);
                g_added = 0;
                decomp_chr_move_blend_add();
                const bool want = (clock || pub) && sw != 1;
                if (g_added != (want ? 1 : 0) || (want && std::strcmp(g_added_name, "sub_d92bb0") != 0))
                    fail(-1, "placed where it should not be, or not where it should");
            }
        }
    }
    frame_clock::set_on(false);
    frame_clock::set_publishing(false);
    unsetenv("BBHOST_MOVE_BLEND_STEP");
    g_game_generate = reinterpret_cast<void*>(g_game);
    g_comparing = true;

    const long single = frames(cases);
    if (!g_compared.load() || !g_across.load() || !g_place_kept.load()) fail(-1, "a kind of frame never ran");
    const Misses m = played(cases / 200);
    std::printf("chr_move_blend_test: %ld fades played: the largest miss of 30's way %.6f at 60, 90, 120, 240 and 960 (the game's own %.4f); "
                "at 100, 144, 165 and a jitter %.5f, in all %.1f%% of the game's own\n",
                m.n, m.even, m.game_even, m.uneven, 100 * m.uneven_sum / m.game_sum);
    if (!good(m)) fail(-1, "a fade's way is not that at 30");
    for (const int mutant : {1, 2, 3, 4, 5, 6}) {
        if (!caught(mutant)) {
            ++g_failed;
            std::printf("FAIL: mutant %d not caught\n", mutant);
        }
    }
    if (g_failed) {
        std::printf("chr_move_blend_test: %d failures\n", g_failed);
        return 1;
    }
    std::printf("chr_move_blend_test: ok - %ld frames, %llu places and motions the game's to the bit at the game's weight, 6 mutants caught\n", single,
                static_cast<ull>(g_compared.load()));
    return 0;
}
