// A move's distance at any frame rate (docs/decomp.md): sub_d92bb0, the
// generate of Havok Behavior's hkbBlendingTransitionEffect, which fades a
// character from one move into the next (every character's behaviour uses it,
// most through the game's CustomTransitionEffect, whose length comes from the
// animation).
//
// Its update (0xd93a10) adds the frame's step to the time the transition has
// run (+0x124) and takes it from what is left (+0x120); its generate blends
// the two moves' outputs - the pose, the motion each makes this frame, and
// the place that motion takes the character to - with one weight, the curve
// (0xdc0ab0) at the share of the transition that has run at the frame's END.
// For the pose that is what the frame shows. But the motion is the whole
// frame's, so a transition adds up its motion with each frame weighted by its
// end: at 30 the four frames of a 4/30 s fade take 0.16, 0.5, 0.84 and 1 of
// the new move's motion, and the shorter the frames, the less of it. A step
// back covers 2.281 units at 30, 2.244 at 60, 2.225 at 120 and 2.215 at 240;
// every step, roll and attack that fades in is off like that, in either
// direction.
//
// Ours lets the game's generate do its work, then blends the motion and the
// place again with the weight a frame at 30 would have. The place is what
// moves the character: every clip adds its motion to the place it is given
// (sub_db3a10), and the last output's place goes to the character's physics
// (sub_2238850). The transition's time is cut into 30 fps frames from its
// start, and the motion is weighted by the curve at the end of the 30 fps
// frame it lies in - by both, each by its share, where the frame lies across
// a border. The pose stays the game's. Frames that fill 30 fps frames evenly
// give the game's own distance at 30 whatever the rate; others miss it by
// what the motion changes within the frame across a border. A character that
// runs slower than the frame (a hit stop, a plugin's own time for it) has its
// 30 fps frames shorter by as much, as at 30.
//
// A transition that takes one move's place as it is (its flags) has no weight
// there, and one that lines the two moves up by a bone makes its place in its
// own way: both stay the game's.
//
// A leaf: entered straight from the game's code, ours runs the game's
// generate through the trampoline and touches only what it left there. On the
// list at every rate - with the Native frame clock setting off, at a converted
// one only (engine/frame_clock.h); at a frame of 1/30 or longer, and at the
// game's own 30, the game's motion stays. BBHOST_MOVE_BLEND_STEP=0 leaves it
// off. BBHOST_DECOMP_COMPARE=1 also blends every motion with the game's weight
// and compares it with the game's.
#include "decomp/decomp.h"
#include "decomp/guest.h"
#include "engine/frame_clock.h"

#include "log.h"

#include <emmintrin.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>

using namespace decomp;

#ifdef DECOMP_CHR_MOVE_BLEND_MUTANTS
extern int g_move_blend_mutant;
#define MUTANT(n) (g_move_blend_mutant == (n))
#else
#define MUTANT(n) false
#endif

namespace {

constexpr u64 kGenerate = 0xd92bb0, kGenerateEnd = 0xd92be8;  // to its jump into generateInternal (0xdcb3b0)
constexpr u64 kBodyHash = 0x2ffcf693dd991dd0ull;              // FNV-1a of those bytes
constexpr u64 kBlendCurve = 0xdc0ab0;                         // (kind, share) -> weight, both 0..1
// The transition's fields.
constexpr u64 kFrom = 0x90, kTo = 0x98, kFlags = 0xa8, kCurve = 0xab, kBone = 0xac, kLeft = 0x120, kRun = 0x124;
// Its flags: the place of the new move alone, of the old one alone, the old one's turn.
constexpr u8 kPlaceOfTo = 1, kPlaceOfFrom = 4, kTurnOfFrom = 8;
// The context's character: its own output, and the step its behaviour was updated by.
constexpr u64 kCharacterOutput = 0x30, kCharacterStep = 0xd8;
// An output's tracks: how many, and each track's data offset and flags - the place's (0), the motion's (1), the pose's (2).
constexpr u64 kTracks = 4, kPlaceAt = 0x14, kMotionAt = 0x34, kMotionFlags = 0x40, kPoseFlags = 0x60;
constexpr u8 kNoData = 0x10;

using Generate = GUEST_ABI void (*)(u64 self, u64 context, u64 children, u64 out, float ahead);
using BlendCurve = GUEST_ABI float (*)(s32 kind, float share);

void* g_game_generate = nullptr;
bool g_comparing = false;
// Transitions' frames blended again, those of them across a 30 fps frame's border, those whose place stays the game's
// (its flags, or a bone); and a compare run's.
std::atomic<u64> g_blended{0}, g_across{0}, g_place_kept{0}, g_compared{0}, g_differ{0};

// A place, a turn (a quaternion) and a scale, as the game keeps them.
struct Motion {
    __m128 place, turn, scale;
};

Motion load_motion(u64 at) {
    const auto* p = reinterpret_cast<const float*>(static_cast<std::uintptr_t>(at));
    return {_mm_loadu_ps(p), _mm_loadu_ps(p + 4), _mm_loadu_ps(p + 8)};
}

void store_motion(u64 at, const Motion& m) {
    auto* p = reinterpret_cast<float*>(static_cast<std::uintptr_t>(at));
    _mm_storeu_ps(p, m.place);
    _mm_storeu_ps(p + 4, m.turn);
    _mm_storeu_ps(p + 8, m.scale);
}

// The dot product in every lane, added up as the game's dpps does: (x + y) + (z + w).
__m128 dot4(__m128 a, __m128 b) {
    const __m128 p = _mm_mul_ps(a, b);
    const __m128 s = _mm_add_ps(p, _mm_shuffle_ps(p, p, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_add_ps(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(1, 0, 3, 2)));
}
__m128 dot3(__m128 a, __m128 b) {
    const __m128 p = _mm_and_ps(_mm_mul_ps(a, b), _mm_castsi128_ps(_mm_set_epi32(0, -1, -1, -1)));
    const __m128 s = _mm_add_ps(p, _mm_shuffle_ps(p, p, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_add_ps(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(1, 0, 3, 2)));
}
__m128 pick(__m128 mask, __m128 a, __m128 b) { return _mm_or_ps(_mm_and_ps(mask, a), _mm_andnot_ps(mask, b)); }

// The game's blend of two motions (sub_d6ad10, its track 1), operation for operation.
Motion blend(const Motion& from, const Motion& to, float weight) {
    const __m128 w = _mm_set1_ps(weight), rest = _mm_set1_ps(1.0f - weight), zero = _mm_setzero_ps();
    Motion m;
    m.place = _mm_add_ps(_mm_mul_ps(rest, from.place), _mm_mul_ps(w, to.place));
    m.scale = _mm_add_ps(_mm_add_ps(_mm_mul_ps(rest, from.scale), zero), _mm_mul_ps(w, to.scale));
    const __m128 turn = _mm_add_ps(zero, _mm_mul_ps(rest, from.turn));
    // The turn the short way round.
    const __m128 away = _mm_cmplt_ps(dot4(turn, to.turn), zero);
    const __m128 sign = _mm_and_ps(away, _mm_castsi128_ps(_mm_set1_epi32(static_cast<int>(0x80000000u))));
    m.turn = _mm_add_ps(turn, _mm_mul_ps(w, _mm_xor_ps(to.turn, MUTANT(1) ? zero : sign)));
    // Made a unit one again; nothing to turn by, or no scale, are the neutral ones.
    const __m128 tiny = _mm_set1_ps(1.1920928955078125e-07f);
    const __m128 d = dot4(m.turn, m.turn), r = _mm_rsqrt_ps(d);
    const __m128 unit = _mm_mul_ps(_mm_mul_ps(r, _mm_set1_ps(0.5f)), _mm_sub_ps(_mm_set1_ps(3.0f), _mm_mul_ps(d, _mm_mul_ps(r, r))));
    m.turn = pick(_mm_cmplt_ps(d, tiny), _mm_set_ps(1.0f, 0.0f, 0.0f, 0.0f), MUTANT(2) ? m.turn : _mm_mul_ps(m.turn, unit));
    m.scale = pick(_mm_cmplt_ps(dot3(m.scale, m.scale), tiny), _mm_set1_ps(1.0f), m.scale);
    return m;
}

float least(float a, float b) { return a < b ? a : b; }

// The curve where the transition has run `run` of `whole` (generateInternal's own share).
float weight_at(s32 kind, float run, float whole) {
    return game_function<BlendCurve>(kBlendCurve)(kind, least(1.0f, least(run, whole) / whole));
}

// The weight 30 fps frames give the motion of the frame that ends at `run` and lasts `step`, itself `frames30` of a
// 30 fps frame: the curve at the end of the one it lies in, by share where it lies across a border.
float motion_weight(s32 kind, float run, float whole, float step, float frames30, bool& across) {
    const float frame = step / frames30, begin = run > step ? run - step : 0.0f;
    const float border = static_cast<float>(static_cast<s32>(begin / frame) + (MUTANT(3) ? 0 : 1)) * frame;
    const float first = weight_at(kind, border, whole);
    across = run > border;
    if (!across) return first;
    const float share = MUTANT(4) ? 1.0f : (run - border) / (run - begin);
    return first + (weight_at(kind, border + frame, whole) - first) * share;
}

// The same to the bit, but that one no-number is as good as another: which of two an addition hands on is the compiler's choice.
bool same_bits(const Motion& a, const Motion& b) {
    const auto same = [](__m128 x, __m128 y) {
        const __m128 bits = _mm_castsi128_ps(_mm_cmpeq_epi32(_mm_castps_si128(x), _mm_castps_si128(y)));
        return _mm_movemask_ps(_mm_or_ps(bits, _mm_and_ps(_mm_cmpunord_ps(x, x), _mm_cmpunord_ps(y, y)))) == 0xf;
    };
    return same(a.place, b.place) && same(a.turn, b.turn) && same(a.scale, b.scale);
}

// Where a track's data lies in an output.
u64 data_at(u64 header, u64 track_at) { return header + static_cast<u64>(static_cast<s64>(load<s32>(header + track_at))); }

// One of the two tracks blended again: the old move's and the new one's, the turn the old one's where the flags say so.
void weigh_track(u64 header, u64 from, u64 to, u64 track_at, float game_weight, float weight, bool turn_of_from) {
    const u64 at = data_at(header, track_at);
    const Motion a = load_motion(data_at(from, track_at)), b = load_motion(data_at(to, track_at));
    if (g_comparing) {
        Motion game = blend(a, b, game_weight);
        if (turn_of_from) game.turn = a.turn;
        g_compared.fetch_add(1, std::memory_order_relaxed);
        if (!same_bits(game, load_motion(at))) g_differ.fetch_add(1, std::memory_order_relaxed);
    }
    Motion m = MUTANT(5) ? blend(b, a, weight) : blend(a, b, weight);
    if (turn_of_from && !MUTANT(6)) m.turn = a.turn;
    store_motion(at, m);
}

// The place and the motion the game's generate just left in `out`, weighted by 30 fps frames.
void weigh_motion(u64 self, u64 context, u64 children, u64 out) {
    const u64 character = load<u64>(context);
    const u64 pose = load<u64>(load<u64>(character + kCharacterOutput));
    if (load<s32>(pose + kTracks) < 3 || (load<u8>(pose + kPoseFlags) & kNoData)) return;  // the game's generate did nothing
    if (load<u64>(self + kFrom) == load<u64>(self + kTo)) return;                         // one move: copied, not blended
    const float step = load<float>(character + kCharacterStep), frames30 = frame_clock::frames30();
    const float run = load<float>(self + kRun), whole = run + load<float>(self + kLeft);
    // At 30 and below, and where no time passed, the game's own.
    if (!(step > 0.0f) || !(frames30 > 0.0f && frames30 < 1.0f) || !(run > 0.0f) || !(whole > 0.0f)) return;
    const u64 header = load<u64>(out), to = load<u64>(load<u64>(children)), from = load<u64>(load<u64>(children + 8));
    if (to == header || from == header) return;
    const s32 kind = load<s8>(self + kCurve);
    bool across = false;
    const float game_weight = g_comparing ? weight_at(kind, run, whole) : 0.0f;
    const float weight = motion_weight(kind, run, whole, step, frames30, across);
    const u8 flags = load<u8>(self + kFlags);
    if ((flags & (kPlaceOfTo | kPlaceOfFrom)) || load<s16>(self + kBone) >= 0) g_place_kept.fetch_add(1, std::memory_order_relaxed);
    else weigh_track(header, from, to, kPlaceAt, game_weight, weight, (flags & kTurnOfFrom) != 0);
    if (load<s32>(header + kTracks) >= 2 && !(load<u8>(header + kMotionFlags) & kNoData))
        weigh_track(header, from, to, kMotionAt, game_weight, weight, false);
    g_blended.fetch_add(1, std::memory_order_relaxed);
    if (across) g_across.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

DECOMP_LEAF void move_blend_generate(u64 self, u64 context, u64 children, u64 out, float ahead) {
    reinterpret_cast<Generate>(g_game_generate)(self, context, children, out, ahead);
    // Asked for a time ahead of the update's, the transition is not at the frame's end: the game's.
    if (ahead == 0.0f) weigh_motion(self, context, children, out);
}

namespace {

u64 fnv1a(u64 h, u8 b) { return (h ^ b) * 0x100000001b3ull; }

void report() {
    if (decomp_placed("sub_d92bb0") == 0) return;
    host_log("decomp: the moves' fades: the motion of %llu frames weighted by 30 fps frames, %llu of them across a border; the place the game's in %llu",
             static_cast<ull>(g_blended.load()), static_cast<ull>(g_across.load()), static_cast<ull>(g_place_kept.load()));
    if (g_comparing) {
        host_log("decomp: the moves' fades: %llu motions compared with the game's at the game's weight, %llu differ",
                 static_cast<ull>(g_compared.load()), static_cast<ull>(g_differ.load()));
    }
}

// mov r9, rcx; mov r8, rdx.
constexpr u8 kEntry[] = {0x49, 0x89, 0xc9, 0x49, 0x89, 0xd0};

}  // namespace

// The body check, for decomp_add and the test: the generate ours runs around
// is the one it was written against.
bool move_blend_body_ok(const std::uint8_t* entry) {
    u64 h = 0xcbf29ce484222325ull;
    for (u64 a = kGenerate; a < kGenerateEnd; ++a) h = fnv1a(h, entry[a - kGenerate]);
    return h == kBodyHash;
}

void decomp_chr_move_blend_add() {
    // At every rate, with the clock's setting off where it is published (a
    // converted rate) - and not with BBHOST_MOVE_BLEND_STEP=0.
    const char* e = std::getenv("BBHOST_MOVE_BLEND_STEP");
    if ((!frame_clock::on() && !frame_clock::publishing()) || (e && e[0] == '0')) return;
    const char* c = std::getenv("BBHOST_DECOMP_COMPARE");
    g_comparing = c && c[0] == '1';
    DecompFunction fn{"sub_d92bb0", "chr", kGenerate, kEntry, sizeof(kEntry), reinterpret_cast<void*>(&move_blend_generate),
                      DecompKind::Leaf, &g_game_generate};
    fn.report = &report;
    fn.body_ok = &move_blend_body_ok;
    decomp_add(fn);
}
