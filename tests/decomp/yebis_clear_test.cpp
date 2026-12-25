// YEBIS's ClearRenderTargetView and its compute clear (decomp/yebis/clear.cpp)
// beside the game's own (tests/decomp/eboot_kit.h). YEBIS's state queries
// and setters, the dispatch, the packet writers, the fast clear and the clear
// colour's writer are recorders (a buffer on the caller's stack recorded by
// what it holds; the command buffer's room from a scratch arena); Gnm's own
// texture, buffer and render-target methods run as the game's in both, as do
// the helpers on the decomp list that one of them calls. On generated
// textures (every type, mip and slice ranges on both sides of empty), render
// targets (with and without the fast-clear mask, slice ranges, fragment
// counts) and colours (1, NaN, values past 1 and past an int, negatives),
// ours must make the game's calls with the game's arguments in the game's
// order and leave the context and the arena as the game's leave them. Nine
// deliberate mistakes must be caught, and the entries hold the instructions
// written against. Skips without the 1.09 eboot.
//
// Two differences are ours on purpose. A view without the fast-clear mask is
// cleared by a clear token where the game's runs its compute pass: for those,
// ours must make none of the game's calls and leave everything as it was but
// for the token - {0xc00d1000, kGxClearMagic, 0, 0, the target's five words,
// the colour, the view's extent and generation} at the write pointer - the
// flag of a run of dispatches off in the command buffer, the texture's flush
// count and the compute mode, as the game's leaves them. A view that lost its
// place in the registry's table is put back, asked for once as a render-target
// view, and only then; one that cannot be told goes without. And where the refill
// refuses the token its room, where the target has no memory or format, and
// with the token turned off (g_by_token, a case in four), the game's calls as ever.
//
// The other: the compute clear's wait for the compute
// shaders is a barrier token where the game's embeds a label in the command
// buffer, has an end-of-shader event write it and waits for it. So for the
// compute clear, the compare leaves out the game's three calls (embed_data,
// end_of_shader, wait_reg_mem) and its zeroing of the label, and checks
// instead that ours wrote one barrier token - {0xc0001000, kGxBarrierMagic} at
// the command buffer's write pointer, the pointer moved on by two dwords, the
// refill asked for two dwords with the room left when there was none, nothing
// written when it refused - and made every other call of the game's, the
// cache action's included, in order.
#define DECOMP_YEBIS_CLEAR_MUTANTS
int g_clear_mutant = 0;
#include "decomp/yebis/clear.cpp"

#include "eboot_kit.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

eboot_kit::Rng g_rng(0xc1ea);

struct Call {
    int who;
    std::vector<u64> a;
    bool operator==(const Call&) const = default;
};
std::vector<Call> g_rec;

enum Who {
    kShadersId, kStateTexId, kStateBufId, kSetCsId, kSetBufsId, kSetTexsId, kDispatchId, kEmbedId, kEosId, kWaitId, kAcquireId,
    kAcquireRangeId, kFastClearId, kClearColorId
};

constexpr std::size_t kCtxBytes = 0x3600, kArenaBytes = 0x200;
// The command buffer's packets: its chunk, and from kRefillAt the chunk its
// refill gives.
constexpr std::size_t kPktBytes = 0x400, kRefillAt = 0x200;
alignas(64) u8 g_ctx[kCtxBytes], g_view[0x100], g_tex[0x100], g_rt[0x40], g_cb[0x40], g_shaders[0x40], g_colour[16], g_in[0x20];
alignas(64) u8 g_arena[kArenaBytes];
alignas(64) u8 g_pkt[kPktBytes];
u64 g_arena_used = 0;
u64 g_state_tex[4], g_buf_lo, g_buf_hi;

u64 A(const void* p) { return reinterpret_cast<u64>(p); }

// The command buffer's refill, as its owner's callback: asked for dwords with
// room left; gives a new chunk (kRefillAt) or refuses (g_refill_gives).
struct RefillCall {
    u64 cb, arg;
    u32 dwords, room;
    bool operator==(const RefillCall&) const = default;
};
std::vector<RefillCall> g_refills;
bool g_refill_gives = true;
GUEST_ABI u8 refill_stub(u64 cb, u32 dwords, u64 arg, u32 room) {
    g_refills.push_back({cb, arg, dwords, room});
    if (!g_refill_gives) return 0;
    store<u64>(cb + 0x0, A(g_pkt) + kRefillAt);
    store<u64>(cb + 0x8, A(g_pkt) + kPktBytes);
    store<u64>(cb + 0x10, A(g_pkt) + kRefillAt);
    return 1;
}
std::vector<u64> words(u64 at, int n) {
    std::vector<u64> v;
    for (int i = 0; i < n; ++i) v.push_back(load<u64>(at + 8ull * i));
    return v;
}

GUEST_ABI u64 rec_shaders(u64 state) {
    g_rec.push_back({kShadersId, {state}});
    return A(g_shaders);
}
GUEST_ABI u64 rec_state_tex(u64 out, u64 state, u64 stage, u64 slot) {
    g_rec.push_back({kStateTexId, {state, stage & 0xffffffffull, slot & 0xffffffffull}});
    std::memcpy(reinterpret_cast<void*>(static_cast<std::uintptr_t>(out)), g_state_tex, sizeof g_state_tex);
    return 0;
}
GUEST_ABI Pair rec_state_buf(u64 state, u64 stage, u64 slot) {
    g_rec.push_back({kStateBufId, {state, stage & 0xffffffffull, slot & 0xffffffffull}});
    return {g_buf_lo, g_buf_hi};
}
GUEST_ABI u64 rec_set_cs(u64 y, u64 shader) {
    g_rec.push_back({kSetCsId, {y, shader}});
    return 0;
}
GUEST_ABI u64 rec_set_bufs(u64 y, u64 stage, u64 slot, u64 count, u64 bufs) {
    Call c{kSetBufsId, {y, stage & 0xffffffffull, slot & 0xffffffffull, count & 0xffffffffull, bufs != 0}};
    if (bufs) for (u64 w : words(bufs, 2)) c.a.push_back(w);
    g_rec.push_back(c);
    return 0;
}
GUEST_ABI u64 rec_set_texs(u64 y, u64 stage, u64 slot, u64 count, u64 texs) {
    Call c{kSetTexsId, {y, stage & 0xffffffffull, slot & 0xffffffffull, count & 0xffffffffull, texs != 0}};
    if (texs) for (u64 w : words(texs, 4)) c.a.push_back(w);
    g_rec.push_back(c);
    return 0;
}
GUEST_ABI u64 rec_dispatch(u64 y, u64 x, u64 gy, u64 z) {
    g_rec.push_back({kDispatchId, {y, x & 0xffffffffull, gy & 0xffffffffull, z & 0xffffffffull}});
    return 0;
}
GUEST_ABI u64 rec_embed(u64 cb, u64 bytes, u64 align) {
    g_rec.push_back({kEmbedId, {cb, bytes & 0xffffffffull, align & 0xffffffffull}});
    const u64 at = A(g_arena) + g_arena_used;
    g_arena_used += 0x20;
    return at;
}
GUEST_ABI u64 rec_eos(u64 cb, u64 event, u64 label, u64 value) {
    g_rec.push_back({kEosId, {cb, event & 0xffffffffull, label, value & 0xffffffffull}});
    return 0;
}
GUEST_ABI u64 rec_wait(u64 cb, u64 address, u64 mask, u64 function, u64 reference) {
    g_rec.push_back({kWaitId, {cb, address, mask & 0xffffffffull, function & 0xffffffffull, reference & 0xffffffffull}});
    return 0;
}
GUEST_ABI u64 rec_acquire(u64 cb, u64 a, u64 b, u64 c) {
    g_rec.push_back({kAcquireId, {cb, a & 0xffffffffull, b & 0xffffffffull, c & 0xffffffffull}});
    return 0;
}
GUEST_ABI u64 rec_acquire_range(u64 cb, u64 base, u64 size, u64 action, u64 extended, u64 cache, u64 engine) {
    g_rec.push_back({kAcquireRangeId, {cb, base & 0xffffffffull, size & 0xffffffffull, action & 0xffffffffull, extended & 0xffffffffull,
                                       cache & 0xffffffffull, engine & 0xffffffffull}});
    return 0;
}
GUEST_ABI u64 rec_fast_clear(u64 y, u64 rt) {
    g_rec.push_back({kFastClearId, {y, rt}});
    return 0;
}
GUEST_ABI u64 rec_clear_color(u64 cb, u64 slot, u64 words_at) {
    g_rec.push_back({kClearColorId, {cb, slot & 0xffffffffull, load<u64>(words_at)}});
    return 0;
}

}  // namespace

// What the registry knows of the view (engine/gx_resources.h), generated: in
// its table, or, a newer view in the view's place, once it is put back.
u64 g_known_view = 0, g_known_gen = 0, g_again_gen = 0;
u32 g_known_extent = 0, g_again_extent = 0;
bool g_again_known = false;
struct Asked {
    u64 view;
    u32 what;
    bool operator==(const Asked&) const = default;
};
std::vector<Asked> g_again_asked;
bool gx_yebis_view(std::uint64_t view, std::uint32_t* id, std::uint32_t* extent, std::uint64_t* gen) {
    if (!view || view != g_known_view) return false;
    if (id) *id = 7;
    if (extent) *extent = g_known_extent;
    if (gen) *gen = g_known_gen;
    return true;
}
bool gx_yebis_bound_view(std::uint64_t view, std::uint32_t what, std::uint32_t* id, std::uint32_t* extent, std::uint64_t* gen) {
    g_again_asked.push_back({view, what});
    if (!g_again_known) return false;
    if (id) *id = 9;
    if (extent) *extent = g_again_extent;
    if (gen) *gen = g_again_gen;
    return true;
}

namespace {

int g_failed = 0;
bool g_quiet = false;
void fail(const char* what, int trial, const char* why) {
    if (++g_failed <= 40 && !g_quiet) std::printf("FAIL: %s, case %d: %s\n", what, trial, why);
}

float colour_value() {
    switch (g_rng.range(0, 7)) {
        case 0: return 1.0f;
        case 1: return std::numeric_limits<float>::quiet_NaN();
        case 2: return g_rng.uniform(1.0f, 2.0f);
        case 3: return 3.0e9f;
        case 4: return -g_rng.uniform(0.0f, 1.0f);
        case 5: return 0.0f;
        default: return g_rng.uniform(0.0f, 1.0f);
    }
}

// A Gnm texture: random but for its type and small mip and slice ranges.
void make_texture(u8* t) {
    for (int i = 0; i < 0x20; ++i) t[i] = static_cast<u8>(g_rng.u32());
    const u32 type = g_rng.chance(0.9) ? static_cast<u32>(g_rng.range(8, 13)) : static_cast<u32>(g_rng.range(0, 15));
    const u32 base = static_cast<u32>(g_rng.range(0, 3)), last = static_cast<u32>(g_rng.chance(0.85) ? g_rng.range(static_cast<int>(base), 4) : 0);
    u32 d3 = load<u32>(A(t) + 0xc);
    d3 = (d3 & 0x0ff00fffu) | base << 12 | last << 16 | type << 28;
    store<u32>(A(t) + 0xc, d3);
    store<u32>(A(t) + 0x10, (load<u32>(A(t) + 0x10) & ~0x1fffu) | static_cast<u32>(g_rng.range(0, 9)));
    const u32 bs = static_cast<u32>(g_rng.range(0, 3)), ls = static_cast<u32>(g_rng.chance(0.85) ? g_rng.range(static_cast<int>(bs), 4) : 0);
    store<u32>(A(t) + 0x14, (load<u32>(A(t) + 0x14) & 0xfc000000u) | bs | ls << 13);
}

void generate() {
    for (u8& b : g_ctx) b = static_cast<u8>(g_rng.u32());
    for (u8* p : {g_view, g_tex, g_rt, g_cb, g_shaders}) for (int i = 0; i < 0x40; ++i) p[i] = static_cast<u8>(g_rng.u32());
    for (int i = 0x40; i < 0x100; ++i) g_view[i] = static_cast<u8>(g_rng.u32());
    for (u8& b : g_arena) b = static_cast<u8>(g_rng.u32());
    for (u8& b : g_pkt) b = static_cast<u8>(g_rng.u32());
    const u64 ctx = A(g_ctx), y = ctx + kGnm;
    store<u64>(y + 0x8, A(g_cb));  // ctx + kCb
    // The command buffer: its chunk (now and then none), its end (now and then
    // too near for a token's two dwords, or at the write pointer), its write
    // pointer, its refill; the refill's argument and the flags as generated.
    {
        const u64 wp = A(g_pkt) + 8ull * static_cast<u64>(g_rng.range(0, 8));
        const u64 room = g_rng.chance(0.15) ? 4ull * static_cast<u64>(g_rng.range(0, 1)) : 8ull * static_cast<u64>(1 + g_rng.range(0, 20));
        store<u64>(A(g_cb) + 0x0, g_rng.chance(0.03) ? 0 : A(g_pkt));
        store<u64>(A(g_cb) + 0x8, wp + room);
        store<u64>(A(g_cb) + 0x10, wp);
        store<u64>(A(g_cb) + 0x18, reinterpret_cast<u64>(&refill_stub));
        g_refill_gives = !g_rng.chance(0.2);
    }
    store<u64>(y + 0x28, g_rng.next());  // the state, handed to the recorders only
    store<u64>(A(g_view) + 0xd8, A(g_view) + 0xf0);
    store<u64>(A(g_view) + 0xf0, A(g_rt));
    store<u64>(A(g_view) + 0x80, A(g_tex));
    // The render target: slices and fragments small, the fast-clear mask on or off.
    store<u32>(A(g_rt) + 0xc, (load<u32>(A(g_rt) + 0xc) & 0xff000000u) | static_cast<u32>(g_rng.range(0, 3)) | static_cast<u32>(g_rng.range(0, 4)) << 13);
    store<u32>(A(g_rt) + 0x1c, g_rng.chance(0.5) ? 0 : g_rng.u32() | 1);
    if (g_rng.chance(0.04)) store<u32>(A(g_rt), 0);                                              // no memory
    if (g_rng.chance(0.04)) store<u32>(A(g_rt) + 0x10, load<u32>(A(g_rt) + 0x10) & ~0x7cu);      // no format
    // The view's place in the registry (now and then a newer view's: put back, or not to be told), and whether views
    // clear by token. Now and then nobody is there to put a view back (the list not installed).
    g_known_view = g_rng.chance(0.3) ? 0 : A(g_view);
    g_known_extent = g_rng.u32();
    g_known_gen = g_rng.next();
    g_again_known = g_rng.chance(0.8);
    g_again_extent = g_rng.u32();
    g_again_gen = g_rng.next();
    g_view_put_back = g_rng.chance(0.05) ? nullptr : &view_put_back;
    g_by_token = !g_rng.chance(0.25);
    store<u16>(A(g_rt) + 0x18, static_cast<u16>(g_rng.range(0, 300)));
    store<u16>(A(g_rt) + 0x1a, static_cast<u16>(g_rng.range(0, 300)));
    for (int i = 0; i < 4; ++i) store<float>(A(g_colour) + 4ull * i, colour_value());
    make_texture(g_in);
    for (u64& w : g_state_tex) w = g_rng.chance(0.3) ? 0 : g_rng.next();
    g_buf_lo = g_rng.chance(0.3) ? 0 : g_rng.next();
    g_buf_hi = g_rng.next();
}

constexpr int kFns = 3;
const char* const kNames[kFns] = {"yebis_compute_clear", "yebis_clear_target_compute", "yebis_context_clear_render_target_view"};
const u64 kBn[kFns] = {0x15e8930, 0x15e8e90, 0x2e41320};

u64 snapshot(std::vector<u8>& out) {
    out.assign(g_ctx, g_ctx + kCtxBytes);
    out.insert(out.end(), g_arena, g_arena + kArenaBytes);
    out.insert(out.end(), g_cb, g_cb + 0x40);
    out.insert(out.end(), g_tex, g_tex + 0x40);
    out.insert(out.end(), g_pkt, g_pkt + kPktBytes);
    return out.size();
}
constexpr std::size_t kSnapCb = kCtxBytes + kArenaBytes, kSnapPkt = kSnapCb + 0x80;

// What the cases covered: clears that dispatched, that ended with the wait,
// that stopped early; views cleared fast, by token and by compute; compute
// clears that wrote their token.
long g_dispatched = 0, g_waited = 0, g_stopped = 0, g_fast = 0, g_slow = 0, g_by_token_n = 0, g_token_refused = 0, g_tokens = 0;
long g_put_back = 0, g_untold = 0;  // views put back for their token, and those that could not be told

// A token of `n` dwords (its NOP header with them) at the write pointer of the
// command buffer in `before`, as ours must leave it: into `mem`, with the
// buffer's pointers, the refill asked for `n` dwords with the room left when
// there was none. False: the refill refused, nothing written.
bool put_token(const std::vector<u8>& before, std::vector<u8>& mem, const u32* token, u32 n, std::vector<RefillCall>& refills) {
    u64 chunk, end, wp, arg;
    std::memcpy(&chunk, before.data() + kSnapCb, 8);
    std::memcpy(&end, before.data() + kSnapCb + 8, 8);
    std::memcpy(&wp, before.data() + kSnapCb + 0x10, 8);
    std::memcpy(&arg, before.data() + kSnapCb + 0x20, 8);
    bool written = true;
    if (!chunk || end < wp + 4ull * n) {
        refills.push_back({A(g_cb), arg, n, end > wp ? static_cast<u32>((end - wp) >> 2) : 0});
        written = g_refill_gives;
        if (written) chunk = A(g_pkt) + kRefillAt, end = A(g_pkt) + kPktBytes, wp = A(g_pkt) + kRefillAt;
    }
    if (written) {
        std::memcpy(mem.data() + kSnapPkt + (wp - A(g_pkt)), token, 4ull * n);
        wp += 4ull * n;
    }
    std::memcpy(mem.data() + kSnapCb, &chunk, 8);
    std::memcpy(mem.data() + kSnapCb + 8, &end, 8);
    std::memcpy(mem.data() + kSnapCb + 0x10, &wp, 8);
    return written;
}

long run(int cases) {
    long n = 0;
    for (int f = 0; f < kFns; ++f) {
        for (int t = 0; t < cases; ++t) {
            generate();
            const u64 ctx = A(g_ctx), y = ctx + kGnm;
            u64 a[3];
            if (f == 0) a[0] = y, a[1] = A(g_in), a[2] = A(g_colour);
            else if (f == 1) a[0] = y, a[1] = A(g_rt), a[2] = A(g_colour);
            else a[0] = ctx, a[1] = A(g_view), a[2] = A(g_colour);
            std::vector<u8> before, game, ours;
            snapshot(before);
            u8 in_saved[0x20];
            std::memcpy(in_saved, g_in, sizeof in_saved);
            using F3 = GUEST_ABI void (*)(u64, u64, u64);
            g_rec.clear();
            g_arena_used = 0;
            eboot_kit::fn<F3>(kBn[f])(a[0], a[1], a[2]);
            const std::vector<Call> calls = g_rec;
            snapshot(game);
            const bool fast_view = f == 2 && !calls.empty() && calls.front().who == kFastClearId;
            if (!g_quiet) {
                bool dispatched = false, waited = false, fast = false;
                for (const Call& c : calls) {
                    dispatched |= c.who == kDispatchId;
                    waited |= c.who == kEosId;
                    fast |= c.who == kFastClearId;
                }
                if (f == 0) {
                    g_dispatched += dispatched;
                    g_waited += waited;
                    g_stopped += !waited;
                } else if (f == 2) {
                    g_fast += fast;
                }
            }
            std::memcpy(g_ctx, before.data(), kCtxBytes);
            std::memcpy(g_arena, before.data() + kCtxBytes, kArenaBytes);
            std::memcpy(g_cb, before.data() + kCtxBytes + kArenaBytes, 0x40);
            std::memcpy(g_tex, before.data() + kCtxBytes + kArenaBytes + 0x40, 0x40);
            std::memcpy(g_pkt, before.data() + kSnapPkt, kPktBytes);
            std::memcpy(g_in, in_saved, sizeof in_saved);
            g_rec.clear();
            g_refills.clear();
            g_again_asked.clear();
            g_arena_used = 0;
            void* ours_fn = f == 0 ? reinterpret_cast<void*>(&yebis_compute_clear)
                                   : f == 1 ? reinterpret_cast<void*>(&yebis_clear_target_compute)
                                            : reinterpret_cast<void*>(&yebis_context_clear_render_target_view);
            reinterpret_cast<F3>(ours_fn)(a[0], a[1], a[2]);
            snapshot(ours);
            // The compute clear's wait, the deliberate difference: its label
            // calls left out of the game's, a barrier token expected of ours
            // instead (the header comment). The other two run the game's
            // compute clear in both.
            std::vector<Call> want;
            int barriers = 0, embeds = 0, label_embed = -1;
            for (std::size_t k = 0; k < calls.size(); ++k) {
                if (f == 0 && k + 2 < calls.size() && calls[k].who == kEmbedId && calls[k + 1].who == kEosId && calls[k + 2].who == kWaitId) {
                    ++barriers;
                    label_embed = embeds++;
                    k += 2;
                    continue;
                }
                if (calls[k].who == kEmbedId) ++embeds;
                want.push_back(calls[k]);
            }
            // The view's clear as a token: none of the game's calls, and the
            // memory as it was but for what the token's path writes. Refused
            // its room, the game's way after the refill was asked.
            std::vector<u8> expect = game;
            std::vector<RefillCall> refills;
            std::vector<Asked> asked;
            bool by_token = false;
            if (f == 2 && !fast_view && g_by_token && load<u32>(A(g_rt)) && load<u32>(A(g_rt) + 0x10) & 0x7c) {
                u32 token[15] = {0xc00d1000u, kGxClearMagic, 0, 0};
                std::memcpy(token + 4, g_rt, 20);
                std::memcpy(token + 9, g_colour, 16);
                if (g_known_view == A(g_view)) {
                    token[13] = g_known_extent, token[14] = static_cast<u32>(g_known_gen);
                } else if (g_view_put_back) {
                    asked.push_back({A(g_view), 2});
                    if (g_again_known) token[13] = g_again_extent, token[14] = static_cast<u32>(g_again_gen);
                    if (!g_quiet) ++(g_again_known ? g_put_back : g_untold);
                }
                std::vector<u8> mem = before;
                by_token = put_token(before, mem, token, 15, refills);
                if (by_token) {
                    want.clear();
                    u64 flags, flushes;
                    std::memcpy(&flags, mem.data() + kSnapCb + 0x28, 8);
                    flags &= ~2ull;
                    std::memcpy(mem.data() + kSnapCb + 0x28, &flags, 8);
                    std::memcpy(&flushes, mem.data() + kFlushes, 8);
                    std::memcpy(mem.data() + kSnapCb + 0x40 + 0x10, &flushes, 8);
                    std::memset(mem.data() + kComputeMode, 0, 4);
                    expect = mem;
                }
                if (!g_quiet) ++(by_token ? g_by_token_n : g_token_refused);
            }
            if (f == 2 && !fast_view && !by_token && !g_quiet) ++g_slow;
            if (g_again_asked != asked)
                fail(kNames[f], t, asked.empty() ? "a view put back that was known, or for no token" : "the view not put back as it must be");
            if (g_rec != want) fail(kNames[f], t, by_token ? "the calls (a clear by token makes none)" : "the calls");
            if (barriers) {
                // The game zeroed its label (its embed's room in the arena); ours has none.
                const std::size_t label = kCtxBytes + 0x20ull * static_cast<std::size_t>(label_embed);
                std::memcpy(expect.data() + label, before.data() + label, 8);
                const u32 token[2] = {0xc0001000u, kGxBarrierMagic};
                const bool written = put_token(before, expect, token, 2, refills);
                if (g_refills != refills) fail(kNames[f], t, written ? "the refill" : "the refill (refused)");
                if (written && !g_quiet) ++g_tokens;
            } else if (g_refills != refills) {
                fail(kNames[f], t, refills.empty() ? "a refill with no token to write" : "the clear token's refill");
            }
            if (ours != expect) fail(kNames[f], t, barriers || by_token ? "the memory (with the token)" : "the memory");
            ++n;
        }
    }
    return n;
}

bool caught(int mutant) {
    const int before = g_failed;
    g_clear_mutant = mutant;
    g_quiet = true;
    run(300);
    g_quiet = false;
    g_clear_mutant = 0;
    const bool found = g_failed > before;
    g_failed = before;
    return found;
}

}  // namespace

int main(int argc, char** argv) {
    eboot_kit::load("yebis_clear_test");
    const int cases = argc > 1 ? std::atoi(argv[1]) : 3000;
    eboot_kit::stub(kStateShaders, reinterpret_cast<const void*>(&rec_shaders));
    eboot_kit::stub(kStateTexture, reinterpret_cast<const void*>(&rec_state_tex));
    eboot_kit::stub(kStateBuffer, reinterpret_cast<const void*>(&rec_state_buf));
    eboot_kit::stub(kSetComputeShader, reinterpret_cast<const void*>(&rec_set_cs));
    eboot_kit::stub(kSetBuffers, reinterpret_cast<const void*>(&rec_set_bufs));
    eboot_kit::stub(kSetTextures, reinterpret_cast<const void*>(&rec_set_texs));
    eboot_kit::stub(kDispatch, reinterpret_cast<const void*>(&rec_dispatch));
    eboot_kit::stub(kEmbedData, reinterpret_cast<const void*>(&rec_embed));
    eboot_kit::stub(kEndOfShader, reinterpret_cast<const void*>(&rec_eos));
    eboot_kit::stub(kWaitRegMem, reinterpret_cast<const void*>(&rec_wait));
    eboot_kit::stub(kAcquireMem, reinterpret_cast<const void*>(&rec_acquire));
    eboot_kit::stub(kAcquireRange, reinterpret_cast<const void*>(&rec_acquire_range));
    eboot_kit::stub(kFastClear, reinterpret_cast<const void*>(&rec_fast_clear));
    eboot_kit::stub(kSetClearColor, reinterpret_cast<const void*>(&rec_clear_color));
    const u8* entries[kFns] = {kEntryComputeClear, kEntryClearTarget, kEntryClearView};
    const std::size_t sizes[kFns] = {sizeof kEntryComputeClear, sizeof kEntryClearTarget, sizeof kEntryClearView};
    for (int f = 0; f < kFns; ++f) {
        const u8* at = eboot_kit::file_at("yebis_clear_test", kBn[f]);
        if (!at || std::memcmp(at, entries[f], sizes[f]) != 0) fail(kNames[f], -1, "the entry's instructions");
    }
    const long total = run(cases);
    for (const int mutant : {1, 2, 3, 4, 5, 6, 7, 8, 9}) {
        if (!caught(mutant)) {
            ++g_failed;
            std::printf("FAIL: mutant %d not caught\n", mutant);
        }
    }
    if (cases >= 1000 && (g_put_back < 100 || g_untold < 20)) {
        ++g_failed;
        std::printf("FAIL: %ld views put back and %ld that could not be told: too few to say anything\n", g_put_back, g_untold);
    }
    if (g_failed) {
        std::printf("yebis_clear_test: %d failures (%ld cases)\n", g_failed, total);
        return 1;
    }
    std::printf("yebis_clear_test: ok - %ld cases (compute clears: %ld dispatched, %ld ended with the wait, %ld of them a barrier token "
                "written, %ld stopped early; views: %ld fast, %ld by a clear token, %ld by compute, %ld of them refused a token's room; %ld put back "
                "in the registry for their token, %ld not to be told), 9 mutants caught\n",
                total, g_dispatched, g_waited, g_tokens, g_stopped, g_fast, g_by_token_n, g_slow, g_token_refused, g_put_back, g_untold);
    return 0;
}
