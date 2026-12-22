// GX's block-pool releases (decomp/gx/block_release.cpp) beside the game's own
// (tests/decomp/eboot_kit.h): gx_block_pool_release_node_push 0x2aaa5a0,
// 0x2aaa620, 0x2aaa6a0 and 0x2aaa780, run in the loaded eboot on the same
// memory as ours - a pool's four lists, nodes, a command buffer over a chunk and
// the chunk its refill hands over - from generated states: the lists empty or
// holding nodes, the shared label or none, room to spare, exactly the packet's,
// a dword short, none, past 32 bits, a refill that gives a chunk or nothing.
// - Mode 0 (the game's label): everything as the game's leaves it - the
//   lists, every node's bytes, the command buffer object, both chunks' bytes,
//   the refill's calls and the return value.
// - Mode 1 (the host-completion token): the same lists and nodes; the token
//   {NOP of three dwords, "BBRL", the node} where the game's label went, the
//   write pointer past its four dwords, the room asked for four, nothing else
//   of the chunks touched, and the token's address returned (the node, or the
//   shared label, from 0x2aaa6a0 / 0x2aaa780, as the game's).
// - Mode 2 (compare): the token and then the game's very label after it, the
//   room asked for both at once.
// And the entries the decomp list places them at hold the instructions written
// against. And in every mode ours stores the node's state before it pushes the
// node: the moment it is on its list - where another thread's walk may take it -
// its state is already the release's (the game's pushes first). Then each
// mutant must be caught. Skips without the 1.09 eboot.
#include "decomp/gx/block_release.cpp"

#include "eboot_kit.h"

#include <cstdio>
#include <cstring>
#include <vector>

int g_release_mutant = 0;
void (*g_release_seam)(std::uint64_t pool, std::uint64_t list, std::uint64_t node) = nullptr;

namespace {

eboot_kit::Rng g_rng(0xb10c7);

// The memory one case runs on.
struct alignas(64) Memory {
    u8 pool[0x100];
    u8 nodes[8][0x30];
    u8 object[0x40];
    u8 chunk[1024];
    u8 next[1024];
    u64 cb_ref;
};
Memory g_mem, g_saved, g_game;

struct RefillCall {
    u64 cb;
    u32 dwords;
    u64 arg, room;
    bool operator==(const RefillCall&) const = default;
};
std::vector<RefillCall> g_calls;
bool g_refill_gives = true;
u64 g_refill_result = 0;

u64 cb() { return reinterpret_cast<u64>(g_mem.object); }
u64 pool() { return reinterpret_cast<u64>(g_mem.pool); }
u64 node(int k) { return reinterpret_cast<u64>(g_mem.nodes[k]); }

GUEST_ABI u64 stub_refill(u64 c, u32 dwords, u64 arg, u64 room) {
    g_calls.push_back({c, dwords, arg, room});
    if (!g_refill_gives) return g_refill_result;
    const u64 next = reinterpret_cast<u64>(g_mem.next);
    store<u64>(c + 0x8, next + sizeof g_mem.next);
    store<u64>(c + 0x10, next);
    return g_refill_result;
}

// The four, by Binary Ninja address, and how many arguments each takes.
struct Fn {
    u64 bn;
    bool shares;
    const char* name;
};
const Fn kFns[] = {{0x2aaa5a0, false, "gx_block_pool_release_node_push"},
                   {0x2aaa620, false, "sub_2aaa620"},
                   {0x2aaa6a0, true, "sub_2aaa6a0"},
                   {0x2aaa780, true, "sub_2aaa780"}};

u64 call(int f, bool game, u64 n, u64 shared) {
    const u64 ref = reinterpret_cast<u64>(&g_mem.cb_ref);
    if (game) {
        if (kFns[f].shares) return eboot_kit::fn<GUEST_ABI u64 (*)(u64, u64, u64, u64)>(kFns[f].bn)(pool(), ref, n, shared);
        return eboot_kit::fn<GUEST_ABI u64 (*)(u64, u64, u64)>(kFns[f].bn)(pool(), ref, n);
    }
    switch (f) {
        case 0: return gx_block_pool_release_node_push(pool(), ref, n);
        case 1: return gx_block_pool_release_node_push_top(pool(), ref, n);
        case 2: return gx_block_pool_release_node_or_share(pool(), ref, n, shared);
        default: return gx_block_pool_release_node_or_share_top(pool(), ref, n, shared);
    }
}

// One case's state: random bytes everywhere, the lists empty or holding a node,
// the write pointer with the room asked for.
void random_state(u32 need) {
    for (u8& b : g_mem.pool) b = static_cast<u8>(g_rng.u32());
    for (auto& n : g_mem.nodes)
        for (u8& b : n) b = static_cast<u8>(g_rng.u32());
    for (u8& b : g_mem.object) b = static_cast<u8>(g_rng.u32());
    for (u8& b : g_mem.chunk) b = static_cast<u8>(g_rng.u32());
    for (u8& b : g_mem.next) b = static_cast<u8>(g_rng.u32());
    for (u64 list : {0x98ull, 0xa0ull, 0xa8ull, 0xb0ull}) store<u64>(pool() + list, g_rng.chance(0.5) ? 0 : node(g_rng.range(4, 7)));
    g_mem.cb_ref = cb();
    const u64 off = static_cast<u64>(g_rng.range(0, static_cast<int>(sizeof g_mem.chunk) / 4 - 16)) * 4;
    const u64 wp = reinterpret_cast<u64>(g_mem.chunk) + off;
    u64 room;
    switch (g_rng.range(0, 6)) {
        case 0: room = 0; break;
        case 1: room = need - 1; break;
        case 2: room = need; break;
        case 3: room = static_cast<u64>(need) + 1; break;
        case 4: room = static_cast<u64>(g_rng.range(0, 64)); break;
        case 5: room = 0x100000000ull * static_cast<u64>(g_rng.range(1, 3)) + static_cast<u64>(g_rng.range(0, 3)); break;  // past 32 bits, short
        default: room = 0x100000000ull + 200; break;
    }
    store<u64>(cb() + 0x8, wp + room * 4);
    store<u64>(cb() + 0x10, wp);
    store<u64>(cb() + 0x18, reinterpret_cast<u64>(&stub_refill));
    store<u64>(cb() + 0x20, (static_cast<u64>(g_rng.u32()) << 32) | g_rng.u32());
    g_refill_gives = g_rng.chance(0.75);
    g_refill_result = g_refill_gives ? ((static_cast<u64>(g_rng.u32()) << 32) | (g_rng.u32() & ~0xffu) | 1u)
                                     : ((static_cast<u64>(g_rng.u32()) << 32) | (g_rng.u32() & ~0xffu));
}

int g_failed = 0;
bool g_quiet = false;
void fail(int f, int mode, int t, const char* what) {
    if (++g_failed <= 30 && !g_quiet) std::printf("FAIL: %s, mode %d, case %d: %s\n", kFns[f].name, mode, t, what);
}

// The bytes the game's run wrote over [lo, lo + n) of the chunk the label went
// into, against ours: equal outside [at, at + skip).
bool same_outside(const u8* ours, const u8* game, std::size_t n, std::size_t at, std::size_t skip) {
    for (std::size_t k = 0; k < n; ++k)
        if ((k < at || k >= at + skip) && ours[k] != game[k]) return false;
    return true;
}

// One case of function f in mode `mode`.
void run_case(int f, int mode, int t) {
    const bool shared_case = kFns[f].shares && g_rng.chance(0.4);
    const u64 n = node(g_rng.range(0, 3));
    const u64 shared = shared_case ? (reinterpret_cast<u64>(g_mem.nodes[7]) + 8 * g_rng.range(0, 5)) : 0;
    random_state(mode == 2 ? 10 : mode == 1 ? 4 : 6);
    g_saved = g_mem;

    // The game's, on this memory.
    g_calls.clear();
    const u64 game_ret = call(f, true, n, shared);
    g_game = g_mem;
    const std::vector<RefillCall> game_calls = g_calls;

    // Ours, on the same memory - and the node's state the moment it is on its
    // list, where another thread's walk may read it: the release's, never what
    // its holder had there (random here).
    g_mem = g_saved;
    g_calls.clear();
    decomp_gx::g_release_mode = static_cast<u8>(mode);
    static u64 s_seen_state, s_seen_node;
    static int s_seen;
    s_seen = 0;
    g_release_seam = [](std::uint64_t, std::uint64_t, std::uint64_t at) {
        s_seen_state = load<u64>(at);
        s_seen_node = at;
        ++s_seen;
    };
    const u64 ours_ret = call(f, false, n, shared);
    g_release_seam = nullptr;
    decomp_gx::g_release_mode = 0;
    if (s_seen != 1 || s_seen_node != n || s_seen_state != (shared ? (shared | 1) : load<u64>(n)))
        fail(f, mode, t, "the node on its list before its state was the release's");

    // The lists and the nodes: as the game's, whatever the mode.
    if (std::memcmp(g_mem.pool, g_game.pool, sizeof g_mem.pool) != 0) fail(f, mode, t, "the pool's lists");
    if (std::memcmp(g_mem.nodes, g_game.nodes, sizeof g_mem.nodes) != 0) fail(f, mode, t, "the nodes");
    if (mode == 0 || shared_case) {
        // The game's label, or no packet at all: everything the same.
        if (ours_ret != game_ret) fail(f, mode, t, "the return value");
        if (std::memcmp(g_mem.object, g_game.object, sizeof g_mem.object) != 0) fail(f, mode, t, "the command buffer object");
        if (std::memcmp(g_mem.chunk, g_game.chunk, sizeof g_mem.chunk) != 0) fail(f, mode, t, "the chunk's bytes");
        if (std::memcmp(g_mem.next, g_game.next, sizeof g_mem.next) != 0) fail(f, mode, t, "the refill's chunk's bytes");
        if (g_calls != game_calls) fail(f, mode, t, "the refill's calls");
        return;
    }
    // The token (and in mode 2 the label after it): the room asked as the game's writers ask, for the packet's dwords.
    const u32 need = mode == 2 ? 10 : 4;
    const u64 saved_end = *reinterpret_cast<const u64*>(g_saved.object + 0x8);
    const u64 saved_wp = *reinterpret_cast<const u64*>(g_saved.object + 0x10);
    const u64 room = (saved_end - saved_wp) >> 2;
    const bool short_of_room = static_cast<u32>(room) < need;
    if (short_of_room) {
        if (g_calls.size() != 1 || g_calls[0].dwords != need || g_calls[0].cb != cb() || g_calls[0].room != room ||
            g_calls[0].arg != *reinterpret_cast<const u64*>(g_saved.object + 0x20))
            fail(f, mode, t, "the refill not asked as the game's writers ask");
    } else if (!g_calls.empty()) {
        fail(f, mode, t, "the refill asked with room enough");
    }
    if (short_of_room && !g_refill_gives) {
        // Nothing written; the refill's result returned (0x2aaa5a0 / 0x2aaa620), the node otherwise.
        if (std::memcmp(g_mem.chunk, g_saved.chunk, sizeof g_mem.chunk) != 0 || std::memcmp(g_mem.next, g_saved.next, sizeof g_mem.next) != 0)
            fail(f, mode, t, "bytes written with no room");
        if (ours_ret != (kFns[f].shares ? n : g_refill_result)) fail(f, mode, t, "the return value with no room");
        return;
    }
    const u64 wp = short_of_room ? reinterpret_cast<u64>(g_mem.next) : saved_wp;
    const u8* const base = short_of_room ? g_mem.next : g_mem.chunk;
    const u8* const before = short_of_room ? g_saved.next : g_saved.chunk;
    const std::size_t at = static_cast<std::size_t>(wp - reinterpret_cast<u64>(base));
    const u32 want_token[4] = {0xc0021000u, kGxReleaseMagic, static_cast<u32>(n), static_cast<u32>(n >> 32)};
    if (std::memcmp(base + at, want_token, 16) != 0) fail(f, mode, t, "the token's dwords");
    const std::size_t written = mode == 2 ? 40 : 16;
    if (!same_outside(base, before, short_of_room ? sizeof g_mem.next : sizeof g_mem.chunk, at, written))
        fail(f, mode, t, "bytes of the chunk past the packets");
    if (load<u64>(cb() + 0x10) != wp + written) fail(f, mode, t, "the write pointer");
    if (mode == 1) {
        if (ours_ret != (kFns[f].shares ? n : wp)) fail(f, mode, t, "the return value (the token's address)");
        return;
    }
    // Mode 2: the game's very label right after the token - as the game's run wrote it wherever its own six dwords went.
    const bool game_short = static_cast<u32>(room) < 6;
    if (game_short && !g_refill_gives) return;  // the game's wrote none to compare with
    const u8* const game_base = game_short ? g_game.next : g_game.chunk;
    const u64 game_wp = game_short ? reinterpret_cast<u64>(g_mem.next) : saved_wp;
    const std::size_t game_at = static_cast<std::size_t>(game_wp - (game_short ? reinterpret_cast<u64>(g_mem.next) : reinterpret_cast<u64>(g_mem.chunk)));
    if (std::memcmp(base + at + 16, game_base + game_at, 24) != 0) fail(f, mode, t, "the label after the token");
    if (ours_ret != (kFns[f].shares ? n : wp + 16)) fail(f, mode, t, "the return value (the label's address)");
    if (!kFns[f].shares && game_ret != game_wp) fail(f, mode, t, "the game's return value (its label's address)");
}

int check_all(int cases) {
    const int before = g_failed;
    for (int f = 0; f < 4; ++f)
        for (int mode = 0; mode < 3; ++mode)
            for (int t = 0; t < cases; ++t) run_case(f, mode, t);
    return g_failed - before;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    eboot_kit::load("gx_block_release_test");
    const int cases = argc > 1 ? std::atoi(argv[1]) : 4000;

    // The decomp list places each at its entry only when these bytes are there.
    for (int f = 0; f < 4; ++f) {
        const u8* at = eboot_kit::file_at("gx_block_release_test", kFns[f].bn);
        const u8* want = kFns[f].shares ? kEntryShare : kEntryPush;
        const std::size_t len = kFns[f].shares ? sizeof kEntryShare : sizeof kEntryPush;
        if (!at || std::memcmp(at, want, len) != 0) fail(f, -1, -1, "the entry's instructions");
    }
    if (check_all(cases)) {
        std::printf("gx_block_release: FAILED\n");
        return 1;
    }
    static const char* const kMistake[] = {"",
                                           "a node pushed without the list's head in its link",
                                           "the token's node, its high dword off by a bit",
                                           "the label written in mode 1 or 2",
                                           "the released state 4 at once",
                                           "the release with no shared label returning 0",
                                           "the push before the state's store, the game's order"};
    int missed = 0;
    for (int m = 1; m <= 6; ++m) {
        g_release_mutant = m;
        g_quiet = true;
        const int bad = check_all(cases / 10 + 50);
        g_quiet = false;
        g_release_mutant = 0;
        g_failed -= bad;
        if (bad) {
            std::printf("  mistake %d (%s) caught: %d checks failed\n", m, kMistake[m], bad);
        } else {
            std::printf("FAIL: mistake %d (%s) not caught\n", m, kMistake[m]);
            ++missed;
        }
    }
    std::printf("gx_block_release: %d cases a function and mode, four functions, three modes; %d mistakes not caught: %s\n", cases, missed,
                missed ? "FAILED" : "ok");
    return missed ? 1 : 0;
}
