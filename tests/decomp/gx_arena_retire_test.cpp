// GX's command-arena chunk retirement (decomp/gx/arena_retire.cpp) beside the
// game's own gx_command_arena_retire_chunk 0x2ad3c80 (tests/decomp/eboot_kit.h),
// run in the loaded eboot on the same memory as ours: an arena allocator (its
// chunk size in qwords at +0x8), a retired chunk with its marker, a command
// buffer over a chunk and the chunk its refill hands over - from generated
// states: chunk sizes, the room to spare, exactly the packet's, a dword short,
// none, past 32 bits, a refill that gives a chunk or nothing.
// - Mode 0 (the game's label): everything as the game's leaves it - the marker,
//   the command buffer object, both chunks' bytes, the refill's calls and the
//   return value.
// - Mode 1 (the host-completion token): the same marker (2); the token {NOP of
//   three dwords, "BBAR", the marker} where the game's label went, the write
//   pointer past its four dwords, the room asked for four, nothing else of the
//   chunks touched, and the token's address returned (the refill's result when
//   it gave nothing).
// - Mode 2 (compare): the token, then the game's very label after it, the room
//   asked for both at once.
// And the entry the decomp list places it at holds the instructions written
// against. Then each mutant must be caught. Skips without the 1.09 eboot.
#include "decomp/gx/arena_retire.cpp"

#include "eboot_kit.h"

#include <cstdio>
#include <cstring>
#include <vector>

int g_retire_mutant = 0;

namespace {

eboot_kit::Rng g_rng(0xa7e4a);

struct alignas(64) Memory {
    u8 arena[0x40];
    u8 retired[512 * 8];  // the chunk retired: up to 512 qwords
    u8 object[0x40];
    u8 chunk[1024];
    u8 next[1024];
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
u64 arena() { return reinterpret_cast<u64>(g_mem.arena); }
u64 retired() { return reinterpret_cast<u64>(g_mem.retired); }

GUEST_ABI u64 stub_refill(u64 c, u32 dwords, u64 arg, u64 room) {
    g_calls.push_back({c, dwords, arg, room});
    if (!g_refill_gives) return g_refill_result;
    const u64 next = reinterpret_cast<u64>(g_mem.next);
    store<u64>(c + 0x8, next + sizeof g_mem.next);
    store<u64>(c + 0x10, next);
    return g_refill_result;
}

void random_state(u32 need) {
    for (u8& b : g_mem.arena) b = static_cast<u8>(g_rng.u32());
    for (u8& b : g_mem.retired) b = static_cast<u8>(g_rng.u32());
    for (u8& b : g_mem.object) b = static_cast<u8>(g_rng.u32());
    for (u8& b : g_mem.chunk) b = static_cast<u8>(g_rng.u32());
    for (u8& b : g_mem.next) b = static_cast<u8>(g_rng.u32());
    store<u64>(arena() + 8, static_cast<u64>(g_rng.range(2, 512)));  // the chunk's size in qwords
    const u64 off = static_cast<u64>(g_rng.range(0, static_cast<int>(sizeof g_mem.chunk) / 4 - 16)) * 4;
    const u64 wp = reinterpret_cast<u64>(g_mem.chunk) + off;
    u64 room;
    switch (g_rng.range(0, 6)) {
        case 0: room = 0; break;
        case 1: room = need - 1; break;
        case 2: room = need; break;
        case 3: room = static_cast<u64>(need) + 1; break;
        case 4: room = static_cast<u64>(g_rng.range(0, 64)); break;
        case 5: room = 0x100000000ull * static_cast<u64>(g_rng.range(1, 3)) + static_cast<u64>(g_rng.range(0, 3)); break;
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
void fail(int mode, int t, const char* what) {
    if (++g_failed <= 30 && !g_quiet) std::printf("FAIL: mode %d, case %d: %s\n", mode, t, what);
}

bool same_outside(const u8* ours, const u8* before, std::size_t n, std::size_t at, std::size_t skip) {
    for (std::size_t k = 0; k < n; ++k)
        if ((k < at || k >= at + skip) && ours[k] != before[k]) return false;
    return true;
}

using Retire = GUEST_ABI u64 (*)(u64, u64, u64);

void run_case(int mode, int t) {
    random_state(mode == 2 ? 10 : mode == 1 ? 4 : 6);
    g_saved = g_mem;
    g_calls.clear();
    const u64 game_ret = eboot_kit::fn<Retire>(0x2ad3c80)(arena(), cb(), retired());
    g_game = g_mem;
    const std::vector<RefillCall> game_calls = g_calls;

    g_mem = g_saved;
    g_calls.clear();
    decomp_gx::g_retire_mode = static_cast<u8>(mode);
    const u64 ours_ret = gx_command_arena_retire_chunk(arena(), cb(), retired());
    decomp_gx::g_retire_mode = 0;

    if (std::memcmp(g_mem.arena, g_game.arena, sizeof g_mem.arena) != 0) fail(mode, t, "the allocator");
    if (std::memcmp(g_mem.retired, g_game.retired, sizeof g_mem.retired) != 0) fail(mode, t, "the retired chunk (its marker)");
    if (mode == 0) {
        if (ours_ret != game_ret) fail(mode, t, "the return value");
        if (std::memcmp(g_mem.object, g_game.object, sizeof g_mem.object) != 0) fail(mode, t, "the command buffer object");
        if (std::memcmp(g_mem.chunk, g_game.chunk, sizeof g_mem.chunk) != 0) fail(mode, t, "the chunk's bytes");
        if (std::memcmp(g_mem.next, g_game.next, sizeof g_mem.next) != 0) fail(mode, t, "the refill's chunk's bytes");
        if (g_calls != game_calls) fail(mode, t, "the refill's calls");
        return;
    }
    const u32 need = mode == 2 ? 10 : 4;
    const u64 saved_end = *reinterpret_cast<const u64*>(g_saved.object + 0x8);
    const u64 saved_wp = *reinterpret_cast<const u64*>(g_saved.object + 0x10);
    const u64 room = (saved_end - saved_wp) >> 2;
    const bool short_of_room = static_cast<u32>(room) < need;
    if (short_of_room) {
        if (g_calls.size() != 1 || g_calls[0].dwords != need || g_calls[0].cb != cb() || g_calls[0].room != room ||
            g_calls[0].arg != *reinterpret_cast<const u64*>(g_saved.object + 0x20))
            fail(mode, t, "the refill not asked as the game's writers ask");
    } else if (!g_calls.empty()) {
        fail(mode, t, "the refill asked with room enough");
    }
    if (short_of_room && !g_refill_gives) {
        if (std::memcmp(g_mem.chunk, g_saved.chunk, sizeof g_mem.chunk) != 0 || std::memcmp(g_mem.next, g_saved.next, sizeof g_mem.next) != 0)
            fail(mode, t, "bytes written with no room");
        if (ours_ret != g_refill_result) fail(mode, t, "the return value with no room");
        return;
    }
    const u64 wp = short_of_room ? reinterpret_cast<u64>(g_mem.next) : saved_wp;
    const u8* const base = short_of_room ? g_mem.next : g_mem.chunk;
    const u8* const before = short_of_room ? g_saved.next : g_saved.chunk;
    const std::size_t at = static_cast<std::size_t>(wp - reinterpret_cast<u64>(base));
    const u64 marker = retired() + load<u64>(arena() + 8) * 8 - 8;
    const u32 want_token[4] = {0xc0021000u, kGxArenaRetireMagic, static_cast<u32>(marker), static_cast<u32>(marker >> 32)};
    if (std::memcmp(base + at, want_token, 16) != 0) fail(mode, t, "the token's dwords");
    const std::size_t written = mode == 2 ? 40 : 16;
    if (!same_outside(base, before, short_of_room ? sizeof g_mem.next : sizeof g_mem.chunk, at, written))
        fail(mode, t, "bytes of the chunk past the packets");
    if (load<u64>(cb() + 0x10) != wp + written) fail(mode, t, "the write pointer");
    if (mode == 1) {
        if (ours_ret != wp) fail(mode, t, "the return value (the token's address)");
        return;
    }
    const bool game_short = static_cast<u32>(room) < 6;
    if (game_short && !g_refill_gives) return;
    const u8* const game_base = game_short ? g_game.next : g_game.chunk;
    const u64 game_wp = game_short ? reinterpret_cast<u64>(g_mem.next) : saved_wp;
    const std::size_t game_at = static_cast<std::size_t>(game_wp - (game_short ? reinterpret_cast<u64>(g_mem.next) : reinterpret_cast<u64>(g_mem.chunk)));
    if (std::memcmp(base + at + 16, game_base + game_at, 24) != 0) fail(mode, t, "the label after the token");
    if (ours_ret != wp + 16) fail(mode, t, "the return value (the label's address)");
    if (game_ret != game_wp) fail(mode, t, "the game's return value (its label's address)");
}

int check_all(int cases) {
    const int before = g_failed;
    for (int mode = 0; mode < 3; ++mode)
        for (int t = 0; t < cases; ++t) run_case(mode, t);
    return g_failed - before;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    eboot_kit::load("gx_arena_retire_test");
    const int cases = argc > 1 ? std::atoi(argv[1]) : 6000;
    const u8* at = eboot_kit::file_at("gx_arena_retire_test", 0x2ad3c80);
    if (!at || std::memcmp(at, kEntry, sizeof kEntry) != 0) fail(-1, -1, "the entry's instructions");
    if (check_all(cases)) {
        std::printf("gx_arena_retire: FAILED\n");
        return 1;
    }
    static const char* const kMistake[] = {"", "the marker one qword short of the chunk's end", "the marker left free (0) not retired (2)",
                                           "a release's magic in the token"};
    int missed = 0;
    for (int m = 1; m <= 3; ++m) {
        g_retire_mutant = m;
        g_quiet = true;
        const int bad = check_all(cases / 10 + 50);
        g_quiet = false;
        g_retire_mutant = 0;
        g_failed -= bad;
        if (bad) {
            std::printf("  mistake %d (%s) caught: %d checks failed\n", m, kMistake[m], bad);
        } else {
            std::printf("FAIL: mistake %d (%s) not caught\n", m, kMistake[m]);
            ++missed;
        }
    }
    std::printf("gx_arena_retire: %d cases a mode, three modes; %d mistakes not caught: %s\n", cases, missed, missed ? "FAILED" : "ok");
    return missed ? 1 : 0;
}
