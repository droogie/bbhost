// GX's command-arena chunk retirement as our source (docs/decomp.md), and as a
// host completion (host/host_completions.h).
//
// GX records each context's commands into 512 KiB chunks of its command arena;
// a chunk's last qword is its marker - 0 free, 1 in use, 2 retired. When a
// context is done with a chunk, gx_command_arena_retire_chunk (0x2ad3c80) sets
// the marker to 2 and has the GPU write 0 into it once the work before has left
// the pipe: an EVENT_WRITE_EOP (event 4, 64-bit data 0, through 0x2abb6d0)
// aimed at the marker. The arena's acquire (0x2ad3b80, patched to the host's
// hle_gx_arena_acquire at load) takes the first marker reading 0 with a
// compare-and-swap to 1. Its callers: GX's command-buffer flush (ours,
// decomp/gx/draw.cpp), gx_context_finish_recording (0x2aafd30) and
// gx_context_retire_chunk_list (0x2ab0630). On Windows, where the labels are
// GPU fills, these markers are 8-byte fills into the game's imported memory at
// the end of every submission that retires a chunk.
//
// Nothing on the GPU reads a marker, and on the CPU only the acquire, which is
// ours. So by default (BBHOST_GX_ARENA_COMPLETIONS=1) ours writes a token in the
// label's place, a NOP {kGxArenaRetireMagic, marker low, marker high}; the
// command processor queues the marker's 0 with the submission the work before
// it is recorded into, and the acquire, before it scans, stores the 0 of every
// marker whose submission has run - after that submission's labels are in
// memory (host_gpu_apply_completions lands them first), so a label into the
// chunk never lands after the chunk is handed out again, as the retirement's
// order kept it before. =2 writes both, the token first, the room asked for
// both at once, for the command processor to check the token's submission
// against the label's; =0 (the default for now) writes the game's label. The
// tokens only where the acquire that stores their 0 is ours and the early free
// (BBHOST_ARENA_EARLY_FREE, which frees a chunk at its label) is off.
//
// The game's function otherwise: the marker - the chunk's start plus its size
// in qwords (the allocator's +0x8) times eight, less eight - set to 2, and the
// packet's address returned (the token's, or in =2 the label's), or the
// refill's result when it gave no room. tests/decomp/gx_arena_retire_test.cpp
// runs the game's beside ours.
//
// A leaf: the game's memory, the host list (leaf-safe) and its own counts.
#include "decomp/gx/arena_retire.h"

#include "decomp/decomp.h"
#include "decomp/guest.h"
#include "decomp/gx/completion_token.h"
#include "hle/modules.h"
#include "host/host_lists.h"
#include "log.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>

using namespace decomp;

#ifdef DECOMP_GX_ARENA_RETIRE_MUTANTS
extern int g_retire_mutant;
#define MUTANT(n) (g_retire_mutant == (n))
#else
#define MUTANT(n) false
#endif

std::uint8_t decomp_gx::g_retire_mode = 0;

namespace {

constexpr u64 kLabel = 0x2abb6d0;  // (cb, event, address, value, cache action): EOP(cb, event, 0, address, 2, value, cache action, 0)
using Label = GUEST_ABI u64 (*)(u64 cb, u32 event, u64 addr, u64 value, u32 cache_action);

std::atomic<std::uint64_t> g_tokens{0}, g_labels{0}, g_refused{0};
int g_requested = 0;
const char* g_why_not = nullptr;

}  // namespace

DECOMP_LEAF u64 gx_command_arena_retire_chunk(u64 arena, u64 cb, u64 chunk) {
    const u64 marker = chunk + load<u64>(arena + 8) * 8 - (MUTANT(1) ? 16 : 8);
    store<u64>(marker, MUTANT(2) ? 0 : 2);
    const u8 mode = decomp_gx::g_retire_mode;
    if (mode == 0) {
        g_labels.fetch_add(1, std::memory_order_relaxed);
        return game_function<Label>(kLabel)(cb, 4, marker, 0, 0);
    }
    u64 wp, failed;
    if (!decomp_gx::completion_room(cb, mode == 2 ? 10 : 4, &wp, &failed)) {
        g_refused.fetch_add(1, std::memory_order_relaxed);
        return failed;
    }
    decomp_gx::put_completion_token(wp, MUTANT(3) ? kGxReleaseMagic : kGxArenaRetireMagic, marker);
    host_lists::note(cb, wp, 0x10);
    g_tokens.fetch_add(1, std::memory_order_relaxed);
    if (mode != 2) {
        store<u64>(cb + 0x10, wp + 16);
        return wp;
    }
    // The game's label after it, as its writer lays it out for 0x2abb6d0's call: event 4, 64 bits of 0.
    decomp_gx::put_end_of_pipe(wp + 16, 4, marker, 2, 0, 0, 0);
    host_lists::note(cb, wp + 16, 0x47);
    store<u64>(cb + 0x10, wp + 40);
    g_labels.fetch_add(1, std::memory_order_relaxed);
    return wp + 16;
}

namespace {

void report() {
    host_log("decomp: GX's command-arena chunk retirements (BBHOST_GX_ARENA_COMPLETIONS=%d%s%s): %llu as host-completion tokens, %llu as "
             "end-of-pipe labels, %llu not written (the refill gave no room)",
             static_cast<int>(decomp_gx::g_retire_mode), g_why_not ? "; asked for " : "",
             g_why_not ? (std::to_string(g_requested) + ", " + g_why_not).c_str() : "", static_cast<ull>(g_tokens.load()),
             static_cast<ull>(g_labels.load()), static_cast<ull>(g_refused.load()));
}

// mov r9, rsi; mov rcx, [rdi+8]; lea rax, [rdx+rcx*8-8] (12 bytes; the marker's store follows).
constexpr std::uint8_t kEntry[] = {0x49, 0x89, 0xf1, 0x48, 0x8b, 0x4f, 0x08, 0x48, 0x8d, 0x44, 0xca, 0xf8};

}  // namespace

void decomp_gx_arena_retire_settle(int requested, bool acquire_ours, bool early_free) {
    g_requested = requested;
    int mode = requested == 1 || requested == 2 ? requested : 0;
    if (mode && !acquire_ours) {
        g_why_not = "the command-arena acquire is the game's (BBHOST_ARENA_WAIT=0), and nothing would store the tokens' 0";
        mode = 0;
    } else if (mode && early_free) {
        g_why_not = "BBHOST_ARENA_EARLY_FREE frees a chunk at its retirement's label";
        mode = 0;
    }
    decomp_gx::g_retire_mode = static_cast<std::uint8_t>(mode);
    if (g_why_not) host_log("decomp: GX's command-arena chunk retirements stay end-of-pipe labels: %s", g_why_not);
}

void decomp_gx_arena_retire_add() {
    // The writers' census (BBHOST_CP_WRITERS=1) counts the game's end-of-pipe writer's callers: the game's stays.
    if (const char* e = std::getenv("BBHOST_CP_WRITERS"); e && e[0] == '1') return;
    DecompFunction fn{"gx_command_arena_retire_chunk", "gx", 0x2ad3c80, kEntry, sizeof kEntry,
                      reinterpret_cast<void*>(&gx_command_arena_retire_chunk), DecompKind::Leaf};
    fn.report = &report;
    decomp_add(fn);
}
