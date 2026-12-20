// GX's block-pool releases as our source (docs/decomp.md), and as host
// completions (host/host_completions.h).
//
// GX's upload heap is one block pool (decomp/gx/upload_heap.cpp). When a
// context is done with a hand-out - a renamed constant buffer, a Map rename, a
// ring's piece, a block of draw tables - one of four writers releases its node
// (a 0x30-byte record whose first word is its state): it pushes the node on one
// of the pool's lists with a compare-and-swap through the node's +0x28, sets
// the state to 2, and has the GPU write 4 into it once the work before has left
// the pipe - an EVENT_WRITE_EOP (event 0x28, 32-bit data 4) aimed at the node
// itself. The pool's reclaim walk (0x2aaa860, ours in block_reclaim.cpp) frees
// the nodes that read 4. The four:
//   - gx_block_pool_release_node_push, 0x2aaa5a0: onto +0x98;
//   - 0x2aaa620: onto +0xa0;
//   - 0x2aaa6a0, 0x2aaa780: with a shared label (their fourth argument) onto
//     +0xa8 / +0xb0 with the state that label's address | 1 and no packet - the
//     walk reads the label through it; without one as 0x2aaa5a0 / 0x2aaa620.
// They are reached from GX's command-buffer flush (decomp/gx/draw.cpp), its
// rename map's resolve (0x2aadf50) and the allocator interface's release methods
// (0x256af50 and its three siblings, the discard rename's among their callers).
// 2.53 M of a 12-place tour's 4.44 M end-of-pipe labels.
//
// Nothing on the GPU reads the state, and on the CPU only the walk, whose three
// callers (the two allocators when their pool looks empty, and the flip) all
// come through our reclaim. So by default (BBHOST_GX_HOST_COMPLETIONS=1) ours write a
// token in the label's place, a NOP {kGxReleaseMagic, node low, node high} -
// four dwords for the label's six - and the command processor queues the node
// with the submission the work before it is recorded into; the reclaim stores
// the 4 before its walk once that submission has run. No label is recorded,
// landed by bb-labels or, on Windows, filled into the node's imported memory by
// the GPU. =2 writes both, the token first and the label right after it (room
// asked for both at once, so they share a chunk), for the command processor to
// check the token's submission against the label's; =0 (the default for now)
// writes the game's label through the game's end-of-pipe writer (ours,
// decomp/gx/labels.cpp, when it is placed), exactly as the game's code does.
// The mode is the host's to set once the list is placed (settle below): the
// tokens only when the reclaim that stores their 4 is ours.
//
// Each is the game's function otherwise: the same push (a node's +0x28 set to
// the head read, then the head swapped from it to the node, again from a fresh
// read until the swap takes), the same state - stored before the push, where
// the game's four store it after (list_node below) - the same return value (0x2aaa5a0
// and 0x2aaa620 the packet's address - the token's, or the label's in =2 - or
// the refill's result when it gave no room; 0x2aaa6a0 and 0x2aaa780 the node,
// or the shared label). tests/decomp/gx_block_release_test.cpp runs the game's
// four beside ours.
//
// Leaves: entered straight from the game's code; they touch the game's memory,
// the host list (leaf-safe) and their own counts. No compare stand-in: a push
// cannot run twice.
#include "decomp/gx/block_release.h"
#include "decomp/gx/completion_token.h"
#include "decomp/gx/pool_check.h"

#include "decomp/decomp.h"
#include "decomp/guest.h"
#include "hle/modules.h"
#include "host/host_lists.h"
#include "log.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>

using namespace decomp;

// tests/decomp/gx_block_release_test.cpp builds this file with mutants: small
// wrong turns it switches on one at a time and must catch.
#ifdef DECOMP_GX_BLOCK_RELEASE_MUTANTS
extern int g_release_mutant;
#define MUTANT(n) (g_release_mutant == (n))
// The test's look at the node the moment it is on the list (another thread's
// walk may take the list from then on).
extern void (*g_release_seam)(std::uint64_t pool, std::uint64_t list, std::uint64_t node);
#define RELEASE_SEAM(pool, list, node) (g_release_seam ? g_release_seam(pool, list, node) : void())
#else
#define MUTANT(n) false
#define RELEASE_SEAM(pool, list, node) ((void)0)
#endif

std::uint8_t decomp_gx::g_release_mode = 0;

namespace {

constexpr u64 kEndOfPipe = 0x14778f0;  // gnm_write_end_of_pipe_event(cb, event, flags, addr, data_sel, value, cache action, cache policy)
using EndOfPipe = GUEST_ABI u64 (*)(u64 cb, u32 event, u32 flags, u64 addr, u32 data_sel, u64 value, u32 cache_action, u32 cache_policy);

// Written from many GX threads; a leaf takes no lock, so the counts are relaxed atomics.
std::atomic<std::uint64_t> g_tokens{0}, g_labels{0}, g_shared{0}, g_refused{0};
int g_requested = 0;          // the mode asked for (settle)
const char* g_why_not = nullptr;  // why the tokens are not written though asked for

// The node on the pool's list at `list`: its +0x28 the head read, the head
// swapped from that to the node, again from a fresh read until it takes.
__attribute__((always_inline)) inline void push(u64 pool, u64 list, u64 node) {
    u64* const head = reinterpret_cast<u64*>(static_cast<std::uintptr_t>(pool + list));
    for (;;) {
        u64 seen = __atomic_load_n(head, __ATOMIC_RELAXED);
        store<u64>(node + 0x28, MUTANT(1) ? 0 : seen);
        if (__atomic_compare_exchange_n(head, &seen, node, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) return;
    }
}

// The node onto the pool's list at `list` with `state`: the state stored
// first, then the push. From the push on, any thread's walk (0x2aaa860) may
// take the list and read the node's state - so the state it finds is always
// the release's, never what its holder kept there: the draw tables' bytes
// used (0x2aaddc0), which a block holding a single 4-byte table reads as 4 -
// done to the walk, which would free the block under the release and leave
// the release's 2 in a node of the free list. The game's own four push first
// and store after (MUTANT(6)); until the push the node is its holder's, on no
// list, and a 2 there reads to the pool's merges as a block in use, as the
// holder's own state does.
__attribute__((always_inline)) inline void list_node(u64 pool, u64 list, u64 node, u64 state) {
    if (!MUTANT(6)) store<u64>(node, state);
    push(pool, list, node);
    RELEASE_SEAM(pool, list, node);
    if (MUTANT(6)) store<u64>(node, state);
}

// What the four write for the node, through the command buffer `cb`; what
// 0x2aaa5a0 and 0x2aaa620 return.
__attribute__((always_inline)) inline u64 write_release(u64 cb, u64 node) {
    const u8 mode = decomp_gx::g_release_mode;
    if (mode == 0 || MUTANT(3)) {
        g_labels.fetch_add(1, std::memory_order_relaxed);
        return game_function<EndOfPipe>(kEndOfPipe)(cb, 0x28, 0, node, 1, 4, 0, 2);
    }
    u64 wp, failed;
    if (!decomp_gx::completion_room(cb, mode == 2 ? 10 : 4, &wp, &failed)) {
        g_refused.fetch_add(1, std::memory_order_relaxed);
        return failed;
    }
    decomp_gx::put_completion_token(wp, kGxReleaseMagic, MUTANT(2) ? node ^ (1ull << 32) : node);
    host_lists::note(cb, wp, 0x10);
    g_tokens.fetch_add(1, std::memory_order_relaxed);
    if (mode != 2) {
        store<u64>(cb + 0x10, wp + 16);
        return wp;
    }
    // The game's label as its writer lays it out for the four's call: event 0x28, data select 1 (32 bits), 4, cache policy 2.
    decomp_gx::put_end_of_pipe(wp + 16, 0x28, node, 1, 4, 0, 2);
    host_lists::note(cb, wp + 16, 0x47);
    store<u64>(cb + 0x10, wp + 40);
    g_labels.fetch_add(1, std::memory_order_relaxed);
    return wp + 16;
}

// 0x2aaa5a0 / 0x2aaa620: the node onto `list`, its state 2, its release written.
__attribute__((always_inline)) inline u64 release(u64 pool, u64 cb_ref, u64 node, u64 list) {
    if (decomp_gx::g_pool_check) decomp_gx::pool_note(node, load<u64>(node), list, decomp_gx::kEvRelease);
    list_node(pool, list, node, MUTANT(4) ? 4 : 2);
    return write_release(load<u64>(cb_ref), node);
}

// 0x2aaa6a0 / 0x2aaa780: with a shared label, the node onto `shared_list` with the
// label's address | 1 for its state and nothing written; else as above onto `list`.
__attribute__((always_inline)) inline u64 release_or_share(u64 pool, u64 cb_ref, u64 node, u64 shared, u64 list, u64 shared_list) {
    if (shared) {
        if (decomp_gx::g_pool_check) decomp_gx::pool_note(node, load<u64>(node), shared_list, decomp_gx::kEvShare);
        list_node(pool, shared_list, node, shared | 1);
        g_shared.fetch_add(1, std::memory_order_relaxed);
        return shared;
    }
    if (decomp_gx::g_pool_check) decomp_gx::pool_note(node, load<u64>(node), list, decomp_gx::kEvRelease);
    list_node(pool, list, node, 2);
    write_release(load<u64>(cb_ref), node);
    return MUTANT(5) ? shared : node;
}

}  // namespace

DECOMP_LEAF u64 gx_block_pool_release_node_push(u64 pool, u64 cb_ref, u64 node) { return release(pool, cb_ref, node, 0x98); }
DECOMP_LEAF u64 gx_block_pool_release_node_push_top(u64 pool, u64 cb_ref, u64 node) { return release(pool, cb_ref, node, 0xa0); }
DECOMP_LEAF u64 gx_block_pool_release_node_or_share(u64 pool, u64 cb_ref, u64 node, u64 shared) {
    return release_or_share(pool, cb_ref, node, shared, 0x98, 0xa8);
}
DECOMP_LEAF u64 gx_block_pool_release_node_or_share_top(u64 pool, u64 cb_ref, u64 node, u64 shared) {
    return release_or_share(pool, cb_ref, node, shared, 0xa0, 0xb0);
}

namespace {

void report() {
    static bool once = false;
    if (once) return;
    once = true;
    decomp_gx_pool_check_report();
    host_log("decomp: GX's block-pool releases (BBHOST_GX_HOST_COMPLETIONS=%d%s%s): %llu as host-completion tokens, %llu as end-of-pipe "
             "labels, %llu onto a shared label (no packet), %llu not written (the refill gave no room)",
             static_cast<int>(decomp_gx::g_release_mode), g_why_not ? "; asked for " : "",
             g_why_not ? (std::to_string(g_requested) + ", " + g_why_not).c_str() : "", static_cast<ull>(g_tokens.load()),
             static_cast<ull>(g_labels.load()), static_cast<ull>(g_shared.load()), static_cast<ull>(g_refused.load()));
}

// push rbp; mov rbp, rsp; push r15, r14, r12, rbx; sub rsp, 0x10 (15 bytes).
constexpr std::uint8_t kEntryPush[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x48, 0x83, 0xec, 0x10};
// push rbp; mov rbp, rsp; push r15, r14, r13, r12, rbx; sub rsp, 0x18 (17 bytes).
constexpr std::uint8_t kEntryShare[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x53, 0x48, 0x83, 0xec, 0x18};

}  // namespace

void decomp_gx_block_release_settle(int requested, bool reclaim_ours) {
    g_requested = requested;
    int mode = requested == 1 || requested == 2 ? requested : 0;
    if (mode && !reclaim_ours) {
        g_why_not = "the reclaim (sub_2aaa860) is the game's, and nothing would store the tokens' 4";
        mode = 0;
    }
    decomp_gx::g_release_mode = static_cast<std::uint8_t>(mode);
    if (g_why_not) host_log("decomp: GX's block-pool releases stay end-of-pipe labels: %s", g_why_not);
}

void decomp_gx_block_release_add() {
    // The census of who calls the packet writers (BBHOST_CP_WRITERS=1) counts the
    // game's end-of-pipe writer's callers by return address: the game's four stay.
    if (const char* e = std::getenv("BBHOST_CP_WRITERS"); e && e[0] == '1') return;
    const DecompFunction fns[] = {
        {"gx_block_pool_release_node_push", "gx", 0x2aaa5a0, kEntryPush, sizeof kEntryPush,
         reinterpret_cast<void*>(&gx_block_pool_release_node_push), DecompKind::Leaf},
        {"sub_2aaa620", "gx", 0x2aaa620, kEntryPush, sizeof kEntryPush, reinterpret_cast<void*>(&gx_block_pool_release_node_push_top),
         DecompKind::Leaf},
        {"sub_2aaa6a0", "gx", 0x2aaa6a0, kEntryShare, sizeof kEntryShare, reinterpret_cast<void*>(&gx_block_pool_release_node_or_share),
         DecompKind::Leaf},
        {"sub_2aaa780", "gx", 0x2aaa780, kEntryShare, sizeof kEntryShare,
         reinterpret_cast<void*>(&gx_block_pool_release_node_or_share_top), DecompKind::Leaf},
    };
    for (DecompFunction fn : fns) {
        fn.report = &report;
        decomp_add(fn);
    }
}
