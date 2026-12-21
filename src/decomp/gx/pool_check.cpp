// GX's block pool checked (decomp/gx/pool_check.h).
//
// The pool (0x2aa9b50's, GX's upload heap) keeps a node of 0x30 bytes for each
// range: +0 its state, +8 its start, +0x10 / +0x18 the nodes before and after
// it in address order, +0x20 / +0x28 its links in the free list - which runs
// in address order and round through the sentinel at pool + 0x68, a node of
// state 0. +0x28 is also the link of the pool's four release lists (+0x98,
// +0xa0, +0xa8, +0xb0) and of whatever list a holder keeps its ranges on.
// The walk (0x2aaa860) takes each release list whole and follows it by +0x28
// to its 0; a node it reads 4 in comes free: merged with every neighbour in
// address order whose state word is 0, and linked into the free list. So a
// node that is on a release list and in the free list at once - or whose
// state reads 0 while it is listed, which the merge takes for free - turns
// the list into a path into the free list, which never ends: the walk keeps
// node after node of it (none reads 4) and spins for good.
#include "decomp/gx/pool_check.h"

#include "decomp/guest.h"

#include "host/host_completions.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

using namespace decomp;

// tests/decomp/gx_pool_cycle_test.cpp builds this file with mutants: small
// wrong turns it switches on one at a time and must catch.
#ifdef DECOMP_GX_POOL_CHECK_MUTANTS
extern int g_pool_check_mutant;
#define MUTANT(n) (g_pool_check_mutant == (n))
#else
#define MUTANT(n) false
#endif

// The flip count for the lines (hle/modules.h) and the prologue hook
// (engine/graphics_patch.h); weak, so a test built without the HLE and the
// engine has neither.
__attribute__((weak)) std::uint64_t hle_video_flip_count();
__attribute__((weak)) bool engine_prologue_hook(ElfImage* image, std::uint64_t at, const std::uint8_t* prologue, std::size_t n, void* host,
                                                std::uint64_t id);
__attribute__((weak)) bool engine_site_hook_rax(ElfImage* image, std::uint64_t at, const std::uint8_t* bytes, std::size_t n, void* host,
                                                std::uint64_t id);

namespace {
unsigned long long flips() { return &hle_video_flip_count ? static_cast<unsigned long long>(hle_video_flip_count()) : 0ull; }
}  // namespace

namespace decomp_gx {

bool g_pool_check = false;

namespace {

// The ring of the last kRing events. A slot's tag (its sequence + 1, << 8 |
// the event) is written last, and 0 while the slot is written.
struct Ev {
    std::atomic<u64> node{0}, state{0}, aux{0}, tag{0};
};
constexpr u64 kRing = 1u << 16;
Ev g_ring[kRing];
std::atomic<u64> g_seq{0};

std::atomic<u64> g_release_class[kStClasses] = {}, g_token_class[kStClasses] = {}, g_store_class[kStClasses] = {};
std::atomic<u64> g_lists{0}, g_listed{0}, g_listed_class[kStClasses] = {}, g_cycles{0}, g_unreadable{0}, g_long{0};
std::atomic<u64> g_checks{0}, g_check_ns{0}, g_check_longest_ns{0};
std::atomic<int> g_said_token{0}, g_said_store{0}, g_said_listed{0}, g_said_cycle{0};

const char* const kEventName[] = {"?", "released", "released onto a shared label", "its token met", "its completion stored", "found listed"};

}  // namespace

void pool_note(u64 node, u64 state, u64 aux, PoolEvent what) {
    const u64 seq = g_seq.fetch_add(1, std::memory_order_relaxed);
    Ev& e = g_ring[seq & (kRing - 1)];
    e.tag.store(0, std::memory_order_relaxed);
    e.node.store(node, std::memory_order_relaxed);
    e.state.store(state, std::memory_order_relaxed);
    e.aux.store(aux, std::memory_order_relaxed);
    e.tag.store(((seq + 1) << 8) | what, std::memory_order_release);
    if (what == kEvRelease || what == kEvShare) {
        // A release's state before it: what the block's holder kept there (the game's order, push then store,
        // let a walk on another thread read it).
        g_release_class[state_class(state)].fetch_add(1, std::memory_order_relaxed);
    }
}

const char* state_class_name(StateClass c) {
    static const char* const kName[kStClasses] = {"0 (free)", "2", "4 (done)", "odd (a shared label)", "a count of bytes used", "a pointer"};
    return c < kStClasses ? kName[c] : "?";
}

}  // namespace decomp_gx

using namespace decomp_gx;

namespace {

// A node, read as the walk reads it: plainly. The check reads only the nodes
// the walk itself would read next (each list from its head by +0x28), so a
// node it could not read is one the walk would fault on too - and a read that
// cannot fault costs a system call a read on Windows (host_read_safe).
struct NodeView {
    u64 w[6] = {};
};
bool read_node(u64 va, NodeView* out) {
    if (!va || (va & 7)) return false;
    std::memcpy(out->w, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va)), sizeof out->w);
    return true;
}

// The node's events still in the ring, oldest first.
void log_history(const char* who, u64 node) {
    struct Item {
        u64 seq, state, aux;
        int what;
    };
    std::vector<Item> items;
    for (u64 k = 0; k < kRing; ++k) {
        const Ev& e = g_ring[k];
        const u64 tag = e.tag.load(std::memory_order_acquire);
        if (!tag || e.node.load(std::memory_order_relaxed) != node) continue;
        items.push_back({(tag >> 8) - 1, e.state.load(std::memory_order_relaxed), e.aux.load(std::memory_order_relaxed), static_cast<int>(tag & 0xff)});
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.seq < b.seq; });
    const u64 now = g_seq.load(std::memory_order_relaxed);
    host_log("gx pool check:   %s 0x%llx: %zu event(s) in the ring (the last %llu events)%s", who, static_cast<ull>(node), items.size(),
             static_cast<ull>(std::min(now, kRing)), items.empty() ? "" : ":");
    const std::size_t from = items.size() > 16 ? items.size() - 16 : 0;
    for (std::size_t i = from; i < items.size(); ++i) {
        const Item& it = items[i];
        host_log("gx pool check:     %llu events ago: %s, state 0x%llx (%s), %s 0x%llx", static_cast<ull>(now - it.seq),
                 it.what < 6 ? kEventName[it.what] : "?", static_cast<ull>(it.state), state_class_name(state_class(it.state)),
                 it.what == kEvToken || it.what == kEvStore ? "submission" : "list", static_cast<ull>(it.aux));
    }
}

void log_node(const char* who, u64 va) {
    NodeView v;
    if (!read_node(va, &v)) {
        host_log("gx pool check:   %s 0x%llx: not readable", who, static_cast<ull>(va));
        return;
    }
    host_log("gx pool check:   %s 0x%llx: state 0x%llx (%s), start 0x%llx, before 0x%llx, after 0x%llx, free links 0x%llx / 0x%llx",
             who, static_cast<ull>(va), static_cast<ull>(v.w[0]), state_class_name(state_class(v.w[0])), static_cast<ull>(v.w[1]),
             static_cast<ull>(v.w[2]), static_cast<ull>(v.w[3]), static_cast<ull>(v.w[4]), static_cast<ull>(v.w[5]));
}

u64 next_of(u64 va) {
    NodeView v;
    return read_node(va, &v) ? v.w[5] : 0;
}

// Steps a list may take before it is called too long to be a list (a cycle
// is found long before: Brent's method meets it within twice its length).
constexpr u64 kMaxSteps = 1u << 22;

}  // namespace

void decomp_gx_pool_check_settle() {
    const char* e = std::getenv("BBHOST_GX_POOL_CHECK");
    g_pool_check = !(e && e[0] == '0');
    if (!g_pool_check) {
        host_log("gx pool check: off (BBHOST_GX_POOL_CHECK=0)");
        return;
    }
    host_completions::g_before_store = [](host_completions::Kind kind, u64 va, u64 due) {
        if (kind == host_completions::kPoolRelease) decomp_gx_pool_check_store(va, due);
    };
    host_completions::g_on_refused = [](host_completions::Kind kind, u64 va, u64 found, u64 due) {
        static std::atomic<int> said{0};
        if (said.fetch_add(1, std::memory_order_relaxed) >= 8) return;
        host_log("gx pool check: %s for 0x%llx (submission %llu) not stored: the word holds 0x%llx (%s), not the 2 it waits in - left as "
                 "it is (flip %llu)",
                 kind == host_completions::kArenaRetire ? "a command-arena chunk's retirement" : "a block's release", static_cast<ull>(va),
                 static_cast<ull>(due), static_cast<ull>(found), state_class_name(state_class(found)), flips());
        if (kind == host_completions::kPoolRelease) log_history("its node", va);
    };
    host_log("gx pool check: on - the block pool's release lists followed under its lock before every walk, a list that runs into a "
             "cycle set aside and logged with its nodes' last events (BBHOST_GX_POOL_CHECK=0: off)");
}

namespace {
u64 now_ns() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}
bool check_lists(u64 pool);
}  // namespace

bool decomp_gx_pool_check_lists(u64 pool) {
    if (!g_pool_check) return true;
    const u64 t0 = now_ns();
    const bool ok = check_lists(pool);
    const u64 ns = now_ns() - t0;
    g_checks.fetch_add(1, std::memory_order_relaxed);
    g_check_ns.fetch_add(ns, std::memory_order_relaxed);
    for (u64 l = g_check_longest_ns.load(std::memory_order_relaxed);
         ns > l && !g_check_longest_ns.compare_exchange_weak(l, ns, std::memory_order_relaxed);) {
    }
    return ok;
}

namespace {
bool check_lists(u64 pool) {
    static const u64 kLists[4] = {0xa8, 0xb0, 0x98, 0xa0};
    const u64 sentinel = pool + 0x68;
    bool ok = true;
    for (const u64 off : kLists) {
        if (MUTANT(2) && (off == 0x98 || off == 0xa0)) continue;
        const u64 head = load<u64>(pool + off);
        if (!head) continue;
        g_lists.fetch_add(1, std::memory_order_relaxed);
        // Brent's method: the hare a node ahead, the tortoise moved up to it at each power of two;
        // on a cycle they meet, `lam` its length. Every node the hare reaches is read once.
        u64 first_zero = 0, zero_before = 0, prev = 0, at = head, steps = 0;
        bool cycle = false, unreadable = false, sentinel_met = false;
        const auto visit = [&](u64 va, u64* next) {
            NodeView v;
            if (!read_node(va, &v)) return false;
            const StateClass c = state_class(v.w[0]);
            g_listed.fetch_add(1, std::memory_order_relaxed);
            g_listed_class[c].fetch_add(1, std::memory_order_relaxed);
            if (va == sentinel) sentinel_met = true;
            if (c == kStZero && !first_zero) {
                first_zero = va;
                zero_before = prev;
            }
            prev = va;
            *next = v.w[5];
            return true;
        };
        u64 power = 1, lam = 1, tortoise = head, hare = 0;
        if (!visit(head, &hare)) {
            unreadable = true;
        } else {
            while (hare && hare != tortoise) {
                if (++steps >= kMaxSteps) {
                    g_long.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
                if (power == lam) {
                    tortoise = hare;
                    power <<= 1;
                    lam = 0;
                }
                at = hare;
                if (!visit(at, &hare)) {
                    unreadable = true;
                    break;
                }
                ++lam;
            }
            cycle = hare && hare == tortoise && !unreadable && steps < kMaxSteps;
        }
        hare = unreadable ? at : hare;
        if (unreadable) {
            g_unreadable.fetch_add(1, std::memory_order_relaxed);
            if (g_said_cycle.fetch_add(1, std::memory_order_relaxed) < 16) {
                host_log("gx pool check: the release list at pool 0x%llx + 0x%llx reaches a node it cannot read, 0x%llx, after 0x%llx (flip %llu)",
                         static_cast<ull>(pool), static_cast<ull>(off), static_cast<ull>(hare), static_cast<ull>(prev),
                         flips());
            }
        }
        if (cycle) {
            g_cycles.fetch_add(1, std::memory_order_relaxed);
            ok = false;
            // Where the cycle begins: two cursors `lam` apart from the head meet at its first node.
            const u64 length = lam;
            u64 a = head, b = head, mu = 0;
            for (u64 i = 0; i < length; ++i) b = next_of(b);
            u64 before_entry = 0;
            while (a != b && mu < kMaxSteps) {
                before_entry = b;
                a = next_of(a);
                b = next_of(b);
                ++mu;
            }
            const int said = g_said_cycle.fetch_add(1, std::memory_order_relaxed);
            if (said < 16) {
                host_log("gx pool check: the release list at pool 0x%llx + 0x%llx runs into a cycle: %llu node(s) from its head 0x%llx to "
                         "the cycle, which is %llu long%s; the walk would never end on it - the list is set aside, its nodes lost to "
                         "the pool (flip %llu)",
                         static_cast<ull>(pool), static_cast<ull>(off), static_cast<ull>(mu), static_cast<ull>(head),
                         static_cast<ull>(length), sentinel_met ? " and passes the free list's sentinel: the list runs into the free list" : "",
                         flips());
            }
            if (said == 0) {
                // The first one whole: the list to one lap of its cycle, the sentinel, and the history of the nodes it turns on.
                u64 n = head;
                const u64 shown = std::min<u64>(mu + length, 24);
                for (u64 i = 0; i < shown && n; ++i) {
                    char who[48];
                    std::snprintf(who, sizeof who, "%s %llu", i < mu ? "node" : "cycle node", static_cast<ull>(i));
                    log_node(who, n);
                    n = next_of(n);
                }
                log_node("the free list's sentinel", sentinel);
                log_history("the cycle's first node", a);
                if (before_entry && before_entry != a) log_history("the node linking back to it", before_entry);
                if (first_zero && first_zero != a) log_history("the first node reading 0", first_zero);
            }
            // Set aside: the list's head taken to 0 from whatever it holds now (a push meanwhile leads into it too).
            if (MUTANT(1)) continue;
            u64* const slot = reinterpret_cast<u64*>(static_cast<std::uintptr_t>(pool + off));
            u64 seen = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
            while (!__atomic_compare_exchange_n(slot, &seen, 0, false, __ATOMIC_SEQ_CST, __ATOMIC_ACQUIRE)) {
            }
            continue;
        }
        if (first_zero) {
            pool_note(first_zero, 0, off, kEvListed);
            if (g_said_listed.fetch_add(1, std::memory_order_relaxed) < 16) {
                host_log("gx pool check: a node on the release list at pool 0x%llx + 0x%llx reads 0 - free, to the walk's merges - 0x%llx "
                         "(after 0x%llx; flip %llu)",
                         static_cast<ull>(pool), static_cast<ull>(off), static_cast<ull>(first_zero), static_cast<ull>(zero_before),
                         flips());
                log_node("it", first_zero);
                log_history("it", first_zero);
            }
        }
    }
    return ok;
}
}  // namespace

namespace {
// A node's state as a release token or a completion finds it: read plainly, as
// the completion's own store then writes it.
bool read_state(u64 node, u64* s) {
    if (!node || (node & 7)) return false;
    *s = __atomic_load_n(reinterpret_cast<const u64*>(static_cast<std::uintptr_t>(node)), __ATOMIC_RELAXED);
    return true;
}
}  // namespace

void decomp_gx_pool_check_token(u64 node, u64 due) {
    if (!g_pool_check) return;
    u64 s = ~0ull;
    const bool readable = read_state(node, &s);
    const StateClass c = readable ? state_class(s) : kStOther;
    g_token_class[c].fetch_add(1, std::memory_order_relaxed);
    pool_note(node, s, due, kEvToken);
    if (c == kStTwo) return;
    if (g_said_token.fetch_add(1, std::memory_order_relaxed) < 24) {
        host_log("gx pool check: a release token for 0x%llx (due with submission %llu) finds its state %s0x%llx (%s), not 2 - a release's "
                 "token comes before anything can free the node (flip %llu)",
                 static_cast<ull>(node), static_cast<ull>(due), readable ? "" : "unreadable, ", static_cast<ull>(s), state_class_name(c),
                 flips());
        log_node("it", node);
        log_history("it", node);
    }
}

void decomp_gx_pool_check_store(u64 node, u64 due) {
    if (!g_pool_check) return;
    u64 s = ~0ull;
    const bool readable = read_state(node, &s);
    const StateClass c = readable ? state_class(s) : kStOther;
    g_store_class[c].fetch_add(1, std::memory_order_relaxed);
    pool_note(node, s, due, kEvStore);
    if (c == kStTwo) return;
    if (g_said_store.fetch_add(1, std::memory_order_relaxed) < 24) {
        host_log("gx pool check: a host completion about to store 4 into 0x%llx (submission %llu) finds its state %s0x%llx (%s), not 2 "
                 "(flip %llu)",
                 static_cast<ull>(node), static_cast<ull>(due), readable ? "" : "unreadable, ", static_cast<ull>(s), state_class_name(c),
                 flips());
        log_node("it", node);
        log_history("it", node);
    }
}

namespace {

// BBHOST_GX_POOL_SIZES: the sub-allocator's requests by size - 0 and 4 bytes,
// each by caller and by whether it took a fresh block.
std::atomic<u64> g_req_all{0}, g_req_zero{0}, g_req_zero_fresh{0}, g_req_four{0}, g_req_four_fresh{0};
std::mutex g_req_mu;
std::map<u64, u64> g_req_callers;  // (return address, Binary Ninja) << 2 | 0 zero, 1 zero fresh, 2 four, 3 four fresh -> calls
std::atomic<int> g_req_said{0};
bool g_sizes = false;

// Whether a request of `bytes` takes a fresh block: as 0x2aaddc0 decides it -
// the size classes at or above the request's (a 32-bit shift by 32 - lzcnt(bytes
// - 1), which x86 takes mod 32) that hold a partial block, the lowest, and a
// fresh block when it is 16 or more.
bool takes_fresh(u64 sub, u64 bytes) {
    const u32 b1 = static_cast<u32>(bytes - 1);
    const u32 lzc = b1 ? static_cast<u32>(__builtin_clz(b1)) : 32u;
    const u32 shift = (32u - lzc) & 31u;
    const u32 mask = load<u32>(sub + 0x90);  // (the sub-allocator reads it next)
    const u32 avail = (0xffffffffu << shift) & mask;
    const u32 first = avail ? static_cast<u32>(__builtin_ctz(avail)) : 32u;
    return first >= 16;
}

GUEST_ABI std::int64_t tables_hook(std::uint64_t, const std::uint64_t* saved) {
    const u64 bytes = saved[3], sub = saved[5], ret = saved[6];
    g_req_all.fetch_add(1, std::memory_order_relaxed);
    if (bytes != 0 && bytes != 4) return 0;
    const bool fresh = takes_fresh(sub, bytes);
    (bytes ? (fresh ? g_req_four_fresh : g_req_four) : (fresh ? g_req_zero_fresh : g_req_zero)).fetch_add(1, std::memory_order_relaxed);
    const u64 bn = ret - (game_address(0x400000) - 0x400000);  // the caller, at its Binary Ninja address
    {
        std::lock_guard<std::mutex> lk(g_req_mu);
        ++g_req_callers[(bn << 2) | (bytes ? 2u : 0u) | (fresh ? 1u : 0u)];
    }
    if (fresh && g_req_said.fetch_add(1, std::memory_order_relaxed) < 24) {
        host_log("gx pool sizes: a %llu-byte table from 0x%llx takes a fresh block - held, its state word reads %llu (flip %llu)",
                 static_cast<ull>(bytes), static_cast<ull>(bn), static_cast<ull>(bytes), flips());
    }
    return 0;
}

}  // namespace

void decomp_gx_pool_sizes_install(ElfImage* image) {
    const char* e = std::getenv("BBHOST_GX_POOL_SIZES");
    if (!e || e[0] != '1') return;
    // push rbp; mov rbp, rsp; push r15; push r14; push rbx; push rax; mov rbx, rdx; mov r15, rsi (16 bytes)
    static const std::uint8_t kPrologue[16] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x48, 0x89, 0xd3, 0x49, 0x89, 0xf7};
    g_sizes = &engine_prologue_hook &&
              engine_prologue_hook(image, game_address(0x2aaddc0), kPrologue, sizeof kPrologue, reinterpret_cast<void*>(&tables_hook), 0);
    host_log("gx pool sizes: %s (BBHOST_GX_POOL_SIZES=1): the draw tables' requests of 0 and 4 bytes counted by caller",
             g_sizes ? "the sub-allocator 0x2aaddc0 hooked" : "0x2aaddc0 is not the prologue expected; not hooked");
}

namespace {

// BBHOST_GX_POOL_HELD: the hook in sub_2aaddc0's fresh-block path, after
// `mov esi, ebx; mov [rdx], rsi` (the bytes handed out into the new block's
// state word) at 0x2aadf1d. There rdx is the block's node, rcx its size class
// - 16, the full list at +0x88, for a request of 0 bytes - and rax the
// address the function returns (the stub keeps it).
std::atomic<u64> g_held_fresh{0}, g_held_zero{0};
std::atomic<int> g_held_said{0};
bool g_held = false;

// The caller of sub_2aaddc0, from the hook's saved registers: the stub (site,
// rax kept) leaves `saved` 56 bytes below the body's rsp, and the body's
// prologue (push rbp, r15, r14, rbx, rax) puts the return address 40 above it.
u64 held_caller(const std::uint64_t* saved) { return saved[12] - (game_address(0x400000) - 0x400000); }

GUEST_ABI std::int64_t held_hook(std::uint64_t, const std::uint64_t* saved) {
    const u64 node = saved[3];  // rdx
    const u64 n = g_held_fresh.fetch_add(1, std::memory_order_relaxed);
    if (n == 0) {
        host_log("gx pool held: the first fresh block of the draw tables, node 0x%llx, from 0x%llx (flip %llu)", static_cast<ull>(node),
                 static_cast<ull>(held_caller(saved)), flips());
    }
    if (load<u64>(node) != 0) return 0;
    store<u64>(node, 2);  // held, as the pool's hand-out left it
    g_held_zero.fetch_add(1, std::memory_order_relaxed);
    if (g_held_said.fetch_add(1, std::memory_order_relaxed) < 8) {
        host_log("gx pool held: a 0-byte table request from 0x%llx took a fresh block (node 0x%llx): its state set back to 2 from 0 "
                 "(flip %llu)",
                 static_cast<ull>(held_caller(saved)), static_cast<ull>(node), flips());
    }
    return 0;
}

}  // namespace

void decomp_gx_pool_held_install(ElfImage* image) {
    if (const char* e = std::getenv("BBHOST_GX_POOL_HELD"); e && e[0] == '0') {
        host_log("gx pool held: off (BBHOST_GX_POOL_HELD=0): a fresh block a 0-byte table request takes reads 0");
        return;
    }
    // mov rsi, [r14+rcx*8+0x8]; mov [rdx+0x28], rsi; mov [r14+rcx*8+0x8], rdx - the block pushed on its class's list
    static const std::uint8_t kSite[14] = {0x49, 0x8b, 0x74, 0xce, 0x08, 0x48, 0x89, 0x72, 0x28, 0x49, 0x89, 0x54, 0xce, 0x08};
    g_held = &engine_site_hook_rax &&
             engine_site_hook_rax(image, game_address(0x2aadf22), kSite, sizeof kSite, reinterpret_cast<void*>(&held_hook), 0);
    if (!g_held) host_log("gx pool held: 0x2aadf22 is not the draw tables' fresh-block push expected; not hooked");
}

void decomp_gx_pool_check_report() {
    if (g_held) {
        host_log("gx pool held: the draw tables took %llu fresh blocks; %llu of them for a 0-byte request, their state set back to 2 "
                 "from 0",
                 static_cast<ull>(g_held_fresh.load()), static_cast<ull>(g_held_zero.load()));
    }
    if (g_sizes) {
        host_log("gx pool sizes: %llu requests; 0 bytes %llu (%llu took a fresh block), 4 bytes %llu (%llu took a fresh block)",
                 static_cast<ull>(g_req_all.load()), static_cast<ull>(g_req_zero.load() + g_req_zero_fresh.load()),
                 static_cast<ull>(g_req_zero_fresh.load()), static_cast<ull>(g_req_four.load() + g_req_four_fresh.load()),
                 static_cast<ull>(g_req_four_fresh.load()));
        std::lock_guard<std::mutex> lk(g_req_mu);
        int n = 0;
        for (const auto& [key, calls] : g_req_callers) {
            if (++n > 48) break;
            host_log("gx pool sizes:   from 0x%llx: %llu request(s) of %s bytes%s", static_cast<ull>(key >> 2), static_cast<ull>(calls),
                     key & 2 ? "4" : "0", key & 1 ? ", a fresh block" : "");
        }
    }
    if (!g_pool_check) return;
    const auto line = [](const std::atomic<u64>* cls) {
        std::string s;
        char b[96];
        for (int k = 0; k < kStClasses; ++k) {
            if (const u64 v = cls[k].load()) {
                std::snprintf(b, sizeof b, "%s%s %llu", s.empty() ? "" : ", ", state_class_name(static_cast<StateClass>(k)), static_cast<ull>(v));
                s += b;
            }
        }
        return s.empty() ? std::string("none") : s;
    };
    host_log("gx pool check: releases found the holder's state %s", line(g_release_class).c_str());
    host_log("gx pool check: release tokens found %s; completions about to store found %s", line(g_token_class).c_str(), line(g_store_class).c_str());
    const u64 checks = g_checks.load();
    host_log("gx pool check: %llu walks checked first, %llu release lists followed, %llu nodes on them (%s); %llu ran into a cycle (set "
             "aside), %llu reached a node it could not read, %llu too long to follow; the checks took %.1f ms in all, %.1f us a walk, the "
             "longest %.1f us",
             static_cast<ull>(checks), static_cast<ull>(g_lists.load()), static_cast<ull>(g_listed.load()), line(g_listed_class).c_str(),
             static_cast<ull>(g_cycles.load()), static_cast<ull>(g_unreadable.load()), static_cast<ull>(g_long.load()),
             static_cast<double>(g_check_ns.load()) / 1e6, checks ? static_cast<double>(g_check_ns.load()) / 1e3 / static_cast<double>(checks) : 0.0,
             static_cast<double>(g_check_longest_ns.load()) / 1e3);
}
