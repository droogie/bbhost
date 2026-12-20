// Stage 4's census (host/gxvk_lists.h): the half the decomp leaves call, on
// the game's threads with the game's FS - no locks, no allocation, no host
// thread-locals, no stack protector (CMakeLists.txt) - and the switch.
#include "host/gxvk_lists.h"
#include "host/gxvk_lists_internal.h"
#include "core/portable.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <x86intrin.h>

// tests/gxvk_list_token_test.cpp builds this file with mutants too (7-9: the executed lists' table).
// With them, LEAF_HOOK(n) calls the test's hook at a point of the table's write (1: the version odd, the old entry
// still there; 2: half the fields written; 3: all of them and the key, the version still odd) or read (4: between the
// list, its recording and its count, and its spans) - an interleaving made on purpose.
#ifdef GXVK_LIST_TOKEN_MUTANTS
extern int g_list_token_mutant;
extern void (*g_leaf_hook)(int);
#define LEAF_MUTANT(n) (g_list_token_mutant == (n))
#define LEAF_HOOK(n) (g_leaf_hook ? g_leaf_hook(n) : void())
#else
#define LEAF_MUTANT(n) false
#define LEAF_HOOK(n) void()
#endif

namespace gxvk_lists {

// BBHOST_GXVK_LISTS's pool modes: 1 and 2 (stage 4b.1a's lookups, and their
// compare), splice (3) and splice-compare (4) (stage 4b.1b's commits),
// segments (5) and segments-compare (6) (stage 4b.2's); -1 unset (the homes
// decide: settle); 0 for anything else (off, or the census).
int pool_mode_from_env() {
    const char* e = std::getenv("BBHOST_GXVK_LISTS");
    if (!e || !*e) return -1;
    if (std::strcmp(e, "splice") == 0) return 3;
    if (std::strcmp(e, "splice-compare") == 0) return 4;
    if (std::strcmp(e, "segments") == 0) return 5;
    if (std::strcmp(e, "segments-compare") == 0) return 6;
    return (e[0] == '1' || e[0] == '2') && !e[1] ? e[0] - '0' : 0;
}

// Stage 4b.1a's pool (host/gxvk_lists.h): its threads, 0 when it is off or
// cannot run (with the switch unset: whether it may, once settled).
int pool_threads() {
    static const int n = [] {
        if (!pool_mode_from_env()) return 0;
        if (const char* t = std::getenv("BBHOST_GXVK_LIST_THREADS")) {
            const int k = std::atoi(t);
            return k < 0 ? 0 : k > 4 ? 4 : k;
        }
        return pool_threads_for(host_cpu_threads());
    }();
    return n;
}

const bool g_census = [] {
    const char* e = std::getenv("BBHOST_GXVK_LISTS");
    return e && std::strcmp(e, "census") == 0;
}();
const bool g_times = [] {
    const char* e = std::getenv("BBHOST_GXVK_LISTS_TIMES");
    return e && e[0] == '1';
}();
std::atomic<int> g_pool_mode{0};
std::atomic<int> g_list_token{0};

namespace detail {

Feed g_feed[kFeed];
std::atomic<std::uint64_t> g_feed_pos{0};
std::atomic<std::uint64_t> g_feed_next{0};
ListRec g_recs[kRecs];
std::atomic<std::uint64_t> g_rec_pos{0};
std::atomic<std::uint64_t> g_rec_none{0};
std::atomic<std::uint64_t> g_immediate{0};

DrawTime g_draw_times[kTimeSlots];

std::uint64_t feed_push(std::uint64_t id, std::uint32_t kind) {
    const std::uint64_t pos = g_feed_pos.fetch_add(1, std::memory_order_seq_cst);
    Feed& f = g_feed[pos & (kFeed - 1)];
    f.id.store(id, std::memory_order_relaxed);
    f.kind.store(kind, std::memory_order_relaxed);
    f.seq.store(pos + 1, std::memory_order_seq_cst);
    return pos;
}

// 4b.5: the list object's spans as its execution submits them (0x2abb730): pages of 64-byte spans from +0x8, a
// page's last slot (+0x18, the spans a page holds) linking the next, the last page's count at +0x1c; each span a
// command buffer's header whose range is [+0x0, +0x0 + (+0x10 - +0x0) as 32 bits). Empty ones are not submitted.
std::uint64_t rd64(std::uint64_t va) {
    std::uint64_t v;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va)), 8);
    return v;
}
std::uint32_t rd32(std::uint64_t va) {
    std::uint32_t v;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va)), 4);
    return v;
}
std::uint32_t list_spans(std::uint64_t list, std::uint64_t* va, std::uint32_t* bytes, std::uint32_t most) {
    const std::uint64_t per = rd32(list + 0x18);
    std::uint32_t n = 0;
    std::uint64_t page = rd64(list + 8);
    for (int pages = 0; page && pages < 64; ++pages) {
        const std::uint64_t next = rd64(page + (per << 6));
        const std::uint64_t count = next ? per : rd32(list + 0x1c);
        for (std::uint64_t k = 0; k < count; ++k) {
            const std::uint64_t span = page + (k << 6);
            const std::uint64_t at = rd64(span);
            const std::uint32_t b = rd32(span + 0x10) - static_cast<std::uint32_t>(at);
            if (!b) continue;
            if (n < most) {
                va[n] = at;
                bytes[n] = b;
            }
            ++n;
        }
        page = next;
    }
    return n;
}
void spans_of(std::uint64_t list, ListRec& r) {
    const std::uint32_t n = list_spans(list, r.span_va, r.span_bytes, kRecSpans);
    r.nspans = n > kRecSpans ? kRecSpans + 1 : n;
}

void list_closed(CtxSlot& s, std::uint64_t list) {
    const std::uint32_t open = s.open.exchange(0, std::memory_order_acq_rel);
    // 4b.5: a record that filled leaves the list under way with draws in another record; its finish clears that.
    const std::uint32_t partial = list ? s.partial.exchange(0, std::memory_order_relaxed) : (s.partial.store(1, std::memory_order_relaxed), 1u);
    if (!open || open > kRecs) return;  // none (or none to be had for this list: kRecs + 1)
    ListRec& r = g_recs[open - 1];
    r.list = list;
    r.nspans = 0;
    r.seq = 0;
    r.whole = false;
    if (list > 1 && g_list_token.load(std::memory_order_relaxed)) {
        r.whole = !partial;
        r.seq = s.token_seq.load(std::memory_order_relaxed);
        spans_of(list, r);
    }
    if (g_times) {
        const std::uint64_t now = __rdtsc();
        const std::uint32_t n = r.n < kRecMost ? r.n : kRecMost;
        for (std::uint32_t k = 0; k < n; ++k) g_draw_times[r.id[k] & (kTimeSlots - 1)].closed.store(now, std::memory_order_relaxed);
    }
    r.state.store(kRecClosed, std::memory_order_release);
    feed_push(open - 1, kFeedList);
}

CtxSlot g_ctx[kCtxSlots];
std::atomic<std::uint64_t> g_ctx_full{0};
ListSlot g_list_map[kListSlots];
TokenSlot g_token_map[kListSlots];
std::atomic<std::uint32_t> g_token_seq{0};
FinishRec g_finish[kRing];
ExecRec g_exec[kRing];
std::atomic<std::uint64_t> g_finish_pos{0}, g_exec_pos{0};
std::atomic<std::uint64_t> g_exec_unknown{0};
ExecSlot g_exec_spans[kExecSlots];
std::atomic<std::uint64_t> g_exec_published{0}, g_exec_busy{0}, g_exec_overwritten{0}, g_exec_taken{0}, g_exec_torn{0}, g_exec_stale{0};

// The slot of context `ctx` (open addressing by its address), claimed at the
// first sight; null when the probe finds no room (counted).
CtxSlot* ctx_slot(std::uint64_t ctx) {
    const std::uint32_t h = static_cast<std::uint32_t>(((ctx >> 4) * 0x9e3779b97f4a7c15ull) >> 54);
    for (std::uint32_t k = 0; k < 32; ++k) {
        CtxSlot& s = g_ctx[(h + k) & (kCtxSlots - 1)];
        std::uint64_t v = s.ctx.load(std::memory_order_acquire);
        if (v == ctx) return &s;
        if (v == 0) {
            if (s.ctx.compare_exchange_strong(v, ctx, std::memory_order_acq_rel) || v == ctx) return &s;
        }
    }
    g_ctx_full.fetch_add(1, std::memory_order_relaxed);
    return nullptr;
}

}  // namespace detail

using namespace detail;

void finished(std::uint64_t ctx, std::uint64_t list) {
    if (segments()) {
        // Stage 4b.2: the list's draws, in its context's open record, to the pool.
        if (CtxSlot* s = ctx_slot(ctx)) list_closed(*s, list ? list : 1);
    }
    if (!g_census) return;
    CtxSlot* s = ctx_slot(ctx);
    if (!s) return;
    const std::uint32_t seq = s->finishes.fetch_add(1, std::memory_order_acq_rel) + 1;
    const std::uint32_t tokens = s->tokens.exchange(0, std::memory_order_acq_rel);
    // The list object's last finish, for its execution to name.
    ListSlot& m = g_list_map[((list >> 4) * 0x9e3779b97f4a7c15ull) >> 52 & (kListSlots - 1)];
    m.seq.store(0, std::memory_order_relaxed);
    m.list.store(list, std::memory_order_relaxed);
    m.ctx.store(ctx, std::memory_order_relaxed);
    m.seq.store(seq, std::memory_order_release);
    const std::uint64_t pos = g_finish_pos.fetch_add(1, std::memory_order_relaxed);
    FinishRec& r = g_finish[pos & (kRing - 1)];
    r.ctx = ctx;
    r.list = list;
    r.tsc = __rdtsc();
    r.seq = seq;
    r.tokens = tokens;
    r.done.store(pos + 1, std::memory_order_release);
}

void executed(std::uint64_t list, std::uint32_t index, std::uint32_t count) {
    if (!g_census) return;
    const ListSlot& m = g_list_map[((list >> 4) * 0x9e3779b97f4a7c15ull) >> 52 & (kListSlots - 1)];
    const std::uint32_t seq = m.seq.load(std::memory_order_acquire);
    const std::uint64_t ctx = m.ctx.load(std::memory_order_relaxed);
    const bool known = seq && m.list.load(std::memory_order_relaxed) == list;
    if (!known) g_exec_unknown.fetch_add(1, std::memory_order_relaxed);
    const std::uint64_t pos = g_exec_pos.fetch_add(1, std::memory_order_relaxed);
    ExecRec& r = g_exec[pos & (kRing - 1)];
    r.list = list;
    r.ctx = known ? ctx : 0;
    r.tsc = __rdtsc();
    r.seq = known ? seq : 0;
    r.index = index;
    r.count = count;
    r.done.store(pos + 1, std::memory_order_release);
}

void token_seq_next(std::uint64_t ctx, std::uint64_t list, bool ok) {
    std::uint32_t seq = 0;
    if (ok) {
        seq = g_token_seq.fetch_add(1, std::memory_order_relaxed) + 1;
        if (!seq) seq = g_token_seq.fetch_add(1, std::memory_order_relaxed) + 1;  // (0 is none)
    }
    TokenSlot& t = g_token_map[((list >> 4) * 0x9e3779b97f4a7c15ull) >> 52 & (kListSlots - 1)];
    t.seq.store(0, std::memory_order_relaxed);
    t.list.store(list, std::memory_order_relaxed);
    t.seq.store(seq, std::memory_order_release);
    if (CtxSlot* s = ok ? ctx_slot(ctx) : nullptr) s->token_seq.store(seq, std::memory_order_relaxed);
}

std::uint32_t token_seq_of(std::uint64_t list) {
    const TokenSlot& t = g_token_map[((list >> 4) * 0x9e3779b97f4a7c15ull) >> 52 & (kListSlots - 1)];
    const std::uint32_t seq = t.seq.load(std::memory_order_acquire);
    return t.list.load(std::memory_order_relaxed) == list ? seq : 0;
}

std::uint32_t list_executed(std::uint64_t list, std::uint32_t seq) {
    std::uint64_t va[kExecSpans];
    std::uint32_t bytes[kExecSpans];
    const std::uint32_t n = list_spans(list, va, bytes, kExecSpans);
    if (!n) return 0;
    const std::uint32_t kept = n < kExecSpans ? n : kExecSpans;
    ExecSlot& e = exec_slot(va[0]);
    // The slot's one writer: its version made odd (from even), or nothing published - another leaf is writing it.
    std::uint32_t v = e.ver.load(std::memory_order_relaxed);
    if (!LEAF_MUTANT(8)) {
        if ((v & 1) || !e.ver.compare_exchange_strong(v, v + 1, std::memory_order_acquire, std::memory_order_relaxed)) {
            g_exec_busy.fetch_add(1, std::memory_order_relaxed);
            return n > kExecSpans ? kExecSpans + 1 : n;
        }
        std::atomic_thread_fence(std::memory_order_release);  // the odd version seen before any field below
    }
    LEAF_HOOK(1);
    if (e.key.load(std::memory_order_relaxed)) g_exec_overwritten.fetch_add(1, std::memory_order_relaxed);
    e.key.store(0, std::memory_order_relaxed);
    e.list.store(list, std::memory_order_relaxed);
    e.seq.store(seq, std::memory_order_relaxed);
    LEAF_HOOK(2);
    e.n.store(n > kExecSpans ? kExecSpans + 1 : n, std::memory_order_relaxed);
    for (std::uint32_t j = 0; j < kept; ++j) {
        e.span_va[j].store(va[j], std::memory_order_relaxed);
        e.span_bytes[j].store(bytes[j], std::memory_order_relaxed);
    }
    e.key.store(va[0], std::memory_order_relaxed);
    LEAF_HOOK(3);
    e.ver.store(v + 2, std::memory_order_release);
    g_exec_published.fetch_add(1, std::memory_order_relaxed);
    return n > kExecSpans ? kExecSpans + 1 : n;
}

bool exec_spans_take(std::uint64_t va, std::uint64_t bytes, ExecSpans* out) {
    ExecSlot& e = exec_slot(va);
    if (e.key.load(std::memory_order_relaxed) != va) return false;  // (most ranges: no list's first span)
    const std::uint32_t v = e.ver.load(std::memory_order_acquire);
    if (v & 1) {
        g_exec_torn.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    out->list = e.list.load(std::memory_order_relaxed);
    out->seq = e.seq.load(std::memory_order_relaxed);
    out->n = e.n.load(std::memory_order_relaxed);
    LEAF_HOOK(4);
    const std::uint32_t kept = out->n < kExecSpans ? out->n : kExecSpans;
    for (std::uint32_t j = 0; j < kept; ++j) {
        out->span_va[j] = e.span_va[j].load(std::memory_order_relaxed);
        out->span_bytes[j] = e.span_bytes[j].load(std::memory_order_relaxed);
    }
    const std::uint64_t key = e.key.load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    if ((e.ver.load(std::memory_order_relaxed) != v && !LEAF_MUTANT(7)) || key != va || !kept || out->span_va[0] != va) {
        g_exec_torn.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (out->span_bytes[0] != bytes) {  // another range at that address: an entry no submission took
        g_exec_stale.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    // Taken once: the key cleared only while it is still there - what was read above is whole (the version held across
    // it); a leaf that began the slot again since cleared the key first, and its publication is its own.
    std::uint64_t expect = va;
    if (!LEAF_MUTANT(9) && !e.key.compare_exchange_strong(expect, 0, std::memory_order_relaxed)) {
        g_exec_torn.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    g_exec_taken.fetch_add(1, std::memory_order_relaxed);
    return true;
}

ExecCounts exec_counts() {
    return {g_exec_published.load(std::memory_order_relaxed), g_exec_busy.load(std::memory_order_relaxed),
            g_exec_overwritten.load(std::memory_order_relaxed), g_exec_taken.load(std::memory_order_relaxed),
            g_exec_torn.load(std::memory_order_relaxed), g_exec_stale.load(std::memory_order_relaxed)};
}

void immediate_context(std::uint64_t ctx) {
    if (g_immediate.load(std::memory_order_relaxed) != ctx) g_immediate.store(ctx, std::memory_order_relaxed);
}

std::uint32_t draw_recorded(std::uint64_t ctx) {
    CtxSlot* s = ctx_slot(ctx);
    if (!s) return 0;
    s->tokens.fetch_add(1, std::memory_order_relaxed);
    return s->finishes.load(std::memory_order_acquire) + 1;
}

}  // namespace gxvk_lists
