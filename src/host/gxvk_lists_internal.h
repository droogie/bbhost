// Stage 4's census (host/gxvk_lists.h): what its leaf half writes and its
// host half reads.
#pragma once

#include <atomic>
#include <cstdint>

#include "host/gxvk_lists.h"  // kExecSpans

namespace gxvk_lists {
// BBHOST_GXVK_LISTS as given: the pool mode it asks for, -1 unset.
int pool_mode_from_env();
}  // namespace gxvk_lists

namespace gxvk_lists::detail {

// A GX context: its finished lists so far, and the GX-native draw tokens
// recorded on it since its last finish; with stage 4b.2's segments, the list
// record its draws go into (its index plus one, 0: none open).
struct CtxSlot {
    std::atomic<std::uint64_t> ctx{0};
    std::atomic<std::uint32_t> finishes{0};
    std::atomic<std::uint32_t> tokens{0};
    std::atomic<std::uint32_t> open{0};
    // 4b.5: a record of the list under way filled and was closed as it was (its draws go on in another record).
    std::atomic<std::uint32_t> partial{0};
    // 4b.5: the finish sequence of the list this context finished last (token_seq_next), for its record.
    std::atomic<std::uint32_t> token_seq{0};
};
CtxSlot* ctx_slot(std::uint64_t ctx);
constexpr std::uint32_t kCtxSlots = 1024;
extern CtxSlot g_ctx[kCtxSlots];
extern std::atomic<std::uint64_t> g_ctx_full;

// A list object's last finish: which context finished it, as its seq-th.
struct ListSlot {
    std::atomic<std::uint64_t> list{0};
    std::atomic<std::uint64_t> ctx{0};
    std::atomic<std::uint32_t> seq{0};
};
constexpr std::uint32_t kListSlots = 4096;
extern ListSlot g_list_map[kListSlots];

// 4b.5: each list object's latest recording, by its finish's sequence (a count over every finish; 0 none known): what
// its execution's list token names, so a program built from an earlier recording of the same object is never taken
// for a later one. Written at every FinishCommandList (a failed one too: 0), read at the execution. Leaf-safe.
struct TokenSlot {
    std::atomic<std::uint64_t> list{0};
    std::atomic<std::uint32_t> seq{0};
};
extern TokenSlot g_token_map[kListSlots];
extern std::atomic<std::uint32_t> g_token_seq;

// The rings the leaves write: a record is written once `done` is its place
// plus one.
struct FinishRec {
    std::uint64_t ctx, list, tsc;
    std::uint32_t seq, tokens;
    std::atomic<std::uint64_t> done{0};
};
struct ExecRec {
    std::uint64_t list, ctx, tsc;
    std::uint32_t seq, index, count, pad;
    std::atomic<std::uint64_t> done{0};
};
constexpr std::uint64_t kRing = 1u << 16;
extern FinishRec g_finish[kRing];
extern ExecRec g_exec[kRing];
extern std::atomic<std::uint64_t> g_finish_pos, g_exec_pos;
extern std::atomic<std::uint64_t> g_exec_unknown;

// ---- Stage 4b.1a-4b.2's pool feed (host/gxvk_lists_pool.cpp takes from it) ----
// The recording threads put each stored draw's token id on it (draw_stored), and
// with the segments each list record a context closed (FinishCommandList's leaf,
// after the list's draws: list_closed). An entry is written once `seq` is its
// place plus one. Leaf-safe: atomics only.
enum FeedKind : std::uint32_t { kFeedDraw = 0, kFeedList = 1 };
struct Feed {
    std::atomic<std::uint64_t> seq{0};
    std::atomic<std::uint64_t> id{0};  // a draw's token id, or a list record's index
    std::atomic<std::uint32_t> kind{kFeedDraw};
};
constexpr std::uint64_t kFeed = 1u << 15;
extern Feed g_feed[kFeed];
extern std::atomic<std::uint64_t> g_feed_pos;   // the recording threads' next place
extern std::atomic<std::uint64_t> g_feed_next;  // the pool's next place
std::uint64_t feed_push(std::uint64_t id, std::uint32_t kind);  // its place

// BBHOST_GXVK_LISTS_TIMES (host/gxvk_lists.h times): a stored draw's times by
// its token slot (the id's low bits, as the commits' records): the draw's id,
// when it was stored (rdtsc), its place in the feed, and when its list record
// closed (FinishCommandList's leaf). Written by the recording threads, read by
// the command processor at the token; a diagnostic, so relaxed throughout.
struct DrawTime {
    std::atomic<std::uint64_t> id{0}, stored{0}, feed{0}, closed{0};
};
constexpr std::uint64_t kTimeSlots = 16384;
extern DrawTime g_draw_times[kTimeSlots];

// ---- Stage 4b.2: the draws of a list as a context recorded them ----
// A context's open record takes each draw the recording thread stored on it,
// in order (a deferred context is one thread's at a time: one writer); the
// list's FinishCommandList closes it and feeds it to the pool, which cuts it
// into segments. A record that fills is closed as it is (its list goes on in a
// new one). States: free, open (the context's), closed (fed), the pool's.
enum RecState : std::uint32_t { kRecFree, kRecOpen, kRecClosed, kRecPool };
constexpr std::uint32_t kRecMost = 256;   // draws a record holds
constexpr std::uint32_t kRecs = 1024;     // records in the ring (~30 lists a flip)
constexpr std::uint32_t kRecSpans = 16;   // a list's spans a record keeps (4b.5)
struct ListRec {
    std::atomic<std::uint32_t> state{kRecFree};
    std::uint32_t n = 0;
    std::uint64_t ctx = 0, list = 0;     // list: 0 while open, or for a record closed full
    std::uint64_t id[kRecMost];          // the draws' token ids
    std::uint64_t va[kRecMost];          // and where each token lies in the context's command buffer
    // 4b.5 (the list tokens, host/gxvk_list_token.h): at the list's FinishCommandList, its spans as its execution submits them - each
    // [va, va + bytes), the empty ones left out - and whether every draw of the list is in this record (no record of
    // it filled before). nspans kRecSpans + 1: more than kept.
    std::uint32_t nspans = 0;
    std::uint32_t seq = 0;  // the finish's sequence (TokenSlot)
    bool whole = false;
    std::uint64_t span_va[kRecSpans];
    std::uint32_t span_bytes[kRecSpans];
};
extern ListRec g_recs[kRecs];
extern std::atomic<std::uint64_t> g_rec_pos;      // where the next record is looked for
extern std::atomic<std::uint64_t> g_rec_none;     // draws that found no free record
extern std::atomic<std::uint64_t> g_immediate;    // the immediate context (its draws go into no record)
// The context's open record closed and fed (its list `list`, 0 when it filled).
void list_closed(CtxSlot& s, std::uint64_t list);
// 4b.5 (list_executed): the executed lists by their first span's address, open to the submission that carries their
// spans. A slot's version is odd while a leaf fills it and even once it is published (a seqlock: the reader checks it
// before and after); `key` is the first span's address, 0 when none is there (taken, or never written). The fields are
// relaxed atomics, so a read that races a write is a stale or torn read the version tells, not a data race.
constexpr std::uint32_t kExecSlots = 1024;  // ~42 lists a flip, each taken within its submission (microseconds)
struct ExecSlot {
    std::atomic<std::uint32_t> ver{0};
    std::atomic<std::uint64_t> key{0};
    std::atomic<std::uint64_t> list{0};
    std::atomic<std::uint32_t> seq{0}, n{0};
    std::atomic<std::uint64_t> span_va[kExecSpans] = {};
    std::atomic<std::uint32_t> span_bytes[kExecSpans] = {};
};
extern ExecSlot g_exec_spans[kExecSlots];
inline ExecSlot& exec_slot(std::uint64_t va) { return g_exec_spans[((va >> 2) * 0x9e3779b97f4a7c15ull) >> 54 & (kExecSlots - 1)]; }
// A list object's spans as its execution submits them (0x2abb730), the empty ones left out: up to `most` into va/bytes;
// the count (more than `most`: all of them counted).
std::uint32_t list_spans(std::uint64_t list, std::uint64_t* va, std::uint32_t* bytes, std::uint32_t most);

}  // namespace gxvk_lists::detail
