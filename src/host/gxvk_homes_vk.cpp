// Stage 4b.3c: GX's constant buffers in device-local homes made at their
// creation, bound by handle (host/gxvk_homes.h).
//
// Two sides share the table here. GX's threads make a home as GX makes the
// buffer (host_gpu_home_made: an entry, a range of a pool block, the handle in
// the holder) and end it with the buffer (host_gpu_home_end); they take this
// file's lock (g_mu) for that alone, never the renderer's. The command
// processor (under the renderer's lock, g.mu) learns of both from a queue of
// events it drains before any lookup by address, fills a home at its first use,
// puts the copy-backs in place, binds homes by handle, answers the lookups by
// address, and takes an ended entry back once nothing still to be recorded can
// bind it.
#include "host/gxvk_homes.h"
#include "host/gxvk_homes_index.h"
#include "host/gxvk_homes_settle.h"

#include "core/portable.h"
#include "engine/frame_rate.h"
#include "hle/modules.h"
#include "host/cb_capture.h"
#include "host/gpu_internal.h"
#include "host/gxvk.h"
#include "host/gxvk_lists.h"
#include "host/home_bytes.h"
#include "host/list_resolve.h"
#include "host/memory_policy.h"
#include "log.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace gpu {

namespace {

using ull = unsigned long long;
using namespace gxvk_homes;

enum State : std::uint32_t { kFree = kHomeFree, kLive = kHomeLive, kEnded = kHomeEnded, kMapped = kHomeMapped };  // (splice_holds reads them)

// The pool: blocks of device-local memory (kBlockBytes: host/gxvk_homes.h),
// cut into ranges by size class, each class with its free list; a block is
// carved from its start as the classes need more. Blocks stay for the session.
// The classes are 256-byte steps up to 4 KiB - a world's ~54,000 constant
// buffers average ~800 bytes, which powers of two rounded up by half again -
// then 8, 16, 32 and 64 KiB.
constexpr int kSmallClasses = 16, kClasses = kSmallClasses + 4;
int class_of(std::uint32_t bytes) {
    if (bytes <= 4096) return static_cast<int>((std::max<std::uint32_t>(bytes, 1) + 255) / 256) - 1;
    int c = kSmallClasses;
    while (c + 1 < kClasses && (VkDeviceSize{4096} << (c - kSmallClasses + 1)) < bytes) ++c;
    return c;
}
VkDeviceSize class_bytes(int c) { return c < kSmallClasses ? VkDeviceSize(c + 1) * 256 : VkDeviceSize{4096} << (c - kSmallClasses + 1); }

struct Home {
    std::atomic<std::uint32_t> word{0};  // generation << 8 | State
    std::atomic<std::uint8_t> end_why{0};
    // Written by the thread that makes it, before its word.
    std::uint64_t holder = 0, memory = 0;
    std::uint32_t bytes = 0;
    std::uint8_t cls = 0;
    std::int32_t block = -1;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceAddress address = 0;
    std::uint8_t* map = nullptr;  // a home in host memory: its bytes as the CPU writes them (its fill); device-local: null
    // Whether its fill is recorded: written by the command processor (under g.mu) with release, read with acquire -
    // also by stage 4b's pool, whose list-mode binding (homes_bind_locked) runs outside g.mu and leaves a home not
    // filled yet to the command processor's draw in order.
    std::atomic<bool> filled{false};
    // Copies into it still to be put in place: changed under g.mu alone (by the command processor, or a guest thread's
    // catch-up holding it), read by stage 4b's pool too, whose list-mode binding falls to the draw in order on one
    // pending - and whose splice asks again on the command processor (homes_splice_ok), so a commit made before a copy
    // came is drawn in order too.
    std::atomic<std::uint32_t> pending{0};
    // The command processor's (under g.mu).
    bool indexed = false;      // in the index by address
    bool end_queued = false;   // on its way to being taken back
    std::uint32_t pend_at = 0;      // ... the newest one's place in the pending list, valid in pend_epoch's batch
    std::uint64_t pend_epoch = 0;
    std::uint8_t* mirror = nullptr;  // compare: what the home holds at this point of the walk
    // Something may have written it since its fill - a copy put into it, a capture to settle, a binding by address for
    // a GPU access that may write (homes_holding_locked's callers but a read's) - so its bytes may not be its memory's.
    // A home with none holds what its memory does (the fill took them; the CPU's maps and a GPU access across its edge
    // end it first), so a read of guest memory across its edge reads it as the home would (homes_read_locked).
    // Relaxed: the command processor's, and a pool thread's binding by address (pool_holding).
    std::atomic<bool> differs{false};
    // Settled homes (BBHOST_GXVK_HOMES_FLUSH=cpu, host/gxvk_homes_settle.h): the newest copy-back's capture until the CPU
    // copies it in, and what in flight reads or writes the home's own bytes. While its capture is set the home counts a
    // copy pending (`pending`): stage 4b's pool, which reads no capture, draws it in order.
    Settle settle;
    // Copies waiting until read (BBHOST_GXVK_HOMES_WAIT): the newest recording (+1) whose walk read or wrote the
    // home's own bytes - a binding by handle or address, a spliced segment's, a copy back - and the newest with a copy
    // into it in order; its copy waiting, at g_hoist[hz_at] while hz_has. hz_read atomic: a run part's
    // binding (BBHOST_RUN_COMMIT, while the command processor waits at its fork) stamps it too, several at once.
    std::atomic<std::uint64_t> hz_read{0};
    std::uint64_t hz_order = 0;
    std::uint32_t hz_at = 0;
    bool hz_has = false;
    // =check: what the walk's order has the home hold (cp) and what the GPU will hold at this point (gpu), on the CPU.
    std::uint8_t* hz_cp = nullptr;
    std::uint8_t* hz_gpu = nullptr;
    std::uint64_t hz_mem = 0;  // ...made for the home at this memory, of hz_bytes
    std::uint32_t hz_bytes = 0;
    // The bytes of a home of 4 KiB at most as the walk has them, for the CPU (host/home_bytes.h; under g.mesh_runs).
    home_bytes::Kept kept;
};
// [dst, +bytes) of home e are now `from`'s (null: what was written cannot be read here).
void kept_change(Home& e, std::uint64_t dst, const void* from, std::uint64_t bytes) {
    if (g.mesh_runs)
        home_bytes::change(e.kept, e.bytes, static_cast<std::uint32_t>(dst - e.memory), from, static_cast<std::uint32_t>(bytes), hle_video_flip_count());
}
inline std::uint32_t state_of(std::uint32_t w) { return w & 0xff; }
inline std::uint32_t gen_of(std::uint32_t w) { return (w >> 8) & 0xff; }
// A home's pending copies: written under g.mu only (one writer at a time: a load and a store), anyone's to read.
inline std::uint32_t pending_of(const Home& e) { return e.pending.load(std::memory_order_acquire); }
inline void pending_add(Home& e, int d) {
    const std::uint32_t n = e.pending.load(std::memory_order_relaxed);
    e.pending.store(d > 0 ? n + 1 : n ? n - 1 : 0, std::memory_order_release);
}
// A pool thread's list-mode draw (stage 4b.1b's lists_commit), beside the command processor without the renderer's
// lock: it reads the index's published lists (HomeIndex::read_meets) and changes nothing here. (A run part's draw -
// BBHOST_RUN_COMMIT - runs while the command processor holds the lock at its fork: it reads the index itself.)
inline bool pool_draw() { return list_resolve::parts() && t_run_draw && t_run_draw->list; }

constexpr std::uint32_t kChunkBits = 12, kChunks = 1u << (kIndexBits - kChunkBits);
std::atomic<Home*> g_chunks[kChunks] = {};
Home* home_at(std::uint32_t index) {
    if (index > kIndexMask) return nullptr;
    Home* c = g_chunks[index >> kChunkBits].load(std::memory_order_acquire);
    return c ? &c[index & ((1u << kChunkBits) - 1)] : nullptr;
}

// GX's threads and the command processor: the table's growth and free
// indices, the pool's blocks and free lists, the events. Never the renderer's
// lock inside it.
std::mutex g_mu;
std::uint32_t g_next = 0;
std::vector<std::uint32_t> g_free_index;
struct Block {
    DevBuffer buf;
    VkDeviceSize carved = 0;
};
std::vector<Block> g_blocks;
std::vector<std::pair<std::int32_t, VkDeviceSize>> g_class_free[kClasses];

// The homes' memory policy (host/gxvk_homes.h MemoryPolicy): written once by homes_decide before g_made is set, read
// without a lock after it; and what each kind's homes hold against their line.
MemoryPolicy g_policy;
constexpr int kKindCount = static_cast<int>(Kind::kKinds);
std::atomic<std::uint64_t> g_kind_held[kKindCount] = {}, g_kind_peak[kKindCount] = {};
std::atomic<std::uint64_t> g_blocks_host{0};  // blocks made in host memory (the rest device-local)
std::atomic<std::uint64_t> g_fills_cpu{0};    // fills written by the CPU into a home in host memory
// Events for the command processor's index, in the order GX's threads made
// them: a home made, a home ended, a range covered (unmapped, or given to a new
// resource - the homes over it end, whatever the registry saw of their buffers).
struct Event {
    enum Kind : std::uint8_t { kMade, kEnd, kCovered } kind;
    std::uint8_t why = 0;  // kCovered: gxvk_homes::End
    std::uint32_t index = 0;
    std::uint64_t va = 0, bytes = 0;
};
std::vector<Event> g_events;
std::atomic<std::uint64_t> g_ev_n{0};

// Counters.
std::atomic<std::uint64_t> g_made_n{0}, g_made_bytes{0}, g_no_home[kNoHomes] = {}, g_ended[kEnds] = {}, g_blocks_made{0},
    g_blocks_refused{0};
std::atomic<std::uint64_t> g_bound{0}, g_bound_pending{0}, g_bound_addr{0}, g_bound_ended{0}, g_fall[kFalls] = {}, g_fills{0},
    g_fill_skipped{0}, g_copies_in{0}, g_copies_now{0}, g_copies_staged{0}, g_copies_refused{0}, g_flushes{0}, g_flushes_shared{0}, g_flush_copies{0},
    g_flush_overwritten{0}, g_syncs{0}, g_sync_walk{0}, g_sync_edge{0}, g_sync_map{0}, g_taken_back{0}, g_ranges_freed{0},
    g_cmp_same{0}, g_cmp_diff{0}, g_cmp_none{0}, g_cmp_gpu{0}, g_bound_past{0}, g_cmp_past{0}, g_copies_replaced{0}, g_bound_flushed{0},
    g_addr_pending{0}, g_cmp_run_part{0};
// The pool's list-mode draws' ranges read inside a home by address (each noted for the splice), and those the splice
// found changed - a copy pending into the home, or the home ended or made again - and drew in order.
std::atomic<std::uint64_t> g_pool_addr{0}, g_splice_addr_fell{0}, g_splice_addr_pending{0};
// Settled homes: copy-backs taken as captures to settle, settled by the CPU (and their bytes), bindings of a capture by
// handle and by address, captures put in place on the GPU instead (a binding past the capture's bytes, a copy back to
// guest memory, a copy the captures missed, a GPU copy pending into the home first), dropped with their homes taken back;
// =compare's check of what a settled home holds.
std::atomic<std::uint64_t> g_settle_in{0}, g_settled{0}, g_settled_bytes{0}, g_bound_settling{0}, g_addr_settling{0}, g_unsettled{0},
    g_settle_dropped{0}, g_settle_gpu_first{0}, g_cmp_settled_same{0}, g_cmp_settled_diff{0}, g_cmp_settled_gpu{0};
std::atomic<int> g_cmp_settled_logged{0};
std::atomic<int> g_cmp_logged{0};

// ---- The command processor's (under g.mu) ----

std::uint64_t g_ev_seen = 0;
// The live homes by memory, a page filter in front (host/gxvk_homes_index.h).
HomeIndex g_ix;

struct Ending {
    std::uint32_t index;
    std::uint64_t flip;  // taken back at this flip
};
std::deque<Ending> g_ending;
struct Dead {
    std::uint64_t serial;  // free once this recording has completed
    std::int32_t block;
    VkDeviceSize offset;
    std::uint8_t cls;
    std::uint32_t index;
};
std::deque<Dead> g_dead;
constexpr std::uint64_t kEndFlips = 8;

// Copies into homes still to be put in place, oldest first, and by destination.
struct Pending {
    std::uint64_t dst = 0, bytes = 0;
    VkBuffer src = VK_NULL_HANDLE;
    VkDeviceSize src_off = 0;
    VkBuffer to = VK_NULL_HANDLE;
    VkDeviceSize to_off = 0;
    std::uint32_t index = 0;
    const void* map = nullptr;  // BBHOST_GXVK_HOMES_WAIT=check: the source's bytes on the CPU
};
std::vector<Pending> g_pending;
std::uint64_t g_pend_lo = ~0ull, g_pend_hi = 0;
// The same by destination, for the lookups by address (a vertex record, a constant buffer without a handle, any
// binding copy_version_lookup_locked is asked about): a binary search, not a walk of the list - homes lie all over
// GX's heaps, so the pending copies' bounds take in nearly every binding (OY: 16% of vertex records have no handle).
std::vector<std::pair<std::uint64_t, std::uint32_t>> g_pend_sorted;  // (dst, index into g_pending), by dst
std::uint64_t g_pend_maxlen = 0;
std::vector<VkBuffer> g_pend_bufs;  // the buffers the pending copies read or write (a few): a transfer's test
std::uint64_t g_pend_epoch = 1;  // moves at each flush: a home's pend_at is good in its own batch only
bool g_pend_overlap = false;     // two pending copies may share bytes: the flush keeps the newest's bytes

// Settled homes (BBHOST_GXVK_HOMES_FLUSH=cpu, host/gxvk_homes_settle.h): the homes with a capture to settle, the captures'
// ring (gpu.cpp makes it: its buffer and device address bind a capture), and whether the policy settles (homes in host
// memory: decided once, with the device). A home with its capture set has no GPU copy pending into it in g_pending: a
// copy into it the captures missed puts the capture in place on the GPU first (unsettle_locked), and a copy-back finding
// such a copy pending goes on the GPU after it (homes_settle_in_locked).
SettleList g_settle;
VkBuffer g_ring_buf = VK_NULL_HANDLE;
VkDeviceAddress g_ring_addr = 0;
bool g_ring_cached = false;  // it lies in host-cached memory
std::atomic<bool> g_settle_policy{false};
// Whether copy-backs are settled now: the policy, with the pool's segments off - its list-mode draws read no capture, and
// a commit made before a copy-back would bind the home's old bytes at its splice.
inline bool settle_on() { return g_settle_policy.load(std::memory_order_relaxed) && !gxvk_lists::splice(); }

void index_erase(std::uint32_t index, Home& e) {
    g_ix.erase(index, e.memory);
    e.indexed = false;
}

// The index's answer for [va, va + bytes), kept per thread while the regions the range spans stand (HomeIndex::
// region_stamp): a vertex record without a handle asks it three times a draw (the straddle test, locate's two), and the
// same records draw after draw - about 2,000 a flip, where the index changes ~8 times a flip somewhere. Until 2026-11-15
// the memo held 64 answers kept while the whole index stood, so nearly every vertex record walked the map: on a Steam
// Deck with the homes bound that was 1.5 ms of the command processor a flip (twin_candidate_straddles, twin_covers_locked)
// - every vertex record goes by address there. The memo is asked first: the page filter's own "no" walks up to 63 hashed
// pages of a 2 MiB table for a vertex range (cache misses each on a Deck), and it is as good as the memo's while the
// range's regions stand (the filter is the index's). Since the index answers from its pages' bits and lists (HomeIndex::
// exact: a load per 64 pages, the lists of the pages a home touches), the regions and the memo answer only what those
// do not reach (a range or a home past the 40-bit space).
struct MeetMemo {
    std::uint64_t va = ~0ull, bytes = 0, stamp = ~0ull;
    bool hit = false;
    HomeIndex::Hit h;
};
constexpr std::uint32_t kMeetMemo = 4096;
thread_local MeetMemo t_meet[kMeetMemo];
bool ix_meets(std::uint64_t va, std::uint64_t bytes, HomeIndex::Hit* out) {
    if (g_ix.exact(va, bytes)) return g_ix.meets(va, bytes, out);  // the pages' bits and lists: exact, no memo
    if (g_ix.region_empty(va, bytes)) return false;  // no home in the range's regions: a vertex range's usual answer
    const std::uint64_t key = (((va >> 4) ^ (va >> 16)) * 0x9e3779b97f4a7c15ull) ^ bytes;
    MeetMemo& m = t_meet[(key ^ (key >> 29)) & (kMeetMemo - 1)];
    const std::uint64_t stamp = g_ix.region_stamp(va, bytes);
    if (m.va != va || m.bytes != bytes || m.stamp != stamp) {
        m.hit = g_ix.meets(va, bytes, &m.h);  // (meets asks the page filter first)
        m.va = va;
        m.bytes = bytes;
        m.stamp = stamp;
    }
    if (m.hit && out) *out = m.h;
    return m.hit;
}

// The homes meeting the last range this thread asked about (host/gxvk_homes_index.h RangeMemo): homes_holding_locked,
// homes_meet_locked and homes_straddle_locked answer a range inside it at once - no drain, no lookup - while the index
// and its events stand. On a Steam Deck with the homes bound the four or five lookups of each vertex record took
// 0.5-0.6 ms of the command processor a flip after the index answered from its pages' bits, about 20 ns each, most of
// it the first load of the bits and the drain's check; with only "none" kept (2026-11-15), the records whose extent
// runs on into a home still asked the index at every test, 0.15 ms a flip at Old Yharnam.
// The command processor's alone (or a thread holding its lock): a run part's draw reads no g_ev_seen (drain_locked),
// and asks the index as the fork left it.
thread_local RangeMemo t_range;
// A vertex record's lookups (BBHOST_GXVK_HOMES_RECORDS, a measurement's switch, bits; unset 3): 1, by its whole extent -
// the vertex branch asks about each element's range, and an interleaved record's later elements run past the range the
// memo kept for the one before (the same count of records from an address a few bytes on): a collect for nearly every
// element (26 M a run where 31 M lookups were asked on a Steam Deck at 30 fps), where asked about the extent once its
// elements are the memo's; 2, a draw's later elements of a record whose extent meets no home answered without a lookup
// (render.cpp, gxvk_homes::ClearRecords); 4, compare - every memo's answer checked against a collect of the range asked
// alone (the homes meeting it, in order), counted.
enum : int { kRecordExtent = 1, kRecordClear = 2, kRecordCompare = 4 };
const int g_records = [] {
    const char* e = std::getenv("BBHOST_GXVK_HOMES_RECORDS");
    return e && *e >= '0' && *e <= '7' ? *e - '0' : kRecordExtent | kRecordClear;
}();
// Lookups the memo answered and collected, compare's answers the same and different.
std::atomic<std::uint64_t> g_range_memo{0}, g_range_collected{0}, g_range_cmp_same{0}, g_range_cmp_diff{0};
// Compare: the memo's homes meeting [va, va + bytes) against collect's for the range alone - all of them, in order, where
// the memo holds them all (`whole`), else its first. The index holds every event (drained, or none since the memo's).
void records_compare(std::uint64_t va, std::uint64_t bytes, bool whole) {
    HomeIndex::Hit want[RangeMemo::kMost];
    std::uint64_t upto = 0;
    const int n = g_ix.collect(va, bytes, want, RangeMemo::kMost, &upto);
    if (n < 0) return;
    int k = 0;
    bool same = true;
    for (int i = 0; i < t_range.n && same; ++i) {
        const HomeIndex::Hit& h = t_range.hit[i];
        if (h.memory + h.bytes <= va || h.memory >= va + bytes) continue;
        if (k >= n) {
            same = false;
            break;
        }
        same = want[k].index == h.index && want[k].memory == h.memory && want[k].bytes == h.bytes;
        ++k;
        if (!whole) break;  // (the first is what a memo short of the range answers)
    }
    if (same && whole) same = k == n && upto == va + bytes;
    if (same && !whole) same = (k > 0) == (n > 0);
    bump(same ? g_range_cmp_same : g_range_cmp_diff);
    static int logs = 0;
    if (!same && logs++ < 8)
        host_log("gxvk homes: records compare: 0x%llx + %llu: the memo [0x%llx, 0x%llx) %d homes, %s; collect %d homes, to 0x%llx",
                 static_cast<ull>(va), static_cast<ull>(bytes), static_cast<ull>(t_range.lo), static_cast<ull>(t_range.hi), t_range.n,
                 whole ? "whole" : "short", n, static_cast<ull>(upto));
}
void drain_locked();
// The first home meeting [va, va + bytes), as ix_meets answers (the one holding va, else the first starting inside it);
// `whole`: the memo holds every home meeting the range (RangeMemo::across can answer it). The index's homes are
// collected straight into the memo - over [lo, hi) where that holds the range (a vertex record's extent: its other
// elements' ranges lie inside it).
bool meets_kept(std::uint64_t va, std::uint64_t bytes, HomeIndex::Hit* out, bool* whole = nullptr, std::uint64_t lo = 0, std::uint64_t hi = 0) {
    if (run_part()) {
        if (whole) *whole = false;
        return ix_meets(va, bytes, out);
    }
    if (t_range.known(va, bytes, g_ix.version(), g_ev_n.load(std::memory_order_acquire))) {
        bump(g_range_memo);
        if (g_records & kRecordCompare) records_compare(va, bytes, true);
        if (whole) *whole = true;
        return t_range.meets(va, bytes, out);
    }
    drain_locked();
    if (!(g_records & kRecordExtent) || !(lo <= va && va + bytes <= hi && hi > lo)) {
        lo = va;
        hi = va + bytes;
    }
    std::uint64_t upto = 0;
    int n = g_ix.collect(lo, hi - lo, t_range.hit, RangeMemo::kMost, &upto);
    bump(g_range_collected);
    if (n >= 0 && upto < va + bytes && lo < va) {
        // The extent's first homes filled the memo short of the range (more than it keeps): the range's own, as before.
        n = g_ix.collect(va, bytes, t_range.hit, RangeMemo::kMost, &upto);
        lo = va;
    }
    if (n < 0) {  // (a range past the pages' reach)
        t_range.clear();
        if (whole) *whole = false;
        return ix_meets(va, bytes, out);
    }
    t_range.set(lo, upto - lo, g_ix.version(), g_ev_seen, n);  // (after the drain: the index holds every event to g_ev_seen)
    if (g_records & kRecordCompare) records_compare(va, bytes, upto >= va + bytes);
    if (whole) *whole = upto >= va + bytes;
    return t_range.meets(va, bytes, out);  // (the first of them: in address order, the range's first whatever `upto`)
}

// A live home whose range meets [va, va + bytes): the one at or below va, else the first above it.
Home* index_meets(std::uint64_t va, std::uint64_t bytes, std::uint32_t* out_index) {
    HomeIndex::Hit hit;
    if (!ix_meets(va, bytes, &hit)) return nullptr;
    if (out_index) *out_index = hit.index;
    return home_at(hit.index);
}

void end_locked(std::uint32_t index, Home& e, int why);

void drain_locked() {
    // Under g.mu only - the command processor, or a thread holding its lock (the texture-ahead thread's lookups): a
    // pool thread's list-mode draw changes nothing here (it reads the index's published lists), and a run part's draw
    // - BBHOST_RUN_COMMIT - reads the index as the fork left it (homes_settled_locked refused the fork while events were
    // waiting). Asked first, so neither reads g_ev_seen, which the command processor writes.
    if (run_part() || g_ev_n.load(std::memory_order_acquire) == g_ev_seen) return;
    std::vector<Event> events;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        events.swap(g_events);
        g_ev_seen = g_ev_n.load(std::memory_order_relaxed);
    }
    // The pool's threads see the index as these events leave it, or as it was (HomeIndex::Batch).
    const HomeIndex::Batch batch(g_ix);
    // The live homes meeting [va, +bytes) ended for `why` (their buffers' memory is another's now).
    const auto end_over = [](std::uint64_t va, std::uint64_t bytes, int why) {
        std::uint32_t oi = 0;
        while (Home* o = index_meets(va, bytes, &oi)) {
            std::uint32_t w = o->word.load(std::memory_order_acquire);
            if (state_of(w) == kLive && o->word.compare_exchange_strong(w, (w & ~0xffu) | kEnded, std::memory_order_acq_rel)) {
                o->end_why.store(static_cast<std::uint8_t>(why), std::memory_order_relaxed);
                g_ended[why].fetch_add(1, std::memory_order_relaxed);
            }
            end_locked(oi, *o, why);
        }
    };
    for (const Event& ev : events) {
        if (ev.kind == Event::kCovered) {
            end_over(ev.va, ev.bytes, ev.why);
        } else if (ev.kind == Event::kEnd) {
            if (Home* e = home_at(ev.index)) end_locked(ev.index, *e, e->end_why.load(std::memory_order_relaxed));
        } else {
            Home* e = home_at(ev.index);
            if (!e || state_of(e->word.load(std::memory_order_acquire)) != kLive || e->indexed) continue;
            end_over(e->memory, e->bytes, kEndReplaced);  // (an older home over its memory: its buffer's end unheard of)
            g_ix.insert(ev.index, e->memory, e->bytes);
            e->indexed = true;
        }
    }
}

void sync_one_locked(std::uint32_t index, Home& e);

// Out of the index; taken back some flips on (a draw recorded before the end may still bind it by handle). A home a
// Map handed its own memory to is copied back to it first (the CPU reads or writes it there from now on).
void end_locked(std::uint32_t index, Home& e, int why) {
    if (e.end_queued) return;  // (twice: its end event after a newer home over its memory ended it)
    if ((why == kEndCpuMapped || why == kEndEdge) && e.filled.load(std::memory_order_acquire)) sync_one_locked(index, e);
    index_erase(index, e);
    e.end_queued = true;
    g_ending.push_back({index, hle_video_flip_count() + kEndFlips});
}

void free_range(std::int32_t block, VkDeviceSize offset, std::uint8_t cls) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_class_free[cls].emplace_back(block, offset);
    homes_budget_give(Kind::kConstant, class_bytes(cls));
}

void recycle(std::uint32_t index) {
    Home* e = home_at(index);
    if (!e) return;
    delete[] e->mirror;
    e->mirror = nullptr;
    e->settle.reset();
    if (g.mesh_runs) home_bytes::start(e->kept);
    e->differs.store(false, std::memory_order_relaxed);
    e->filled.store(false, std::memory_order_relaxed);  // (made again, it is published by its word's release)
    e->pending.store(0, std::memory_order_relaxed);
    e->end_queued = false;
    e->indexed = false;
    std::lock_guard<std::mutex> lk(g_mu);
    const std::uint32_t gen = gen_of(e->word.load(std::memory_order_relaxed));
    e->word.store(((gen + 1) & 0xff) << 8 | kFree, std::memory_order_release);
    g_free_index.push_back(index);
}

// ---- Copies into homes and from them ----

// ---- Copy-backs waiting until their home is read (BBHOST_GXVK_HOMES_WAIT) ----
// Most copy-backs into a home are overwritten by its next one before anything reads the home (96% over six places on an
// RTX 4070 at 1080p): a copy-back waits, as the home's newest bytes, until a recording's walk reads the home - a binding
// by handle or address, a spliced segment's handle or address, a copy back to guest memory - and then goes into that
// recording's uploads, the command buffer that runs before its own work: behind the barrier that waits for every earlier
// submission's reads, ahead of the one before every later read. A newer copy-back before any read takes its place; one
// whose home ended unread is dropped. Its capture's ring piece is held while it waits, bound again at each submission;
// one whose piece is two or fewer pieces before its GX thread's writer needs it again, or that has waited kHzAgeFlips
// flips, goes in anyway. A copy-back into a home its recording has already read or copied into in order goes in order,
// as before, and puts a waiting one first, ahead of itself. No home waits on a pending copy, so the pool's segments and
// list-mode draws take it; every read still binds the home itself. Where the CPU settles the homes (an integrated GPU
// with the pool's segments off) it does nothing.
// BBHOST_GXVK_HOMES_WAIT=check: at every read of a home the bytes the GPU will hold there (a CPU model of the copies as
// recorded) against those the walk's order gives it, counted, the first differences logged. (0, the copies pending until
// the next pass's start, and first, each put first in its own recording without waiting, are gone.)
const bool g_hoist_check = [] {
    const char* e = std::getenv("BBHOST_GXVK_HOMES_WAIT");
    return e && std::strcmp(e, "check") == 0;
}();
inline bool hz_checks() { return g_hoist_check; }
constexpr std::uint64_t kHzAgeFlips = 4;
struct Hoist {
    VkBuffer src = VK_NULL_HANDLE;
    VkDeviceSize src_off = 0;
    const void* map = nullptr;  // the source's bytes on the CPU (=check)
    VkBuffer to = VK_NULL_HANDLE;
    VkDeviceSize to_off = 0;
    std::uint64_t bytes = 0, dst = 0;
    std::uint64_t made = 0;  // the recording (+1) it was made in
    std::uint64_t flip = 0;  // ...the flip then
    std::uint32_t index = 0, gen = 0;
    std::uint32_t piece = cb_capture::kNone;  // its capture's ring piece (kNone: another source - put first at once)
    bool force = false;    // into this recording's uploads whatever reads come
    bool applied = false;  // =check: in the model's GPU bytes already (at its first read, or forced)
};
std::vector<Hoist> g_hoist;  // waiting
thread_local std::uint32_t t_hz_piece = cb_capture::kNone;  // (homes_hz_piece: the copy-back's ring piece)
enum {
    kHzFirst, kHzReplaced, kHzOrderRead, kHzOrderSeen, kHzOrderBehind, kHzOrderRange, kHzOrderSource, kHzOrderNow,
    kHzSubs, kHzRecorded, kHzBegun,
    // =2's copies by why each went into a recording's uploads, or never did
    kHzNeedRead, kHzNeedOrder, kHzNeedAged, kHzNeedOnce, kHzNeedRing, kHzDropEnded, kHzDropGen, kHzPieceDead, kHzCarried,
    // the reads (first a recording, of a home with a copy waiting) by who read: by handle on the command processor, by
    // handle in a run part, a spliced draw's or segment's handle, a spliced draw's or segment's address, by address,
    // a copy back to guest memory
    kHzByHandle, kHzByPart, kHzBySplice, kHzBySpliceAddr, kHzByAddress, kHzByCopyBack,
    // a copy token whose source lies in a home (gpu.cpp copy_version_make_locked: its version reads guest memory there)
    kHzCopySource,
    // =check
    kHzCheckSame, kHzCheckDiff, kHzCheckPending, kHzCheckNone,
    kHzCounts
};
std::atomic<std::uint64_t> g_hz[kHzCounts] = {};
std::atomic<std::uint64_t> g_hz_burst{0}, g_hz_burst_flip{0}, g_hz_carried_max{0};
std::atomic<int> g_hz_diff_logged{0};
inline std::uint64_t hz_ser_now() { return g.flushes + 1; }
inline void hz_bump(int k, std::uint64_t n = 1) { bump(g_hz[k], n); }  // (under g.mu, as all of the walk and the copies)
// =check: the model's bytes for home `e` - made at its first copy or fill.
void hz_model(Home& e) {
    if (e.hz_cp && e.hz_mem == e.memory && e.hz_bytes == e.bytes) return;
    delete[] e.hz_cp;
    delete[] e.hz_gpu;
    e.hz_cp = new std::uint8_t[e.bytes]();
    e.hz_gpu = new std::uint8_t[e.bytes]();
    e.hz_mem = e.memory;
    e.hz_bytes = e.bytes;
}
// =check: a copy as the GPU runs it, into the model's GPU bytes.
void hz_model_gpu(Home& e, VkDeviceSize to_off, const void* map, std::uint64_t bytes) {
    if (!hz_checks() || !map || to_off < e.offset || to_off - e.offset + bytes > e.bytes) return;
    hz_model(e);  // (one made for an earlier home at this index starts again)
    std::memcpy(e.hz_gpu + (to_off - e.offset), map, bytes);
}
// =check: home e's waiting copy, recorded ahead of every read in this recording, in the model's GPU bytes now.
void hz_model_apply(Home& e) {
    if (!hz_checks() || !e.hz_has || e.hz_at >= g_hoist.size()) return;
    Hoist& h = g_hoist[e.hz_at];
    if (h.applied) return;
    hz_model_gpu(e, h.to_off, h.map, h.bytes);
    h.applied = true;
}
// The home's own bytes read or written at this point of the walk, by `who` (kHzBy...).
inline void hz_stamp(Home& e, int who) {
    const std::uint64_t ser = hz_ser_now();
    // A load, and a store only at the recording's first read: no locked instruction at every binding. (Two run parts
    // reading the same home first may both count it: the report's first reads by who can be one high; the stamp is the
    // same value from both.)
    if (e.hz_read.load(std::memory_order_relaxed) != ser) {
        e.hz_read.store(ser, std::memory_order_relaxed);
        if (e.hz_has) hz_bump(who);
    }
    if (hz_checks() && !t_run_draw && e.hz_cp && e.hz_mem == e.memory && e.hz_bytes == e.bytes) {  // (the walk alone: run parts read beside each other)
        if (pending_of(e)) {
            hz_bump(kHzCheckPending);  // (a copy pending: the binding takes its source, the walk's bytes)
            return;
        }
        hz_model_apply(e);
        if (std::memcmp(e.hz_gpu, e.hz_cp, e.bytes) == 0) {
            hz_bump(kHzCheckSame);
            return;
        }
        hz_bump(kHzCheckDiff);
        if (g_hz_diff_logged.fetch_add(1, std::memory_order_relaxed) < 12) {
            std::uint32_t at = 0;
            while (at < e.bytes && e.hz_gpu[at] == e.hz_cp[at]) ++at;
            host_log("gxvk homes: copies waiting check: the home of 0x%llx (%u bytes) would hold other bytes on the GPU than the walk's "
                     "order gives it, read by %d at recording %llu: first at +%u (GPU %02x, the walk's %02x)%s",
                     static_cast<unsigned long long>(e.memory), e.bytes, who, static_cast<unsigned long long>(ser), at, e.hz_gpu[at],
                     e.hz_cp[at], e.hz_has ? ", a copy waiting" : "");
        }
    }
}

// The newest pending copy meeting [base, +bytes): kCopyVersionInside with its source in `out` when it holds the range
// whole, kCopyVersionStraddles when it holds part of it.
int pending_lookup(std::uint64_t base, std::uint64_t bytes, Located* out) {
    if (g_pending.empty() || base >= g_pend_hi || base + bytes <= g_pend_lo) return kCopyVersionNone;
    // The newest pending copy meeting the range: those starting within the longest's reach below it.
    const std::uint64_t from = base > g_pend_maxlen ? base - g_pend_maxlen + 1 : 0;
    auto it = std::lower_bound(g_pend_sorted.begin(), g_pend_sorted.end(), std::make_pair(from, std::uint32_t{0}));
    const Pending* best = nullptr;
    std::uint32_t best_i = 0;
    for (; it != g_pend_sorted.end() && it->first < base + bytes; ++it) {
        const Pending& p = g_pending[it->second];
        if (p.dst + p.bytes <= base) continue;
        if (!best || it->second > best_i) {
            best = &p;
            best_i = it->second;
        }
    }
    if (!best) return kCopyVersionNone;
    if (base < best->dst || base + bytes > best->dst + best->bytes) return kCopyVersionStraddles;
    if (out) *out = {best->src, best->src_off + (base - best->dst), best->bytes - (base - best->dst)};
    return kCopyVersionInside;
}

// A copy into home `index` pending - put in place at the next flush - kept by destination too, with its buffers. The
// caller counts it in the home's `pending`.
void pend_push(std::uint32_t index, Home& e, std::uint64_t dst, std::uint64_t bytes, VkBuffer src, VkDeviceSize src_off,
               const void* map = nullptr) {
    e.pend_at = static_cast<std::uint32_t>(g_pending.size());
    e.pend_epoch = g_pend_epoch;
    g_pending.push_back({dst, bytes, src, src_off, e.buffer, e.offset + (dst - e.memory), index, map});
    const std::pair<std::uint64_t, std::uint32_t> key{dst, static_cast<std::uint32_t>(g_pending.size() - 1)};
    g_pend_sorted.insert(std::upper_bound(g_pend_sorted.begin(), g_pend_sorted.end(), key), key);
    g_pend_maxlen = std::max(g_pend_maxlen, bytes);
    for (const VkBuffer b : {src, e.buffer}) {
        if (b && std::find(g_pend_bufs.begin(), g_pend_bufs.end(), b) == g_pend_bufs.end()) g_pend_bufs.push_back(b);
    }
    g_pend_lo = std::min(g_pend_lo, dst);
    g_pend_hi = std::max(g_pend_hi, dst + bytes);
}

// A settled home's capture put in place on the GPU instead - a binding past its bytes, a copy back to guest memory, a
// copy into the home the captures missed: a copy from the ring pending as before, in stream order (the home's count of
// pending copies carries over), the slot cleared (the list drops the home at the next retire).
void unsettle_locked(std::uint32_t index, Home& e) {
    if (!e.settle.settling()) return;
    pend_push(index, e, e.memory, e.settle.bytes, g_ring_buf, cb_capture::offset(e.settle.at));
    cb_capture::bound(e.settle.piece, g.flushes);  // (the copy reads it in this submission)
    e.settle.clear();
    bump(g_unsettled);
}

// A home's bytes from its buffer's memory, in this recording's uploads (run
// before the recording's own work): its initial data, which nothing writes
// after the creation. Through staging, copied now - never from the import,
// where a GPU write of the memory's last user could still land.
bool fill_locked(Home& e) {
    if (!hle_kernel_va_mapped(e.memory, e.bytes)) return false;
    // (Read once, for the home and for what is kept of it here.)
    std::uint8_t once[home_bytes::kMost];
    const void* from = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(e.memory));
    if (g.mesh_runs && e.bytes <= sizeof(once)) from = std::memcpy(once, from, e.bytes);
    if (e.map) {
        // A home in host memory: its bytes written here by the CPU - no staging copy, no transfer. Nothing on the GPU
        // reads the home yet (this is its first use: no copy into it has been recorded either, ready_for_copy fills
        // first) or still reads its range (a range is freed once the work that read it has run), and the recording
        // that binds it is submitted after this write, which the memory's coherence makes visible to it.
        std::memcpy(e.map, from, e.bytes);
        g_fills_cpu.fetch_add(1, std::memory_order_relaxed);
    } else {
        begin_recording_locked();
        const VkCommandBuffer cmd = shadow_upload_cmd_locked();
        if (!cmd) return false;
        DevBuffer sb;
        VkDeviceSize so = 0;
        if (!acquire_staging_locked(sb, e.bytes, so)) return false;
        std::memcpy(sb.map, from, e.bytes);
        const VkBufferCopy region{so, e.offset, e.bytes};
        vkCmdCopyBuffer(cmd, sb.buffer, e.buffer, 1, &region);
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;  // before every use of the home in the recording
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    kept_change(e, e.memory, from, e.bytes);
    if (compare_on()) {
        if (!e.mirror) e.mirror = new std::uint8_t[e.bytes];
        std::memcpy(e.mirror, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(e.memory)), e.bytes);
    }
    if (hz_checks()) {
        hz_model(e);
        std::memcpy(e.hz_cp, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(e.memory)), e.bytes);
        std::memcpy(e.hz_gpu, e.hz_cp, e.bytes);
    }
    e.filled.store(true, std::memory_order_release);
    g_fills.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// The home ready for a copy of [dst, +bytes) into it: filled first, unless the copy writes the whole of it.
bool ready_for_copy(Home& e, std::uint64_t dst, std::uint64_t bytes) {
    if (e.filled.load(std::memory_order_acquire)) return true;
    if (dst == e.memory && bytes >= e.bytes) {
        e.filled.store(true, std::memory_order_release);
        g_fill_skipped.fetch_add(1, std::memory_order_relaxed);
        if (compare_on() && !e.mirror) e.mirror = new std::uint8_t[e.bytes]();
        return true;
    }
    return fill_locked(e);
}

// The home's bytes copied back to its buffer's memory, at this point of the
// stream (pending copies into it first): what a reader of guest memory there
// reads from now on. The home stays the home.
void sync_one_locked(std::uint32_t index, Home& e) {
    if (!e.filled.load(std::memory_order_acquire)) return;  // guest memory holds what the home would
    unsettle_locked(index, e);  // (a settled home's capture in place on the GPU first, in order)
    if (pending_of(e)) {
        render_end_pass_locked();
        homes_flush_locked();
    }
    const Located guest = locate_guest(e.memory, e.bytes);
    if (!guest.buffer || guest.avail < e.bytes || !copy_in_stream_locked(e.buffer, e.offset, guest.buffer, guest.offset, e.bytes)) return;
    e.settle.stamp_read(g.flushes);  // (the GPU reads its bytes in this submission)
    hz_stamp(e, kHzByCopyBack);
    shadow_written_locked(e.memory, e.bytes, true);
    g_syncs.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

// ---- GX's threads ----

namespace {

// BBHOST_GXVK_HOMES_RATE, _APU and _SMALL (host/gxvk_homes.h rule_switches): unset the device's values (unset_for:
// RATE 1, APU 1 on an integrated GPU and 0 elsewhere, SMALL 1 under 5,000 MiB free and 0 with tight
// memory), 0 the rule before them, 1 the setup's homes, 2 (or "compare") made in compare mode there.
RuleSwitches rule_switches_read(const RuleSwitches& unset) {
    return rule_switches(std::getenv("BBHOST_GXVK_HOMES_RATE"), std::getenv("BBHOST_GXVK_HOMES_APU"), std::getenv("BBHOST_GXVK_HOMES_SMALL"),
                         unset);
}

// BBHOST_GXVK_HOMES_MEMORY=device|host (unset: by the device, memory_for).
Memory memory_forced() {
    const char* e = std::getenv("BBHOST_GXVK_HOMES_MEMORY");
    if (!e || !*e) return Memory::kNone;
    if (std::strcmp(e, "host") == 0) return Memory::kHost;
    if (std::strcmp(e, "device") == 0) return Memory::kDevice;
    return Memory::kNone;
}

// The memory type for homes in host memory: host-visible and host-coherent, in a heap that is not device-local, not
// host-cached (write-combined) where the device has such a type - the GPU reads the homes, the CPU only writes a
// fill - or host-cached first where they are settled (`cached`: BBHOST_GXVK_HOMES_FLUSH=cpu), as the copy versions'
// and the imports' constant buffers are where the homes are off. A device with no heap outside its video memory
// (lavapipe, whose one heap is the system's) takes its host-visible coherent type: the same RAM. `outside`: the type
// found is outside every device-local heap; `flags` its property flags. Asked of the physical device itself: the homes
// are decided before the device's memory properties are read into g.mem_props (gpu.cpp init_locked).
std::uint32_t host_home_type(bool* outside, VkMemoryPropertyFlags* flags, bool cached_first) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(g.phys, &mp);
    constexpr VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    std::uint32_t best[2][2] = {{UINT32_MAX, UINT32_MAX}, {UINT32_MAX, UINT32_MAX}};  // [device-local heap][host-cached]
    for (std::uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        const VkMemoryType& t = mp.memoryTypes[i];
        if ((t.propertyFlags & want) != want) continue;
        const int local = (mp.memoryHeaps[t.heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? 1 : 0;
        const int cached = (t.propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? 1 : 0;
        if (best[local][cached] == UINT32_MAX) best[local][cached] = i;
    }
    for (int local = 0; local < 2; ++local) {
        for (int k = 0; k < 2; ++k) {
            const int cached = cached_first ? 1 - k : k;
            if (best[local][cached] != UINT32_MAX) {
                if (outside) *outside = local == 0;
                if (flags) *flags = mp.memoryTypes[best[local][cached]].propertyFlags;
                return best[local][cached];
            }
        }
    }
    return UINT32_MAX;
}

}  // namespace

bool homes_flush_deferred_now() {
    if (!made_on()) return false;
    switch (g_policy.flush) {
    case Flush::kDefer:
    case Flush::kCpu: return true;  // (the copies the captures miss, and the captures put in place on the GPU)
    case Flush::kAuto: return !gxvk_lists::splice() || gxvk_lists::resting();
    default: return false;
    }
}

bool homes_budget_take(Kind kind, std::uint64_t bytes) {
    const int k = static_cast<int>(kind);
    const std::uint64_t line = g_policy.line[k];
    std::uint64_t held = g_kind_held[k].load(std::memory_order_relaxed);
    do {
        if (held + bytes > line) return false;
    } while (!g_kind_held[k].compare_exchange_weak(held, held + bytes, std::memory_order_relaxed));
    std::uint64_t peak = g_kind_peak[k].load(std::memory_order_relaxed);
    while (held + bytes > peak && !g_kind_peak[k].compare_exchange_weak(peak, held + bytes, std::memory_order_relaxed)) {
    }
    return true;
}

void homes_budget_give(Kind kind, std::uint64_t bytes) {
    const int k = static_cast<int>(kind);
    std::uint64_t held = g_kind_held[k].load(std::memory_order_relaxed);
    while (!g_kind_held[k].compare_exchange_weak(held, held - std::min(held, bytes), std::memory_order_relaxed)) {
    }
}

bool homes_block_make(Kind kind, DevBuffer& b, std::uint64_t bytes) {
    MemOwner own_mem(kind == Kind::kConstant ? "gxvk homes" : "gxvk homes (vertex and index)");
    if (g_policy.memory == Memory::kDevice) {
        if (create_dev_buffer(b, bytes, false) && !b.in_host) return true;
        if (b.buffer) {  // (fell into host memory: refused, as the device-local pool's rule has it)
            vkDestroyBuffer(g.device, b.buffer, nullptr);
            vkFreeMemory(g.device, b.memory, nullptr);
            g_blocks_refused.fetch_add(1, std::memory_order_relaxed);
        }
        b = DevBuffer{};
        return false;
    }
    if (g_policy.memory == Memory::kHost && create_buffer_in_type(b, bytes, g_policy.memory_type)) {
        g_blocks_host.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    b = DevBuffer{};
    return false;
}

void homes_decide(const DeviceInfo& d) {
    Mode m = env_mode();
    const char* budget_env = std::getenv("BBHOST_GXVK_HOMES_BUDGET_MB");
    const bool budget_given = budget_env && *budget_env;
    const ull free_mib = d.free_mib;
    const RuleSwitches unset = unset_for(d);
    const RuleSwitches sw = rule_switches_read(unset);
    const Memory forced = memory_forced();
    // Whether homes may be made here (the device rule of before, unless a setup's switch or a forced memory lets them
    // in) and the default's answer (host/gxvk_homes.h default_at). Wherever the homes end bound - by it, or by
    // BBHOST_GXVK_HOMES=1 where they may be made (bound_at) - the run commit on by Windows' default alone gives way to
    // them and the pool's segments (run_commit_gives_way), before any draw. The frame rate was chosen as the game's
    // code was patched, before the device.
    // Their memory first: homes in host memory need a host-visible, host-coherent type (every device has one; without
    // it no home is made, and nothing gives way to them).
    const Memory memory = memory_for(d, budget_given, forced);
    const Flush flush = flush_for(std::getenv("BBHOST_GXVK_HOMES_FLUSH"), memory, d.integrated);
    bool outside = true;
    VkMemoryPropertyFlags host_flags = 0;
    const std::uint32_t host_type = memory == Memory::kHost ? host_home_type(&outside, &host_flags, flush == Flush::kCpu) : UINT32_MAX;
    const bool no_type = memory == Memory::kHost && host_type == UINT32_MAX;
    const bool allowed = homes_allowed(d, budget_given, sw, forced != Memory::kNone) && !no_type;
    const unsigned threads = host_cpu_threads();
    const int fps = frame_rate_game_fps();
    const DefaultIs def = default_at(d, budget_given, fps, list_resolve::commit_by_setting(), list_resolve::commit_by_default(), sw);
    if (no_type && def.is != Default::kOff) {
        host_log("gxvk homes: off - the device has no host-visible, host-coherent memory type for homes in host memory");
        return;
    }
    const bool gave_way = run_commit_gives_way(bound_at(m, def, allowed), list_resolve::commit_by_default());
    if (gave_way) list_resolve::commit_give_way();
    char switches[160] = "";
    if (sw.rate != unset.rate || sw.apu != unset.apu || sw.small != unset.small || sw.tight != unset.tight || forced != Memory::kNone)
        std::snprintf(switches, sizeof(switches), "; BBHOST_GXVK_HOMES_RATE=%d, _APU=%d, _SMALL=%d%s%s%s", sw.rate, sw.apu, sw.small,
                      sw.tight != sw.small ? " (unset: 0 with tight memory)" : "", forced != Memory::kNone ? ", _MEMORY=" : "",
                      forced == Memory::kHost ? "host" : forced == Memory::kDevice ? "device" : "");
    // The default (BBHOST_GXVK_HOMES unset): on as 1 turns them on, in compare mode where a setup's switch at 2 lets them
    // in, or off with its reasons in one line.
    char by_default[512] = "";
    if (m == Mode::kAuto) {
        if (def.is == Default::kOff) {
            std::string why;
            char b[160];
            const auto add = [&why](const char* w) {
                if (!why.empty()) why += ", ";
                why += w;
            };
            if (def.off & kDefaultOffIntegrated) add("an integrated GPU");
            if (def.off & kDefaultOffTight)
                add(d.integrated ? "tight memory" : "tight memory, kept on the old path until measured: BBHOST_GXVK_HOMES_SMALL=1 lets them in");
            if (def.off & kDefaultOffSmall) {
                std::snprintf(b, sizeof(b), "small video memory, %llu MiB free at the start", free_mib);
                add(b);
            }
            if (def.off & kDefaultOffRate) {
                std::snprintf(b, sizeof(b), "%d fps", fps);
                add(b);
            }
            if (def.off & kDefaultOffRunCommit) add("the run commit on by BBHOST_RUN_COMMIT, which the pool's segments give way to");
            host_log("gxvk homes: off by default here (%s%s) - the constant buffers' homes, and with them the draw segments prepared on "
                     "the pool's threads, are on by default with a graphics card - with room, or %llu MiB of video memory free at the "
                     "start, or in host memory with less (BBHOST_GXVK_HOMES_SMALL unset or 1) or with tight memory (=1) - at any frame rate "
                     "(with BBHOST_GXVK_HOMES_RATE=0 above %d fps only, where the run commit is not on by Windows' default; where it is, "
                     "it gives way to them), and on an integrated GPU. Decided at start: a frame rate "
                     "changed in play applies at the next start. BBHOST_GXVK_HOMES=1 turns them on%s",
                     why.c_str(), switches, kSmallHomesFreeMiB, kDefaultAboveFps,
                     (def.off & (kDefaultOffIntegrated | kDefaultOffTight | kDefaultOffSmall))
                         ? " where the device takes them; BBHOST_GXVK_HOMES_APU=1 (an integrated GPU) and BBHOST_GXVK_HOMES_SMALL=1 (a card "
                           "with tight memory, or under 5,000 MiB free, where unset does too: homes in host memory) let them in"
                         : (def.off & kDefaultOffRate) ? "; BBHOST_GXVK_HOMES_RATE unset or 1 at any frame rate"
                                                       : "");
            return;
        }
        const char* rc = std::getenv("BBHOST_RUN_COMMIT");
        char card[160];
        if (d.integrated)
            std::snprintf(card, sizeof(card), "an integrated GPU%s (BBHOST_GXVK_HOMES_APU)", d.integrated_room ? " with 8 GiB of video memory or more" : "");
        else if (d.tight)
            std::snprintf(card, sizeof(card), "a graphics card with tight memory (BBHOST_GXVK_HOMES_SMALL=%d)", sw.tight);
        else if (d.small_vram)
            std::snprintf(card, sizeof(card), "a graphics card with %llu MiB of video memory free at the start%s", free_mib,
                          free_mib < kSmallHomesFreeMiB && !budget_given ? " (BBHOST_GXVK_HOMES_SMALL; =0 keeps the old path)" : "");
        else
            std::snprintf(card, sizeof(card), "a graphics card with room");
        std::snprintf(by_default, sizeof(by_default),
                      "%s by default: %s, %u hardware threads, %d fps%s, the run commit %s; decided at start, a frame rate changed in "
                      "play applies at the next start; BBHOST_GXVK_HOMES=0: off%s",
                      def.is == Default::kCompare ? "compared" : "on", card, threads, fps,
                      fps <= kDefaultAboveFps && !list_resolve::commit_by_default() ? (d.integrated ? "" : " (BBHOST_GXVK_HOMES_RATE)") : "",
                      gave_way    ? "off (on by Windows' default, it gives way to them; BBHOST_RUN_COMMIT=on keeps it on)"
                      : rc && *rc ? "off (BBHOST_RUN_COMMIT)"
                                  : "off",
                      switches);
        if (def.is == Default::kCompare) {
            m = Mode::kCompare;
            cb_capture::set_compare();  // the captures compared with the bytes today's path takes, as =compare has them
        } else {
            m = Mode::kHandle;
            cb_capture::set_on();  // the copy-backs captured at the resolve, as 1 has them
            // And the run batching and the part machinery the segments need - but where the device keeps GX's buffers
            // on today's path, whose segments stay off (gpu.cpp), the machinery would cost the command processor its
            // counters' sink lookups for nothing.
            if (!(device_keeps_buffers(d) && !gxvk::buffers_on())) list_resolve::follow_homes();
        }
    }
    if (m != Mode::kHandle && m != Mode::kCompare) return;
    if (!allowed) {
        host_log("gxvk homes: off on this GPU (%s) - BBHOST_GXVK_HOMES takes today's path; %s",
                 no_type      ? "no host-visible, host-coherent memory type for homes in host memory"
                 : d.integrated ? "an integrated GPU: its video memory is the system's"
                 : d.tight    ? "tight memory"
                              : "small video memory under 5,000 MiB free at the start: their pool would take the room the images and the mirrors need",
                 d.integrated ? "BBHOST_GXVK_HOMES_APU=1 makes them there (in host memory under 8 GiB of video memory)"
                 : d.tight    ? "BBHOST_GXVK_HOMES_SMALL=1 makes them in host memory"
                              : "BBHOST_GXVK_HOMES_SMALL unset or 1 makes them in host memory, BBHOST_GXVK_HOMES_BUDGET_MB=N in video memory with that budget");
        return;
    }
    // The policy: the memory, and the constant buffers' line of the budget (host/gxvk_homes.h constant_line_mib). A
    // buffer made past it gets no home and takes today's path for its life.
    MemoryPolicy p;
    p.memory = memory;
    p.memory_type = host_type;
    p.flush = flush;
    const std::uint64_t mib = constant_line_mib(d, memory, budget_given, budget_given ? std::strtoull(budget_env, nullptr, 10) : 0);
    p.line[static_cast<int>(Kind::kConstant)] = mib << 20;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_policy = p;
    }
    g_settle_policy.store(p.flush == Flush::kCpu, std::memory_order_relaxed);
    g_bind.store(m == Mode::kHandle, std::memory_order_relaxed);
    g_made.store(true, std::memory_order_release);
    char small[96] = "";
    if (d.small_vram) std::snprintf(small, sizeof(small), " (small video memory, %llu MiB free at the start)", free_mib);
    char where[200];
    if (memory == Memory::kHost)
        std::snprintf(where, sizeof(where), "host memory (memory type %u, %s%s), read by the GPU across its link%s", p.memory_type,
                      (host_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? "host-cached" : "write-combined",
                      outside ? "" : "; the device has no heap outside its video memory", forced == Memory::kHost ? " (BBHOST_GXVK_HOMES_MEMORY)" : "");
    else
        std::snprintf(where, sizeof(where), "device-local memory%s", forced == Memory::kDevice ? " (BBHOST_GXVK_HOMES_MEMORY)" : "");
    const char* asked = m != Mode::kHandle ? "BBHOST_GXVK_HOMES=compare"
                        : gave_way         ? "BBHOST_GXVK_HOMES=1; the run commit, on by Windows' default, gives way to them: "
                                             "BBHOST_RUN_COMMIT=on keeps it on"
                                           : "BBHOST_GXVK_HOMES=1";
    host_log("gxvk homes: GX's constant buffers in homes made at their creation, in %s, %s (%s%s); the pool's budget %llu MiB%s; their "
             "copy-backs put in place %s",
             where, m == Mode::kHandle ? "bound by handle" : "kept beside today's path and checked against it", by_default[0] ? by_default : asked,
             by_default[0] ? "" : switches, static_cast<ull>(mib), small,
             p.flush == Flush::kPass    ? "at each pass's start (BBHOST_GXVK_HOMES_FLUSH=defer: at the next transfer batch, dispatch or submission)"
             : p.flush == Flush::kDefer ? "at the next transfer batch, dispatch or submission, as the copy versions are (BBHOST_GXVK_HOMES_FLUSH)"
             : p.flush == Flush::kCpu
                 ? "by the CPU, a copy-back's capture into its home once no submission in flight reads the home's bytes, the bindings "
                   "binding the capture meanwhile - no GPU copy - where the pool's segments are off; the copies the captures miss at the "
                   "next transfer batch, dispatch or submission (BBHOST_GXVK_HOMES_FLUSH=cpu; unset: an integrated GPU's homes in "
                   "host memory)"
                 : "at the next transfer batch, dispatch or submission while the pool commits nothing, else at each pass's start "
                   "(BBHOST_GXVK_HOMES_FLUSH=auto)");
}

}  // namespace gpu

const gxvk_homes::MemoryPolicy& gxvk_homes::memory_policy() {
    // (Written once before g_made's release store, never after: a reader that sees the homes made sees it whole.)
    static const MemoryPolicy none;
    return g_made.load(std::memory_order_acquire) ? gpu::g_policy : none;
}

void host_gpu_home_made(std::uint64_t holder, std::uint64_t memory, std::uint32_t bytes, std::uint8_t usage, std::uint8_t cpu, std::uint8_t bind,
                        std::uint32_t spare) {
    using namespace gpu;
    if (!holder) return;
    // The holder's +0x14 is the creator's, just made, and ours to write: a home's handle or 0. A holder reused before
    // its buffer's end was heard of carried the old one's (`spare`), which ends here.
    const auto put = [holder](std::uint32_t w) { std::memcpy(reinterpret_cast<void*>(static_cast<std::uintptr_t>(holder + 0x14)), &w, 4); };
    if (gxvk_homes::is_handle(spare)) {
        put(spare);
        host_gpu_home_end(holder, gxvk_homes::kEndReplaced);
        put(0);
    }
    if (!gxvk_homes::made_on()) {
        const gxvk_homes::Mode m = gxvk_homes::env_mode();
        if (m == gxvk_homes::Mode::kHandle || m == gxvk_homes::Mode::kCompare || m == gxvk_homes::Mode::kAuto)
            g_no_home[gxvk_homes::kNoHomeNoDevice].fetch_add(1, std::memory_order_relaxed);
        return;
    }
    using namespace gxvk_homes;
    int why = -1;
    // (A constant buffer bound as anything else too - vertex data, a view - is read by address, past its end: not a home.)
    if (bind != 4 || (usage != 0 && usage != 2)) why = (bind & 4) && bind != 4 ? kNoHomeOtherBind : kNoHomeNotConstant;
    else if (usage == 0 && cpu) why = kNoHomeCpu;
    else if (!memory || !bytes || bytes > (64u << 10)) why = kNoHomeSize;
    if (why >= 0) {
        g_no_home[why].fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const int cls = class_of(bytes);
    const VkDeviceSize need = class_bytes(cls);
    std::uint32_t index = 0;
    std::int32_t block = -1;
    VkDeviceSize offset = 0;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        // (The policy's line of the budget for the constant buffers' homes: taken here, given back below if no home
        // comes of it.)
        if (!homes_budget_take(Kind::kConstant, need)) {
            why = kNoHomeBudget;
        } else if (!g_free_index.empty()) {
            index = g_free_index.back();
        } else if (g_next > kIndexMask) {
            why = kNoHomeTable;
        } else {
            index = g_next;  // taken below, once the range is
        }
        if (why < 0) {
            if (!g_class_free[cls].empty()) {
                block = g_class_free[cls].back().first;
                offset = g_class_free[cls].back().second;
                g_class_free[cls].pop_back();
            } else {
                if (g_blocks.empty() || g_blocks.back().carved + need > g_blocks.back().buf.size) {
                    Block nb;
                    if (!homes_block_make(Kind::kConstant, nb.buf, kBlockBytes)) {
                        why = kNoHomeNoRoom;
                    } else {
                        g_blocks.push_back(std::move(nb));
                        g_blocks_made.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                if (why < 0) {
                    block = static_cast<std::int32_t>(g_blocks.size() - 1);
                    offset = g_blocks.back().carved;
                    g_blocks.back().carved += need;
                }
            }
        }
        if (why >= 0 && why != kNoHomeBudget) homes_budget_give(Kind::kConstant, need);
        if (why < 0) {
            if (!g_free_index.empty() && g_free_index.back() == index) {
                g_free_index.pop_back();
            } else {
                const std::uint32_t c = g_next >> kChunkBits;
                if (!g_chunks[c].load(std::memory_order_relaxed)) g_chunks[c].store(new Home[1u << kChunkBits], std::memory_order_release);
                ++g_next;
            }
            Home& e = *home_at(index);
            e.holder = holder;
            e.memory = memory;
            e.bytes = bytes;
            e.cls = static_cast<std::uint8_t>(cls);
            e.block = block;
            e.buffer = g_blocks[static_cast<std::size_t>(block)].buf.buffer;
            e.offset = offset;
            e.address = g_blocks[static_cast<std::size_t>(block)].buf.address + offset;
            e.map = g_blocks[static_cast<std::size_t>(block)].buf.map ? static_cast<std::uint8_t*>(g_blocks[static_cast<std::size_t>(block)].buf.map) + offset
                                                                     : nullptr;
            e.end_why.store(0, std::memory_order_relaxed);
            const std::uint32_t gen = gen_of(e.word.load(std::memory_order_relaxed));
            e.word.store(gen << 8 | kLive, std::memory_order_release);
            g_events.push_back({Event::kMade, 0, index, 0, 0});
            g_ev_n.fetch_add(1, std::memory_order_release);
            put(handle_of(index, gen));
        }
    }
    if (why >= 0) {
        g_no_home[why].fetch_add(1, std::memory_order_relaxed);
        return;
    }
    g_made_n.fetch_add(1, std::memory_order_relaxed);
    g_made_bytes.fetch_add(bytes, std::memory_order_relaxed);
}

void host_gpu_home_end(std::uint64_t holder, int why) {
    using namespace gpu;
    if (!holder) return;
    std::uint32_t h = 0;
    std::memcpy(&h, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(holder + 0x14)), 4);
    if (!gxvk_homes::is_handle(h)) return;
    Home* e = home_at(gxvk_homes::handle_index(h));
    if (!e || e->holder != holder) return;
    std::uint32_t w = e->word.load(std::memory_order_acquire);
    const std::uint32_t to = why == gxvk_homes::kEndCpuMapped ? kMapped : kEnded;
    if (gen_of(w) != gxvk_homes::handle_gen(h) || state_of(w) != kLive || !e->word.compare_exchange_strong(w, (w & ~0xffu) | to, std::memory_order_acq_rel))
        return;
    e->end_why.store(static_cast<std::uint8_t>(why), std::memory_order_relaxed);
    g_ended[why].fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_mu);
    g_events.push_back({Event::kEnd, 0, gxvk_homes::handle_index(h), 0, 0});
    g_ev_n.fetch_add(1, std::memory_order_release);
}

void host_gpu_home_covered(std::uint64_t va, std::uint64_t bytes, int why) {
    using namespace gpu;
    if (!gxvk_homes::made_on() || !bytes) return;
    std::lock_guard<std::mutex> lk(g_mu);
    g_events.push_back({Event::kCovered, static_cast<std::uint8_t>(why), 0, va, bytes});
    g_ev_n.fetch_add(1, std::memory_order_release);
}

namespace gpu {

// ---- The command processor's ----

void homes_begin_recording_locked() {
    if (!gxvk_homes::made_on()) return;
    drain_locked();
    const std::uint64_t flip = hle_video_flip_count();
    while (!g_ending.empty() && g_ending.front().flip <= flip) {
        const std::uint32_t index = g_ending.front().index;
        g_ending.pop_front();
        Home* e = home_at(index);
        if (!e) continue;
        // (A settled home's capture is dropped: nothing binds the home any more, and the bindings of the capture hold
        // its piece.)
        if (e->settle.settling()) {
            e->settle.clear();
            pending_add(*e, -1);
            bump(g_settle_dropped);
        }
        // (A copy still pending into it goes into place first: its range is free only after the work that reads it.)
        if (pending_of(*e)) {
            render_end_pass_locked();
            homes_flush_locked();
        }
        g_dead.push_back({g.flushes, e->block, e->offset, e->cls, index});
        g_taken_back.fetch_add(1, std::memory_order_relaxed);
    }
    while (!g_dead.empty() && g_dead.front().serial < g.completed_submits) {
        const Dead d = g_dead.front();
        g_dead.pop_front();
        free_range(d.block, d.offset, d.cls);
        recycle(d.index);
        g_ranges_freed.fetch_add(1, std::memory_order_relaxed);
    }
    g_ix.reclaim();  // (the published lists the pool's threads have left since the last run of changes)
}

namespace {
// A pool thread's list-mode draw asking for the home holding a range (homes_holding_locked), from the index's published
// lists: a live home, filled, with no copy into it pending, as its entry stands - anything else, or an index it is not
// sure of, stops the draw (drawn in order, where the fill, the copies and the end are the command processor's). A home
// it answers is noted for the splice, which asks it again there (splice_holds, by address).
bool pool_holding(std::uint64_t va, std::uint64_t bytes, Located* out, VkDeviceAddress* address) {
    const auto stop = [](int why) {
        run_part_stop(why);
        return false;
    };
    HomeIndex::Hit h;
    const int r = g_ix.read_meets(va, bytes, &h);
    if (r == HomeIndex::kReadUnsure) return stop(kRunStopOrder);
    if (r == HomeIndex::kReadNone || va < h.memory || va + bytes > h.memory + h.bytes || !bind_on()) return false;
    Home* const e = home_at(h.index);
    const std::uint32_t w = e ? e->word.load(std::memory_order_acquire) : 0;
    if (!e || state_of(w) != kLive || e->memory != h.memory || e->bytes != h.bytes) return stop(kRunStopOrder);
    if (!e->filled.load(std::memory_order_acquire)) return stop(kRunStopRefresh);
    if (pending_of(*e)) return stop(kRunStopOrder);
    const Located loc{e->buffer, e->offset + (va - e->memory), class_bytes(e->cls) - (va - e->memory)};
    const VkDeviceAddress at = e->address + (va - e->memory);
    if (e->word.load(std::memory_order_acquire) != w) return stop(kRunStopOrder);  // (ended, or taken back and made again, meanwhile)
    t_run_draw->list->note_home(addr_note(h.index, gen_of(w)));
    if (out || address) {  // (what the draw does with it is not known here)
        e->differs.store(true, std::memory_order_relaxed);
        home_bytes::lose(e->kept);
    }
    if (out) *out = loc;
    if (address) *address = at;
    g_bound_addr.fetch_add(1, std::memory_order_relaxed);
    if (g_pool_addr.fetch_add(1, std::memory_order_relaxed) < 4)
        host_log("gxvk homes: a pool thread's draw reads 0x%llx + %llu inside the home of 0x%llx (%u bytes) by address (%s): noted for its "
                 "splice",
                 static_cast<ull>(va), static_cast<ull>(bytes), static_cast<ull>(e->memory), e->bytes, t_import_site ? t_import_site : "a GPU access");
    return true;
}
}  // namespace

bool homes_holding_locked(std::uint64_t va, std::uint64_t bytes, Located* out, VkDeviceAddress* address, bool reads) {
    if (!gxvk_homes::made_on() || !bytes) return false;
    if (pool_draw()) return pool_holding(va, bytes, out, address);
    HomeIndex::Hit h;
    if (!meets_kept(va, bytes, &h) || va < h.memory || va + bytes > h.memory + h.bytes) return false;
    Home* const e = home_at(h.index);
    if (!e) return false;
    if (!bind_on()) return false;  // compare: today's path is bound
    if (!e->filled.load(std::memory_order_acquire) && (run_part_stop(kRunStopRefresh) || !fill_locked(*e))) return false;
    if (e->settle.settling()) {
        // A settled home's capture until the CPU copies it in (a range inside the home is inside its whole copy-back).
        if (out || address) {
            const std::uint64_t off = va - e->memory;
            const VkDeviceSize at = cb_capture::offset(e->settle.at) + off;
            if (out) *out = {g_ring_buf, at, e->settle.bytes - off};
            if (address) *address = g_ring_addr + at;
            cb_capture::bound(e->settle.piece, g.flushes);
            bump(g_addr_settling);
            g_bound_addr.fetch_add(1, std::memory_order_relaxed);
        }
        return true;
    }
    if (pending_of(*e)) bump(g_addr_pending);  // (a copy into it pending: the callers that bind ask the copies first - counted)
    if ((out || address) && !reads) {
        e->differs.store(true, std::memory_order_relaxed);
        home_bytes::lose(e->kept);
    }
    if (out) *out = {e->buffer, e->offset + (va - e->memory), class_bytes(e->cls) - (va - e->memory)};
    if (address) *address = e->address + (va - e->memory);
    if ((out || address) && settle_on()) e->settle.stamp_read(g.flushes);
    if (out || address) hz_stamp(*e, kHzByAddress);
    g_bound_addr.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool homes_meet_locked(std::uint64_t va, std::uint64_t bytes) {
    if (!g_bind.load(std::memory_order_relaxed) || !bytes) return false;
    if (pool_draw()) {  // (from the published lists; one it is not sure of meets a home, and stops the draw)
        const int r = g_ix.read_meets(va, bytes, nullptr);
        if (r == HomeIndex::kReadUnsure) run_part_stop(kRunStopOrder);
        return r != HomeIndex::kReadNone;
    }
    return meets_kept(va, bytes, nullptr);
}

bool homes_straddle_locked(std::uint64_t va, std::uint64_t bytes) {
    if (!g_bind.load(std::memory_order_relaxed) || !bytes) return false;
    HomeIndex::Hit h;
    if (pool_draw()) {  // (as homes_meet_locked)
        const int r = g_ix.read_meets(va, bytes, &h);
        if (r == HomeIndex::kReadUnsure) run_part_stop(kRunStopOrder);
        return r == HomeIndex::kReadUnsure || (r == HomeIndex::kReadMeets && (va < h.memory || va + bytes > h.memory + h.bytes));
    }
    return meets_kept(va, bytes, &h) && (va < h.memory || va + bytes > h.memory + h.bytes);
}

int homes_read_locked(std::uint64_t va, std::uint64_t bytes, Located* out, std::uint64_t extent_lo, std::uint64_t extent_hi,
                      std::uint64_t* extent_clear_at) {
    if (extent_clear_at) *extent_clear_at = kNoStamp;
    if (!g_bind.load(std::memory_order_relaxed) || !bytes) return kHomesNone;
    if (pool_draw() || run_part()) {  // (their lookups keep no memo: holding, else any straddle)
        if (homes_holding_locked(va, bytes, out, nullptr, true)) return kHomesInside;
        return homes_straddle_locked(va, bytes) ? kHomesAcrossDiffers : kHomesNone;
    }
    HomeIndex::Hit h;
    bool whole = false;
    if (!meets_kept(va, bytes, &h, &whole, extent_lo, extent_hi)) {
        // (The memo holds the extent now, if it was asked about: none meeting it answers the record's other elements while
        // the stamp read with it stands - an event made after the one read here moves it.)
        if (extent_clear_at && extent_hi > extent_lo) {
            const std::uint64_t ev = g_ev_n.load(std::memory_order_acquire);
            if (t_range.none_over(extent_lo, extent_hi, g_ix.version(), ev)) *extent_clear_at = g_ix.version() + ev;
        }
        return kHomesNone;
    }
    if (va >= h.memory && va + bytes <= h.memory + h.bytes)  // (inside it: bound as homes_holding_locked binds - asked again, a memo hit)
        return homes_holding_locked(va, bytes, out, nullptr, true) ? kHomesInside : kHomesNone;
    // (More homes meet it than the memo keeps: as any straddle.)
    if (!whole) return kHomesAcrossDiffers;
    return t_range.across(va, bytes, [](const HomeIndex::Hit& m) {
               const Home* const e = home_at(m.index);
               return !e || e->differs.load(std::memory_order_relaxed);
           }) == 2
               ? kHomesAcrossDiffers
               : kHomesAcrossSame;
}

std::uint64_t homes_stamp_locked() { return g_ix.version() + g_ev_n.load(std::memory_order_acquire); }
int homes_records_switch() { return g_records; }

void homes_sync_locked(std::uint64_t va, std::uint64_t bytes, int why) {
    if (!g_bind.load(std::memory_order_relaxed) || !bytes) return;
    // (Its copies are recorded in order: a run part's or a pool thread's draw stops at them.)
    if (run_part()) {
        run_part_stop(kRunStopOrder);
        return;
    }
    drain_locked();
    if (!g_ix.may_meet(va, bytes)) return;
    std::uint64_t at = va;
    for (int n = 0; n < 4096 && at < va + bytes; ++n) {
        std::uint32_t index = 0;
        Home* e = index_meets(at, va + bytes - at, &index);
        if (!e) break;
        sync_one_locked(index, *e);
        (why == 0 ? g_sync_walk : why == 1 ? g_sync_edge : g_sync_map).fetch_add(1, std::memory_order_relaxed);
        at = e->memory + e->bytes;
    }
}

void homes_end_meeting_locked(std::uint64_t va, std::uint64_t bytes) {
    if (!g_bind.load(std::memory_order_relaxed) || !bytes) return;
    // A home met across its edge is copied back and ended in order: a run part's or a pool thread's draw stops there
    // (until 2026-11-13 it went on and read the guest's bytes as they stood, the home's not copied back).
    if (run_part()) {
        run_part_stop(kRunStopOrder);
        return;
    }
    drain_locked();
    if (!g_ix.may_meet(va, bytes)) return;
    const HomeIndex::Batch batch(g_ix);
    std::uint32_t index = 0;
    for (int n = 0; n < 4096; ++n) {
        Home* e = index_meets(va, bytes, &index);
        if (!e) break;
        std::uint32_t w = e->word.load(std::memory_order_acquire);
        if (state_of(w) == kLive && e->word.compare_exchange_strong(w, (w & ~0xffu) | kMapped, std::memory_order_acq_rel)) {
            e->end_why.store(kEndEdge, std::memory_order_relaxed);
            g_ended[kEndEdge].fetch_add(1, std::memory_order_relaxed);
            static std::atomic<int> logged{0};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 12)
                host_log("gxvk homes: %s at 0x%llx + %llu meets the home of 0x%llx (%u bytes) across its edge: copied back, the buffer on today's "
                         "path from now on",
                         t_import_site ? t_import_site : "a GPU access", static_cast<ull>(va), static_cast<ull>(bytes), static_cast<ull>(e->memory),
                         e->bytes);
        }
        end_locked(index, *e, kEndEdge);  // (copied back first; out of the index)
    }
}

int homes_bind_locked(std::uint32_t handle, std::uint64_t base, std::uint64_t bytes, Located& out) {
    Home* e = home_at(gxvk_homes::handle_index(handle));
    if (!e) return kHomeFall + static_cast<int>(kFallStale);
    const std::uint32_t w = e->word.load(std::memory_order_acquire);
    const std::uint32_t st = state_of(w);
    if (gen_of(w) != gxvk_homes::handle_gen(handle) || (st != kLive && st != kEnded)) {
        bump(g_fall[st == kMapped ? kFallRetired : kFallStale]);
        return kHomeFall + static_cast<int>(st == kMapped ? kFallRetired : kFallStale);
    }
    if (base < e->memory || base - e->memory >= e->bytes || bytes > class_bytes(e->cls) - (base - e->memory)) {
        bump(g_fall[kFallRange]);
        return kHomeFall + static_cast<int>(kFallRange);
    }
    if (!e->filled.load(std::memory_order_acquire)) {
        if (run_part_stop(kRunStopRefresh)) {  // (stage 4's census notes a fill as before-work a stitcher does)
            bump(g_fall[kFallPart]);
            return kHomeFall + static_cast<int>(kFallPart);
        }
        if (!fill_locked(*e)) {
            bump(g_fall[kFallFill]);
            return kHomeFall + static_cast<int>(kFallFill);
        }
    }
    if (t_run_draw && t_run_draw->list) {
        // Stage 4b.1b's list mode: bound by handle, with no copy pending into
        // it at its splice either (homes_splice_ok); one pending now is in order.
        if (pending_of(*e)) {
            run_part_stop(kRunStopOrder);
            bump(g_fall[kFallPart]);
            return kHomeFall + static_cast<int>(kFallPart);
        }
        t_run_draw->list->note_home(handle);
    } else if (e->settle.settling()) {
        // A settled home: its capture until the CPU copies it in; a binding past the capture's bytes puts it in place on
        // the GPU first (in order: a run part's draw stops), then binds the home.
        if (settle_bind(e->settle, base - e->memory, bytes) == SettleBind::kCapture) {
            const std::uint64_t off = base - e->memory;
            out = {g_ring_buf, cb_capture::offset(e->settle.at) + off, e->settle.bytes - off};
            cb_capture::bound(e->settle.piece, g.flushes);
            bump(g_bound_settling);
            return kHomePending;
        }
        if (run_part_stop(kRunStopOrder)) {
            bump(g_fall[kFallPart]);
            return kHomeFall + static_cast<int>(kFallPart);
        }
        unsettle_locked(gxvk_homes::handle_index(handle), *e);
        render_end_pass_locked();
        homes_flush_locked();
        bump(g_bound_flushed);
    } else if (pending_of(*e)) {
        // A copy into it pending in this pass: the draw reads what the copy writes, from its source.
        if (pending_lookup(base, bytes, &out) == kCopyVersionInside) {
            bump(g_bound_pending);
            return kHomePending;
        }
        if (run_part_stop(kRunStopOrder)) {  // (one across a pending copy's edge: in place first, in order)
            bump(g_fall[kFallPart]);
            return kHomeFall + static_cast<int>(kFallPart);
        }
        render_end_pass_locked();
        homes_flush_locked();
        bump(g_bound_flushed);
    }
    out = {e->buffer, e->offset + (base - e->memory), class_bytes(e->cls) - (base - e->memory)};
    if (settle_on()) e->settle.stamp_read(g.flushes);  // (its own bytes read in this submission: a settle waits for it)
    if (!(t_run_draw && t_run_draw->list)) hz_stamp(*e, t_run_draw ? kHzByPart : kHzByHandle);  // (a pool thread's: at its splice)
    bump(st == kEnded ? g_bound_ended : g_bound);
    if (bytes > e->bytes - (base - e->memory)) bump(g_bound_past);  // (a shader reading past the buffer's end: its class's room)
    return kHomeBound;
}

std::uint32_t homes_read_bytes(std::uint32_t handle, std::uint64_t base, std::uint32_t dwords, std::uint32_t* to, std::uint32_t* number) {
    Home* e = home_at(gxvk_homes::handle_index(handle));
    if (!e) return 0;
    const std::uint32_t w = e->word.load(std::memory_order_acquire), st = state_of(w);
    if (gen_of(w) != gxvk_homes::handle_gen(handle) || (st != kLive && st != kEnded)) return 0;
    if (base < e->memory || base - e->memory >= e->bytes || ((base - e->memory) & 3)) return 0;
    return home_bytes::read(e->kept, static_cast<std::uint32_t>(base - e->memory) / 4, dwords, to, number);
}

bool homes_bytes_hold(std::uint32_t handle, std::uint32_t number) {
    const Home* e = home_at(gxvk_homes::handle_index(handle));
    return e && home_bytes::holds(e->kept, number);
}

bool homes_splice_ok(std::uint32_t note) {
    Home* e = home_at(gxvk_homes::handle_index(note));
    if (!e) return false;
    const bool by_address = noted_by_address(note);
    const std::uint32_t pending = pending_of(*e);
    if (splice_holds(note, e->word.load(std::memory_order_acquire), e->filled.load(std::memory_order_acquire), pending,
                     by_address && g_ev_n.load(std::memory_order_acquire) != g_ev_seen)) {
        hz_stamp(*e, by_address ? kHzBySpliceAddr : kHzBySplice);
        return true;
    }
    if (by_address) {
        bump(g_splice_addr_fell);
        if (pending) bump(g_splice_addr_pending);
    }
    return false;
}

namespace {
// Home e's copy waiting, or null (none, or one made for an earlier home at its index).
Hoist* hz_entry(std::uint32_t index, Home& e) {
    if (!e.hz_has) return nullptr;
    if (e.hz_at < g_hoist.size() && g_hoist[e.hz_at].index == index && g_hoist[e.hz_at].gen == gen_of(e.word.load(std::memory_order_acquire)))
        return &g_hoist[e.hz_at];
    e.hz_has = false;  // (taken back and made again: the old one is dropped at the submission)
    return nullptr;
}

// The copy of [dst, +bytes) into home `index` waiting until read (BBHOST_GXVK_HOMES_WAIT), or false: in
// order, the home marked so for the rest of the recording - and a copy of it waiting put first in this recording, ahead
// of this one.
bool hoist_locked(std::uint32_t index, Home& e, std::uint64_t dst, std::uint64_t bytes, VkBuffer src, VkDeviceSize src_off, const void* src_map) {
    const std::uint64_t ser = hz_ser_now();
    const VkDeviceSize to_off = e.offset + (dst - e.memory);
    Hoist* h = hz_entry(index, e);
    const auto in_order = [&](int why) {
        e.hz_order = ser;
        if (h && !h->force) {
            h->force = true;
            hz_model_apply(e);  // (=check: it runs ahead of this one)
        }
        hz_bump(why);
        return false;
    };
    if (e.hz_order == ser || pending_of(e)) return in_order(kHzOrderBehind);  // (behind a copy in order: after it)
    if (!src || !src_map) return in_order(kHzOrderSource);  // (only a source the CPU wrote is whole at the recording's start)
    const bool read_now = e.hz_read.load(std::memory_order_relaxed) == ser;
    if (h) {
        // (Made in this recording or carried, unread since - a read would have put it first.)
        if (read_now) return in_order(kHzOrderSeen);  // its bytes read since: this one after that read
        // (One put first by a copy in order has that copy's recording in hz_order: answered above.)
        if (h->to != e.buffer || h->to_off != to_off || h->bytes != bytes) return in_order(kHzOrderRange);
        h->src = src;
        h->src_off = src_off;
        h->map = src_map;
        h->made = ser;
        h->flip = hle_video_flip_count();
        h->piece = t_hz_piece;
        h->applied = false;
        h->force = t_hz_piece == cb_capture::kNone;
        hz_bump(kHzReplaced);
        return true;
    }
    if (read_now) return in_order(kHzOrderRead);
    Hoist n;
    n.src = src;
    n.src_off = src_off;
    n.map = src_map;
    n.to = e.buffer;
    n.to_off = to_off;
    n.bytes = bytes;
    n.dst = dst;
    n.made = ser;
    n.flip = hle_video_flip_count();
    n.index = index;
    n.gen = gen_of(e.word.load(std::memory_order_acquire));
    n.piece = t_hz_piece;
    n.force = t_hz_piece == cb_capture::kNone;  // (another source's copy: put first at once)
    e.hz_has = true;
    e.hz_at = static_cast<std::uint32_t>(g_hoist.size());
    g_hoist.push_back(n);
    e.settle.stamp_gpu(g.flushes);
    hz_bump(kHzFirst);
    return true;
}
}  // namespace

void homes_hz_piece(std::uint32_t piece) { t_hz_piece = piece; }
void homes_hz_copy_source() { hz_bump(kHzCopySource); }

// The copies waiting, at the recording's submission (gpu.cpp, before the rings join its uploads and they end): those to
// go now recorded into its uploads - one command a source and home block, no barrier of their own (the uploads' first
// barrier waits for every earlier submission's reads, their last orders the copies before every later read, a later
// batch's first barrier waits for their writes; their destinations are distinct homes, so any order): those read in
// this recording (or put first by a copy in order, or of another source), those waited kHzAgeFlips flips; the others
// wait on, their pieces held through the next submission; those whose home ended unread dropped.
void homes_hoist_submit_locked() {
    if (g_hoist.empty()) return;
    const std::uint64_t ser = hz_ser_now();
    const std::uint64_t flip = hle_video_flip_count();
    static std::vector<Hoist> order;
    static std::vector<VkBufferCopy> regions;
    static std::vector<std::uint32_t> pieces;
    order.clear();
    pieces.clear();
    std::uint64_t aged = 0;
    std::size_t keep = 0;
    for (std::size_t i = 0; i < g_hoist.size(); ++i) {
        Hoist& h = g_hoist[i];
        Home* e = home_at(h.index);
        if (!e || !e->hz_has || e->hz_at != i) continue;  // (another home's at that index now)
        const std::uint32_t w = e->word.load(std::memory_order_acquire);
        if (gen_of(w) != h.gen) {  // taken back and made again since
            e->hz_has = false;
            hz_bump(kHzDropGen);
            continue;
        }
        const bool read = e->hz_read.load(std::memory_order_relaxed) == ser;
        const std::uint32_t st = state_of(w);
        const bool alive = st == kLive || st == kEnded;
        if (h.force || read) {
            hz_bump(h.force && h.piece == cb_capture::kNone ? kHzNeedOnce : h.force ? kHzNeedOrder : kHzNeedRead);
            order.push_back(h);
            e->hz_has = false;
            continue;
        }
        if (!alive) {  // ended, its bytes never read since: nothing reads them
            e->hz_has = false;
            hz_bump(kHzDropEnded);
            continue;
        }
        // Its piece two or fewer before its writer comes to it again (the ring's lap), or waited kHzAgeFlips flips.
        const bool ring = cb_capture::pieces_before_reuse(h.piece) <= 2;
        if (ring || flip >= h.flip + kHzAgeFlips) {
            hz_bump(ring ? kHzNeedRing : kHzNeedAged);
            ++aged;
            order.push_back(h);
            e->hz_has = false;
            continue;
        }
        if (keep != i) g_hoist[keep] = h;
        e->hz_at = static_cast<std::uint32_t>(keep);
        ++keep;
        if (std::find(pieces.begin(), pieces.end(), h.piece) == pieces.end()) pieces.push_back(h.piece);
    }
    g_hoist.resize(keep);
    hz_bump(kHzCarried, keep);
    for (std::uint64_t m = g_hz_carried_max.load(std::memory_order_relaxed); keep > m && !g_hz_carried_max.compare_exchange_weak(m, keep);) {
    }
    // Their pieces held through the next recording's submission too (bound again at each one while they wait).
    for (const std::uint32_t p : pieces) cb_capture::bound(p, g.flushes + 1);
    if (aged > g_hz_burst.load(std::memory_order_relaxed)) {
        g_hz_burst.store(aged, std::memory_order_relaxed);
        g_hz_burst_flip.store(flip, std::memory_order_relaxed);
    }
    if (order.empty()) return;
    const bool begun = shadow_upload_open_locked() == VK_NULL_HANDLE;
    const VkCommandBuffer cmd = shadow_upload_cmd_locked();
    if (!cmd) {
        static std::atomic<int> said{0};
        if (said.fetch_add(1, std::memory_order_relaxed) < 4)
            host_log("gxvk homes: %zu copies put first with no uploads at the submission (dropped)", order.size());
        return;
    }
    if (begun) hz_bump(kHzBegun);
    for (const Hoist& h : order) {
        if (h.piece != cb_capture::kNone) {
            if (!cb_capture::piece_live(h.piece)) hz_bump(kHzPieceDead);
            if (std::find(pieces.begin(), pieces.end(), h.piece) == pieces.end()) {
                pieces.push_back(h.piece);
                cb_capture::bound(h.piece, g.flushes);  // (this submission reads it)
            }
        }
        if (hz_checks() && !h.applied) {
            if (Home* e = home_at(h.index)) hz_model_gpu(*e, h.to_off, h.map, h.bytes);
        }
    }
    std::sort(order.begin(), order.end(), [](const Hoist& a, const Hoist& b) {
        return a.src != b.src ? reinterpret_cast<std::uintptr_t>(a.src) < reinterpret_cast<std::uintptr_t>(b.src)
                              : reinterpret_cast<std::uintptr_t>(a.to) < reinterpret_cast<std::uintptr_t>(b.to);
    });
    for (std::size_t i = 0; i < order.size();) {
        std::size_t j = i;
        regions.clear();
        for (; j < order.size() && order[j].src == order[i].src && order[j].to == order[i].to; ++j)
            regions.push_back({order[j].src_off, order[j].to_off, order[j].bytes});
        vkCmdCopyBuffer(cmd, order[i].src, order[i].to, static_cast<std::uint32_t>(regions.size()), regions.data());
        g.transfers.fetch_add(1);
        i = j;
    }
    hz_bump(kHzSubs);
    hz_bump(kHzRecorded, order.size());
}

std::string homes_hoist_report() {
    using ull = unsigned long long;
    const double flips = static_cast<double>(std::max<std::uint64_t>(1, hle_video_flip_count()));
    ull v[kHzCounts];
    for (int k = 0; k < kHzCounts; ++k) v[k] = g_hz[k].load();
    const ull order = v[kHzOrderRead] + v[kHzOrderSeen] + v[kHzOrderBehind] + v[kHzOrderRange] + v[kHzOrderSource];
    std::string out;
    char b[1600];
    std::snprintf(b, sizeof(b),
                  "gxvk homes: copies waiting until read%s: %llu (%.2f a flip), %llu more taking an earlier one's place "
                  "(%.2f a flip), %llu recorded at %llu submissions (%.2f a flip; %.2f copies a flip; %llu uploads begun for them); "
                  "in order %llu (%.2f a flip): the home read earlier in the recording %llu, a later copy with a read of the "
                  "first between %llu, behind a copy in order %llu, another range %llu, a source the GPU writes %llu; "
                  "into an open batch %llu",
                  g_hoist_check ? " (BBHOST_GXVK_HOMES_WAIT=check)" : "",
                  v[kHzFirst], v[kHzFirst] / flips, v[kHzReplaced], v[kHzReplaced] / flips, v[kHzRecorded], v[kHzSubs], v[kHzSubs] / flips,
                  v[kHzRecorded] / flips, v[kHzBegun], order, order / flips, v[kHzOrderRead], v[kHzOrderSeen], v[kHzOrderBehind],
                  v[kHzOrderRange], v[kHzOrderSource], v[kHzOrderNow]);
    out += b;
    std::snprintf(b, sizeof(b),
                  "\ngxvk homes: copies waiting until read: recorded because read in their recording %llu (%.2f a flip), put first by "
                  "a copy in order %llu, of another source %llu, its ring piece two or fewer before reuse %llu, waited %llu flips %llu "
                  "(%.2f a flip; the two at most %llu at one submission, flip %llu); never made: their home ended unread %llu, taken back %llu; a piece not live at its "
                  "copy %llu; waiting at a submission %.1f on average, %llu at most; first reads of a home with a copy waiting - by "
                  "handle %llu, in a run part %llu, a spliced draw's or segment's handle %llu, its address %llu, by address %llu, a "
                  "copy back %llu; copy tokens whose source lies in a home %llu",
                  v[kHzNeedRead], v[kHzNeedRead] / flips, v[kHzNeedOrder], v[kHzNeedOnce], v[kHzNeedRing], static_cast<ull>(kHzAgeFlips), v[kHzNeedAged],
                  v[kHzNeedAged] / flips, static_cast<ull>(g_hz_burst.load()), static_cast<ull>(g_hz_burst_flip.load()), v[kHzDropEnded],
                  v[kHzDropGen], v[kHzPieceDead], static_cast<double>(v[kHzCarried]) / std::max<ull>(1, g.flushes),
                  static_cast<ull>(g_hz_carried_max.load()), v[kHzByHandle], v[kHzByPart], v[kHzBySplice], v[kHzBySpliceAddr],
                  v[kHzByAddress], v[kHzByCopyBack], v[kHzCopySource]);
    out += b;
    if (hz_checks()) {
        std::snprintf(b, sizeof(b),
                      "\ngxvk homes: copies waiting check: reads whose home the GPU would hold as the walk's order has it %llu, "
                      "differently %llu; reads a pending copy's source served %llu",
                      v[kHzCheckSame], v[kHzCheckDiff], v[kHzCheckPending]);
        out += b;
    }
    return out;
}

int homes_copy_in_locked(std::uint64_t dst, std::uint64_t bytes, VkBuffer src, VkDeviceSize src_off, const void* src_map, bool into_open_batch,
                         const void* cpu) {
    if (!gxvk_homes::made_on() || !bytes) return kHomeCopyNotHome;
    drain_locked();
    if (!g_ix.may_meet(dst, bytes)) return kHomeCopyNotHome;
    std::uint32_t index = 0;
    Home* e = index_meets(dst, bytes, &index);
    if (!e) return kHomeCopyNotHome;
    if (dst < e->memory || dst + bytes > e->memory + e->bytes) {
        // Across a home's edge (none expected: a copy-back writes its buffer whole): the home copied back and ended, the
        // copy as today.
        homes_end_meeting_locked(dst, bytes);
        bump(g_copies_refused);
        return kHomeCopyRefused;
    }
    if (!ready_for_copy(*e, dst, bytes)) {
        bump(g_copies_refused);
        return kHomeCopyRefused;
    }
    unsettle_locked(index, *e);  // (a settled home's capture goes first, on the GPU: this copy is newer)
    if (e->mirror && src_map) std::memcpy(e->mirror + (dst - e->memory), src_map, bytes);
    // (The captures' ring lies in memory the CPU reads well, or it is not read here: `src_map` may be write-combined.)
    kept_change(*e, dst, cpu ? cpu : src == g_ring_buf && g_ring_cached ? src_map : nullptr, bytes);
    e->differs.store(true, std::memory_order_relaxed);
    bump(g_copies_in);
    // Into the transfer batch open now (where the homes' copies defer: the caller's `into_open_batch`), at this point of
    // the stream, as a copy-back the copy versions refuse there goes - a home with no copy pending, whose older copy
    // could otherwise land after this one. No batch of its own later.
    if (hz_checks() && src_map) {
        hz_model(*e);
        std::memcpy(e->hz_cp + (dst - e->memory), src_map, bytes);
    }
    if (into_open_batch && !pending_of(*e) && !hz_entry(index, *e) &&
        copy_in_stream_locked(src, src_off, e->buffer, e->offset + (dst - e->memory), bytes)) {
        e->settle.stamp_gpu(g.flushes);
        e->hz_order = hz_ser_now();
        hz_bump(kHzOrderNow);
        hz_model_gpu(*e, e->offset + (dst - e->memory), src_map, bytes);
        bump(g_copies_now);
        return kHomeCopyTaken;
    }
    if (!settle_on() && hoist_locked(index, *e, dst, bytes, src, src_off, src_map)) return kHomeCopyTaken;
    // A newer copy over the same bytes takes the older one's place, as its batch would leave only it (a copy-back writes
    // its buffer whole: a constant buffer copied back twice between two passes is one copy). A draw that bound the older
    // one's source keeps it.
    if (pending_of(*e) && e->pend_epoch == g_pend_epoch && e->pend_at < g_pending.size()) {
        Pending& p = g_pending[e->pend_at];
        if (p.index == index && p.dst == dst && p.bytes == bytes) {
            p.src = src;
            p.src_off = src_off;
            p.map = src_map;
            if (src && std::find(g_pend_bufs.begin(), g_pend_bufs.end(), src) == g_pend_bufs.end()) g_pend_bufs.push_back(src);
            bump(g_copies_replaced);
            e->hz_order = hz_ser_now();
            return kHomeCopyTaken;
        }
        g_pend_overlap = true;
    }
    pend_push(index, *e, dst, bytes, src, src_off, src_map);
    pending_add(*e, 1);
    e->hz_order = hz_ser_now();
    return kHomeCopyTaken;
}

int homes_settle_in_locked(std::uint64_t dst, std::uint64_t bytes, std::uint32_t at, std::uint32_t piece) {
    if (!settle_on() || !bytes || at == cb_capture::kNone || !g_ring_buf) return kHomeCopyNotHome;
    drain_locked();
    std::uint32_t index = 0;
    Home* e = index_meets(dst, bytes, &index);
    if (!e || !e->map || dst < e->memory || !settle_takes(dst - e->memory, bytes, e->bytes)) return kHomeCopyNotHome;  // (the GPU path decides)
    // A GPU copy into it pending (one the captures missed, or a capture put in place there): this one goes on the GPU
    // after it, as before - the slot's capture is always newer than what is pending into its home.
    if (pending_of(*e) > (e->settle.settling() ? 1u : 0u)) {
        bump(g_settle_gpu_first);
        return kHomeCopyNotHome;
    }
    if (!ready_for_copy(*e, dst, bytes)) return kHomeCopyNotHome;  // (a whole copy-back: a new home counts as filled)
    if (e->mirror) std::memcpy(e->mirror, cb_capture::bytes_at(at), bytes);
    kept_change(*e, dst, cb_capture::bytes_at(at), bytes);  // (host-cached here)
    if (!e->settle.settling()) pending_add(*e, 1);
    e->differs.store(true, std::memory_order_relaxed);
    e->settle.set(at, piece, static_cast<std::uint32_t>(bytes));
    g_settle.add(index, e->settle);
    cb_capture::bound(piece, g.flushes);  // (its piece held through this submission: the settle comes no later)
    bump(g_settle_in);
    return kHomeCopyTaken;
}

void homes_retired_locked(std::uint64_t completed) {
    if (g_settle.empty()) return;
    const std::size_t n = g_settle.retire(
        completed,
        [](std::uint32_t index) -> Settle* {
            Home* e = home_at(index);
            return e ? &e->settle : nullptr;
        },
        [](std::uint32_t index, Settle& st) {
            Home* e = home_at(index);
            std::memcpy(e->map, cb_capture::bytes_at(st.at), st.bytes);
            pending_add(*e, -1);
            g_settled_bytes.fetch_add(st.bytes, std::memory_order_relaxed);
        });
    if (n) g_settled.fetch_add(n, std::memory_order_relaxed);
}

void homes_ring_made(VkBuffer buffer, VkDeviceAddress address, bool cached) {
    g_ring_buf = buffer;
    g_ring_addr = address;
    g_ring_cached = cached;
}

bool homes_ring_cached() { return g_settle_policy.load(std::memory_order_relaxed); }

int homes_copy_in_staged_locked(std::uint64_t dst, std::uint64_t bytes, const void* from) {
    if (!gxvk_homes::made_on() || !bytes) return kHomeCopyNotHome;
    drain_locked();
    if (!g_ix.may_meet(dst, bytes)) return kHomeCopyNotHome;
    Home* e = index_meets(dst, bytes, nullptr);
    if (!e) return kHomeCopyNotHome;
    DevBuffer sb;
    VkDeviceSize so = 0;
    if (dst >= e->memory && dst + bytes <= e->memory + e->bytes && acquire_staging_locked(sb, bytes, so)) {
        std::uint8_t once[home_bytes::kMost];  // (read once, for the home and for what is kept of it here)
        const void* cpu = nullptr;
        if (g.mesh_runs && bytes <= sizeof(once)) from = cpu = std::memcpy(once, from, bytes);
        std::memcpy(sb.map, from, bytes);
        const int r = homes_copy_in_locked(dst, bytes, sb.buffer, so, sb.map, false, cpu);
        if (r == kHomeCopyTaken) bump(g_copies_staged);
        return r;
    }
    return homes_copy_in_locked(dst, bytes, VK_NULL_HANDLE, 0, nullptr) == kHomeCopyNotHome ? kHomeCopyNotHome : kHomeCopyRefused;
}

int homes_pending_lookup_locked(std::uint64_t base, std::uint64_t bytes, Located* out) {
    if (!g_bind.load(std::memory_order_relaxed)) return kCopyVersionNone;
    return pending_lookup(base, bytes, out);
}

bool homes_pending_locked() { return !g_pending.empty(); }

bool homes_settled_locked() {
    if (!g_bind.load(std::memory_order_relaxed)) return true;
    drain_locked();
    return g_ev_n.load(std::memory_order_acquire) == g_ev_seen;
}

bool homes_before_transfer_locked(VkBuffer buffer, VkDeviceSize off, VkDeviceSize bytes) {
    if (std::find(g_pend_bufs.begin(), g_pend_bufs.end(), buffer) == g_pend_bufs.end()) return false;
    for (const Pending& p : g_pending) {
        if ((p.to == buffer && p.to_off < off + bytes && off < p.to_off + p.bytes) ||
            (p.src == buffer && p.src_off < off + bytes && off < p.src_off + p.bytes)) {
            homes_flush_locked();
            return true;
        }
    }
    return false;
}

namespace {
// The pending copies recorded into the transfer batch the caller has open (no pass is open; the callers see to it),
// newest first, each byte from the newest copy that has it - copies in one batch run in any order. Returns how many.
std::size_t record_pending_locked() {
    static std::vector<Pending> pending;
    pending.clear();
    pending.swap(g_pending);
    g_pend_sorted.clear();
    g_pend_bufs.clear();
    g_pend_maxlen = 0;
    g_pend_lo = ~0ull;
    g_pend_hi = 0;
    ++g_pend_epoch;
    const bool overlap = g_pend_overlap;
    g_pend_overlap = false;
    std::size_t copies = 0;
    if (hz_checks()) {
        for (const Pending& p : pending) {
            if (Home* e = home_at(p.index)) hz_model_gpu(*e, p.to_off, p.map, p.bytes);
        }
    }
    if (!overlap) {
        // One pending copy a home (the usual batch): no two share bytes, so they run in any order.
        for (const Pending& p : pending) {
            if (Home* e = home_at(p.index)) {
                if (pending_of(*e)) pending_add(*e, -1);
                e->settle.stamp_gpu(g.flushes);  // (a settle into it waits for this submission)
            }
            const VkBufferCopy region{p.src_off, p.to_off, p.bytes};
            DrawCmds* c = DrawCmds::open();
            if (!c || !c->copy_buffer(p.src, p.to, region)) rec().copy_buffer(p.src, p.to, 1, &region);
            g.transfers.fetch_add(1);
            ++copies;
        }
        pending.clear();
        return copies;
    }
    static std::map<std::uint64_t, std::uint64_t> covered;  // start -> end, disjoint, of the newer copies
    covered.clear();
    for (auto it = pending.rbegin(); it != pending.rend(); ++it) {
        const Pending& p = *it;
        if (Home* e = home_at(p.index)) {
            if (pending_of(*e)) pending_add(*e, -1);
            e->settle.stamp_gpu(g.flushes);
        }
        const std::uint64_t end = p.dst + p.bytes;
        auto copy_piece = [&](std::uint64_t lo, std::uint64_t hi) {
            const VkBufferCopy region{p.src_off + (lo - p.dst), p.to_off + (lo - p.dst), hi - lo};
            DrawCmds* c = DrawCmds::open();
            if (!c || !c->copy_buffer(p.src, p.to, region)) rec().copy_buffer(p.src, p.to, 1, &region);
            g.transfers.fetch_add(1);
            ++copies;
        };
        auto c = covered.upper_bound(p.dst);
        if (c != covered.begin() && std::prev(c)->second > p.dst) --c;
        for (std::uint64_t at = p.dst; at < end;) {
            if (c == covered.end() || c->first >= end) {
                copy_piece(at, end);
                break;
            }
            if (c->first > at) copy_piece(at, c->first);
            at = std::max(at, c->second);
            ++c;
        }
        std::uint64_t lo = p.dst, hi = end;
        auto m = covered.upper_bound(lo);
        if (m != covered.begin() && std::prev(m)->second >= lo) --m;
        while (m != covered.end() && m->first <= hi) {
            lo = std::min(lo, m->first);
            hi = std::max(hi, m->second);
            m = covered.erase(m);
        }
        covered.emplace(lo, hi);
    }
    g_flush_overwritten.fetch_add(pending.size() > copies ? pending.size() - copies : 0, std::memory_order_relaxed);
    pending.clear();
    return copies;
}
}  // namespace

// The pending copies into place: a batch of their own (no pass is open; the callers see to it).
void homes_flush_locked() {
    if (g_pending.empty()) return;
    begin_recording_locked();
    std::optional<DrawCmds> own;
    if (!DrawCmds::open() && !stream_on()) own.emplace(!g.profile && !g.has_checkpoints);
    if (DrawCmds* c = DrawCmds::open(); !c || !c->transfer_begin()) rec().transfer_barrier(true);
    const std::size_t copies = record_pending_locked();
    if (DrawCmds* c = DrawCmds::open(); !c || !c->transfer_end()) rec().transfer_barrier(false);
    g_flushes.fetch_add(1, std::memory_order_relaxed);
    g_flush_copies.fetch_add(copies, std::memory_order_relaxed);
}

bool homes_flush_in_batch_locked() {
    if (g_pending.empty()) return false;
    const std::size_t copies = record_pending_locked();
    g_flushes_shared.fetch_add(1, std::memory_order_relaxed);
    g_flush_copies.fetch_add(copies, std::memory_order_relaxed);
    return true;
}

void homes_compare_locked(std::uint32_t handle, std::uint64_t base, std::uint64_t bytes, const void* today) {
    Home* e = home_at(gxvk_homes::handle_index(handle));
    if (!e) return;
    const std::uint32_t w = e->word.load(std::memory_order_acquire);
    if (gen_of(w) != gxvk_homes::handle_gen(handle) || state_of(w) == kFree || base < e->memory || base >= e->memory + e->bytes) {
        bump(g_cmp_none);
        return;
    }
    if (base + bytes > e->memory + e->bytes) {  // past the buffer's end: the bytes it holds compared
        bump(g_cmp_past);
        bytes = e->memory + e->bytes - base;
    }
    if (!e->filled.load(std::memory_order_acquire)) {
        // A run part's draw - BBHOST_RUN_COMMIT's workers, which compare mode leaves on, several at once - fills nothing: a
        // home's fill records into the command processor's upload buffer, which no other thread may record into meanwhile
        // (on AMD's Windows driver the workers' fills wrecked it: vulkan-1.dll read the loader's magic as its dispatch). The
        // home's next use in order fills it, as bind mode's run parts leave it ("a run part's fill").
        if (run_part()) {
            bump(g_cmp_run_part);
            return;
        }
        fill_locked(*e);
    }
    if (!today || !e->mirror) {
        bump(today ? g_cmp_none : g_cmp_gpu);
        return;
    }
    if (settle_on() && e->map) {
        // Settled homes: what a binding by handle would read now - the capture while it is set, else the home's own bytes,
        // which the CPU's settles and the GPU copies wrote (not compared while a GPU copy into the home is pending or in
        // flight: its bytes are still to land).
        const std::uint64_t off = base - e->memory;
        if (pending_of(*e) > (e->settle.settling() ? 1u : 0u) || e->settle.gpu > g.completed_submits) {
            bump(g_cmp_settled_gpu);
        } else {
            const auto* view = e->settle.settling() ? static_cast<const std::uint8_t*>(cb_capture::bytes_at(e->settle.at)) + off : e->map + off;
            if (std::memcmp(view, today, bytes) == 0) {
                bump(g_cmp_settled_same);
            } else {
                bump(g_cmp_settled_diff);
                if (g_cmp_settled_logged.fetch_add(1, std::memory_order_relaxed) < 12) {
                    std::size_t k = 0;
                    const auto* b = static_cast<const std::uint8_t*>(today);
                    while (k < bytes && view[k] == b[k]) ++k;
                    host_log("gxvk homes compare: the settled home of 0x%llx (%u bytes) would bind other bytes than today's path at 0x%llx + %llu: "
                             "first at +%zu (%s %02x, today %02x)",
                             static_cast<ull>(e->memory), e->bytes, static_cast<ull>(base), static_cast<ull>(bytes), k,
                             e->settle.settling() ? "its capture" : "the home", view[k], b[k]);
                }
            }
        }
    }
    if (std::memcmp(e->mirror + (base - e->memory), today, bytes) == 0) {
        bump(g_cmp_same);
        return;
    }
    bump(g_cmp_diff);
    if (g_cmp_logged.fetch_add(1, std::memory_order_relaxed) < 12) {
        std::size_t at = 0;
        const auto* a = e->mirror + (base - e->memory);
        const auto* b = static_cast<const std::uint8_t*>(today);
        while (at < bytes && a[at] == b[at]) ++at;
        host_log("gxvk homes compare: the home of 0x%llx (%u bytes) would bind other bytes than today's path at 0x%llx + %llu: first at "
                 "+%zu (home %02x, today %02x)%s",
                 static_cast<ull>(e->memory), e->bytes, static_cast<ull>(base), static_cast<ull>(bytes), at, a[at], b[at],
                 pending_of(*e) ? ", a copy into it pending" : "");
    }
}

std::string homes_report() {
    if (!made_on()) return {};
    const Mode m = bind_on() ? Mode::kHandle : Mode::kCompare;
    static const char* const kNoName[kNoHomes] = {"not a constant buffer of default or dynamic usage", "bound as something else too", "CPU access", "size",
                                                  "the pool at its budget", "no device memory", "the table full", "before the device"};
    static const char* const kEndName[kEnds] = {"released", "replaced", "unmapped", "mapped by the CPU", "a GPU access across its edge or a walk's stores"};
    static const char* const kFallName[kFalls] = {"stale handle", "retired", "outside the home", "a run part's fill", "no bytes to fill from"};
    std::string nh, en, fl;
    char b[160];
    for (int k = 0; k < kNoHomes; ++k) {
        if (const std::uint64_t n = g_no_home[k].load()) {
            std::snprintf(b, sizeof(b), "%s%s %llu", nh.empty() ? "" : ", ", kNoName[k], static_cast<ull>(n));
            nh += b;
        }
    }
    for (int k = 0; k < kEnds; ++k) {
        if (const std::uint64_t n = g_ended[k].load()) {
            std::snprintf(b, sizeof(b), "%s%s %llu", en.empty() ? "" : ", ", kEndName[k], static_cast<ull>(n));
            en += b;
        }
    }
    for (int k = 0; k < kFalls; ++k) {
        if (const std::uint64_t n = g_fall[k].load()) {
            std::snprintf(b, sizeof(b), "%s%s %llu", fl.empty() ? "" : ", ", kFallName[k], static_cast<ull>(n));
            fl += b;
        }
    }
    const std::uint64_t held = g_kind_held[static_cast<int>(Kind::kConstant)].load(), peak = g_kind_peak[static_cast<int>(Kind::kConstant)].load();
    std::uint64_t blocks = 0;
    std::size_t live = 0, settling = 0;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        blocks = g_blocks.size();
    }
    {
        std::lock_guard<GpuMutex> lock(g.mu);
        live = g_ix.size();
        settling = g_settle.size();
    }
    char out[2400];
    std::snprintf(out, sizeof(out),
                  "gxvk homes: %s; made %llu (%llu KiB of constants), none for: %s; %zu live; the pool %llu blocks (%llu MiB) in %s, ranges held "
                  "%llu KiB now, %llu KiB at most of a %llu MiB line; ended: %s; taken back %llu, ranges freed %llu\n"
                  "gxvk homes: bindings by handle %llu (%llu after their buffer's end, %llu reading past the buffer's bytes), of a pending "
                  "copy's source %llu, after putting the copies in place first %llu, by address %llu (%llu with a copy pending; %llu a "
                  "pool's draw's, which its splice drew in order for %llu - a copy pending into the home since %llu, the others "
                  "ended, made again or with the homes' events waiting); by handle to today's path: %s; filled from their memory %llu (%llu written by the CPU into host memory), a whole copy-back first "
                  "%llu; copies in %llu (%llu staged, %llu refused, %llu taking a pending one's place, %llu into a transfer batch open then) in %llu batches of their own and %llu of the copy versions' (%llu copies, %llu "
                  "overwritten); copied back to their memory %llu (walks %llu, edges %llu, CPU maps %llu)",
                  m == Mode::kCompare ? (env_mode() == Mode::kCompare ? "compared beside today's path (BBHOST_GXVK_HOMES=compare)"
                                                                      : "compared beside today's path (a setup's switch at 2)")
                  : env_mode() == Mode::kAuto ? "bound by handle (on by default)"
                                              : "bound by handle (BBHOST_GXVK_HOMES=1)",
                  static_cast<ull>(g_made_n.load()), static_cast<ull>(g_made_bytes.load() >> 10), nh.empty() ? "none" : nh.c_str(), live,
                  static_cast<ull>(blocks), static_cast<ull>((blocks * kBlockBytes) >> 20),
                  g_policy.memory == Memory::kHost ? "host memory" : "device-local memory", static_cast<ull>(held >> 10),
                  static_cast<ull>(peak >> 10), static_cast<ull>(g_policy.line[static_cast<int>(Kind::kConstant)] >> 20), en.empty() ? "none" : en.c_str(),
                  static_cast<ull>(g_taken_back.load()),
                  static_cast<ull>(g_ranges_freed.load()), static_cast<ull>(g_bound.load()), static_cast<ull>(g_bound_ended.load()),
                  static_cast<ull>(g_bound_past.load()), static_cast<ull>(g_bound_pending.load()), static_cast<ull>(g_bound_flushed.load()),
                  static_cast<ull>(g_bound_addr.load()), static_cast<ull>(g_addr_pending.load()), static_cast<ull>(g_pool_addr.load()),
                  static_cast<ull>(g_splice_addr_fell.load()), static_cast<ull>(g_splice_addr_pending.load()), fl.empty() ? "none" : fl.c_str(),
                  static_cast<ull>(g_fills.load()), static_cast<ull>(g_fills_cpu.load()), static_cast<ull>(g_fill_skipped.load()),
                  static_cast<ull>(g_copies_in.load()),
                  static_cast<ull>(g_copies_staged.load()), static_cast<ull>(g_copies_refused.load()), static_cast<ull>(g_copies_replaced.load()),
                  static_cast<ull>(g_copies_now.load()),
                  static_cast<ull>(g_flushes.load()), static_cast<ull>(g_flushes_shared.load()),
                  static_cast<ull>(g_flush_copies.load()), static_cast<ull>(g_flush_overwritten.load()), static_cast<ull>(g_syncs.load()),
                  static_cast<ull>(g_sync_walk.load()), static_cast<ull>(g_sync_edge.load()), static_cast<ull>(g_sync_map.load()));
    std::string s = out;
    if (g_policy.flush == Flush::kCpu) {
        std::snprintf(out, sizeof(out),
                      "\ngxvk homes: settled by the CPU (BBHOST_GXVK_HOMES_FLUSH=cpu%s): copy-backs taken as captures %llu, settled into "
                      "their homes %llu (%llu KiB), on the list now %zu; bindings of a capture by handle %llu, by address %llu; captures put in "
                      "place on the GPU instead %llu, copy-backs after a GPU copy pending into their home %llu, captures dropped with "
                      "their homes %llu",
                      settle_on() ? "" : "; the pool's segments on: none settled", static_cast<ull>(g_settle_in.load()),
                      static_cast<ull>(g_settled.load()), static_cast<ull>(g_settled_bytes.load() >> 10), settling,
                      static_cast<ull>(g_bound_settling.load()), static_cast<ull>(g_addr_settling.load()), static_cast<ull>(g_unsettled.load()),
                      static_cast<ull>(g_settle_gpu_first.load()), static_cast<ull>(g_settle_dropped.load()));
        s += out;
    }
    std::snprintf(out, sizeof(out),
                  "\ngxvk homes: the command processor's lookups by address (BBHOST_GXVK_HOMES_RECORDS=%d): answered by the last range's memo "
                  "%llu, collected from the index %llu%s",
                  g_records, static_cast<ull>(g_range_memo.load()), static_cast<ull>(g_range_collected.load()),
                  (g_records & kRecordCompare) ? ("; compared with each range's own collect: " + std::to_string(g_range_cmp_same.load()) + " the same, " +
                                                  std::to_string(g_range_cmp_diff.load()) + " different")
                                                     .c_str()
                                               : "");
    s += out;
    if (m == Mode::kCompare) {
        std::snprintf(out, sizeof(out),
                      "\ngxvk homes compare: bindings of a home today's path made: %llu the same bytes as the home's, %llu different; not "
                      "compared: today's bytes still to land on the GPU (a GPU copy at a token, a version across an edge) %llu, no live home "
                      "%llu, a run part's home not filled yet %llu; %llu of them reading past the buffer's end (its bytes compared)",
                      static_cast<ull>(g_cmp_same.load()), static_cast<ull>(g_cmp_diff.load()), static_cast<ull>(g_cmp_gpu.load()),
                      static_cast<ull>(g_cmp_none.load()), static_cast<ull>(g_cmp_run_part.load()), static_cast<ull>(g_cmp_past.load()));
        s += out;
        if (g_policy.flush == Flush::kCpu) {
            std::snprintf(out, sizeof(out),
                          "\ngxvk homes compare: what a settled home would bind (its capture while set, else its own bytes): %llu the same as "
                          "today's path, %llu different; not compared (a GPU copy into the home still to land) %llu",
                          static_cast<ull>(g_cmp_settled_same.load()), static_cast<ull>(g_cmp_settled_diff.load()),
                          static_cast<ull>(g_cmp_settled_gpu.load()));
            s += out;
        }
    }
    return s;
}

// A device-loss report's question (gpu_internal.h buffer_memory_for_report): whether `b` is one of the pool's blocks,
// and with an offset into it, which home holds that offset. The pool's lock is only tried - GX's threads hold it while
// they make a home, the driver's allocation of a new block among it - and the homes' fields are read under it.
int homes_buffer_memory(VkBuffer b, bool offset_known, std::uint64_t offset, BufferMemory& out) {
    std::unique_lock<std::mutex> lk(g_mu, std::defer_lock);
    for (int k = 0; k < 50 && !lk.try_lock(); ++k) host_sleep_us(100);
    if (!lk.owns_lock()) return -1;
    std::size_t block = g_blocks.size();
    for (std::size_t k = 0; k < g_blocks.size(); ++k)
        if (g_blocks[k].buf.buffer == b) block = k;
    if (block == g_blocks.size()) return 0;
    const Block& bl = g_blocks[block];
    char t[160], d[480];
    // Where the memory policy put the blocks (homes_block_make): device-local - a block that found video memory full is
    // never made one - or host memory of the policy's type (BBHOST_GXVK_HOMES_MEMORY=host, the 4 GB setup's).
    const bool host = g_policy.memory == Memory::kHost;
    const char* where = host ? "host memory" : "device-local";
    std::snprintf(d, sizeof(d), "a home block of GX's constant buffers (block %zu of %zu, %llu MiB, %llu KiB of it given out) - %s%s%s",
                  block + 1, g_blocks.size(), static_cast<ull>(bl.buf.size >> 20), static_cast<ull>(bl.carved >> 10), where,
                  host ? ", " : "", host ? memory_type_words(g_policy.memory_type).c_str() : "");
    std::snprintf(t, sizeof(t), "a home block, %s", where);
    if (offset_known) {
        static const char* const kState[4] = {"free", "live", "ended", "mapped by the CPU"};
        for (std::uint32_t i = 0; i < g_next; ++i) {
            const Home* e = home_at(i);
            if (!e || e->block != static_cast<std::int32_t>(block) || offset < e->offset || offset - e->offset >= class_bytes(e->cls)) continue;
            const std::uint32_t st = state_of(e->word.load(std::memory_order_acquire));
            std::snprintf(t, sizeof(t), "the home of guest 0x%llx (+%llu of %u bytes, %s), %s", static_cast<ull>(e->memory),
                          static_cast<ull>(offset - e->offset), e->bytes, st < 4 ? kState[st] : "?", where);
            break;
        }
    }
    out.tag = t;
    out.detail = d;
    out.by_offset = true;
    return 1;
}

}  // namespace gpu
