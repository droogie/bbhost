// Host command lists (host/host_lists.h).
#include "host/host_lists.h"

#include "core/portable.h"
#include "hle/modules.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

// tests/host_lists_test.cpp builds this file with mutants: small wrong turns
// in the command processor's programs it switches on one
// at a time and must catch.
#ifdef HOST_LISTS_MUTANTS
extern int g_host_lists_mutant;
#define MUTANT(n) (g_host_lists_mutant == (n))
// ...and a hook it can put between a list's steps (make_region: 1 its entries taken, 2 before it is ready), to make
// another list or wait there as a second thread would.
extern void (*g_host_lists_make_hook)(int stage, std::uint64_t end);
#define MAKE_HOOK(stage, end) \
    do {                      \
        if (g_host_lists_make_hook) g_host_lists_make_hook((stage), (end)); \
    } while (0)
#else
#define MUTANT(n) false
#define MAKE_HOOK(stage, end) \
    do {                      \
    } while (0)
#endif

namespace host_lists {

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using ull = unsigned long long;

// A chunk's list, found by the chunk's end - the command buffer object's
// +0x8, which stays put while its +0x0 moves to each segment's start (GX moves
// it at every segment it submits), so all of a chunk's segments share one
// list. Entries are the packet's place in dwords from 64 MiB below the end
// (kMaxChunkBytes, the place's 24 bits) << 8 | its opcode, in the order
// written - which is the chunk's order, as the write pointer only moves
// forward through a chunk. A packet written at or before the last one
// recorded is the first of the chunk written over again (a command buffer
// reset in place, without a new chunk): every packet before it in this round
// would have come first, so all the list held is gone.
constexpr u64 kMaxChunkBytes = 64ull << 20;
constexpr u32 kOverflow = 1, kReady = 2, kDead = 4;
struct Region {
    u64 end = 0;                 // the key
    std::atomic<u64> lo{~0ull};  // the lowest segment start seen in the round under way: as far down as the chunk is known
    u32* entry = nullptr;
    u32 cap = 0;
    std::atomic<u32> count{0};
    std::atomic<u32> flags{0};
    // Its rounds: begun (rounds_since), and the last kRoundSeqs ones' places
    // in g_round_seq - a first packet, one written at or before the last one
    // recorded (the chunk written again from its start), or GX handing the
    // chunk out again.
    std::atomic<u32> rounds{0};
    std::atomic<u64> round_seq[4] = {};
    // The round under way's part submitted so far (note_submitted): the
    // round it was, and the end of the highest range submitted in it.
    std::atomic<u32> submitted_round{0};
    std::atomic<u64> submitted_to{0};
    bool arena = false;  // a chunk of one of GX's command arenas, found by their geometry (written before kReady)
};
constexpr u32 kRoundSeqs = 4;
// Every chunk round begun, counted (round_seq_now).
std::atomic<u64> g_round_seq{0};
// Leaf-safe: a new round of `r`.
void new_round(Region& r) {
    const u64 seq = g_round_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
    const u32 n = r.rounds.load(std::memory_order_relaxed);
    r.round_seq[n % kRoundSeqs].store(seq, std::memory_order_release);
    r.rounds.store(n + 1, std::memory_order_release);
}
u64 base_of(u64 end) { return end > kMaxChunkBytes ? end - kMaxChunkBytes : 0; }
constexpr u32 kRegions = 8192;
Region g_regions[kRegions];
std::atomic<u32> g_region_count{0};

// The chunk's end -> its region (index + 1; kNoRegion when it could not be
// made), open addressing.
constexpr u32 kSlots = 16384, kProbes = 64, kNoRegion = ~0u;
struct Slot {
    std::atomic<u64> key{0};
    std::atomic<u32> region{0};
};
Slot g_slots[kSlots];

// Every list's entries come out of one block, taken before any of the game's
// code runs: a chunk's list holds one entry per four of its dwords (a token's
// size) - at least 4096 - and one that fills up stops recording until the
// chunk starts over: its ranges are not covered.
constexpr u64 kPoolEntries = 16ull << 20;  // 64 MiB
u32* const g_pool = static_cast<u32*>(host_page_alloc(kPoolEntries * 4, false));
std::atomic<u64> g_pool_used{0};

std::atomic<u64> g_unkeyed{0}, g_unrecorded{0}, g_overflowed{0}, g_stale{0};

// GX's command arenas, as the arena's acquire meets them (note_arena): a
// packet in one belongs to the chunk the arena's geometry puts it in - its
// command buffer's +0x0 moves to each segment's start and its +0x8 down by
// each label GX carves from the chunk's end, so neither names the chunk.
struct Arena {
    u64 base = 0, end = 0, chunk = 0;
};
constexpr u32 kArenas = 8;
Arena g_arenas[kArenas];
std::atomic<u32> g_arena_count{0};
std::mutex g_arena_mu;

u32 slot_of(u64 key) { return static_cast<u32>(((key >> 3) * 0x9E3779B97F4A7C15ull) >> 50) & (kSlots - 1); }

// Leaf-safe: a new chunk's region, or kNoRegion when there is no room left. Its entries are the block's part its own
// fetch_add took: another thread's list made meanwhile has its own.
u32 make_region(u64 end, u64 begin, bool arena) {
    const u32 i = g_region_count.fetch_add(1, std::memory_order_acq_rel);
    if (i >= kRegions) return kNoRegion;
    Region& r = g_regions[i];
    const u64 cap = std::min<u64>(std::max<u64>((end - begin) / 16 + 64, 4096), 1u << 20);
    r.end = end;
    r.arena = arena;
    r.lo.store(begin, std::memory_order_relaxed);
    const u64 at = g_pool ? g_pool_used.fetch_add(cap, std::memory_order_relaxed) : kPoolEntries;
    MAKE_HOOK(1, end);
    if (at + cap > kPoolEntries) {
        r.flags.store(kReady | kDead, std::memory_order_release);
        return kNoRegion;
    }
    r.entry = g_pool + (MUTANT(14) ? g_pool_used.load(std::memory_order_relaxed) - cap : at);
    r.cap = static_cast<u32>(cap);
    new_round(r);
    MAKE_HOOK(2, end);
    r.flags.store(kReady, std::memory_order_release);
    return i + 1;
}

// Leaf-safe: the region of the chunk ending at `end`, made on its first packet.
Region* region_of(u64 end, u64 begin, bool arena) {
    const u32 h = slot_of(end);
    for (u32 p = 0; p < kProbes; ++p) {
        Slot& s = g_slots[(h + p) & (kSlots - 1)];
        u64 k = s.key.load(std::memory_order_acquire);
        if (k == 0) {
            if (s.key.compare_exchange_strong(k, end, std::memory_order_acq_rel)) {
                const u32 r = make_region(end, begin, arena);
                s.region.store(r, std::memory_order_release);
                return r == kNoRegion ? nullptr : &g_regions[r - 1];
            }
        }
        if (k != end) continue;
        u32 r;
        while ((r = s.region.load(std::memory_order_acquire)) == 0) {
            // Another thread is making it (a chunk's first two packets on
            // two threads: not one command buffer at a time).
        }
        if (r == kNoRegion) return nullptr;
        Region* region = &g_regions[r - 1];
        for (u64 lo = region->lo.load(std::memory_order_relaxed); begin < lo;) {
            if (region->lo.compare_exchange_weak(lo, begin, std::memory_order_relaxed)) break;
        }
        return region;
    }
    return nullptr;
}

// The submitting side's index of the regions by their end (hosted): every one (g_index), and those of no GX arena
// alone (g_index_other) - a command buffer freed and another begun inside its place leave two lists over one range
// there, while an arena's chunks never overlap.
std::mutex g_index_mu;
std::map<u64, u32> g_index;
std::map<u64, u32> g_index_other;
u32 g_indexed = 0;

void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

void sync_index_locked() {
    const u32 n = std::min(g_region_count.load(std::memory_order_acquire), kRegions);
    while (g_indexed < n) {
        Region& r = g_regions[g_indexed];
        // A region another thread is still making (make_region: a few instructions from its count to kReady) is waited
        // for: a list made after it may be the one a range needs.
        u32 f = r.flags.load(std::memory_order_acquire);
        if (!(f & kReady) && MUTANT(15)) break;
        for (u32 spin = 0; !(f & kReady); ++spin, f = r.flags.load(std::memory_order_acquire)) {
            if (spin < 4096) {
                cpu_pause();
            } else {
                std::this_thread::yield();
            }
        }
        if (!(f & kDead)) {
            g_index[r.end] = g_indexed;
            if (!r.arena) g_index_other[r.end] = g_indexed;
        }
        ++g_indexed;
    }
}

// The newest round a region began (0: none).
u64 latest_round(const Region& r) {
    const u32 n = r.rounds.load(std::memory_order_acquire);
    return n ? r.round_seq[(n - 1) % kRoundSeqs].load(std::memory_order_acquire) : 0;
}

bool in_arena(u64 va) {
    for (u32 i = 0, n = g_arena_count.load(std::memory_order_acquire); i < n; ++i)
        if (va >= g_arenas[i].base && va < g_arenas[i].end) return true;
    return false;
}

// The region whose chunk holds [va, va + bytes). In a GX arena, whose chunks never overlap: the first that ends at or
// past the range's end and reaches down to va. Anywhere else, of every list that holds the range - a chunk's end lies
// at most kMaxChunkBytes past its start - the one whose latest round began last: a command buffer begun inside a freed
// one's place has the newer list.
Region* containing(u64 va, std::size_t bytes) {
    std::lock_guard<std::mutex> lk(g_index_mu);
    sync_index_locked();
    const u64 hi = va + bytes;
    if (in_arena(va) || MUTANT(12)) {
        auto it = g_index.lower_bound(hi);
        for (int k = 0; k < 4 && it != g_index.end(); ++k, ++it) {
            Region& r = g_regions[it->second];
            if (r.lo.load(std::memory_order_relaxed) <= va && va >= base_of(r.end)) return &r;
        }
        return nullptr;
    }
    Region* best = nullptr;
    u64 best_seq = 0;
    for (auto it = g_index_other.lower_bound(hi); it != g_index_other.end() && it->first <= va + kMaxChunkBytes; ++it) {
        Region& r = g_regions[it->second];
        if (r.lo.load(std::memory_order_relaxed) > va || va < base_of(r.end)) continue;
        const u64 seq = latest_round(r);
        if (r.lo.load(std::memory_order_relaxed) > va) continue;  // (begun again meanwhile, further up: note)
        if (!best || seq > best_seq) {
            best = &r;
            best_seq = seq;
        }
    }
    return best;
}

// What a list carries: what the command processor acts on (gnm_exec.cpp
// execute_packet) - our tokens, the labels, the waits, the indirect buffers -
// and what would do something on the console that nothing here does, so that
// one of those is counted there, and logged, rather than lost: predication,
// data written inline or moved by DMA, the occlusion counters' dumps, the
// constant engine, a draw or a dispatch packet. Not: data and markers (NOPs of
// no token), the register, base and index-state packets, which only draw and
// dispatch packets read, and what does nothing to memory or a picture (cache
// actions, context control, and the like).
bool carried(u32 op, const u32* body, std::size_t n) {
    switch (op) {
        case 0x10:
            if (!n) return false;
            switch (body[0]) {
                case kGxNativeMagic: case kGxCopyMagic: case kGxFillMagic: case kGxUploadMagic: case kGxImageCopyMagic:
                case kGxClearMagic: case kGxCountCopyMagic: case kGxScaleformMagic: case kGxDispatchMagic: case kGxYebisMagic:
                case kGxBarrierMagic: case kGxQueryMagic: case kGxReleaseMagic: case kGxArenaRetireMagic: case kGxListMagic:
                    return true;
                default: return false;
            }
        case 0x46:  // EVENT_WRITE: only the occlusion counters' dump (PixelPipeStatDump, index ZpassDone) does anything
            return n >= 1 && (body[0] & 0x3f) == 57 && ((body[0] >> 8) & 0xf) == 1;
        case 0x15: case 0x16:                        // DISPATCH_DIRECT, DISPATCH_INDIRECT
        case 0x20:                                   // SET_PREDICATION
        case 0x24: case 0x25: case 0x27: case 0x2d: case 0x35:  // the draw packets
        case 0x33: case 0x3f:                        // INDIRECT_BUFFER_CONST, INDIRECT_BUFFER
        case 0x37:                                   // WRITE_DATA
        case 0x3c:                                   // WAIT_REG_MEM
        case 0x47: case 0x48: case 0x49:             // EVENT_WRITE_EOP, _EOS, RELEASE_MEM
        case 0x50:                                   // DMA_DATA
        case 0x81: case 0x83: case 0x84: case 0x85: case 0x86: case 0x88:  // the constant engine
            return true;
        default: return false;
    }
}

}  // namespace

bool acted_on(u32 op, const u32* body, std::size_t n) { return carried(op, body, n); }

void note(u64 cb, u64 va, u32 op) {
    u64 begin, end;
    std::memcpy(&begin, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(cb)), 8);
    std::memcpy(&end, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(cb + 8)), 8);
    if (va < begin || va >= end || end - begin > kMaxChunkBytes) {
        g_unkeyed.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // The chunk: an arena's by its geometry, any other by its end.
    u64 key = end, lo = begin;
    bool arena = false;
    for (u32 i = 0, n = g_arena_count.load(std::memory_order_acquire); i < n; ++i) {
        const Arena& a = g_arenas[i];
        if (va >= a.base && va < a.end) {
            lo = a.base + (va - a.base) / a.chunk * a.chunk;
            key = lo + a.chunk;
            arena = true;
            break;
        }
    }
    Region* r = region_of(key, lo, arena);
    if (!r) {
        g_unrecorded.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const u32 at = static_cast<u32>((va - base_of(key)) >> 2);
    u32 n = r->count.load(std::memory_order_relaxed);
    if (n && (r->entry[n - 1] >> 8) >= at) {
        n = 0;
        r->flags.fetch_and(~kOverflow, std::memory_order_relaxed);
        // The chunk starts over where this command buffer does. An older, longer one with the same end reached further
        // down, into memory that may be another's by now - a live one's that ends where this one starts, whose ranges
        // this list, the newer, would claim. (Before the round counts: a lookup that sees the round sees this, asked again.)
        if (!MUTANT(16)) r->lo.store(lo, std::memory_order_relaxed);
        new_round(*r);
    }
    if (n >= r->cap) {
        if (!(r->flags.fetch_or(kOverflow, std::memory_order_relaxed) & kOverflow)) g_overflowed.fetch_add(1, std::memory_order_relaxed);
        r->count.store(n, std::memory_order_release);
        return;
    }
    r->entry[n] = (at << 8) | (op & 0xff);
    r->count.store(n + 1, std::memory_order_release);
}

void note_arena(u64 base, u64 chunk_bytes, u64 chunks) {
    if (!chunk_bytes || !chunks) return;
    std::lock_guard<std::mutex> lk(g_arena_mu);
    const u32 n = g_arena_count.load(std::memory_order_relaxed);
    for (u32 i = 0; i < n; ++i)
        if (g_arenas[i].base == base) return;
    if (n == kArenas) return;
    g_arenas[n] = Arena{base, base + chunk_bytes * chunks, chunk_bytes};
    g_arena_count.store(n + 1, std::memory_order_release);
}

void chunk_handed_out(u64 chunk_va, std::size_t chunk_bytes) {
    std::lock_guard<std::mutex> lk(g_index_mu);
    sync_index_locked();
    // The chunk's list: the region whose end lies inside the chunk.
    for (auto it = g_index.upper_bound(chunk_va); it != g_index.end() && it->first <= chunk_va + chunk_bytes; ++it) {
        Region& r = g_regions[it->second];
        r.flags.fetch_and(~kOverflow, std::memory_order_relaxed);
        r.count.store(0, std::memory_order_release);
        r.lo.store(chunk_va, std::memory_order_relaxed);
        new_round(r);
    }
}

u64 round_seq_now() { return g_round_seq.load(std::memory_order_acquire); }

void note_submitted(u64 va, std::size_t bytes) {
    if (!bytes) return;
    Region* r = containing(va, bytes);
    if (!r) return;
    const u32 n = r->rounds.load(std::memory_order_acquire);
    if (r->submitted_round.load(std::memory_order_relaxed) != n) {
        r->submitted_to.store(0, std::memory_order_relaxed);
        r->submitted_round.store(n, std::memory_order_release);
    }
    if (va + bytes > r->submitted_to.load(std::memory_order_relaxed)) r->submitted_to.store(va + bytes, std::memory_order_release);
}

int rounds_since(u64 va, std::size_t bytes, u64 seq, Reuse* out) {
    if (!seq) return 0;
    Region* r = containing(va, bytes);
    if (!r) return 0;
    const u32 n = r->rounds.load(std::memory_order_acquire);
    int later = 0;
    u64 first = ~0ull;
    for (u32 k = 0; k < kRoundSeqs && k < n; ++k) {
        const u64 s = r->round_seq[(n - 1 - k) % kRoundSeqs].load(std::memory_order_acquire);
        if (s <= seq) break;  // newest first: the rest began before too
        ++later;
        first = s;
    }
    if (!later || !out) return later;
    out->chunk_end = r->end;
    out->chunk_lo = r->lo.load(std::memory_order_relaxed);
    out->rounds_later = later == static_cast<int>(kRoundSeqs) ? -1 : later;
    out->first_seq = first;
    // How far the round under way has written: its last packet recorded.
    const u32 c = r->count.load(std::memory_order_acquire);
    out->written_to = c ? base_of(r->end) + static_cast<u64>(r->entry[c - 1] >> 8) * 4 : 0;
    out->arena = false;
    for (u32 i = 0, na = g_arena_count.load(std::memory_order_acquire); i < na; ++i) {
        out->arena = out->arena || (va >= g_arenas[i].base && va < g_arenas[i].end);
    }
    // Before the round's submission of that place: the copy made at the
    // submission takes what lands there.
    out->unsubmitted = r->submitted_round.load(std::memory_order_acquire) != n || va >= r->submitted_to.load(std::memory_order_acquire);
    return later;
}

void take(u64 va, std::size_t bytes, Taken* out) {
    out->entries.clear();
    out->state = Taken::kNoList;
    Region* r = containing(va, bytes);
    if (!r) return;
    if (r->flags.load(std::memory_order_acquire) & kOverflow) {
        out->state = Taken::kOverflowed;
        return;
    }
    const u32 n = r->count.load(std::memory_order_acquire);
    const u64 base = base_of(r->end);
    const u32 lo = static_cast<u32>((va - base) >> 2), hi = lo + static_cast<u32>(bytes >> 2);
    const u32* e = r->entry;
    std::size_t i = static_cast<std::size_t>(std::lower_bound(e, e + n, lo << 8) - e);
    for (; i < n && (e[i] >> 8) < hi; ++i) {
        // The packet still there - its header, and for a NOP a token's magic:
        // an entry left from a chunk's earlier round that its new round wrote
        // no such packet over is not.
        u32 head[2];
        std::memcpy(head, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(base + static_cast<u64>(e[i] >> 8) * 4)), 8);
        const u32 hdr = head[0];
        if ((hdr >> 30) != 3 || ((hdr >> 8) & 0xff) != (e[i] & 0xff) || !carried(e[i] & 0xff, head + 1, ((hdr >> 16) & 0x3fff) + 1)) {
            g_stale.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        out->entries.push_back((((e[i] >> 8) - lo) << 8) | (e[i] & 0xff));
    }
    out->state = Taken::kTaken;
}

namespace {

// The handoff's counts (hand_over), and why a range had no list to hand over
// (it is then NOP-only, or not run: host/cp_handover.h).
const char* const kHrName[kRefusals] = {"no list (a chunk with no packet recorded)", "a list that filled up", "a packet past the range's end",
                                        "the proof found a packet the list does not account for",
                                        "a list with no packet for a range that holds one"};
std::atomic<u64> g_hand_ranges{0}, g_hand_bytes_in{0}, g_hand_bytes_out{0}, g_hand_refused[kRefusals] = {}, g_hand_proof_op[256] = {};

bool g_prove = [] {
    const char* e = std::getenv("BBHOST_HOST_LISTS_PROVE");
    return e && e[0] == '1';
}();

u32 dword_at(u64 va) {
    u32 v;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va)), 4);
    return v;
}

// Whether [va, va + bytes) holds a packet the command processor acts on, its headers walked as proven walks them: a
// list with none for it is not the range's (kRefEmpty).
bool holds_carried(u64 va, std::size_t bytes) {
    const std::size_t dwords = bytes / 4;
    for (std::size_t k = 0; k < dwords;) {
        const u32 hdr = dword_at(va + k * 4);
        if ((hdr >> 30) != 3) {
            ++k;
            continue;
        }
        const std::size_t len = 2 + ((hdr >> 16) & 0x3fff);
        if (k + len > dwords) return false;
        const u32 body[1] = {dword_at(va + k * 4 + 4)};
        if (carried((hdr >> 8) & 0xff, body, len - 1)) return true;
        k += len;
    }
    return false;
}
std::atomic<bool> g_empty_said{false};

// The proof: the range's headers, walked as the command processor walks them
// (type-3 packets by their counts, anything else a dword), against the list:
// each packet it acts on listed at its place, nothing else listed.
bool proven(u64 va, std::size_t bytes, const Taken& t) {
    const std::size_t dwords = bytes / 4;
    std::size_t e = 0;
    for (std::size_t k = 0; k < dwords;) {
        const u32 hdr = dword_at(va + k * 4);
        if ((hdr >> 30) != 3) {
            ++k;
            continue;
        }
        const u32 op = (hdr >> 8) & 0xff;
        const std::size_t len = 2 + ((hdr >> 16) & 0x3fff);
        if (k + len > dwords) return false;
        u32 body[1] = {len > 1 ? dword_at(va + k * 4 + 4) : 0};
        const bool listed = e < t.entries.size() && (t.entries[e] >> 8) == k;
        if (carried(op, body, len - 1)) {
            if (!listed || (t.entries[e] & 0xff) != op) {
                g_hand_proof_op[op].fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            ++e;
        } else if (listed) {
            g_hand_proof_op[op].fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        k += len;
    }
    return e == t.entries.size();
}

}  // namespace

const char* refusal_name(int why) { return why >= 0 && why < kRefusals ? kHrName[why] : "?"; }

int copy_listed(u64 va, std::size_t bytes, const Taken& t, std::vector<std::uint8_t>* out, std::vector<Packet>* packets) {
    if (packets) packets->clear();
    if (t.state == Taken::kNoList) return kRefNoList;
    if (t.state == Taken::kOverflowed) return kRefOverflowed;
    if (t.entries.empty() && !MUTANT(13) && holds_carried(va, bytes)) {
        if (!g_empty_said.exchange(true, std::memory_order_relaxed)) {
            std::string dw;
            for (std::size_t k = 0; k < 16 && k < bytes / 4; ++k) {
                char b[16];
                std::snprintf(b, sizeof b, " %08x", dword_at(va + k * 4));
                dw += b;
            }
            host_log("host-lists: a range whose list gives no packet though it holds one the command processor acts on (0x%llx, %zu "
                     "bytes), not run - first dwords:%s; each one counted on the exit line",
                     static_cast<ull>(va), bytes, dw.c_str());
        }
        return kRefEmpty;
    }
    if (g_prove && !proven(va, bytes, t)) return kRefProof;
    out->clear();
    const u64 end = va + bytes;
    for (std::size_t i = 0; i < t.entries.size(); ++i) {
        const u32 e = t.entries[i];
        const u64 at = va + static_cast<u64>(e >> 8) * 4;
        const u32 hdr = dword_at(at);
        const std::size_t len = 4 * (2 + ((hdr >> 16) & 0x3fff));
        if (at + len > end) return kRefPastEnd;
        if (packets && !(MUTANT(2) && i + 1 == t.entries.size())) {
            packets->push_back({static_cast<u32>(out->size() / 4) + (MUTANT(3) ? 1u : 0u), static_cast<u32>(len / 4) - (MUTANT(1) ? 1u : 0u)});
        }
        const auto* p = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(at));
        out->insert(out->end(), p, p + len);
    }
    if (MUTANT(11)) {
        g_hand_ranges.fetch_add(1, std::memory_order_relaxed);  // (the handoff's count bumped by a call's copy)
    }
    return -1;
}

bool hand_over(u64 va, std::size_t bytes, const Taken& t, std::vector<std::uint8_t>* out, std::vector<Packet>* packets, int* why) {
    const int refused = copy_listed(va, bytes, t, out, packets);
    if (why) *why = refused;
    if (refused >= 0) {
        g_hand_refused[refused].fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    g_hand_ranges.fetch_add(1, std::memory_order_relaxed);
    g_hand_bytes_in.fetch_add(bytes, std::memory_order_relaxed);
    g_hand_bytes_out.fetch_add(out->size(), std::memory_order_relaxed);
    return true;
}

bool nop_only(const u32* p, std::size_t dwords) {
    for (std::size_t k = 0; k < dwords;) {
        const u32 hdr = p[k];
        const u32 type = hdr >> 30;
        if (type == 3) {
            const std::size_t n = ((hdr >> 16) & 0x3fff) + 1;
            const u32 op = (hdr >> 8) & 0xff;
            if (op != 0x10 && !MUTANT(5)) return false;
            if (k + 1 + n > dwords && !MUTANT(6)) return false;  // (the walk steps a dword at a time into its body)
            if (k + 1 + n > dwords) return true;
            // A token's three dwords, its magic written over, the walk says so (gnm_exec.cpp note_token_shape).
            if (n == 3 && !MUTANT(7)) return false;
            if (carried(op, p + k + 1, n) && !MUTANT(4)) return false;
            k += 1 + n;
            continue;
        }
        if (type == 2 || hdr == 0) {
            ++k;
            continue;
        }
        return false;  // a dword the walk would step over as unparsable
    }
    return true;
}

bool ce_inert_packet(u32 op, const u32* body, std::size_t n) {
    if (MUTANT(10)) return true;
    switch (op) {
        case 0x10: return !carried(op, body, n);  // a NOP of no token
        case 0x80:                                // LOAD_CONST_RAM (memory into constant RAM)
        case 0x81:                                // WRITE_CONST_RAM
        case 0x84:                                // INCREMENT_CE_COUNTER
        case 0x88:                                // WAIT_ON_DE_COUNTER_DIFF
            return true;
        case 0x83: return MUTANT(8);              // DUMP_CONST_RAM: constant RAM into memory
        case 0x33: case 0x3f: return MUTANT(9);   // INDIRECT_BUFFER_CONST, INDIRECT_BUFFER
        default: return false;
    }
}

bool ce_inert(const u32* p, std::size_t dwords) {
    // As the constant engine steps through a buffer: a type-3 packet by its count (one that runs past the end ends the
    // buffer), a type-2 dword alone, any other header with its count.
    for (std::size_t k = 0; k < dwords;) {
        const u32 hdr = p[k];
        const u32 type = hdr >> 30;
        if (type != 3) {
            const std::size_t adv = type == 2 ? 1u : 2u + ((hdr >> 16) & 0x3fff);
            if (adv > dwords - k) return true;
            k += adv;
            continue;
        }
        const std::size_t n = ((hdr >> 16) & 0x3fff) + 1;
        if (1 + n > dwords - k) return true;
        if (!ce_inert_packet((hdr >> 8) & 0xff, p + k + 1, n)) return false;
        k += 1 + n;
    }
    return true;
}

void report() {
    const u32 regions = std::min(g_region_count.load(), kRegions);
    {
        // The chunks begun again most often (each list's rounds): a ring of
        // command buffers the game cycles through, by how fast it does.
        u32 top[4] = {}, n = 0;
        for (u32 i = 0; i < regions; ++i) {
            const u32 rounds = g_regions[i].rounds.load(std::memory_order_relaxed);
            u32 k = n < 4 ? n++ : 4;
            while (k > 0 && g_regions[top[k - 1]].rounds.load(std::memory_order_relaxed) < rounds) {
                if (k < 4) top[k] = top[k - 1];
                --k;
            }
            if (k < 4) top[k] = i;
        }
        std::string most;
        for (u32 k = 0; k < n; ++k) {
            const Region& r = g_regions[top[k]];
            char b[96];
            std::snprintf(b, sizeof b, "%s 0x%llx..0x%llx %u", k ? "," : "", static_cast<ull>(r.lo.load()), static_cast<ull>(r.end),
                          r.rounds.load());
            most += b;
        }
        host_log("host-lists: %llu chunk rounds begun; the chunks begun most often (start..end rounds):%s",
                 static_cast<ull>(g_round_seq.load()), most.empty() ? " none" : most.c_str());
    }
    host_log("host-lists: %u chunks' lists (%.1f MiB of entries set aside); packets not recorded: %llu outside their command "
             "buffer's chunk, %llu with no room for another list, %llu lists filled up; %llu entries left from a chunk's earlier round "
             "dropped when taken",
             regions, static_cast<double>(g_pool_used.load()) * 4 / (1 << 20), static_cast<ull>(g_unkeyed.load()),
             static_cast<ull>(g_unrecorded.load()), static_cast<ull>(g_overflowed.load()), static_cast<ull>(g_stale.load()));
    const auto by_op = [](const std::atomic<u64>* v) {
        std::string s;
        for (int op = 0; op < 256; ++op) {
            if (const u64 k = v[op].load()) {
                char b[32];
                std::snprintf(b, sizeof b, "%s 0x%02x %llu", s.empty() ? "" : ",", op, static_cast<ull>(k));
                s += b;
            }
        }
        return s.empty() ? std::string(" none") : s;
    };
    std::string why;
    for (int k = 0; k < kRefusals; ++k) {
        if (const u64 v = g_hand_refused[k].load()) why += std::string(why.empty() ? " " : "; ") + kHrName[k] + " " + std::to_string(v);
    }
    host_log("host-lists (handoff): %llu submitted ranges went to the command processor as their lists' packets (%.1f MiB of command "
             "buffer as %.1f MiB); refused (NOP-only, or not run):%s%s%s",
             static_cast<ull>(g_hand_ranges.load()), static_cast<double>(g_hand_bytes_in.load()) / (1 << 20),
             static_cast<double>(g_hand_bytes_out.load()) / (1 << 20), why.empty() ? " none" : why.c_str(),
             g_prove ? "; the packets the proof refused ranges by:" : "", g_prove ? by_op(g_hand_proof_op).c_str() : "");
}

}  // namespace host_lists
