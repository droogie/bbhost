// Stage 4b.5 (S6): a GX list as one token (host/gxvk_list_token.h).
#include "host/gxvk_list_token.h"

#include "core/portable.h"
#include "hle/modules.h"
#include "host/gpu.h"
#include "host/gxvk_lists.h"
#include "host/gxvk_lists_internal.h"
#include "host/host_lists.h"
#include "log.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

// tests/gxvk_list_token_test.cpp builds this file with mutants: small wrong
// turns it switches on one at a time and must catch.
#ifdef GXVK_LIST_TOKEN_MUTANTS
extern int g_list_token_mutant;
#define MUTANT(n) (g_list_token_mutant == (n))
#else
#define MUTANT(n) false
#endif

namespace list_token {

namespace detail {
// A program's states (the pool's slots): free, building (the pool's), ready (for its execution's submission to claim),
// taken (a job's, until the command processor is done with it). One built at a submission is the job's from the start.
enum State : std::uint32_t { kFree, kBuilding, kReady, kTaken };
struct Item {
    std::uint32_t at, n;  // in dwords: where in `dwords`, and how many (the header among them)
};
}  // namespace detail

// A list's program: its spans and the packets the command processor acts on in them, in order, whole.
struct Program {
    std::atomic<std::uint32_t> state{detail::kFree};
    std::uint64_t list = 0;
    std::uint32_t seq = 0;  // the recording's identity (gxvk_lists::token_seq_next)
    std::uint32_t nspans = 0;
    std::uint64_t span_va[gxvk_lists::kExecSpans] = {};
    std::uint32_t span_bytes[gxvk_lists::kExecSpans] = {};
    std::vector<std::uint32_t> span_items;  // the item each span begins at; nspans + 1 entries
    std::vector<std::uint32_t> dwords;
    std::vector<detail::Item> items;
    // The items as the command processor runs them, and the heads' members (the pool's, S6.1).
    std::vector<RunItem> run;
    std::vector<std::uint64_t> members;
};

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using ull = unsigned long long;
using gxvk_lists::detail::kRecSpans;
using namespace detail;
static_assert(kRecSpans == gxvk_lists::kExecSpans, "a list record and an execution keep the same spans");

// The pool's programs, keyed by the list's first span - where its recording began in its context's chunk, which differs
// from one recording of a list object to the next. ~50 lists a flip, each claimed by its submission within a frame or
// two of its close. Made at the first use (only with the switch on).
constexpr u32 kPrograms = 4096;
Program* programs() {
    static Program* const p = new Program[kPrograms];
    return p;
}
Program& slot_of(u64 first_span) { return programs()[((first_span >> 2) * 0x9e3779b97f4a7c15ull) >> 52 & (kPrograms - 1)]; }

// Why a closed list has no program from the pool.
enum NoProgram : int { kNpRecordFull, kNpPartial, kNpNoSeq, kNpNoSpans, kNpSpans, kNpSlotBusy, kNpNoHostList, kNpOverflowed, kNpPastEnd, kNpKinds };
const char* const kNpName[kNpKinds] = {"a record closed full (not the list's end)", "its draws in more than one record",
                                       "no recording identity", "no span", "more spans than a record keeps", "its slot busy",
                                       "a span with no host list", "a span's host list filled up", "a packet past its span's end"};
std::atomic<u64> g_closed{0}, g_built{0}, g_built_items{0}, g_np[kNpKinds] = {};
// What the programs hold (S6.1's runner has to take each kind): the GX tokens by magic, every other packet by opcode.
constexpr u32 kTokenKinds = 16;
const u32 kTokenMagic[kTokenKinds] = {kGxNativeMagic, kGxCopyMagic,   kGxFillMagic,     kGxUploadMagic,   kGxImageCopyMagic, kGxClearMagic,
                                      kGxCountCopyMagic, kGxScaleformMagic, kGxDispatchMagic, kGxYebisMagic, kGxBarrierMagic,  kGxQueryMagic,
                                      kGxReleaseMagic,  kGxArenaRetireMagic, kGxListMagic,   0};
const char* const kTokenName[kTokenKinds] = {"draw", "copy", "fill", "upload", "image copy", "clear", "count copy", "Scaleform", "dispatch",
                                              "YEBIS", "barrier", "query", "release", "arena retirement", "list", "other NOP"};
std::atomic<u64> g_items_token[kTokenKinds] = {}, g_items_op[256] = {};
void count_item(const u32* packet, u32 n) {
    const u32 op = (packet[0] >> 8) & 0xff;
    if (op == 0x10 && n >= 2) {
        u32 k = 0;
        while (k + 1 < kTokenKinds && kTokenMagic[k] != packet[1]) ++k;
        g_items_token[k].fetch_add(1, std::memory_order_relaxed);
    } else {
        g_items_op[op].fetch_add(1, std::memory_order_relaxed);
    }
}

// The submissions' programs: the pool's claimed, the ones built there, and why an executed list's spans went without.
const char* const kSmName[kSmKinds] = {"the job's ranges from its first span not its spans", "a constant-engine buffer beside a span",
                                       "more spans than kept", "a span with no host list", "a span's host list filled up",
                                       "a packet past its span's end"};
std::atomic<u64> g_sub_claimed{0}, g_sub_built{0}, g_sub_built_items{0}, g_sub_pool_building{0}, g_sm[kSmKinds] = {};
// The ones built at the submissions, kept for the next (their vectors' room with them).
std::mutex g_free_mu;
std::vector<Program*> g_free;
u64 g_sub_made = 0, g_sub_live = 0, g_sub_live_most = 0;  // (under g_free_mu)

// The command processor: the list tokens met, and how each program met agreed with the token met last.
std::atomic<u64> g_tokens{0}, g_tokens_empty{0}, g_tokens_no_program{0}, g_order_agree{0};
enum OrderMiss : int { kOmNoToken, kOmList, kOmSeq, kOmSpans, kOmFirstSpan, kOmKinds };
const char* const kOmName[kOmKinds] = {"no list token before it", "another list's token", "another recording's token",
                                       "a token with another count of spans", "not at the range of its first span"};
std::atomic<u64> g_om[kOmKinds] = {};
std::atomic<int> g_om_said{0};
// The compare's outcomes.
enum Diff : int { kDfSpans, kDfExtra, kDfPacket, kDfMissing, kDfTokenInList, kDfKinds };
const char* const kDfName[kDfKinds] = {"the ranges after its first not the list's spans", "a packet the program does not hold",
                                       "a packet other than the program's", "the program's packets left at a span's end",
                                       "another list token before the list's spans ended"};
std::atomic<u64> g_agree{0}, g_agree_items{0}, g_df[kDfKinds] = {};
std::atomic<int> g_df_said{0};
// S6.1's runs.
std::atomic<u64> g_runs{0}, g_run_ranges{0}, g_run_items{0}, g_run_heads{0}, g_run_heads_missed{0}, g_run_members{0};

u32 rd32(u64 va) {
    u32 v;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va)), 4);
    return v;
}

Building* not_built(NoProgram why) {
    g_np[why].fetch_add(1, std::memory_order_relaxed);
    return nullptr;
}

// The packets of spans [va, va + bytes) from their host lists, as the hand-over copies them, into p (false: why not).
// Hosted: the pool's threads, the submitting thread.
bool fill(Program& p, u64 list, u32 seq, u32 nspans, const u64* va, const u32* bytes, NoProgram* why) {
    p.list = list;
    p.seq = seq;
    p.nspans = nspans;
    p.span_items.clear();
    p.dwords.clear();
    p.items.clear();
    p.run.clear();
    p.members.clear();
    static thread_local host_lists::Taken taken;
    for (u32 j = 0; j < nspans; ++j) {
        p.span_va[j] = va[j];
        p.span_bytes[j] = bytes[j];
        p.span_items.push_back(static_cast<u32>(p.items.size()));
        host_lists::take(va[j], bytes[j], &taken);
        if (taken.state != host_lists::Taken::kTaken) {
            *why = taken.state == host_lists::Taken::kNoList ? kNpNoHostList : kNpOverflowed;
            return false;
        }
        for (const u32 e : taken.entries) {
            const u64 off = static_cast<u64>(e >> 8) * 4;
            const u32 n = ((rd32(va[j] + off) >> 16) & 0x3fff) + 2;
            if (off + 4ull * n > bytes[j]) {
                *why = kNpPastEnd;
                return false;
            }
            p.items.push_back({static_cast<u32>(p.dwords.size()), MUTANT(1) ? n - 1 : n});
            const std::size_t at = p.dwords.size();
            p.dwords.resize(at + n);
            std::memcpy(p.dwords.data() + at, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va[j] + off)), 4ull * n);
            count_item(p.dwords.data() + at, n);
        }
    }
    p.span_items.push_back(static_cast<u32>(p.items.size()));
    return true;
}

// The items as the command processor runs them (no head marked).
void make_run(Program& p) {
    p.run.resize(p.items.size());
    for (std::size_t k = 0; k < p.items.size(); ++k) p.run[k] = {p.dwords.data() + p.items[k].at, p.items[k].n, 0, 0, nullptr};
    p.members.clear();
}

// S6.1: the draws of the program that head a segment ready to splice (host_gpu_segment_ids, asked as the command
// processor asks it at the token), each marked with its members when they are the very draws that follow it in its
// span with nothing between them the command processor does in order - the check its walk makes at the token
// (gnm_exec.cpp segment_follows: the next GX-native draw tokens are the members in order, no packet before the last of
// them splits, at most 4 per member + 64 packets looked at). A head whose members do not follow is left to the walk's
// own way at its token (refused there, as today).
std::atomic<u64> g_heads{0}, g_heads_apart{0};
bool native_id(const RunItem& it, u64* id) {
    if (((it.packet[0] >> 8) & 0xff) != 0x10 || it.n < 4 || it.packet[1] != kGxNativeMagic) return false;
    *id = it.packet[2] | (static_cast<u64>(it.packet[3]) << 32);
    return true;
}
void heads(Program& p) {
    std::vector<std::pair<u32, u32>> at;  // (item, its members' place in p.members)
    for (u32 j = 0; j < p.nspans; ++j) {
        const u32 end = p.span_items[j + 1];
        for (u32 k = p.span_items[j]; k < end; ++k) {
            u64 id;
            if (!native_id(p.run[k], &id)) continue;
            u32 count = 0;
            u64 word = 0;
            const u64* ids = host_gpu_segment_ids(id, &count, &word);
            if (!ids || count < 2 || count > 256) continue;
            u32 found = 1;
            for (u32 m = k + 1, looked = 0; found < count && m < end && looked < 4 * (count - 1) + 64; ++m, ++looked) {
                u64 mid;
                if (native_id(p.run[m], &mid)) {
                    if (mid != ids[found] && !MUTANT(6)) break;
                    ++found;
                } else if (hle_gnm_list_split_of((p.run[m].packet[0] >> 8) & 0xff, p.run[m].packet + 1, p.run[m].n - 1) >= 0) {
                    break;
                }
            }
            if (found != count) {
                g_heads_apart.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            p.run[k].head = count;
            p.run[k].word = word;
            at.emplace_back(k, static_cast<u32>(p.members.size()));
            p.members.insert(p.members.end(), ids + 1, ids + count);
            g_heads.fetch_add(1, std::memory_order_relaxed);
        }
    }
    for (const auto& [k, off] : at) p.run[k].members = p.members.data() + off;
}

// The pool's program is the executed list's: the same list object, recording and spans.
bool same(const Program& s, const gxvk_lists::ExecSpans& e) {
    if (s.list != e.list || (s.seq != e.seq && !MUTANT(5)) || s.nspans != e.n || s.run.size() != s.items.size()) return false;
    for (u32 j = 0; j < e.n; ++j)
        if (s.span_va[j] != e.span_va[j] || s.span_bytes[j] != e.span_bytes[j]) return false;
    return true;
}

Program* take_free() {
    std::lock_guard<std::mutex> lk(g_free_mu);
    Program* p;
    if (!g_free.empty()) {
        p = g_free.back();
        g_free.pop_back();
    } else {
        p = new Program;
        ++g_sub_made;
    }
    if (++g_sub_live > g_sub_live_most) g_sub_live_most = g_sub_live;
    return p;
}
void put_free(Program* p) {
    std::lock_guard<std::mutex> lk(g_free_mu);
    g_free.push_back(p);
    --g_sub_live;
}

// The command processor's look at the program it is in (the compare), and the list token met last.
struct Shadow {
    const Program* p = nullptr;
    u32 span = 0, item = 0;
    bool active = false;
};
thread_local Shadow t_sh;
struct Due {
    u64 list = 0;
    u32 seq = 0, spans = 0;
    bool set = false;
};
thread_local Due t_due;

// A program met at its first range (`va`): the token met last its list's, its recording's, with its count of spans.
void order(const Program& p, u64 va) {
    int why = -1;
    if (!t_due.set) why = kOmNoToken;
    else if (t_due.list != p.list) why = kOmList;
    else if (t_due.seq != p.seq && !MUTANT(10)) why = kOmSeq;
    else if (t_due.spans != ~0u && t_due.spans != p.nspans) why = kOmSpans;
    else if (p.span_va[0] != va) why = kOmFirstSpan;
    t_due = {};
    if (why < 0) {
        g_order_agree.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    g_om[why].fetch_add(1, std::memory_order_relaxed);
    if (g_om_said.fetch_add(1, std::memory_order_relaxed) < 8)
        host_log("gxvk list token: a program met out of order - %s (list 0x%llx recording %u, %u spans from 0x%llx)", kOmName[why],
                 static_cast<ull>(p.list), p.seq, p.nspans, static_cast<ull>(va));
}

void differ(Diff why, u32 op = 0) {
    g_df[why].fetch_add(1, std::memory_order_relaxed);
    if (g_df_said.fetch_add(1, std::memory_order_relaxed) < 16) {
        const Program* p = t_sh.p;
        host_log("gxvk list token (compare): list 0x%llx: %s (span %u of %u, packet %u%s, opcode 0x%02x)", static_cast<ull>(p ? p->list : 0),
                 kDfName[why], t_sh.span, p ? p->nspans : 0, t_sh.item, p ? (" of " + std::to_string(p->items.size())).c_str() : "", op);
    }
    t_sh = {};
    t_in_span = false;
}

}  // namespace

thread_local bool t_in_span = false;

Building* build(u32 rec) {
    using namespace gxvk_lists::detail;
    if (!gxvk_lists::list_token()) return nullptr;
    const ListRec& r = g_recs[rec % kRecs];
    g_closed.fetch_add(1, std::memory_order_relaxed);
    if (r.list <= 1) return not_built(kNpRecordFull);
    if (!r.whole) return not_built(kNpPartial);
    if (!r.seq && !MUTANT(4)) return not_built(kNpNoSeq);
    if (!r.nspans) return not_built(kNpNoSpans);
    if (r.nspans > kRecSpans) return not_built(kNpSpans);
    Program& p = slot_of(MUTANT(3) ? r.list : r.span_va[0]);
    u32 st = p.state.load(std::memory_order_acquire);
    if ((st != kFree && st != kReady) || !p.state.compare_exchange_strong(st, kBuilding, std::memory_order_acq_rel)) return not_built(kNpSlotBusy);
    NoProgram why;
    if (!fill(p, r.list, r.seq, r.nspans, r.span_va, r.span_bytes, &why)) {
        p.state.store(kFree, std::memory_order_release);
        return not_built(why);
    }
    g_built.fetch_add(1, std::memory_order_relaxed);
    g_built_items.fetch_add(p.items.size(), std::memory_order_relaxed);
    return reinterpret_cast<Building*>(&p);
}

void publish(Building* b) {
    if (!b) return;
    Program& p = *reinterpret_cast<Program*>(b);
    make_run(p);
    if (gxvk_lists::list_token() == 1) heads(p);
    p.state.store(kReady, std::memory_order_release);
}

Program* submit_program(const gxvk_lists::ExecSpans& e, bool* pool) {
    *pool = false;
    if (!e.n || e.n > kRecSpans) {
        submit_miss(kSmMoreSpans);
        return nullptr;
    }
    // The pool's, ready, for this recording: claimed (a slot another list's program took is left to it).
    Program& s = slot_of(e.span_va[0]);
    u32 st = kReady;
    if (s.state.compare_exchange_strong(st, kTaken, std::memory_order_acq_rel)) {
        if (same(s, e)) {
            g_sub_claimed.fetch_add(1, std::memory_order_relaxed);
            *pool = true;
            return &s;
        }
        s.state.store(kReady, std::memory_order_release);
    } else if (st == kBuilding) {
        g_sub_pool_building.fetch_add(1, std::memory_order_relaxed);
    }
    Program* p = take_free();
    NoProgram why;
    if (!fill(*p, e.list, e.seq, e.n, e.span_va, e.span_bytes, &why)) {
        put_free(p);
        submit_miss(why == kNpNoHostList ? kSmNoHostList : why == kNpOverflowed ? kSmOverflowed : kSmPastEnd);
        return nullptr;
    }
    make_run(*p);
    p->state.store(kTaken, std::memory_order_relaxed);
    g_sub_built.fetch_add(1, std::memory_order_relaxed);
    g_sub_built_items.fetch_add(p->items.size(), std::memory_order_relaxed);
    return p;
}

void submit_miss(int why) { g_sm[why >= 0 && why < kSmKinds ? why : kSmRanges].fetch_add(1, std::memory_order_relaxed); }

const std::uint32_t* span_packets(const Program* p, std::uint32_t j, std::size_t* bytes) {
    const u32 a = p->span_items[j], b = p->span_items[j + 1];
    const u32 from = a < p->items.size() ? p->items[a].at : static_cast<u32>(p->dwords.size());
    const u32 to = b > a ? p->items[b - 1].at + p->items[b - 1].n : from;
    *bytes = 4ull * (to - from);
    return p->dwords.data() + from;
}

void submit_release(Program* p, bool pool) {
    if (!p) return;
    if (pool) {
        p->state.store(kFree, std::memory_order_release);  // its recording ran once (the list is emptied at its execution)
        return;
    }
    p->state.store(kFree, std::memory_order_relaxed);
    put_free(p);
}

void cp_token(u64 list, u32 seq, u32 spans) {
    g_tokens.fetch_add(1, std::memory_order_relaxed);
    if (t_sh.active) differ(kDfTokenInList);
    if (t_due.set) g_tokens_no_program.fetch_add(1, std::memory_order_relaxed);  // the token before: its spans came with none
    t_due = {};
    if (!spans) {
        g_tokens_empty.fetch_add(1, std::memory_order_relaxed);  // an empty list: nothing submitted, nothing to run
        return;
    }
    t_due = {list, seq, spans, true};
}

void cp_program(const Program* p, u64 va, RunView* out) {
    order(*p, va);
    out->nspans = p->nspans;
    out->span_va = p->span_va;
    out->span_bytes = p->span_bytes;
    out->span_items = p->span_items.data();
    out->items = p->run.data();
}

void cp_ran(const Program* p, const RunStats& st) {
    g_runs.fetch_add(1, std::memory_order_relaxed);
    g_run_ranges.fetch_add(p->nspans, std::memory_order_relaxed);
    g_run_items.fetch_add(st.items, std::memory_order_relaxed);
    g_run_heads.fetch_add(st.heads, std::memory_order_relaxed);
    g_run_heads_missed.fetch_add(st.heads_missed, std::memory_order_relaxed);
    g_run_members.fetch_add(st.members, std::memory_order_relaxed);
}

void cp_range_begin(u64 va, u64 bytes, const Program* attached) {
    if (attached) {
        // A program's first range: the one before it compared whole or counted already (a new one met mid-list is not
        // its list's spans).
        if (t_sh.active) differ(kDfSpans);
        order(*attached, va);
        t_sh = {};
        t_sh.p = attached;
        t_sh.active = true;
    }
    if (!bytes || !t_sh.active) return;  // (a range of nothing holds no packet: neither a span nor the end of one)
    const Program& p = *t_sh.p;
    if (t_sh.span < p.nspans && va == p.span_va[t_sh.span] && bytes == p.span_bytes[t_sh.span]) {
        t_sh.item = p.span_items[t_sh.span];
        t_in_span = true;
        return;
    }
    differ(kDfSpans);
}

void cp_packet(u32 op, const u32* body, std::size_t n) {
    if (!t_in_span || !host_lists::acted_on(op, body, n)) return;
    const Program& p = *t_sh.p;
    if (t_sh.item >= p.span_items[t_sh.span + 1]) return differ(kDfExtra, op);
    const Item& it = p.items[t_sh.item];
    const u32 header = p.dwords[it.at];
    if (((header >> 8) & 0xff) != op || it.n != n + 1 || std::memcmp(body, p.dwords.data() + it.at + 1, 4 * n) != 0) return differ(kDfPacket, op);
    ++t_sh.item;
}

void cp_range_end() {
    if (!t_in_span) return;
    t_in_span = false;
    const Program& p = *t_sh.p;
    if (t_sh.item != p.span_items[t_sh.span + 1] && !MUTANT(2)) return differ(kDfMissing);
    if (++t_sh.span < p.nspans) return;
    g_agree.fetch_add(1, std::memory_order_relaxed);
    g_agree_items.fetch_add(p.items.size(), std::memory_order_relaxed);
    t_sh = {};
}

std::string report() {
    const int mode = gxvk_lists::list_token();
    if (!mode) return {};
    const auto join = [](const char* const* names, const std::atomic<u64>* counts, int kinds) {
        std::string s;
        for (int k = 0; k < kinds; ++k)
            if (const u64 n = counts[k].load()) s += std::string(s.empty() ? "" : ", ") + names[k] + " " + std::to_string(n);
        return s;
    };
    const gxvk_lists::ExecCounts ex = gxvk_lists::exec_counts();
    u64 made, live_most;
    {
        std::lock_guard<std::mutex> lk(g_free_mu);
        made = g_sub_made;
        live_most = g_sub_live_most;
    }
    u64 missed = 0, out_of_order = 0, differing = 0;
    for (int k = 0; k < kSmKinds; ++k) missed += g_sm[k].load();
    for (int k = 0; k < kOmKinds; ++k) out_of_order += g_om[k].load();
    for (int k = 0; k < kDfKinds; ++k) differing += g_df[k].load();
    char b[1024];
    std::snprintf(b, sizeof(b),
                  "gxvk list token (stage 4b.5, BBHOST_GXVK_LIST_TOKEN=%d): lists executed with spans %llu (published %llu, not: their slot "
                  "being written %llu; published over one not taken %llu); taken by their submissions %llu (found mid-write or overwritten %llu, "
                  "another range at the address %llu); programs given there %llu - the pool's claimed %llu, built there %llu (%llu packets; "
                  "%llu made, at most %llu out at once; the pool's still building %llu) - none: %llu; list tokens met %llu (empty lists %llu): "
                  "its program met in order %llu, out of order %llu, its spans with no program %llu",
                  mode, static_cast<ull>(ex.published + ex.busy), static_cast<ull>(ex.published), static_cast<ull>(ex.busy),
                  static_cast<ull>(ex.overwritten), static_cast<ull>(ex.taken), static_cast<ull>(ex.torn), static_cast<ull>(ex.stale),
                  static_cast<ull>(g_sub_claimed.load() + g_sub_built.load()), static_cast<ull>(g_sub_claimed.load()),
                  static_cast<ull>(g_sub_built.load()), static_cast<ull>(g_sub_built_items.load()), static_cast<ull>(made),
                  static_cast<ull>(live_most), static_cast<ull>(g_sub_pool_building.load()), static_cast<ull>(missed),
                  static_cast<ull>(g_tokens.load()), static_cast<ull>(g_tokens_empty.load()), static_cast<ull>(g_order_agree.load()),
                  static_cast<ull>(out_of_order), static_cast<ull>(g_tokens_no_program.load()));
    std::string out = b;
    if (missed) out += " (none: " + join(kSmName, g_sm, kSmKinds) + ")";
    if (out_of_order) out += " (out of order: " + join(kOmName, g_om, kOmKinds) + ")";
    if (mode == 1) {
        std::snprintf(b, sizeof(b),
                      "; lists run from their programs %llu (%llu ranges not walked, %llu packets run; segments spliced at their first member "
                      "%llu, not %llu; members given back without a walk %llu)",
                      static_cast<ull>(g_runs.load()), static_cast<ull>(g_run_ranges.load()), static_cast<ull>(g_run_items.load()),
                      static_cast<ull>(g_run_heads.load()), static_cast<ull>(g_run_heads_missed.load()), static_cast<ull>(g_run_members.load()));
    } else {
        std::snprintf(b, sizeof(b), "; compared %llu lists agreeing (%llu packets), %llu differing", static_cast<ull>(g_agree.load()),
                      static_cast<ull>(g_agree_items.load()), static_cast<ull>(differing));
    }
    out += b;
    if (differing) out += " (" + join(kDfName, g_df, kDfKinds) + ")";
    std::snprintf(b, sizeof(b), "; the pool: lists closed %llu, programs built %llu (%llu packets; %llu draws heading a segment ready with its "
                                "members following, %llu whose members did not)",
                  static_cast<ull>(g_closed.load()), static_cast<ull>(g_built.load()), static_cast<ull>(g_built_items.load()),
                  static_cast<ull>(g_heads.load()), static_cast<ull>(g_heads_apart.load()));
    out += b;
    if (const std::string np = join(kNpName, g_np, kNpKinds); !np.empty()) out += " (none built: " + np + ")";
    return out;
}

std::string report_items() {
    if (!gxvk_lists::list_token()) return {};
    std::string items;
    for (u32 k = 0; k < kTokenKinds; ++k)
        if (const u64 n = g_items_token[k].load()) items += std::string(items.empty() ? "" : ", ") + kTokenName[k] + " " + std::to_string(n);
    for (u32 op = 0; op < 256; ++op)
        if (const u64 n = g_items_op[op].load()) {
            char o[32];
            std::snprintf(o, sizeof(o), "op 0x%02x %llu", op, static_cast<ull>(n));
            items += std::string(items.empty() ? "" : ", ") + o;
        }
    return "gxvk list token (stage 4b.5): the programs' packets: " + (items.empty() ? std::string("none") : items);
}

}  // namespace list_token
