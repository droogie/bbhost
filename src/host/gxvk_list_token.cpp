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
namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using ull = unsigned long long;
using gxvk_lists::detail::kRecSpans;

// A list's program: its spans and the packets the command processor acts on in them, in order, whole. States: free,
// building (the pool's), ready, taken (the command processor's, while it walks the list's spans).
enum State : u32 { kFree, kBuilding, kReady, kTaken };
struct Item {
    u32 at, n;  // in dwords: where in `dwords`, and how many (the header among them)
};
struct Program {
    std::atomic<u32> state{kFree};
    u64 list = 0;
    u32 seq = 0;  // the recording's identity (gxvk_lists::token_seq_next)
    u32 nspans = 0;
    u64 span_va[kRecSpans] = {};
    u32 span_bytes[kRecSpans] = {};
    std::vector<u32> span_items;  // the item each span begins at; nspans + 1 entries
    std::vector<u32> dwords;
    std::vector<Item> items;
    // S6.1: the items as the command processor runs them (publish), the heads' members.
    std::vector<RunItem> run;
    std::vector<u64> members;
};
// Keyed by the list's first span - where its recording began in its context's chunk, which differs from one recording
// of a list object to the next, so a list re-recorded before the command processor reaches its last execution keeps
// that execution's program apart. ~50 lists a flip, each taken within a few flips of its close: ~100 waiting at a time,
// so a new program lands on one still waiting in ~2.5% of builds (the older is lost, counted at its token).
// Made at the first use (only with the switch on).
constexpr u32 kPrograms = 4096;
Program* programs() {
    static Program* const p = new Program[kPrograms];
    return p;
}
Program& slot_of(u64 first_span) { return programs()[((first_span >> 2) * 0x9e3779b97f4a7c15ull) >> 52 & (kPrograms - 1)]; }

// Why a closed list has no program, and why a token met none.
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
enum TokenMiss : int { kTmNotReady, kTmOther, kTmNoRange, kTmKinds };
const char* const kTmName[kTmKinds] = {"its program not built (yet, or not at all)",
                                       "the range after it not its recording's first span (another list's or recording's program)",
                                       "no range after it"};
std::atomic<u64> g_tokens{0}, g_tm[kTmKinds] = {};
// The compare's outcomes.
enum Diff : int { kDfSpans, kDfExtra, kDfPacket, kDfMissing, kDfTokenInList, kDfKinds };
const char* const kDfName[kDfKinds] = {"the ranges after the token not the list's spans", "a packet the program does not hold",
                                       "a packet other than the program's", "the program's packets left at a span's end",
                                       "another list token before the list's spans ended"};
std::atomic<u64> g_agree{0}, g_agree_items{0}, g_df[kDfKinds] = {};
std::atomic<int> g_df_said{0};
// S6.1's runs, and why a token's ranges were walked instead.
const char* const kRmName[kRmKinds] = {"its program not built (yet, or not at all)", "another list's or recording's program at its first span",
                                       "fewer ranges after it than the program's spans", "the ranges after it not the program's spans",
                                       "a range walked whole (not handed over)", "a constant-engine buffer beside a range"};
std::atomic<u64> g_runs{0}, g_run_ranges{0}, g_run_items{0}, g_run_heads{0}, g_run_heads_missed{0}, g_run_members{0}, g_rm[kRmKinds] = {};
// The token met last (mode 1), and the program taken for it.
thread_local u64 t_run_list = 0;
thread_local u32 t_run_seq = 0;
thread_local Program* t_run_p = nullptr;

u32 rd32(u64 va) {
    u32 v;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va)), 4);
    return v;
}

Building* not_built(NoProgram why) {
    g_np[why].fetch_add(1, std::memory_order_relaxed);
    return nullptr;
}

// The command processor's look at the list it is in: a token met (`expect`, the next range its first span), then
// its program taken (`active`).
struct Shadow {
    Program* p = nullptr;
    u64 list = 0;
    u32 seq = 0;
    u32 span = 0, item = 0;
    bool expect = false, active = false;
};
thread_local Shadow t_sh;

void release(Program& p) { p.state.store(kFree, std::memory_order_release); }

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

void differ(Diff why, u32 op = 0) {
    g_df[why].fetch_add(1, std::memory_order_relaxed);
    if (g_df_said.fetch_add(1, std::memory_order_relaxed) < 16) {
        const Program* p = t_sh.p;
        host_log("gxvk list token (compare): list 0x%llx: %s (span %u of %u, packet %u%s, opcode 0x%02x)", static_cast<ull>(t_sh.list),
                 kDfName[why], t_sh.span, p ? p->nspans : 0, t_sh.item, p ? (" of " + std::to_string(p->items.size())).c_str() : "", op);
    }
    if (t_sh.p) release(*t_sh.p);
    t_sh = {};
    t_in_span = false;
}

}  // namespace

thread_local bool t_in_span = false;
thread_local bool t_run_due = false;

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
    p.list = r.list;
    p.seq = r.seq;
    p.nspans = r.nspans;
    p.span_items.clear();
    p.dwords.clear();
    p.items.clear();
    host_lists::Taken taken;
    for (u32 j = 0; j < r.nspans; ++j) {
        const u64 va = r.span_va[j];
        const u32 bytes = r.span_bytes[j];
        p.span_va[j] = va;
        p.span_bytes[j] = bytes;
        p.span_items.push_back(static_cast<u32>(p.items.size()));
        host_lists::take(va, bytes, &taken);
        if (taken.state != host_lists::Taken::kTaken) {
            release(p);
            return not_built(taken.state == host_lists::Taken::kNoList ? kNpNoHostList : kNpOverflowed);
        }
        for (const u32 e : taken.entries) {
            const u64 off = static_cast<u64>(e >> 8) * 4;
            const u32 n = ((rd32(va + off) >> 16) & 0x3fff) + 2;
            if (off + 4ull * n > bytes) {
                release(p);
                return not_built(kNpPastEnd);
            }
            p.items.push_back({static_cast<u32>(p.dwords.size()), MUTANT(1) ? n - 1 : n});
            const std::size_t at = p.dwords.size();
            p.dwords.resize(at + n);
            std::memcpy(p.dwords.data() + at, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va + off)), 4ull * n);
            count_item(p.dwords.data() + at, n);
        }
    }
    p.span_items.push_back(static_cast<u32>(p.items.size()));
    g_built.fetch_add(1, std::memory_order_relaxed);
    g_built_items.fetch_add(p.items.size(), std::memory_order_relaxed);
    return reinterpret_cast<Building*>(&p);
}

void publish(Building* b) {
    if (!b) return;
    Program& p = *reinterpret_cast<Program*>(b);
    p.run.resize(p.items.size());
    for (std::size_t k = 0; k < p.items.size(); ++k) p.run[k] = {p.dwords.data() + p.items[k].at, p.items[k].n, 0, 0, nullptr};
    p.members.clear();
    if (gxvk_lists::list_token() == 1) heads(p);
    p.state.store(kReady, std::memory_order_release);
}

void cp_token(u64 list, u32 seq) {
    g_tokens.fetch_add(1, std::memory_order_relaxed);
    if (gxvk_lists::list_token() == 1) {  // S6.1: the program is taken at the range after it (cp_take)
        if (t_run_due) g_tm[kTmNoRange].fetch_add(1, std::memory_order_relaxed);
        t_run_due = true;
        t_run_list = list;
        t_run_seq = seq;
        return;
    }
    if (t_sh.active) differ(kDfTokenInList);
    if (t_sh.expect) g_tm[kTmNoRange].fetch_add(1, std::memory_order_relaxed);
    t_sh = {};
    t_sh.list = list;
    t_sh.seq = seq;
    t_sh.expect = true;
}

bool cp_take(u64 va, u64 bytes, RunView* out) {
    t_run_due = false;
    Program& p = slot_of(va);
    u32 st = kReady;
    if (!p.state.compare_exchange_strong(st, kTaken, std::memory_order_acq_rel)) {
        g_rm[kRmNotReady].fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (p.list != t_run_list || (p.seq != t_run_seq && !MUTANT(5)) || !p.nspans || p.span_va[0] != va || p.span_bytes[0] != bytes ||
        p.run.size() != p.items.size()) {
        p.state.store(kReady, std::memory_order_release);  // another list's, or another recording's: left for it
        g_rm[kRmOther].fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    t_run_p = &p;
    out->nspans = p.nspans;
    out->span_va = p.span_va;
    out->span_bytes = p.span_bytes;
    out->span_items = p.span_items.data();
    out->items = p.run.data();
    return true;
}

void cp_release(int why, const RunStats& st) {
    Program* const p = t_run_p;
    if (!p) return;
    t_run_p = nullptr;
    // Ready again: another execution of the same recording (the token names it) runs it too; a later recording's build
    // takes the slot.
    p->state.store(kReady, std::memory_order_release);
    if (why >= 0) {
        g_rm[why < kRmKinds ? why : kRmOther].fetch_add(1, std::memory_order_relaxed);
        return;
    }
    g_runs.fetch_add(1, std::memory_order_relaxed);
    g_run_ranges.fetch_add(p->nspans, std::memory_order_relaxed);
    g_run_items.fetch_add(st.items, std::memory_order_relaxed);
    g_run_heads.fetch_add(st.heads, std::memory_order_relaxed);
    g_run_heads_missed.fetch_add(st.heads_missed, std::memory_order_relaxed);
    g_run_members.fetch_add(st.members, std::memory_order_relaxed);
}

void cp_range_begin(u64 va, u64 bytes) {
    if (!bytes) return;  // a range of nothing holds no packet: neither a span nor the end of one
    if (t_sh.expect) {
        // The range after a list token: the list's first span, whose program the pool keyed by it.
        t_sh.expect = false;
        Program& p = slot_of(va);
        u32 st = kReady;
        if (!p.state.compare_exchange_strong(st, kTaken, std::memory_order_acq_rel)) {
            g_tm[kTmNotReady].fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (p.list != t_sh.list || (p.seq != t_sh.seq && !MUTANT(5)) || !p.nspans || p.span_va[0] != va || p.span_bytes[0] != bytes) {
            p.state.store(kReady, std::memory_order_release);  // another list's, or another recording's: left for it
            g_tm[kTmOther].fetch_add(1, std::memory_order_relaxed);
            return;
        }
        t_sh.p = &p;
        t_sh.active = true;
    }
    if (!t_sh.active) return;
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
    release(*t_sh.p);
    t_sh = {};
}

std::string report() {
    if (!gxvk_lists::list_token()) return {};
    std::string np, tm, df;
    for (int k = 0; k < kNpKinds; ++k)
        if (const u64 n = g_np[k].load()) np += std::string(np.empty() ? "" : ", ") + kNpName[k] + " " + std::to_string(n);
    for (int k = 0; k < kTmKinds; ++k)
        if (const u64 n = g_tm[k].load()) tm += std::string(tm.empty() ? "" : ", ") + kTmName[k] + " " + std::to_string(n);
    u64 differing = 0;
    for (int k = 0; k < kDfKinds; ++k)
        if (const u64 n = g_df[k].load()) {
            differing += n;
            df += std::string(df.empty() ? "" : ", ") + kDfName[k] + " " + std::to_string(n);
        }
    char b[768];
    std::snprintf(b, sizeof(b),
                  "gxvk list token (stage 4b.5, BBHOST_GXVK_LIST_TOKEN=%d): lists closed %llu, programs built %llu (%llu packets); "
                  "list tokens met %llu; compared %llu lists agreeing (%llu packets), %llu differing",
                  gxvk_lists::list_token(), static_cast<ull>(g_closed.load()), static_cast<ull>(g_built.load()),
                  static_cast<ull>(g_built_items.load()), static_cast<ull>(g_tokens.load()), static_cast<ull>(g_agree.load()),
                  static_cast<ull>(g_agree_items.load()), static_cast<ull>(differing));
    std::string out = b;
    if (gxvk_lists::list_token() == 1) {
        std::string rm;
        for (int k = 0; k < kRmKinds; ++k)
            if (const u64 n = g_rm[k].load()) rm += std::string(rm.empty() ? "" : ", ") + kRmName[k] + " " + std::to_string(n);
        std::snprintf(b, sizeof(b),
                      "gxvk list token (stage 4b.5, BBHOST_GXVK_LIST_TOKEN=1): lists closed %llu, programs built %llu (%llu packets; %llu draws "
                      "heading a segment ready with its members following, %llu whose members did not); list tokens met %llu; lists run from "
                      "their programs %llu (%llu ranges not walked, %llu packets run; segments spliced at their first member %llu, not %llu; "
                      "members given back without a walk %llu)",
                      static_cast<ull>(g_closed.load()), static_cast<ull>(g_built.load()), static_cast<ull>(g_built_items.load()),
                      static_cast<ull>(g_heads.load()), static_cast<ull>(g_heads_apart.load()), static_cast<ull>(g_tokens.load()),
                      static_cast<ull>(g_runs.load()), static_cast<ull>(g_run_ranges.load()), static_cast<ull>(g_run_items.load()),
                      static_cast<ull>(g_run_heads.load()), static_cast<ull>(g_run_heads_missed.load()), static_cast<ull>(g_run_members.load()));
        out = b;
        if (!rm.empty()) out += "; walked as before: " + rm;
        if (!np.empty()) out += "; no program built: " + np;
        return out;
    }
    if (!df.empty()) out += " (" + df + ")";
    if (!np.empty()) out += "; no program built: " + np;
    if (!tm.empty()) out += "; tokens with no program: " + tm;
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
