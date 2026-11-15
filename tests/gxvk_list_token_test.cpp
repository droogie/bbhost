// Stage 4b.5's list programs (host/gxvk_list_token.cpp), without the game: a
// list's spans in chunks of our own memory, their packets noted as the writers
// note them (host/host_lists.h), the list record a FinishCommandList closes,
// the program the pool builds from it, and the command processor's compare -
// a list token, the ranges after it, every packet of them walked. A walk of
// the very spans agrees; a packet changed after the build, one more, one fewer,
// a range other than the list's next span, another token before the spans are
// done, each differs and is counted by its reason; a record closed full, one
// of a list with more than one record, one with no spans, a span no list holds,
// and a token with no program build or compare nothing. S6.1's run: the draws
// that head a segment ready to splice marked when the program is made (the
// segments a fake pool cut, the members following or not), and the program
// taken at the range after a token only for its list and recording. Then the
// mutants, each of which must be caught. Runs with BBHOST_HOST_LISTS=1.
#include "host/gxvk_list_token.cpp"

#include "hle/modules.h"

#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <map>
#include <vector>

// The segments a fake pool cut, as render.cpp's host_gpu_segment_ids answers the command processor: a draw's id -> the
// segment's members, the draw first.
std::map<std::uint64_t, std::vector<std::uint64_t>> g_fake_segments;
const std::uint64_t* host_gpu_segment_ids(std::uint64_t id, std::uint32_t* count, std::uint64_t* word) {
    const auto it = g_fake_segments.find(id);
    if (it == g_fake_segments.end()) return nullptr;
    *count = static_cast<std::uint32_t>(it->second.size());
    *word = 0x5e90000000ull + id;
    return it->second.data();
}
// What a packet is to a run of draws (gnm_exec.cpp's, for the packets the tests write): another draw's token and a copy
// split it, a barrier token and the register writes nothing reads do not.
int hle_gnm_list_split_of(std::uint32_t op, const std::uint32_t* body, std::size_t n) {
    if (op == 0x10 && n >= 1) {
        if (body[0] == kGxNativeMagic || body[0] == kGxCopyMagic || body[0] == kGxReleaseMagic) return 1;
        if (body[0] == kGxBarrierMagic) return -2;
        return -1;
    }
    return op == 0x69 ? -1 : 1;
}

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

int g_failed = 0;
bool g_quiet = false;
void check(bool ok, const char* what, int line) {
    if (ok) return;
    if (++g_failed <= 40 && !g_quiet) std::printf("FAIL (line %d): %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

// Chunks from one block, a gap after each.
alignas(4096) u32 g_block[1u << 20];
std::size_t g_used = 0;
u32* carve(std::size_t dwords) {
    u32* p = g_block + g_used;
    g_used += (dwords + 4096 + 1023) & ~std::size_t{1023};
    if (g_used > std::size(g_block)) std::abort();
    return p;
}

// A command buffer over a chunk, writing packets and noting the ones the command processor acts on.
struct Buffer {
    alignas(16) u64 object[6] = {};
    u32* chunk;
    std::size_t cap, wp = 0;
    explicit Buffer(std::size_t dwords) : chunk(carve(dwords + 2)), cap(dwords) {
        object[0] = va(0);
        object[1] = va(cap);
        object[2] = va(0);
    }
    u64 va(std::size_t dw) const { return reinterpret_cast<u64>(chunk + dw); }
    u64 cb() const { return reinterpret_cast<u64>(object); }
    // A packet: its opcode, body dwords, noted when `acted` (as our writers note theirs).
    void put(u32 op, std::vector<u32> body, bool acted = true) {
        chunk[wp] = 0xc0000000u | (static_cast<u32>(body.size() - 1) << 16) | (op << 8);
        for (std::size_t k = 0; k < body.size(); ++k) chunk[wp + 1 + k] = body[k];
        if (acted) host_lists::note(cb(), va(wp), op);
        wp += 1 + body.size();
        object[2] = va(wp);
    }
};

// The packets of a list span: draw tokens, a barrier token, a release token, a copy token, a register write nothing reads.
void fill(Buffer& b, u32 seed) {
    b.put(0x10, {kGxNativeMagic, 100 + seed, 0});
    b.put(0x69, {0x200, 7}, false);  // SET_CONTEXT_REG: not acted on
    b.put(0x10, {kGxNativeMagic, 101 + seed, 0});
    b.put(0x10, {kGxBarrierMagic});
    b.put(0x10, {kGxCopyMagic, 55 + seed, 0});
    b.put(0x10, {kGxNativeMagic, 102 + seed, 0});
    b.put(0x10, {kGxReleaseMagic, 0x1000u + seed, 0x7f});
    b.put(0x69, {0x201, 9}, false);  // and one more nothing reads, last
}

// The list record its FinishCommandList closes, spans as given.
u32 g_next_rec = 0;
u32 g_last_seq = 0;  // the identity record() gave last (each record its own, as each finish has)
u32 record(u64 list, std::vector<std::pair<u64, u32>> spans, bool whole = true, int seq = -1) {
    using namespace gxvk_lists::detail;
    const u32 i = g_next_rec++ % kRecs;
    ListRec& r = g_recs[i];
    r.list = list;
    r.whole = whole;
    r.seq = g_last_seq = seq >= 0 ? static_cast<u32>(seq) : 1000 + i;
    r.nspans = spans.size() > kRecSpans ? kRecSpans + 1 : static_cast<u32>(spans.size());
    for (std::size_t k = 0; k < spans.size() && k < kRecSpans; ++k) {
        r.span_va[k] = spans[k].first;
        r.span_bytes[k] = spans[k].second;
    }
    r.state.store(kRecClosed);
    return i;
}

// The command processor's walk of a span as it stands in memory (every packet, the compare filtering).
void walk(const Buffer& b, std::size_t lo, std::size_t hi) {
    list_token::cp_range_begin(b.va(lo), (hi - lo) * 4);
    for (std::size_t dw = lo; dw < hi;) {
        const u32 hdr = b.chunk[dw];
        const std::size_t n = ((hdr >> 16) & 0x3fff) + 1;
        if (list_token::t_in_span) list_token::cp_packet((hdr >> 8) & 0xff, &b.chunk[dw + 1], n);
        dw += 1 + n;
    }
    list_token::cp_range_end();
}

u64 df(int k) { return list_token::g_df[k].load(); }

// The pool's two steps around the segments' cut.
void make(u32 rec) { list_token::publish(list_token::build(rec)); }

int check_all() {
    const int before = g_failed;
    gxvk_lists::g_list_token.store(2);
    // A list of two spans: agrees.
    {
        Buffer a(256), b(256);
        fill(a, 0);
        fill(b, 10);
        const u64 list = 0x7000;
        const u32 rec = record(list, {{a.va(0), static_cast<u32>(a.wp * 4)}, {b.va(0), static_cast<u32>(b.wp * 4)}});
        const u64 built = list_token::g_built.load();
        make(rec);
        CHECK(list_token::g_built.load() == built + 1);
        const u64 agree = list_token::g_agree.load();
        list_token::cp_token(list, g_last_seq);
        walk(a, 0, a.wp);
        walk(b, 0, b.wp);
        CHECK(list_token::g_agree.load() == agree + 1);
        CHECK(!list_token::t_in_span);
    }
    // Empty ranges after the token and between the spans hold nothing: the list still agrees.
    {
        Buffer a(256), b(256);
        fill(a, 5);
        fill(b, 15);
        const u64 list = 0x7080;
        make(record(list, {{a.va(0), static_cast<u32>(a.wp * 4)}, {b.va(0), static_cast<u32>(b.wp * 4)}}));
        const u64 agree = list_token::g_agree.load();
        list_token::cp_token(list, g_last_seq);
        list_token::cp_range_begin(b.va(0), 0);
        list_token::cp_range_end();
        walk(a, 0, a.wp);
        list_token::cp_range_begin(a.va(0), 0);
        list_token::cp_range_end();
        walk(b, 0, b.wp);
        CHECK(list_token::g_agree.load() == agree + 1);
    }
    // A packet changed after the build: differs (the packet); the program is free again.
    {
        Buffer a(256);
        fill(a, 20);
        const u64 list = 0x7100;
        make(record(list, {{a.va(0), static_cast<u32>(a.wp * 4)}}));
        a.chunk[a.wp - 5] ^= 1;  // the release token's node (the register write nothing reads comes after it)
        const u64 d = df(list_token::kDfPacket);
        list_token::cp_token(list, g_last_seq);
        walk(a, 0, a.wp);
        CHECK(df(list_token::kDfPacket) == d + 1);
        CHECK(list_token::slot_of(a.va(0)).state.load() == list_token::kFree);
    }
    // One packet more in the walk than the program holds: the last packet, which nothing read, made a barrier token
    // after the build - differs (extra).
    {
        Buffer a(256);
        fill(a, 30);
        const u64 list = 0x7200;
        make(record(list, {{a.va(0), static_cast<u32>(a.wp * 4)}}));
        a.chunk[a.wp - 3] = 0xc0011000u;  // NOP, two dwords of body
        a.chunk[a.wp - 2] = kGxBarrierMagic;
        a.chunk[a.wp - 1] = 0;
        const u64 d = df(list_token::kDfExtra);
        list_token::cp_token(list, g_last_seq);
        walk(a, 0, a.wp);
        CHECK(df(list_token::kDfExtra) == d + 1);
    }
    // A span walked short: the program's packets left at its end.
    {
        Buffer a(256);
        fill(a, 40);
        const u64 list = 0x7300;
        make(record(list, {{a.va(0), static_cast<u32>(a.wp * 4)}}));
        const u64 d = df(list_token::kDfMissing);
        list_token::cp_token(list, g_last_seq);
        list_token::cp_range_begin(a.va(0), a.wp * 4);
        list_token::cp_range_end();  // nothing walked
        CHECK(df(list_token::kDfMissing) == d + 1);
    }
    // The range after the token not the list's next span.
    {
        Buffer a(256), b(256), c(256);
        fill(a, 50);
        fill(b, 60);
        fill(c, 70);
        const u64 list = 0x7400;
        make(record(list, {{a.va(0), static_cast<u32>(a.wp * 4)}, {b.va(0), static_cast<u32>(b.wp * 4)}}));
        const u64 d = df(list_token::kDfSpans);
        list_token::cp_token(list, g_last_seq);
        walk(a, 0, a.wp);
        walk(c, 0, c.wp);  // not b
        CHECK(df(list_token::kDfSpans) == d + 1);
    }
    // Another token before the spans are done.
    {
        Buffer a(256), b(256);
        fill(a, 80);
        fill(b, 90);
        const u64 list = 0x7500;
        make(record(list, {{a.va(0), static_cast<u32>(a.wp * 4)}, {b.va(0), static_cast<u32>(b.wp * 4)}}));
        const u64 d = df(list_token::kDfTokenInList);
        list_token::cp_token(list, g_last_seq);
        walk(a, 0, a.wp);
        list_token::cp_token(0x7600, 1);
        CHECK(df(list_token::kDfTokenInList) == d + 1);
        list_token::cp_range_begin(0x9000, 16);  // (the token after it: no program for this range)
    }
    // No program: a record closed full, a list in more than one record, no spans, a span no list holds; a token with none.
    {
        using list_token::g_np;
        Buffer a(256);
        fill(a, 100);
        const u64 full = g_np[list_token::kNpRecordFull].load(), part = g_np[list_token::kNpPartial].load(),
                  none = g_np[list_token::kNpNoSpans].load(), nolist = g_np[list_token::kNpNoHostList].load();
        make(record(0, {{a.va(0), static_cast<u32>(a.wp * 4)}}));
        make(record(0x7700, {{a.va(0), static_cast<u32>(a.wp * 4)}}, false));
        make(record(0x7800, {}));
        static u32 orphan[64] = {0xc0001000u, kGxBarrierMagic};
        make(record(0x7900, {{reinterpret_cast<u64>(orphan), 8}}));
        CHECK(g_np[list_token::kNpRecordFull].load() == full + 1);
        CHECK(g_np[list_token::kNpPartial].load() == part + 1);
        CHECK(g_np[list_token::kNpNoSpans].load() == none + 1);
        CHECK(g_np[list_token::kNpNoHostList].load() == nolist + 1);
        const u64 miss = list_token::g_tm[list_token::kTmNotReady].load();
        const u64 agree = list_token::g_agree.load();
        list_token::cp_token(0x7a00, 1);
        walk(a, 0, a.wp);
        CHECK(list_token::g_tm[list_token::kTmNotReady].load() == miss + 1);
        CHECK(list_token::g_agree.load() == agree);
    }
    // Another recording of the same list object at the same spans: its token names a later identity than the
    // program's - not taken (another recording's), not compared.
    {
        Buffer a(256);
        fill(a, 110);
        const u64 list = 0x7b00;
        make(record(list, {{a.va(0), static_cast<u32>(a.wp * 4)}}, true, 7));
        const u64 other = list_token::g_tm[list_token::kTmOther].load();
        const u64 agree = list_token::g_agree.load();
        list_token::cp_token(list, 8);
        walk(a, 0, a.wp);
        CHECK(list_token::g_tm[list_token::kTmOther].load() == other + 1);
        CHECK(list_token::g_agree.load() == agree);
        list_token::slot_of(a.va(0)).state.store(list_token::kFree);
    }
    // A record with no identity (the switch came on between the finish and the close): no program.
    {
        Buffer a(256);
        fill(a, 120);
        const u64 noseq = list_token::g_np[list_token::kNpNoSeq].load();
        make(record(0x7c00, {{a.va(0), static_cast<u32>(a.wp * 4)}}, true, 0));
        CHECK(list_token::g_np[list_token::kNpNoSeq].load() == noseq + 1);
        list_token::slot_of(a.va(0)).state.store(list_token::kFree);
    }
    // The identities FinishCommandList gives (gxvk_lists::token_seq_next) and an execution reads: a fresh one at each
    // finish, 0 after a failed one, 0 for a list object whose slot another holds.
    {
        gxvk_lists::token_seq_next(0x5000, 0x7d00, true);
        const u32 s1 = gxvk_lists::token_seq_of(0x7d00);
        gxvk_lists::token_seq_next(0x5000, 0x7d00, true);
        const u32 s2 = gxvk_lists::token_seq_of(0x7d00);
        CHECK(s1 != 0 && s2 != 0 && s2 != s1);
        gxvk_lists::token_seq_next(0x5000, 0x7d00, false);
        CHECK(gxvk_lists::token_seq_of(0x7d00) == 0);
        const u64 twin = 0x7d00;  // and another list object whose slot is the same
        u64 same = 0;
        for (u64 cand = 0x8000; cand < 0x8000 + (1ull << 24) && !same; cand += 0x10) {
            if ((((cand >> 4) * 0x9e3779b97f4a7c15ull) >> 52 & (gxvk_lists::detail::kListSlots - 1)) ==
                (((twin >> 4) * 0x9e3779b97f4a7c15ull) >> 52 & (gxvk_lists::detail::kListSlots - 1)))
                same = cand;
        }
        CHECK(same != 0);
        gxvk_lists::token_seq_next(0x5000, 0x7d00, true);
        gxvk_lists::token_seq_next(0x5000, same, true);
        CHECK(gxvk_lists::token_seq_of(0x7d00) == 0);
        CHECK(gxvk_lists::token_seq_of(same) != 0);
    }
    // S6.1 (the run): the draws heading a segment marked as the program is made - a segment whose member is the next draw
    // with only a register write nothing reads between them in the span (the program holds neither), one with a copy
    // between its draws, one whose next draw is not its member; then the program taken at the range after its list's
    // token, run (ready again: a second execution of the same recording runs it too), not taken for another recording or
    // at a range that is no program's first span, and given back unrun when the ranges do not match.
    {
        gxvk_lists::g_list_token.store(1);
        Buffer a(256), b(256);
        fill(a, 200);  // draws 300, 301, 302
        fill(b, 300);  // draws 400, 401, 402
        g_fake_segments = {{300, {300, 301}}, {301, {301, 302}}, {400, {400, 999}}};
        const u64 list = 0x7e00;
        const u64 heads = list_token::g_heads.load(), apart = list_token::g_heads_apart.load();
        make(record(list, {{a.va(0), static_cast<u32>(a.wp * 4)}, {b.va(0), static_cast<u32>(b.wp * 4)}}));
        const u32 seq = g_last_seq;
        CHECK(list_token::g_heads.load() == heads + 1);
        CHECK(list_token::g_heads_apart.load() == apart + 2);
        list_token::cp_token(list, seq);
        CHECK(list_token::t_run_due);
        list_token::RunView v{};
        const bool took = list_token::cp_take(a.va(0), a.wp * 4, &v);
        CHECK(took && !list_token::t_run_due);
        if (took) {
            CHECK(v.nspans == 2 && v.span_va[0] == a.va(0) && v.span_va[1] == b.va(0) && v.span_bytes[1] == b.wp * 4);
            CHECK(v.span_items[0] == 0 && v.span_items[1] == 6 && v.span_items[2] == 12);
            // span a's items: draw 300 (heads {300, 301}), draw 301, barrier, copy, draw 302, release
            CHECK(v.items[0].head == 2 && v.items[0].members && v.items[0].members[0] == 301 && v.items[0].word == 0x5e90000000ull + 300);
            CHECK(v.items[1].head == 0 && v.items[4].head == 0 && v.items[6].head == 0);
            CHECK(v.items[0].packet[1] == kGxNativeMagic && v.items[0].packet[2] == 300 && v.items[0].n == 4);
            CHECK(v.items[3].packet[1] == kGxCopyMagic && v.items[5].packet[1] == kGxReleaseMagic);
            const u64 runs = list_token::g_runs.load();
            list_token::RunStats st;
            st.items = 12;
            st.heads = 1;
            st.members = 1;
            list_token::cp_release(-1, st);
            CHECK(list_token::g_runs.load() == runs + 1);
            CHECK(list_token::slot_of(a.va(0)).state.load() == list_token::kReady);
        }
        list_token::cp_token(list, seq);  // the same recording executed again
        CHECK(list_token::cp_take(a.va(0), a.wp * 4, &v));
        list_token::cp_release(-1);
        const u64 other = list_token::g_rm[list_token::kRmOther].load(), notready = list_token::g_rm[list_token::kRmNotReady].load();
        list_token::cp_token(list, seq + 1);  // a later recording at the same spans
        CHECK(!list_token::cp_take(a.va(0), a.wp * 4, &v));
        CHECK(list_token::g_rm[list_token::kRmOther].load() == other + 1);
        list_token::cp_token(list, seq);
        CHECK(!list_token::cp_take(a.va(0), a.wp * 4 - 4, &v));  // not its first span's range
        CHECK(list_token::g_rm[list_token::kRmOther].load() == other + 2);
        list_token::cp_token(list, seq);
        Buffer c(64);
        fill(c, 500);
        CHECK(!list_token::cp_take(c.va(0), c.wp * 4, &v));  // no program's first span
        CHECK(list_token::g_rm[list_token::kRmNotReady].load() == notready + 1);
        const u64 spans = list_token::g_rm[list_token::kRmNotSpans].load();
        list_token::cp_token(list, seq);
        CHECK(list_token::cp_take(a.va(0), a.wp * 4, &v));
        list_token::cp_release(list_token::kRmNotSpans);  // (the job's ranges were not the program's spans)
        CHECK(list_token::g_rm[list_token::kRmNotSpans].load() == spans + 1);
        CHECK(list_token::slot_of(a.va(0)).state.load() == list_token::kReady);
        list_token::slot_of(a.va(0)).state.store(list_token::kFree);
        g_fake_segments.clear();
        gxvk_lists::g_list_token.store(2);
    }
    return g_failed - before;
}

}  // namespace

int g_list_token_mutant = 0;

int main() {
    if (host_lists::g_mode != 1) {
        std::printf("gxvk_list_token_test: needs BBHOST_HOST_LISTS=1 (got %d)\n", host_lists::g_mode);
        return 1;
    }
    if (check_all()) {
        std::printf("gxvk_list_token_test: %d failures\n", g_failed);
        return 1;
    }
    static const char* const kMistake[] = {"", "a packet's dwords one short in the program", "a span's packets not ended at its end",
                                           "the program keyed by the list, not its first span", "a record with no identity built",
                                           "a program taken for another recording of its list",
                                           "a draw that is not the segment's member taken as following its head"};
    int missed = 0;
    for (int m = 1; m <= 6; ++m) {
        g_list_token_mutant = m;
        g_quiet = true;
        const int bad = check_all();
        g_quiet = false;
        g_list_token_mutant = 0;
        g_failed -= bad;
        if (bad) {
            std::printf("  mistake %d (%s) caught: %d checks failed\n", m, kMistake[m], bad);
        } else {
            std::printf("FAIL: mistake %d (%s) not caught\n", m, kMistake[m]);
            ++missed;
        }
    }
    std::printf("%s\n", list_token::report().c_str());
    std::printf("%s\n", list_token::report_items().c_str());
    if (missed) {
        std::printf("gxvk_list_token_test: %d mistakes not caught\n", missed);
        return 1;
    }
    std::printf("gxvk_list_token_test: ok\n");
    return 0;
}
