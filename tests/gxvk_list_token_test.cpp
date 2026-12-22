// Stage 4b.5's list programs (host/gxvk_list_token.cpp, host/gxvk_lists_leaf.cpp's table of executed lists), without
// the game: a list's spans in chunks of our own memory, their packets noted as the writers note them (host/host_lists.h),
// the list record a FinishCommandList closes and the program the pool builds from it, the execution a list object's
// pages publish and the submission that takes it - the pool's program claimed for that recording only, else one built
// there - and the command processor's checks: the list token met last against each program met (its list, recording,
// count of spans, first range), and the compare - the ranges after it, every packet of them walked. A walk of the very
// spans agrees; a packet changed after the build, one more, one fewer, a range other than the list's next span, another
// token before the spans are done, each differs and is counted by its reason; a record closed full, one of a list with
// more than one record, one with no spans, a span no list holds build nothing. The table: taken once, by its first
// span's range only; a take while an execution writes the slot finds nothing, one an execution overwrites midway gives
// nothing and leaves the new one whole; a racing execution and submission never give a torn or a twice-taken one.
// S6.1's run: the draws that head a segment ready to splice marked when the pool makes the program (the segments a fake
// pool cut, the members following or not). Then the mutants, each of which must be caught. Runs with
// BBHOST_HOST_LISTS=1.
#include "host/gxvk_list_token.cpp"

#include "hle/modules.h"

#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <map>
#include <thread>
#include <vector>

// The leaf's hook (host/gxvk_lists_leaf.cpp LEAF_HOOK), defined below.
extern void (*g_leaf_hook)(int);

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
alignas(4096) u32 g_block[1u << 22];  // (eleven passes of every case: the first and one a mistake)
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

// The command processor's walk of a span as it stands in memory (every packet, the compare filtering); `attached`: the
// program met at this range, its first span's.
void walk(const Buffer& b, std::size_t lo, std::size_t hi, const list_token::Program* attached = nullptr) {
    list_token::cp_range_begin(b.va(lo), (hi - lo) * 4, attached);
    for (std::size_t dw = lo; dw < hi;) {
        const u32 hdr = b.chunk[dw];
        const std::size_t n = ((hdr >> 16) & 0x3fff) + 1;
        if (list_token::t_in_span) list_token::cp_packet((hdr >> 8) & 0xff, &b.chunk[dw + 1], n);
        dw += 1 + n;
    }
    list_token::cp_range_end();
}

u64 df(int k) { return list_token::g_df[k].load(); }
u64 om(int k) { return list_token::g_om[k].load(); }
u64 sm(int k) { return list_token::g_sm[k].load(); }

// The pool's two steps around the segments' cut.
void make(u32 rec) { list_token::publish(list_token::build(rec)); }

using Spans = std::vector<std::pair<u64, u32>>;
Spans whole(const Buffer& a) { return {{a.va(0), static_cast<u32>(a.wp * 4)}}; }
Spans whole(const Buffer& a, const Buffer& b) { return {{a.va(0), static_cast<u32>(a.wp * 4)}, {b.va(0), static_cast<u32>(b.wp * 4)}}; }

// An execution as its submission takes it (gxvk_lists::exec_spans_take), and the program the submission gives it -
// the job's until the case ends.
gxvk_lists::ExecSpans exec(u64 list, u32 seq, const Spans& spans) {
    gxvk_lists::ExecSpans e;
    e.list = list;
    e.seq = seq;
    e.n = spans.size() > gxvk_lists::kExecSpans ? gxvk_lists::kExecSpans + 1 : static_cast<u32>(spans.size());
    for (std::size_t k = 0; k < spans.size() && k < gxvk_lists::kExecSpans; ++k) {
        e.span_va[k] = spans[k].first;
        e.span_bytes[k] = spans[k].second;
    }
    return e;
}
struct Given {
    list_token::Program* p = nullptr;
    bool pool = false;
    explicit Given(const gxvk_lists::ExecSpans& e) { p = list_token::submit_program(e, &pool); }
    ~Given() { list_token::submit_release(p, pool); }
};

// A list object as ExecuteCommandList finds it (gxvk_lists::list_spans): pages of 64-byte spans from +0x8 (each its
// range's start at +0x0, its end's low 32 bits at +0x10), a page's slot after its last span linking the next, the spans
// a page holds at +0x18, the last page's count at +0x1c.
struct FakeList {
    alignas(16) std::uint8_t obj[0x40] = {};
    alignas(16) std::uint8_t pages[3][64 * 8 + 16] = {};
    u64 va() const { return reinterpret_cast<u64>(obj); }
    void set(const Spans& spans) {
        constexpr u32 per = 8;
        std::memset(pages, 0, sizeof pages);
        std::memcpy(obj + 0x18, &per, 4);
        const u32 npages = spans.empty() ? 1 : static_cast<u32>((spans.size() + per - 1) / per);
        const u64 first = reinterpret_cast<u64>(pages[0]);
        std::memcpy(obj + 8, &first, 8);
        for (u32 pg = 0; pg < npages; ++pg) {
            std::uint8_t* const page = pages[pg];
            const u64 next = pg + 1 < npages ? reinterpret_cast<u64>(pages[pg + 1]) : 0;
            std::memcpy(page + per * 64, &next, 8);
            for (u32 k = 0; k < per && pg * per + k < spans.size(); ++k) {
                const u64 at = spans[pg * per + k].first;
                const u32 end = static_cast<u32>(at) + spans[pg * per + k].second;
                std::memcpy(page + k * 64, &at, 8);
                std::memcpy(page + k * 64 + 0x10, &end, 4);
            }
        }
        const u32 last = spans.empty() ? 0 : static_cast<u32>(spans.size() - (npages - 1) * per);
        std::memcpy(obj + 0x1c, &last, 4);
    }
};

// The leaf's hook (host/gxvk_lists_leaf.cpp LEAF_HOOK): an interleaving made on purpose.
int g_armed = 0;
gxvk_lists::ExecSpans g_mid;
bool g_mid_took = false;
u64 g_overwrite_list = 0;

int check_all() {
    const int before = g_failed;
    gxvk_lists::g_list_token.store(2);
    // A list of two spans: its program the pool's, claimed by the submission for that recording; the walk agrees.
    {
        Buffer a(256), b(256);
        fill(a, 0);
        fill(b, 10);
        const u64 list = 0x7000;
        const u32 rec = record(list, whole(a, b));
        const u64 built = list_token::g_built.load(), claimed = list_token::g_sub_claimed.load();
        make(rec);
        CHECK(list_token::g_built.load() == built + 1);
        Given g(exec(list, g_last_seq, whole(a, b)));
        CHECK(g.p && g.pool && list_token::g_sub_claimed.load() == claimed + 1);
        const u64 agree = list_token::g_agree.load(), order = list_token::g_order_agree.load();
        list_token::cp_token(list, g_last_seq, 2);
        walk(a, 0, a.wp, g.p);
        walk(b, 0, b.wp);
        CHECK(list_token::g_agree.load() == agree + 1);
        CHECK(list_token::g_order_agree.load() == order + 1);
        CHECK(!list_token::t_in_span);
    }
    // No program of the pool's: built at the submission from the spans' host lists - each span's packets as the hand-over
    // gives them, whole, in order - and the walk agrees with it too.
    {
        Buffer a(256), b(256);
        fill(a, 2);
        fill(b, 12);
        const u64 list = 0x7040;
        const u64 built = list_token::g_sub_built.load();
        Given g(exec(list, 99, whole(a, b)));
        CHECK(g.p && !g.pool && list_token::g_sub_built.load() == built + 1);
        if (g.p) {
            std::size_t bytes = 0;
            const u32* d = list_token::span_packets(g.p, 0, &bytes);
            // draw 102, draw 103, the barrier, the copy, draw 104, the release: 4 + 4 + 2 + 4 + 4 + 4 dwords
            CHECK(bytes == 88 && d[0] == 0xc0021000u && d[1] == kGxNativeMagic && d[2] == 102 && d[8] == 0xc0001000u && d[9] == kGxBarrierMagic);
            CHECK(d[18] == 0xc0021000u && d[19] == kGxReleaseMagic && d[20] == 0x1002u);
            const u32* d1 = list_token::span_packets(g.p, 1, &bytes);
            CHECK(bytes == 88 && d1 == d + 22 && d1[2] == 112);
        }
        const u64 agree = list_token::g_agree.load();
        list_token::cp_token(list, 99, 2);
        walk(a, 0, a.wp, g.p);
        walk(b, 0, b.wp);
        CHECK(list_token::g_agree.load() == agree + 1);
    }
    // Empty ranges after the token and between the spans hold nothing: the list still agrees.
    {
        Buffer a(256), b(256);
        fill(a, 5);
        fill(b, 15);
        const u64 list = 0x7080;
        make(record(list, whole(a, b)));
        Given g(exec(list, g_last_seq, whole(a, b)));
        const u64 agree = list_token::g_agree.load();
        list_token::cp_token(list, g_last_seq, 2);
        walk(a, 0, a.wp, g.p);
        list_token::cp_range_begin(a.va(0), 0, nullptr);
        list_token::cp_range_end();
        walk(b, 0, b.wp);
        CHECK(list_token::g_agree.load() == agree + 1);
    }
    // A packet changed after the build: differs (the packet).
    {
        Buffer a(256);
        fill(a, 20);
        const u64 list = 0x7100;
        make(record(list, whole(a)));
        Given g(exec(list, g_last_seq, whole(a)));
        a.chunk[a.wp - 5] ^= 1;  // the release token's node (the register write nothing reads comes after it)
        const u64 d = df(list_token::kDfPacket);
        list_token::cp_token(list, g_last_seq, 1);
        walk(a, 0, a.wp, g.p);
        CHECK(df(list_token::kDfPacket) == d + 1);
        CHECK(list_token::slot_of(a.va(0)).state.load() == list_token::detail::kTaken);
    }
    // One packet more in the walk than the program holds: the last packet, which nothing read, made a barrier token
    // after the build - differs (extra).
    {
        Buffer a(256);
        fill(a, 30);
        const u64 list = 0x7200;
        make(record(list, whole(a)));
        Given g(exec(list, g_last_seq, whole(a)));
        a.chunk[a.wp - 3] = 0xc0011000u;  // NOP, two dwords of body
        a.chunk[a.wp - 2] = kGxBarrierMagic;
        a.chunk[a.wp - 1] = 0;
        const u64 d = df(list_token::kDfExtra);
        list_token::cp_token(list, g_last_seq, 1);
        walk(a, 0, a.wp, g.p);
        CHECK(df(list_token::kDfExtra) == d + 1);
    }
    // A span walked short: the program's packets left at its end.
    {
        Buffer a(256);
        fill(a, 40);
        const u64 list = 0x7300;
        make(record(list, whole(a)));
        Given g(exec(list, g_last_seq, whole(a)));
        const u64 d = df(list_token::kDfMissing);
        list_token::cp_token(list, g_last_seq, 1);
        list_token::cp_range_begin(a.va(0), a.wp * 4, g.p);
        list_token::cp_range_end();  // nothing walked
        CHECK(df(list_token::kDfMissing) == d + 1);
    }
    // The range after its first not the list's next span.
    {
        Buffer a(256), b(256), c(256);
        fill(a, 50);
        fill(b, 60);
        fill(c, 70);
        const u64 list = 0x7400;
        make(record(list, whole(a, b)));
        Given g(exec(list, g_last_seq, whole(a, b)));
        const u64 d = df(list_token::kDfSpans);
        list_token::cp_token(list, g_last_seq, 2);
        walk(a, 0, a.wp, g.p);
        walk(c, 0, c.wp);  // not b
        CHECK(df(list_token::kDfSpans) == d + 1);
    }
    // Another token before the spans are done.
    {
        Buffer a(256), b(256);
        fill(a, 80);
        fill(b, 90);
        const u64 list = 0x7500;
        make(record(list, whole(a, b)));
        Given g(exec(list, g_last_seq, whole(a, b)));
        const u64 d = df(list_token::kDfTokenInList);
        list_token::cp_token(list, g_last_seq, 2);
        walk(a, 0, a.wp, g.p);
        list_token::cp_token(0x7600, 1, 0);
        CHECK(df(list_token::kDfTokenInList) == d + 1);
    }
    // No program from the pool: a record closed full, a list in more than one record, no spans, a span no list holds;
    // and none at the submission for a span no list holds.
    {
        using list_token::g_np;
        Buffer a(256);
        fill(a, 100);
        const u64 full = g_np[list_token::kNpRecordFull].load(), part = g_np[list_token::kNpPartial].load(),
                  none = g_np[list_token::kNpNoSpans].load(), nolist = g_np[list_token::kNpNoHostList].load();
        make(record(0, whole(a)));
        make(record(0x7700, whole(a), false));
        make(record(0x7800, {}));
        static u32 orphan[64] = {0xc0001000u, kGxBarrierMagic};
        make(record(0x7900, {{reinterpret_cast<u64>(orphan), 8}}));
        CHECK(g_np[list_token::kNpRecordFull].load() == full + 1);
        CHECK(g_np[list_token::kNpPartial].load() == part + 1);
        CHECK(g_np[list_token::kNpNoSpans].load() == none + 1);
        CHECK(g_np[list_token::kNpNoHostList].load() == nolist + 1);
        const u64 subnolist = sm(list_token::kSmNoHostList);
        Given g(exec(0x7900, 5, {{reinterpret_cast<u64>(orphan), 8}}));
        CHECK(!g.p && sm(list_token::kSmNoHostList) == subnolist + 1);
    }
    // Another recording of the same list object at the same spans: the pool's program, for the earlier one, is not
    // claimed for it (left ready for its own) - the submission builds one.
    {
        Buffer a(256);
        fill(a, 110);
        const u64 list = 0x7b00;
        make(record(list, whole(a), true, 7));
        const u64 claimed = list_token::g_sub_claimed.load();
        {
            Given g(exec(list, 8, whole(a)));
            CHECK(g.p && !g.pool && list_token::g_sub_claimed.load() == claimed);
            CHECK(list_token::slot_of(a.va(0)).state.load() == list_token::detail::kReady);
        }
        list_token::slot_of(a.va(0)).state.store(list_token::detail::kFree);
    }
    // A record with no identity (the switch came on between the finish and the close): no program.
    {
        Buffer a(256);
        fill(a, 120);
        const u64 noseq = list_token::g_np[list_token::kNpNoSeq].load();
        make(record(0x7c00, whole(a), true, 0));
        CHECK(list_token::g_np[list_token::kNpNoSeq].load() == noseq + 1);
        list_token::slot_of(a.va(0)).state.store(list_token::detail::kFree);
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
    // The order check: a program met with no token before it, after another list's token, another recording's, a token
    // of another count of spans, at a range other than its first span's - each counted; in order it agrees and gives
    // its view. A token whose spans came with no program is counted at the next token; an empty list's expects nothing.
    {
        Buffer a(256);
        fill(a, 600);
        const u64 list = 0x8100;
        Given g(exec(list, 61, whole(a)));
        CHECK(g.p && !g.pool);
        if (g.p) {
            list_token::RunView v{};
            u64 c = om(list_token::kOmNoToken);
            list_token::cp_token(0, 0, 0);  // an empty list's token: nothing expected after it
            list_token::cp_program(g.p, a.va(0), &v);
            CHECK(om(list_token::kOmNoToken) == c + 1);
            c = om(list_token::kOmList);
            list_token::cp_token(list + 0x10, 61, 1);
            list_token::cp_program(g.p, a.va(0), &v);
            CHECK(om(list_token::kOmList) == c + 1);
            c = om(list_token::kOmSeq);
            list_token::cp_token(list, 62, 1);
            list_token::cp_program(g.p, a.va(0), &v);
            CHECK(om(list_token::kOmSeq) == c + 1);
            c = om(list_token::kOmSpans);
            list_token::cp_token(list, 61, 2);
            list_token::cp_program(g.p, a.va(0), &v);
            CHECK(om(list_token::kOmSpans) == c + 1);
            c = om(list_token::kOmFirstSpan);
            list_token::cp_token(list, 61, 1);
            list_token::cp_program(g.p, a.va(4), &v);
            CHECK(om(list_token::kOmFirstSpan) == c + 1);
            const u64 agree = list_token::g_order_agree.load();
            list_token::cp_token(list, 61, 1);
            list_token::cp_program(g.p, a.va(0), &v);
            CHECK(list_token::g_order_agree.load() == agree + 1);
            CHECK(v.nspans == 1 && v.span_va[0] == a.va(0) && v.span_items[0] == 0 && v.span_items[1] == 6);
            CHECK(v.items[0].n == 4 && v.items[0].packet[2] == 700 && v.items[2].packet[1] == kGxBarrierMagic);
        }
        const u64 none = list_token::g_tokens_no_program.load(), empty = list_token::g_tokens_empty.load();
        list_token::cp_token(list, 63, 1);   // its spans come with no program ...
        list_token::cp_token(0x8200, 64, 0);  // ... counted at the next token, an empty list's
        CHECK(list_token::g_tokens_no_program.load() == none + 1);
        CHECK(list_token::g_tokens_empty.load() == empty + 1);
    }
    // The executed lists' table (gxvk_lists::list_executed, exec_spans_take): published by the execution - the empty
    // span left out - taken once by the range of its first span only; an empty list publishes nothing; more spans than
    // kept: the count says so, and the submission refuses it.
    {
        FakeList f;
        const u64 a0 = 0x10000040, a1 = 0x10002000;
        f.set({{a0, 0x100}, {0x10001000, 0}, {a1, 0x80}});
        CHECK(gxvk_lists::list_executed(f.va(), 41) == 2);
        gxvk_lists::ExecSpans e;
        CHECK(!gxvk_lists::exec_spans_take(a0, 0xfc, &e));  // another range at the address
        CHECK(!gxvk_lists::exec_spans_take(a1, 0x80, &e));  // no list begins there
        CHECK(gxvk_lists::exec_spans_take(a0, 0x100, &e));
        CHECK(e.list == f.va() && e.seq == 41 && e.n == 2 && e.span_va[0] == a0 && e.span_bytes[0] == 0x100 && e.span_va[1] == a1 &&
              e.span_bytes[1] == 0x80);
        CHECK(!gxvk_lists::exec_spans_take(a0, 0x100, &e));  // taken once
        FakeList g;
        g.set({});
        CHECK(gxvk_lists::list_executed(g.va(), 42) == 0);
        Spans many;
        for (u32 k = 0; k < 17; ++k) many.push_back({0x20000000ull + k * 0x1000, 0x40});
        FakeList h;
        h.set(many);
        CHECK(gxvk_lists::list_executed(h.va(), 43) == gxvk_lists::kExecSpans + 1);
        CHECK(gxvk_lists::exec_spans_take(0x20000000ull, 0x40, &e) && e.n == gxvk_lists::kExecSpans + 1 &&
              e.span_va[15] == 0x20000000ull + 15 * 0x1000);
        const u64 more = sm(list_token::kSmMoreSpans);
        bool pool = true;
        CHECK(list_token::submit_program(e, &pool) == nullptr && !pool);
        CHECK(sm(list_token::kSmMoreSpans) == more + 1);
    }
    // A take while an execution writes the slot - all of it written but the version - finds nothing; a take that a whole
    // other execution overwrites midway (between the list's fields and its spans) gives nothing and leaves the new one to
    // be taken whole.
    {
        FakeList f, g;
        const u64 a0 = 0x30000040;
        f.set({{a0, 0x100}, {0x30001000, 0x40}});
        g.set({{a0, 0x100}, {0x30005000, 0x80}, {0x30006000, 0xc0}});
        g_armed = 3;
        g_mid_took = false;
        g_leaf_hook = [](int at) {
            if (at != g_armed) return;
            g_armed = 0;
            g_mid_took = gxvk_lists::exec_spans_take(0x30000040, 0x100, &g_mid);
        };
        gxvk_lists::list_executed(f.va(), 51);
        g_leaf_hook = nullptr;
        CHECK(!g_mid_took);
        g_overwrite_list = g.va();
        g_armed = 4;
        g_leaf_hook = [](int at) {
            if (at != g_armed) return;
            g_armed = 0;
            gxvk_lists::list_executed(g_overwrite_list, 52);
        };
        gxvk_lists::ExecSpans e;
        const bool torn = gxvk_lists::exec_spans_take(a0, 0x100, &e);
        g_leaf_hook = nullptr;
        CHECK(!torn);
        gxvk_lists::ExecSpans e2;
        CHECK(gxvk_lists::exec_spans_take(a0, 0x100, &e2) && e2.seq == 52 && e2.list == g.va() && e2.n == 3 && e2.span_va[2] == 0x30006000 &&
              e2.span_bytes[2] == 0xc0);
    }
    // A racing execution and submission: one thread publishing executions with the same first span - two list objects in
    // turn, each execution's count and other spans its own - the other taking as fast as it can: every take whole (its
    // list, count and spans its recording's) and each execution taken at most once.
    {
        static FakeList racers[2];
        static constexpr u64 a0 = 0x40000040;
        static constexpr u32 kRuns = 20000;
        std::atomic<bool> done{false};
        u32 bad = 0, twice = 0, took = 0;
        std::vector<std::uint8_t> seen(kRuns + 1, 0);
        std::thread producer([&done] {
            for (u32 k = 1; k <= kRuns; ++k) {
                FakeList& f = racers[k & 1];
                Spans sp{{a0, 0x100}};
                for (u32 j = 1; j < 1 + k % 5; ++j) sp.push_back({0x40000000ull + (static_cast<u64>(k) << 12) + (j << 6), 0x40 * j});
                f.set(sp);
                gxvk_lists::list_executed(f.va(), k);
            }
            done.store(true);
        });
        for (bool last = false; !last;) {
            last = done.load();
            gxvk_lists::ExecSpans e;
            if (!gxvk_lists::exec_spans_take(a0, 0x100, &e)) continue;
            ++took;
            const u32 k = e.seq;
            bool ok = k >= 1 && k <= kRuns && e.list == racers[k & 1].va() && e.n == 1 + k % 5;
            for (u32 j = 1; ok && j < e.n; ++j) ok = e.span_va[j] == 0x40000000ull + (static_cast<u64>(k) << 12) + (j << 6) && e.span_bytes[j] == 0x40 * j;
            if (!ok) ++bad;
            else if (seen[k]++) ++twice;
        }
        producer.join();
        CHECK(bad == 0);
        CHECK(twice == 0);
        CHECK(took > 0);
    }
    // S6.1 (the run): the draws heading a segment marked as the pool makes the program - a segment whose member is the
    // next draw with only a register write nothing reads between them in the span (the program holds neither), one with
    // a copy between its draws, one whose next draw is not its member; the program claimed by its submission and its
    // view given in order; the run counted.
    {
        gxvk_lists::g_list_token.store(1);
        Buffer a(256), b(256);
        fill(a, 200);  // draws 300, 301, 302
        fill(b, 300);  // draws 400, 401, 402
        g_fake_segments = {{300, {300, 301}}, {301, {301, 302}}, {400, {400, 999}}};
        const u64 list = 0x7e00;
        const u64 heads = list_token::g_heads.load(), apart = list_token::g_heads_apart.load();
        make(record(list, whole(a, b)));
        const u32 seq = g_last_seq;
        CHECK(list_token::g_heads.load() == heads + 1);
        CHECK(list_token::g_heads_apart.load() == apart + 2);
        {
            Given g(exec(list, seq, whole(a, b)));
            CHECK(g.p && g.pool);
            if (g.p) {
                list_token::cp_token(list, seq, 2);
                list_token::RunView v{};
                const u64 order = list_token::g_order_agree.load();
                list_token::cp_program(g.p, a.va(0), &v);
                CHECK(list_token::g_order_agree.load() == order + 1);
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
                list_token::cp_ran(g.p, st);
                CHECK(list_token::g_runs.load() == runs + 1);
            }
        }
        CHECK(list_token::slot_of(a.va(0)).state.load() == list_token::detail::kFree);  // its recording ran: the slot free
        g_fake_segments.clear();
        gxvk_lists::g_list_token.store(2);
    }
    return g_failed - before;
}

}  // namespace

int g_list_token_mutant = 0;
void (*g_leaf_hook)(int) = nullptr;

int main() {
    if (host_lists::g_mode != 1) {
        std::printf("gxvk_list_token_test: needs BBHOST_HOST_LISTS=1 (got %d)\n", host_lists::g_mode);
        return 1;
    }
    // BBHOST_GXVK_LIST_TOKEN: the run (1) by default - unset, empty, or anything but 0 (the walk) and 2 (the compare).
    CHECK(list_token::mode_from_env(nullptr) == 1);
    CHECK(list_token::mode_from_env("") == 1);
    CHECK(list_token::mode_from_env("1") == 1);
    CHECK(list_token::mode_from_env("0") == 0);
    CHECK(list_token::mode_from_env("2") == 2);
    CHECK(list_token::mode_from_env("on") == 1);
    if (g_failed) {
        std::printf("gxvk_list_token_test: %d failures in BBHOST_GXVK_LIST_TOKEN's values\n", g_failed);
        return 1;
    }
    if (check_all()) {
        std::printf("gxvk_list_token_test: %d failures\n", g_failed);
        return 1;
    }
    static const char* const kMistake[] = {"",
                                           "a packet's dwords one short in the program",
                                           "a span's packets not ended at its end",
                                           "the pool's program keyed by the list, not its first span",
                                           "a record with no identity built",
                                           "the pool's program claimed for another recording of its list",
                                           "a draw that is not the segment's member taken as following its head",
                                           "an execution's slot read without the version's second look",
                                           "an execution's slot written without its version made odd",
                                           "an execution taken without its key cleared (taken twice)",
                                           "the order check not comparing the recordings"};
    constexpr int kMutants = 10;
    int missed = 0;
    for (int m = 1; m <= kMutants; ++m) {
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
