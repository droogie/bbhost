// The command processor's hand-over (host/cp_handover.h), without the game: ranges in chunks of our own memory,
// their packets noted as the writers note them (host/host_lists.h), handed over as a submission hands them over. A
// range with a list runs as its listed packets, whole and in order; one with no list that holds only NOPs of no token,
// or no dword, as nothing; and one with no program - no list and a token in it, a list that filled up, a packet past
// its end, memory not mapped - gets no entry in its job, so the command processor has nothing of it to run, and is
// counted by why, the first of its kind reported for the log. A callee is taken the same way, and the counts' exit
// line says "none" for each kind until something is not run. Then the mutants, each of which must be caught.
#include "host/cp_handover.h"

#include "hle/modules.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <vector>

int g_cp_handover_mutant = 0;

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

int g_failed = 0;
bool g_quiet = false;  // (the mutants' passes)
void check(bool ok, const char* what, int line) {
    if (ok) return;
    if (++g_failed <= 40 && !g_quiet) std::printf("FAIL (line %d): %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

// Chunks carved from one block, a gap after each: no two cases' chunks share an address (the lists outlive them), and
// an address in a gap is in no chunk.
alignas(4096) u32 g_block[3u << 20];
std::size_t g_used = 0;
u32* carve(std::size_t dwords) {
    u32* p = g_block + g_used;
    g_used += (dwords + 16384 + 1023) & ~std::size_t{1023};
    if (g_used > std::size(g_block)) std::abort();
    return p;
}

// A Gnm command buffer object over a chunk: {+0x0 the chunk's start, +0x8 its end, +0x10 the write pointer}.
struct Buffer {
    alignas(16) u64 object[6] = {};
    u32* chunk;
    std::size_t dwords;
    explicit Buffer(std::size_t n) : chunk(carve(n + 2)), dwords(n) {
        object[0] = at(0);
        object[1] = at(n);
        object[2] = at(0);
    }
    u64 at(std::size_t dw) const { return reinterpret_cast<u64>(chunk + dw); }
    u64 cb() const { return reinterpret_cast<u64>(object); }
    // A packet at dword `dw`: its header (count = len - 2), the body's first dword, zeros.
    void put(std::size_t dw, u32 op, std::size_t len, u32 first = 0) {
        chunk[dw] = 0xc0000000u | (static_cast<u32>(len - 2) << 16) | (op << 8);
        for (std::size_t k = 1; k < len; ++k) chunk[dw + k] = 0;
        if (len > 1) chunk[dw + 1] = first;
    }
    void note(std::size_t dw, u32 op) { host_lists::note(cb(), at(dw), op); }
};

// The memory the game has: everything here is ours, so "not mapped" is what a case says.
int g_mapped_asked = 0;
bool g_unmapped = false;
auto mapped = [](u64, std::size_t) {
    ++g_mapped_asked;
    return !g_unmapped;
};

// The items of range program `rp`, as (opcode, dwords, first body dword) - what the command processor would run.
struct Run {
    u32 op, n, first;
    bool operator==(const Run& o) const { return op == o.op && n == o.n && first == o.first; }
};
std::vector<Run> runs(const cp_handover::Handed& h, const cp_handover::RangeProgram* rp) {
    std::vector<Run> out;
    if (!rp) return out;
    for (u32 k = rp->lo; k < rp->hi; ++k) {
        const list_token::RunItem& it = h.items[k];
        out.push_back({(it.packet[0] >> 8) & 0xff, it.n, it.n > 1 ? it.packet[1] : 0u});
    }
    return out;
}

int check_all() {
    const int before = g_failed;
    using namespace cp_handover;

    // A job of six ranges: a listed one (a draw token, a marker nothing reads, a label, a register write nothing reads,
    // a wait), one with no list and a dispatch token in it, a NOP-only one with no list (a 64-dword marker alone), one
    // of no dword, a listed one (a release token), and a listed one whose list was taken empty (nothing listed in it).
    {
        Buffer b(256);
        b.put(0, 0x10, 4, kGxNativeMagic);
        b.put(4, 0x10, 6, 0x68750001u);
        b.put(10, 0x47, 6);
        b.put(16, 0x76, 3);
        b.put(19, 0x3c, 7);
        b.note(0, 0x10);
        b.note(10, 0x47);
        b.note(19, 0x3c);
        b.put(30, 0x10, 4, kGxReleaseMagic);
        b.note(30, 0x10);
        static u32 loose[200];  // in no chunk: no list
        loose[0] = 0xc0021000u;  // a NOP of three dwords: a dispatch token
        loose[1] = kGxDispatchMagic;
        loose[100] = 0xc03e1000u;  // a 64-dword NOP: Scaleform's marker
        loose[101] = 0x68750777u;
        Handed h;
        NotRun nr;
        std::pair<const void*, std::size_t> cb[6];
        int why[6] = {-9, -9, -9, -9, -9, -9};
        g_mapped_asked = 0;
        g_unmapped = false;
        CHECK(h.add(0, b.at(0), 26 * 4, mapped, &cb[0], &why[0]) == kProgram);
        CHECK(g_mapped_asked == 0);  // a hand-over reads only its listed packets
        CHECK(h.add(1, reinterpret_cast<u64>(loose), 100 * 4, mapped, &cb[1], &why[1]) == kNone && why[1] == host_lists::kRefNoList);
        if (why[1] >= 0) nr.range(why[1]);
        CHECK(h.add(2, reinterpret_cast<u64>(loose + 100), 64 * 4, mapped, &cb[2], &why[2]) == kNops);
        CHECK(h.add(3, 0, 0, mapped, &cb[3], &why[3]) == kNops && cb[3].first == nullptr && cb[3].second == 0);
        CHECK(h.add(4, b.at(26), 8 * 4, mapped, &cb[4], &why[4]) == kProgram);
        CHECK(h.add(5, b.at(36), 20 * 4, mapped, &cb[5], &why[5]) == kProgram);
        // Range 0's copy holds its three listed packets, whole, one after another: 4 + 6 + 7 dwords.
        CHECK(cb[0].first && cb[0].second == 17 * 4);
        if (cb[0].first) {
            const auto* c = static_cast<const u32*>(cb[0].first);
            CHECK(std::memcmp(c, b.chunk, 16) == 0 && std::memcmp(c + 4, b.chunk + 10, 24) == 0 && std::memcmp(c + 10, b.chunk + 19, 28) == 0);
        }
        CHECK(cb[1].first == nullptr && cb[1].second == 0 && cb[2].first == nullptr);
        // The command processor, through the job: range 0's three packets; nothing of range 1 - no entry; nothing to
        // run for ranges 2, 3 and 5; range 4's release token. Only ranges 0 and 4 brought items.
        std::size_t cursor = 0;
        const RangeProgram* r0 = h.at(0, cursor);
        CHECK(r0 && runs(h, r0) == (std::vector<Run>{{0x10, 4, kGxNativeMagic}, {0x47, 6, 0}, {0x3c, 7, 0}}));
        const RangeProgram* r1 = h.at(1, cursor);
        CHECK(r1 == nullptr);
        const RangeProgram* r2 = h.at(2, cursor);
        CHECK(r2 && r2->nops && r2->lo == r2->hi);
        const RangeProgram* r3 = h.at(3, cursor);
        CHECK(r3 && !r3->nops && r3->lo == r3->hi);
        const RangeProgram* r4 = h.at(4, cursor);
        CHECK(r4 && runs(h, r4) == (std::vector<Run>{{0x10, 4, kGxReleaseMagic}}));
        const RangeProgram* r5 = h.at(5, cursor);
        CHECK(r5 && r5->lo == r5->hi);
        CHECK(h.items.size() == 4 && h.ranges.size() == 5 && h.owned.size() == 3);
        // A walk of the job's entries in order meets ranges 0, 2, 3, 4 and 5 and never 1.
        std::vector<u32> met;
        for (const RangeProgram& rp : h.ranges) met.push_back(rp.range);
        CHECK(met == (std::vector<u32>{0, 2, 3, 4, 5}));
        // Counted, the first reported once.
        CHECK(nr.ranges[host_lists::kRefNoList].load() == 1 && nr.total() == 1);
        CHECK(nr.said[0].load());
        CHECK(!nr.range(host_lists::kRefNoList) && nr.ranges[host_lists::kRefNoList].load() == 2);
    }

    // No program: memory not mapped (no list, and the memory not the game's: never read), a list that filled up, a
    // packet past the range's end. Each gets no entry.
    {
        Handed h;
        std::pair<const void*, std::size_t> cb;
        int why = -9;
        static u32 loose[64];
        g_unmapped = true;
        CHECK(h.add(0, reinterpret_cast<u64>(loose), sizeof(loose), mapped, &cb, &why) == kNone && why == kUnmapped);
        g_unmapped = false;
        Buffer full(8192);  // room for 4096 entries, the least a list has
        for (u32 k = 0; k < 8192; ++k) full.chunk[k] = 0xc0001000u;  // NOP headers
        for (u32 k = 0; k < 8192; ++k) full.note(k, 0x10);
        CHECK(h.add(1, full.at(0), 64, mapped, &cb, &why) == kNone && why == host_lists::kRefOverflowed);
        Buffer b(64);
        b.put(0, 0x10, 4, kGxNativeMagic);
        b.put(4, 0x3c, 7);
        b.note(0, 0x10);
        b.note(4, 0x3c);
        CHECK(h.add(2, b.at(0), 8 * 4, mapped, &cb, &why) == kNone && why == host_lists::kRefPastEnd);  // ends inside the wait
        CHECK(h.add(3, b.at(0), 11 * 4, mapped, &cb, &why) == kProgram);
        std::size_t cursor = 0;
        CHECK(!h.at(0, cursor) && !h.at(1, cursor) && !h.at(2, cursor) && h.at(3, cursor));
        CHECK(h.ranges.size() == 1 && h.items.size() == 2);
    }

    // A callee, as the command processor takes it where the call is met: its listed packets; one with no list and a
    // token in it none; a NOP-only one nothing.
    {
        Buffer ring(64);
        ring.put(0, 0x10, 4, kGxDispatchMagic);
        ring.put(4, 0x49, 7);
        ring.note(0, 0x10);
        ring.note(4, 0x49);
        std::vector<std::uint8_t> copy;
        std::vector<host_lists::Packet> packets;
        int why = -9;
        CHECK(take_program(ring.at(0), 11 * 4, mapped, false, &copy, &packets, &why) == kProgram && packets.size() == 2 && copy.size() == 44);
        static u32 loose[16] = {0xc0021000u, kGxNativeMagic};
        CHECK(take_program(reinterpret_cast<u64>(loose), sizeof(loose), mapped, false, &copy, &packets, &why) == kNone &&
              why == host_lists::kRefNoList);
        static u32 pad[16] = {0xc00e1000u, 0x68750777u};
        CHECK(take_program(reinterpret_cast<u64>(pad), sizeof(pad), mapped, false, &copy, &packets, &why) == kNops);
    }

    // The counts' exit line: "none" for every kind, then each kind's counts by why (packets by opcode).
    {
        NotRun nr;
        CHECK(nr.line() == "ranges: none; callees: none; constant-engine buffers: none; packets: none");
        CHECK(nr.range(kUnmapped) && nr.range(host_lists::kRefNoList) == false);
        CHECK(nr.callee(kTooDeep));
        CHECK(nr.ce_buffer() && !nr.ce_buffer());
        CHECK(nr.packet(0x27) && !nr.packet(0x27) && !nr.packet(0x15));
        CHECK(nr.line() == "ranges: no list, and more than NOPs of no token 1, not mapped 1; callees: more than four calls deep 1; "
                           "constant-engine buffers: 2; packets: opcode 0x15 1, opcode 0x27 2");
        CHECK(nr.total() == 8);
    }
    return g_failed - before;
}

}  // namespace

int main() {
    if (check_all()) {
        std::printf("cp_handover_test: %d failures\n", g_failed);
        return 1;
    }
    static const char* const kMistake[] = {"",
                                           "a range with no list taken as nothing whatever it holds",
                                           "a range with no program given an entry",
                                           "the first of a kind not reported",
                                           "memory not mapped taken as the game's"};
    constexpr int kMutants = 4;
    int missed = 0;
    for (int m = 1; m <= kMutants; ++m) {
        g_cp_handover_mutant = m;
        g_quiet = true;
        const int bad = check_all();
        g_quiet = false;
        g_cp_handover_mutant = 0;
        g_failed -= bad;
        if (bad) {
            std::printf("  mistake %d (%s) caught: %d checks failed\n", m, kMistake[m], bad);
        } else {
            std::printf("FAIL: mistake %d (%s) not caught\n", m, kMistake[m]);
            ++missed;
        }
    }
    if (missed) {
        std::printf("cp_handover_test: %d mistakes not caught\n", missed);
        return 1;
    }
    std::printf("cp_handover_test: ok\n");
    return 0;
}
