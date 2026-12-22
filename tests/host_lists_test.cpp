// The host command lists (host/host_lists.cpp), without the game: command
// buffer objects over chunks of our own memory, packets noted as the writers
// note them, ranges taken and handed over as a submission takes them, each
// hand-over's copy checked against a walk of the range - with the chunk
// written again from an earlier place, handed out by the arena, filled past
// its list's room, ranges outside any chunk, packets nothing reads, and many
// threads making and filling lists at once. Then the command processor's
// programs: each handed-over range's packets placed in
// its copy, checked against a walk of the copy and of the range; an indirect
// buffer's callee taken from its list where the call is met, uncounted; the
// ranges with no list that hold only NOPs of no token; the constant-engine
// buffers that do nothing outside constant RAM - with mutants, each of which
// must be caught. And the lookups and the lists' making: command buffers
// begun inside a freed one's place (over it, inside it, three generations,
// the old one written again, a shorter one at its end with another live below
// that), a range only the outer one holds, an arena's
// chunks; two lists made at once, one of them still being made when a range
// of the other is taken; a list with no packet for a range that holds one -
// with mutants too.
#include "host/host_lists.cpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <thread>
#include <vector>

using namespace host_lists;

namespace {

// The region of the chunk ending at `end`, if there is one.
Region* region_at(u64 end) {
    for (const Slot& s : g_slots) {
        if (s.key.load() != end) continue;
        const u32 r = s.region.load();
        return r && r != kNoRegion ? &g_regions[r - 1] : nullptr;
    }
    return nullptr;
}

int g_failed = 0;
bool g_quiet = false;  // (the mutants' passes)
void check(bool ok, const char* what, int line) {
    if (ok) return;
    if (++g_failed <= 40 && !g_quiet) std::printf("FAIL (line %d): %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

// The chunks, carved from one block with gaps between them, so that no two
// tests' chunks share an address (the lists outlive them) and an address in
// a gap is in no chunk.
alignas(4096) std::uint32_t g_block[12u << 20];
std::size_t g_block_used = 0;
std::uint32_t* carve(std::size_t dwords) {
    std::uint32_t* p = g_block + g_block_used;
    g_block_used += (dwords + 16384 + 1023) & ~std::size_t{1023};  // a 64 KiB gap after each
    if (g_block_used > std::size(g_block)) std::abort();
    return p;
}

// A Gnm command buffer object over a chunk: {+0x0 the chunk's start, +0x8
// its end, +0x10 the write pointer}.
struct Buffer {
    alignas(16) std::uint64_t object[6] = {};
    struct Dwords {
        std::uint32_t* p;
        std::size_t n;
        std::uint32_t& operator[](std::size_t k) { return p[k]; }
        const std::uint32_t& operator[](std::size_t k) const { return p[k]; }
        std::size_t size() const { return n; }
        std::uint32_t* data() const { return p; }
    } chunk;
    explicit Buffer(std::size_t dwords) : chunk{carve(dwords + 2), dwords + 2} { reset(); }
    std::uint64_t begin() const { return reinterpret_cast<std::uint64_t>(chunk.data()); }
    std::uint64_t cb() const { return reinterpret_cast<std::uint64_t>(object); }
    void reset() {
        object[0] = begin();
        object[1] = begin() + (chunk.size() - 2) * 4;
        object[2] = begin();
    }
    std::uint64_t at(std::size_t dw) const { return begin() + dw * 4; }
    // A packet at dword `dw`: its header (count = len - 2), the body.
    void put(std::size_t dw, std::uint32_t op, std::size_t len, std::uint32_t first = 0) {
        chunk[dw] = 0xc0000000u | (static_cast<std::uint32_t>(len - 2) << 16) | (op << 8);
        for (std::size_t k = 1; k < len; ++k) chunk[dw + k] = 0;
        if (len > 1) chunk[dw + 1] = first;
    }
    void note(std::size_t dw, std::uint32_t op) { host_lists::note(cb(), at(dw), op); }
};

std::vector<std::uint32_t> entries(const Taken& t) { return t.entries; }
std::uint32_t e(std::uint32_t dw, std::uint32_t op) { return (dw << 8) | op; }

// ---- The command processor's programs ----

// A walk of `dwords` as the command processor's (gnm_exec.cpp execute): a type-3 header with its count when the
// packet fits, any other dword alone; the packets met (where, in dwords, and how long, the header among them), only
// those the command processor acts on when `acted`.
std::vector<Packet> walk_of(const std::uint32_t* p, std::size_t dwords, bool acted) {
    std::vector<Packet> out;
    for (std::size_t k = 0; k < dwords;) {
        const std::uint32_t hdr = p[k];
        const std::size_t n = ((hdr >> 16) & 0x3fff) + 1;
        if ((hdr >> 30) != 3 || k + 1 + n > dwords) {
            ++k;
            continue;
        }
        if (!acted || acted_on((hdr >> 8) & 0xff, p + k + 1, n)) out.push_back({static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(n + 1)});
        k += 1 + n;
    }
    return out;
}

// A program over a copy (`packets` placed in `copy`) against the walks: the walk of the copy meets exactly those
// packets, in order; the walk of the game's range acts on the same packets, whole, in the same order.
bool agrees(const std::vector<std::uint8_t>& copy, const std::vector<Packet>& packets, const std::uint32_t* range, std::size_t dwords) {
    const auto* c = reinterpret_cast<const std::uint32_t*>(copy.data());
    const std::vector<Packet> in_copy = walk_of(c, copy.size() / 4, false);
    const std::vector<Packet> in_range = walk_of(range, dwords, true);
    if (in_copy.size() != packets.size() || in_range.size() != packets.size()) return false;
    std::size_t end = 0;
    for (std::size_t k = 0; k < packets.size(); ++k) {
        const Packet& p = packets[k];
        if (p.at != in_copy[k].at || p.n != in_copy[k].n || p.at != end || p.n != in_range[k].n) return false;
        if (std::memcmp(c + p.at, range + in_range[k].at, 4ull * p.n) != 0) return false;
        end = p.at + p.n;
    }
    return end * 4 == copy.size();
}

// A packet's header: opcode `op`, `len` dwords (the header among them).
constexpr std::uint32_t hdr3(std::uint32_t op, std::size_t len) { return 0xc0000000u | (static_cast<std::uint32_t>(len - 2) << 16) | (op << 8); }

int check_programs() {
    const int failed_before = g_failed;
    // A range handed over as a program: each listed packet placed in the copy, whole, in order - the first at the
    // copy's start, each after the one before, the last ending at the copy's end; the walks agree. Split in two
    // ranges, each its own packets from its own start. A range ending inside a packet is refused.
    {
        Buffer b(256);
        b.put(0, 0x10, 4, kGxNativeMagic);   // token
        b.put(4, 0x10, 6, 0x68750001u);      // marker (nothing reads it)
        b.put(10, 0x47, 6);                  // label
        b.put(16, 0x76, 3);                  // SET_SH_REG (nothing reads it)
        b.put(19, 0x3c, 7);                  // wait
        b.chunk[26] = 0x80000000u;           // a type-2 filler
        b.put(27, 0x49, 7);                  // RELEASE_MEM
        b.put(34, 0x3f, 4);                  // INDIRECT_BUFFER
        for (const auto& [dw, op] : {std::pair{0, 0x10}, std::pair{10, 0x47}, std::pair{19, 0x3c}, std::pair{27, 0x49}, std::pair{34, 0x3f}})
            b.note(static_cast<std::size_t>(dw), static_cast<std::uint32_t>(op));
        Taken t;
        std::vector<std::uint8_t> copy;
        std::vector<Packet> packets;
        int why = -2;
        take(b.at(0), 38 * 4, &t);
        CHECK(hand_over(b.at(0), 38 * 4, t, &copy, &packets, &why) && why == -1);
        CHECK(packets.size() == 5 && agrees(copy, packets, b.chunk.data(), 38));
        take(b.at(0), 10 * 4, &t);
        CHECK(hand_over(b.at(0), 10 * 4, t, &copy, &packets, &why) && packets.size() == 1 && agrees(copy, packets, b.chunk.data(), 10));
        take(b.at(10), 28 * 4, &t);
        CHECK(hand_over(b.at(10), 28 * 4, t, &copy, &packets, &why) && packets.size() == 4 && agrees(copy, packets, b.chunk.data() + 10, 28));
        take(b.at(0), 22 * 4, &t);  // (ends inside the wait at 19)
        CHECK(!hand_over(b.at(0), 22 * 4, t, &copy, &packets, &why) && why == kRefPastEnd);
        // The same copy without the handoff's counts, as the command processor takes a callee.
        const u64 ranges = g_hand_ranges.load(), refused = g_hand_refused[kRefPastEnd].load();
        take(b.at(0), 38 * 4, &t);
        CHECK(copy_listed(b.at(0), 38 * 4, t, &copy, &packets) == -1 && agrees(copy, packets, b.chunk.data(), 38));
        take(b.at(0), 22 * 4, &t);
        CHECK(copy_listed(b.at(0), 22 * 4, t, &copy, &packets) == kRefPastEnd);
        CHECK(g_hand_ranges.load() == ranges && g_hand_refused[kRefPastEnd].load() == refused);
    }

    // An indirect buffer's callee, taken from its list where the call is met: the compute ring's setup calls - a
    // dispatch token and a label, then zeros - run as their two packets; one written again since its list was taken
    // gives the new packets. A callee in a chunk whose list holds nothing there: nothing to run. A callee no list
    // covers: none - walked, unless it holds only NOPs of no token (a padding NOP and zeros).
    {
        Buffer ring(256);
        ring.put(0, 0x10, 4, kGxDispatchMagic);
        ring.put(4, 0x49, 7);
        ring.note(0, 0x10);
        ring.note(4, 0x49);
        ring.put(16, 0x10, 64, 0x68750777u);  // a marker alone further on: listed nowhere
        Taken t;
        std::vector<std::uint8_t> copy;
        std::vector<Packet> packets;
        take(ring.at(0), 14 * 4, &t);
        CHECK(copy_listed(ring.at(0), 14 * 4, t, &copy, &packets) == -1 && packets.size() == 2 && agrees(copy, packets, ring.chunk.data(), 14));
        take(ring.at(16), 64 * 4, &t);
        CHECK(t.state == Taken::kTaken && copy_listed(ring.at(16), 64 * 4, t, &copy, &packets) == -1 && packets.empty() && copy.empty());
        ring.object[2] = ring.at(0);  // the ring written again from its start: a label, then a token
        ring.put(0, 0x47, 6);
        ring.put(6, 0x10, 4, kGxNativeMagic);
        ring.note(0, 0x47);
        ring.note(6, 0x10);
        take(ring.at(0), 10 * 4, &t);
        CHECK(copy_listed(ring.at(0), 10 * 4, t, &copy, &packets) == -1 && packets.size() == 2 && agrees(copy, packets, ring.chunk.data(), 10) &&
              ((reinterpret_cast<const std::uint32_t*>(copy.data())[0] >> 8) & 0xff) == 0x47);
        static std::uint32_t loose[275];  // in no chunk
        loose[0] = hdr3(0x10, 256);
        Taken none;
        take(reinterpret_cast<u64>(loose), sizeof(loose), &none);
        CHECK(copy_listed(reinterpret_cast<u64>(loose), sizeof(loose), none, &copy, &packets) == kRefNoList);
        CHECK(nop_only(loose, 275));
        loose[256] = hdr3(0x10, 4);  // a dispatch token after the padding
        loose[257] = kGxDispatchMagic;
        CHECK(!nop_only(loose, 275));
        loose[256] = loose[257] = 0;
    }

    // NOP-only: what a range with no list may hold to be handed over as nothing - NOPs of no token (Scaleform's
    // 64-dword marker alone), type-2 and zero dwords, nothing at all; not a token, a packet that is not a NOP (a
    // register write the walk would make), a NOP running past the range's end, a NOP of a token's three dwords (its
    // magic written over), an unparsable dword.
    {
        std::uint32_t r[80] = {};
        r[0] = hdr3(0x10, 64);
        r[1] = 0x68750777u;
        CHECK(nop_only(r, 64) && nop_only(r, 80) && nop_only(r, 0));
        r[64] = 0x80000000u;  // type 2
        r[65] = hdr3(0x10, 2);
        CHECK(nop_only(r, 80));
        r[65] = hdr3(0x10, 4);
        r[66] = kGxNativeMagic;
        CHECK(!nop_only(r, 80));  // a token
        r[65] = hdr3(0x10, 6);
        r[66] = kGxListMagic;
        CHECK(!nop_only(r, 80));  // a list token
        r[65] = hdr3(0x10, 2);
        r[66] = kGxBarrierMagic;
        CHECK(!nop_only(r, 80));  // a barrier token
        r[65] = hdr3(0x10, 4);
        r[66] = 0;
        CHECK(!nop_only(r, 80));  // three dwords: a token's shape
        r[65] = hdr3(0x69, 3);
        CHECK(!nop_only(r, 80));  // SET_CONTEXT_REG
        r[65] = hdr3(0x3c, 7);
        CHECK(!nop_only(r, 80));  // a wait
        r[65] = hdr3(0x10, 20);
        CHECK(!nop_only(r, 80));  // past the end
        r[65] = 0x12345678u;
        CHECK(!nop_only(r, 80));  // unparsable
    }

    // A constant-engine buffer: inert when all it does stays in the constant engine - the game's own (five NOPs of one
    // dword, then a constant-RAM write), loads, the counters - not with a constant-RAM dump, a call, a write to memory
    // or a token in it. Read as the constant engine would step it: a packet running past the end ends it, a type-0
    // header skips its count.
    {
        std::uint32_t c[64] = {};
        for (int k = 0; k < 5; ++k) c[2 * k] = hdr3(0x10, 2);
        c[10] = hdr3(0x81, 35);
        c[11] = 0x3f80;
        CHECK(ce_inert(c, 45) && ce_inert(c, 64));
        const auto with = [&](std::uint32_t op, std::size_t len, std::uint32_t first) {
            c[45] = hdr3(op, len);
            c[46] = first;
            const bool inert = ce_inert(c, 64);
            for (int k = 45; k < 64; ++k) c[k] = 0;
            return inert;
        };
        CHECK(with(0x80, 5, 0) && with(0x84, 2, 0) && with(0x88, 2, 1) && with(0x10, 8, 0x68750777u));
        CHECK(!with(0x83, 5, 0));                 // DUMP_CONST_RAM
        CHECK(!with(0x3f, 4, 0));                 // INDIRECT_BUFFER
        CHECK(!with(0x33, 4, 0));                 // INDIRECT_BUFFER_CONST
        CHECK(!with(0x37, 6, 0));                 // WRITE_DATA
        CHECK(!with(0x10, 4, kGxNativeMagic));    // a token
        CHECK(!with(0x47, 6, 0));                 // a label
        c[45] = hdr3(0x83, 30);                   // a dump running past the end: never stepped
        CHECK(ce_inert(c, 64));
        c[45] = 0x00030000u;                      // a type-0 header with a count of 3: five dwords stepped over
        c[46] = 0; c[47] = hdr3(0x83, 5);
        CHECK(ce_inert(c, 64));
        c[45] = 0x00000000u;                      // a count of 0: two dwords, the dump stepped
        CHECK(!ce_inert(c, 64));
    }
    return g_failed - failed_before;
}

// A Gnm command buffer object over [lo, lo + dwords) of memory the test owns - chunks that overlap.
struct Over {
    alignas(16) std::uint64_t object[6] = {};
    std::uint32_t* p;
    std::size_t n;
    Over(std::uint32_t* at, std::size_t dwords) : p(at), n(dwords) {
        object[0] = reinterpret_cast<u64>(p);
        object[1] = reinterpret_cast<u64>(p + n);
        object[2] = object[0];
    }
    u64 at(std::size_t dw) const { return reinterpret_cast<u64>(p + dw); }
    void put(std::size_t dw, std::uint32_t op, std::size_t len, std::uint32_t first = 0) {
        p[dw] = hdr3(op, len);
        for (std::size_t k = 1; k < len; ++k) p[dw + k] = 0;
        if (len > 1) p[dw + 1] = first;
    }
    void note(std::size_t dw, std::uint32_t op) { host_lists::note(reinterpret_cast<u64>(object), at(dw), op); }
    // A label at each of `places` (dwords from the start), written and noted in order.
    void labels(std::initializer_list<std::size_t> places) {
        for (std::size_t dw : places) {
            put(dw, 0x47, 6);
            note(dw, 0x47);
        }
    }
};

// The entries a take gives for [va, va + dwords * 4), as dword places from va.
std::vector<std::uint32_t> places(u64 va, std::size_t dwords) {
    Taken t;
    take(va, dwords * 4, &t);
    std::vector<std::uint32_t> out;
    if (t.state != Taken::kTaken) return {0xffffffffu};
    for (std::uint32_t x : t.entries) out.push_back(x >> 8);
    return out;
}

void (*g_hook_action)(int, u64) = nullptr;

// The lookups over chunks that overlap, the two races in making a list, and a list with no packet for a range that
// holds one. Fresh memory each call (the lists outlive their chunks).
int check_lookups() {
    const int failed_before = g_failed;
    const u32 first_region = std::min(g_region_count.load(), kRegions);
    constexpr std::size_t kChunk = 64 * 1024;  // dwords: 256 KiB chunks
    // A command buffer begun over a freed one's place, ending past it (two YEBIS buffers placed again after a live
    // change): a range in both is the new one's, as is one past the old one's end; the old one's own part is its.
    {
        std::uint32_t* mem = carve(kChunk * 2);
        Over old(mem, kChunk);
        old.labels({16, 20000, 40000, 60000});
        CHECK((places(old.at(20000), 16) == std::vector<std::uint32_t>{0}));
        Over fresh(mem + 39000, kChunk);  // starts inside the old one, ends past it
        fresh.labels({100, 1000, 30000});
        CHECK((places(fresh.at(1000), 16) == std::vector<std::uint32_t>{0}));           // (old dword 40000: the old list had a label there)
        CHECK((places(fresh.at(0), 1100) == std::vector<std::uint32_t>{100, 1000}));
        CHECK((places(fresh.at(30000), 16) == std::vector<std::uint32_t>{0}));          // past the old end
        CHECK((places(old.at(16), 16) == std::vector<std::uint32_t>{0}));               // the old one's own part, below the new one
        // The old one written again in its place (the old command buffer back at its first address): newest again.
        old.object[2] = old.at(0);
        old.labels({8, 39500});
        CHECK((places(old.at(39500), 16) == std::vector<std::uint32_t>{0}));
        CHECK((places(old.at(39000), 1100) == std::vector<std::uint32_t>{500}));
    }
    // One begun inside another, ending before it: a range in it is its; a range in the outer one only, or one crossing
    // the inner one's end, the outer one's.
    {
        std::uint32_t* mem = carve(kChunk);
        Over outer(mem, kChunk);
        outer.labels({10, 30000, 50000});
        Over inner(mem + 20000, 16000);
        inner.labels({5, 9000});
        CHECK((places(inner.at(9000), 16) == std::vector<std::uint32_t>{0}));
        CHECK((places(outer.at(50000), 16) == std::vector<std::uint32_t>{0}));
        CHECK((places(outer.at(35990), 20) == std::vector<std::uint32_t>{}));  // across the inner one's end (35990 + 20 > 36000)
        // Inside the inner one, the outer one's label at 30000 is a freed buffer's: the inner list, which has none there.
        CHECK((places(outer.at(29990), 20) == std::vector<std::uint32_t>{}));
    }
    // Three generations, each begun inside the one before and ending past it: the newest's - each wrote a label of its
    // own at another place of [30000, 30400), all three still there.
    {
        std::uint32_t* mem = carve(kChunk + 20000);
        Over g1(mem, kChunk), g2(mem + 10000, kChunk), g3(mem + 20000, kChunk);
        g1.labels({5000, 30100});
        g2.labels({20200});
        g3.labels({10300});
        CHECK((places(reinterpret_cast<u64>(mem + 30000), 400) == std::vector<std::uint32_t>{300}));
        CHECK((places(reinterpret_cast<u64>(mem + 5000), 16) == std::vector<std::uint32_t>{0}));  // g1's alone holds it
    }
    // A longer one freed, and two in its place: one up to the middle, one from there to the same end. The second's list
    // is the longer one's, begun again: what lies below its start is the first one's, though the second is the newer.
    {
        std::uint32_t* mem = carve(kChunk);
        Over longer(mem, kChunk);
        longer.labels({10, 50000});
        Over below(mem, 40000);
        below.labels({100, 20000});
        Over shorter(mem + 40000, kChunk - 40000);
        shorter.labels({5, 300});
        CHECK((places(below.at(20000), 16) == std::vector<std::uint32_t>{0}));
        CHECK((places(shorter.at(300), 16) == std::vector<std::uint32_t>{0}));
        // The longer one back in its place: all of it is its again.
        longer.labels({8, 20100});
        CHECK((places(longer.at(20100), 16) == std::vector<std::uint32_t>{0}));
    }
    // An arena's chunks: found by their geometry, as before (once: the arenas are few, and stay).
    static bool arena_done = false;
    if (!arena_done) {
        arena_done = true;
        std::uint32_t* mem = carve(4 * 4096);
        const u64 base = reinterpret_cast<u64>(mem) + 64;
        note_arena(base, 16384, 3);
        Over c1(reinterpret_cast<std::uint32_t*>(base + 16384), 4096);
        c1.labels({0, 100});
        CHECK((places(base + 16384, 200) == std::vector<std::uint32_t>{0, 100}));
    }
    // Two lists made at once (2a): the second made while the first is between taking its entries and storing them -
    // each has its own.
    {
        std::uint32_t* mem = carve(2 * 4096 + 1024);
        static Over* second = nullptr;
        static u64 first_end = 0;
        Over a(mem, 4096), b(mem + 4096 + 512, 4096);
        second = &b;
        first_end = a.object[1];
        g_hook_action = [](int stage, u64 end) {
            if (stage != 1 || end != first_end) return;
            g_hook_action = nullptr;
            second->labels({0});
        };
        a.labels({0});
        g_hook_action = nullptr;
        Region* ra = region_at(a.object[1]);
        Region* rb = region_at(b.object[1]);
        CHECK(ra && rb && (ra->entry + ra->cap <= rb->entry || rb->entry + rb->cap <= ra->entry));
        CHECK((places(a.at(0), 16) == std::vector<std::uint32_t>{0}) && (places(b.at(0), 16) == std::vector<std::uint32_t>{0}));
    }
    // A range taken while a list made before its own is still being made (2b): its list is found - the take waits.
    {
        std::uint32_t* mem = carve(2 * 4096 + 1024);
        static std::atomic<int> state{0};
        static u64 slow_end = 0;
        Over slow(mem, 4096), quick(mem + 4096 + 512, 4096);
        slow_end = slow.object[1];
        state = 0;
        g_hook_action = [](int stage, u64 end) {
            if (stage != 2 || end != slow_end) return;
            state = 1;
            for (int k = 0; k < 2000 && state.load() < 2; ++k) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        };
        std::thread maker([&] { slow.labels({0}); });
        while (state.load() < 1) std::this_thread::yield();
        quick.labels({0});
        std::thread release([] {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            state = 2;
        });
        CHECK((places(quick.at(0), 16) == std::vector<std::uint32_t>{0}));
        release.join();
        maker.join();
        g_hook_action = nullptr;
    }
    // Every list's entries its own: no two lists made in this pass share a part of the block.
    {
        std::vector<std::pair<const u32*, const u32*>> parts;
        for (u32 i = first_region, n = std::min(g_region_count.load(), kRegions); i < n; ++i)
            if (g_regions[i].entry) parts.push_back({g_regions[i].entry, g_regions[i].entry + g_regions[i].cap});
        std::sort(parts.begin(), parts.end());
        bool apart = true;
        for (std::size_t k = 1; k < parts.size(); ++k) apart = apart && parts[k - 1].second <= parts[k].first;
        CHECK(apart);
    }
    // A list with no packet for a range that holds one the command processor acts on: refused and counted, not run as
    // nothing; a range of packets nothing reads, with its list's no packet, runs as nothing.
    {
        Buffer b(256);
        b.put(0, 0x47, 6);
        b.note(0, 0x47);
        b.put(10, 0x3c, 7);  // a wait nobody noted
        b.put(20, 0x76, 3);  // SET_SH_REG: nothing reads it
        Taken t;
        std::vector<std::uint8_t> copy;
        std::vector<Packet> packets;
        int why = -2;
        const u64 refused = g_hand_refused[kRefEmpty].load();
        take(b.at(10), 7 * 4, &t);
        CHECK(t.state == Taken::kTaken && t.entries.empty());
        CHECK(!hand_over(b.at(10), 7 * 4, t, &copy, &packets, &why) && why == kRefEmpty && g_hand_refused[kRefEmpty].load() == refused + 1);
        take(b.at(20), 3 * 4, &t);
        CHECK(hand_over(b.at(20), 3 * 4, t, &copy, &packets, &why) && packets.empty());
    }
    return g_failed - failed_before;
}

}  // namespace

int g_host_lists_mutant = 0;
void (*g_host_lists_make_hook)(int, std::uint64_t) = [](int stage, std::uint64_t end) {
    if (g_hook_action) g_hook_action(stage, end);
};

int main() {
    if (!g_pool) {
        std::printf("host_lists_test: no room for the lists' entries\n");
        return 1;
    }

    // Recorded in order, taken by range, places from the range's start.
    {
        Buffer b(4096);
        b.put(0, 0x10, 4, kGxNativeMagic);   // a token
        b.put(4, 0x10, 6, 0x68750001u);      // a marker: not noted
        b.put(10, 0x47, 6);                  // a label
        b.put(16, 0x3c, 7);                  // a wait
        b.put(23, 0x76, 3);                  // SET_SH_REG: not noted
        b.put(26, 0x10, 4, kGxBarrierMagic);
        b.note(0, 0x10);
        b.note(10, 0x47);
        b.note(16, 0x3c);
        b.note(26, 0x10);
        Taken t;
        take(b.at(0), 30 * 4, &t);
        CHECK(t.state == Taken::kTaken);
        CHECK(entries(t) == (std::vector<std::uint32_t>{e(0, 0x10), e(10, 0x47), e(16, 0x3c), e(26, 0x10)}));
        take(b.at(10), 16 * 4, &t);  // [10, 26): the label and the wait
        CHECK(entries(t) == (std::vector<std::uint32_t>{e(0, 0x47), e(6, 0x3c)}));
        take(b.at(30), 8, &t);
        CHECK(t.state == Taken::kTaken && t.entries.empty());

        // Handed over, [0, 30) is what a walk of it acts on: its four
        // listed packets, whole, in order.
        std::vector<std::uint8_t> copy;
        std::vector<Packet> packets;
        take(b.at(0), 30 * 4, &t);
        CHECK(hand_over(b.at(0), 30 * 4, t, &copy, &packets) && packets.size() == 4 && agrees(copy, packets, b.chunk.data(), 30));

        // A token nobody noted: the hand-over leaves it out, which a walk of
        // the range would not.
        b.put(30, 0x10, 4, kGxClearMagic);
        take(b.at(0), 34 * 4, &t);
        CHECK(hand_over(b.at(0), 34 * 4, t, &copy, &packets) && !agrees(copy, packets, b.chunk.data(), 34));
        // Noted where there is a packet nothing reads (the marker): the take
        // drops it (a NOP that is no token), and the marker's range is handed
        // over as nothing, as a walk of it acts on nothing.
        b.note(4, 0x10);
        take(b.at(4), 6 * 4, &t);
        CHECK(t.state == Taken::kTaken && t.entries.empty());
        CHECK(hand_over(b.at(4), 6 * 4, t, &copy, &packets) && packets.empty() && agrees(copy, packets, b.chunk.data() + 4, 6));
        // A list that names a marker anyway (as an earlier round's would):
        // its hand-over holds a packet no walk acts on.
        Taken named;
        named.state = Taken::kTaken;
        named.entries = {e(0, 0x10)};
        CHECK(hand_over(b.at(4), 6 * 4, named, &copy, &packets) && !agrees(copy, packets, b.chunk.data() + 4, 6));
    }

    // Written over again (a packet at or before the last one recorded): the
    // list starts over with it.
    {
        Buffer b(1024);
        for (std::size_t dw : {10, 15, 20, 30}) b.put(dw, dw == 30 ? 0x3c : 0x47, 3);
        b.note(10, 0x47);
        b.note(20, 0x47);
        b.note(30, 0x3c);
        b.note(15, 0x47);
        Taken t;
        take(b.at(0), 100 * 4, &t);
        CHECK(entries(t) == (std::vector<std::uint32_t>{e(15, 0x47)}));
        b.put(0, 0x20, 3);
        b.note(0, 0x20);
        b.note(10, 0x47);
        take(b.at(0), 100 * 4, &t);
        CHECK(entries(t) == (std::vector<std::uint32_t>{e(0, 0x20), e(10, 0x47)}));
        b.note(10, 0x47);  // at the last one's place
        take(b.at(0), 100 * 4, &t);
        CHECK(entries(t) == (std::vector<std::uint32_t>{e(10, 0x47)}));
        // An entry whose packet is no longer there (a round that wrote data
        // over it): dropped when taken.
        b.note(12, 0x10);
        b.chunk[12] = 0x12345678u;
        const u64 stale = g_stale.load();
        take(b.at(0), 100 * 4, &t);
        CHECK(entries(t) == (std::vector<std::uint32_t>{e(10, 0x47)}) && g_stale.load() == stale + 1);
        // A NOP entry whose packet is a NOP but no longer a token (a marker
        // written over it): dropped; a two-dword barrier token is kept.
        b.put(50, 0x10, 4, kGxNativeMagic);
        b.note(50, 0x10);
        b.put(54, 0x10, 2, kGxBarrierMagic);
        b.note(54, 0x10);
        b.put(50, 0x10, 4, 0x68750001u);
        take(b.at(0), 100 * 4, &t);
        CHECK(entries(t) == (std::vector<std::uint32_t>{e(10, 0x47), e(54, 0x10)}) && g_stale.load() == stale + 3);
    }

    // A chunk's segments: the command buffer's start moves to each one's
    // first packet (GX's segment close), its end stays - one list, each
    // segment's range taken from it.
    {
        Buffer b(4096);
        for (std::size_t dw : {0, 8, 20, 30, 44}) b.put(dw, 0x10, 4, kGxNativeMagic);
        b.note(0, 0x10);
        b.note(8, 0x10);
        b.object[0] = b.at(20);  // the first segment, [0, 20), submitted
        b.note(20, 0x10);
        b.note(30, 0x10);
        b.object[0] = b.at(40);
        b.note(44, 0x10);
        Taken t;
        take(b.at(0), 20 * 4, &t);
        CHECK(entries(t) == (std::vector<std::uint32_t>{e(0, 0x10), e(8, 0x10)}));
        take(b.at(20), 20 * 4, &t);
        CHECK(entries(t) == (std::vector<std::uint32_t>{e(0, 0x10), e(10, 0x10)}));
        take(b.at(40), 8 * 4, &t);
        CHECK(entries(t) == (std::vector<std::uint32_t>{e(4, 0x10)}));
        Region* r = region_at(b.object[1]);
        CHECK(r && r->lo.load() == b.begin() && r->count.load() == 5);
    }

    // An arena's chunk: its command buffer's start moves to each segment's
    // and its end down by each label carved from the chunk's end, so the
    // arena's geometry names the chunk - one list for all its packets.
    {
        std::uint32_t* mem = carve(4 * 1024);           // four chunks of 4 KiB
        const u64 base = reinterpret_cast<u64>(mem) + 16;  // as GX's arenas, not aligned to the chunk
        note_arena(base, 4096, 3);
        note_arena(base, 4096, 3);  // met again: once
        CHECK(g_arena_count.load() >= 1);
        Buffer b(1);  // only its object: the chunk is the arena's second
        b.object[0] = base + 4096;
        b.object[1] = base + 2 * 4096 - 8;
        b.object[2] = base + 4096;
        const auto at = [&](std::size_t dw) { return base + 4096 + dw * 4; };
        const auto put = [&](std::size_t dw, std::uint32_t op, std::size_t len, std::uint32_t first) {
            auto* p = reinterpret_cast<std::uint32_t*>(at(dw));
            p[0] = 0xc0000000u | (static_cast<std::uint32_t>(len - 2) << 16) | (op << 8);
            for (std::size_t k = 1; k < len; ++k) p[k] = 0;
            if (len > 1) p[1] = first;
        };
        put(0, 0x10, 4, kGxNativeMagic);
        host_lists::note(b.cb(), at(0), 0x10);
        b.object[1] -= 8;  // a label carved from the end
        put(4, 0x47, 6, 0);
        host_lists::note(b.cb(), at(4), 0x47);
        b.object[0] = at(10);  // a segment submitted
        put(10, 0x10, 4, kGxNativeMagic);
        host_lists::note(b.cb(), at(10), 0x10);
        Taken t;
        take(at(0), 10 * 4, &t);
        CHECK(entries(t) == (std::vector<std::uint32_t>{e(0, 0x10), e(4, 0x47)}));
        take(at(10), 4 * 4, &t);
        CHECK(entries(t) == (std::vector<std::uint32_t>{e(0, 0x10)}));
        Region* r = region_at(base + 2 * 4096);
        CHECK(r && r->lo.load() == base + 4096 && r->count.load() == 3);
        chunk_handed_out(base + 4096, 4096);
        take(at(0), 14 * 4, &t);
        CHECK(t.state == Taken::kTaken && t.entries.empty());
    }

    // Rounds: a chunk's first packet begins one, a packet at or before the
    // last one recorded another, GX handing the chunk out another;
    // rounds_since counts those begun after a count read before them, for
    // any address in the chunk (newest first, four at most), and none
    // outside a chunk or for a count read after them.
    {
        Buffer b(1024);
        for (std::size_t dw : {0, 4, 10, 20}) b.put(dw, 0x47, 6);
        const u64 s0 = round_seq_now();
        b.note(0, 0x47);  // the chunk's first packet: its first round
        const u64 s1 = round_seq_now();
        CHECK(s1 == s0 + 1);
        b.note(10, 0x47);  // on in order: the same round
        CHECK(round_seq_now() == s1);
        Reuse at;
        CHECK(rounds_since(b.at(12), 8, s1, &at) == 0);
        CHECK(rounds_since(b.at(12), 8, s0, &at) == 1 && at.rounds_later == 1 && at.first_seq == s1);
        CHECK(at.chunk_end == b.object[1] && at.chunk_lo == b.begin() && at.written_to == b.at(10));
        b.note(4, 0x47);  // at an earlier place: the chunk written again, a new round
        const u64 s2 = round_seq_now();
        CHECK(s2 == s1 + 1);
        CHECK(rounds_since(b.at(500), 4, s1, &at) == 1 && at.first_seq == s2 && at.written_to == b.at(4));
        CHECK(rounds_since(b.at(500), 4, s0, &at) == 2 && at.first_seq == s1);
        CHECK(rounds_since(b.at(500), 4, s2, &at) == 0);
        // What of the round under way is submitted: before it, a write is
        // what the walk will read; inside it, the walk has its copy.
        CHECK(rounds_since(b.at(50), 4, s1, &at) == 1 && at.unsubmitted);
        note_submitted(b.at(0), 100 * 4);
        CHECK(rounds_since(b.at(50), 4, s1, &at) == 1 && !at.unsubmitted);
        CHECK(rounds_since(b.at(150), 4, s1, &at) == 1 && at.unsubmitted);
        note_submitted(b.at(100), 100 * 4);
        CHECK(rounds_since(b.at(150), 4, s1, &at) == 1 && !at.unsubmitted);
        for (int k = 0; k < 5; ++k) b.note(0, 0x47);  // five more rounds
        CHECK(rounds_since(b.at(0), 4, s1, &at) == 4 && at.rounds_later == -1);
        CHECK(at.unsubmitted);  // a new round: nothing of it submitted
        CHECK(rounds_since(b.at(0), 4, round_seq_now() - 1, &at) == 1);
        CHECK(rounds_since(b.begin() + 1030 * 4, 4, s0, &at) == 0);  // in the gap after the chunk: no chunk
        CHECK(rounds_since(b.at(0), 4, 0, &at) == 0);                 // untagged: never
        // The arena hands it out again: a round, before any packet of it.
        const u64 s3 = round_seq_now();
        chunk_handed_out(b.begin(), 1024 * 4);
        CHECK(rounds_since(b.at(100), 4, s3, &at) == 1 && at.written_to == 0);
    }

    // GX's arena hands the chunk out again: its list starts over.
    {
        Buffer b(1024);
        b.put(2, 0x10, 4, kGxNativeMagic);
        b.put(5, 0x47, 3);
        b.put(9, 0x10, 4, kGxNativeMagic);
        b.note(5, 0x47);
        b.note(9, 0x10);
        chunk_handed_out(b.begin(), 1024 * 4);
        Taken t;
        take(b.at(0), 64, &t);
        CHECK(t.state == Taken::kTaken && t.entries.empty());
        b.note(2, 0x10);
        take(b.at(0), 64, &t);
        CHECK(entries(t) == (std::vector<std::uint32_t>{e(2, 0x10)}));
        chunk_handed_out(b.begin() + 4096 * 64, 4096);  // a chunk with no list: nothing
    }

    // A list that fills up stops recording, and its ranges are not covered,
    // until the chunk starts over.
    {
        Buffer b(8192);  // room for 4096 entries: the least a list has
        const u64 dwords = 8192;
        Region* r = nullptr;
        for (std::uint32_t k = 0; k < dwords; ++k) b.chunk[k] = 0xc0001000u;  // NOP headers, op 0x10
        for (std::uint32_t k = 0; k < dwords; ++k) b.note(k, 0x10);
        r = region_at(b.object[1]);
        CHECK(r && r->cap == 4096);  // at least 4096 entries a list
        CHECK(r && (r->flags.load() & kOverflow));
        Taken t;
        take(b.at(0), dwords * 4, &t);
        CHECK(t.state == Taken::kOverflowed);
        std::vector<std::uint8_t> out;
        int why = -2;
        CHECK(!hand_over(b.at(0), 4 * 4, t, &out, nullptr, &why) && why == kRefOverflowed);
        b.put(0, 0x47, 6);
        b.note(0, 0x47);  // the chunk from its start again
        take(b.at(0), dwords * 4, &t);
        CHECK(t.state == Taken::kTaken && entries(t) == (std::vector<std::uint32_t>{e(0, 0x47)}));
    }

    // Outside any chunk, or across a chunk's end: no list. A packet outside
    // its command buffer's chunk is not recorded.
    {
        Buffer b(512);
        b.note(1, 0x47);
        Taken t;
        take(b.at(0) - 4096, 64, &t);
        CHECK(t.state == Taken::kNoList);
        take(b.at(500), 64 * 4, &t);  // past the end
        CHECK(t.state == Taken::kNoList);
        const u64 unkeyed = g_unkeyed.load();
        host_lists::note(b.cb(), b.at(600), 0x47);
        CHECK(g_unkeyed.load() == unkeyed + 1);
        // A range with no list is refused: it can be nothing when it holds
        // nothing a walk acts on, not when it holds a token.
        std::vector<std::uint8_t> out;
        int why = -2;
        take(b.at(0) - 4096, 64, &t);
        CHECK(!hand_over(b.at(0) - 4096, 64, t, &out, nullptr, &why) && why == kRefNoList);
        auto* gap = reinterpret_cast<std::uint32_t*>(b.at(0) - 4096);
        CHECK(nop_only(gap, 16));
        gap[0] = hdr3(0x10, 4);
        gap[1] = kGxNativeMagic;
        CHECK(!nop_only(gap, 16));
        gap[0] = gap[1] = 0;
    }

    // An indirect buffer inside a range: the call and the label after it
    // handed over; its callee taken from its own list where the call is met,
    // as a walk of the callee acts on it. The callee's list missing a packet
    // (a wait nobody noted): its copy differs from its walk.
    {
        Buffer ring(256), callee(256);
        ring.put(0, 0x3f, 4);
        ring.put(4, 0x49, 7);
        ring.note(0, 0x3f);
        ring.note(4, 0x49);
        callee.put(0, 0x10, 4, kGxDispatchMagic);
        callee.put(4, 0x47, 6);
        callee.note(0, 0x10);
        callee.note(4, 0x47);
        Taken t;
        std::vector<std::uint8_t> copy;
        std::vector<Packet> packets;
        take(ring.at(0), 11 * 4, &t);
        CHECK(hand_over(ring.at(0), 11 * 4, t, &copy, &packets) && packets.size() == 2 && agrees(copy, packets, ring.chunk.data(), 11));
        take(callee.at(0), 10 * 4, &t);
        CHECK(copy_listed(callee.at(0), 10 * 4, t, &copy, &packets) == -1 && agrees(copy, packets, callee.chunk.data(), 10));
        callee.put(10, 0x3c, 7);
        take(callee.at(0), 17 * 4, &t);
        CHECK(copy_listed(callee.at(0), 17 * 4, t, &copy, &packets) == -1 && !agrees(copy, packets, callee.chunk.data(), 17));
    }

    // The handoff: the range as its listed packets, copied whole in order;
    // walked as before without a list, past a full one, with a packet past
    // the range's end, or (the proof) with a packet the list does not
    // account for.
    {
        Buffer b(4096);
        b.put(0, 0x10, 4, kGxNativeMagic);   // token
        b.put(4, 0x10, 6, 0x68750001u);      // marker
        b.put(10, 0x47, 6);                  // label
        b.put(16, 0x76, 3);                  // SET_SH_REG
        b.put(19, 0x3c, 7);                  // wait
        b.chunk[26] = 0x80000000u;           // a type-2 filler
        b.note(0, 0x10);
        b.note(10, 0x47);
        b.note(19, 0x3c);
        Taken t;
        take(b.at(0), 27 * 4, &t);
        std::vector<std::uint8_t> out;
        CHECK(hand_over(b.at(0), 27 * 4, t, &out));
        std::vector<std::uint8_t> want;
        for (const auto& [dw, len] : {std::pair{0, 4}, std::pair{10, 6}, std::pair{19, 7}}) {
            const auto* p = reinterpret_cast<const std::uint8_t*>(&b.chunk[dw]);
            want.insert(want.end(), p, p + len * 4);
        }
        CHECK(out == want);
        g_prove = true;
        CHECK(hand_over(b.at(0), 27 * 4, t, &out) && out == want);
        // A token the list does not have: the proof refuses the range.
        b.put(26, 0x10, 4, kGxCopyMagic);
        Taken t2;
        take(b.at(0), 30 * 4, &t2);
        const u64 proof = g_hand_refused[kRefProof].load();
        CHECK(!hand_over(b.at(0), 30 * 4, t2, &out) && g_hand_refused[kRefProof].load() == proof + 1);
        // A list naming a marker (nothing reads it): refused too.
        Buffer c(256);
        c.put(0, 0x10, 6, 0x68750002u);
        Taken marker;
        marker.state = Taken::kTaken;
        marker.entries = {e(0, 0x10)};
        CHECK(!hand_over(c.at(0), 6 * 4, marker, &out));
        g_prove = false;
        // Without the proof, the list is trusted; a packet past the end is not.
        take(b.at(0), 22 * 4, &t2);  // ends inside the wait at 19
        const u64 past = g_hand_refused[kRefPastEnd].load();
        CHECK(!hand_over(b.at(0), 22 * 4, t2, &out) && g_hand_refused[kRefPastEnd].load() == past + 1);
        Taken none;
        CHECK(!hand_over(b.at(0), 64, none, &out));
        Taken full;
        full.state = Taken::kOverflowed;
        CHECK(!hand_over(b.at(0), 64, full, &out));
    }

    // What the walk acts on, by packet.
    {
        const std::uint32_t token[] = {kGxNativeMagic, 0, 0}, marker[] = {0x68750002u}, zpass[] = {57u | (1u << 8), 0, 0},
                            flush[] = {0x2cu, 0, 0};
        CHECK(carried(0x10, token, 3) && !carried(0x10, marker, 1) && !carried(0x10, nullptr, 0));
        CHECK(carried(0x46, zpass, 3) && !carried(0x46, flush, 3));
        for (std::uint32_t op : {0x15u, 0x16u, 0x20u, 0x24u, 0x25u, 0x27u, 0x2du, 0x35u, 0x33u, 0x37u, 0x3cu, 0x3fu, 0x47u, 0x48u, 0x49u,
                                 0x50u, 0x81u, 0x83u, 0x84u, 0x85u, 0x86u, 0x88u})
            CHECK(carried(op, token, 3));
        for (std::uint32_t op : {0x11u, 0x12u, 0x13u, 0x26u, 0x28u, 0x2au, 0x2fu, 0x58u, 0x68u, 0x69u, 0x76u, 0x79u, 0x80u})
            CHECK(!carried(op, token, 3));
    }

    // Many threads making and filling chunks' lists at once - two at a time
    // on the same chunk's first packet, as a race to make its region - while
    // this thread takes their ranges.
    {
        constexpr int kThreads = 8, kChunks = 64, kPackets = 200;
        std::vector<Buffer> bufs;
        bufs.reserve(kChunks);
        for (int c = 0; c < kChunks; ++c) {
            bufs.emplace_back(1024);
            for (int k = 0; k < kPackets; ++k) bufs.back().put(static_cast<std::size_t>(k) * 4, 0x10, 4, kGxNativeMagic);
        }
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&bufs, t] {
                for (int c = t; c < kChunks; c += kThreads) {
                    for (int k = 0; k < kPackets; ++k) bufs[c].note(static_cast<std::size_t>(k) * 4, 0x10);
                }
            });
        }
        // Two threads making one new chunk's region at once: one region.
        const u64 key = reinterpret_cast<u64>(carve(4096));
        std::thread a([key] { (void)region_of(key + 4096 * 4, key, false); });
        std::thread b2([key] { (void)region_of(key + 4096 * 4, key, false); });
        Taken t;
        for (int round = 0; round < 200; ++round) take(bufs[round % kChunks].at(0), 64, &t);
        for (auto& th : threads) th.join();
        a.join();
        b2.join();
        int bad = 0;
        for (int c = 0; c < kChunks; ++c) {
            take(bufs[c].at(0), kPackets * 4 * 4, &t);
            if (t.state != Taken::kTaken || t.entries.size() != kPackets) ++bad;
            for (std::size_t k = 0; k < t.entries.size(); ++k)
                if (t.entries[k] != e(static_cast<std::uint32_t>(k) * 4, 0x10)) ++bad;
        }
        CHECK(bad == 0);
        int regions_at = 0;
        for (const Slot& s : g_slots) regions_at += s.key.load() == key + 4096 * 4;
        CHECK(regions_at == 1);
    }

    // The programs and the lookups, then their mutants.
    if (check_programs()) std::printf("host_lists: the command processor's programs: %d failures\n", g_failed);
    if (check_lookups()) std::printf("host_lists: the lookups and the lists' making: %d failures\n", g_failed);
    static const char* const kMistake[] = {"",
                                           "a packet's dwords one short in its program",
                                           "a range's last packet left out of its program",
                                           "a packet placed a dword off in its copy",
                                           "a token taken for a NOP of no token",
                                           "any packet taken for a NOP",
                                           "a NOP past the range's end taken whole",
                                           "a NOP of a token's three dwords let by",
                                           "a constant-RAM dump taken as inert",
                                           "a call taken as inert",
                                           "anything taken as inert",
                                           "a callee's copy counted as a handoff",
                                           "a range outside the arenas taken from the first list by end (an old buffer's)",
                                           "a list with no packet for a range that holds one run as nothing",
                                           "a list's entries taken from the block's count read again (another list's)",
                                           "the index stopped at a list still being made",
                                           "a list begun again still reaching as far down as an older buffer with its end"};
    constexpr int kMutants = 16;
    int missed = 0;
    for (int m = 1; m <= kMutants; ++m) {
        g_host_lists_mutant = m;
        const int quiet = g_failed;
        g_quiet = true;
        const int bad = check_programs() + check_lookups();
        g_quiet = false;
        g_host_lists_mutant = 0;
        g_failed = quiet;
        if (!bad) {
            ++missed;
            std::printf("FAIL: mutant %d (%s) not caught\n", m, kMistake[m]);
        }
    }
    if (missed) ++g_failed;

    report();
    std::printf("host_lists: %s\n", g_failed ? "FAILED" : "ok");
    return g_failed ? 1 : 0;
}
