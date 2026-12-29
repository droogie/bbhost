// A map block's parts, looked at 20 a frame in play and all at once on a
// loading screen (engine/map_parts.h), in the game's own code: its walk of a
// block's parts (sub_19934d0) in the loaded eboot on generated blocks, as the
// game has it and with ours in place.
//   - With 20 ours leaves the block, its parts and the list of changed parts
//     as the game's own does, call for call, and gives the same answers.
//   - With all of them one call leaves everything as the game's own does at
//     the end of its round, however many calls that takes, and the list of
//     changed parts never runs over.
// Each planted mistake is caught. Skips without the 1.09 eboot.
#include "engine/map_parts.h"

#include "decomp/eboot_kit.h"
#include "guest_abi.h"

#include <sys/mman.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr std::uint64_t kWalk = 0x19934d0, kPanic = 0x24b55b0;
constexpr int kMostParts = 600;

// A model a part waits for: 4 is loaded.
struct Model {
    std::uint8_t before[0x78];
    std::uint8_t state;
    std::uint8_t after[7];
};
struct Models {
    std::uint32_t count, pad;
    struct {
        const Model* model;
        std::uint64_t more;
    } of[3];
};
// The list of changed parts (made at 0x1992840) and a part's entry in it.
struct Changed;
struct Entry {
    Changed* list;
    std::uint16_t index, flags;
    std::uint8_t more, pad[3];
};
struct Changed {
    std::uint32_t capacity, pad0;
    Entry* entries;
    std::uint32_t count, pad1;
    std::uint16_t* parts;
    std::uint64_t left[2];
};
struct Part {
    Entry* entry;
    std::uint8_t to190[0x188];
    std::uint8_t has;  // +0x190
    std::uint8_t to198[7];
    const void* resource;  // +0x198
    std::uint64_t to1a8;
    const Models* models;  // +0x1a8
    std::uint8_t done;     // +0x1b0
    std::uint8_t to221[0x70];
    std::uint8_t told;  // +0x221: 0 gone, 2 loaded, 4 shown
    std::uint8_t to248[0x26];
};
static_assert(offsetof(Part, has) == 0x190 && offsetof(Part, models) == 0x1a8 && offsetof(Part, told) == 0x221 && sizeof(Part) == 0x248);
struct Masks {
    std::uint64_t of[8];
    Part* part;
};
static_assert(sizeof(Masks) == 0x48);
struct alignas(16) Block {
    std::uint8_t to38[0x38];
    std::uint64_t masks[16];  // +0x38: those wanted now and last, to show and to load
    std::uint32_t show, load;  // +0xb8: the places in the two walks
    std::uint64_t kept[16];    // +0xc0
    std::uint32_t parts, pad0;
    Part* part;
    std::uint32_t entries, pad1;  // +0x150
    Masks* entry;
    Changed* changed;
    std::uint8_t to180[0x18];
    std::uint32_t ready, round;  // +0x180
    std::uint8_t to198[0x10];
};
static_assert(offsetof(Block, show) == 0xb8 && offsetof(Block, kept) == 0xc0 && offsetof(Block, entries) == 0x150 &&
              offsetof(Block, ready) == 0x180 && sizeof(Block) == 0x1a0);

// Everything the walk writes to, in one piece, and what it only reads.
struct World {
    Block block;
    Changed changed;
    Entry entry[kMostParts];
    Part part[kMostParts];
    std::uint16_t list[kMostParts + 1];
};
World g_w;
Masks g_masks[kMostParts];
Models g_models[kMostParts];
Model g_model[2];
int g_panics = 0;

GUEST_ABI void panic(const char*, int, const char*) { ++g_panics; }

int g_failed = 0;
bool g_quiet = false;
void check(bool ok, const char* what, long a = 0, long b = 0) {
    if (ok) return;
    if (++g_failed <= 20 && !g_quiet) std::printf("FAIL: %s (%ld, %ld)\n", what, a, b);
}

std::atomic<std::int32_t>* g_budget = nullptr;  // what the stub reads

struct Answer {
    std::uint32_t ready;
    std::int32_t counted;
    bool operator==(const Answer& o) const { return ready == o.ready && counted == o.counted; }
};
Answer walk() {
    Answer a{0, 0};
    a.ready = eboot_kit::fn<GUEST_ABI std::uint32_t (*)(Block*, std::int32_t*)>(kWalk)(&g_w.block, &a.counted);
    return a;
}

// The game's bytes at the two places the budget is put into its register, or ours.
void place(bool ours, std::uint64_t stub_at, bool again = true) {
    std::uint8_t first[sizeof(map_parts::kBudgetBytes)];
    std::memcpy(first, map_parts::kBudgetBytes, sizeof(first));
    if (ours) (void)map_parts::jump(first, 0, stub_at);
    std::memcpy(eboot_kit::at(map_parts::kBudget), first, sizeof(first));
    std::memcpy(eboot_kit::at(map_parts::kAgain), ours && again ? map_parts::kNop : map_parts::kBudgetBytes, sizeof(first));
}

// A block of up to kMostParts parts: how many of them are to be there changes from block to block, from none to all.
void generate(eboot_kit::Rng& rng) {
    std::memset(&g_w, 0, sizeof(g_w));
    const int n = rng.chance(0.05) ? rng.range(0, 1) : rng.range(2, kMostParts);
    const double dense = rng.uniform(0.0f, 1.0f), done = rng.chance(0.5) ? 1.0 : rng.uniform(0.0f, 1.0f);
    const auto mask = [&](double p) {
        std::uint64_t m = 0;
        for (int i = 0; i < 4; ++i)
            if (rng.chance(p)) m |= 1ull << rng.range(0, 63);
        return m;
    };
    g_model[0].state = 4;
    g_model[1].state = static_cast<std::uint8_t>(rng.range(0, 3));
    Block& b = g_w.block;
    for (std::uint64_t& m : b.masks) m = rng.chance(0.1) ? 0 : mask(0.7);
    if (rng.chance(0.1)) std::memcpy(b.masks + 4, b.masks, 32), std::memcpy(b.masks + 12, b.masks + 8, 32);  // nothing new is wanted
    b.parts = static_cast<std::uint32_t>(n);
    b.part = g_w.part;
    b.entries = static_cast<std::uint32_t>(n);
    b.entry = g_masks;
    b.changed = &g_w.changed;
    b.ready = 1;
    g_w.changed.capacity = static_cast<std::uint32_t>(n);
    g_w.changed.entries = g_w.entry;
    g_w.changed.parts = g_w.list;
    g_w.list[n] = 0xbeef;  // (one behind the list's end)
    for (int i = 0; i < n; ++i) {
        g_w.entry[i] = {&g_w.changed, static_cast<std::uint16_t>(i), 0, 0, {}};
        Part& p = g_w.part[i];
        p.entry = &g_w.entry[i];
        p.told = static_cast<std::uint8_t>(2 * rng.range(0, 2));
        if (rng.chance(0.2)) {  // on the list already
            g_w.entry[i].flags = static_cast<std::uint16_t>(1u << rng.range(0, 4));
            g_w.entry[i].more = 1;
            g_w.list[g_w.changed.count++] = static_cast<std::uint16_t>(i);
        }
        p.has = static_cast<std::uint8_t>(rng.chance(done) ? 7 : rng.range(0, 7));
        p.resource = rng.chance(0.7) ? &g_model[0] : nullptr;
        p.done = rng.chance(0.3);
        Models& m = g_models[i];
        m.count = static_cast<std::uint32_t>(rng.range(0, 3));
        for (auto& o : m.of) o.model = rng.chance(0.2) ? nullptr : &g_model[rng.chance(done) ? 0 : 1];
        p.models = rng.chance(done) ? &m : nullptr;
        for (std::uint64_t& w : g_masks[i].of) w = mask(dense);
        g_masks[i].part = &p;
    }
}

bool same(const World& a, const World& b) { return std::memcmp(&a, &b, sizeof(World)) == 0; }

struct Seen {
    long blocks = 0, calls = 0, most = 0, told[3] = {}, ready = 0;
};

void blocks(eboot_kit::Rng& rng, int cases, std::uint64_t stub_at, std::int32_t all, bool again, Seen& seen) {
    static World before;
    static std::vector<World> game;
    std::vector<Answer> answers;
    for (int c = 0; c < cases; ++c) {
        generate(rng);
        std::memcpy(&before, &g_w, sizeof(g_w));
        // The game's own, to the end of its round.
        place(false, 0);
        game.clear();
        answers.clear();
        g_panics = 0;
        do {
            answers.push_back(walk());
            game.push_back(g_w);
        } while ((g_w.block.show || g_w.block.load) && game.size() < 100);
        check(!g_w.block.show && !g_w.block.load, "the game's own does not come round", static_cast<long>(game.size()));
        const long calls = static_cast<long>(game.size());
        // Ours at 20, call for call.
        place(true, stub_at, again);
        g_budget->store(map_parts::kInPlay);
        std::memcpy(&g_w, &before, sizeof(g_w));
        for (long i = 0; i < calls; ++i) {
            const Answer a = walk();
            check(a == answers[static_cast<std::size_t>(i)], "at 20: another answer than the game's own", i, calls);
            check(same(g_w, game[static_cast<std::size_t>(i)]), "at 20: something is left otherwise than by the game's own", i, calls);
        }
        // Ours with all of them: its one call against the whole round.
        g_budget->store(all);
        std::memcpy(&g_w, &before, sizeof(g_w));
        const Answer a = walk();
        check(a == answers.back(), "all at once: another answer than the game's own at the end of its round", static_cast<long>(a.ready), calls);
        check(same(g_w, game.back()), "all at once: something is left otherwise than by the game's own round", c, calls);
        check(!g_panics && g_w.changed.count <= g_w.changed.capacity && g_w.list[g_w.block.parts] == 0xbeef, "the list of changed parts runs over",
              g_w.changed.count, g_w.changed.capacity);
        ++seen.blocks;
        seen.calls += calls;
        seen.most = std::max(seen.most, calls);
        seen.ready += static_cast<long>(a.ready);
        for (std::uint32_t i = 0; i < g_w.block.parts; ++i) ++seen.told[std::min(g_w.part[i].told / 2, 2)];
    }
}

}  // namespace

int main() {
    const char* const name = "map_parts_test";
    eboot_kit::load(name);
    using namespace map_parts;
    check(std::memcmp(eboot_kit::at(kBudget), kBudgetBytes, sizeof(kBudgetBytes)) == 0 && std::memcmp(eboot_kit::at(kBudgetOn), kOnBytes, sizeof(kOnBytes)) == 0,
          "the code's bytes are not the ones expected");
    eboot_kit::stub(kPanic, reinterpret_cast<const void*>(&panic));
    const std::uint64_t page = kBudget & ~0xfffull;
    void* near = mmap(reinterpret_cast<void*>(0x20000000), 0x1000, PROT_READ | PROT_WRITE | PROT_EXEC,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (near == MAP_FAILED || mprotect(reinterpret_cast<void*>(page), 0x1000, PROT_READ | PROT_WRITE | PROT_EXEC) != 0) {
        std::printf("%s: no page near the image\n", name);
        return 1;
    }
    auto* code = static_cast<std::uint8_t*>(near);
    const std::uint64_t at = reinterpret_cast<std::uint64_t>(near);
    g_budget = new (code + 0x800) std::atomic<std::int32_t>{kInPlay};
    check(stub(code, at, 0, g_budget) == kStubBytes, "the stub cannot be written");
    if (g_failed) return 1;
    eboot_kit::Rng rng(kWalk);
    Seen seen;
    blocks(rng, 2000, at, kAll, true, seen);
    std::printf("%ld blocks: a round took the game %ld calls, at most %ld, and ours one; parts left gone %ld, loaded %ld, shown %ld; %ld blocks ready\n", seen.blocks,
                seen.calls, seen.most, seen.told[0], seen.told[1], seen.told[2], seen.ready);
    check(seen.most > 20 && seen.calls > 5 * seen.blocks && seen.told[0] && seen.told[1] && seen.told[2] && seen.ready > 100 && seen.ready < seen.blocks - 100,
          "the blocks do not show enough", seen.calls, seen.ready);
    const int failed = g_failed;
    // Planted: the variable's address taken for what it holds, the second 20 left in place, and "all" that is none.
    g_quiet = true;
    int caught = 0;
    for (int m = 0; m < 3; ++m) {
        std::uint8_t good[kStubBytes];
        std::memcpy(good, code, sizeof(good));
        if (m == 0) code[11] = 0x89, code[12] = 0xf6;  // mov r14d, r14d
        g_failed = 0;
        Seen ignored;
        blocks(rng, 200, at, m == 2 ? -1 : kAll, m != 1, ignored);
        caught += g_failed != 0;
        if (!g_failed) std::printf("FAIL: planted mistake %d is not caught\n", m + 1);
        std::memcpy(code, good, sizeof(good));
    }
    std::printf("%s: %d failed; %d of 3 planted mistakes caught\n", name, failed, caught);
    return failed || caught != 3;
}
