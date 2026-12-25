// The clears kept for a target that has no image yet (host/kept_clears.h).
//
// The table may forget a clear only where a later one covers it, so what it
// says is held against a picture: every clear asked for is painted on a small
// target of a few slices, two planes and 6x5 texels in its turn, and the ones
// the table hands out at the first use are painted on another, in the order
// handed out. The two must be the same, texel by texel, for 200,000 random
// clears of resources that share their places in memory - several alive at
// one place, as where a dead one's end is not told yet - while uses, ends,
// copies over them and look-ups come in between. Each resource's clears must
// stay its own, a repeated clear must not pile up, a copy must take the clears
// of the images it writes over whole and no others, and a resource's first
// clear at a place must be told as the first.
//
// Then the cases by hand that chance meets seldom: clears through other words,
// the edges of a rectangle (also past 16 bits, and one with no height), the
// last byte of a range, addresses at the top of the address space, generation 0.
#include "host/kept_clears.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            if (++g_failures <= 20)                                                       \
                std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                                 \
    } while (0)

using gpu::kept_clears::covers;
using gpu::kept_clears::Part;

constexpr std::uint32_t kSlices = 4, kPlanes = 2, kWidth = 6, kHeight = 5;

// A clear's number, painted: 0 is what no clear has touched.
struct Picture {
    std::array<std::uint32_t, kSlices * kPlanes * kWidth * kHeight> at{};
    void paint(const Part& p, std::uint32_t number) {
        const bool whole = p.rect[2] == 0 || p.rect[3] == 0;
        for (std::uint32_t s = p.first; s < p.first + p.count && s < kSlices; ++s) {
            for (std::uint32_t plane = 0; plane < kPlanes; ++plane) {
                if (!(p.planes >> plane & 1)) continue;
                for (std::uint32_t y = 0; y < kHeight; ++y) {
                    for (std::uint32_t x = 0; x < kWidth; ++x) {
                        const bool in = x >= p.rect[0] && x < std::uint32_t{p.rect[0]} + p.rect[2] && y >= p.rect[1] && y < std::uint32_t{p.rect[1]} + p.rect[3];
                        if (whole || in) at[((s * kPlanes + plane) * kHeight + y) * kWidth + x] = number;
                    }
                }
            }
        }
    }
};

struct Clear {
    std::uint32_t number = 0;
};
using Table = gpu::kept_clears::Table<Clear>;

// What the table should hold of one resource at one place: every clear since its last use, by picture and by number.
struct Model {
    Picture all;
    std::vector<std::pair<Part, std::uint32_t>> asked;
};
using Key = std::pair<std::uint64_t, std::uint32_t>;  // place, generation

Part random_part(std::mt19937& rng) {
    const auto upto = [&](std::uint32_t n) { return static_cast<std::uint32_t>(rng() % n); };
    Part p;
    p.image = {7, 8, 9, 0x00060005, 0};
    p.first = upto(kSlices);
    p.count = 1 + upto(kSlices - p.first);
    p.planes = 1 + upto(3);
    if (upto(3) == 0) {
        const std::uint32_t x = upto(kWidth), y = upto(kHeight);
        p.rect[0] = static_cast<std::uint16_t>(x);
        p.rect[1] = static_cast<std::uint16_t>(y);
        p.rect[2] = static_cast<std::uint16_t>(1 + upto(kWidth - x));
        p.rect[3] = static_cast<std::uint16_t>(1 + upto(kHeight - y));
    }
    if (upto(4) == 0) {  // the commonest: the whole target
        p.first = 0;
        p.count = kSlices;
        p.planes = 3;
        p.rect = {};
    }
    return p;
}

// What a use gets, held against the picture of every clear asked for.
void check_taken(const std::vector<Table::Kept>& kept, const Model& m, std::uint32_t gen) {
    Picture now;
    std::uint32_t last = 0;
    for (const Table::Kept& k : kept) {
        CHECK(k.gen == gen);
        CHECK(k.clear.number > last);  // the oldest first
        last = k.clear.number;
        now.paint(k.part, k.clear.number);
    }
    CHECK(now.at == m.all.at);
    // The newest is always there, and nothing twice.
    if (!m.asked.empty()) {
        CHECK(!kept.empty() && kept.back().clear.number == m.asked.back().second);
        CHECK(kept.size() <= m.asked.size());
    } else {
        CHECK(kept.empty());
    }
}

void random_clears() {
    std::mt19937 rng(20261224);
    Table t;
    std::map<Key, Model> model;
    constexpr std::uint64_t kBase = 0x1e0a60000ull, kStep = 0x100;
    constexpr std::uint32_t kPlacesTried = 12, kGens = 3;
    std::uint32_t number = 0;
    std::uint64_t covered = 0, asked = 0, firsts = 0, uses = 0, ends = 0, looks = 0, handed = 0, dropped = 0;
    const auto holds = [&](std::uint64_t base, std::uint32_t gen) {
        const auto it = model.find({base, gen});
        return it != model.end() && !it->second.asked.empty();
    };
    // A resource's image at a place has one length: less than a step, one, or a step and a half or two.
    const auto length = [](std::uint64_t base, std::uint32_t gen) { return 0x80ull * (1 + (base / kStep * 3 + gen) % 4); };
    std::uint64_t copies = 0, copied_over = 0, copies_short = 0;
    for (int round = 0; round < 260000; ++round) {
        const std::uint64_t base = kBase + kStep * (rng() % kPlacesTried);
        const std::uint32_t gen = 100 + rng() % kGens;
        const std::uint32_t what = rng() % 100;
        if (what < 78) {
            Part p = random_part(rng);
            p.bytes = length(base, gen);
            const bool first = !holds(base, gen);
            const std::size_t before = t.count(base, gen);
            std::uint64_t gone = 0;
            const bool said = t.add(base, gen, p, Clear{++number}, gone);
            CHECK(said == first);
            CHECK(t.count(base, gen) == before - gone + 1);
            covered += gone;
            ++asked;
            firsts += first;
            Model& m = model[{base, gen}];
            m.all.paint(p, number);
            m.asked.push_back({p, number});
        } else if (what < 89) {
            ++uses;
            Model& m = model[{base, gen}];
            const std::vector<Table::Kept> kept = t.take(base, gen);
            handed += kept.size();
            check_taken(kept, m, gen);
            CHECK(t.count(base, gen) == 0);
            m = Model{};
        } else if (what < 92) {
            // A copy over a range: what lies in it whole has nothing left of its clears.
            ++copies;
            const std::uint64_t bytes = 0x80ull * (1 + rng() % 8) - rng() % 2;
            std::size_t want = 0;
            for (std::uint64_t at = base; at < base + bytes; at += kStep) {
                if (at + length(at, gen) > base + bytes) {
                    copies_short += t.count(at, gen) != 0;
                    continue;
                }
                want += t.count(at, gen);
                model[{at, gen}] = Model{};
            }
            const std::size_t gone = t.overwrite(base, bytes, gen);
            copied_over += gone;
            CHECK(gone == want);
        } else if (what < 95) {
            // A resource's end: its own clears at the places of its memory, whoever else has one there.
            ++ends;
            const std::uint64_t bytes = kStep * (1 + rng() % 4) - rng() % 2;
            std::size_t want = 0;
            for (std::uint64_t at = base; at < base + bytes; at += kStep) {
                want += t.count(at, gen);
                model[{at, gen}] = Model{};
            }
            const std::size_t gone = t.drop(base, bytes, gen);
            dropped += gone;
            CHECK(gone == want);
            for (std::uint64_t at = base; at < base + bytes; at += kStep) CHECK(t.count(at, gen) == 0);
        } else {
            // A copy's look over a range.
            ++looks;
            const std::uint64_t bytes = kStep * (1 + rng() % 5) - rng() % 2;
            std::set<std::uint64_t> want;
            for (const auto& [key, m] : model) {
                if (!m.asked.empty() && key.first >= base && key.first < base + bytes) want.insert(key.first);
            }
            const std::vector<std::uint64_t> got = t.places(base, bytes);
            CHECK(std::set<std::uint64_t>(got.begin(), got.end()) == want && got.size() == want.size());
            bool any = false;
            for (std::uint32_t g = 0; g < kGens; ++g) any = any || holds(base, 100 + g);
            CHECK(t.any(base) == any);
        }
        if (round % 512 == 0) {
            std::size_t places = 0, clears = 0;
            std::set<std::uint64_t> seen;
            for (const auto& [key, m] : model) {
                if (m.asked.empty()) continue;
                clears += t.count(key.first, key.second);
                places += seen.insert(key.first).second;
            }
            CHECK(t.places() == places);
            CHECK(t.clears() == clears);
        }
    }
    // Every resource's use at the end, and nothing is left.
    for (auto& [key, m] : model) {
        const std::vector<Table::Kept> kept = t.take(key.first, key.second);
        handed += kept.size();
        check_taken(kept, m, key.second);
    }
    CHECK(t.places() == 0 && t.clears() == 0);
    CHECK(asked == handed + covered + dropped + copied_over);  // every clear went one way
    CHECK(asked > 200000 && covered > 50000 && firsts > 10000 && uses > 20000 && ends > 7000 && looks > 10000 && dropped > 5000 && handed > 40000);
    CHECK(copies > 7000 && copied_over > 5000 && copies_short > 2000);
    std::printf("random clears: %llu asked for, %llu covered by a later one, %llu handed to %llu uses, %llu under %llu copies, %llu gone with "
                "their resource; %llu firsts, %llu looks\n",
                static_cast<unsigned long long>(asked), static_cast<unsigned long long>(covered), static_cast<unsigned long long>(handed),
                static_cast<unsigned long long>(uses), static_cast<unsigned long long>(copied_over), static_cast<unsigned long long>(copies),
                static_cast<unsigned long long>(dropped), static_cast<unsigned long long>(firsts), static_cast<unsigned long long>(looks));
}

// A clear covers another exactly where nothing of the other is left: every pair of a set of parts, by picture.
void covers_by_picture() {
    std::mt19937 rng(7);
    std::uint64_t yes = 0, no = 0;
    for (int i = 0; i < 200000; ++i) {
        const Part older = random_part(rng), later = random_part(rng);
        Picture p;
        p.paint(older, 1);
        p.paint(later, 2);
        bool left = false;
        for (const std::uint32_t v : p.at) left = left || v == 1;
        // (A rectangle that is the whole slice covers no whole clear: the table does not know the target's size.)
        if (!left && later.rect[2] && later.rect[3] && !(older.rect[2] && older.rect[3])) {
            CHECK(!covers(later, older));
            continue;
        }
        CHECK(covers(later, older) == !left);
        ++(left ? no : yes);
    }
    CHECK(yes > 20000 && no > 50000);
}

Part whole(std::uint32_t first = 0, std::uint32_t count = 1, std::uint32_t planes = 1) {
    Part p;
    p.image = {1, 2, 3, 4, 0};
    p.first = first;
    p.count = count;
    p.planes = planes;
    return p;
}

void by_hand() {
    // Every one of the words that shape the image keeps two clears apart, both ways round.
    for (std::size_t i = 0; i < 5; ++i) {
        Part other = whole();
        other.image[i] ^= 0x10;
        CHECK(covers(whole(), whole()) && !covers(other, whole()) && !covers(whole(), other));
    }
    {
        Table t;
        std::uint64_t gone = 0;
        Part srgb = whole();
        srgb.image[2] = 99;
        CHECK(t.add(0x1000, 5, whole(), Clear{1}, gone));
        CHECK(!t.add(0x1000, 5, srgb, Clear{2}, gone));  // the same resource through another format: both stand
        CHECK(gone == 0 && t.count(0x1000, 5) == 2);
        CHECK(!t.add(0x1000, 5, srgb, Clear{3}, gone));
        CHECK(gone == 1);
        const std::vector<Table::Kept> kept = t.take(0x1000, 5);
        CHECK(kept.size() == 2 && kept[0].clear.number == 1 && kept[1].clear.number == 3);
        CHECK(kept.size() == 2 && kept[1].part.image[2] == 99);
    }
    // A rectangle's edges: a texel less on any side is not covered; one inside, or the same, is.
    {
        Part outer = whole(), inner = whole();
        outer.rect = {10, 20, 30, 40};
        inner.rect = {10, 20, 30, 40};
        CHECK(covers(outer, inner) && covers(whole(), inner) && !covers(outer, whole()));
        inner.rect = {9, 20, 30, 40};
        CHECK(!covers(outer, inner));
        inner.rect = {10, 19, 30, 40};
        CHECK(!covers(outer, inner));
        inner.rect = {10, 20, 31, 40};
        CHECK(!covers(outer, inner));
        inner.rect = {10, 20, 30, 41};
        CHECK(!covers(outer, inner));
        inner.rect = {11, 21, 28, 38};
        CHECK(covers(outer, inner));
        // The largest rectangles a token can name: their far edges do not wrap at 16 bits.
        outer.rect = {0, 0, 0xffff, 0xffff};
        inner.rect = {0xfff0, 0, 0xffff, 1};
        CHECK(!covers(outer, inner) && covers(outer, outer));
        inner.rect = {0, 0xfff0, 1, 0xffff};
        CHECK(!covers(outer, inner));
        // One with no width or no height is no rectangle: the slices whole, as the renderer runs it.
        inner.rect = {10, 20, 30, 0};
        outer.rect = {10, 20, 30, 40};
        CHECK(inner.whole_slices() && covers(inner, outer) && covers(inner, whole()) && !covers(outer, inner));
        inner.rect = {10, 20, 0, 40};
        CHECK(inner.whole_slices() && covers(inner, outer) && covers(inner, whole()) && !covers(outer, inner));
    }
    // A shadow atlas: its four quadrants stay beside each other, one cleared again replaces itself, the whole takes all.
    {
        Table t;
        std::uint64_t gone = 0;
        for (std::uint16_t q = 0; q < 4; ++q) {
            Part p = whole();
            p.rect = {static_cast<std::uint16_t>((q & 1) * 2048), static_cast<std::uint16_t>((q >> 1) * 2048), 2048, 2048};
            CHECK(t.add(0x16adc0000, 77, p, Clear{q + 1u}, gone) == (q == 0));
        }
        CHECK(gone == 0 && t.count(0x16adc0000, 77) == 4);
        Part p = whole();
        p.rect = {2048, 0, 2048, 2048};
        t.add(0x16adc0000, 77, p, Clear{5}, gone);
        CHECK(gone == 1 && t.count(0x16adc0000, 77) == 4);
        t.add(0x16adc0000, 77, whole(), Clear{6}, gone);
        CHECK(gone == 5 && t.count(0x16adc0000, 77) == 1);
        const std::vector<Table::Kept> kept = t.take(0x16adc0000, 77);
        CHECK(kept.size() == 1 && kept[0].clear.number == 6);
    }
    // The depth alone over both planes: the older one's stencil stands. A cube's faces, one by one, then all six.
    {
        Table t;
        std::uint64_t gone = 0;
        t.add(0x2000, 1, whole(0, 1, 3), Clear{1}, gone);
        t.add(0x2000, 1, whole(0, 1, 1), Clear{2}, gone);
        CHECK(gone == 0 && t.count(0x2000, 1) == 2);
        t.add(0x2000, 1, whole(0, 1, 2), Clear{3}, gone);  // the stencil alone: neither is covered by one clear alone
        CHECK(gone == 0 && t.count(0x2000, 1) == 3);
        t.add(0x2000, 1, whole(0, 1, 3), Clear{4}, gone);
        CHECK(gone == 3 && t.count(0x2000, 1) == 1);
        gone = 0;
        for (std::uint32_t face = 0; face < 6; ++face) t.add(0x3000, 1, whole(face, 1), Clear{face + 1}, gone);
        CHECK(gone == 0 && t.count(0x3000, 1) == 6);
        t.add(0x3000, 1, whole(1, 4), Clear{7}, gone);
        CHECK(gone == 4 && t.count(0x3000, 1) == 3);
        t.add(0x3000, 1, whole(0, 6), Clear{8}, gone);
        CHECK(gone == 7 && t.count(0x3000, 1) == 1);
    }
    // Generation 0 - a target the registry does not know - is one of its own, not every one's.
    {
        Table t;
        std::uint64_t gone = 0;
        CHECK(t.add(0x4000, 0, whole(), Clear{1}, gone) && t.add(0x4000, 9, whole(), Clear{2}, gone));
        CHECK(gone == 0 && t.places() == 1 && t.clears() == 2);
        CHECK(t.take(0x4000, 8).empty() && t.any(0x4000));
        CHECK(t.take(0x4000, 0).size() == 1 && t.any(0x4000) && t.count(0x4000, 9) == 1);
        CHECK(t.drop(0x4000, 1, 0) == 0);
        CHECK(t.take(0x4000, 9).size() == 1 && !t.any(0x4000) && t.places() == 0);
    }
    // A copy over exactly an image takes its clears, one a byte short or a byte late does not; one that ends at the top does.
    {
        Table t;
        std::uint64_t gone = 0;
        constexpr std::uint64_t kTop = 0xffffffffffffff00ull;
        Part p = whole();
        p.bytes = 0x100;
        for (const std::uint64_t at : {std::uint64_t{0x7000}, kTop}) {
            t.add(at, 3, p, Clear{1}, gone);
            t.add(at, 4, p, Clear{2}, gone);
            CHECK(t.overwrite(at, 0xff, 3) == 0 && t.overwrite(at + 1, 0x1000, 3) == 0 && t.overwrite(at - 0x10, 0x10f, 3) == 0);
            CHECK(t.count(at, 3) == 1);
            CHECK(t.overwrite(at - 0x10, 0x110, 3) == 1 && t.count(at, 3) == 0 && t.count(at, 4) == 1);
            CHECK(t.overwrite(at, 0x100, 4) == 1 && !t.any(at));
        }
        CHECK(t.places() == 0);
    }
    // A range ends before its last byte's next, and one at the top of the address space does not wrap.
    {
        Table t;
        std::uint64_t gone = 0;
        constexpr std::uint64_t kTop = 0xffffffffffffff00ull;
        for (const std::uint64_t at : {std::uint64_t{0x5000}, std::uint64_t{0x5fff}, std::uint64_t{0x6000}, kTop}) t.add(at, 3, whole(), Clear{1}, gone);
        CHECK(t.places(0x5000, 0x1000) == (std::vector<std::uint64_t>{0x5000, 0x5fff}));
        CHECK(t.places(0x5001, 0x1000) == (std::vector<std::uint64_t>{0x5fff, 0x6000}));
        CHECK(t.places(kTop, 0x1000) == (std::vector<std::uint64_t>{kTop}));
        CHECK(t.places(0x5000, 0).empty() && t.drop(0x5000, 0, 3) == 0);
        CHECK(t.drop(0x5000, 0x1000, 3) == 2 && t.places() == 2);
        CHECK(t.drop(kTop, 0x1000, 3) == 1 && t.drop(0x6000, 1, 3) == 1 && t.places() == 0);
    }
}

}  // namespace

int main() {
    covers_by_picture();
    random_clears();
    by_hand();
    if (g_failures) {
        std::fprintf(stderr, "kept_clears_test: %d checks failed\n", g_failures);
        return 1;
    }
    std::printf("kept_clears_test: ok\n");
    return 0;
}
