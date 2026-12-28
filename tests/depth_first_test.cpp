// host/depth_first.h against a model of the GPU: made-up passes over a few pixels, drawn once as they come and once with the
// depth of the walls the rule lets go first drawn before them. Every colour, the depth, the stencil and what is counted have
// to be the same. And the other way round: each of the rule's reasons to stop is met where going on would have shown.
#include "host/depth_first.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace gpu::depth_first;

namespace {

int g_bad = 0;
#define CHECK(ok, ...)                      \
    do {                                    \
        if (!(ok)) {                        \
            if (++g_bad <= 20) {            \
                std::printf("FAIL: ");      \
                std::printf(__VA_ARGS__);   \
                std::printf("\n");          \
            }                               \
        }                                   \
    } while (0)

constexpr int kPixels = 4, kTargets = 8;

struct Pixel {
    std::uint32_t colour[kTargets][4] = {};
    int depth = 0;
    std::uint8_t stencil = 0;
    std::uint32_t counted = 0;  // by a query, or written elsewhere by a shader
    bool operator==(const Pixel&) const = default;
};
using Picture = std::array<Pixel, kPixels>;

struct Fragment {
    bool there = false, dropped = false;  // dropped: by its shader
    int depth = 0;
    std::uint32_t colour = 0;
};
struct Triangle {
    bool front = true, wall = false;
    std::array<Fragment, kPixels> at;
};
struct Draw {
    enum Kind { kTriangles, kSomethingElse } kind = kTriangles;
    Tests tests;
    int least = 0, most = 9;  // the depth bounds
    VkPipelineColorBlendAttachmentState targets[kTargets] = {};
    bool query = false;
    std::vector<Triangle> triangles;
};

bool compare(VkCompareOp op, int a, int b) {
    switch (op) {
    case VK_COMPARE_OP_NEVER: return false;
    case VK_COMPARE_OP_LESS: return a < b;
    case VK_COMPARE_OP_EQUAL: return a == b;
    case VK_COMPARE_OP_LESS_OR_EQUAL: return a <= b;
    case VK_COMPARE_OP_GREATER: return a > b;
    case VK_COMPARE_OP_NOT_EQUAL: return a != b;
    case VK_COMPARE_OP_GREATER_OR_EQUAL: return a >= b;
    default: return true;
    }
}
void stencil(VkStencilOp op, const VkStencilOpState& side, std::uint8_t& at) {
    int v = at;
    switch (op) {
    case VK_STENCIL_OP_KEEP: return;
    case VK_STENCIL_OP_ZERO: v = 0; break;
    case VK_STENCIL_OP_REPLACE: v = static_cast<int>(side.reference & 0xff); break;
    case VK_STENCIL_OP_INCREMENT_AND_CLAMP: v = v < 255 ? v + 1 : 255; break;
    case VK_STENCIL_OP_DECREMENT_AND_CLAMP: v = v > 0 ? v - 1 : 0; break;
    case VK_STENCIL_OP_INVERT: v = ~v & 0xff; break;
    case VK_STENCIL_OP_INCREMENT_AND_WRAP: v = (v + 1) & 0xff; break;
    default: v = (v - 1) & 0xff; break;
    }
    at = static_cast<std::uint8_t>((at & ~side.writeMask) | (static_cast<unsigned>(v) & side.writeMask));
}
std::uint32_t mix(std::uint32_t a, std::uint32_t b) {  // what blending does here: it keeps something of both, and their order
    std::uint64_t h = (std::uint64_t{a} << 32 | b) * 0x9e3779b97f4a7c15ull;
    h ^= h >> 29;
    return static_cast<std::uint32_t>(h * 0xbf58476d1ce4e5b9ull >> 32);
}

// The Vulkan order of things for one fragment. Returns whether it passed.
bool draw_fragment(const Draw& d, bool front, const Fragment& f, Pixel& p) {
    const Tests& t = d.tests;
    if (!f.there || (t.cull & (front ? VK_CULL_MODE_FRONT_BIT : VK_CULL_MODE_BACK_BIT))) return false;
    if (f.dropped) return false;
    if (t.depth_bounds && (p.depth < d.least || p.depth > d.most)) return false;
    const VkStencilOpState& side = front ? t.front : t.back;
    if (t.stencil_test && !compare(side.compareOp, static_cast<int>(side.reference & side.compareMask), static_cast<int>(p.stencil & side.compareMask))) {
        stencil(side.failOp, side, p.stencil);
        return false;
    }
    const bool passes = !t.depth_test || compare(t.depth_compare, f.depth, p.depth);
    if (t.stencil_test) stencil(passes ? side.passOp : side.depthFailOp, side, p.stencil);
    if (!passes) return false;
    if (t.depth_test && t.depth_write) p.depth = f.depth;
    for (int k = 0; k < kTargets; ++k) {
        for (int c = 0; c < 4; ++c) {
            if (!(d.targets[k].colorWriteMask >> c & 1)) continue;
            const std::uint32_t mine = f.colour * 32 + static_cast<std::uint32_t>(4 * k + c);
            p.colour[k][c] = d.targets[k].blendEnable ? mix(p.colour[k][c], mine) : mine;
        }
    }
    if (d.query) ++p.counted;
    return true;
}

// The pass, behind the depth of the walls of its first `ahead` draws. How many fragments passed.
std::uint64_t draw_pass(const std::vector<Draw>& pass, std::size_t ahead, Picture& at) {
    for (std::size_t k = 0; k < ahead; ++k) {
        for (const Triangle& t : pass[k].triangles) {
            if (!t.wall || (pass[k].tests.cull & (t.front ? VK_CULL_MODE_FRONT_BIT : VK_CULL_MODE_BACK_BIT))) continue;
            for (int i = 0; i < kPixels; ++i) {
                if (t.at[i].there && t.at[i].depth <= at[i].depth) at[i].depth = t.at[i].depth;
            }
        }
    }
    std::uint64_t passed = 0;
    for (const Draw& d : pass) {
        if (d.kind == Draw::kSomethingElse) {  // it reads what is there, and leaves its own
            for (Pixel& p : at) {
                p.colour[0][0] = mix(p.colour[0][0], static_cast<std::uint32_t>(p.depth) << 8 | p.stencil);
                p.depth = p.depth / 2 + 3;
            }
            continue;
        }
        for (const Triangle& t : d.triangles) {
            for (int i = 0; i < kPixels; ++i) passed += draw_fragment(d, t.front, t.at[i], at[i]);
        }
    }
    return passed;
}

using Random = std::mt19937;
bool one_in(Random& r, unsigned n) { return r() % n == 0; }

// A draw as the game's main pass has them - the same targets written whole, the nearest wins, the stencil marked - but for
// what `odd` makes unlike it, one in so many times each.
Draw make_draw(Random& r, unsigned odd, int targets, bool marks) {
    Draw d;
    if (one_in(r, odd * 4)) {
        d.kind = Draw::kSomethingElse;
        return d;
    }
    Tests& t = d.tests;
    t.depth_test = !one_in(r, odd * 2);
    t.depth_write = !one_in(r, odd);
    t.depth_compare = one_in(r, odd) ? static_cast<VkCompareOp>(r() % 8) : one_in(r, 4) ? VK_COMPARE_OP_LESS : VK_COMPARE_OP_LESS_OR_EQUAL;
    t.depth_bounds = one_in(r, odd * 4);
    d.least = static_cast<int>(r() % 4);
    d.most = d.least + static_cast<int>(r() % 5);
    t.stencil_test = marks != one_in(r, odd * 2);
    t.cull = one_in(r, 3) ? VK_CULL_MODE_NONE : one_in(r, 12) ? VK_CULL_MODE_FRONT_BIT : VK_CULL_MODE_BACK_BIT;
    for (VkStencilOpState* s : {&t.front, &t.back}) {
        s->compareOp = one_in(r, odd * 2) ? static_cast<VkCompareOp>(r() % 8) : VK_COMPARE_OP_ALWAYS;
        s->failOp = static_cast<VkStencilOp>(r() % 8);
        s->passOp = one_in(r, odd) ? static_cast<VkStencilOp>(r() % 8) : VK_STENCIL_OP_REPLACE;
        s->depthFailOp = one_in(r, odd * 2) ? static_cast<VkStencilOp>(r() % 8) : VK_STENCIL_OP_KEEP;
        s->compareMask = 0xff;
        s->writeMask = one_in(r, odd) ? r() % 256 : 0xff;
        s->reference = r() % 256;
    }
    for (int k = 0; k < targets; ++k) {
        d.targets[k].colorWriteMask = one_in(r, odd * 4) ? r() % 16 : 0xf;
        d.targets[k].blendEnable = one_in(r, odd * 6);
    }
    d.query = one_in(r, odd * 6);
    const bool drops = one_in(r, 5);
    const bool may = wall_tests(t) && !drops;
    static std::uint32_t colour = 0;
    d.triangles.resize(1 + r() % 4);
    for (Triangle& tri : d.triangles) {
        tri.front = !one_in(r, 3);
        tri.wall = may && one_in(r, 2);
        for (Fragment& f : tri.at) {
            f.there = !one_in(r, 3);
            f.dropped = drops && one_in(r, 2);
            f.depth = static_cast<int>(r() % 7);
            f.colour = ++colour;
        }
    }
    return d;
}

struct Totals {
    std::uint64_t passes = 0, draws = 0, first = 0, behind = 0;  // draws; passes with a wall that went first; fragments it kept from passing
    std::uint64_t ended[kWhys] = {}, needed[kWhys] = {};         // by why they ended; where the walls after it would have shown
};

void model(unsigned seed, std::uint64_t passes, Totals& sum) {
    Random r(seed);
    for (std::uint64_t n = 0; n < passes; ++n) {
        const unsigned odd = one_in(r, 4) ? 6 : one_in(r, 3) ? 60 : 20;
        const int targets = 1 + static_cast<int>(r() % kTargets);
        const bool marks = one_in(r, 2);
        std::vector<Draw> pass(1 + r() % 12);
        for (Draw& d : pass) d = make_draw(r, odd, targets, marks);

        Picture before;
        for (Pixel& p : before) {
            p.depth = one_in(r, 4) ? static_cast<int>(r() % 8) : 7;  // (cleared, or what was there)
            p.stencil = static_cast<std::uint8_t>(r());
            for (auto& t : p.colour) {
                for (std::uint32_t& c : t) c = r() | 0x80000000u;
            }
        }

        // The rule, draw by draw. (Its walls are those of the draws before the one it ends at.)
        Pass rule;
        std::size_t ahead = 0;
        for (const Draw& d : pass) {
            if (d.kind == Draw::kSomethingElse) {
                rule.other();
            } else {
                Effect e = effect_of(d.tests, colour_marks(d.targets, kTargets));
                if (d.query) e.plain = false;
                const bool open = rule.why == kOpen;
                const bool takes = rule.draw(e);
                CHECK(takes == (rule.why == kOpen) && (open || !takes), "a draw is taken while the pass is open, and never after");
                if (takes) ++ahead;
            }
            if (rule.why != kOpen) break;
        }

        Picture as_drawn = before, first = before;
        const std::uint64_t passed = draw_pass(pass, 0, as_drawn);
        const std::uint64_t passed_first = draw_pass(pass, ahead, first);
        CHECK(as_drawn == first, "seed %u, pass %llu: %zu draws, the walls of the first %zu drawn before: not the same picture", seed,
              static_cast<unsigned long long>(n), pass.size(), ahead);
        CHECK(passed_first <= passed, "seed %u, pass %llu: more passes with the walls first", seed, static_cast<unsigned long long>(n));

        ++sum.passes;
        sum.draws += pass.size();
        bool walls = false;
        for (std::size_t k = 0; k < ahead; ++k) {
            for (const Triangle& t : pass[k].triangles) walls |= t.wall;
        }
        sum.first += walls;
        sum.behind += passed - passed_first;
        ++sum.ended[rule.why];
        if (rule.why != kOpen) {  // had it gone on, with the draw it stopped at and all the rest
            Picture all = before;
            draw_pass(pass, pass.size(), all);
            sum.needed[rule.why] += !(all == as_drawn);
        }
    }
}

// The rule by hand.
Draw plain_draw(int targets = 6) {
    Draw d;
    d.tests.depth_test = d.tests.depth_write = true;
    d.tests.depth_compare = VK_COMPARE_OP_LESS_OR_EQUAL;
    for (int k = 0; k < targets; ++k) d.targets[k].colorWriteMask = 0xf;
    return d;
}
Effect effect(const Draw& d) { return effect_of(d.tests, colour_marks(d.targets, kTargets)); }

void by_hand() {
    const Draw wall = plain_draw();
    {
        const Effect e = effect(wall);
        CHECK(e.plain && e.depth && e.marks.writes == 0xffffff && e.marks.covers == 0xffffff, "a plain draw writes and covers its six targets");
        CHECK(wall_tests(wall.tests), "a plain draw's triangles may go first");
        Pass p;
        CHECK(p.draw(e) && p.draw(e) && p.why == kOpen && p.written == 0xffffff, "plain draws leave the pass open");
        p.other();
        CHECK(!p.draw(e) && p.why == kOther, "something else between them ends it");
    }
    {
        Draw glow = plain_draw(7);
        Pass p;
        CHECK(p.draw(effect(wall)) && p.draw(effect(glow)), "one that writes more than those before it covers them");
        CHECK(!p.draw(effect(wall)) && p.why == kLeft, "one that writes less than those before it may leave something of theirs");
        CHECK(!p.draw(effect(glow)), "and it stays ended");
    }
    {
        Draw decal = wall;
        decal.tests.depth_write = false;
        for (auto& t : decal.targets) t.blendEnable = VK_TRUE;
        const Effect e = effect(decal);
        CHECK(e.plain && !e.depth && e.marks.writes == 0xffffff && e.marks.covers == 0, "a decal blends into the six targets and covers none");
        CHECK(!wall_tests(decal.tests), "and none of it goes first");
        Pass p;
        CHECK(p.draw(effect(wall)) && p.draw(e) && p.draw(effect(wall)), "decals between walls end nothing: what goes over them covers them");
        decal.tests.depth_write = true;
        Pass q;
        CHECK(!q.draw(effect(decal)) && q.why == kLeft, "a blended draw that writes its depth ends it by itself");
    }
    {
        Draw d = wall;
        d.tests.depth_compare = VK_COMPARE_OP_LESS;
        CHECK(effect(d).plain && effect(d).depth && !wall_tests(d.tests), "LESS: the draw is plain, but would fail against its own depth");
        for (const VkCompareOp op : {VK_COMPARE_OP_NEVER, VK_COMPARE_OP_EQUAL, VK_COMPARE_OP_GREATER, VK_COMPARE_OP_NOT_EQUAL,
                                     VK_COMPARE_OP_GREATER_OR_EQUAL, VK_COMPARE_OP_ALWAYS}) {
            d.tests.depth_compare = op;
            CHECK(!effect(d).plain && !wall_tests(d.tests), "depth test %d is not plain", op);
        }
        d.tests.depth_write = false;
        CHECK(effect(d).plain && !effect(d).depth, "ALWAYS without a write is");
        d.tests.depth_compare = VK_COMPARE_OP_GREATER;
        d.tests.depth_test = false;
        d.tests.depth_write = true;
        CHECK(effect(d).plain && !effect(d).depth && !wall_tests(d.tests), "without the test nothing is asked, and nothing written");
        d = wall;
        d.tests.depth_bounds = true;
        CHECK(!effect(d).plain && !wall_tests(d.tests), "the depth bounds ask what is there");
    }
    {
        Draw d = wall;
        d.tests.stencil_test = true;
        d.tests.cull = VK_CULL_MODE_BACK_BIT;
        for (VkStencilOpState* s : {&d.tests.front, &d.tests.back}) {
            *s = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xff, 0xff, 1};
        }
        Effect e = effect(d);
        CHECK(e.plain && e.marks.writes == (0xffull << 32 | 0xffffff) && e.marks.covers == e.marks.writes, "a stencil mark is written whole");
        d.tests.back.passOp = VK_STENCIL_OP_INVERT;
        d.tests.back.compareOp = VK_COMPARE_OP_EQUAL;
        d.tests.back.depthFailOp = VK_STENCIL_OP_ZERO;
        e = effect(d);
        CHECK(e.plain && e.marks.covers == e.marks.writes, "the side that is not drawn does nothing");
        d.tests.cull = VK_CULL_MODE_NONE;
        e = effect(d);
        CHECK(!e.plain && e.marks.writes >> 32 == 0xff && e.marks.covers >> 32 == 0, "drawn, it does");
        d.tests.back = d.tests.front;
        d.tests.back.writeMask = 0xf0;
        e = effect(d);
        CHECK(e.plain && e.marks.writes >> 32 == 0xff && e.marks.covers >> 32 == 0xf0, "the sides cover what both of them do");
        d.tests.stencil_test = false;
        CHECK(effect(d).marks.writes >> 32 == 0, "without the test there is no mark");
    }
}

void modes() {
    constexpr std::int64_t kIntel = 0x8086, kNotKnown = -1;
    for (const char* unset : {static_cast<const char*>(nullptr), ""}) {
        CHECK(mode_for(unset, true, false, kAmd) == kOn, "unset, AMD's integrated GPUs have it on");
        CHECK(mode_for(unset, true, false, kNvidia) == kOff && mode_for(unset, true, false, kIntel) == kOff, "and no other integrated one");
        CHECK(mode_for(unset, false, true, kAmd) == kByLimit && mode_for(unset, false, true, kNvidia) == kByLimit, "AMD's and NVIDIA's cards while they are the limit");
        CHECK(mode_for(unset, false, true, kIntel) == kOff && mode_for(unset, false, true, kNotKnown) == kOff, "and no other card");
        CHECK(mode_for(unset, false, false, kAmd) == kOff && mode_for(unset, false, false, kNvidia) == kOff, "nor what is neither");
    }
    for (const bool integrated : {false, true}) {
        for (const std::int64_t vendor : {kAmd, kNvidia, kIntel, kNotKnown}) {
            const bool card = !integrated;
            CHECK(mode_for("0", integrated, card, vendor) == kOff && mode_for("1", integrated, card, vendor) == kOn, "0 and 1 say it for any");
            CHECK(mode_for("compare", integrated, card, vendor) == kCompare && mode_for("2", integrated, card, vendor) == kCompare, "and so does compare");
            CHECK(mode_for("no", integrated, card, vendor) == kOff, "anything else is off");
        }
    }
}

}  // namespace

int main() {
    by_hand();
    modes();
    Totals sum;
    for (unsigned seed = 1; seed <= 8; ++seed) model(seed, 60000, sum);
    const auto ull = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
    std::printf("%llu passes of %llu draws: walls first in %llu, %llu fragments behind them left out; ended by a test in %llu (%llu times the "
                "walls after it would have shown), by what a draw leaves in %llu (%llu), by something else in %llu (%llu), not at all in %llu\n",
                ull(sum.passes), ull(sum.draws), ull(sum.first), ull(sum.behind), ull(sum.ended[kTests]), ull(sum.needed[kTests]),
                ull(sum.ended[kLeft]), ull(sum.needed[kLeft]), ull(sum.ended[kOther]), ull(sum.needed[kOther]), ull(sum.ended[kOpen]));
    CHECK(sum.first > sum.passes / 4 && sum.behind > sum.passes, "walls go first often enough to show a mistake");
    for (const Why w : {kTests, kLeft, kOther}) CHECK(sum.needed[w] > 1000, "ending it for reason %d is needed", w);
    if (g_bad) {
        std::printf("%d checks failed\n", g_bad);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
