// The glow drawn only where something glows (host/glow_regions.h), without the
// game or a GPU: the regions a tile's light comes to, the constants the rules
// hold for, how a chain of passes is followed - and the claim itself: frames of
// the glow's passes, drawn by the regions the sort picks wherever the chain lets
// them, leave every image as the same passes drawn whole do, whatever is drawn
// in between, on a ground of alpha 0 as on one of alpha 1. Then the same with
// sorts that look less far, with a chain that is not told of other draws, with
// one that takes an alpha of 0 for 1, and with the picture's alpha left as it
// was, which must be caught.
#include "glow_regions_reference.h"

#include <cstdio>
#include <limits>
#include <map>

using namespace glow_regions;
using namespace glow_regions_test;

namespace {
int g_failures = 0;
#define CHECK(x)                                                       \
    do {                                                               \
        if (!(x)) {                                                    \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            ++g_failures;                                              \
        }                                                              \
    } while (0)

void modes() {
    CHECK(kDefault == kRegions);
    CHECK(mode_of(nullptr) == kDefault);
    CHECK(mode_of("") == kDefault);
    CHECK(mode_of("0") == kWhole);
    CHECK(mode_of("1") == kRegions);
    CHECK(mode_of("compare") == kCompare);
    CHECK(mode_of("2") == kCompare);
}

constexpr int kSizes[][2] = {{1280, 800}, {1366, 768}, {1920, 1080}, {2560, 1600}, {3440, 1440}, {5120, 2160}, {960, 600}, {853, 480},
                             {1131, 637}, {8, 8}, {9, 7}, {1, 1}, {7, 129}, {16384, 3}};

// Every pixel is in one region, and a tile's light comes to every region with a
// pixel in reach of one of its texels - in an image of the first one's size, and
// of its half and its quarter, each with the half pixel of its own the reach is
// given (Chain::of_region) - and to few others.
void tiles() {
    std::mt19937 r(5);
    for (const auto& s : kSizes) {
        const auto w = static_cast<std::uint32_t>(s[0]), h = static_cast<std::uint32_t>(s[1]);
        CHECK(edge(0, w) == 0 && edge(kSide, w) == w);
        for (std::uint32_t k = 0; k < kSide; ++k) CHECK(edge(k, w) <= edge(k + 1, w));
        for (int n = 0; n < 40; ++n) {
            const float reach = static_cast<float>(r() % 200) / 4.0f;
            for (const std::uint32_t part : {1u, 2u, 4u}) {
                const std::uint32_t tw = std::max(1u, w / part), th = std::max(1u, h / part);
                const Reach region{reach + 0.5f * static_cast<float>(w) / static_cast<float>(tw), reach + 0.5f * static_cast<float>(h) / static_cast<float>(th)};
                const Sort sort = sort_of(w, h, region, n % 2);
                CHECK(sort.ground == (n % 2 ? 1.0f : 0.0f));
                const std::uint32_t tx = r() % groups(w), ty = r() % groups(h);
                const std::uint64_t mask = regions_of_tile(sort, tx, ty);
                // By columns and rows: the mask is one's columns times the other's rows.
                std::uint32_t columns = 0, rows = 0;
                const auto hit = [reach](std::uint32_t tile, std::uint32_t size, std::uint32_t pixels) {
                    std::uint32_t bits = 0;
                    std::uint32_t at = 0;
                    for (std::uint32_t p = 0; p < pixels; ++p) {
                        while (at + 1 < kSide && p >= edge(at + 1, pixels)) ++at;
                        const double centre = (p + 0.5) / pixels * size;
                        const double lo = tile * kTile + 0.5, hi = std::min(tile * kTile + kTile, size) - 0.5;
                        if (centre >= lo - static_cast<double>(reach) && centre <= hi + static_cast<double>(reach)) bits |= 1u << at;
                    }
                    return bits;
                };
                columns = hit(tx, w, tw);
                rows = hit(ty, h, th);
                std::uint64_t least = 0;
                for (std::uint32_t y = 0; y < kSide; ++y) {
                    if (rows >> y & 1) least |= std::uint64_t{columns} << (kSide * y);
                }
                CHECK((least & ~mask) == 0);
                if (w >= 640 && h >= 480 && w <= 8192) CHECK(__builtin_popcountll(mask) <= 9 + 4 * __builtin_popcountll(least));
            }
        }
    }
    const Sort all = sort_of(1920, 1080, {5000.0f, 5000.0f}, 0);
    CHECK(regions_of_tile(all, 0, 0) == ~std::uint64_t{0});
    CHECK(regions_of_tile(all, 119, 67) == ~std::uint64_t{0});
    CHECK(regions_of_tile(sort_of(1920, 1080, {0, 0}, 1), 0, 0) == 1);
}

void numbers() {
    const Constants c = constants(0, 15.0f, 640, 400);
    Taps t = taps_of(c.taps.data(), c.filter.data());
    CHECK(t.known);
    CHECK(std::fabs(t.x - 15.0f / 640) < 1e-6f && t.y == 0.0f);
    CHECK(std::fabs(t.weight - 1.0f) < 1e-5f);
    CHECK(alpha_stays(t, 3.0f, 1));
    CHECK(alpha_stays(t, 1.0f, 1));
    CHECK(!alpha_stays(t, 0.99f, 1));
    CHECK(!alpha_stays(t, -3.0f, 1));
    for (const float any : {3.0f, 1.0f, 0.99f, 0.0f, -3.0f}) CHECK(alpha_stays(t, any, 0));
    for (const int ground : {0, 1}) {
        CHECK(!alpha_stays(t, std::numeric_limits<float>::infinity(), ground));
        CHECK(!alpha_stays(t, std::numeric_limits<float>::quiet_NaN(), ground));
    }
    CHECK(adds_nothing(5.0f) && adds_nothing(0.0f) && adds_nothing(-1.0f));
    CHECK(!adds_nothing(std::numeric_limits<float>::infinity()) && !adds_nothing(std::numeric_limits<float>::quiet_NaN()));
    const auto with = [](std::uint32_t at, float v, bool filter) {
        Constants d = constants(1, 15.0f, 640, 400);
        std::memcpy(filter ? &d.filter[at] : &d.taps[at], &v, 4);
        return taps_of(d.taps.data(), d.filter.data()).known;
    };
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    CHECK(with(0, 0.0f, false));
    for (const float bad : {nan, inf, -inf, 1e9f}) {
        CHECK(!with(0, bad, false) && !with(1, bad, false) && !with(50, bad, false));
        CHECK(!with(4, bad, true) && !with(5, bad, true));
    }
    CHECK(!with(2, -0.25f, false));
    CHECK(with(3, nan, false));  // nothing reads the fourth
    CHECK(with(0, nan, true));   // nor the filter's first vector
}

// ---- the chain, drawn on the CPU -------------------------------------------
// Where along an axis the pixels of a target read an image: for each pixel the
// first of the two texels and the second's weight, its fraction in 256ths, as
// the hardware takes it (all of the first, of the texel itself, unfiltered).
struct Reads {
    std::vector<int> first, second;
    std::vector<float> weight;
};
Reads reads_of(int pixels, int texels, float offset, bool linear) {
    Reads r;
    for (int p = 0; p < pixels; ++p) {
        const float at = ((static_cast<float>(p) + 0.5f) / static_cast<float>(pixels) + offset) * static_cast<float>(texels) - (linear ? 0.5f : 0.0f);
        const float fixed = linear ? std::floor(at * 256.0f + 0.5f) : std::floor(at) * 256.0f;
        const float whole = std::floor(fixed / 256.0f);
        r.first.push_back(std::clamp(static_cast<int>(whole), 0, texels - 1));
        r.second.push_back(std::clamp(static_cast<int>(whole) + 1, 0, texels - 1));
        r.weight.push_back((fixed - 256.0f * whole) / 256.0f);
    }
    return r;
}
std::uint8_t stored(float v) { return static_cast<std::uint8_t>(std::floor(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f)); }
float number(std::uint32_t word) {
    float f;
    std::memcpy(&f, &word, 4);
    return f;
}

struct Draw {
    Pass::Kind kind = Pass::kCopy;
    int from = 0, to = 0;
    bool linear = true;
    Constants c;
    float scale = 3.0f;  // the glow's: the blur's of alpha, the addition's of colour
};
// `d` drawn whole into `out`.
void draw(const Draw& d, const Image& in, Image& out) {
    std::vector<std::array<float, 4>> sum(out.t.size(), std::array<float, 4>{});
    const std::uint32_t taps = d.kind == Pass::kCopy ? 1 : kTaps;
    for (std::uint32_t k = 0; k < taps; ++k) {
        const bool copy = d.kind == Pass::kCopy;
        const Reads x = reads_of(out.w, in.w, copy ? 0.0f : number(d.c.taps[4 * k]) * number(d.c.filter[4]), d.linear);
        const Reads y = reads_of(out.h, in.h, copy ? 0.0f : number(d.c.taps[4 * k + 1]) * number(d.c.filter[5]), d.linear);
        const float weight = (copy ? 1.0f : number(d.c.taps[4 * k + 2])) / 255.0f;
        std::size_t n = 0;
        for (std::size_t v = 0; v < y.first.size(); ++v) {
            for (std::size_t u = 0; u < x.first.size(); ++u, ++n) {
                const Texel &t00 = in.at(x.first[u], y.first[v]), &t10 = in.at(x.second[u], y.first[v]);
                const Texel &t01 = in.at(x.first[u], y.second[v]), &t11 = in.at(x.second[u], y.second[v]);
                const float wx = x.weight[u], wy = y.weight[v];
                for (std::size_t c = 0; c < 4; ++c) {
                    const float top = static_cast<float>(t00[c]) * (1 - wx) + static_cast<float>(t10[c]) * wx;
                    const float low = static_cast<float>(t01[c]) * (1 - wx) + static_cast<float>(t11[c]) * wx;
                    sum[n][c] += weight * (top * (1 - wy) + low * wy);
                }
            }
        }
    }
    for (std::size_t n = 0; n < sum.size(); ++n) {
        Texel& t = out.t[n];
        if (d.kind == Pass::kCopy) {
            for (std::size_t c = 0; c < 4; ++c) t[c] = stored(sum[n][c]);
            continue;
        }
        const bool add = d.kind == Pass::kAdd;
        const float alpha = add ? 1.0f : std::clamp(d.scale * sum[n][3], 0.0f, 1.0f);
        for (std::size_t c = 0; c < 3; ++c) {
            const float source = std::clamp(add ? d.scale * sum[n][c] : sum[n][c], 0.0f, 1.0f), held = static_cast<float>(t[c]) / 255.0f;
            t[c] = stored(alpha * source + (add ? held : (1.0f - alpha) * held));
        }
        t[3] = stored(alpha);
    }
}
// Whether `after` is `before` everywhere outside the regions of `mask`: whether the pass between them, drawn in those
// regions alone, leaves what it leaves drawn whole (within them it is the same draw).
bool same_outside(const Image& before, const Image& after, std::uint64_t mask) {
    std::vector<std::uint32_t> column, row;
    for (int x = 0; x < before.w; ++x) column.push_back(region_of(x, 0, before.w, before.h));
    for (int y = 0; y < before.h; ++y) row.push_back(region_of(0, y, before.w, before.h));
    std::size_t n = 0;
    for (const std::uint32_t r : row) {
        for (const std::uint32_t c : column) {
            if (!(mask >> (r + c) & 1) && before.t[n] != after.t[n]) return false;
            ++n;
        }
    }
    return true;
}

struct Counts {
    std::uint64_t passes = 0, by_regions = 0, regions = 0, differing = 0, frames_all = 0, alphas = 0;
    std::uint64_t on[2]{}, on_regions[2]{};  // by regions, on a ground of alpha 0 and of 1
    std::uint64_t sorts = 0, known = 0;      // the sorts, and those told the ground's alpha as it is
    std::map<int, std::uint64_t> whole;
};
struct Trouble {
    float reach = 1.0f;    // the sort's reach times this
    bool unseen = false;   // draws in between are not told of
    bool unalpha = false;  // the regions left out do not get their alpha
    bool one = false;      // the chain takes the ground's alpha for 1
    std::uint32_t skipped = 60;  // one in so many of the copies between the two images is not drawn (no trouble: it is seen)
};

// Frames of the glow over images of their own: what each pass drawn by regions leaves, against the pass drawn whole.
void frames(std::uint32_t seed, const Trouble& trouble, Counts& counts) {
    std::mt19937 r(seed);
    const auto chance = [&r](std::uint32_t one_in) { return r() % one_in == 0; };
    const auto next_seed = [&r] { return static_cast<std::uint32_t>(r()); };
    const int w = 48 + static_cast<int>(r() % 150), h = 40 + static_cast<int>(r() % 90);
    const int part = 1 + static_cast<int>(r() % 3);
    const int hw = std::max(1, w / part), hh = std::max(1, h / part);
    constexpr int kFirst = 0, kHalf = 1, kOther = 2, kPicture = 3;
    const int size[4][2] = {{w, h}, {hw, hh}, {hw, hh}, {w, h}};
    int ground = static_cast<int>(r() % 2);  // the alpha where nothing shines: what the scene's glow gives the first image
    std::vector<Image> images;
    for (int k = 0; k < 4; ++k) {
        images.push_back(shining(size[k][0], size[k][1], 40, next_seed(), ground));
        for (Texel& t : images.back().t) t[3] = static_cast<std::uint8_t>(r());
    }
    Chain chain;
    float spread = 1.0f + static_cast<float>(r() % 30) / 10.0f, scale = chance(6) ? 0.8f : chance(3) ? 1.0f : 3.0f;
    std::uint64_t mask = 0;
    for (int frame = 0; frame < 8; ++frame) {
        if (chance(4)) spread *= 0.9f + static_cast<float>(r() % 40) / 100.0f;  // the area's glow growing or shrinking
        if (chance(8)) ground = 1 - ground;
        std::uint32_t by_regions = 0;
        bool intact = true;
        const auto step = [&](Pass::Kind kind, int from, int to, int n) {
            if (chance(60)) {  // now and then something else is drawn into one of the images ...
                const auto at = static_cast<std::size_t>(r() % 4);
                images[at] = shining(size[at][0], size[at][1], 3, next_seed(), static_cast<int>(r() % 2));
                images[at].t[0][3] = 77;
                intact = trouble.unseen;
            }
            if (kind == Pass::kCopy && from != kFirst && chance(trouble.skipped)) return;  // ... or a copy is not
            Draw d;
            d.kind = kind;
            d.from = from;
            d.to = to;
            d.linear = kind != Pass::kCopy || from == kFirst;
            d.scale = kind == Pass::kAdd ? 5.0f : scale;
            Pass p;
            p.kind = kind;
            p.from = 100 + static_cast<std::uint64_t>(from);
            p.to = 100 + static_cast<std::uint64_t>(to);
            p.from_w = static_cast<std::uint32_t>(size[from][0]);
            p.from_h = static_cast<std::uint32_t>(size[from][1]);
            p.to_w = static_cast<std::uint32_t>(size[to][0]);
            p.to_h = static_cast<std::uint32_t>(size[to][1]);
            p.plain = true;
            if (n >= 0) {
                d.c = constants(n, spread, size[from][0], size[from][1]);
                const Taps t = taps_of(d.c.taps.data(), d.c.filter.data());
                p.x = t.x;
                p.y = t.y;
                for (const int g : {0, 1}) p.keeps[g] = kind == Pass::kAdd || alpha_stays(t, d.scale, g);
                p.plain = t.known && (p.keeps[0] || p.keeps[1]);
            }
            const Chain::Answer a = chain.next(p, intact);
            intact = true;
            const auto source = static_cast<std::size_t>(from), target = static_cast<std::size_t>(to);
            if (a.sort) {
                CHECK(a.ground >= ground || trouble.unseen);  // (1 when the scene's glow was not seen going into the image)
                ++counts.sorts;
                counts.known += a.ground == ground;
                mask = regions(images[source], {a.reach.x * trouble.reach, a.reach.y * trouble.reach}, trouble.one ? ground : a.ground);
            }
            Image before = images[target];
            if (a.alpha && !trouble.unalpha) {  // (the second draw: of an addition by regions, in those it leaves out)
                for (Texel& t : before.t) t[3] = 255;
            }
            draw(d, images[source], images[target]);
            if (n < 0) return;
            ++counts.passes;
            if (a.why != kByRegions) {
                ++counts.whole[a.why];
                return;
            }
            ++by_regions;
            ++counts.by_regions;
            counts.alphas += a.alpha;
            counts.regions += static_cast<std::uint64_t>(__builtin_popcountll(mask));
            ++counts.on[ground];
            counts.on_regions[ground] += static_cast<std::uint64_t>(__builtin_popcountll(mask));
            if (!same_outside(before, images[target], mask)) ++counts.differing;
        };
        // The picture, by the game's anti-aliasing or by something else, and what shines in the scene, taken into the first image.
        const auto other = [&](Pass::Kind kind, int to, int lights) {
            Pass p;
            p.kind = kind;
            p.from = 900;
            p.to = 100 + static_cast<std::uint64_t>(to);
            p.from_w = p.to_w = static_cast<std::uint32_t>(w);
            p.from_h = p.to_h = static_cast<std::uint32_t>(h);
            p.plain = true;
            p.eight = false;
            p.with_alpha = !ground && !trouble.one;
            chain.next(p, intact);
            intact = true;
            images[static_cast<std::size_t>(to)] = shining(w, h, lights, next_seed(), kind == Pass::kCopy ? ground : 1);
        };
        if (chance(4)) {  // by something that leaves an alpha of its own
            images[kPicture] = shining(w, h, 60, next_seed(), 1);
            for (Texel& t : images[kPicture].t) t[3] = static_cast<std::uint8_t>(200 + r() % 56);
            intact = trouble.unseen;
        } else {
            other(Pass::kOpaque, kPicture, 60);
        }
        other(Pass::kCopy, kFirst, static_cast<int>(r() % 4));
        step(Pass::kCopy, kFirst, kHalf, -1);
        step(Pass::kBlur, kFirst, kHalf, 0);
        step(Pass::kCopy, kHalf, kOther, -1);
        step(Pass::kBlur, kHalf, kOther, 1);
        step(Pass::kCopy, kOther, kHalf, -1);
        step(Pass::kBlur, kOther, kHalf, 2);
        step(Pass::kCopy, kHalf, kOther, -1);
        step(Pass::kBlur, kHalf, kOther, 3);
        step(Pass::kAdd, kOther, kPicture, 4);
        if (by_regions == 5) ++counts.frames_all;
    }
}
}  // namespace

int main() {
    modes();
    tiles();
    numbers();
    Counts good;
    for (std::uint32_t seed = 1; seed <= 80; ++seed) frames(seed, {}, good);
    std::printf("%llu passes, %llu by regions (%.1f of 64 drawn), %llu frames all by regions, %llu additions with the others' alpha, %llu passes differing; whole:",
                static_cast<unsigned long long>(good.passes), static_cast<unsigned long long>(good.by_regions),
                static_cast<double>(good.regions) / static_cast<double>(good.by_regions), static_cast<unsigned long long>(good.frames_all),
                static_cast<unsigned long long>(good.alphas), static_cast<unsigned long long>(good.differing));
    for (const auto& [why, n] : good.whole) std::printf(" %d: %llu", why, static_cast<unsigned long long>(n));
    std::printf("\n");
    CHECK(good.differing == 0);
    CHECK(good.by_regions * 2 > good.passes);
    CHECK(good.frames_all > 100);
    CHECK(good.alphas > 20);
    for (const int ground : {0, 1}) {
        std::printf("a ground of alpha %d: %llu passes by regions (%.1f of 64 drawn)\n", ground, static_cast<unsigned long long>(good.on[ground]),
                    static_cast<double>(good.on_regions[ground]) / static_cast<double>(good.on[ground]));
        CHECK(good.on[ground] * 3 > good.by_regions);
        CHECK(good.on_regions[ground] < good.on[ground] * 48);
    }
    CHECK(good.known < good.sorts && good.known * 20 > good.sorts * 19);
    for (const int why : {kUnknown, kSource, kTarget, kFirst, kFurther}) CHECK(good.whole[why] > 0);
    // What must be caught.
    for (const float reach : {0.0f, 0.2f}) {
        Counts less;
        for (std::uint32_t seed = 1; seed <= 20; ++seed) frames(seed, {reach, false, false, false}, less);
        std::printf("a sort that looks %.1f times as far: %llu passes differing\n", static_cast<double>(reach), static_cast<unsigned long long>(less.differing));
        CHECK(less.differing > 0);
    }
    Counts unseen, unalpha, one, skipped;
    for (std::uint32_t seed = 1; seed <= 20; ++seed) {
        frames(seed, {1.0f, true, false, false}, unseen);
        frames(seed, {1.0f, false, true, false}, unalpha);
    }
    for (std::uint32_t seed = 1; seed <= 20; ++seed) {
        frames(seed, {1.0f, false, false, false, 4}, skipped);
        frames(seed, {1.0f, false, false, true, 4}, one);
    }
    std::printf("a chain not told of other draws: %llu passes differing; the alpha of the regions left out as it was: %llu; an alpha of 0 taken for 1: %llu, for what it is: %llu\n",
                static_cast<unsigned long long>(unseen.differing), static_cast<unsigned long long>(unalpha.differing), static_cast<unsigned long long>(one.differing),
                static_cast<unsigned long long>(skipped.differing));
    CHECK(unseen.differing > 0);
    CHECK(unalpha.differing > 0);
    CHECK(one.differing > 0);
    CHECK(skipped.differing == 0);
    if (g_failures) {
        std::fprintf(stderr, "%d checks failed\n", g_failures);
        return 1;
    }
    std::puts("glow_regions_test: ok");
    return 0;
}
