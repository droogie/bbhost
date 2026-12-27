#pragma once

// The glow drawn only where something glows (BBHOST_GLOW_REGIONS;
// host/glow_regions.cpp, render.cpp).
//
// The game takes what shines in the scene into an 8-bit image of the screen's
// size, black elsewhere, and spreads it: a copy at half the size, then four
// blurs of 13 texels each between two images of that size (each drawn over the
// copy of what it reads), and one more, over the whole screen, that adds the
// result to the picture. Nearly all of the image is black in most places, and
// there those passes put black over black and add nothing.
//
// Why those pixels may be left out. A black texel here is the image's ground,
// (0, 0, 0, g). The scene's glow is cleared to zeros, its alpha too, and what
// shines is drawn with an alpha: g is 0. (A patch file can put the glow in a
// format without one, which reads as 1 everywhere: there g is 1.) Where every
// texel a pass reads is the ground, its colour is a sum of zeros, 0 exactly,
// and its alpha the weights' sum times the area's scale times g: 0, or stored as
// 1 when it is 1 or more (the scale is 3 in nearly every area).
//   - A copy gives the ground.
//   - A blur, laid over its target by its alpha, puts black there with an alpha
//     of 1 and leaves the colour as it is with one of 0: where the target holds
//     the copy of the same ground, what it holds already.
//   - The addition adds 0 to the picture and sets its alpha to 1, whatever it
//     reads: nothing, when the picture's alpha is 1 all over, as the game's own
//     anti-aliasing leaves it. Behind another one (TAA, FSR, DLSS) it is not, and
//     the regions left out are given the alpha alone, by a pixel shader that
//     reads nothing.
// So a pixel is left as it was when the first image is its ground as far around
// it as the passes up to its own read, one after the other (Chain keeps that
// sum). A ground taken for the other one leaves no tile black: all is drawn.
//
// What is drawn. The screen is taken as 8x8 regions. A compute pass finds the
// ones that something shines in, or near enough to (shaders/glow_regions.comp),
// and each blur, and the addition, is drawn once for every such region: the
// game's own pixel shader over the game's own quad, cut to the region by a
// scissor (shaders/glow_regions.vert picks it by the viewport's number). A
// scissor changes no fragment that it lets through - Vulkan's rules of
// invariance name it - so a region's pixels are the whole pass's to the bit. A
// quad of the region's size is not used for that reason: its texture coordinates
// come out a rounding apart, and the images are read with a linear filter.
//
// The rules here are all that is decided apart from the renderer:
// tests/glow_regions_test.cpp checks them on images of its own, against every
// pass drawn whole; tests/glow_regions_gpu_test.cpp the two shaders.

#include <cmath>
#include <cstdint>
#include <cstring>

namespace glow_regions {

// BBHOST_GLOW_REGIONS: 1, the default, by regions; 0 every pass drawn whole, as
// the game asks for it; compare by regions, and each such pass drawn whole as
// well, over a copy of its target, with the two compared on the GPU (the exit
// report: none differs).
enum Mode : int { kWhole = 0, kRegions = 1, kCompare = 2 };
constexpr int kDefault = kRegions;
inline int mode_of(const char* value) {
    if (!value || !*value) return kDefault;
    if (std::strcmp(value, "compare") == 0 || std::strcmp(value, "2") == 0) return kCompare;
    return value[0] == '0' ? kWhole : kRegions;
}

constexpr std::uint32_t kSide = 8;          // regions along each axis
constexpr std::uint32_t kCount = kSide * kSide;
constexpr std::uint32_t kViewports = 16;    // the least a device with more than one viewport has: the regions of one draw
constexpr std::uint32_t kDraws = kCount / kViewports;
constexpr std::uint32_t kTile = 16;         // the sort looks at tiles of 16x16 texels, a workgroup each
constexpr std::uint32_t kMostSize = 16384;  // a larger image is drawn whole

// Where region `k` along an axis begins in an image `size` pixels long; it ends where the next begins.
constexpr std::uint32_t edge(std::uint32_t k, std::uint32_t size) { return k * size / kSide; }

// How far, in texels of the first image.
struct Reach {
    float x = 0.0f, y = 0.0f;
};
constexpr bool within(const Reach& a, const Reach& b) { return a.x <= b.x && a.y <= b.y; }
constexpr Reach wider(const Reach& a, const Reach& b) { return {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y}; }

// The sort's push constants (shaders/glow_regions.comp) and its workgroups.
struct Sort {
    std::uint32_t width, height;
    std::uint32_t reach_x, reach_y;  // texels
    float ground;                    // a black texel's alpha
};
inline Sort sort_of(std::uint32_t width, std::uint32_t height, const Reach& r, int ground) {
    return {width, height, static_cast<std::uint32_t>(std::ceil(r.x)), static_cast<std::uint32_t>(std::ceil(r.y)), static_cast<float>(ground)};
}
constexpr std::uint32_t groups(std::uint32_t size) { return (size + kTile - 1) / kTile; }

// What the sort does with a tile that is not all ground: the regions its light can come to, a bit each (region
// x + 8 y). The shader's arithmetic, in the same order.
constexpr std::uint64_t regions_of_tile(const Sort& s, std::uint32_t tile_x, std::uint32_t tile_y) {
    const auto span = [](std::uint32_t tile, std::uint32_t size, std::uint32_t reach, std::uint32_t& first, std::uint32_t& last) {
        const std::uint32_t from = tile * kTile, to = from + kTile < size ? from + kTile : size;
        first = from > reach ? (from - reach) * kSide / size : 0;
        const std::uint32_t end = (to + reach) * kSide / size;
        last = end < kSide - 1 ? end : kSide - 1;
    };
    std::uint32_t x0 = 0, x1 = 0, y0 = 0, y1 = 0;
    span(tile_x, s.width, s.reach_x, x0, x1);
    span(tile_y, s.height, s.reach_y, y0, y1);
    const std::uint64_t row = (2u << x1) - (1u << x0);
    std::uint64_t mask = 0;
    for (std::uint32_t y = y0; y <= y1; ++y) mask |= row << (kSide * y);
    return mask;
}

// The constants of a blur or of the addition, as the game fills them:
// cbSampleOffset, 13 times {dx, dy, weight, 0}, and cbFilterParam, whose second
// vector's x and y take dx and dy to texture coordinates.
constexpr std::uint32_t kTaps = 13;
constexpr std::uint32_t kTapWords = 4 * kTaps;
constexpr std::uint32_t kFilterWords = 6;
struct Taps {
    bool known = false;     // numbers these rules hold for
    float x = 0, y = 0;     // the furthest a pass reads from a pixel's own place, in texture coordinates
    float weight = 0;       // the weights' sum
};
inline Taps taps_of(const std::uint32_t* offsets, const std::uint32_t* filter) {
    const auto value = [](const std::uint32_t* words, std::uint32_t k) {
        float f;
        std::memcpy(&f, words + k, sizeof(f));
        return f;
    };
    Taps t;
    const float scale[2] = {std::fabs(value(filter, 4)), std::fabs(value(filter, 5))};
    if (!(scale[0] <= 1.0f && scale[1] <= 1.0f)) return t;
    double sum = 0;
    for (std::uint32_t n = 0; n < kTaps; ++n) {
        const float dx = std::fabs(value(offsets, 4 * n)), dy = std::fabs(value(offsets, 4 * n + 1)), weight = value(offsets, 4 * n + 2);
        if (!(dx <= 4096.0f && dy <= 4096.0f) || !(weight >= 0.0f && weight <= 1.0f)) return t;
        t.x = std::fmax(t.x, dx * scale[0]);
        t.y = std::fmax(t.y, dy * scale[1]);
        sum += weight;
    }
    t.weight = static_cast<float>(sum);
    t.known = t.x <= 1.0f && t.y <= 1.0f;
    return t;
}
// Whether a blur leaves a black texel's alpha, 0 or 1, what it is: the weights'
// sum times the area's scale (cbGlowParam's second) times it, cut to half
// precision and stored in 8 bits, where 254.5 / 255 and more is 1.
inline bool alpha_stays(const Taps& t, float scale, int ground) {
    return ground ? scale <= 1024.0f && t.weight * scale >= 0.9995f : std::fabs(scale) <= 1024.0f;
}
// Whether the addition's scale (cbGlowParam's first) times 0 is 0.
inline bool adds_nothing(float scale) { return std::fabs(scale) <= 1024.0f; }

// One pass of the chain, as the renderer finds its draw.
struct Pass {
    enum Kind : int {
        kOpaque,  // the picture drawn over with alpha 1: the game's anti-aliasing
        kCopy,    // PointSampleColor1: an image into another one
        kBlur,    // Sample13WeightforGlowKernel
        kAdd,     // Sample13WeightforGlow, into the picture
    };
    Kind kind = kCopy;
    std::uint64_t from = 0, to = 0;  // the images, by their addresses
    std::uint32_t from_w = 0, from_h = 0, to_w = 0, to_h = 0;
    // One draw over all of its one target from one image, with the filter and the
    // blending its kind has and with constants these rules hold for: what it
    // leaves is known.
    bool plain = false;
    // A copy: what it reads is an 8-bit image with an alpha, as a chain's first is - or else the scene's glow, in a format
    // with an alpha or without.
    bool eight = true, with_alpha = true;
    bool keeps[2] = {true, true};  // a blur: alpha_stays, for a ground's alpha of 0 and of 1
    float x = 0, y = 0;            // Taps::x, y
};

// Why a blur or the addition is drawn whole.
enum Why : int {
    kByRegions = -1,
    kUnknown,   // its state is not what these rules hold for
    kSource,    // what it reads is not a glow followed from its first image
    kTarget,    // its target does not hold the copy of it
    kFirst,     // the first chain through these images: how far it reads is only known at its end
    kFurther,   // it reads further than the last one did
    kWhys
};

// The chain as its passes come, in the order the GPU runs them: which images
// are black where the first one is black far enough around, how far that is, and
// with which alpha.
class Chain {
public:
    struct Answer {
        // A copy: sort the image it reads, before it, for `reach`, its ground's alpha `ground`.
        bool sort = false;
        Reach reach;
        int ground = 0;
        // A blur or the addition: what keeps it whole, or kByRegions.
        int why = kUnknown;
        // The addition: the picture's alpha is not known to be 1 all over. By regions, those it leaves out are to be
        // given that.
        bool alpha = false;
    };

    // The next pass. `intact`: nothing but this pass's own draw has touched any image since the last one.
    Answer next(const Pass& p, bool intact) {
        if (!intact) forget();
        Answer a;
        const Image* const from = find(p.from);
        const int light_ground = light_ == p.from ? light_ground_ : 1;
        if (light_ == p.to) light_ = 0;
        switch (p.kind) {
        case Pass::kOpaque:
            forget();
            opaque_ = p.plain ? p.to : 0;
            return a;
        case Pass::kCopy: {
            if (!p.plain || p.from == p.to || !p.from_w || !p.from_h || !p.to_w || !p.to_h) {
                forget();
                return a;
            }
            Reach r;
            if (!from && !p.eight) {  // the light of the scene, taken into what is to be a first image
                drop(p.to);
                if (opaque_ == p.to) opaque_ = 0;
                light_ = p.to;
                light_ground_ = p.with_alpha ? 0 : 1;
                return a;
            }
            if (from) {
                r = from->reach;
            } else {  // the first image of a chain, it may be
                count_ = 0;
                sorted_ = false;
                first_ = p.from;
                second_ = p.to;
                width_ = p.from_w;
                height_ = p.from_h;
                ground_ = light_ground;
                need_ = {};
                keep(p.from, r);
                if (const Seen* s = seen(p.from, p.to)) {
                    // As far as the last chain read and a little further: the game moves the glow's size between areas.
                    a.sort = sorted_ = true;
                    a.reach = list_ = {s->reach.x * 1.04f + 2.0f, s->reach.y * 1.04f + 2.0f};
                    a.ground = ground_;
                }
            }
            r = behind(p, r);
            need(p, r);
            keep(p.to, r);
            if (opaque_ == p.to) opaque_ = 0;
            return a;
        }
        case Pass::kBlur: {
            if (!p.plain) {
                forget();
                a.why = kUnknown;
                return a;
            }
            if (!from) {
                drop(p.to);
                a.why = kSource;
                return a;
            }
            if (!p.keeps[ground_]) {
                forget();
                return a;
            }
            const Image* const held = find(p.to);
            const Reach r = behind(p, from->reach);
            if (held) need(p, held->reach);
            need(p, r);
            a.why = !held ? kTarget : reaches(p, r, held->reach);
            // With an alpha of 1 it leaves its own black, with one of 0 the colour that was there: black where that was.
            if (ground_) {
                keep(p.to, r);
            } else if (held) {
                keep(p.to, wider(r, held->reach));
            }
            if (opaque_ == p.to) opaque_ = 0;
            return a;
        }
        case Pass::kAdd: {
            if (!p.plain) {
                forget();
                a.why = kUnknown;
                return a;
            }
            if (!from) {
                a.why = kSource;
            } else {
                const Reach r = behind(p, from->reach);
                need(p, r);
                a.why = reaches(p, r, r);
                a.alpha = opaque_ != p.to;
                remember();
            }
            // Its own alpha is 1, whole or not.
            forget();
            opaque_ = p.to;
            return a;
        }
        }
        return a;
    }
    // The sort `next` asked for could not be made: this chain is drawn whole.
    void unsorted() { sorted_ = false; }

private:
    struct Image {
        std::uint64_t at = 0;
        Reach reach;  // a texel of it is black where the first image is black this far around the texel's place
    };
    struct Seen {
        std::uint64_t first = 0, second = 0;
        std::uint32_t width = 0, height = 0;
        Reach reach;
        std::uint64_t used = 0;
    };

    Image* find(std::uint64_t at) {
        for (std::uint32_t k = 0; k < count_; ++k) {
            if (images_[k].at == at) return images_ + k;
        }
        return nullptr;
    }
    void keep(std::uint64_t at, const Reach& r) {
        if (Image* i = find(at)) {
            i->reach = r;
        } else if (count_ < kImages) {
            images_[count_++] = {at, r};
        }
    }
    void drop(std::uint64_t at) {
        if (Image* i = find(at)) *i = images_[--count_];
    }
    void forget() {
        count_ = 0;
        opaque_ = 0;
        light_ = 0;
        sorted_ = false;
    }

    // A texel of the target of `p` is black where the first image is black this far around it, when a texel of its source
    // is where that is black `from` around: as far as the pass's reads lie from the pixel's place, one texel of the
    // source more for the linear filter, and a sixteenth for the rounding of its fractions.
    Reach behind(const Pass& p, const Reach& from) const {
        const float w = static_cast<float>(width_), h = static_cast<float>(height_);
        return {from.x + p.x * w + w / static_cast<float>(p.from_w) + 0.0625f, from.y + p.y * h + h / static_cast<float>(p.from_h) + 0.0625f};
    }
    // The same for a whole region of the target, whose edges fall between its pixels: half a pixel of it more.
    Reach of_region(const Pass& p, const Reach& r) const {
        return {r.x + 0.5f * static_cast<float>(width_) / static_cast<float>(p.to_w),
                r.y + 0.5f * static_cast<float>(height_) / static_cast<float>(p.to_h)};
    }
    void need(const Pass& p, const Reach& r) { need_ = wider(need_, of_region(p, r)); }
    int reaches(const Pass& p, const Reach& a, const Reach& b) const {
        if (!sorted_) return kFirst;
        return within(of_region(p, a), list_) && within(of_region(p, b), list_) ? kByRegions : kFurther;
    }

    Seen* seen(std::uint64_t first, std::uint64_t second) {
        for (Seen& s : seen_) {
            if (s.used && s.first == first && s.second == second && s.width == width_ && s.height == height_) {
                s.used = ++clock_;
                return &s;
            }
        }
        return nullptr;
    }
    void remember() {
        if (width_ > kMostSize || height_ > kMostSize) return;
        Seen* at = seen(first_, second_);
        if (!at) {
            at = seen_;
            for (Seen& s : seen_) {
                if (s.used < at->used) at = &s;
            }
        }
        *at = {first_, second_, width_, height_, need_, ++clock_};
    }

    static constexpr std::uint32_t kImages = 4;
    Image images_[kImages];
    std::uint32_t count_ = 0;
    std::uint64_t opaque_ = 0;               // the image whose alpha is 1 all over
    std::uint64_t first_ = 0, second_ = 0;   // the chain's first image and the one it is copied into
    std::uint32_t width_ = 0, height_ = 0;   // the first image's size
    int ground_ = 1;                         // ... and its ground's alpha
    std::uint64_t light_ = 0;                // the image the scene's glow was taken into, and the ground's alpha that gives it
    int light_ground_ = 1;
    bool sorted_ = false;                    // the regions are known, for `list_`
    Reach list_;
    Reach need_;                             // the furthest this chain has needed so far
    Seen seen_[4];
    std::uint64_t clock_ = 0;
};

}  // namespace glow_regions
