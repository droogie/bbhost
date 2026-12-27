// Clears of a target that has no image yet, kept with the resource they clear.
//
// A clear token names what it clears by a view (gpu.h, GpuClearView): the
// resource, by its generation, where in its memory the view begins, and the
// slices, planes and rectangle the clear covers. Where the view's image stands,
// the clear runs on it. Where none does, nothing has drawn into, sampled or
// copied that resource yet, and the clear is kept here (render.cpp,
// keep_clear_locked) until something does. The resource's first use makes the
// image by the clears' own views and runs them on it in their order
// (kept_clears_make_locked): what making the image at the first clear would
// have left, only later. What nothing uses costs nothing and makes no image -
// most of YEBIS's targets are cleared once when they are made and never bound
// again, and the game clears a few of its own every frame that nothing reads.
//
// (Before v0.3.1 such a clear could wait by its address: every texture over its
// bytes took it, and every target that came to overlap them, whatever resource
// either was. A colour target's clears went into the depth image a dead
// resource had left at its memory, every frame.)
//
// A kept clear goes
//   - under a later one that covers it (covers);
//   - with the first use, which takes all of the resource's at that place;
//   - onto the texture's own image, where the first use is a shader's store or
//     an upload's rows: those never go to a target (textures.cpp,
//     own_image_clears_locked);
//   - under a copy that writes over all of its image (overwrite);
//   - with its resource. It is not handed on to what the memory holds next: a
//     new resource is cleared, written or drawn whole before it is read.
//
// A place is the byte a view begins at: a smaller level's view has its own, as
// its target has an image of its own.
//
// tests/kept_clears_test.cpp runs the table against a picture every clear is
// painted on in its turn.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <vector>

namespace gpu::kept_clears {

// What a clear covers of the target its view names.
struct Part {
    std::array<std::uint32_t, 5> image{};  // the view's words that shape its image (format, pitch, rows, extent; colour or depth)
    std::uint32_t first = 0, count = 1;    // its slices
    std::uint32_t planes = 1;              // a colour target's one plane, or 1 the depth and 2 the stencil
    std::array<std::uint16_t, 4> rect{};   // x, y, width, height; without a width or a height, its slices whole
    std::uint64_t bytes = 1;               // the image's length in memory from its place on
    bool whole_slices() const { return !rect[2] || !rect[3]; }
};

// Whether nothing of `older` is left once `later` has run: the same image by
// the same words (another format's clear leaves other bits), and every slice,
// plane and texel of it.
inline bool covers(const Part& later, const Part& older) {
    if (later.image != older.image || (older.planes & ~later.planes) != 0) return false;
    if (older.first < later.first || older.first + older.count > later.first + later.count) return false;
    if (later.whole_slices()) return true;
    if (older.whole_slices()) return false;
    const auto& a = later.rect;
    const auto& b = older.rect;
    return a[0] <= b[0] && a[1] <= b[1] && a[0] + a[2] >= b[0] + b[2] && a[1] + a[3] >= b[1] + b[3];
}

// The kept clears, by place and by their resource's generation (0: one the
// registry does not know, which is another than every one it knows). `Clear`
// is what the caller runs one from. Under the renderer's lock.
template <class Clear>
class Table {
public:
    struct Kept {
        std::uint32_t gen = 0;
        Part part;
        Clear clear;
    };

    // Keeps a clear, the newest of its resource's there; the ones it covers
    // go, added to `covered`. True for the first the resource has there.
    bool add(std::uint64_t base, std::uint32_t gen, const Part& part, const Clear& clear, std::uint64_t& covered) {
        std::vector<Kept>& at = at_[base];
        const bool first = std::none_of(at.begin(), at.end(), [&](const Kept& k) { return k.gen == gen; });
        covered += std::erase_if(at, [&](const Kept& k) { return k.gen == gen && covers(part, k.part); });
        at.push_back(Kept{gen, part, clear});
        return first;
    }

    // Whether any resource has one there: a look-up's first question, before
    // it asks whose the memory is.
    bool any(std::uint64_t base) const { return !at_.empty() && at_.count(base) != 0; }

    // How many the resource has there.
    std::size_t count(std::uint64_t base, std::uint32_t gen) const {
        const auto it = at_.find(base);
        if (it == at_.end()) return 0;
        return static_cast<std::size_t>(std::count_if(it->second.begin(), it->second.end(), [&](const Kept& k) { return k.gen == gen; }));
    }

    // The resource's clears there, the oldest first, taken out.
    std::vector<Kept> take(std::uint64_t base, std::uint32_t gen) {
        std::vector<Kept> out;
        const auto it = at_.find(base);
        if (it == at_.end()) return out;
        std::copy_if(it->second.begin(), it->second.end(), std::back_inserter(out), [&](const Kept& k) { return k.gen == gen; });
        std::erase_if(it->second, [&](const Kept& k) { return k.gen == gen; });
        if (it->second.empty()) at_.erase(it);
        return out;
    }

    // The resource's clears at every place in [base, base + bytes) go; how many.
    std::size_t drop(std::uint64_t base, std::uint64_t bytes, std::uint32_t gen) {
        std::size_t gone = 0;
        for (auto it = at_.lower_bound(base); it != at_.end() && it->first - base < bytes;) {
            gone += std::erase_if(it->second, [&](const Kept& k) { return k.gen == gen; });
            it = it->second.empty() ? at_.erase(it) : std::next(it);
        }
        return gone;
    }

    // The resource's clears of images that lie in [base, base + bytes) whole
    // go: something writes over all of them. How many.
    std::size_t overwrite(std::uint64_t base, std::uint64_t bytes, std::uint32_t gen) {
        std::size_t gone = 0;
        for (auto it = at_.lower_bound(base); it != at_.end() && it->first - base < bytes;) {
            const std::uint64_t left = bytes - (it->first - base);
            gone += std::erase_if(it->second, [&](const Kept& k) { return k.gen == gen && k.part.bytes <= left; });
            it = it->second.empty() ? at_.erase(it) : std::next(it);
        }
        return gone;
    }

    // The places in [base, base + bytes) where any resource has one.
    std::vector<std::uint64_t> places(std::uint64_t base, std::uint64_t bytes) const {
        std::vector<std::uint64_t> out;
        for (auto it = at_.lower_bound(base); it != at_.end() && it->first - base < bytes; ++it) out.push_back(it->first);
        return out;
    }

    std::size_t places() const { return at_.size(); }
    std::size_t clears() const {
        std::size_t n = 0;
        for (const auto& [base, at] : at_) n += at.size();
        return n;
    }

private:
    std::map<std::uint64_t, std::vector<Kept>> at_;  // by place: a resource's end drops a range
};

}  // namespace gpu::kept_clears
