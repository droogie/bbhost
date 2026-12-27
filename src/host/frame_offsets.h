// The sub-pixel offset of each frame's 3D under an upscaler, by the game's
// frame number, with no Vulkan in it (render.cpp, UpscaleFrame).
//
// An upscaler makes its picture out of frames drawn a fraction of a pixel
// apart, and is told each one's offset. A frame's draws are recorded on
// several threads: the submitting thread's at their place in the frame, the
// draw pool's ahead of it, often while it is still in the frame before. With
// one offset for all of them, moved on where the upscaler ran, a draw recorded
// ahead took the offset of the frame before its own: the frame was drawn with
// two offsets, and the upscaler told one.
//
// So an offset belongs to a frame. The submitting thread sets those of the
// next frames where the upscaler runs, and whoever records a draw asks for that
// of the frame the draw was called in. Where the draw goes into the stream its
// offset is compared with the one at its place, so an offset read while it was
// being set, or worked out for settings since changed, draws nothing: the draw
// is made again there in order.
//
// tests/frame_offsets_test.cpp.
#pragma once

#include <atomic>
#include <bit>
#include <cstdint>

namespace frame_offsets {

struct Offset {
    float x = 0.0f, y = 0.0f;  // render pixels
    friend bool operator==(const Offset&, const Offset&) = default;
};

// The frames after the one the upscaler runs in whose offsets are set there, so that a draw recorded for any frame the game
// has called finds its own. How far ahead the game records is bounded by its three display buffers: its present waits
// for the flip two back (decomp/gx/present.cpp), so its draws are at most three frames ahead - not by the ten submissions.
constexpr std::uint32_t kAhead = 6;

class Table {
public:
    // The submitting thread: frame `frame` is drawn with `o`.
    void set(std::uint32_t frame, Offset o) {
        Place& p = places_[frame % kPlaces];
        p.tag.store(0, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        p.xy.store(std::bit_cast<std::uint64_t>(o), std::memory_order_relaxed);
        p.tag.store(tag_of(frame), std::memory_order_release);
    }
    // Any thread: `o` becomes frame `frame`'s offset. False, with `o` left as it is, when none is known.
    bool get(std::uint32_t frame, Offset& o) const {
        const Place& p = places_[frame % kPlaces];
        const std::uint64_t tag = p.tag.load(std::memory_order_acquire);
        if (tag != tag_of(frame)) return false;
        const std::uint64_t xy = p.xy.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (p.tag.load(std::memory_order_relaxed) != tag) return false;
        o = std::bit_cast<Offset>(xy);
        return true;
    }

private:
    static constexpr std::uint32_t kPlaces = 8;  // a power of two (a frame number's wrap keeps the order), over kAhead + 1
    static_assert((kPlaces & (kPlaces - 1)) == 0 && kPlaces > kAhead + 1);
    static std::uint64_t tag_of(std::uint32_t frame) { return (1ull << 32) | frame; }
    struct Place {
        std::atomic<std::uint64_t> tag{0};  // tag_of its frame, 0 for none
        std::atomic<std::uint64_t> xy{0};
    };
    Place places_[kPlaces];
};

// The submitting thread, where the upscaler ran in frame `frame`: the offsets of the frames after it set, `make(f)` asked
// for those not known yet - one a frame while nothing changes, all of them when `changed` (another upscaler, other sizes).
template <class Make>
void set_ahead(Table& t, std::uint32_t frame, bool changed, Make&& make) {
    for (std::uint32_t k = 1; k <= kAhead; ++k) {
        Offset known;
        if (changed || !t.get(frame + k, known)) t.set(frame + k, make(frame + k));
    }
}

}  // namespace frame_offsets
