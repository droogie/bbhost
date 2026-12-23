#pragma once

// What AMD's frame generation is given of each frame, kept by the frame's
// number from the renderer, which makes it, to the presenter, which records
// AMD's prepare from it (host/framegen.h says why there). The renderer writes
// the images of a few frames in turn (kFrames), so a frame's stay its own
// until the presenter has come to it; the renderer that many frames ahead
// writes them again, and the frame is then not one to generate after
// (rewritten).
//
// Plain data with no lock of its own, and nothing of Vulkan's in it:
// tests/framegen_inputs_test.cpp.

#include <cstddef>
#include <cstdint>

namespace framegen_inputs {

// The frame being presented, and two the renderer can have begun after it: the
// game draws into three display buffers in turn and waits for one to be shown.
inline constexpr std::size_t kFrames = 3;

// The images the renderer writes them into (host/upscale_pass.cpp), a pair a
// frame: these, and with them the one in use where it changes places with one
// of them each frame.
template <class Pair>
class Pairs {
public:
    // The one whose frame is the longest ago: the next to take.
    Pair& oldest() { return pairs_[at_]; }
    // It has changed places with the one in use: kFrames in turn, that one among them.
    void swapped() { at_ = (at_ + 1) % (kFrames - 1); }
    // The one in use was copied into it and stays: kFrames in turn without that one.
    void copied() { at_ = (at_ + 1) % kFrames; }
    template <class Drop>
    void clear(Drop drop) {
        for (Pair& p : pairs_) drop(p);
        at_ = 0;
    }

private:
    Pair pairs_[kFrames]{};
    std::size_t at_ = 0;
};

// The frames' inputs themselves, under a lock of its user's (host/framegen.cpp).
template <class Inputs>
class Table {
public:
    // Frame `id`'s (1 and up, rising), in the place of the oldest.
    void note(std::uint64_t id, const Inputs& in) {
        Entry* slot = &entries_[0];
        for (Entry& e : entries_) {
            if (e.id == id) {
                slot = &e;
                break;
            }
            if (e.id < slot->id) slot = &e;
        }
        *slot = Entry{id, in};
    }

    // The frames whose inputs `is` says are being written again: gone.
    template <class Is>
    void rewritten(Is is) {
        for (Entry& e : entries_)
            if (e.id && is(e.in)) e = Entry{};
    }

    // Frame `id`'s; false when it has none here (never noted, or gone).
    bool find(std::uint64_t id, Inputs* out) const {
        for (const Entry& e : entries_) {
            if (id && e.id == id) {
                *out = e.in;
                return true;
            }
        }
        return false;
    }

    void clear() {
        for (Entry& e : entries_) e = Entry{};
    }

private:
    struct Entry {
        std::uint64_t id = 0;  // 0: none
        Inputs in{};
    };
    Entry entries_[kFrames];
};

}  // namespace framegen_inputs
