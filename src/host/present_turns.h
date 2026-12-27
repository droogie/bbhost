#pragma once

// Whose turn it is on the presenting thread (host/window.cpp): the next
// picture's copy, or the present of one whose copy has run.
//
// Where the copy goes into the renderer's stream it runs behind everything the
// game has queued by then. Above 60 frames a second and uncapped a frame was
// handed to the presenting thread once the card had finished it (its flip
// completes then, hle/video.cpp flip_waiter) - and by then the next frame was
// queued, so the picture was ready a whole frame late: on an RTX 3070 Ti Laptop
// 5 ms at 1080p, 16 ms at 4K (2026-12-23). Handed over as its flip is queued,
// the copy goes right behind its own frame. But a present asked for there goes
// up whenever the card gets to it, and no pace holds it.
//
// So the two are apart: the copy as the flip is queued, the present once the
// copy has run, at the pacer's time. Between them the picture is held, and the
// next one's copy goes in meanwhile. A thread of its own (bb-copy-wait) sleeps
// on the held copies and wakes the presenting thread.
//
// The same where the driver polls inside the present until the picture is done
// (AMD's under Windows: the copy is slept for first) and there is one graphics
// queue for all (the RX 500 cards): slept for one at a time, frames were lost
// with the card full - 6 to 34 in a hundred on an RX 560.
//
// Rules only, no clock, thread or Vulkan of its own: tests/present_turns_test.cpp.

namespace present_turns {

// How many pictures may be copied and not presented yet, at most. For the copy
// after them the display must hand back an image without another present of
// ours: of `images` it keeps `least` - 1 for itself (the surface's least is what
// it needs with one for us), so images - least + 1 can be ours.
inline constexpr unsigned most_held(unsigned images, unsigned least) { return images > least ? images - least + 1 : 1; }

enum class Turn {
    kWait,  // for a flip, or for a held picture's copy
    kCopy,  // the newest flipped frame's copy
    kShow,  // the oldest held picture's present
};

// `flipped`: a frame waits for its copy. `held`: pictures copied and not
// presented; `ran`: the oldest one's copy has run.
//
// The copy comes first: its place is behind its own frame, and every submission
// of the next one that gets in before it makes the picture later. It takes a
// tenth of a millisecond; the present after it is that much later.
inline constexpr Turn next(bool flipped, unsigned held, bool ran, unsigned most) {
    if (flipped && held < most) return Turn::kCopy;
    if (held && ran) return Turn::kShow;
    return Turn::kWait;
}

}  // namespace present_turns
