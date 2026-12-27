// The number of the game's frame a GX call belongs to, with no guest memory in
// it (hle/gnm.cpp hle_gnm_call_frame, GxDrawObjects::call_frame).
//
// The main loop and its jobs record a frame while GX's render thread plays the
// one before, and the play's last act is the flip. So the flips so far are one
// short for a whole frame's draws whenever the play is still on - it waits for
// room among the submissions, or for the flip it may not overtake - which is
// whenever the command processor or the GPU is what holds the game back.
//
// GX numbers its frames itself. Its device (*0x59406c8) has, at +0x600,
// the number of the frame being recorded: one more at each frame's begin
// (sub_25982f0, the main thread), and the frame's end waits for the jobs that
// record. At +0x608 is the number of the one being played: a play sets it to
// its frame's (sub_2594410, the frame's last command) and counts it on at its
// end (sub_2599a40), before the flip - so at the flip it is the number of the
// frame after the flipped one. That is what the flip's submission carries: the
// command processor is in that frame once it has recorded the flip.
//
// The device's queued mode (+0x84) is what has the two threads, and the game
// always sets it. GX has a path without it - the main thread playing and
// flipping each frame itself, before the next one's begin - which the game
// never takes; Numbers handles it all the same.
//
// tests/gx_frames_test.cpp.
#pragma once

#include <atomic>
#include <cstdint>

namespace gx_frames {

constexpr std::uint64_t kDevice = 0x59406c8;  // the pointer to it, a Binary Ninja address: read at the image's slide
constexpr std::uintptr_t kQueued = 0x84, kRecorded = 0x600, kPlayed = 0x608;

class Numbers {
public:
    // A flip call by the thread `self` names, the device's fields as they are there: the number of the frame after the
    // flipped one.
    std::uint32_t flipped(const void* self, bool queued, std::uint64_t recorded, std::uint64_t played) {
        const std::uint32_t next = static_cast<std::uint32_t>(queued ? played : recorded + 1);
        next_.store(next, std::memory_order_relaxed);
        thread_.store(queued ? self : nullptr, std::memory_order_relaxed);
        return next;
    }
    // A GX call by the thread `self` names: the frame it plays on the render thread, else the one being recorded.
    std::uint32_t at_call(const void* self, std::uint64_t recorded) const {
        if (thread_.load(std::memory_order_relaxed) == self) return next_.load(std::memory_order_relaxed);
        return static_cast<std::uint32_t>(recorded);
    }

private:
    std::atomic<const void*> thread_{nullptr};  // the render thread, once it has flipped
    std::atomic<std::uint32_t> next_{0};        // the frame after the last one flipped
};

}  // namespace gx_frames
