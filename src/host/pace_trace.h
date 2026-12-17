#pragma once

// BBHOST_PACE_TRACE=1: where a frame's unevenness comes in. Each stage a frame
// passes - the main loop releasing it, the game asking for its flip, the
// command processor done recording it, the GPU done with it, the presenter
// asking the display for it and the display taking it - notes the moment, and
// every ten seconds (and at exit) a `pace:` line gives each stage's intervals:
// their median, their 99th percentile and how much one differs from the one
// before on average. A frame rate is as even as its last stage; the first
// stage down the list whose frame-to-frame change jumps is where the
// unevenness is made. Off, a stage's note is one load and a branch.

#include <atomic>
#include <cstdint>

namespace pace_trace {

enum Stage : int {
    kSim,       // the frame-time manager released the main loop's frame
    kFlipCall,  // the game's render thread asked for the flip
    kRecorded,  // the command processor finished recording the frame
    kGpuDone,   // the frame's flip completed (the GPU has run it)
    kPresent,   // the presenter is about to ask for the present
    kPresented, // the present call returned
    kStages
};

extern std::atomic<bool> g_on;
void note_slow(Stage s);
[[gnu::always_inline]] inline void note(Stage s) {
    if (g_on.load(std::memory_order_relaxed)) note_slow(s);
}
// The exit report.
void report();
// The intervals since the last line, as a line of their own headed `what` (a
// test comparing two settings in one run: frame_rate.cpp's BBHOST_STEADY_AB);
// null: dropped unsaid (the seconds a setting takes to settle).
void mark(const char* what);

}  // namespace pace_trace
