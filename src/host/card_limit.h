// Whether a graphics card is what the frame rate waits for, and the processor
// has the time to spare it some work.
//
// Two savings give the processor more to do so that the GPU has less: the
// world's meshes drawn without what of them is off the screen
// (host/draw_runs.h), and the walls of the main geometry pass drawn first, by
// their depth alone (host/depth_first.h). They take the thread that walks the
// game's command lists about a tenth longer a frame. Where the GPU holds the
// frame rate, it has that time. Where it is the limit itself, or nearly, the
// frame gets longer: with an RTX 4070 at 2560x1440 Old Yharnam ran 157 frames a
// second with the two and 175 without, and the Cathedral Ward 195 and 190. So a
// graphics card has them while it is the limit and that thread has room. An
// integrated GPU has them all the time: it is the limit wherever bbhost was
// measured on one, and it shares its power with the processor.
//
// Three signs a frame say which it is.
//   dry    A submission found the card through with all it had been given. An
//          idle card gets work by a submission and by nothing else, so every
//          pause of it ends in one that finds it so: without a dry one the card
//          never waited.
//   held   The game waited in the frame limiter. The frame was early, and
//          neither the card nor the processor is what the rate waits for.
//   busy   The share of the time that thread worked, over the last second or two
//          (Windows counts a thread's time in steps of 16 ms).
// The first two are counted over a window of frames, and a window says something
// only if most of its frames were not held. At a cap everything stays as it is:
// a machine that just holds 60 with the savings would lose it without them, and
// take them back, and so on for as long as it is played.
//
// The savings themselves turn the balance: with them the card is dry sooner and
// the thread busier. What takes them up and what drops them lie so far apart
// that one does not bring the other about, and should it all the same, a change
// back soon after the last needs twice as many windows in a row that ask for
// it, and the next twice as many again.
//
// host/card_limit.cpp gathers the signs; tests/card_limit_test.cpp acts out
// cards and processors of any speed.
#pragma once

#include <cstdint>

namespace card_limit {

constexpr unsigned kFrames = 32;           // a window
constexpr std::uint64_t kHeldNs = 20'000;  // the limiter waited: longer than its own work takes
constexpr double kRoom = 0.80;             // the thread busy so much of the time at the most: it has room for the savings
constexpr double kFull = 0.96;             // so much or more: it has none left with them
constexpr std::uint64_t kLeastNs = 250'000'000, kMostNs = 2'000'000'000;  // the time its share is taken over
constexpr unsigned kSoon = 128;            // windows (some half a minute): a change within so many of the last is one back and forth
constexpr unsigned kMostAsked = 32;        // windows in a row that a change needs at the most

class Judge {
public:
    // The next frame is through the limiter: whether that makes a window, to be judged by decide().
    bool frame(bool held, bool dry) {
        ++frames_;
        if (held) ++held_;
        else if (dry) ++dry_;
        return frames_ >= kFrames;
    }
    // The window took `ns`, `busy_ns` of which the thread worked (0: not known, it has room): whether the card has the
    // savings from here on.
    bool decide(std::uint64_t busy_ns, std::uint64_t ns) {
        busy_ += busy_ns;
        ns_ += ns;
        const unsigned free = frames_ - held_;
        const bool says = 2 * free > frames_, seldom = 4 * dry_ <= free, mostly = 4 * dry_ >= 3 * free;  // (dry)
        const bool known = ns_ >= kLeastNs;
        const double share = static_cast<double>(busy_) / static_cast<double>(ns_ ? ns_ : 1);
        const bool other = limit_ ? mostly || (!seldom && known && share >= kFull) : seldom && known && share <= kRoom;
        frames_ = held_ = dry_ = 0;
        if (ns_ >= kMostNs) busy_ /= 2, ns_ /= 2;
        if (since_ < kSoon) ++since_;
        asked_ = says && other ? asked_ + 1 : 0;
        if (asked_ < need_) return limit_;
        const unsigned next = since_ < kSoon ? (2 * need_ < kMostAsked ? 2 * need_ : kMostAsked) : 1;
        rest();
        need_ = next;
        since_ = 0;
        return limit_ = !limit_;
    }
    // Frames are generated between the game's: the card makes those as well, and the processor has the time of two frames
    // for one.
    bool generated() {
        rest();
        return limit_ = true;
    }
    // The frames so far say nothing of the next (a loading screen's).
    void rest() {
        frames_ = held_ = dry_ = asked_ = 0;
        busy_ = ns_ = 0;
        need_ = 1;
        since_ = kSoon;
    }
    bool limit() const { return limit_; }

private:
    unsigned frames_ = 0, held_ = 0, dry_ = 0;
    std::uint64_t busy_ = 0, ns_ = 0;
    unsigned asked_ = 0, need_ = 1, since_ = kSoon;  // windows: in a row for a change, how many it takes, since the last one
    bool limit_ = false;
};

}  // namespace card_limit
