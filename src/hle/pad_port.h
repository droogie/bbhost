// The player's controller as libScePad hands it out: a user's pad is opened
// once, and until it is closed whoever else asks is told that it is already
// opened (the library's own code: the same user, type and index).
//
// The game counts on that. FD4PadManager makes four pads, each with a device
// of its own; the first two ask for the one user's pad as they are made, and
// a third once it hears of the login. On a console the first gets it and the
// others stay without. With a handle for each, all of them read the pad, and
// once a frame each hands it a vibration of its own - none, for all but the
// first, which ended the player's a tenth of a millisecond after it began.
#pragma once

#include <atomic>

class PadPort {
public:
    static constexpr int kUser = 1, kHandle = 1;
    // libScePad's answers.
    static constexpr int kInvalidArg = static_cast<int>(0x80920001u);
    static constexpr int kInvalidHandle = static_cast<int>(0x80920003u);
    static constexpr int kAlreadyOpened = static_cast<int>(0x80920004u);
    static constexpr int kNoHandle = static_cast<int>(0x80920008u);

    // The handle, or why there is none.
    int open(int user) {
        if (user != kUser) return kNoHandle;
        return open_.exchange(true) ? kAlreadyOpened : kHandle;
    }
    int close(int handle) { return handle == kHandle && open_.exchange(false) ? 0 : kInvalidHandle; }

private:
    std::atomic<bool> open_{false};
};
