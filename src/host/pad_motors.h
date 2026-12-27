// A pad's two motors: from the two bytes the game hands over
// (scePadSetVibration's: the strong, slow motor's first, then the weak, fast
// one's, 0 to 255 each) to the two speeds SDL_RumbleGamepad takes - the slow
// motor's first there too, as its low frequency. The one place that says
// which is which; tests/decomp/pad_vibration_test.cpp follows both from the
// game's own code to here. And when a vibration is for the pad at all.
#pragma once

#include <cstdint>

struct PadMotors {
    std::uint16_t low = 0;   // the strong one
    std::uint16_t high = 0;  // the weak one
    bool operator==(const PadMotors&) const = default;
};

inline PadMotors pad_motors_of(const std::uint8_t bytes[2]) {
    return {static_cast<std::uint16_t>(bytes[0] * 257), static_cast<std::uint16_t>(bytes[1] * 257)};
}

// A pad in the player's hands, which a vibration is for - not one that lies
// plugged in on the desk while the keyboard and mouse play: the device used
// last, or used within the last ten seconds. The second for who aims with a
// controller's motion as a mouse (Steam Input's): both are used at once, and
// the last one changes many times a second.
constexpr std::int64_t kPadInHandMs = 10000;
constexpr std::int64_t kPadNeverUsed = -kPadInHandMs;
inline bool pad_in_hand(bool used_last, std::int64_t now_ms, std::int64_t used_ms) {
    return used_last || now_ms - used_ms < kPadInHandMs;
}
