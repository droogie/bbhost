#pragma once
// How often the game moves its characters (the Distant characters setting).
//
// Each frame WorldChrMan's update (0x1d15320) sorts the characters that are
// awake by their distance from the player and gives each the number of frames
// between its updates (ChrIns +0xe4):
//   - the nearest 10, and those it marks itself (vtable +0x1b8), move every
//     frame;
//   - the others move every second frame, by a step twice as long, if they are
//     on the screen or among the nearest 20;
//   - the rest, behind the camera, every fifth.
// So where more than ten are about - the Nightmare of Mensis from its north
// path: seven more - the farther ones on the screen step at half the frame
// rate beside near ones that move smoothly.
//
// The counts, 10 and 20, are fields of the game's WorldChrManDbg (the pointer
// at 0x593e880, made and ended with WorldChrMan), set by its constructor
// (0x1d13e11) and read by that update alone. The setting's "Every frame" puts
// the first out of reach: every character on the screen, and the nearest 20
// wherever they are, moves each frame, as the nearest 10 always have; what is
// behind the camera and far keeps its fifth. A step is as long as the time
// since the last one either way, so nobody gets faster.
//
// The one other reader of the interval that tells 0 from 2 and matters beyond
// the character itself is the rank a session's characters are sent by
// (0x1ccd180): the nearest ten go first. So with another player in the world
// the count is the game's, whatever the setting says.
//
// What it costs (a Steam Deck, uncapped, two runs of each): in the Nightmare of
// Mensis, seven characters more a frame, the main loop's own work went from
// 11.0 to 11.5 ms and the frame rate from 55.9 to 55.2, no more than two runs
// of one setting differ; with three more in Central Yharnam nothing to measure.
#include <cstdint>

struct ElfImage;

namespace chr_rate {

constexpr std::int32_t kGame = 10;       // the game's own count
constexpr std::int32_t kEvery = 100000;  // ours: more than an area holds

// Whether the setting has its way, with `others` players besides ours in the world.
constexpr bool every_frame(bool setting, std::uint32_t others) { return setting && others == 0; }

// What the count is to be, holding `now`. It trades the game's number for ours
// and back; one that is neither - the debug menu's, a plugin's - stays.
constexpr std::int32_t nearest(std::int32_t now, bool every) {
    if (every) return now == kGame ? kEvery : now;
    return now == kEvery ? kGame : now;
}

}  // namespace chr_rate

// BBHOST_DISTANT_CHARACTERS=0 (the game's) or 1 (every frame) wins over the
// setting.
void chr_rate_install(ElfImage* image);
// On the main thread, once a frame, between two updates (engine/frame_rate.cpp).
void chr_rate_tick();
