// The characters' frame (decomp/chr/chr_frame.cpp) as the host sees it: one
// point in it, for the plugins' say in how long a frame is for a character
// (host/chr_hooks.h).
#pragma once

namespace bb {
struct WorldChrMan;
}

// `fn` is called there once a frame, on the game's main thread as host code:
// the lists are made, none of those whose turn it is has begun, and no job of
// theirs runs. What it writes into delta_time of full_update_list's entries is
// the frame's length for that character. Set once, before it is asked for.
using ChrTurnsFn = void (*)(bb::WorldChrMan* world);
void chr_frame_turns(ChrTurnsFn fn);

// Ask for the point, or no longer. False with the game's version of the frame
// in place, which has none.
bool chr_frame_ask(bool on);
