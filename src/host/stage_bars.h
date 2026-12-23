#pragma once
// Whether the area around the 16:9 stage is shown black (host/window.cpp).
//
// On a display that is not 16:9, a frame with no scene in it - the title, a
// load, a movie - has the game's 1920x1080 stage in the middle and, around
// it, what the frame was cleared to: a flat grey. So there the presenter
// shows the stage alone, black around it. The menus' own layers reach the
// screen's edges now (hle/menu_layers.h), the black one under each of those
// screens first of all, and a frame that has it has nothing grey to hide:
// shown whole, or the bars would cover the menus' walls.
//
// Held both ways: 3 flips without a scene or that layer before the bars go
// black (frames are drawn ahead of the flip, and now and then one has no
// menu in it), and, where only a scene fills the picture, one in every flip
// of 10 before it is shown whole again - a scene drawn now and then (a load's
// fade, a menu's change, the title's first world frames) switched the bars
// between black and the grey every few frames (#207).

#include <cstdint>

struct StageBars {
    bool black = false;
    std::uint64_t scene_since = 0;  // the first flip of the scene's current run, 0: none

    // `now`: the flip shown; `scene` and `layer`: the last flips a scene and a
    // menu's opaque layer to the screen's edges were drawn on (0: none yet).
    bool update(std::uint64_t now, std::uint64_t scene, std::uint64_t layer) {
        const bool has_scene = scene && scene + 3 >= now, covered = layer && layer + 3 >= now;
        if (!has_scene) scene_since = 0;
        else if (!scene_since) scene_since = now;
        if (covered) black = false;
        else if (!has_scene) black = true;
        else if (black && now - scene_since >= 10) black = false;
        return black;
    }
};
