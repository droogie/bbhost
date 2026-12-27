#pragma once

// The scene's velocity map and small depths, and who reads them
// (BBHOST_UNREAD_MAPS, engine/graphics_patch.cpp).
//
// Each view the scene renderer draws the meshes that move a second time, into
// its velocity map (+0xce0, under its flag +0x2969): about thirty draws. It is
// drawn over a half-size copy of the scene's depth, made just before with a
// quarter-size one from that (+0x2520 and +0x2578, sub_125b220 at pass 0x1b).
// Motion blur reads the map, and an upscaler, frame generation or a plugin
// that asks for motion takes the meshes' own movement from it. With the blur
// off and none of those running it is drawn for nobody, and the depths with
// it.
//
// The rules here are the whole decision, apart from the renderer so that
// tests/unread_maps_test.cpp checks them without the game.

#include <cstdint>
#include <cstring>

namespace unread_maps {

// BBHOST_UNREAD_MAPS: 1, the default, left out of the views nobody reads them
// in; 0 both drawn in every view, as the game does; compare drawn as with 0,
// and each draw that reads one where 1 would have left it out counted (the exit
// report: none belongs there).
enum Mode : int { kDrawn = 0, kLeftOut = 1, kCompare = 2 };
constexpr int kDefault = kLeftOut;
inline int mode_of(const char* value) {
    if (!value || !*value) return kDefault;
    if (std::strcmp(value, "compare") == 0 || std::strcmp(value, "2") == 0) return kCompare;
    return value[0] == '0' ? kDrawn : kLeftOut;
}

// Whether the velocity map is drawn. `motion`: something takes motion from it
// (host_opt_motion_wanted). `performance`: Performance mode, which has no
// motion blur. `blur`: motion blur as the views show it - a plugin's look over
// the setting.
constexpr bool map_drawn(int mode, bool motion, bool performance, bool blur) {
    return motion || (!performance && (mode != kLeftOut || blur));
}

// What of a view reads the small depths once its opaque and transparent draws
// are recorded.
struct Readers {
    bool velocity = false;     // +0x2969: the velocity map's depth buffer
    bool reflections = false;  // +0x2974: screen space reflections, whose own pair is made earlier in the view: both stay
    bool old_blurs = false;    // +0x2970 or +0x2971: the game's own depth of field and motion blur, before YEBIS's
    bool water = false;        // the water's waves, drawn over the half-size depth (BBHOST_WATER_WAVE_FULL=0)
    bool effects = false;      // an effect drawn into a half-size target of its own over that depth lives
};
constexpr bool small_depths_read(const Readers& r) { return r.velocity || r.reflections || r.old_blurs || r.water || r.effects; }

}  // namespace unread_maps
