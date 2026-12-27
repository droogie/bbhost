// The example for plugin API 32's lines of the scripts: instructions of the
// map event scripts and lines of the talk scripts that the game does not
// have, with what this plugin makes of them. It does nothing by itself: a
// script has to use them (docs/plugins.md, "Lines of the scripts").
//
// Event scripts, bank 3000 (arguments as the script lays them out):
//
//   3000[0] say (s32 number, f32 seconds)
//       a banner with the number, and the script goes on
//   3000[1] slow (f32 speed, f32 seconds)
//       the game's time goes over to that speed in so many seconds; the
//       script waits here until it has
//   3000[2] once in so often (s32 lines, u8 odds)
//       leaves out the next so many lines, but for one time in `odds`
//   3000[10] condition: at night (s8 group, u8 from, u8 to)
//       the player's own clock is between the two hours
//   3000[11] condition: standing still (s8 group, u8 3 unused, f32 seconds)
//       the player has not moved for so long
//
// Talk scripts:
//
//   function 63 ()           the hour of the player's own clock, 0 to 23
//   command 88 (a, b, ...)   logs who talks and what the script gave it
//
// Built beside bbhost as build/script_lines.so (.dll), never into
// build/plugins/: copy it into a plugins folder and it loads at the next
// start. It says it changes the game (BB_PLUGIN_GAMEPLAY), as any plugin that
// gives a script's line a meaning must: online its worlds are its own.
#include "bbhost/sdk.hpp"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <map>
#include <string>
#include <tuple>

extern "C" BB_PLUGIN_EXPORT const BbPluginInfo bb_plugin_info = {BB_PLUGIN_API_VERSION,
                                                                BB_PLUGIN_GAMEPLAY,
                                                                "script_lines",
                                                                "Script lines",
                                                                "1.0.0",
                                                                "bbhost",
                                                                "Instructions for the game's event and talk scripts."};

namespace {

bb::Plugin g;
const char* const kName = bb_plugin_info.name;

int hour() {
    const std::time_t now = std::time(nullptr);
    return std::localtime(&now)->tm_hour;
}

// What a line keeps from one call to the next goes by where it is: the same
// instruction can stand in several events, and an event run in several copies.
using Place = std::tuple<std::uint32_t, int, int, int>;
Place place(const BbEventCall& c) { return {c.map, c.event, c.slot, c.line}; }

void say(BbEventCall& c) {
    const float seconds = bb_event_f32(&c, 4);
    g.message("Event " + std::to_string(c.event) + " says " + std::to_string(bb_event_i32(&c, 0)), seconds > 0 ? seconds : 3.0f);
}

void slow(BbEventCall& c) {
    static float speed = 1, from = 1;
    const float to = bb_event_f32(&c, 0), seconds = bb_event_f32(&c, 4);
    if (c.calls == 0) from = speed;
    // The seconds are the game's own: with time at half its speed one of them
    // takes two of the player's.
    const float part = seconds > 0 ? std::min(c.waited / seconds, 1.0f) : 1.0f;
    speed = from + (to - from) * part;
    g.api->set_time_scale(speed);
    if (part < 1) c.then = BB_EVENT_AGAIN;  // here again in the next frame
}

void once_in_so_often(BbEventCall& c) {
    static bb::Rng rng(static_cast<std::uint64_t>(std::time(nullptr)));
    const std::uint32_t odds = bb_event_u8(&c, 4);
    if (odds > 1 && rng.below(odds) != 0) c.skip = static_cast<std::uint32_t>(std::max(0, bb_event_i32(&c, 0)));
}

bool at_night(const BbEventCall& c) {
    const int from = bb_event_u8(&c, 1), to = bb_event_u8(&c, 2), now = hour();
    return from <= to ? now >= from && now < to : now >= from || now < to;
}

bool standing_still(const BbEventCall& c) {
    struct Stood {
        float at[3] = {};
        float since = 0;
    };
    static std::map<Place, Stood> all;
    Stood& s = all[place(c)];
    float now[3];
    if (g.api->player_position(now, nullptr) != 0) return false;
    const bool moved = std::abs(now[0] - s.at[0]) + std::abs(now[1] - s.at[1]) + std::abs(now[2] - s.at[2]) > 0.05f;
    if (c.calls == 0 || moved) s = {{now[0], now[1], now[2]}, c.waited};
    return c.waited - s.since >= bb_event_f32(&c, 4);
}

void who_talks(BbTalkCall& c) {
    std::string s;
    for (std::uint32_t i = 0; i < c.count; ++i) {
        const BbTalkValue& v = c.args[i];
        s += i ? ", " : ": ";
        if (v.type == BB_TALK_TEXT) s += "a text";
        else if (v.type == BB_TALK_FLOAT) s += std::to_string(v.f);
        else s += std::to_string(v.i);
    }
    g.log("%d talks%s", c.entity, s.c_str());
}

}  // namespace

extern "C" BB_PLUGIN_EXPORT int bb_plugin_image(const BbHostApi* api) {
    if (!g.attach(api, 32)) return 1;
    const bool ok = g.event_instruction(kName, 3000, 0, say) && g.event_instruction(kName, 3000, 1, slow) &&
                    g.event_instruction(kName, 3000, 2, once_in_so_often) && g.event_condition(kName, 3000, 10, at_night) &&
                    g.event_condition(kName, 3000, 11, standing_still) &&
                    g.talk_function(kName, 63, [](BbTalkCall& c) { c.result.i = hour(); }) && g.talk_command(kName, 88, who_talks);
    return ok ? 0 : 1;  // the host has said why
}
