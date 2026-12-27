// The example for plugin API 33's on_chr_update: characters whose time runs at
// a speed of its own. All a character does goes by it - its AI, its moves and
// attacks, its stamina, the effects on it. What it has shot or cast does not.
//
//   [own_time]
//   speed = 50       # percent of the game's; at 0 they stand still
//   model = 0        # only the characters of one model (2560 for c2560); 0:
//                    # all but the player
//   moves = false    # true: their time passes only while the player moves
//
// Built beside bbhost as build/own_time.so (.dll), never into build/plugins/:
// copy it into a plugins folder and it loads at the next start. It says it
// changes the game (BB_PLUGIN_GAMEPLAY), as any plugin that changes a
// character's time must: online its worlds are its own.
#include "bbhost/sdk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" BB_PLUGIN_EXPORT const BbPluginInfo bb_plugin_info = {BB_PLUGIN_API_VERSION,
                                                                BB_PLUGIN_GAMEPLAY,
                                                                "own_time",
                                                                "Own time",
                                                                "1.0.0",
                                                                "bbhost",
                                                                "Characters whose time runs at a speed of its own."};

namespace {

bb::Plugin g;

float speed = 0.5f;
std::uint32_t model = 0;
bool moves = false;

// With `moves`: how much of their speed the others have now, from 0 while the
// player stands to 1 at a run (4 metres a second), reached in a fifth of a
// second or so.
float flow = 1;
void follow(const BbChr& player, float step) {
    static float last[3];
    const float way = std::hypot(player.pos[0] - last[0], player.pos[1] - last[1], player.pos[2] - last[2]);
    std::copy(player.pos, player.pos + 3, last);
    if (step <= 0 || way > 3) return;  // a warp, or the next block of the map with its own origin
    flow += (std::min(way / step / 4, 1.0f) - flow) * std::min(step * 10, 1.0f);
}

void own_time(BbChrUpdate& update) {
    const BbChr& c = *update.chr;
    if (c.is_player) {
        if (moves) follow(c, update.game_step);
    } else if (!model || c.model == model) {
        update.step *= speed * flow;  // multiplied: what another plugin made of it stays
    }
}

}  // namespace

extern "C" BB_PLUGIN_EXPORT int bb_plugin_image(const BbHostApi* api) {
    if (!g.attach(api, 33)) return 1;
    speed = static_cast<float>(std::clamp(g.config_number("speed", 50), 0.0, 1000.0) / 100);
    model = static_cast<std::uint32_t>(std::max(g.config_number("model", 0), 0.0));
    moves = g.config_bool("moves", false);
    return g.on_chr_update(bb_plugin_info.name, own_time) ? 0 : 1;  // the host has said why
}
