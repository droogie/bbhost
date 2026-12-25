#include "host/chr_hooks.h"

#include "bbhost/engine/sprj/world_chr_man.hpp"
#include "core/portable.h"
#include "decomp/chr/chr_frame.h"
#include "host/chr_sets.h"
#include "host/plugin_calls.h"
#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace chr_hooks {
namespace {

struct Entry : plugin_calls::Entry {
    BbChrUpdateFn fn = nullptr;
    bool no_step = false;  // it gave a step that is none, and the log says so
};
using List = plugin_calls::List<Entry>;
List g_list;
bool g_asked = false;  // for the point, under the list's lock

void ask_locked() {
    const auto& all = g_list.entries();
    const bool wanted = std::any_of(all.begin(), all.end(), [](const List::Ref& e) { return g_list.called(*e); });
    if (wanted != g_asked && chr_frame_ask(wanted)) g_asked = wanted;
}

// A character on the game's list is there, and so is what it points to: read
// as it lies. Only its parameter row's number, which chr_sets.h reads by
// itself, is read with care - whether the place holds one goes by the
// character's class.
bool read_live(std::uint64_t at, void* out, std::size_t bytes) {
    const auto* const from = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(at));
    if (bytes == sizeof(BbChr::npc_param)) return host_read_safe(from, out, bytes);
    std::memcpy(out, from, bytes);
    return true;
}

// The main thread, before the first character begins its frame.
void run(bb::WorldChrMan* world) {
    const auto address = [](const void* p) { return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p)); };
    const void* const player = world->main_player;
    std::uint64_t player_class = 0;
    if (player) std::memcpy(&player_class, player, sizeof(player_class));
    List::Lock lk = g_list.lock();
    const std::vector<List::Ref> now = g_list.entries();
    for (bb::WorldChrManCharacterUpdateEntry* e = world->full_update_list.head; e; e = e->next) {
        BbChr chr;
        if (!bbhost::chr_sets::fill(address(e->actor), player_class, read_live, &chr)) continue;  // an entry of nobody's
        chr.is_player = e->actor == player ? 1 : 0;
        BbChrUpdate update{};
        update.size = sizeof(update);
        update.game_step = e->delta_time;
        float step = e->delta_time;
        for (const List::Ref& c : now) {
            if (!g_list.called(*c)) continue;
            BbChrUpdate its = update;
            its.chr = &chr;
            its.step = step;
            if (!g_list.make(lk, c, "on_chr_update callback", [&](Entry& to) { to.fn(&its, to.user); })) {
                ask_locked();
                host_log("plugin: %s: its on_chr_update callback threw: not called again, the game goes on", c->name.c_str());
            } else if (std::isfinite(its.step) && its.step >= 0) {
                step = its.step + 0.0f;  // (0 for a minus 0)
            } else if (!c->no_step) {
                c->no_step = true;
                host_log("plugin: %s: its on_chr_update callback made a character's step %g: not taken (said once)", c->name.c_str(), its.step);
            }
        }
        e->delta_time = step;
    }
}

}  // namespace

int add(const char* name, bool gameplay, BbChrUpdateFn fn, void* user) {
    const char* bad = nullptr;
    if (!name || !name[0]) bad = "a plugin's name is missing";
    else if (fn && !gameplay) bad = "only a plugin that says it changes the game (BB_PLUGIN_GAMEPLAY) can change a character's time";
    if (bad) {
        host_log("plugin: %s: on_chr_update refused: %s", name && name[0] ? name : "(no name)", bad);
        return 1;
    }
    const auto same = [&](const Entry& e) { return e.name == name && e.user == user && (!fn || e.fn == fn); };
    List::Lock lk = g_list.lock();
    if (!fn) {
        if (g_list.remove(lk, same, ask_locked)) host_log("plugin: %s: its on_chr_update callback taken away", name);
        return 0;
    }
    if (const List::Ref e = g_list.find(same)) {
        if (e->thrown) host_log("plugin: %s: its on_chr_update callback registered again after it threw", name);
        e->thrown = false;
        ask_locked();
        return 0;
    }
    chr_frame_turns(&run);
    if (!chr_frame_ask(g_asked)) {
        host_log("plugin: %s: on_chr_update refused: the characters' frame is the game's own in this run", name);
        return 2;
    }
    auto e = std::make_shared<Entry>();
    e->name = name;
    e->user = user;
    e->fn = fn;
    g_list.add(std::move(e));
    ask_locked();
    host_log("plugin: %s: an on_chr_update callback", name);
    return 0;
}

void plugin_on(const std::string& name, bool on) {
    const List::Lock lk = g_list.lock();
    g_list.plugin_on(name, on);
    ask_locked();
}

void drop_plugin(const std::string& name) {
    List::Lock lk = g_list.lock();
    if (g_list.remove(lk, [&](const Entry& e) { return e.name == name; }, ask_locked)) host_log("plugin: %s: its on_chr_update callbacks go with it", name.c_str());
    g_list.plugin_on(name, true);  // and that it was off is forgotten
}

}  // namespace chr_hooks
