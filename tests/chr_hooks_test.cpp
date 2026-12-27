// Plugin API 33's on_chr_update callbacks (host/chr_hooks.cpp, with the rules
// of host/plugin_calls.h) on their own, with a stand-in for the characters'
// frame that remembers whether its point is asked for, and a made-up world:
//   - no name, or a plugin that does not say it changes the game: refused
//     with 1; the game's own frame in place: with 2; nothing is kept;
//   - every character whose turn it is, in the list's order, to every callback
//     in theirs: who it is and which of them is the player, the step the game
//     gave it and the one the callback before left; an entry without a
//     character is passed over, and the other lists are left alone;
//   - the step a callback leaves is the frame's: 0 too, and a minus 0 as 0;
//     one below 0 or that is no number is not taken, and the log says so once;
//   - the same callback twice is one; another function, user or plugin is
//     another; the point is asked for only while something is called there;
//   - a plugin off is not called, and called again once on; one unloaded
//     takes its callbacks along;
//   - one that throws: the step stays as it was before it, the others are
//     still called, and it is not until it is registered again;
//   - from inside a callback: itself and a later one taken away are not
//     called for the next character any more, a new one is from the next
//     frame on;
//   - taken away by another thread while it runs: on_chr_update returns when
//     the call has, over hundreds of rounds against a thread that never stops
//     running frames;
//   - plugin_calls::t_in names the plugin inside its callback only.
#include "host/chr_hooks.h"

#include "bbhost/engine/sprj/world_chr_man.hpp"
#include "decomp/chr/chr_frame.h"
#include "host/plugin_calls.h"
#include "log.h"

#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
int g_failed = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failed;                                                 \
        }                                                               \
    } while (0)

// The frame's part.
bool g_ours = true;  // the frame is ours, not the game's
std::atomic<ChrTurnsFn> g_fn{nullptr};
std::atomic<bool> g_asked{false};
}  // namespace

void chr_frame_turns(ChrTurnsFn fn) { g_fn = fn; }
bool chr_frame_ask(bool on) {
    if (!g_ours) return false;
    g_asked = on;
    return true;
}

namespace {

// ---- The world --------------------------------------------------------------------

// A character's memory, as far as host/chr_sets.h reads it.
struct Body {
    alignas(16) unsigned char ins[0x400], modules[0x100], data[0x200], phys[0x200];
    std::int32_t npc_param[4];
};
template <class T>
void put(unsigned char* at, std::size_t offset, T v) { std::memcpy(at + offset, &v, sizeof(v)); }

constexpr int kChrs = 5;  // the third is the player
constexpr float kFrame = 1.0f / 60;
Body g_body[kChrs];
bb::WorldChrManCharacterUpdateEntry g_entries[kChrs + 3];
alignas(16) unsigned char g_world[sizeof(bb::WorldChrMan)];
bb::WorldChrMan& world() { return *reinterpret_cast<bb::WorldChrMan*>(g_world); }
bb::ChrIns* chr(int i) { return reinterpret_cast<bb::ChrIns*>(g_body[i].ins); }

std::int32_t npc_param_of(int i) { return i == 2 ? -1 : 256000 + i; }
std::uint32_t model_of(int i) { return static_cast<std::uint32_t>(2560 + i); }
float x_of(int i) { return 1.5f * static_cast<float>(i); }
float game_step_of(int i) { return i == 4 ? 5 * kFrame : kFrame; }  // the last one's turn comes every fifth frame

void make_world() {
    std::memset(g_world, 0, sizeof(g_world));
    for (int i = 0; i < kChrs; ++i) {
        Body& b = g_body[i];
        b = Body{};
        b.npc_param[0] = npc_param_of(i);
        put(b.ins, 0, std::uint64_t{i == 2 ? 0x5100000u : 0x5000000u});  // its class
        put(b.ins, 0x08, 0x10004000u + static_cast<std::uint32_t>(i));
        put(b.ins, 0x78, i == 2 ? 0 : -1);
        put(b.ins, 0x88, i == 2 ? 1 : 6);
        put(b.ins, 0x3b0, &b.modules[0]);
        put(b.ins, 0x3c8, i == 2 ? nullptr : &b.npc_param[0]);
        put(b.modules, 0x20, &b.data[0]);
        put(b.modules, 0x68, &b.phys[0]);
        put(b.data, 0xf8, 100 + i);
        put(b.data, 0xfc, 200 + i);
        const std::string name = "c" + std::to_string(model_of(i));
        for (std::size_t k = 0; k < name.size(); ++k) put(b.data, 0x158 + 2 * k, static_cast<char16_t>(name[k]));
        put(b.data, 0x168, std::uint64_t{name.size()});
        put(b.data, 0x170, std::uint64_t{7});
        put(b.phys, 0x1e0, x_of(i)), put(b.phys, 0x1e4, 2.0f), put(b.phys, 0x1e8, -3.0f);
    }
    world().main_player = reinterpret_cast<bb::PlayerIns*>(chr(2));
    // Theirs is the turn, with an entry of nobody's among them; two more lists of one each.
    constexpr int kNobody = kChrs, kWaiting = kChrs + 1, kAway = kChrs + 2;
    const int order[] = {2, 0, kNobody, 1, 3, 4};
    bb::WorldChrManCharacterUpdateEntry* next = nullptr;
    for (int k = std::size(order) - 1; k >= 0; --k) {
        const int i = order[k];
        g_entries[i] = {i == kNobody ? nullptr : chr(i), i == kNobody ? kFrame : game_step_of(i), 0x5a5a5a5a, next};
        next = &g_entries[i];
    }
    g_entries[kWaiting] = {chr(1), kFrame, 0, nullptr};
    g_entries[kAway] = {chr(3), kFrame, 0, nullptr};
    world().full_update_list = {next, &g_entries[4]};
    world().skipped_update_list = {&g_entries[kWaiting], &g_entries[kWaiting]};
    world().other_update_list = {&g_entries[kAway], &g_entries[kAway]};
}

// A frame: the steps as the game gives them, and the callbacks.
void frame() {
    for (int i = 0; i < kChrs; ++i) g_entries[i].delta_time = game_step_of(i);
    if (g_asked.load()) g_fn.load()(&world());
}
bool untouched() {  // but for the steps
    int n = 0;
    for (const auto* e = world().full_update_list.head; e; e = e->next, ++n)
        if (e->_pad0c != 0x5a5a5a5a) return false;
    for (const int i : {kChrs, kChrs + 1, kChrs + 2})
        if (g_entries[i].delta_time != kFrame) return false;
    return n == kChrs + 1 && !g_entries[kChrs].actor;
}
bool as_given() {
    for (int i = 0; i < kChrs; ++i)
        if (g_entries[i].delta_time != game_step_of(i)) return false;
    return untouched();
}
bool same_bits(float a, float b) { return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b); }

// ---- The callbacks ------------------------------------------------------------------

// Who was called with whom: "a2" is the callback a with character 2.
using Said = std::vector<std::string>;
Said g_said;
Said said() {
    Said s;
    s.swap(g_said);
    return s;
}
int who(const BbChrUpdate* u) {
    for (int i = 0; i < kChrs; ++i)
        if (u->chr->ins == chr(i)) return i;
    return -1;
}
struct Seen {
    BbChr chr;
    float step, game_step;
    std::string plugin;
};
std::vector<Seen> g_seen;
void say(BbChrUpdate* u, void* user) {
    CHECK(u->size == sizeof(BbChrUpdate) && u->reserved == 0);
    g_said.push_back(static_cast<const char*>(user) + std::to_string(who(u)));
    g_seen.push_back({*u->chr, u->step, u->game_step, plugin_calls::t_in.plugin ? plugin_calls::t_in.plugin : ""});
}
void halve(BbChrUpdate* u, void* user) {
    say(u, user);
    u->step *= 0.5f;
}
char kA[] = "a", kB[] = "b", kC[] = "c", kD[] = "d";
int add(const char* plugin, BbChrUpdateFn fn, void* user) { return chr_hooks::add(plugin, true, fn, user); }

// How often the log has said `what` since it was asked last (held in memory:
// nobody decides on the log here).
int logged(const char* what) {
    static std::size_t from = 0;
    const std::string all(host_log_detail::g_hold + from, host_log_detail::g_hold_n - from);
    from = host_log_detail::g_hold_n;
    int n = 0;
    for (std::size_t at = 0; (at = all.find(what, at)) != std::string::npos; ++at) ++n;
    return n;
}

// ---- The cases ----------------------------------------------------------------------

void arguments() {
    CHECK(add(nullptr, say, kA) == 1 && add("", say, kA) == 1 && logged("a plugin's name is missing") == 2);
    CHECK(chr_hooks::add("one", false, say, kA) == 1 && logged("BB_PLUGIN_GAMEPLAY") == 1);
    CHECK(add("one", nullptr, kA) == 0 && chr_hooks::add("one", false, nullptr, kA) == 0);  // nothing to take away
    g_ours = false;
    CHECK(add("one", say, kA) == 2 && logged("the game's own") == 1);
    g_ours = true;
    CHECK(!g_asked);
    frame();
    CHECK(said().empty() && as_given());
}

void who_and_when() {
    CHECK(add("one", say, kA) == 0 && g_asked);
    CHECK(add("one", say, kA) == 0);  // again: still one
    frame();
    CHECK((said() == Said{"a2", "a0", "a1", "a3", "a4"}) && as_given());
    CHECK(g_seen.size() == kChrs && plugin_calls::t_in.plugin == nullptr);
    const int order[] = {2, 0, 1, 3, 4};
    for (int k = 0; k < static_cast<int>(g_seen.size()) && k < kChrs; ++k) {
        const int i = order[k];
        const Seen& s = g_seen[static_cast<std::size_t>(k)];
        CHECK(s.chr.ins == chr(i) && s.chr.handle == 0x10004000u + static_cast<std::uint32_t>(i) && s.chr.npc_param == npc_param_of(i));
        CHECK(s.chr.chr_type == (i == 2 ? 0 : -1) && s.chr.team_type == (i == 2 ? 1 : 6) && s.chr.hp == 100 + i && s.chr.max_hp == 200 + i);
        CHECK(s.chr.pos[0] == x_of(i) && s.chr.pos[1] == 2 && s.chr.pos[2] == -3 && s.chr.model == model_of(i));
        CHECK(s.chr.is_player == (i == 2 ? 1 : 0));
        CHECK(s.step == game_step_of(i) && s.game_step == game_step_of(i) && s.plugin == "one");
    }
    g_seen.clear();
    // No player yet: nobody is it.
    world().main_player = nullptr;
    frame();
    for (const Seen& s : g_seen) CHECK(s.chr.is_player == 0);
    CHECK(said().size() == kChrs);
    world().main_player = reinterpret_cast<bb::PlayerIns*>(chr(2));
    CHECK(add("one", nullptr, kA) == 0 && !g_asked);
    frame();
    CHECK(said().empty());
}

void one_after_the_other() {
    CHECK(add("one", halve, kA) == 0 && add("two", say, kB) == 0 && add("two", halve, kB) == 0 && add("one", halve, kC) == 0);
    g_seen.clear();
    frame();
    const Said all = said();
    CHECK(all.size() == 4 * kChrs && (Said(all.begin(), all.begin() + 5) == Said{"a2", "b2", "b2", "c2", "a0"}));
    for (std::size_t n = 0; n < g_seen.size(); ++n) {
        const Seen& s = g_seen[n];
        const float given = s.game_step, left[] = {given, given / 2, given / 2, given / 4};  // before a, b, b and c
        CHECK(given == (n / 4 == 4 ? 5 * kFrame : kFrame) && s.step == left[n % 4]);
    }
    for (int i = 0; i < kChrs; ++i) CHECK(g_entries[i].delta_time == game_step_of(i) / 8);
    CHECK(untouched());
    CHECK(add("two", nullptr, kB) == 0 && g_asked);  // both of that user
    frame();
    CHECK(said().size() == 2 * kChrs && g_entries[0].delta_time == kFrame / 4);
    CHECK(add("two", halve, kA) == 0);  // another plugin's, if as one's own
    frame();
    CHECK(said().size() == 3 * kChrs && g_entries[0].delta_time == kFrame / 8);
    CHECK(add("two", nullptr, kA) == 0);
    frame();
    CHECK(said().size() == 2 * kChrs && g_entries[0].delta_time == kFrame / 4);
    chr_hooks::drop_plugin("two");
    chr_hooks::drop_plugin("one");
    CHECK(!g_asked);
}

float g_leaves = 0;
void leaves(BbChrUpdate* u, void*) {
    u->game_step = 77;  // read by nobody
    if (u->chr->model == model_of(1)) u->step = g_leaves;
}
void what_counts_as_a_step() {
    CHECK(add("one", leaves, nullptr) == 0 && add("two", say, kB) == 0);
    const auto left = [](float step) {
        g_leaves = step;
        g_seen.clear();
        frame();
        said();
        CHECK(untouched() && g_entries[0].delta_time == kFrame && g_entries[2].delta_time == kFrame && g_entries[4].delta_time == 5 * kFrame);
        for (const Seen& s : g_seen) CHECK(s.game_step == (s.chr.ins == chr(4) ? 5 * kFrame : kFrame));
        CHECK(same_bits(g_seen.at(2).step, g_entries[1].delta_time));  // what the next one is given
        return g_entries[1].delta_time;
    };
    CHECK(same_bits(left(0.0f), 0.0f) && same_bits(left(-0.0f), 0.0f) && left(1e-30f) == 1e-30f && left(2.5f) == 2.5f);
    CHECK(logged("not taken") == 0);
    const float inf = std::numeric_limits<float>::infinity();
    CHECK(left(-1e-30f) == kFrame && left(-1.0f) == kFrame && left(inf) == kFrame && left(-inf) == kFrame);
    CHECK(left(std::numeric_limits<float>::quiet_NaN()) == kFrame);
    CHECK(logged("not taken") == 1);
    CHECK(left(kFrame / 2) == kFrame / 2);
    chr_hooks::drop_plugin("one");
    chr_hooks::drop_plugin("two");
}

void on_and_off() {
    CHECK(add("one", halve, kA) == 0 && add("two", halve, kB) == 0);
    chr_hooks::plugin_on("two", false);
    CHECK(g_asked);
    frame();
    CHECK(said().size() == kChrs && g_entries[3].delta_time == kFrame / 2);
    chr_hooks::plugin_on("one", false);
    CHECK(!g_asked);
    CHECK(add("one", say, kC) == 0 && !g_asked);  // while it is off
    chr_hooks::plugin_on("two", true);
    chr_hooks::plugin_on("two", true);
    CHECK(g_asked);
    frame();
    CHECK((said() == Said{"b2", "b0", "b1", "b3", "b4"}));
    chr_hooks::drop_plugin("two");
    CHECK(!g_asked);
    chr_hooks::drop_plugin("one");  // and that it was off is forgotten
    CHECK(add("one", say, kA) == 0 && g_asked);
    chr_hooks::drop_plugin("one");
    CHECK(!g_asked);
}

bool g_throw = true;
void throws(BbChrUpdate* u, void*) {
    g_said.emplace_back("throws");
    u->step = 5;
    if (g_throw) throw std::runtime_error("a plugin's mistake");
}
void a_throw() {
    CHECK(add("one", halve, kA) == 0 && add("one", throws, nullptr) == 0 && add("two", halve, kB) == 0);
    logged("");
    frame();
    CHECK((said() == Said{"a2", "throws", "b2", "a0", "b0", "a1", "b1", "a3", "b3", "a4", "b4"}));
    CHECK(g_entries[2].delta_time == kFrame / 4 && g_entries[0].delta_time == kFrame / 4 && logged("threw: not called again") == 1);
    CHECK(plugin_calls::t_in.plugin == nullptr && g_asked);
    chr_hooks::drop_plugin("two");
    CHECK(add("one", nullptr, kA) == 0 && !g_asked);  // the one that threw is there, but not called
    g_throw = false;
    CHECK(add("one", throws, nullptr) == 0 && g_asked);
    frame();
    CHECK(said().size() == kChrs && g_entries[2].delta_time == 5);
    g_throw = true;
    frame();
    CHECK((said() == Said{"throws"}) && !g_asked && as_given());  // it was the only one
    chr_hooks::drop_plugin("one");
}

void changes(BbChrUpdate* u, void* user) {
    say(u, user);
    CHECK(add("one", nullptr, user) == 0);  // itself
    CHECK(add("two", nullptr, kB) == 0);    // the next one
    CHECK(add("one", say, kD) == 0);        // a new one
    CHECK(std::strcmp(plugin_calls::t_in.plugin, "one") == 0);
}
void from_inside() {
    CHECK(add("one", changes, kA) == 0 && add("two", say, kB) == 0 && add("two", say, kC) == 0);
    frame();
    CHECK((said() == Said{"a2", "c2", "c0", "c1", "c3", "c4"}));
    frame();
    CHECK((said() == Said{"c2", "d2", "c0", "d0", "c1", "d1", "c3", "d3", "c4", "d4"}));
    chr_hooks::drop_plugin("one");
    chr_hooks::drop_plugin("two");
    CHECK(!g_asked);
}

// What the plugin frees once on_chr_update(…, NULL, …) has returned.
struct Life {
    std::atomic<bool> alive{true};
    std::atomic<int> calls{0}, dead{0};
};
void lives(BbChrUpdate*, void* user) {
    Life& l = *static_cast<Life*>(user);
    if (!l.alive.load()) ++l.dead;
    ++l.calls;
    // Long enough that the other thread, which waits for the count, acts in the middle of it.
    for (const auto t0 = std::chrono::steady_clock::now(); std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(30);) {
    }
    if (!l.alive.load()) ++l.dead;
}
void from_another_thread() {
    std::atomic<bool> stop{false};
    std::thread main_loop([&] {
        while (!stop.load()) frame();
    });
    int called = 0, dead = 0;
    static Life life[2000];
    for (Life& l : life) {
        CHECK(add("one", lives, &l) == 0);
        for (int i = 0; i < 10000 && !l.calls.load(); ++i) std::this_thread::yield();
        CHECK(add("one", nullptr, &l) == 0);
        l.alive = false;
        called += l.calls.load() > 0;
    }
    stop = true;
    main_loop.join();
    for (Life& l : life) dead += l.dead.load();
    CHECK(dead == 0 && called > 1000);
    CHECK(!g_asked);
    std::printf("chr_hooks_test: %d of 2000 callbacks called before they were taken away, %d after\n", called, dead);
}

}  // namespace

int main() {
    make_world();
    arguments();
    who_and_when();
    one_after_the_other();
    what_counts_as_a_step();
    on_and_off();
    a_throw();
    from_inside();
    from_another_thread();
    std::printf("chr_hooks_test: %s\n", g_failed ? "FAILED" : "ok");
    return g_failed ? 1 : 0;
}
