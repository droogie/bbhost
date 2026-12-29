// The scene renderer's switches that settings turn (engine/renderer_switches.h),
// on renderers made up here: the bytes the game keeps them in, its set-up's
// and its constructor's writes, the debug menu's.
//   - With the settings as they come a view holds the water interaction off
//     and writes nothing else.
//   - Off, a switch is 0 in every view, whatever turned it on in between.
//   - On again, each renderer has it back as the game gives it - by its
//     capabilities, no shadows of dynamic lights in a half-size one - once:
//     what the debug menu sets after that stays. After twenty loading screens
//     with it off too, each of which made a renderer of its own.
//   - The reflections, which the game never turns on, are on where their
//     targets and the small depths were made, and nowhere else.
//   - Settings, set-ups, constructions, the debug menu and views in any order
//     do what a plain model of the above does, and nothing but the four bytes
//     is ever written.
//   - A setting turned while the render thread draws is never lost.
#include "engine/renderer_switches.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>

using namespace renderer_switches;

namespace {
int g_failures = 0;
#define CHECK(x)                                                         \
    do {                                                                 \
        if (!(x)) {                                                      \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            ++g_failures;                                                \
        }                                                                \
    } while (0)

constexpr std::size_t kSize = 0x2c00;
constexpr std::size_t kSeaWave = 0x297b;  // a switch beside them that stays the game's
// The capabilities of the renderers seen in the game: the world's, a menu's,
// and the half- and full-size ones a renderer makes beside itself.
constexpr std::uint64_t kWorld = 0x1d1fe1f, kMenu = 0x22dd1f6, kHalf = 0x3200, kFull = 0x200;

struct Renderer {
    std::vector<std::uint8_t> bytes = std::vector<std::uint8_t>(kSize);
    std::uint8_t* at() { return bytes.data(); }
    std::uint8_t& sw(Switch s) { return bytes[kPlaces[s].at]; }
    void put(std::size_t at, const void* v, std::size_t n) { std::memcpy(bytes.data() + at, v, n); }

    // sub_26c1050, the constructor, and sub_26c39f0, the set-up.
    void construct(std::uint64_t capabilities, bool depths = true) {
        std::fill(bytes.begin(), bytes.end(), std::uint8_t{0xcd});
        const std::uint8_t* none = nullptr;
        put(kHalfSizeOne, &none, sizeof(none));
        put(kMaker, &none, sizeof(none));
        put(kCapabilitiesAt, &capabilities, sizeof(capabilities));
        std::memset(at() + 0x2968, 1, 7);
        std::memset(at() + 0x296f, 0, 0x2980 - 0x296f);
        set_up(depths);
    }
    void set_up(bool depths = true) {
        std::uint64_t capabilities = 0;
        std::memcpy(&capabilities, at() + kCapabilitiesAt, sizeof(capabilities));
        bytes[kSmallDepthsMade] = depths && (capabilities & 0x40081e8);
        if (capabilities & 0x400000) sw(kSkinLighting) = 1;
        if (capabilities & 0x10000) sw(kWaterInteraction) = 1;
        if (capabilities & 0x800000) bytes[kSeaWave] = 1;
    }
    // The end of its maker's set-up.
    void half_of(Renderer& maker) {
        const std::uint8_t *m = maker.at(), *self = at();
        maker.put(kHalfSizeOne, &self, sizeof(self));
        put(kMaker, &m, sizeof(m));
        sw(kLightShadows) = 0;
    }
    void full_of(Renderer& maker) {
        const std::uint8_t* m = maker.at();
        put(kMaker, &m, sizeof(m));
    }
};

struct Settings {
    bool on[kSwitches] = {true, false, true, false};  // as they come
    void give(Switches& s) const { s.want(on); }
};

void as_they_come() {
    Switches s;
    Settings set;
    Renderer world, half, full, menu;
    world.construct(kWorld);
    half.construct(kHalf);
    half.half_of(world);
    full.construct(kFull);
    full.full_of(world);
    menu.construct(kMenu);
    CHECK(world.sw(kWaterInteraction) == 1 && menu.sw(kWaterInteraction) == 1);
    // Before the settings are read, and after.
    for (int round = 0; round < 2; ++round) {
        for (Renderer* r : {&world, &half, &full, &menu}) {
            std::vector<std::uint8_t> want = r->bytes;
            want[kPlaces[kWaterInteraction].at] = 0;
            s.view(r->at());
            CHECK(r->bytes == want);
        }
        set.give(s);
    }
    CHECK(world.sw(kSkinLighting) == 1 && world.sw(kWaterInteraction) == 0 && world.bytes[kSeaWave] == 1);
    CHECK(world.sw(kReflections) == 0 && world.sw(kLightShadows) == 1 && half.sw(kLightShadows) == 0 && full.sw(kLightShadows) == 1);
    // The debug menu's changes stay, but to the two that are off.
    for (unsigned i = 0; i < kSwitches; ++i) {
        const Switch k = static_cast<Switch>(i);
        world.sw(k) ^= 1;
        const std::uint8_t menus = world.sw(k);
        s.view(world.at());
        CHECK(world.sw(k) == (k == kReflections || k == kWaterInteraction ? 0 : menus));
    }
}

void off_and_on(Switch k) {
    Switches s;
    Settings set;
    Renderer world, half, full, menu, bare;
    world.construct(kWorld);
    half.construct(kHalf);
    half.half_of(world);
    full.construct(kFull);
    full.full_of(world);
    menu.construct(kMenu);
    bare.construct(kWorld, false);  // everything but the small depths
    const std::vector<Renderer*> all = {&world, &half, &full, &menu, &bare};
    set.on[k] = false;
    set.give(s);
    for (Renderer* r : all) {
        for (int i = 0; i < 3; ++i) {
            s.view(r->at());
            CHECK(r->sw(k) == 0);
            r->set_up(r != &bare);  // a resolution change
        }
        r->sw(k) = 1;  // the debug menu
        s.view(r->at());
        CHECK(r->sw(k) == 0);
    }
    set.on[k] = true;
    set.give(s);
    // The game's own values, written out: the water interaction is a menu's too,
    // the skin and the reflections the world's alone.
    const auto expected = [&](Renderer* r) -> int {
        switch (k) {
            case kSkinLighting: return r == &world || r == &bare;
            case kWaterInteraction: return r == &world || r == &bare || r == &menu;
            case kReflections: return r == &world;
            default: return r != &half;
        }
    };
    for (Renderer* r : all) {
        std::vector<std::uint8_t> before = r->bytes;
        s.view(r->at());
        CHECK(r->sw(k) == expected(r));
        before[kPlaces[k].at] = r->sw(k);
        CHECK(r->bytes == before);  // that byte and no other
        r->sw(k) ^= 1;              // the debug menu, which it leaves
        before[kPlaces[k].at] ^= 1;
        s.view(r->at());
        CHECK(r->bytes == before);
    }
}

// The options file's settings are there before the first view.
void from_the_start() {
    Switches s;
    Settings set;
    set.on[kReflections] = true;
    set.on[kSkinLighting] = false;
    set.give(s);
    Renderer world, bare, menu;
    world.construct(kWorld);
    bare.construct(kWorld, false);
    menu.construct(kMenu);
    for (Renderer* r : {&world, &bare, &menu}) s.view(r->at());
    CHECK(world.sw(kReflections) == 1 && bare.sw(kReflections) == 0 && menu.sw(kReflections) == 0);
    CHECK(world.sw(kSkinLighting) == 0 && bare.sw(kSkinLighting) == 0);
}

void many_loading_screens(Switch k) {
    Switches s;
    Settings set;
    set.on[k] = false;
    set.give(s);
    std::vector<std::unique_ptr<Renderer>> made;
    for (int i = 0; i < 20; ++i) {
        made.push_back(std::make_unique<Renderer>());
        made.back()->construct(kWorld);
        s.made(made.back()->at());
        s.view(made.back()->at());
    }
    set.on[k] = true;
    set.give(s);
    s.view(made.back()->at());
    CHECK(made.back()->sw(k) == 1);
    // One where the last one stood: the reflections are given again, the
    // others are the constructor's and the set-up's.
    made.back()->construct(kWorld);
    s.made(made.back()->at());
    s.view(made.back()->at());
    CHECK(made.back()->sw(k) == 1);
}

// Any order of what happens, against the rules written plainly: a renderer's
// `owed` says a switch was turned on since its last view or its construction.
void any_order(unsigned seed) {
    std::mt19937 rng(seed);
    const auto pick = [&](unsigned n) { return rng() % n; };
    Switches s;
    Settings set;
    set.give(s);
    constexpr int kRenderers = 10;
    constexpr std::uint64_t kCapabilities[] = {kWorld, kMenu, kFull, 0x3e1fe1f, 0x400800, 0xc08808};
    Renderer r[kRenderers];
    bool owed[kRenderers][kSwitches] = {};
    bool ever[kSwitches] = {};  // turned on by a setting at least once
    const auto construct = [&](int i) {
        r[i].construct(kCapabilities[pick(std::size(kCapabilities))], pick(4) != 0);
        if (i & 1) {
            if (pick(2)) r[i].half_of(r[i - 1]);
            else r[i].full_of(r[i - 1]);
        }
        s.made(r[i].at());
        for (unsigned k = 0; k < kSwitches; ++k) owed[i][k] = ever[k];
    };
    for (int i = 0; i < kRenderers; ++i) construct(i);
    for (int step = 0; step < 20000; ++step) {
        const int i = static_cast<int>(pick(kRenderers));
        const Switch k = static_cast<Switch>(pick(kSwitches));
        switch (pick(12)) {
            case 0:
                set.on[k] = !set.on[k];
                set.give(s);
                if (set.on[k]) {
                    ever[k] = true;
                    for (auto& o : owed) o[k] = true;
                }
                break;
            case 1: set.give(s); break;  // another setting changed
            case 2: r[i].set_up(pick(4) != 0); break;
            case 3:
                if (pick(8) == 0) {
                    // The maker first: its children go with it.
                    construct(i & ~1);
                    construct(i | 1);
                }
                break;
            case 4: r[i].sw(k) ^= 1; break;  // the debug menu
            default: {
                std::vector<std::uint8_t> want = r[i].bytes;
                std::uint64_t capabilities = 0;
                std::memcpy(&capabilities, r[i].at() + kCapabilitiesAt, sizeof(capabilities));
                const std::uint8_t *maker = nullptr, *half = nullptr;
                std::memcpy(&maker, r[i].at() + kMaker, sizeof(maker));
                if (maker) std::memcpy(&half, maker + kHalfSizeOne, sizeof(half));
                const std::uint8_t game[kSwitches] = {(capabilities & 0x400000) != 0, (capabilities & 0x800) && r[i].bytes[0x296f],
                                                      half != r[i].at(), (capabilities & 0x10000) != 0};
                constexpr std::size_t at[kSwitches] = {0x2975, 0x2974, 0x296e, 0x2977};
                for (unsigned n = 0; n < kSwitches; ++n) {
                    if (!set.on[n]) want[at[n]] = 0;
                    else if (owed[i][n]) want[at[n]] = game[n];
                    if (set.on[n]) owed[i][n] = false;
                }
                s.view(r[i].at());
                if (r[i].bytes != want) {
                    CHECK(!"a view that differs from the model");
                    return;
                }
            }
        }
    }
}

// The settings' thread against the render thread: whatever the last change
// said is what the views after it have.
void two_threads() {
    for (int round = 0; round < 200; ++round) {
        Switches s;
        Renderer world;
        world.construct(kWorld);
        std::atomic<bool> stop{false};
        std::thread draws([&] {
            while (!stop.load(std::memory_order_acquire)) s.view(world.at());
        });
        Settings set;
        for (int i = 0; i < 50; ++i) {
            for (bool& on : set.on) on = !on;
            set.give(s);
        }
        const bool last = round & 1;
        for (bool& on : set.on) on = last;
        set.give(s);
        stop.store(true, std::memory_order_release);
        draws.join();
        s.view(world.at());
        for (unsigned k = 0; k < kSwitches; ++k) CHECK(world.sw(static_cast<Switch>(k)) == last);
    }
}
}  // namespace

int main() {
    as_they_come();
    from_the_start();
    for (unsigned k = 0; k < kSwitches; ++k) {
        off_and_on(static_cast<Switch>(k));
        many_loading_screens(static_cast<Switch>(k));
    }
    for (unsigned seed = 1; seed <= 40; ++seed) any_order(seed);
    two_threads();
    std::printf("renderer_switches_test: %s\n", g_failures ? "FAILED" : "ok");
    return g_failures ? 1 : 0;
}
