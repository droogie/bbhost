// The local player's numbers by name (engine/player_data.h) on a small world made
// here: what a set changes and what it leaves alone, and that it is still there
// after the game's next frames - which count hit points and stamina on the
// character, make both maximums anew from their bases and what runes do to them,
// and copy the lot into the record.
#include "core/elf.h"
#include "engine/addr.h"
#include "engine/player_data.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;
#define CHECK(c)                                                    \
    do {                                                            \
        if (!(c)) {                                                 \
            ++g_failures;                                           \
            std::printf("FAILED line %d: %s\n", __LINE__, #c);      \
        }                                                           \
    } while (0)

template <std::size_t N>
struct Block {
    alignas(16) std::array<std::uint8_t, N> b{};
    std::int32_t i(std::size_t at) const { return get<std::int32_t>(at); }
    float f(std::size_t at) const { return get<float>(at); }
    template <typename T>
    T get(std::size_t at) const {
        T v;
        std::memcpy(&v, b.data() + at, sizeof v);
        return v;
    }
    template <typename T>
    void put(std::size_t at, T v) {
        std::memcpy(b.data() + at, &v, sizeof v);
    }
    bool operator==(const Block&) const = default;
};
std::uint64_t at(void* p) { return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p)); }

// What the runes and effects do now, and whom a set asked about.
GaugeRates g_rates;
std::uint64_t g_asked = 0;

constexpr std::uint64_t kSlots = 0x593b000;  // a stretch of the image that holds both singletons
constexpr std::size_t kGameDataMan = 0x130, kWorldChrMan = 0x3878;

struct World {
    Block<0x4000> slots;
    Block<0x100> manager;
    Block<0x700> record;
    Block<0x80> world;
    Block<0x400> chr;
    Block<0x100> modules;
    Block<0x208> data;

    // A hunter of 800 hit points and 100 stamina, somewhat the worse for wear.
    World() {
        slots.put(kGameDataMan, at(&manager));
        slots.put(kWorldChrMan, at(&world));
        manager.put(8, at(&record));
        world.put(0x60, at(&chr));
        chr.put(0x3b0, at(&modules));
        modules.put(0x20, at(&data));
        for (std::size_t k = 0; k < data.b.size(); ++k) data.b[k] = static_cast<std::uint8_t>(k * 7 + 1);
        for (std::size_t k = 0; k < record.b.size(); ++k) record.b[k] = static_cast<std::uint8_t>(k * 5 + 3);
        const auto put3 = [&](std::size_t in_data, std::size_t in_record, std::int32_t v, std::int32_t most) {
            for (const auto& [k, x] : {std::pair<std::size_t, std::int32_t>{0, v}, {4, most}, {8, most}}) data.put(in_data + k, x), record.put(in_record + k, x);
        };
        put3(0xf8, 0x14, 500, 800);
        data.put(0x104, 800);
        put3(0x134, 0x30, 60, 100);
        data.put(0x108, 120.0f);  // to win back by hitting
        data.put(0x10c, 90.0f);
        data.put(0x120, 110.0f);
        record.put(0x90, 42);  // level
        record.put(0x94, 1000);
    }

    // What the game does in a frame: sub_1e0d7d0 and sub_1e572e0 with what runes
    // and effects do to a maximum, then the record's copy (sub_1cf7880).
    void frame() {
        if (data.i(0xf8) > 0) {
            const float base = static_cast<float>(data.i(0x100));
            const std::int32_t most = std::max(cut(base * g_rates.hp), 1), made = cut(base * g_rates.hp_given);
            std::int32_t hp = std::clamp(data.i(0xf8), 0, most);
            if (const std::int32_t more = made - data.i(0x104); more > 0) hp = std::min(hp + more, most);
            data.put(0xf8, hp);
            data.put(0xfc, most);
            data.put(0x104, made);
            const std::int32_t was = data.i(0x138), now = cut(static_cast<float>(data.i(0x13c)) * g_rates.stamina);
            std::int32_t st = data.i(0x134) < -100 ? -100 : std::min(data.i(0x134), now);
            if (was > now) st = std::clamp(st + was - now, -50, std::max(now, -50));
            data.put(0x134, st);
            data.put(0x138, now);
        }
        for (const auto& [d, r] : {std::pair<std::size_t, std::size_t>{0xf8, 0x14}, {0x134, 0x30}}) {
            record.put(r, std::min(record.i(r + 4), data.i(d)));
            record.put(r + 4, data.i(d + 4));
        }
    }
    void frames(int n) {
        while (n-- > 0) frame();
    }
    // (vcvttss2si: what doesn't fit is the lowest number there is.)
    static std::int32_t cut(float v) { return v < 2147483648.0f ? static_cast<std::int32_t>(v) : std::numeric_limits<std::int32_t>::min(); }
    void nobody_there() { world.put(0x60, std::uint64_t{0}); }
};

void enter(World& w, const char* sha = kEboot109Sha256) {
    ElfImage image;
    image.sha256 = sha;
    image.mem.slide = at(&w.slots) - (kSlots - kPreferredGuestSlide);
    player_data_install(&image, [](std::uint64_t chr) {
        g_asked = chr;
        return g_rates;
    });
}
std::int64_t get(const char* name) {
    std::int64_t v = -12345;
    CHECK(player_stat_get(name, &v));
    return v;
}
// Everything of `now` but these words is as in `was`.
template <std::size_t N>
bool but_for(const Block<N>& now, Block<N> was, std::initializer_list<std::size_t> words) {
    for (const std::size_t k : words) was.put(k, now.i(k));
    return now == was;
}

void names() {
    World w;
    enter(w);
    CHECK(!player_stat_get("no such stat", nullptr) && !player_stat_set("no such stat", 1));
    CHECK(!player_stat_get(nullptr, nullptr) && !player_stat_set(nullptr, 1));
    CHECK(get("hp") == 500 && get("max_hp") == 800 && get("stamina") == 60 && get("max_stamina") == 100 && get("level") == 42);
    const Block<0x208> data = w.data;
    const Block<0x700> record = w.record;
    CHECK(player_stat_set("echoes", 999) && w.record.i(0x94) == 999);
    CHECK(w.data == data && but_for(w.record, record, {0x94}));
    CHECK(player_stat_set("deaths", 7) && w.manager.i(0x88) == 7 && get("deaths") == 7);

    World title;  // the save's record is there, the hunter isn't
    title.nobody_there();
    enter(title);
    const Block<0x700> save = title.record;
    CHECK(player_stat_set("hp", 300) && title.record.i(0x14) == 300 && but_for(title.record, save, {0x14}));
    CHECK(!player_stat_set("max_hp", 300) && !player_stat_set("max_stamina", 300) && but_for(title.record, save, {0x14}));
    CHECK(get("max_hp") == 800);

    title.manager.put(8, std::uint64_t{0});
    CHECK(!player_stat_get("hp", nullptr) && !player_stat_set("hp", 1) && !player_stat_set("echoes", 1));
    World other;
    enter(other, "another build");
    CHECK(!player_stat_get("hp", nullptr) && !player_stat_set("hp", 1) && other.data.i(0xf8) == 500);
}

void counts() {
    World w;
    enter(w);
    const Block<0x208> data = w.data;
    const Block<0x700> record = w.record;
    const auto set = [&](const char* name, std::int64_t v) {
        CHECK(player_stat_set(name, v));
        const std::int64_t at_once = get(name);
        w.frames(3);
        CHECK(get(name) == at_once);
        return at_once;
    };
    CHECK(set("hp", 650) == 650 && w.data.i(0xf8) == 650);
    CHECK(w.data.f(0x108) == 120 && w.data.f(0x10c) == 90 && w.data.f(0x120) == 110);  // 150 are missing: all of it fits
    CHECK(set("stamina", 33) == 33 && w.data.i(0x134) == 33);
    CHECK(but_for(w.data, data, {0xf8, 0x134}) && but_for(w.record, record, {0x14, 0x30}));
    CHECK(set("hp", 700) == 700);
    CHECK(w.data.f(0x108) == 100 && w.data.f(0x10c) == 90 && w.data.f(0x120) == 100);  // no more to win back than is missing
    CHECK(set("hp", 720) == 720);
    CHECK(w.data.f(0x108) == 80 && w.data.f(0x10c) == 80 && w.data.f(0x120) == 80);
    CHECK(set("hp", 801) == 800 && w.data.f(0x108) == 0);
    CHECK(set("hp", std::numeric_limits<std::int32_t>::max()) == 800 && set("hp", std::numeric_limits<std::int64_t>::max()) == 800);
    CHECK(set("hp", 1) == 1 && w.data.f(0x108) == 0);
    w.data.put(0x10c, -3.0f);
    w.data.put(0x108, 50.0f);
    CHECK(set("hp", 2) == 2 && w.data.f(0x108) == 50 && w.data.f(0x10c) == 0);
    w.data.put(0x10c, 70.0f);  // neither part is more than the whole
    w.data.put(0x120, 60.0f);
    CHECK(set("hp", 3) == 3 && w.data.f(0x108) == 50 && w.data.f(0x10c) == 50 && w.data.f(0x120) == 50);
    CHECK(set("stamina", 101) == 100 && set("stamina", -1) == -1 && set("stamina", -50) == -50 && set("stamina", -51) == -50);
    CHECK(set("stamina", std::numeric_limits<std::int64_t>::min()) == -50);
    CHECK(w.data.f(0x108) == 50);  // (stamina has nothing to win back)
    CHECK(set("hp", -1) == 0 && set("hp", 0) == 0);
}

void maximums() {
    // Without runes a maximum is its base, and comes out to the point.
    for (const auto& [name, value, most, record] : {std::tuple<const char*, std::size_t, const char*, std::size_t>{"hp", 0xf8, "max_hp", 0x14}, {"stamina", 0x134, "max_stamina", 0x30}}) {
        World w;
        enter(w);
        const Block<0x208> data = w.data;
        const Block<0x700> save = w.record;
        const std::int64_t before = get(name);
        CHECK(player_stat_set(most, 40) && g_asked == at(&w.chr));
        CHECK(get(most) == 40 && get(name) == 40 && w.data.i(value + 4) == 40 && w.data.i(value + 8) == 40);
        w.frames(5);
        CHECK(get(most) == 40 && get(name) == 40);
        CHECK(w.record.i(record + 8) == save.i(record + 8));  // the save keeps the hunter's own
        CHECK(player_stat_set(name, 90) && get(name) == 40);
        CHECK(player_stat_set(most, 0) && get(most) == 1 && get(name) == 1);
        w.frame();
        CHECK(get(most) == 1);
        CHECK(player_stat_set(most, 1500) && get(most) == 1500);
        w.frames(5);
        CHECK(get(most) == 1500 && player_stat_set(name, 1400) && get(name) == 1400);
        CHECK(before > 40 && but_for(w.data, data, {0xf8, 0xfc, 0x100, 0x104, 0x108, 0x10c, 0x120, 0x134, 0x138, 0x13c}));
    }
    // More hit points at the top are more of them now, as with a rune; and what is set after it stays.
    World w;
    enter(w);
    CHECK(player_stat_set("max_hp", 1000) && get("hp") == 700);
    w.frames(3);
    CHECK(get("max_hp") == 1000 && get("hp") == 700);
    CHECK(player_stat_set("max_hp", 2000) && player_stat_set("hp", 300));
    w.frames(3);
    CHECK(get("max_hp") == 2000 && get("hp") == 300);
    // Far in debt after a swing, a new maximum leaves the stamina where it is.
    w.data.put(0x134, -80);
    CHECK(player_stat_set("max_stamina", 200) && w.data.i(0x134) == -80);
    // The dead stay dead.
    w.data.put(0xf8, 0);
    CHECK(player_stat_set("max_hp", 3000) && w.data.i(0xf8) == 0);
}

// With runes and effects on - some give the hit points they add to the maximum, some
// don't - a maximum comes out as asked, or where a point of the base is more than one
// of the maximum, as the next the game can make; and the frame after a set finds
// nothing left to do.
void runes() {
    struct Now {
        std::int32_t v[4], s[3];
        bool operator==(const Now&) const = default;
    };
    const auto now = [](const World& w) {
        return Now{{w.data.i(0xf8), w.data.i(0xfc), w.data.i(0x100), w.data.i(0x104)}, {w.data.i(0x134), w.data.i(0x138), w.data.i(0x13c)}};
    };
    const auto least = [](std::int32_t base, float rate, std::int64_t want) { return base == 1 || World::cut(static_cast<float>(base - 1) * rate) < want; };
    for (const GaugeRates& on : {GaugeRates{1, 1, 1}, {1.05f, 1.05f, 1.1f}, {1.15f, 1, 1.15f}, {1.15f, 1.15f, 1.2f}, {1.2f, 1, 1}, {1.2f, 1.2f, 1.05f}, {1.32f, 1.1f, 0.8f}, {0.7f, 0.7f, 3.0f},
                                 {0.7f, 1, 1.32f}, {0.5f, 3.0f, 0.01f}, {0.01f, 0.01f, 0.5f}, {3.0f, 3.0f, 0.7f}, {17.5f, 1, 17.5f}}) {
        for (const std::int64_t want : {1, 2, 23, 40, 300, 511, 799, 800, 1001, 1219, 1226, 5000, 123457}) {
            World w;
            enter(w);
            g_rates = on;
            w.frames(2);
            const World before = w;
            CHECK(player_stat_set("max_hp", want) && player_stat_set("max_stamina", want));
            const Now set = now(w);
            CHECK(get("max_hp") == set.v[1] && get("max_stamina") == set.s[1] && get("hp") == set.v[0] && get("stamina") == set.s[0]);
            CHECK(set.v[1] >= want && set.v[1] - want < std::max(std::ceil(on.hp), 1.0f) && set.s[1] >= want && set.s[1] - want < std::max(std::ceil(on.stamina), 1.0f));
            CHECK(least(set.v[2], on.hp, want) && least(set.s[2], on.stamina, want));
            w.frame();
            CHECK(now(w) == set);
            // Only the base changed, the game comes to the same hit points.
            World game = before;
            game.manager.put(8, at(&game.record)), game.world.put(0x60, at(&game.chr));
            game.data.put(0x100, set.v[2]);
            game.frame();
            const Now theirs = now(game);
            CHECK(std::equal(theirs.v, theirs.v + 4, set.v));
            // Said again it is the same, and from 1 the way back is the same as from anywhere.
            CHECK(player_stat_set("max_hp", want) && player_stat_set("max_stamina", want) && now(w) == set);
            CHECK(player_stat_set("max_hp", 1) && player_stat_set("max_stamina", 1));
            w.frames(2);
            CHECK(least(w.data.i(0x100), on.hp, 1) && least(w.data.i(0x13c), on.stamina, 1));
            CHECK(player_stat_set("max_hp", want) && player_stat_set("max_stamina", want) && w.data.i(0xfc) == set.v[1] && w.data.i(0x138) == set.s[1]);
            // The rune comes off: the maximum goes with it, as the hunter's own does.
            g_rates = {};
            w.frames(2);
            CHECK(get("max_hp") == set.v[2] && get("max_stamina") == set.s[2]);
        }
        // As much as there is: the game still makes a maximum of it.
        for (const std::int64_t want : {std::int64_t{999'999'999}, std::int64_t{std::numeric_limits<std::int32_t>::max()}, std::numeric_limits<std::int64_t>::max()}) {
            World w;
            enter(w);
            g_rates = on;
            CHECK(player_stat_set("max_hp", want) && w.data.i(0x104) > 0 && player_stat_set("max_stamina", want) && player_stat_set("hp", want));
            const std::int64_t hp = get("max_hp"), stamina = get("max_stamina");
            CHECK(static_cast<double>(hp) >= 999'999'900.0 * std::min(on.hp, 1.0f) && static_cast<double>(stamina) >= 999'999'900.0 * std::min(on.stamina, 1.0f));
            w.frames(3);
            CHECK(get("max_hp") == hp && get("max_stamina") == stamina && get("hp") >= hp - 64);
        }
    }
    // A rate that is none counts as 1.
    for (const float odd : {0.0f, -1.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        World w;
        enter(w);
        g_rates = {odd, odd, odd};
        CHECK(player_stat_set("max_hp", 600) && player_stat_set("max_stamina", 90) && w.data.i(0x100) == 600 && w.data.i(0x104) == 600 && w.data.i(0x13c) == 90);
    }
    g_rates = {};
}

}  // namespace

int main() {
    names();
    counts();
    maximums();
    runes();
    if (g_failures) {
        std::printf("player_data_test: %d failed\n", g_failures);
        return 1;
    }
    std::printf("player_data_test: ok\n");
    return 0;
}
