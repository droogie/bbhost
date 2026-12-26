#include "engine/player_data.h"

#include "core/elf.h"
#include "core/portable.h"
#include "engine/addr.h"
#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

constexpr std::uint64_t kGameDataMan = 0x593b130;  // GameDataMan*; the local record at +0x08
constexpr std::uint64_t kWorldChrMan = 0x593e878;  // WorldChrMan*; the player's ChrIns at +0x60

struct Stat {
    const char* name;
    bool manager;  // GameDataMan's own field, else the local player's record
    std::uint32_t offset;
    bool is_signed;
};
// The record: GameDataManPlayerRecord, 32-bit. The manager's counters (from
// the saturating add helpers 0x18eb5c0..0x18eb660 and the save reader):
// unsigned 32-bit but ClearCount.
constexpr Stat kStats[] = {
    {"hp", false, 0x14, true},          {"max_hp", false, 0x18, true},   {"stamina", false, 0x30, true},
    {"max_stamina", false, 0x34, true}, {"vitality", false, 0x40, true}, {"endurance", false, 0x48, true},
    {"strength", false, 0x58, true},    {"skill", false, 0x60, true},    {"bloodtinge", false, 0x68, true},
    {"arcane", false, 0x70, true},      {"insight", false, 0x84, true},  {"level", false, 0x90, true},
    {"echoes", false, 0x94, true},
    {"ng_cycle", true, 0x68, true},     {"coop_helps", true, 0x78, false}, {"invader_kills", true, 0x7c, false},
    {"true_deaths", true, 0x84, false}, {"deaths", true, 0x88, false},     {"play_time_ms", true, 0x94, false},
};

// Hit points and stamina are the character's. Its data module counts them, each
// with its maximum behind it and behind that the base the maximum is made from,
// every frame, with what the runes and effects do to it (sub_1e572e0). The record
// has the same three, and gets a copy of the first two every frame (sub_1cf7880).
// Behind the hit points' three is what the effects that give hit points too made
// of the base: what that rose by since the last frame is added to the count.
struct Gauge {
    const char *name, *most;
    std::uint32_t module, record;
    std::int32_t least;
};
constexpr Gauge kGauges[] = {{"hp", "max_hp", 0xf8, 0x14, 0}, {"stamina", "max_stamina", 0x134, 0x30, -50}};

// No maximum above: the game makes them in floats, and one that no longer fits its
// 32 bits comes out as 1.
constexpr float kHighest = 1e9f;

std::uint64_t g_slide = 0;
bool g_ok = false, g_said = false;
GaugeRates (*g_rates)(std::uint64_t chr) = nullptr;

void* host(std::uint64_t at) { return reinterpret_cast<void*>(static_cast<std::uintptr_t>(at)); }
// The pointer that lies at `at`; 0 where there is none.
std::uint64_t follow(std::uint64_t at) {
    std::uint64_t p = 0;
    return host_read_safe(host(at), &p, 8) ? p : 0;
}

std::uint64_t manager() { return g_ok ? follow(g_slide + (kGameDataMan - kPreferredGuestSlide)) : 0; }

std::uint64_t record() {
    const std::uint64_t man = manager();
    return man ? follow(man + 8) : 0;
}

// The player in the world, and its data module; 0 where nobody is in one.
std::uint64_t player() {
    const std::uint64_t man = follow(g_slide + (kWorldChrMan - kPreferredGuestSlide));
    return man ? follow(man + 0x60) : 0;
}
std::uint64_t data_module() {
    std::uint64_t p = player();
    for (const std::uint32_t next : {0x3b0u, 0x20u}) p = p ? follow(p + next) : 0;
    return p;
}

// Where a stat lives, or 0 when no character is loaded (the manager's
// counters are read only while there is a record, so both mean the same).
std::uint64_t base_of(const Stat& s) {
    const std::uint64_t rec = record();
    return rec ? (s.manager ? manager() : rec) : 0;
}

const Stat* find(const char* name) {
    if (!name) return nullptr;
    for (const Stat& s : kStats) {
        if (std::strcmp(s.name, name) == 0) return &s;
    }
    return nullptr;
}

// The float at `at`, kept from 0 to `room`.
float fit(std::uint64_t at, float room) {
    float v = 0;
    std::memcpy(&v, host(at), sizeof(v));
    v = v > 0 ? std::min(v, room) : 0;
    std::memcpy(host(at), &v, sizeof(v));
    return v;
}

// What the game makes of a base (sub_1e0d7d0, sub_1e572e0).
std::int32_t made_of(std::int32_t base, float rate) { return static_cast<std::int32_t>(std::min(static_cast<float>(base) * rate, kHighest)); }

// The least base the game makes `most` of - or the next it can, where a point of the
// base is more than one of the maximum.
std::int32_t base_for(std::int32_t most, float rate) {
    const auto b = static_cast<std::int32_t>(std::min<double>(std::ceil(static_cast<double>(most) / rate), kHighest));
    return made_of(b - 1, rate) >= most ? b - 1 : b;  // (its product is rounded to a float)
}

// As the game's own setters keep them (sub_1e0d470, sub_1cd5b80, sub_1cd5c90,
// sub_1cd5d20): nothing over its maximum, no maximum of 0, and no more to win back
// by hitting than is missing. The base goes along with the maximum, or the next
// frame makes the old one again; the record's does not, which the save keeps. What
// the game would do about the new base in its next frame is done here, so that a
// count set after the maximum stays as it was set.
bool set_gauge(const Gauge& g, bool most, std::int64_t value, std::uint64_t module, std::uint64_t rec) {
    const bool hp = &g == &kGauges[0];
    std::int32_t v[4];  // the count, its maximum, the base; behind the hit points' what the base came to
    const std::size_t words = hp ? sizeof(v) : 3 * sizeof(v[0]);
    if (!host_read_safe(host(module + g.module), v, words)) return false;
    if (most) {
        GaugeRates r = g_rates(player());
        for (float* rate : {&r.hp, &r.hp_given, &r.stamina}) {
            if (!(*rate > 0 && std::isfinite(*rate))) *rate = 1;
        }
        const float rate = hp ? r.hp : r.stamina;
        v[2] = base_for(static_cast<std::int32_t>(std::clamp<std::int64_t>(value, 1, static_cast<std::int64_t>(kHighest))), rate);
        v[1] = made_of(v[2], rate);
        if (hp) {
            const std::int32_t was = v[3];
            v[3] = made_of(v[2], r.hp_given);
            if (v[0] > 0 && v[3] > was) v[0] += v[3] - was;
        }
        v[0] = std::min(v[0], v[1]);
    } else {
        v[0] = static_cast<std::int32_t>(std::min<std::int64_t>(std::max<std::int64_t>(value, g.least), v[1]));
    }
    std::memcpy(host(module + g.module), v, words);
    std::memcpy(host(rec + g.record), v, 2 * sizeof(v[0]));  // (as the next frame will: who asks before it gets what was set)
    if (hp) {
        const float all = fit(module + 0x108, static_cast<float>(v[1] - v[0]));
        fit(module + 0x10c, all);
        fit(module + 0x120, all);
    }
    return true;
}

}  // namespace

void player_data_install(ElfImage* image, GaugeRates (*rates)(std::uint64_t chr)) {
    g_slide = image->mem.slide;
    g_rates = rates;
    g_ok = image->sha256 == kEboot109Sha256;
}

bool player_stat_get(const char* name, std::int64_t* value) {
    const Stat* s = find(name);
    const std::uint64_t base = s ? base_of(*s) : 0;
    std::uint32_t v = 0;
    if (!base || !host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(base + s->offset)), &v, 4)) return false;
    if (value) *value = s->is_signed ? static_cast<std::int64_t>(static_cast<std::int32_t>(v)) : static_cast<std::int64_t>(v);
    return true;
}

bool player_stat_set(const char* name, std::int64_t value) {
    const Stat* s = find(name);
    const std::uint64_t base = s ? base_of(*s) : 0;
    if (!base) return false;
    const std::uint64_t module = data_module();
    for (const Gauge& g : kGauges) {
        const bool most = std::strcmp(name, g.most) == 0;
        if (most && !module) return false;  // (a character that comes into the world makes its own)
        if (module && (most || std::strcmp(name, g.name) == 0)) return set_gauge(g, most, value, module, base);
    }
    const std::uint32_t v = static_cast<std::uint32_t>(value);
    std::memcpy(host(base + s->offset), &v, sizeof(v));
    return true;
}

bool player_origin(int* origin) {
    const std::uint64_t rec = record();
    std::uint8_t v = 0;
    if (!rec || !host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(rec + 0xce)), &v, 1)) return false;
    if (origin) *origin = v;
    return true;
}

// The game's own HUD option: the byte at +9 of GameDataMan's game options
// (+0x48), 1 shown and 0 hidden, which the in-game HUD's update reads before
// it draws (sub_1ffb2a0 and its neighbours: cmp byte [options + 9], 0). A
// plugin's HUD shown (plugin API 29's hud_hide with -1) sets it to 1 while it
// asks, and the player's own value is put back when it stops.
void player_hud_option_hold(int want) {
    static int saved = -1;           // the player's value while it is held
    static std::uint64_t held_at = 0;
    const bool held = want == 0 || want == 1;
    if (!held && saved < 0) return;  // nothing asked, nothing to put back
    const std::uint64_t man = manager();
    std::uint64_t options = 0;
    if (!man || !host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(man + 0x48)), &options, 8)) options = 0;
    const std::uint64_t at = options ? options + 9 : 0;
    std::uint8_t v = 0;
    const bool readable = at && host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(at)), &v, 1);
    if (held && readable) {
        if (saved < 0 || held_at != at) {
            saved = v;
            held_at = at;
            host_log("player data: the game's HUD option %s for a plugin (the player's is %s)", want ? "shown" : "hidden", v ? "on" : "off");
        }
        if (v != want) *reinterpret_cast<volatile std::uint8_t*>(static_cast<std::uintptr_t>(at)) = static_cast<std::uint8_t>(want);
    } else if (!held && saved >= 0) {
        if (readable && held_at == at) *reinterpret_cast<volatile std::uint8_t*>(static_cast<std::uintptr_t>(at)) = static_cast<std::uint8_t>(saved);
        host_log("player data: the game's HUD option back to the player's (%s)", saved ? "on" : "off");
        saved = -1;
        held_at = 0;
    }
}

void player_data_tick() {
    if (g_said || !g_ok) return;
    std::int64_t level = 0;
    if (!player_stat_get("level", &level) || level <= 0) return;  // no character yet
    g_said = true;
    char line[512];
    std::size_t n = 0;
    for (const Stat& s : kStats) {
        std::int64_t v = 0;
        if (player_stat_get(s.name, &v)) n += static_cast<std::size_t>(std::snprintf(line + n, sizeof(line) - n, " %s %lld", s.name, static_cast<long long>(v)));
        if (n >= sizeof(line)) break;
    }
    host_log("player data: the loaded character:%s", line);
}
