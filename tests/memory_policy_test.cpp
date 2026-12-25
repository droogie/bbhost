// The memory policy (host/memory_policy.h): the device's kind from its heaps -
// real devices' - and its class from that, each part's default on every class
// and platform, every switch winning on any device, and the log line naming
// what decided each part.
#include "host/memory_policy.h"

#include <cstdio>
#include <string>

namespace {

int g_fail = 0;
#define CHECK(c)                                                      \
    do {                                                              \
        if (!(c)) {                                                   \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

using memory_policy::decide;
using memory_policy::Device;
using memory_policy::device_of;
using memory_policy::Policy;
using memory_policy::Switches;
using gxvk::Buffers;
constexpr std::uint64_t kMiB = 1ull << 20;
constexpr std::uint64_t kSmallFree = 2950 * kMiB;  // a 4 GB card's budget less the driver's own (BBHOST_TEST_VRAM_MB=2950)

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

// A device's heaps, in MiB: every heap, the device-local ones of them, the video memory free at the start.
enum class Kind { kDiscrete, kIntegrated, kOther };
memory_policy::Heaps heaps(Kind k, std::uint64_t all, std::uint64_t local, std::uint64_t free) {
    memory_policy::Heaps h;
    h.discrete = k == Kind::kDiscrete;
    h.integrated = k == Kind::kIntegrated;
    h.all = all * kMiB;
    h.local = local * kMiB;
    h.free = free * kMiB;
    return h;
}
// Its class as gpu.cpp has it (host_gpu_memory_policy), and whether the PC has little memory to share with it.
struct Is {
    Device device;
    bool short_shared;
};
Is is(const memory_policy::Heaps& h, const char* tight_env = nullptr, const char* small_env = nullptr) {
    const bool room = h.integrated && h.local >= 8192 * kMiB;  // gpu.cpp integrated_room
    return {device_of(h.integrated, room, memory_policy::tight(tight_env, h), memory_policy::small_vram(small_env, tight_env, h)),
            memory_policy::short_shared(tight_env, h)};
}
bool operator==(const Is& a, const Is& b) { return a.device == b.device && a.short_shared == b.short_shared; }

void test_heaps() {
    // A graphics card by its video memory, whatever the PC's: a Radeon RX 570 in a PC with 16 GB of memory (a player's
    // log: 12,016 MiB in all its heaps, under the 12 GiB that made it a tight one until v0.2.42), the same card in one
    // with 32, a 6 GB card in one with 16, 8 GB ones.
    const auto rx570 = heaps(Kind::kDiscrete, 12016, 4096, 3245);
    CHECK((is(rx570) == Is{Device::kSmallVram, false}));
    CHECK((is(heaps(Kind::kDiscrete, 20200, 4096, 3245)) == Is{Device::kSmallVram, false}));
    CHECK((is(heaps(Kind::kDiscrete, 14300, 6168, 5200)) == Is{Device::kSmallVram, false}));
    CHECK((is(heaps(Kind::kDiscrete, 16200, 8017, 7249)) == Is{Device::kSmallVram, false}));
    CHECK((is(heaps(Kind::kDiscrete, 16300, 8192, 7900)) == Is{Device::kRoomy, false}));
    CHECK((is(heaps(Kind::kDiscrete, 205677, 12528, 10800)) == Is{Device::kRoomy, false}));
    // In a PC with 8 GB of memory (or 12: 6 GiB to share, less a little) the card is the same, and spares the PC's
    // memory - but not one whose heaps come to 12 GiB with it, as before.
    CHECK((is(heaps(Kind::kDiscrete, 4096 + 3980, 4096, 3245)) == Is{Device::kSmallVram, true}));
    CHECK((is(heaps(Kind::kDiscrete, 6168 + 3980, 6168, 5200)) == Is{Device::kSmallVram, true}));
    CHECK((is(heaps(Kind::kDiscrete, 4096 + 6040, 4096, 3245)) == Is{Device::kSmallVram, true}));
    CHECK((is(heaps(Kind::kDiscrete, 8192 + 3980, 8192, 7900)) == Is{Device::kRoomy, true}));
    CHECK((is(heaps(Kind::kDiscrete, 12282 + 3980, 12282, 10800)) == Is{Device::kRoomy, false}));
    // The borders: 6 GiB to share, 12 GiB in all, 7,680 MiB free.
    CHECK(memory_policy::short_shared(nullptr, heaps(Kind::kDiscrete, 4096 + 6143, 4096, 3245)));
    CHECK(!memory_policy::short_shared(nullptr, heaps(Kind::kDiscrete, 4096 + 6144, 4096, 3245)));
    CHECK(memory_policy::short_shared(nullptr, heaps(Kind::kDiscrete, 12287, 8000, 7000)));
    CHECK(!memory_policy::short_shared(nullptr, heaps(Kind::kDiscrete, 12288, 8000, 7000)));
    CHECK(memory_policy::small_vram(nullptr, nullptr, heaps(Kind::kDiscrete, 30000, 8192, 7679)));
    CHECK(!memory_policy::small_vram(nullptr, nullptr, heaps(Kind::kDiscrete, 30000, 8192, 7680)));
    // Nothing but the card's own heaps (a driver that shares none): nothing to share is little, and no wrap below zero.
    CHECK(memory_policy::short_shared(nullptr, heaps(Kind::kDiscrete, 4096, 4096, 3245)));
    CHECK(memory_policy::short_shared(nullptr, heaps(Kind::kDiscrete, 4096, 8192, 3245)));
    // An integrated GPU by all its heaps: a Steam Deck and a small APU's are tight, a Radeon 680M's with 32 GB of memory
    // and a Strix Halo's aren't; never small, and never short beside it.
    const auto deck = heaps(Kind::kIntegrated, 9216, 1024, 900);
    CHECK(memory_policy::tight(nullptr, deck) && (is(deck) == Is{Device::kIntegrated, false}));
    CHECK(memory_policy::tight(nullptr, heaps(Kind::kIntegrated, 12287, 2048, 1900)));
    CHECK(!memory_policy::tight(nullptr, heaps(Kind::kIntegrated, 12288, 2048, 1900)));
    CHECK((is(heaps(Kind::kIntegrated, 16100, 10700, 9900)) == Is{Device::kIntegratedRoomy, false}));
    CHECK((is(heaps(Kind::kIntegrated, 11000, 8192, 7000)) == Is{Device::kIntegrated, false}));  // room, but tight
    CHECK(!memory_policy::small_vram(nullptr, nullptr, heaps(Kind::kIntegrated, 16100, 4096, 3900)));
    // A device in software goes by all its heaps too.
    CHECK((is(heaps(Kind::kOther, 7900, 7900, 7900)) == Is{Device::kTight, false}));
    CHECK((is(heaps(Kind::kOther, 257000, 257000, 257000)) == Is{Device::kRoomy, false}));
    // The switches: BBHOST_TIGHT_MEMORY=1 takes any device as tight, =0 none, and a PC short of memory neither way;
    // BBHOST_SMALL_VRAM says for a card's own class, not over a tight one.
    CHECK((is(rx570, "1") == Is{Device::kTight, false}));
    CHECK((is(heaps(Kind::kDiscrete, 205677, 12528, 10800), "1") == Is{Device::kTight, false}));
    CHECK((is(heaps(Kind::kDiscrete, 8076, 4096, 3245), "1") == Is{Device::kTight, false}));
    CHECK((is(heaps(Kind::kDiscrete, 8076, 4096, 3245), "0") == Is{Device::kSmallVram, false}));
    CHECK((is(heaps(Kind::kDiscrete, 8076, 4096, 3245), "") == Is{Device::kSmallVram, true}));  // empty: unset
    CHECK(!memory_policy::tight("0", deck) && memory_policy::tight("1", heaps(Kind::kIntegrated, 16100, 10700, 9900)));
    CHECK((is(rx570, nullptr, "0") == Is{Device::kRoomy, false}) && (is(rx570, nullptr, "") == Is{Device::kSmallVram, false}));
    CHECK((is(heaps(Kind::kDiscrete, 205677, 12528, 10800), nullptr, "1") == Is{Device::kSmallVram, false}));
    CHECK((is(heaps(Kind::kDiscrete, 205677, 12528, 10800), nullptr, "") == Is{Device::kRoomy, false}));
    CHECK((is(rx570, "1", "1") == Is{Device::kTight, false}));
    CHECK(!memory_policy::small_vram(nullptr, "1", rx570) && memory_policy::small_vram("1", "1", rx570));
}

void test_device_of() {
    // Integrated first: with room and not tight a roomy one; tight or small, a smaller one, whatever else is said.
    CHECK(device_of(true, true, false, false) == Device::kIntegratedRoomy);
    CHECK(device_of(true, true, true, false) == Device::kIntegrated);
    CHECK(device_of(true, false, false, false) == Device::kIntegrated);
    CHECK(device_of(true, false, true, true) == Device::kIntegrated);  // a Steam Deck (tight), small forced or not
    CHECK(device_of(true, true, false, true) == Device::kIntegratedRoomy);
    // A discrete GPU: tight memory, then small video memory, else room.
    CHECK(device_of(false, false, true, false) == Device::kTight);
    CHECK(device_of(false, false, true, true) == Device::kTight);
    CHECK(device_of(false, false, false, true) == Device::kSmallVram);
    CHECK(device_of(false, false, false, false) == Device::kRoomy);
    CHECK(device_of(false, true, false, false) == Device::kRoomy);  // room means nothing off an integrated GPU
}

void test_defaults() {
    const Switches none;
    for (int host = 0; host < 2; ++host) {
        const bool win = host == 1;
        // A card with room: copies with no budget, windows, the staging kept.
        Policy p = decide(Device::kRoomy, win, 10800 * kMiB, false, none);
        CHECK(p.buffers == Buffers::kOn && p.budget == 0 && p.windows && !p.staging_return);
        // A card with small video memory: copies within a budget, windows, the staging given back - on either platform.
        p = decide(Device::kSmallVram, win, kSmallFree, false, none);
        CHECK(p.buffers == Buffers::kOn && p.budget == kSmallFree / 8 && p.windows && p.staging_return);
        // The budget clamped to 256-512 MiB.
        CHECK(decide(Device::kSmallVram, win, 1024 * kMiB, false, none).budget == 256 * kMiB);
        CHECK(decide(Device::kSmallVram, win, 7000 * kMiB, false, none).budget == 512 * kMiB);
        // An integrated GPU with room: copies with no budget; windows and the staging back under Windows only.
        p = decide(Device::kIntegratedRoomy, win, 8192 * kMiB, false, none);
        CHECK(p.buffers == Buffers::kOn && p.budget == 0 && p.windows == win);
        CHECK(p.staging_return == (win && apu_memory::kWindowsApuDefaults));
        // A smaller integrated GPU: by handle where the game keeps them, no budget (for the drawing pool); the platform as
        // above.
        p = decide(Device::kIntegrated, win, 2048 * kMiB, false, none);
        CHECK(p.buffers == Buffers::kOn && p.in_place && p.budget == 0 && p.windows == win);
        CHECK(p.staging_return == (win && apu_memory::kWindowsApuDefaults));
        // NVIDIA's driver: a small card keeps its staging (each chunk's free stalls a frame) and the rest as above; nothing
        // else changes for it.
        p = decide(Device::kSmallVram, win, kSmallFree, true, none);
        CHECK(p.buffers == Buffers::kOn && p.budget == kSmallFree / 8 && p.windows && !p.staging_return && p.nvidia);
        p = decide(Device::kRoomy, win, 10800 * kMiB, true, none);
        CHECK(p.buffers == Buffers::kOn && p.budget == 0 && p.windows && !p.staging_return);
        CHECK(decide(Device::kIntegrated, win, 2048 * kMiB, true, none).staging_return == (win && apu_memory::kWindowsApuDefaults));
        // Tight memory: by handle where the game keeps them, no budget (since v0.3.0), whole imports, the staging kept.
        p = decide(Device::kTight, win, kSmallFree, false, none);
        CHECK(p.buffers == Buffers::kOn && p.in_place && p.budget == 0 && !p.windows && !p.staging_return);
        CHECK(p.device == Device::kTight && p.windows_host == win && p.free_at_start == kSmallFree);
    }
}

void test_switches() {
    for (int host = 0; host < 2; ++host) {
        const bool win = host == 1;
        Switches s;
        // GX's buffers: off takes the budget with it; compared keeps it; on anywhere, budgeted only off an integrated GPU.
        s.buffers = "0";
        Policy p = decide(Device::kSmallVram, win, kSmallFree, false, s);
        CHECK(p.buffers == Buffers::kOff && p.budget == 0 && p.windows && p.staging_return);
        s.buffers = "2";
        p = decide(Device::kSmallVram, win, kSmallFree, false, s);
        CHECK(p.buffers == Buffers::kCompare && p.budget == kSmallFree / 8);
        s.buffers = "1";
        CHECK(decide(Device::kIntegrated, win, kSmallFree, false, s).buffers == Buffers::kOn);
        CHECK(decide(Device::kIntegrated, win, kSmallFree, false, s).budget == 0);
        CHECK(decide(Device::kTight, win, kSmallFree, false, s).buffers == Buffers::kOn);
        CHECK(decide(Device::kTight, win, kSmallFree, false, s).budget == 0);
        s.buffers = "0";
        p = decide(Device::kTight, win, kSmallFree, false, s);
        CHECK(p.buffers == Buffers::kOff && !p.in_place && p.budget == 0 && !p.windows && !p.staging_return);  // the path before v0.3.0
        s.buffers = "census";
        CHECK(decide(Device::kRoomy, win, kSmallFree, false, s).buffers == Buffers::kOff);
        s.buffers = "";
        CHECK(decide(Device::kRoomy, win, kSmallFree, false, s).buffers == Buffers::kOn);
        // The budget's switch: any discrete GPU with the copies, never an integrated one; 0 none.
        s = Switches{};
        s.budget = "300";
        CHECK(decide(Device::kRoomy, win, 10800 * kMiB, false, s).budget == 300 * kMiB);
        CHECK(decide(Device::kSmallVram, win, kSmallFree, false, s).budget == 300 * kMiB);
        CHECK(decide(Device::kIntegratedRoomy, win, 8192 * kMiB, false, s).budget == 0);
        s.budget = "0";
        CHECK(decide(Device::kSmallVram, win, kSmallFree, false, s).budget == 0);
        // The imports: the environment, then the config, on any device.
        s = Switches{};
        s.imports_env = "0";
        CHECK(!decide(Device::kSmallVram, win, kSmallFree, false, s).windows);
        CHECK(!decide(Device::kRoomy, win, 10800 * kMiB, false, s).windows);
        CHECK(!decide(Device::kIntegrated, win, kSmallFree, false, s).windows);
        s.imports_env = "1";
        s.imports_cfg = "false";
        CHECK(decide(Device::kRoomy, win, kSmallFree, false, s).windows);
        s.imports_env = nullptr;
        CHECK(!decide(Device::kSmallVram, win, kSmallFree, false, s).windows);
        s.imports_cfg = "true";  // the Steam Deck kit's toml
        CHECK(decide(Device::kIntegrated, win, kSmallFree, false, s).windows);
        CHECK(decide(Device::kTight, win, kSmallFree, false, s).windows);
        // The staging: the environment, then the config, on any device - and apart from the imports.
        s = Switches{};
        s.staging_env = "0";
        p = decide(Device::kSmallVram, win, kSmallFree, false, s);
        CHECK(!p.staging_return && p.windows);
        s.staging_env = nullptr;
        s.staging_cfg = "true";
        CHECK(decide(Device::kRoomy, win, kSmallFree, false, s).staging_return);
        s.staging_cfg = "false";
        CHECK(!decide(Device::kIntegrated, true, kSmallFree, false, s).staging_return);
        // The switches give it back on NVIDIA's driver too.
        s.staging_cfg = "true";
        CHECK(decide(Device::kSmallVram, win, kSmallFree, true, s).staging_return);
        s.staging_cfg = nullptr;
        s.staging_env = "1";
        CHECK(decide(Device::kSmallVram, win, kSmallFree, true, s).staging_return);
    }
}

void test_retire() {
    const Switches none;
    for (int host = 0; host < 2; ++host) {
        const bool win = host == 1;
        // Idle windows let go wherever windows are imported: a graphics card's by default, small or not...
        CHECK(decide(Device::kSmallVram, win, kSmallFree, false, none).retire == import_retire::kOn);
        CHECK(decide(Device::kRoomy, win, 10800 * kMiB, false, none).retire == import_retire::kOn);
        // ... but NVIDIA's under Windows, whose driver takes 23-57 ms to import a window again (under Linux: let go) ...
        CHECK(decide(Device::kSmallVram, win, kSmallFree, true, none).retire == (win ? import_retire::kOff : import_retire::kOn));
        CHECK(decide(Device::kRoomy, win, 10800 * kMiB, true, none).retire == (win ? import_retire::kOff : import_retire::kOn));
        // ... nothing to let go with whole imports ...
        CHECK(decide(Device::kTight, win, kSmallFree, false, none).retire == import_retire::kOff);
        // ... an integrated GPU's under Windows, where its windows are the default (Linux imports whole) ...
        CHECK(decide(Device::kIntegrated, win, 2048 * kMiB, false, none).retire == (win ? import_retire::kOn : import_retire::kOff));
        CHECK(decide(Device::kIntegratedRoomy, win, 8192 * kMiB, false, none).retire == (win ? import_retire::kOn : import_retire::kOff));
        // ... and one under Linux whose windows are asked for (gpu.import_windows).
        Switches s;
        s.imports_cfg = "true";  // the Steam Deck kit's toml
        CHECK(decide(Device::kIntegrated, win, 2048 * kMiB, false, s).windows);
        CHECK(decide(Device::kIntegrated, win, 2048 * kMiB, false, s).retire == import_retire::kOn);
        // Windows asked for on a card with tight memory: let go too, but on NVIDIA's driver under Windows.
        s = Switches{};
        s.imports_env = "1";
        CHECK(decide(Device::kTight, win, kSmallFree, false, s).retire == import_retire::kOn);
        CHECK(decide(Device::kTight, win, kSmallFree, true, s).retire == (win ? import_retire::kOff : import_retire::kOn));
        // The switch wins wherever windows are imported, and means nothing with whole ones.
        s.retire = "0";
        CHECK(decide(Device::kRoomy, win, 10800 * kMiB, false, s).retire == import_retire::kOff);
        s.retire = "2";
        CHECK(decide(Device::kRoomy, win, 10800 * kMiB, false, s).retire == import_retire::kCount);
        s.imports_env = "0";
        s.retire = "1";
        CHECK(decide(Device::kRoomy, win, 10800 * kMiB, false, s).retire == import_retire::kOff);  // whole: nothing to let go
        s.imports_env = nullptr;
        CHECK(decide(Device::kTight, win, kSmallFree, false, s).retire == import_retire::kOff);  // ... as a tight card's default
        CHECK(decide(Device::kIntegrated, true, 2048 * kMiB, false, s).retire == import_retire::kOn);   // Windows' windows
        CHECK(decide(Device::kIntegrated, false, 2048 * kMiB, false, s).retire == import_retire::kOff);  // Linux: whole
        s.imports_cfg = "true";
        CHECK(decide(Device::kIntegrated, false, 2048 * kMiB, false, s).retire == import_retire::kOn);   // the Deck's, asked
        s.retire = "0";
        CHECK(decide(Device::kSmallVram, win, kSmallFree, false, s).retire == import_retire::kOff);
        s = Switches{};
        s.retire = "1";  // NVIDIA's under Windows, asked for
        CHECK(decide(Device::kSmallVram, win, kSmallFree, true, s).retire == import_retire::kOn);
    }
    // When they go (BBHOST_IMPORT_RETIRE_AT): at loads on a smaller integrated GPU under Linux (the Steam Deck's kit),
    // elsewhere at any check; the switch wins anywhere.
    {
        Switches deck;
        deck.imports_cfg = "true";
        CHECK(decide(Device::kIntegrated, false, 2048 * kMiB, false, deck).retire_at == import_retire::kLoads);
        CHECK(decide(Device::kIntegrated, true, 2048 * kMiB, false, deck).retire_at == import_retire::kAnytime);
        CHECK(decide(Device::kIntegrated, true, 2048 * kMiB, false, none).retire_at == import_retire::kAnytime);
        CHECK(decide(Device::kIntegratedRoomy, false, 8192 * kMiB, false, deck).retire_at == import_retire::kAnytime);
        CHECK(decide(Device::kIntegratedRoomy, true, 8192 * kMiB, false, none).retire_at == import_retire::kAnytime);
        for (int host = 0; host < 2; ++host) {
            CHECK(decide(Device::kSmallVram, host == 1, kSmallFree, false, none).retire_at == import_retire::kAnytime);
            CHECK(decide(Device::kRoomy, host == 1, 10800 * kMiB, false, none).retire_at == import_retire::kAnytime);
            CHECK(decide(Device::kTight, host == 1, kSmallFree, false, none).retire_at == import_retire::kAnytime);
        }
        deck.retire_at = "anytime";
        CHECK(decide(Device::kIntegrated, false, 2048 * kMiB, false, deck).retire_at == import_retire::kAnytime);
        deck.retire_at = "something";
        CHECK(decide(Device::kIntegrated, false, 2048 * kMiB, false, deck).retire_at == import_retire::kLoads);
        Switches small;
        small.retire_at = "loads";
        CHECK(decide(Device::kSmallVram, true, kSmallFree, false, small).retire_at == import_retire::kLoads);
        // The log says it where windows are let go, and what decided it.
        deck.retire_at = nullptr;
        std::string w = memory_policy::describe(decide(Device::kIntegrated, false, 2048 * kMiB, false, deck), deck);
        CHECK(has(w, "a window import a minute without a use let go, at a load (in play only over 85% of the driver's budget for them, a "
                     "window every 4 s) - ") &&
              !has(w, "(BBHOST_IMPORT_RETIRE_AT)"));
        deck.retire_at = "anytime";
        w = memory_policy::describe(decide(Device::kIntegrated, false, 2048 * kMiB, false, deck), deck);
        CHECK(has(w, "a window import a minute without a use let go, at any check (BBHOST_IMPORT_RETIRE_AT)") && !has(w, "at a load"));
        w = memory_policy::describe(decide(Device::kSmallVram, true, kSmallFree, false, small), small);
        CHECK(has(w, "let go, at a load (in play only over 85% of the driver's budget for them, a window every 4 s) (BBHOST_IMPORT_RETIRE_AT)"));
        w = memory_policy::describe(decide(Device::kIntegrated, true, 2048 * kMiB, false, none), none);
        CHECK(!has(w, "at a load") && !has(w, "at any check"));
        Switches kept = deck;
        kept.retire = "0";
        kept.retire_at = nullptr;
        w = memory_policy::describe(decide(Device::kIntegrated, false, 2048 * kMiB, false, kept), kept);
        CHECK(has(w, "every window import kept (BBHOST_IMPORT_RETIRE)") && !has(w, "at a load"));
        w = memory_policy::describe(decide(Device::kIntegrated, false, 1024 * kMiB, false, none), none);
        CHECK(!has(w, "at a load") && has(w, "BBHOST_IMPORT_RETIRE_AT change a part"));  // whole imports: nothing said
    }
    // The log's words.
    std::string d = memory_policy::describe(decide(Device::kSmallVram, true, kSmallFree, false, none), none);
    CHECK(has(d, "a window import a minute without a use let go") && !has(d, "(BBHOST_IMPORT_RETIRE)"));
    d = memory_policy::describe(decide(Device::kTight, true, kSmallFree, false, none), none);
    CHECK(!has(d, "let go") && !has(d, "window import kept"));  // whole imports: no part said
    CHECK(has(d, "taken as one with tight memory (a graphics card by BBHOST_TIGHT_MEMORY=1 alone)"));
    d = memory_policy::describe(decide(Device::kRoomy, true, 10800 * kMiB, false, none), none);
    CHECK(has(d, "a window import a minute without a use let go"));
    d = memory_policy::describe(decide(Device::kIntegrated, true, 2048 * kMiB, false, none), none);
    CHECK(has(d, "a window import a minute without a use let go") && !has(d, "(BBHOST_IMPORT_RETIRE)") && !has(d, "every window import kept"));
    d = memory_policy::describe(decide(Device::kSmallVram, true, kSmallFree, true, none), none);
    CHECK(has(d, "every window import kept, as NVIDIA's driver under Windows takes 23-57 ms to import a window wanted again, on the "
                 "command processor"));
    d = memory_policy::describe(decide(Device::kSmallVram, false, kSmallFree, true, none), none);
    CHECK(has(d, "a window import a minute without a use let go") && !has(d, "NVIDIA's driver under Windows"));
    Switches s;
    s.retire = "2";
    d = memory_policy::describe(decide(Device::kSmallVram, true, kSmallFree, false, s), s);
    CHECK(has(d, "idle window imports counted, none let go (BBHOST_IMPORT_RETIRE)"));
    s.retire = "0";
    d = memory_policy::describe(decide(Device::kSmallVram, true, kSmallFree, false, s), s);
    CHECK(has(d, "every window import kept (BBHOST_IMPORT_RETIRE)"));
    d = memory_policy::describe(decide(Device::kSmallVram, true, kSmallFree, true, s), s);
    CHECK(has(d, "every window import kept (BBHOST_IMPORT_RETIRE)") && !has(d, "NVIDIA's driver under Windows takes"));
    s.retire = "1";
    d = memory_policy::describe(decide(Device::kSmallVram, true, kSmallFree, true, s), s);
    CHECK(has(d, "a window import a minute without a use let go (BBHOST_IMPORT_RETIRE)"));
}

void test_describe() {
    const Switches none;
    std::string d = memory_policy::describe(decide(Device::kSmallVram, true, kSmallFree, false, none), none);
    CHECK(has(d, "small video memory (2950 MiB free at the start"));
    CHECK(has(d, "bound by handle, their copies within a budget of 368 MiB (an eighth"));
    CHECK(has(d, "a 16 MB window at a time"));
    CHECK(has(d, "given back down to its floor"));
    CHECK(!has(d, "(BBHOST_IMPORT_WINDOWS)") && !has(d, "(gpu.import_windows)") && !has(d, "(BBHOST_STAGING_RETURN)"));
    CHECK(has(d, "under 7680"));
    Switches forced;
    forced.small = "1";  // lavapipe's tests take the card as small
    CHECK(has(memory_policy::describe(decide(Device::kSmallVram, false, kSmallFree, false, forced), forced), "at the start, BBHOST_SMALL_VRAM)"));
    CHECK(!has(d, "NVIDIA"));
    d = memory_policy::describe(decide(Device::kSmallVram, true, kSmallFree, true, none), none);
    CHECK(has(d, "the upload staging kept, as NVIDIA's driver stalls the frame a staging chunk's free falls in"));
    d = memory_policy::describe(decide(Device::kRoomy, false, 10800 * kMiB, true, none), none);
    CHECK(!has(d, "NVIDIA"));
    d = memory_policy::describe(decide(Device::kRoomy, true, 10800 * kMiB, true, none), none);
    CHECK(has(d, "the upload staging kept;") && has(d, "every window import kept, as NVIDIA's driver under Windows takes 23-57 ms"));
    d = memory_policy::describe(decide(Device::kRoomy, false, 10800 * kMiB, false, none), none);
    CHECK(has(d, "room in its video memory (10800 MiB"));
    CHECK(has(d, "GX's buffers bound by handle;"));
    CHECK(has(d, "a 16 MB window at a time") && has(d, "the upload staging kept"));
    d = memory_policy::describe(decide(Device::kTight, false, kSmallFree, false, none), none);
    CHECK(has(d, "taken as one with tight memory (a graphics card by BBHOST_TIGHT_MEMORY=1 alone);") && has(d, "bound by handle, where the game keeps them;") && has(d, "imported whole"));
    CHECK(!has(memory_policy::describe(decide(Device::kRoomy, false, 0, false, none), none), "MiB free"));  // no device asked
    d = memory_policy::describe(decide(Device::kIntegratedRoomy, true, 8192 * kMiB, false, none), none);
    CHECK(has(d, "8 GiB of video memory or more") && has(d, "from their copies in its video memory"));
    d = memory_policy::describe(decide(Device::kIntegrated, true, 1024 * kMiB, false, none), none);
    CHECK(has(d, "an integrated GPU;") && has(d, "bound by handle, where the game keeps them;") && has(d, "a 16 MB window at a time"));
    {
        Switches off;
        off.buffers = "0";
        d = memory_policy::describe(decide(Device::kIntegrated, true, 1024 * kMiB, false, off), off);
        CHECK(has(d, "an integrated GPU;") && has(d, "today's path (BBHOST_GXVK_BUFFERS)") && !has(d, "where the game keeps them"));
    }
    d = memory_policy::describe(decide(Device::kIntegrated, false, 1024 * kMiB, false, none), none);
    CHECK(has(d, "an integrated GPU;") && has(d, "bound by handle, where the game keeps them;") && has(d, "imported whole"));
    // Where a handle leads (BBHOST_GXVK_IN_PLACE): the switch wins on any device, says so, and leaves no budget - the
    // game's memory needs none; nothing of it with the buffers on today's path.
    Switches at;
    at.in_place = "0";
    CHECK(!decide(Device::kIntegrated, false, 1024 * kMiB, false, at).in_place);
    d = memory_policy::describe(decide(Device::kIntegrated, false, 1024 * kMiB, false, at), at);
    CHECK(has(d, "from their copies in its video memory (BBHOST_GXVK_IN_PLACE)"));
    d = memory_policy::describe(decide(Device::kRoomy, false, 10800 * kMiB, false, at), at);
    CHECK(has(d, "bound by handle, from their copies (BBHOST_GXVK_IN_PLACE);"));
    at.in_place = "1";
    CHECK(decide(Device::kSmallVram, false, kSmallFree, false, none).budget && !decide(Device::kSmallVram, false, kSmallFree, false, at).budget);
    d = memory_policy::describe(decide(Device::kSmallVram, false, kSmallFree, false, at), at);
    CHECK(has(d, "bound by handle, where the game keeps them (BBHOST_GXVK_IN_PLACE);") && !has(d, "budget of"));
    at.buffers = "0";
    CHECK(!decide(Device::kTight, false, kSmallFree, false, at).in_place);
    at.buffers = "2";
    d = memory_policy::describe(decide(Device::kTight, false, kSmallFree, false, at), at);
    CHECK(has(d, "compared with today's path (BBHOST_GXVK_BUFFERS), where the game keeps them (BBHOST_GXVK_IN_PLACE)"));
    // What decided a part, when a switch did.
    Switches s;
    s.buffers = "2";
    s.budget = "64";
    s.imports_cfg = "false";
    s.staging_env = "0";
    d = memory_policy::describe(decide(Device::kSmallVram, true, kSmallFree, false, s), s);
    CHECK(has(d, "compared with today's path (BBHOST_GXVK_BUFFERS)") && has(d, "budget of 64 MiB (BBHOST_GXVK_BUFFERS_BUDGET_MB)"));
    CHECK(has(d, "imported whole (gpu.import_windows)") && has(d, "staging kept (BBHOST_STAGING_RETURN)"));
    s = Switches{};
    s.buffers = "0";
    s.imports_env = "1";
    s.imports_cfg = "false";
    d = memory_policy::describe(decide(Device::kRoomy, false, 10800 * kMiB, false, s), s);
    CHECK(has(d, "today's path (BBHOST_GXVK_BUFFERS)") && has(d, "at a time as the GPU first needs it (BBHOST_IMPORT_WINDOWS)"));
}

}  // namespace

int main() {
    test_heaps();
    test_device_of();
    test_defaults();
    test_switches();
    test_retire();
    test_describe();
    if (g_fail) {
        std::printf("memory_policy_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("memory_policy_test: ok\n");
    return 0;
}
