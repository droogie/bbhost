// A pad's update with its vibration (decomp/input/pad_vibration.cpp) beside
// the game's own, sub_1395be0, in the loaded eboot. The pad's device is a
// stand-in with a vtable of its own; the rumble interface is the game's
// (sub_2a9c790), its scePadSetVibration a recorder here.
//   - On generated pads - strengths inside 0 to 1 and out of it, not a
//     number, a device there or not, one with the rumble interface or
//     without, the interface open or not - ours calls what the game's calls,
//     in its order, with its arguments, but for the weak motor's byte, and
//     leaves the pad as the game's does, but for the place in the pattern.
//   - The strong motor's byte is the game's own at every strength; the weak
//     one's is its strength in the same 255 steps, the same at every update,
//     where the game's is a 1 in as many of eight updates as the strength has
//     eighths - so by the frame, whatever a frame's length.
//   - From the pad's strengths to SDL's arguments (host/pad_motors.h): the
//     strong motor's strength is the low frequency, the weak one's the high.
//   - The pad goes to the first who opens it (hle/pad_port.h), so of a frame's
//     four updates only the player's pad hands over a vibration, and it
//     stands until the next frame's.
//   - A vibration is for a pad in hand, not for one that lies there while the
//     keyboard and mouse play (host/pad_motors.h pad_in_hand).
// Each of the source's mutants caught. Skips without the 1.09 eboot.
#define DECOMP_PAD_VIBRATION_MUTANTS
int g_pad_vibration_mutant = 0;
#include "decomp/input/pad_vibration.cpp"

#include "eboot_kit.h"
#include "hle/pad_port.h"
#include "host/pad_motors.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

int g_added = 0;
const char* g_added_name = nullptr;
void decomp_add(const DecompFunction& fn) {
    ++g_added;
    g_added_name = fn.name;
}

namespace {

eboot_kit::Rng g_rng(0x1395be0);

using Update = GUEST_ABI void (*)(u64 pad, float dt);
Update g_game = nullptr;

int g_failed = 0;
bool g_quiet = false;
void fail(int c, const char* what) {
    if (++g_failed <= 40 && !g_quiet) std::printf("FAIL: case %d: %s\n", c, what);
}

// What an update called, in order.
struct Call {
    enum What { kType, kInterface, kVibration, kPolled, kMapped } what;
    u64 a = 0, b = 0;
    bool operator==(const Call&) const = default;
};
std::vector<Call> g_calls;
u8 g_bytes[2] = {0xee, 0xee};  // the last scePadSetVibration's

struct alignas(16) Rumble {  // the interface: +8 the pad's handle, +0xc whether it is open
    u8 raw[0x20];
};
struct alignas(16) Device {
    u8 raw[0x40];
};
struct alignas(16) Pad {
    u8 raw[0x80];
};
Rumble g_rumble;
Device g_device;
Pad g_pad;
alignas(16) u8 g_vtable[0x200];
bool g_has_rumble = true;
constexpr u64 kType = 0x7e57;

u64 at(const void* p) { return reinterpret_cast<u64>(p); }

GUEST_ABI u64 rumble_type() {
    g_calls.push_back({Call::kType});
    return kType;
}
GUEST_ABI u64 interface_of(u64 device, u64 type) {
    g_calls.push_back({Call::kInterface, device, type});
    return g_has_rumble ? at(&g_rumble) : 0;
}
GUEST_ABI void poll(u64 device, float dt) {
    u32 bits;
    std::memcpy(&bits, &dt, 4);
    g_calls.push_back({Call::kPolled, device, bits});
}
GUEST_ABI void mapped(u64 mappers) { g_calls.push_back({Call::kMapped, mappers}); }
GUEST_ABI int set_vibration(int handle, const u8* bytes) {
    g_bytes[0] = bytes[0];
    g_bytes[1] = bytes[1];
    // The weak motor's byte is told apart by the cases themselves.
    g_calls.push_back({Call::kVibration, static_cast<u64>(static_cast<u32>(handle)), bytes[0]});
    return 0;
}

struct Case {
    float strong, weak, dt;
    bool device, rumble, open;
    u32 pattern;
};

void set_up(const Case& c) {
    for (std::size_t i = 0; i < sizeof g_pad.raw; ++i) g_pad.raw[i] = static_cast<u8>(0x40 + i);
    store<u64>(at(&g_pad) + 0x8, c.device ? at(&g_device) : 0);
    store<float>(at(&g_pad) + 0x14, c.strong);
    store<float>(at(&g_pad) + 0x18, c.weak);
    store<u32>(at(&g_pad) + 0x1c, c.pattern);
    std::memset(&g_rumble, 0, sizeof g_rumble);
    store<u32>(at(&g_rumble) + 0x8, 0x51);
    g_rumble.raw[0xc] = c.open ? 1 : 0;
    store<u64>(at(&g_device), at(g_vtable));
    g_has_rumble = c.rumble;
    g_calls.clear();
    g_bytes[0] = g_bytes[1] = 0xee;
}

// A strength in the pad's 255 steps, as the game makes the strong motor's.
int steps(float v) { return !(v >= 0.0f) ? 0 : v > 1.0f ? 255 : static_cast<int>(v * 255.0f); }

float strength() {
    switch (g_rng.u32() % 12) {
    case 0: return 0.0f;
    case 1: return 1.0f;
    case 2: return -static_cast<float>(g_rng.u32() % 1000) / 500.0f;
    case 3: return 1.0f + static_cast<float>(g_rng.u32() % 1000) / 100.0f;
    case 4: return std::numeric_limits<float>::quiet_NaN();
    case 5: return static_cast<float>(g_rng.u32() % 17) / 16.0f;
    case 6: return std::numeric_limits<float>::infinity();
    default: return static_cast<float>(g_rng.u32() % 65537) / 65536.0f;
    }
}

int cases(int n) {
    const int before = g_failed;
    for (int i = 0; i < n; ++i) {
        const Case c{strength(), strength(), static_cast<float>(1 + g_rng.u32() % 1000) / 30000.0f, g_rng.u32() % 8 != 0, g_rng.u32() % 8 != 0,
                     g_rng.u32() % 8 != 0, g_rng.u32() % 8};
        set_up(c);
        g_game(at(&g_pad), c.dt);
        const std::vector<Call> game_calls = g_calls;
        const Pad game_pad = g_pad;
        const u8 game_weak = g_bytes[1];
        set_up(c);
        pad_update(at(&g_pad), c.dt);
        if (g_calls != game_calls) fail(i, "the calls, their order or their arguments");
        const bool sent = c.device && c.rumble && c.open;
        if (sent && game_weak > 1) fail(i, "the game's weak motor is more than on or off");
        if (sent && g_bytes[1] != steps(c.weak)) fail(i, "the weak motor is not its strength in 255 steps");
        if (sent && g_bytes[0] != steps(c.strong)) fail(i, "the strong motor is not its strength in 255 steps");
        if (!sent && (g_bytes[0] != 0xee || g_bytes[1] != 0xee)) fail(i, "a vibration without an open interface");
        // SDL's: the strong motor's strength is the low frequency.
        if (sent && !(pad_motors_of(g_bytes) == PadMotors{static_cast<std::uint16_t>(steps(c.strong) * 257), static_cast<std::uint16_t>(steps(c.weak) * 257)}))
            fail(i, "a motor's speed is the other's");
        Pad a = game_pad, b = g_pad;
        store<u32>(at(&a) + 0x1c, 0);
        if (load<u32>(at(&b) + 0x1c) != 0) fail(i, "a place in the pattern is left");
        if (std::memcmp(&a, &b, sizeof a) != 0) fail(i, "the pad after");
    }
    return g_failed - before;
}

// The game's pattern: on in as many of eight updates as the weak strength has
// eighths, a 1 each time. Ours at each of the same updates: the strength.
int pattern() {
    const int before = g_failed;
    for (int e = 0; e <= 16; ++e) {
        const float weak = static_cast<float>(e) / 16.0f;
        int on = 0;
        u32 place = 0;
        for (int u = 0; u < 8; ++u) {
            set_up({0.5f, weak, 1.0f / 30, true, true, true, place});
            g_game(at(&g_pad), 1.0f / 30);
            on += g_bytes[1];
            place = load<u32>(at(&g_pad) + 0x1c);
            set_up({0.5f, weak, 1.0f / 30, true, true, true, 0});
            pad_update(at(&g_pad), 1.0f / 30);
            if (g_bytes[1] != steps(weak)) fail(e, "ours is not steady over eight updates");
        }
        // 0x4b2b8a8 has 0, 1, 2, 4, 4, 6, 6, 7 and 8 of eight.
        static constexpr int kOn[] = {0, 1, 2, 4, 4, 6, 6, 7, 8};
        if (on != kOn[static_cast<int>(weak * 8.0f + 0.5f)]) fail(e, "the game's pattern is not what the source says");
    }
    return g_failed - before;
}

// The pad's port: whoever opens it first has it until it is closed.
int port() {
    const int before = g_failed;
    PadPort p;
    if (p.open(-1) != PadPort::kNoHandle || p.open(2) != PadPort::kNoHandle) fail(0, "a pad for a user who is not there");
    if (p.close(PadPort::kHandle) != PadPort::kInvalidHandle) fail(1, "a pad closed before it was opened");
    if (p.open(PadPort::kUser) != PadPort::kHandle) fail(2, "the first does not get the pad");
    if (p.open(PadPort::kUser) != PadPort::kAlreadyOpened || p.open(PadPort::kUser) != PadPort::kAlreadyOpened) fail(3, "the pad given twice");
    if (p.close(2) != PadPort::kInvalidHandle) fail(4, "closed by another handle");
    if (p.close(PadPort::kHandle) != 0 || p.close(PadPort::kHandle) != PadPort::kInvalidHandle) fail(5, "not closed once");
    if (p.open(PadPort::kUser) != PadPort::kHandle) fail(6, "not opened again");

    // A frame of FD4PadManager's: its four pads updated in turn, the player's
    // the first, each with the interface its device's opening gave it.
    PadPort q;
    int sent = 0;
    for (int pad = 0; pad < 4; ++pad) {
        const int handle = q.open(PadPort::kUser);
        set_up({pad ? 0.0f : 0.75f, pad ? 0.0f : 0.25f, 1.0f / 30, true, true, handle >= 0, 0});
        const u8 none[2] = {0xee, 0xee};
        pad_update(at(&g_pad), 1.0f / 30);
        if (std::memcmp(g_bytes, none, 2) == 0) continue;
        ++sent;
        if (pad || g_bytes[0] != steps(0.75f) || g_bytes[1] != steps(0.25f)) fail(10 + pad, "a vibration that is not the player's");
    }
    if (sent != 1) fail(20, "not one vibration a frame");

    if (!pad_in_hand(true, 0, kPadNeverUsed) || !pad_in_hand(true, 1000000, 5)) fail(30, "the pad used last is not in hand");
    if (pad_in_hand(false, 0, kPadNeverUsed) || pad_in_hand(false, 1000000, kPadNeverUsed)) fail(31, "a pad never used is in hand");
    if (!pad_in_hand(false, 60000 + kPadInHandMs - 1, 60000) || pad_in_hand(false, 60000 + kPadInHandMs, 60000)) fail(32, "ten seconds after its last input");
    return g_failed - before;
}

}  // namespace

int main() {
    eboot_kit::load("decomp_pad_vibration");
    if (!pad_update_body_ok(eboot_kit::at(kUpdate))) {
        std::printf("FAIL: the update is not the one ours was written against\n");
        return 1;
    }
    std::memset(g_vtable, 0, sizeof g_vtable);
    store<u64>(at(g_vtable) + kInterfaceOf, reinterpret_cast<u64>(&interface_of));
    store<u64>(at(g_vtable) + kPoll, reinterpret_cast<u64>(&poll));
    eboot_kit::stub(kRumbleType, reinterpret_cast<const void*>(&rumble_type));
    eboot_kit::stub(kMappers, reinterpret_cast<const void*>(&mapped));
    if (!eboot_kit::bind("scePadSetVibration", reinterpret_cast<const void*>(&set_vibration))) fail(-1, "no scePadSetVibration to bind");
    g_game = reinterpret_cast<Update>(eboot_kit::at(kUpdate));

    constexpr int kCases = 200000;
    cases(kCases);
    pattern();
    port();
    if (g_failed) {
        std::printf("decomp_pad_vibration: %d failures\n", g_failed);
        return 1;
    }
    int caught = 0;
    constexpr int kMutants = 3;
    g_quiet = true;
    for (int m = 1; m <= kMutants; ++m) {
        g_pad_vibration_mutant = m;
        if (cases(2000)) ++caught;
        else std::printf("FAIL: mutant %d is not caught\n", m);
    }
    g_pad_vibration_mutant = 0;
    decomp_pad_vibration_add();
    if (g_added != 1 || std::strcmp(g_added_name, "sub_1395be0") != 0) {
        std::printf("FAIL: the list does not take it\n");
        return 1;
    }
    if (caught != kMutants) return 1;
    std::printf("decomp_pad_vibration ok: %d pads as the game's, but for the weak motor's strength; %d mutants caught\n", kCases, caught);
    return 0;
}
