// A pad's update and its vibration (docs/decomp.md): sub_1395be0, once a
// frame for each of the four pads FD4PadManager keeps.
//
// What plays on a pad comes from the game's camera shakes: a shake's file
// has two curves of its own for the pad's two motors, 0 to 255 each, and
// RumbleManImp adds up what plays, scales it by the game's vibration setting
// and leaves two strengths from 0 to 1 in the pad: the strong, slow motor's
// at +0x14 and the weak, fast one's at +0x18. The update hands them to the
// pad's device (DLUI's DLUserInputDeviceRumbleInterface), clears them and
// reads the device.
//
// The strong motor gets its strength in 255 steps. The weak one the game only
// turns on and off, as a pad whose weak motor knows nothing else wants it: a
// pattern over eight updates (0x4b2b8a8), on in as many of them as the
// strength has eighths, with the place in it at +0x1c. That pattern runs by
// the frame, twice as fast at 60 fps as at 30 and eight times at 240, and its
// "on" is a 1 where a pad takes 0 to 255, which nobody feels.
//
// Ours hands the weak motor its strength as the strong one's, so both follow
// the curves the shake's file gives them, at any frame rate. All else is the
// game's update: what it calls, in its order.
//
// A leaf: it calls the game's own functions and touches the pad alone.
#include "decomp/decomp.h"
#include "decomp/guest.h"

#include <immintrin.h>

#include <cstdint>

using namespace decomp;

#ifdef DECOMP_PAD_VIBRATION_MUTANTS
extern int g_pad_vibration_mutant;
#define MUTANT(n) (g_pad_vibration_mutant == (n))
#else
#define MUTANT(n) false
#endif

namespace {

constexpr u64 kUpdate = 0x1395be0, kUpdateEnd = 0x1395cfc;
constexpr u64 kBodyHash = 0xfe53a01b504dc014ull;  // FNV-1a of the bytes ours stands for
constexpr u64 kRumbleType = 0x2a9c5f0;  // the rumble interface's type, which a device is asked for
constexpr u64 kSetRumble = 0x2a9c790;   // (interface, weak, strong): the pad's two bytes
constexpr u64 kMappers = 0x1398cd0;     // (pad + 0x38): what the update ends with

// The pad.
constexpr u64 kDevice = 0x8, kStrong = 0x14, kWeak = 0x18, kPattern = 0x1c, kMapped = 0x38;
// A device's virtuals.
constexpr u64 kInterfaceOf = 0x118, kPoll = 0x40;

using RumbleType = GUEST_ABI u64 (*)();
using InterfaceOf = GUEST_ABI u64 (*)(u64 device, u64 type);
using SetRumble = GUEST_ABI u64 (*)(u64 rumble, u32 weak, u32 strong);
using Poll = GUEST_ABI void (*)(u64 device, float dt);
using Mappers = GUEST_ABI void (*)(u64 mapped);

// A strength as a motor's byte, as the game makes the strong one's: nothing
// below 0, 255 above 1.
[[gnu::always_inline]] inline u32 motor(float strength) {
    if (0.0f > strength) return 0;
    if (strength > 1.0f) return 255;
    return static_cast<u8>(_mm_cvttss_si32(_mm_set_ss(strength * 255.0f)));
}

template <class F>
[[gnu::always_inline]] inline F method(u64 object, u64 slot) {
    return reinterpret_cast<F>(static_cast<std::uintptr_t>(load<u64>(load<u64>(object) + slot)));
}

}  // namespace

DECOMP_LEAF void pad_update(u64 pad, float dt) {
    store<u32>(pad + kPattern, 0);
    if (const u64 device = load<u64>(pad + kDevice)) {
        const auto interface_of = method<InterfaceOf>(device, kInterfaceOf);
        const u64 type = game_function<RumbleType>(kRumbleType)();
        if (const u64 rumble = interface_of(device, type)) {
            const u32 strong = motor(load<float>(pad + kStrong));
            const u32 weak = motor(load<float>(pad + kWeak));
            game_function<SetRumble>(kSetRumble)(rumble, MUTANT(1) ? strong : weak, MUTANT(1) ? weak : strong);
        }
    }
    if (!MUTANT(2)) store<u64>(pad + kStrong, 0);  // both strengths: whoever plays sets them again before the next update
    if (const u64 device = load<u64>(pad + kDevice)) method<Poll>(device, kPoll)(device, MUTANT(3) ? 0.0f : dt);
    game_function<Mappers>(kMappers)(pad + kMapped);
}

namespace {

u64 fnv1a(u64 h, u8 b) { return (h ^ b) * 0x100000001b3ull; }

// push rbp; mov rbp, rsp; push r15.
constexpr u8 kEntry[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57};

}  // namespace

bool pad_update_body_ok(const std::uint8_t* entry) {
    u64 h = 0xcbf29ce484222325ull;
    for (u64 a = kUpdate; a < kUpdateEnd; ++a) h = fnv1a(h, entry[a - kUpdate]);
    return h == kBodyHash;
}

void decomp_pad_vibration_add() {
    DecompFunction fn{"sub_1395be0", "input", kUpdate, kEntry, sizeof(kEntry), reinterpret_cast<void*>(&pad_update), DecompKind::Leaf};
    fn.body_ok = &pad_update_body_ok;
    decomp_add(fn);
}
