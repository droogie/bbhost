// What the camera settings hold of the follow camera's own turns, in our step
// (decomp/camera/follow_camera.cpp) alone: Camera auto-rotate, Camera avoids
// walls and Lock-on button recenters. The differential beside the game's code
// (follow_camera_test.cpp) covers the turns the game's code can hold too; what
// ours adds has nothing there to be compared with, so this one needs no eboot.
// The few things the step reads and calls of the game stand in memory of the
// test's own at the addresses they have in the game.
#include "decomp/decomp.h"
#include "engine/camera_target.h"
#include "engine/frame_rate_step.h"
#include "engine/mouse_camera.h"
#include "engine/mouse_camera_step.h"
#include "engine/mouse_camera_stubs.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>

#include <sys/mman.h>

void follow_cam_update(std::uint8_t* cam, std::uint8_t* chr, void* world, float dt);
// The step's other references into bbhost, which the test does not run.
std::uint64_t g_decomp_slide = 0x400000;
void decomp_add(const DecompFunction&) {}
void mouse_camera_compare_begin() { mouse_camera::begin_update(); }

namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

int g_failed = 0;
void check(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "ok" : "FAILED", what);
    if (!ok) ++g_failed;
}

template <class T>
void put(u8* p, std::size_t at, T v) {
    std::memcpy(p + at, &v, sizeof v);
}
float get(const u8* p, std::size_t at) {
    float v;
    std::memcpy(&v, p + at, 4);
    return v;
}
void put3(u8* p, std::size_t at, float x, float y, float z, float w) {
    put(p, at, x);
    put(p, at + 4, y);
    put(p, at + 8, z);
    put(p, at + 12, w);
}

// ---- the game's part --------------------------------------------------------

float host_fsin(u32 quadrant, u32, float x) { return (quadrant & 1) ? std::cos(x) : std::sin(x); }
float host_atan2f(float y, float x) { return std::atan2(y, x); }
float host_tanf(float x) { return std::tan(x); }
void quat_from_axis_angle(float* out, const float*, float) { std::memset(out, 0, 16); }
// The character never turns here: the matrix is its position alone.
void matrix_from_transform(const float* transform, float* m) {
    std::memset(m, 0, 64);
    m[0] = m[5] = m[10] = 1.0f;
    std::memcpy(m + 12, transform, 16);
}
// A wall on one side: of the step's two side probes, the first hits.
int g_casts = 0;
bool side_wall(void*, u32, const float*, const float*, float* hit, float*, float, float* fraction) {
    if (hit) return false;  // the camera's own collision
    *fraction = 0.5f;
    return g_casts++ % 2 == 0;
}

u8* at(u64 bn) { return reinterpret_cast<u8*>(static_cast<std::uintptr_t>(bn)); }
template <class F>
void stub(u64 bn, F* f) {
    u8* p = at(bn);  // jmp [rip+0]
    p[0] = 0xff;
    p[1] = 0x25;
    std::memset(p + 2, 0, 4);
    put(p, 6, reinterpret_cast<u64>(f));
}

alignas(16) u8 g_gsm[0x20], g_repo[0xa00], g_chr[0x400], g_ctrl[0x300], g_box[0x80], g_physics[0x400], g_pad[0x80];

bool make_game() {
    constexpr u64 lo = 0x400000, hi = 0x5a00000;
    void* p = mmap(at(lo), hi - lo, PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
    if (p != at(lo)) return false;
    stub(0x2fbe518, &host_fsin);
    stub(0x2fbe648, &host_tanf);
    stub(0x2fbe698, &host_atan2f);
    stub(0x848e80, &quat_from_axis_angle);
    stub(0x83d4d0, &matrix_from_transform);
    stub(0x1c090e0, &side_wall);
    put(at(0x5956678), 0, &g_gsm[0]);
    put(at(0x5940340), 0, &g_repo[0]);  // no LockCamParam in it: the camera keeps its values
    put(at(0x4d25e68), 0, 0.1f);
    put(at(0x4d25e94), 0, 1.0f / 30.0f);
    at(0x5527a94)[0] = 1;  // steers around walls
    at(0x183dcfe)[0] = 1;
    put(g_chr, 0x58, &g_ctrl[0]);
    put(g_chr, 0x3b0, &g_box[0]);
    put(g_box, 0x68, &g_physics[0]);
    put(g_ctrl, 0x80, &g_pad[0]);
    g_physics[0x326] = 1;  // turns about Y alone
    return true;
}

// ---- a camera ---------------------------------------------------------------

constexpr float kDt = 1.0f / 30.0f, kDistance = 4.0f, kYawSpeed = 2.0f, kRelease = 0.5f;
constexpr std::size_t kPoint = 0x100, kWeight = 0x130, kPitch = 0x140, kYaw = 0x144,
                      kPitchReference = 0x150;

struct Camera {
    alignas(16) u8 b[0x350]{};
    float x = 0.0f, y = 0.0f, z = 0.0f;  // the character's place: across the view, up, and along it
    float climb = 0.0f, ahead = 0.0f;    // and its speed up and along (m/s)

    // Behind the character, looking along +Z, at rest.
    Camera() {
        put3(b, 0x10, 1, 0, 0, 0);
        put3(b, 0x20, 0, 1, 0, 0);
        put3(b, 0x30, 0, 0, 1, 0);
        for (std::size_t p : {0x40u, 0xe0u, 0xf0u, 0x100u}) put3(b, p, 0, 0, -kDistance, 1);
        for (std::size_t p : {0x90u, 0xa0u, 0xb0u, 0xc0u, 0xd0u}) put3(b, p, 0, 0, 0, 1);
        put(b, 0x50, 0.75f);
        for (std::size_t p : {0x180u, 0x184u, 0x188u}) put(b, p, kDistance);
        put(b, 0x18c, 0.2f);
        for (std::size_t p : {0x198u, 0x19cu, 0x1a0u}) put(b, p, 0.4f);           // the chases' weights a frame
        put(b, 0x1a4, 0.3f);
        put(b, 0x1a8, 0.9f);
        for (std::size_t p : {0x1acu, 0x1b0u, 0x1b4u, 0x1b8u, 0x1c4u, 0x1c8u, 0x1ccu}) put(b, p, 0.2f);
        put(b, 0x1d8, 0.2f);
        put(b, 0x1dc, 0.2f);
        put(b, 0x1e0, 0.2f);
        put(b, 0x1e4, kRelease);
        put(b, 0x1e8, 0.5f);
        put(b, 0x1ec, 1.2f);
        put(b, 0x1f0, -1.2f);
        put(b, 0x1f4, 1.2f);
        put(b, 0x1f8, -1.2f);
        put(b, 0x200, 1.0f);
        for (std::size_t p = 0x204; p <= 0x230; p += 4) put(b, p, kYawSpeed);
        put(b, 0x240, 0.2f);
        put(b, 0x268, 1.0f);
        put(b, 0x29c, 3.0f);
        put(b, 0x2a4, 3.0f);
        put(b, 0x2b0, 3.0f);
        put(b, 0x2b8, 0.5f);
        put(b, 0x2bc, 3.0f);
        put(b, 0x2c0, 0.2f);
        put(b, 0x2c4, 0.3f);
        for (std::size_t p : {0x320u, 0x324u, 0x328u}) put(b, p, -1);
        b[0x334] = 1;
    }
    // A frame: the character's run across the view (m/s) and the stick's yaw.
    void step(u32 flags, float run, float stick, void* world = nullptr) {
        x += run * kDt;
        y += climb * kDt;
        z += ahead * kDt;
        put3(g_physics, 0x1e0, x, y, z, 1);
        put(g_pad, 0x44, stick);
        std::memset(g_gsm, 0xff, sizeof g_gsm);
        mouse_camera::g_flags.store(flags);
        g_casts = 0;
        follow_cam_update(b, g_chr, world, kDt);
    }
    float yaw() const { return get(b, kYaw); }
    float pitch() const { return get(b, kPitch); }
    float weight() const { return get(b, kWeight); }
    // How far the camera stands from where it wants to be.
    float lag() const { return std::hypot(get(b, 0xf0) - get(b, kPoint), get(b, 0xf8) - get(b, kPoint + 8)); }
};

constexpr u32 kPatch = mouse_camera::kHoldAutoRotation | mouse_camera::kHoldWallTurn;  // the community patch's
constexpr u32 kHeld = kPatch | mouse_camera::kSteadyHold;                              // ours (engine/mouse_camera.cpp)

// Running sideways with the stick half over: how far the yaw turned.
float sprint_turn(u32 flags, float run, float stick) {
    Camera c;
    for (int f = 0; f < 15; ++f) c.step(flags, run, stick);
    return c.yaw();
}

// Running or climbing with the stick over sideways alone for a second: how far
// that moved the pitch from the one it had, looking down 17 degrees.
float pan_pitch(u32 flags, float climb, float ahead) {
    Camera c;
    put(c.b, kPitch, 0.3f);
    put(c.b, kPitchReference, 0.3f);
    for (int f = 0; f < 90; ++f) c.step(flags, 0.0f, 0.0f);
    c.climb = climb;
    c.ahead = ahead;
    for (int f = 0; f < 60; ++f) c.step(flags, 0.0f, 0.0f);
    const float before = c.pitch();
    for (int f = 0; f < 30; ++f) c.step(flags, 0.0f, 0.5f);
    return c.pitch() - before;
}

}  // namespace

int main() {
    if (!make_game()) {
        std::printf("follow_camera_hold: 0x400000 is taken\n");
        return 1;
    }

    {
        const float still = sprint_turn(kHeld, 0.0f, 0.5f), right = sprint_turn(kHeld, 6.0f, 0.5f), left = sprint_turn(kHeld, -6.0f, 0.5f);
        const float patch_right = sprint_turn(kPatch, 6.0f, 0.5f), patch_left = sprint_turn(kPatch, -6.0f, 0.5f);
        std::printf("half a stick for 0.5 s: %.3f rad standing, %.3f and %.3f running either way; by the patch's hold %.3f and %.3f\n",
                    still, right, left, patch_right, patch_left);
        check(std::fabs(still - 0.5f * kYawSpeed * 0.5f) < 1e-3f, "the stick turns the camera at its speed");
        check(std::fabs(right - still) < 1e-3f && std::fabs(left - still) < 1e-3f, "and as far while the character runs sideways");
        check(std::fabs(patch_right - patch_left) > 0.2f, "which the read-back the patch leaves in does not");
    }
    {
        const struct { const char* name; float climb, ahead; } moves[] = {
            {"running away", 0.0f, 6.0f}, {"running toward the camera", 0.0f, -6.0f}, {"up a slope", 3.0f, 5.2f}, {"down one", -3.0f, 5.2f}};
        float most = 0.0f, least_patch = 1e9f;
        for (const auto& m : moves) {
            const float held = pan_pitch(kHeld, m.climb, m.ahead), patch = pan_pitch(kPatch, m.climb, m.ahead);
            std::printf("a second's pan, %s: the pitch moves %.3f rad; by the patch's hold %.3f\n", m.name, held, patch);
            most = std::fmax(most, std::fabs(held));
            least_patch = std::fmin(least_patch, std::fabs(patch));
        }
        check(most < 0.05f, "turning the camera sideways leaves its pitch, on the flat and on a slope");
        check(least_patch > 0.1f, "which by the patch's hold it does not");
    }
    {
        Camera held, patch;
        float yaw = 0.0f;
        for (int f = 0; f < 60; ++f) {
            held.step(kHeld, 6.0f, 0.0f);
            patch.step(kPatch, 6.0f, 0.0f);
            yaw = std::fmax(yaw, std::fabs(held.yaw()));
        }
        std::printf("running untouched: %.3f m behind; by the patch's hold %.3f\n", held.lag(), patch.lag());
        check(yaw < 1e-4f, "running sideways turns nothing");
        check(held.weight() == 1.0f && held.lag() < 0.05f, "and the camera settles behind the character before the stick is touched");
        check(patch.lag() > 0.1f, "which by the patch's hold it does not");
    }
    {
        // Lock-on, a quarter turn away, after free play.
        const auto lock = [](u32 flags, int frames) {
            Camera c;
            c.step(flags, 0.0f, 0.5f);
            for (int f = 0; f < 60; ++f) c.step(flags, 0.0f, 0.0f);
            for (int f = 0; f < frames; ++f) {
                c.b[0x260] = 1;
                put3(c.b, 0x250, 10, 0, 0, 1);
                c.step(flags, 0.0f, 0.0f);
            }
            return c;
        };
        const Camera held = lock(kHeld, 30), patch = lock(kPatch, 30), game = lock(0, 30);
        std::printf("locked on for a second: the return's weight %.3f, the game's %.3f; by the patch's hold %.3f\n", held.weight(),
                    game.weight(), patch.weight());
        check(held.weight() == game.weight() && held.weight() == 0.0f, "lock-on eases the camera as the game does");
        check(patch.weight() == 1.0f, "which by the patch's hold it does not");
        Camera after = held;
        float last = after.weight(), most = 0.0f;
        for (int f = 0; f < 30; ++f) {
            after.step(kHeld, 0.0f, 0.0f);
            most = std::fmax(most, after.weight() - last);
            last = after.weight();
        }
        check(last == 1.0f && most < 1.5f * kDt / kRelease, "and lets go of it over the release time, not at once");
    }
    {
        const auto press = [](u32 flags) {
            Camera c;
            for (int f = 0; f < 15; ++f) c.step(flags, 0.0f, 0.5f);
            const float before = c.yaw();
            c.b[0x262] = 1;
            for (int f = 0; f < 60; ++f) c.step(flags, 0.0f, 0.0f);
            // Behind the character is its own frame's -Z: half a turn round.
            return std::pair{before, c.yaw()};
        };
        const auto [on_before, on_after] = press(kHeld);
        const auto [off_before, off_after] = press(kHeld | mouse_camera::kNoRecentre);
        check(std::fabs(on_after - on_before) > 1.0f, "the lock-on button turns the camera behind the character with auto-rotation held");
        check(std::fabs(off_after - off_before) < 1e-4f, "and leaves it when set not to");
        Camera c;
        c.b[0x262] = 1;
        c.step(kHeld | mouse_camera::kNoRecentre, 0.0f, 0.5f);
        check(std::fabs(c.yaw() - 0.5f * kYawSpeed * kDt) < 1e-4f, "the stick turning it in the same frame");
    }
    {
        int world = 0;
        const auto wall = [&world](u32 flags) {
            Camera c;
            c.b[0x28c] = 1;
            for (int f = 0; f < 15; ++f) c.step(flags, 0.0f, 0.0f, &world);
            return std::fabs(c.yaw());
        };
        check(wall(0) > 0.05f, "the camera turns away from a wall");
        check(wall(kHeld) < 1e-4f, "not with auto-rotation held");
        check(wall(kHeld & ~mouse_camera::kHoldWallTurn) > 0.05f, "but there too with Camera avoids walls On");
        check(wall(mouse_camera::kHoldWallTurn) < 1e-4f, "and never with it Off");
    }
    return g_failed ? 1 : 0;
}
