#include "guest_abi.h"
#include "core/profile.h"
#include "engine/frame_rate.h"
#include "engine/frame_timing.h"
#include "engine/frame_rate_step.h"
#include "engine/fg_pace.h"
#include "engine/steady_pace.h"
#include "engine/frame_clock.h"
#include "engine/uncapped_limit.h"
#include "engine/frame_tick.h"
#include "engine/sfx_schedule.h"
#include "engine/sound_wake.h"
#include "engine/cloth_wind.h"
#include "engine/wind_pace.h"
#include "decomp/decomp.h"
#include "decomp/sfx/step_gate.h"
#include "decomp/sfx/node_emit.h"
#include "decomp/tasks/runner.h"
#include "decomp/gx/water_gate.h"
#include "engine/np_test.h"
#include "engine/event_flags.h"
#include "engine/player_data.h"
#include "engine/lua_events.h"
#include "engine/world_chr.h"
#include "engine/chr_rate.h"
#include "engine/params.h"
#include "engine/paramdef.h"
#include "engine/sprj_flipper.h"
#include "engine/loading.h"
#include "engine/patch_manifest.h"
#include "engine/safe_place.h"
#include "engine/change_appearance.h"
#include "engine/rebirth.h"

#include "core/config.h"
#include "core/elf.h"
#include "core/memory.h"
#include "core/host_clock.h"
#include "host/perf_meter.h"
#include "host/pace_trace.h"
#include "host/gxvk_lists.h"
#include "core/portable.h"
#include "engine/addr.h"
#include "engine/graphics_patch.h"
#include "hle/hle.h"
#include "hle/modules.h"
#include "host/frame_stats.h"
#include "host/framegen.h"
#include "host/gpu.h"
#include "host/plugins.h"
#include "host/options.h"
#include "host/settings.h"
#include "host/window.h"
#include "log.h"

#include <x86intrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <string>
#include <vector>

namespace {

// BBHOST_DEV_SPEED (frame_rate_dev_speed_on): the speed it starts at, 0 off.
float dev_speed_env() {
    const char* e = std::getenv("BBHOST_DEV_SPEED");
    if (!e || !*e) return 0.0f;
    const float v = static_cast<float>(std::atof(e));
    return v >= 0.1f && v <= 4.0f ? v : 1.0f;
}
const float g_dev_speed_start = dev_speed_env();
std::atomic<float> g_time_scale{g_dev_speed_start > 0.0f ? g_dev_speed_start : 1.0f};

constexpr std::uint64_t kFrameManager = 0x2434770;
constexpr std::uint8_t kFrameManagerPrologue[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41,
                                                  0x55, 0x41, 0x54, 0x53, 0x48, 0x83, 0xec, 0x38};
constexpr std::uint32_t kModeSixty = 2;

// The game's pace: 30 (its own) or a fixed rate (60 to 960, or Uncapped's: the
// display's refresh rate; the game's mode 2 with a 1/fps target). Kyo's FPS++
// lists for 1.09 (60 and 90 FPS++ 1.0,
// and his 1.3 lists with yogesh1239's high-FPS fixes) are the source of most
// of what follows; every value and code site is checked against the eboot's
// bytes before anything is written, and each is done natively - values for
// the rate, loads and in-place rewrites, no new code in the image.
//
// The game's task step is a fixed 1/30 a frame (sub_2418d20's step-info,
// 0x2418e36); the 60 FPS++ cave (0x2418e3d, sixty_fps_sites.inc) replaces it
// with the measured frame time clamped to [target, 1/30] and keeps that in a
// slot (0x575a908) that the steps the game builds for itself read instead of
// their 1/30 (the list's own loads, and kFrameTimeSites: the physics and AI
// worlds, the ragdoll/clip drive, grass). What is not a step is converted:
//
// The game's fixed steps as values: every site the "60 FPS++" list gives a
// float constant, as the value it had and the value it gets at 60. 83 are
// 1/30 s steps made 1/60, 30 are 30 a second made 60; the rest are per-frame
// weights and decays retuned to the shorter frame (0.1 -> 0.05, 0.95 ->
// 0.9747...). Some are immediates in instructions, some constants in .rodata;
// each is checked for its old value before anything is written, and one
// mismatch leaves the game at 30. The list's code rewrites are kSixtySites
// below. Above 60 the ones in kRated follow the rate - the .rodata ones written
// from each frame's time - and the rest keep their 60 value, as Kyo's 90 and
// 120 lists hold them; that rule was his ("the known-good 120 FPS++ block
// holds 1/60 at these same addresses while running correctly at ~120 fps"),
// and the physics world's step (kFrameTimeSites) was one it got wrong, so a
// site leaves it only once its system is read.
//
// Not every 1/30 in the game is a step. A duration the data gives in frames
// (an event's "wait N frames", a light's fade frames, param fields) becomes
// seconds as `vcvtsi2ss; vmulss [1/30]`, and what holds it counts down by
// the frame's real seconds (the event wait: sub_1bc8630 makes it, sub_1bb5830
// subtracts the step) - so 1/30 is right at any frame rate. An earlier
// version of the list pointed 22 of those loads at the measured frame time
// and set 15 of their constants to 1/60 (halving the durations at 60), and
// two more conversions (0x4caf1c0, 0x4d27284) to 1/15 (doubling them): one
// "wait N frames" command ran four times as long by one path as by the
// other. Kyo's later list leaves them all at 1/30, and so does this table -
// with three more his 1.3 list (from yogesh1239's timing measurements) puts
// back: 0x4c88688 (a count of 1/30 s frames in sub_11ca140's rate sums) and
// the two shortest-duration floors max(t, 1/30) at 0x12f06f1 and 0x12f6992,
// which at 1/60 let the durations they guard run at half length.
// Three per-frame amounts the lists leave at 1/30 are made per-frame here
// instead: the debug camera's step (0x1972a80), the target bank's refresh
// accumulator (0x4d2577c, read through the frame's time below anyway), and
// the follow camera's chase-rate ease (0x4d25e94: 1 - (1 - 1/30)^(30 dt)).
// The physics world's expected minimum step (hkpWorldCinfo, 0x0f383ca) is a
// tolerance hint at 1/fps; 0x4d29170's step is read by one load, the
// effects' (kSfxStepLoad), which reads a step of ours instead.
// Not here: the effects' rate. The effect manager's constructor (sub_26fb190)
// stores 30.0 at its +0 (the immediate at 0x26fb39f) and the GPU particle
// update multiplies elapsed seconds by 0x4cad7fc (30.0): both turn effect
// data, written in 30 fps frames, into seconds - an emitter's interval is its
// frames / 30 counted down by elapsed time - so they are the data's rate, not
// the game's. The FPS++ lists set both to 60, which halved every frame-given
// interval and lifetime of the sfx emitters and ran GPU particles at twice
// their speed; Dark Souls III on PC, at 60, keeps the same constructor's 30.
// The FX particle system steps by the frame's time and reads neither.
struct Constant {
    std::uint32_t at;
    std::uint32_t was, now;  // the eboot's value, and the one at 60
};
constexpr Constant kConstants[] = {
    {0x0a3fc3f, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x0f383ca, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x12b5458, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x12b55b6, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x13734f3, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x13ef51c, 0x41f00000, 0x42700000},  // 30 -> 60
    {0x13ef6ec, 0x41f00000, 0x42700000},  // 30 -> 60
    {0x16efe5c, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x183a4c3, 0x3dcccccd, 0x3d4ccccd},  // 0.1 -> 0.05
    {0x183a4cd, 0x3dcccccd, 0x3d4ccccd},  // 0.1 -> 0.05
    {0x183a4d7, 0x3e99999a, 0x3d4ccccd},  // 0.3 -> 0.05
    {0x183a4e1, 0x3dcccccd, 0x3d4ccccd},  // 0.1 -> 0.05
    {0x183a4f5, 0x3dcccccd, 0x3d4ccccd},  // 0.1 -> 0.05
    {0x183a4ff, 0x3dcccccd, 0x3d4ccccd},  // 0.1 -> 0.05
    {0x183a509, 0x3cf5c28f, 0x3c75c28f},  // 0.03 -> 0.015
    {0x183a527, 0x3dcccccd, 0x3e4ccccd},  // 0.1 -> 0.2
    {0x183a531, 0x3e99999a, 0x3e4ccccd},  // 0.3 -> 0.2
    {0x183a53b, 0x3e99999a, 0x3e19999a},  // 0.3 -> 0.15
    {0x183a649, 0x3f860a92, 0x3f32b8c2},  // 1.0472 -> 0.698132
    {0x183a653, 0x3d75c28f, 0x3d23d70a},  // 0.06 -> 0.04
    {0x183a65d, 0x3dcccccd, 0x3e19999a},  // 0.1 -> 0.15
    {0x183a8c1, 0x3dcccccd, 0x3d4ccccd},  // 0.1 -> 0.05
    {0x183a8cb, 0x3e800000, 0x3d4ccccd},  // 0.25 -> 0.05
    {0x183a8d5, 0x3e99999a, 0x3d4ccccd},  // 0.3 -> 0.05
    {0x183a8df, 0x3e99999a, 0x3d4ccccd},  // 0.3 -> 0.05
    {0x183a8f3, 0x3dcccccd, 0x3d4ccccd},  // 0.1 -> 0.05
    {0x183a8fd, 0x3e800000, 0x3d4ccccd},  // 0.25 -> 0.05
    {0x183a907, 0x3cf5c28f, 0x3c75c28f},  // 0.03 -> 0.015
    {0x183a925, 0x3ecccccd, 0x3e4ccccd},  // 0.4 -> 0.2
    {0x183a92f, 0x3ecccccd, 0x3e4ccccd},  // 0.4 -> 0.2
    {0x183a939, 0x3e99999a, 0x3e19999a},  // 0.3 -> 0.15
    {0x183aa47, 0x3f860a92, 0x3f32b8c2},  // 1.0472 -> 0.698132
    {0x183aa51, 0x3d75c28f, 0x3d23d70a},  // 0.06 -> 0.04
    {0x183aa5b, 0x3e99999a, 0x3e19999a},  // 0.3 -> 0.15
    {0x1972a80, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ab67ef, 0x41f00000, 0x42700000},  // 30 -> 60
    {0x1bf9b74, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1c0ca9a, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1daa65e, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ea4003, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ea40a0, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ea4146, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ea49ce, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ea4bda, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ea5248, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ea5476, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ea552d, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ea57c0, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ea5ac5, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ea6015, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ea6045, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ea6275, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ea62a5, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ea632f, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1eb540b, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1eb54dc, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1eb90aa, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1eb9117, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ebb111, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ebf0d3, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ec3f69, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ec3f9a, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ec3fd8, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ec4009, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ec404e, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ec40a4, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ec40e0, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ec4136, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ec4167, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ec41a5, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1ec41dc, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1f032f2, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1f03762, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1f6aa32, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x1f96d9a, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x200d8e2, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x200e142, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x200e2d4, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x200fa52, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x20119d2, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x2012652, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x20127cc, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x2012932, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x2012ac4, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x2012c32, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x203acb7, 0x41f00000, 0x42700000},  // 30 -> 60
    {0x222bcd7, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x23dd026, 0x41f00000, 0x42700000},  // 30 -> 60
    {0x23dede6, 0x41f00000, 0x42700000},  // 30 -> 60
    {0x2418e39, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x2418f38, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x243460c, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x243485f, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x2434883, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x24348b8, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x25df519, 0x3c888889, 0x3c088889},  // 0.0166667 -> 0.00833333
    {0x4b349e4, 0x3d23d70a, 0x3ca3d70a},  // 0.04 -> 0.02
    {0x4b349e8, 0x3d23d70a, 0x3ca3d70a},  // 0.04 -> 0.02
    {0x4b349f0, 0x3d23d70a, 0x3ca3d70a},  // 0.04 -> 0.02
    {0x4b349f4, 0x3d23d70a, 0x3ca3d70a},  // 0.04 -> 0.02
    {0x4b349fc, 0x3cf5c28f, 0x3c75c28f},  // 0.03 -> 0.015
    {0x4b34a00, 0x3cf5c28f, 0x3c75c28f},  // 0.03 -> 0.015
    {0x4befdcc, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x4c9f358, 0x41f00000, 0x42700000},  // 30 -> 60
    {0x4cad65c, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x4cad660, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x4cad664, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x4ccc3f4, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x4cf6420, 0x3dcccccd, 0x3d4ccccd},  // 0.1 -> 0.05
    {0x4cf6424, 0x3dcccccd, 0x3d4ccccd},  // 0.1 -> 0.05
    {0x4cf6428, 0x3dcccccd, 0x3d4ccccd},  // 0.1 -> 0.05
    {0x4cf642c, 0x3dcccccd, 0x3d4ccccd},  // 0.1 -> 0.05
    {0x4d2577c, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x4d25e68, 0x3dcccccd, 0x3d523176},  // 0.1 -> 0.0513167 (1 - 0.9^(1/2))
    {0x4d25e94, 0x3d088889, 0x3c89b0c3},  // 0.0333333 -> 0.0168070
    {0x4d265fc, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x4d26618, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x4d27554, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x4d275f4, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x4d27c4c, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x4d28e98, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x4d29170, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x4d29b80, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
    {0x4d29e74, 0x3d088889, 0x3c888889},  // 0.0333333 -> 0.0166667
};

// The constants above that follow the rate, and how; the rest of the table
// keeps its 60 value at every rate above 30. `each_frame`: .rodata the game
// reads where it uses it, written again every frame from the frame's seconds
// at every converted rate (the same clamped frame time the FPS++ cave hands
// the game's task step: each_frame below), so it follows a frame that ran
// long as the task step does. The others are code immediates
// or tied to a frame count (0x4cf6420, a tenth of 0x192c405's interval a
// frame) and take the rate's value.
enum class Kind : std::uint8_t {
    Step,    // a frame's seconds: dt
    Amount,  // an amount a frame, the game's own at 30 a second: was * 30 dt
    Decay,   // a smoothing weight a frame: 1 - (1 - was)^(30 dt)
    Keep,    // a share kept a frame: was^(30 dt), the same share kept a second
    Rate,    // a count a second the game wrote as 30 (frames in a second): was / (30 dt)
};
struct Rated {
    std::uint32_t at;
    Kind kind;
    bool each_frame;
};
constexpr Rated kRated[] = {
    // The physics world's expected minimum step (hkpWorldCinfo, sub_f38300):
    // a tolerance hint, 1/fps (Kyo's 90 and 120: 1/90, 1/120).
    {0x0f383ca, Kind::Step, false},
    // The debug camera's step: a code immediate.
    {0x1972a80, Kind::Step, false},
    // The ragdoll keyframe controller's drive step (sub_1c0c2b0, an
    // hkaRagdollRigidBodyController's +0x60, checked > 0 at 0xae461a): the
    // physics world's step, which now follows the frame.
    {0x1c0ca9a, Kind::Step, false},
    // YEBIS's elapsed time once more: the post-process context's +4 (set to
    // 1/60 here in its initialisation, 0x25df516, and never again) is stored
    // into CPostEffect+0x6ac every frame (0x25d7e56) after the write of
    // 0x4d2979c's value (0x25d6af0, kDtLoads), so it is the one the eye
    // adaptation and afterimage decays read; half a frame, at the rate's value.
    {0x25df519, Kind::Amount, false},
    // Character creation's model preview (ChrMake_BG's update, sub_1f07870,
    // also the Dream mirror's: engine/change_appearance.h): each frame the
    // right stick is held (its axis past a threshold, 0x1ee4ef0) it turns the
    // model by a step from this table - three per view at 0x4b349e0 (the zoom,
    // the turn about one axis, about the other), the row the view's (+0xae8) -
    // so at 60 the model turned twice as fast as at 30, at 120 four times. The
    // lea at 0x1f079ef is the table's one reader. The zoom column (+0) keeps
    // the game's value: L2/R2 are read through the button bindings
    // (0x1391c60, 0x1ee5230), and scaled to the frame its pace went wrong.
    {0x4b349e4, Kind::Amount, true},
    {0x4b349e8, Kind::Amount, true},
    {0x4b349f0, Kind::Amount, true},
    {0x4b349f4, Kind::Amount, true},
    {0x4b349fc, Kind::Amount, true},
    {0x4b34a00, Kind::Amount, true},
    // A tenth of the change over 0x192c3ff's 10-frame interval, a frame: it
    // and the interval (kCounts) go together, 1/20 and 20 at 60, 1/30 and 30
    // at 90, 1/40 and 40 at 120.
    {0x4cf6420, Kind::Amount, false},
    {0x4cf6424, Kind::Amount, false},
    {0x4cf6428, Kind::Amount, false},
    {0x4cf642c, Kind::Amount, false},
    // The follow camera's distance ease, 0.1 a frame at 30 (0x183af8c); Kyo's
    // first 60 list held 0.025, half the 60 value (his 1.3: scaled by dt).
    {0x4d25e68, Kind::Decay, true},
    // The follow camera's chase-rate ease (0x183e2b3: value += (target - value) * w).
    {0x4d25e94, Kind::Decay, true},
    // The per-frame values that were here (the sprint's wall test, remote
    // characters' locomotion, the hitbox velocity, the targeting ring, the
    // bone impulse, the UI steps, the ghosts' fade, YEBIS's frame time,
    // momentum, the sprint ramps and the slope slide) are read through
    // kDtLoads' slots instead; 0x4d2577c and 0x4d29170, whose loads the 60
    // FPS++ sites point at the frame-time slot, need nothing.
};
constexpr bool rated_in_constants() {
    for (const Rated& r : kRated) {
        bool found = false;
        for (const Constant& c : kConstants) found = found || c.at == r.at;
        if (!found) return false;
    }
    return true;
}
static_assert(rated_in_constants(), "every rated value is one of kConstants (its old value is checked there)");

// With the frame clock on (BBHOST_FRAME_CLOCK=1, engine/frame_clock.h): the
// values above that the tables write once, for the rate chosen at start, that
// keep the game's value instead - the game's is right at every frame length,
// or what reads it converts it every frame from the clock. kConstants leaves
// them as the game has them. Each has a switch of its own (=0) that writes the
// start-time value, as with the clock off, and so does a decomp that is not in
// place (frame_rate_install_late).
enum class Handover : std::uint8_t {
    Game,    // the game's value is right at every rate
    Decomp,  // its reader is a decomp of ours that converts it every frame
    Load,    // its one load reads a slot of ours instead (kClockLoads)
    Wake,    // its thread is woken by the frame instead (engine/sound_wake.h)
};
struct HandedOver {
    std::uint32_t at;
    Handover how;
    const char* env;               // =0: the start-time value, as with the clock off
    const char* decomp = nullptr;  // Decomp: the decomp, by its name on the list
    bool by_default = false;       // handed back with the clock off too (its decomp is on by default)
};
constexpr HandedOver kHandedOver[] = {
    // A physics world's expected shortest step (sub_a3fad0's cinfo, +0x70,
    // beside an expected top speed of 200 at +0x68): the two size how far a
    // body's bounds grow for a step, so the longest step the clock takes - the
    // game's 1/30 - is the safe one at every rate (the lists' 1/60 grew them
    // half as far).
    {0x0a3fc3f, Handover::Game, "BBHOST_PHYSICS_HINTS"},
    // hknp's default solver step (sub_f38300's cinfo, +0xd4): a seed. The
    // world's constructor hands it to the solver's step setup once
    // (sub_f51670 at 0xf51a28, to 0xf6fa20), and every step sets the solver's
    // step again from its own input's dt (sub_f597d0 at 0xf59cc0), which the
    // physics world's frame-time site makes the frame's.
    {0x0f383ca, Handover::Game, "BBHOST_PHYSICS_HINTS"},
    // The ragdoll keyframe controller's step (the constructor's 1/30 at
    // 0x1c0ca97): its drive's decomp hands the keyframe step the frame clock's
    // step for it, every frame (decomp/physics/ragdoll_drive.cpp). On by
    // default, the clock on or off, since 2026-12-17: at a cap the PC does not
    // reach (960 set, 110 made) the rate's step had the drive's gains act nine
    // times a frame - a body on its animation, a corpse, jumping.
    {0x1c0ca9a, Handover::Decomp, "BBHOST_RAGDOLL_STEP", "sub_ae4600", true},
    // YEBIS's elapsed time (the post-process context's +4, set once at
    // 0x25df516): its setter's decomp stores the game's 1/60 times the frame in
    // 30 fps frames, every frame (decomp/yebis/ppfx_setters.cpp).
    // On by default since 2026-12-17 (as the ragdolls' drive): at a 960 cap with 115 frames made, the eye adaptation
    // and the afterimage ran at an eighth of their speed.
    {0x25df519, Handover::Decomp, "BBHOST_YEBIS_STEP", "ppfx_sub_fb2800", true},
    // YEBIS's lens simulation (LensSimu, sub_125d370) takes a frame rate - the
    // 30 here, in s = 30 / p[0x1c] x p[0x18] - which the 60 FPS++ list holds at
    // 60 at every rate above 30: its one load reads the frame's 1/dt through a
    // slot instead (kClockLoads, Rate). What reads s is not known yet: a camera
    // turn at 144 blurs the same with 144 or 60 there (2026-10-31).
    {0x4c9f358, Handover::Load, "BBHOST_LENS_BLUR_RATE"},
    // The replay ghosts' move and turn a frame, a tenth of a sample's change
    // (0x192c57d's vmovaps, ReplayManipulator's update): its decomp moves a
    // ghost by that tenth times the frame in 30 fps frames, every frame, and
    // counts the samples in 30 fps frames of game time (kCountsHandedOver),
    // so it plays at the 3 samples a game second it was recorded at
    // (decomp/chr/replay_manipulator.cpp). On by default, the clock on or
    // off.
    {0x4cf6420, Handover::Decomp, "BBHOST_REPLAY_STEP", "sub_192c390", true},
    {0x4cf6424, Handover::Decomp, "BBHOST_REPLAY_STEP", "sub_192c390", true},
    {0x4cf6428, Handover::Decomp, "BBHOST_REPLAY_STEP", "sub_192c390", true},
    {0x4cf642c, Handover::Decomp, "BBHOST_REPLAY_STEP", "sub_192c390", true},
};
constexpr bool handed_over_in_constants() {
    for (const HandedOver& h : kHandedOver) {
        bool found = false;
        for (const Constant& c : kConstants) found = found || c.at == h.at;
        if (!found) return false;
    }
    return true;
}
static_assert(handed_over_in_constants(), "every value handed back is one of kConstants (its old value is checked there)");
constexpr const HandedOver* handed_over(std::uint32_t at) {
    for (const HandedOver& h : kHandedOver)
        if (h.at == at) return &h;
    return nullptr;
}

// The list's other value changes. Counts that follow the rate: a countdown
// of 10 frames (0x192c3ff's movl into +0xf8), the default of 5 an int setting
// is read with (0x1929675's mov edx, before sub_24eba00), a worker's
// usleep(33000) in a polling loop (0x25629f0), and the sound system's update
// time. That thread (MagicOrchestra over FMOD, its loop 0x2c00e30) updates
// every MainThreadUpdateTime us, read from the text config at 0x4b33b40 into
// +0x8d4 (sub_2bf67f0, strtol base 10; the engine's own default is 16666).
// Bloodborne ships 33333: at 60 the game posts two frames of sound requests
// per update, and some attack sounds played half as often as at 30
// (2026-09-30). The digits, in place: one update a frame at every rate (960:
// 01041).
enum class Count : std::uint8_t {
    Frames,  // was * fps / 30
    Micros,  // was * 30 / fps
    Digits,  // Micros, as five ASCII digits
};
struct Counted {
    std::uint32_t at;
    std::uint8_t n;
    std::uint32_t was;
    Count kind;
};
constexpr Counted kCounts[] = {
    {0x192c405, 4, 10, Count::Frames},
    {0x1929676, 4, 5, Count::Frames},
    {0x25629f1, 4, 33000, Count::Micros},
    {0x4b33c51, 5, 33333, Count::Digits},
};

// With the frame clock on, as kHandedOver for the values: the counts above
// that keep the game's, because what counts them counts game time instead,
// or because they never followed the frame. Each has a switch of its own
// (=0) that writes the rate's count at start, as with the clock off, and so
// does a decomp or a hook that is not in place.
struct CountHandedOver {
    std::uint32_t at;
    Handover how;
    const char* env;
    const char* decomp = nullptr;  // Decomp: the decomp, by its name on the list
    bool by_default = false;       // handed back with the clock off too (its decomp is on by default)
};
constexpr CountHandedOver kCountsHandedOver[] = {
    // The replay ghosts' 10 frames a sample: its decomp counts them in the
    // 30 fps frames of game time its frames begin (frame_clock's ticks30), 3
    // samples a game second, as the recorder took them (sub_1d09b40 takes one
    // each 1/3 s of the steps it is handed).
    {0x192c405, Handover::Decomp, "BBHOST_REPLAY_STEP", "sub_192c390", true},
    // ChrSync's 5 frames between the local player's sync packets (the default
    // ChrSync.FrameSkipCount is read with): its decomp counts them in 30 fps
    // frames of game time the same way, 6 packets a game second as at 30. These
    // two on by default, the clock on or off.
    {0x1929676, Handover::Decomp, "BBHOST_CHR_SYNC_STEP", "sub_1929470", true},
    // The user-service event thread's usleep(33000) while no event waits: the
    // game's own poll, a sign-in or a sign-out seen within 33 ms at any rate.
    {0x25629f1, Handover::Game, "BBHOST_USER_POLL", nullptr, true},
    // The sound thread's update time: its sleep waits for the next frame
    // instead, at most this long (engine/sound_wake.h).
    // On by default since 2026-12-17, with the hook taking the Performance patch's call too (engine/sound_wake.cpp).
    {0x4b33c51, Handover::Wake, "BBHOST_SOUND_WAKE", nullptr, true},
};
constexpr bool counts_handed_over_in_counts() {
    for (const CountHandedOver& h : kCountsHandedOver) {
        bool found = false;
        for (const Counted& c : kCounts) found = found || c.at == h.at;
        if (!found || h.how == Handover::Load) return false;
    }
    return true;
}
static_assert(counts_handed_over_in_counts(), "every count handed back is one of kCounts (its old value is checked there)");
constexpr const CountHandedOver* count_handed_over(std::uint32_t at) {
    for (const CountHandedOver& h : kCountsHandedOver)
        if (h.at == at) return &h;
    return nullptr;
}

// And the same at every rate: the frame-time manager's catch-up allowance
// zeroed (its movabs rcx, 0x1e0000000n into +0x268/+0x26c) - inside the
// function ours replaces, where it only matters with BBHOST_FRAME_SOURCE=0.
// (A load of the ragdoll/clip drive's step was moved here to a converted
// constant until 2026-10-10; kFrameTimeSites reads the frame's time there.)
struct Bytes {
    std::uint32_t at;
    std::uint8_t n;
    std::uint8_t was[10], now[10];
};
constexpr Bytes kBytes[] = {
    {0x2434863, 10, {0x48, 0xb9, 0x01, 0, 0, 0, 0x1e, 0, 0, 0}, {0x48, 0xb9, 0, 0, 0, 0, 0, 0, 0, 0}},
    {0x2434887, 10, {0x48, 0xb9, 0, 0, 0, 0, 0x1e, 0, 0, 0}, {0x48, 0xb9, 0, 0, 0, 0, 0, 0, 0, 0}},
};

// The rest of that list (Kyo's "60 FPS++" for 1.09), generated with its old
// bytes from the eboot by tools/fps_sites.py; the tables above are left out
// of it. What it does:
//  - the measured frame time, clamped to [target, 1/30] by a cave over a panic
//    path (0x2418e3d, the flipper's +0x264 against +0x18), stored in a free
//    slot (0x575a908) that the loads of shared 1/30 steps the list names read, and
//    multiplied in where 0x21bc181 had a fixed step - those systems step by
//    the frame that ran rather than by 1/30 (the list's author credits the
//    cloth and jumping fixes at 60 to these). The target is ours (1/60, 1/90,
//    1/180...), so this is what keeps every rate above 60 real time;
//  - two runs of parameter reads (0x183ff29, 0x1840799, beside the camera's
//    field-of-view clamp) replaced by stores of the list's 60 fps values, and
//    two edits in the camera's update (0x183dc97, 0x183dcfe) - left out with
//    the Camera tuning Original (kKyoCameraSites);
//  - a few constants and table bytes (0x47df586, 0x3abc2xx), the cloth's
//    substep count forced to 1 (0xb6e67a: Kyo's "the part files were authored
//    at 30 fps with 2 substeps: a rate of 60"), the motion blur's sample
//    check (0xfbc40f).
// Left out, each with its reason in the generator: the frame-time manager's
// own edits (ours replaces that function), a frame-mode store, the mode-name
// pointer table, the timed wait turned into a return, and the sound thread's
// sleep cap (a cave over a live function) - that thread's update time is in
// kCounts instead. BBHOST_SIXTY_SITES=0 leaves them all out (and so every
// rate but 60, which need them).
struct Site {
    std::uint32_t at;
    const char* was;
    const char* now;
};
constexpr Site kSixtySites[] = {
#include "engine/sixty_fps_sites.inc"
};

// Steps the lists left fixed, made to read the frame's time - the clamped
// measured frame time the 60 FPS++ cave keeps in its slot (0x575a908) every
// frame, what the game's task step is at every converted rate. Applied with
// the 60 FPS++ sites (the slot is theirs) at every rate. Each found by Kyo's
// 1.3 lists and yogesh1239's Timing and AI/Camera fixes (min(dt, 1/30) in
// caves at 0x5490000) except the physics world, and done here as loads and
// in-place rewrites, no new code: Binary Ninja addresses, the eboot's bytes,
// ours.
constexpr Site kFrameTimeSites[] = {
    // NS_SPRJ::SprjTargetBankManager::Update's refresh accumulator:
    // vaddss xmm0, xmm0, [0x4d2577c -> the slot].
    {0x016a4416, "c5fa58055e136803", "c5fa5805ea640b04"},
    // The ragdoll/clip drive (sub_1915ec0, from ChrIns::vfunc_34) hands its
    // three players a step of 1/30 s a call (about 220 calls a second near
    // enemies): yogesh1239 measured those clocks at 2.0 and 4.0 s a second at
    // 60 and 120. Path B (to 0x1c11650) and path C (to 0x1c0df90):
    // vmovss xmm0, [0x4d26364 -> the slot].
    {0x01915fab, "c5fa1005b1034103", "c5fa10055549e403"},
    {0x01916030, "c5fa10052c034103", "c5fa1005d048e403"},
    // Path A (to 0x1c11040) uses the same 1/30 first to turn a frame count
    // into seconds - which must stay 1/30 - and then as the step. Before:
    // vcvtsi2ss xmm1,xmm0,ecx; vmovss xmm0,[1/30]; vmulss xmm1,xmm1,xmm0;
    // mov rdi,[rbx+0x20]; mov eax,[rax+0x1e1]; test al,4; sete al; movzx
    // ecx,al; mov rsi,r14; mov rdx,r15; add rsp,8. After: mov rdi,[rbx+0x20];
    // vcvtsi2ss xmm1,xmm0,ecx; vmulss xmm1,xmm1,[1/30]; vmovss xmm0,[slot];
    // xor ecx,ecx; test byte [rax+0x1e1],4; sete cl; mov rsi,r14;
    // mov rdx,r15; pop rax (the prologue's alignment push); nop.
    {0x01915f65, "c5fa2ac9c5fa1005f3034103c5f259c8488b7b208b80e1010000a8040f94c00fb6c84c89f64c89fa4883c408",
     "488b7b20c5fa2ac9c5f2590def034103c5fa10058b49e40331c9f680e1010000040f94c14c89f64c89fa5890"},
    // SprjHkAiManager's Havok AI world step (sub_222bc10): the step-info
    // {0x56efd40, 1/30} it passes to 0x21cdad0 (hkaiWorld's character and
    // behaviour step). The lists run it at 1/60 at every rate - enemy steering
    // 1.5 times as fast at 90. Before: lea rcx,[0x56efd30]; add rcx,0x10;
    // mov [rbp-0x1c0],rcx; mov dword [rbp-0x1b8],1/30. After: lea
    // rcx,[0x56efd40]; mov [rbp-0x1c0],rcx; mov ecx,[slot];
    // mov [rbp-0x1b8],ecx; nop2 (rcx is not an argument of the call).
    {0x0222bcbf, "488d0d6a404c034883c11048898d40feffffc78548feffff8988083d",
     "488d0d7a404c0348898d40feffff8b0d35ec5203898d48feffff6690"},
    // The Havok physics world's step (sub_1bf99d0: hkpWorld's multithreaded
    // step through sub_f5a2e0 and sub_f5b100, a step-info whose dt is 1/30):
    // every list held 1/60 at every rate (Lance McDonald's uncapped list alone
    // reads the frame time, capped at 1/60), so rigid bodies, ragdolls and
    // breakables ran 1.5 times as fast at 90 and twice at 120. Before:
    // mov qword [rbp-0x40],0 (dead: the next store fills it); mov dword
    // [rbp-0x48],1/30. After: mov eax,[slot] (rax is loaded next);
    // mov [rbp-0x48],eax; nop6.
    {0x01bf9b69, "48c745c000000000c745b88988083d", "8b05990db6038945b8660f1f440000"},
    // Grass sway (sub_2713870): with the GX device's +0x100 at 1 it steps a
    // fixed 1/60 a frame (the 60 FPS++ sites already point its other path at
    // the slot): vmovss xmm4, [0x4d29e70 -> the slot].
    {0x02713d8d, "c5fa1025db606102", "c5fa1025736b0403"},
    // The same function uses that one step twice: as the wind slots' wave
    // time (t += dt, the w lane of WindForceAndTime) and as the force it
    // uploads (WindForceAndTime.xyz = V * dt, PointWindForce.x = speed * dt),
    // which the grass vertex shader multiplies the bend by. With the frame's
    // time in both the sway ran at the right speed but bent by each frame's
    // length - about 22% of the authored bend at 134 fps, shaking ±15% frame
    // to frame, and up to 4.5x on one long frame (Kyo, 2026-10-14: "animating
    // at the same speed as if i was at 30 fps BUT it's also twitching and
    // spazzing very fast every once in a while"). The force takes the
    // authored 1/30 (0x4d26364, which no table converts) and the time keeps
    // the frame's ([rbp-0x170], the slot).
    // Before: vmovdqa xmm14,[rbp-0x170]. After: vmovss xmm14,[0x4d26364].
    {0x027149ea, "c5796fb590feffff", "c57a103572196102"},
    // Before: lea rax,[0x5940df9]; cmp byte [rax],0; vxorps xmm10,xmm10,xmm10;
    // mov r8d,[rbp-0x1b8]; jne +5; vmovdqa xmm10,xmm14. After: mov r8d,
    // [rbp-0x1b8]; vxorps xmm10,xmm10,xmm10; cmp byte [0x5940df9],0; jne +8;
    // vmovdqa xmm10,[rbp-0x170] (rax is written before it is read again).
    {0x02714b26, "488d05ccc22203803800c4412857d2448b8548feffff7505c441796fd6",
     "448b8548feffffc4412857d2803dc0c22203007508c5796f9590feffff"},
};

// The play time (GameDataMan+0x94, milliseconds: the save list's clock and
// the play log's): NS_SPRJ::MoveMapStep::InGameUpdate adds the frame's step
// to it in whole milliseconds, truncated - (int)(dt * 1000) - so a 16.7 ms
// frame adds 16 and the clock runs 4% slow at 60 and 120 (1% at the game's
// own 30 and at 90, 14% at 144 Hz uncapped). At a converted rate it adds a
// count of ours instead: the same step (the 60 FPS++ cave's
// min(max(measured, target), 1/30)) in milliseconds with the remainder
// carried, written by our SprjFlipper::Update every frame into the image's
// tail (core/elf.h). Before: vmulss xmm0,xmm1,[1000.0]; vcvttss2si
// rcx,xmm0. After: mov ecx,[count]; nop7 - xmm1 (the step) is what the code
// after reads, and xmm0 is written before it is read again.
// (NS_SPRJ::GameDataMan::AccumulatePlayTime, 0x18eb6a0, is the same code out
// of line; nothing calls it.)
constexpr std::uint32_t kPlayTimeAdd = 0x1d419d6;
constexpr char kPlayTimeAddWas[] = "c5f259051267fe02c4e1fa2cc8";
static_assert(sizeof(kPlayTimeAddWas) - 1 == 2 * 13, "the add and its replacement are 13 bytes");

// The task step itself: the 60 FPS++ cave (0x2418e3d, as kSixtySites writes
// it) computes it as movss xmm0,[rbx+0x264]; maxss xmm0,[rbx+0x18]; minss
// xmm0,[1/30] - the flipper's measured frame time clamped to [target, 1/30]
// - and stores it into the step-info and the slot. With our
// SprjFlipper::Update the cave loads ours instead (movss xmm0,[step]; nop8;
// nop5), written every frame in the image's tail just before the cave runs:
// the same clamp, times a plugin's time scale (frame_rate_set_time_scale),
// at most 1/30 (below 30, the rate's own frame). Above 30 everything steps by
// that step, so slow motion scales the step rather than stretching the frames.
constexpr std::uint32_t kStepLoad = 0x2418e3d;
constexpr char kStepLoadWas[] = "f30f108364020000f30f5f4318f30f5d0512d59002";
static_assert(sizeof(kStepLoadWas) - 1 == 2 * 21, "the cave's three instructions are 21 bytes");

// The effects' step. SprjSfx::Update (0x2377bd0, once a frame from
// SprjGraphicsStep::STEP_Update) hands the effect manager's update (vfunc
// +0x40, 0x26ff340) the one 1/30 it loads at 0x2377d4a - 0 while its +0x8c
// asks for a still frame - and the 60 FPS++ sites point that load at the
// frame-time slot. Effect data are in 30 fps frames (durations frames / 30.0,
// the GPU particles' elapsed seconds x 30.0), so on the PS4 each update is
// one whole data frame. With the frame's time each is a share of one that
// moves from frame to frame, and in Kyo's 90, 120 and Uncap lists Ebrietas's
// effects broke and her rock debris spawned without end, as they did not at
// 60, where the step holds a steady 1/60 (2026-10-13; his old
// "60 FPS + (deltatime)" list, a fixed 1/60, "fixes ebrietas' sfx crash").
// The steady step is ours: the task step in whole steps, the rest carried to
// the next frame. With effect timing smooth and 30 it is 1/30 (0, 1/30 at
// 60; 0, 0, 0, 1/30 at 120), which gives every effect the 30 updates
// a second it makes at 30, each one data frame long - the lamps', candles' and
// braziers' flicker changing 30 times a second as on the PS4, not 60 or 120,
// and everything else the effect manager steps with it, character, map and
// magic effects alike, which share this one step. The frames between whole steps
// still run the manager's whole update with a step of 0, and the game's
// effects count part of their lives in updates: left to count them there,
// 1/30 steps at 60 left about 1 in 6 of Ebrietas's attacks' 1251721 never
// ending (forced-attack runs, 2026-10-19), as 1/60 steps did at 120
// and uncapped. With 30 those frames hold what the effects count
// (decomp/sfx/step_gate.cpp, told by each_frame; BBHOST_SFX_GATE=0|1 either
// way), and her effects live as at 30 (the same day: 1251701 2.76 s at 60
// and 2.73-2.75 s at 120 against 2.77 at 30, 1251721 4.23-4.24 s and 4.22 s
// against 4.27, none left). Since 2026-11-01 the frames between are held
// whenever there are fewer whole steps than frames (1/60 s steps at 120 too),
// and the effect timing (effect_timing) takes any steps a second besides
// smooth and 30: auto (60 above 30), fps (the frame rate's own, the gate
// off), a number from 1 to 960, and frame (the frame's time).
constexpr std::uint32_t kSfxStepLoad = 0x2377d4a;
constexpr char kSfxStepLoadSixty[] = "c5fa1005b62b3e03";  // vmovss xmm0,[0x575a908], as the 60 FPS++ sites leave it

// The wind on grass, trees and the other things that sway: sub_2713870, from
// every model's draw (model_mesh_draw, 0x216f9d0), moves each model's wind -
// its gusts and turbulence, what its shaders read as WindForceAndTime and
// PointWindForce - on a fixed step a frame: 1/30, or 1/60 while the GX
// device's +0x100 is 1 (two loads at 0x2713dad and 0x2713db7, and 0x2715d71's
// for the point winds). The 60 FPS++ sites point all three at the frame-time
// slot (0x575a908), so above 30 the wind changed every frame. With effect
// steps 30 they read the effects' whole-1/30 step instead, and the wind
// changes 30 times a second, as at 30; 60 and frame leave them on the frame's
// time. Each is the rel32 of a vmovss whose instruction ends 4 bytes later.
constexpr std::uint32_t kWindStepDisps[] = {0x2713db1, 0x2713dbb, 0x2715d75};
constexpr std::uint32_t kFrameTimeSlot = 0x575a908;

// The Bloodletter's transformed L2 (a146.tae anim 46000; the three
// Bloodletters' behaviorVariationId 2900) gives its wielder a frenzy aura
// (SpEffect 5286: 5296's 4 frenzy every 0.1 s for 5 s) through one attack
// that hits only them: AtkParam_Pc 2900931 (selfTarget, no damage), a 0.4 m
// sphere on the weapon (dummy 12130) live for one 30 fps frame of the slam
// (1.000-1.033 s). Posed with the hit bodies it overlaps the right hand's
// ragdoll capsule by 5 cm; when those trail the pose by even 1/120 s it
// misses, and above 30 the aura never came (Kyo, 2026-10-13: only at 30 did
// the L2 build frenzy). At 0.6 m it overlaps by 25 cm, and by 1 cm with a
// whole 1/30 s of trail. Written at the converted rates when the table is
// loaded or reloaded (engine/params.cpp), only over the game's own 0.4.
constexpr std::uint32_t kBloodletterSelfHit = 2900931;
constexpr std::uint32_t kSelfHitRadiusWas = 0x3ecccccd, kSelfHitRadiusNow = 0x3f19999a;  // hit0_Radius 0.4, 0.6

// The Camera tuning option (host/options.cpp camera_tuning;
// BBHOST_CAMERA_TUNING=fps++|original), read when the game starts. FPS++
// keeps Kyo's retune of the follow camera from his 60 FPS++ list, as bbhost
// always has: his parameter stores (0x183ff29, 0x1840799, kSixtySites), the
// constructor's defaults (kConstants 0x183a4c3..0x183aa5b, the halved chase
// rates and a 40 degree direct pitch angle) and two edits in the camera's
// update (0x183dc97, the jump past the chase-rate pick; 0x183dcfe, the wall
// escape when neither probe hits), with its weights converted from a 60 fps
// frame (frame_rate_step::g_camera_tuned_fps). Original leaves all of those
// as the game has them and converts the game's own weights from a 30 fps
// frame - the camera of the game at 30 at every rate. At 30 nothing here is
// written: the camera is the game's either way (Kyo's 30 FPS++ list, a
// separate retune with stale values, was never applied).
constexpr std::uint32_t kKyoCameraSites[] = {0x183dc97, 0x183dcfe, 0x183ff29, 0x1840799};
constexpr std::uint32_t kKyoCameraFirst = 0x183a4c3, kKyoCameraLast = 0x183aa5b;  // the constructor's immediates
bool kyo_camera_site(std::uint32_t at) {
    return std::find(std::begin(kKyoCameraSites), std::end(kKyoCameraSites), at) != std::end(kKyoCameraSites);
}
bool kyo_camera_constant(std::uint32_t at) { return at >= kKyoCameraFirst && at <= kKyoCameraLast; }

// Redirected loads: a constant the game reads where it means "a frame" - a
// weight or a share kept a frame, an amount a frame, a step, a count a
// second - is read from a slot of ours instead, in the image's tail
// (core/elf.h), which each frame's seconds rewrite. The instruction's rip
// displacement is pointed at the slot; the constant itself stays the game's.
// So a constant other code reads with another meaning (a duration, a unit)
// keeps it, no page of .rodata is written while the game runs, and any rate -
// one that moves every frame too - converts exactly. The table,
// engine/frame_rate_dt_loads.inc, is generated by tools/dt_loads.py from
// tools/dt_loads.txt and the eboot: each instruction's bytes and its
// displacement's target are checked first, and one mismatch leaves the whole
// table out. Kinds as kRated's; an Amount may be negative (a timer counted
// down a fixed amount a call).
struct DtLoad {
    std::uint32_t insn;      // the instruction (Binary Ninja address)
    std::uint8_t len, disp;  // its length and where its 4-byte rip displacement is
    std::uint32_t constant;  // the value it reads (.rodata or .data)
    Kind kind;               // how that value follows the frame's time
    std::uint8_t lanes;      // 1 (a dword), 2 (a qword), 4 (an xmmword)
    const char* bytes;       // the instruction as the eboot has it
};
//
// What it holds (each with its reader in the .inc):
//  - kept shares a frame: the movement controller's momentum (0.95 a frame on
//    the body's X/Z, chr_motion_physics_update; 0.95^(30 dt) keeps a jump's
//    reach at any rate), the sprint wall test's ramps (x0.8 blocked, x1.2
//    free), CSSlopeCtrl's slope fall damping (0.65, a .data tunable);
//  - amounts a frame: the slope fall speed (1.0, .data), the replay ghosts'
//    fade (+-0.1), YEBIS's frame time (half a 30 fps frame: the eye
//    adaptation's), a state-table fade (+-0.05 at 0x1d3251e/0x1d3259b), and
//    SprjWorldAiManager::TickLua's timer (-1/30 a call before a full GC of
//    the AI Lua state: every 0.25 s at 60, 0.125 s at 120 until now);
//  - rates (a distance this frame times 30 is a speed: 1/dt): the sprint's
//    wall test (blocked under 1 unit a second; at 60 a sprint from rest
//    started blocked), remote characters' locomotion (NetAIManipulator's 2.5,
//    NetworkManipulator's 0.01/2/6: at 60 a remote player never showed the
//    dash), the attack hitbox velocity (two 4-lane vectors), a physics-driven
//    bone's impulse (close the gap in one physics step), the targeting ring's
//    slot (x30) and overflow (/30);
//  - steps: the equipment screen's character preview, the shop's tab
//    animation.
constexpr DtLoad kDtLoads[] = {
#include "engine/frame_rate_dt_loads.inc"
};
constexpr bool dt_loads_apart() {
    for (const DtLoad& d : kDtLoads) {
        for (const Constant& c : kConstants)
            if (c.at >= d.constant && c.at < d.constant + 4u * d.lanes) return false;
    }
    return true;
}
static_assert(dt_loads_apart(), "a redirected constant is not also rewritten in place (kConstants)");

// The cloth above 60 (tools/fps_sites.py, from Kyo's "90 FPS++"). With one
// substep a frame (0xb6e67a above) the hcl solver runs at the frame rate,
// against the 60 the part files were authored for (30 fps, 2 substeps), and
// the six constraint operators' stiffness takes up the ratio: each gets a
// cave in a dead hkMonitorStream timer block (its guard JAE made a JMP) that
// multiplies the stiffness it is called with (lane 0, which the operator
// broadcasts) by the scalars at 0x4d3bd00 - written over the tail of an
// assert message's file name ("DLLightMutex.cpp"), read only when a mutex
// assert fires. The scalar is (60 dt)^2, at most 1, every frame: Kyo's 1.3
// package (4/9 at 90, 1/4 at 120). His first package multiplied by 60 dt and
// also changed the damping exponent (0xb6fbd4) and the integrator's dt * dt
// (0xb73f84); 1.3 leaves both as the game has them, and so does this table.
// His first 90 list also fixed the character turn's step at 0.0125
// (0x1cbdb42) - turns 12.5% fast at 90 - which 1.3 drops: the turn steps by
// the frame's time, as at every other rate.
constexpr Site kClothSitesSquared[] = {
#include "engine/ninety_fps_sites.inc"
};
// The default since v0.2.38. The hcl solver calls every constraint set with
// one strength, a constant 1.0 (0xb746d9: vmovss xmm0, [0x4bb35d0]), which
// each set multiplies into its own links' stiffnesses: the six link caves
// (engine/cloth_exact_sites.inc) turn that 1.0 into s / (A + B s) at s = 1,
// a multiplier m on every link (each link's stiffness times that strength,
// 0xb4224b), three more give the non-MX link solvers the same m - left out
// of the 90 FPS++ list, they scaled nothing, so a cape whose links are
// standard ones stayed as stiff above 60 as it was - and two scale the volume
// constraints' strength by v. Volume constraints are shape matching: each pass
// pulls the cloth toward its modelled shape - a cape's flared cone - by the
// set's strength, so at 200 fps, 3.3 passes for every one at 60, nothing
// scaling them, the cape stood out in that cone however its links were set
// (Kyo's shots at 193 and 207 fps; headless at a real 60 it hangs, at 185
// frames a second with the game's step still 1/60 it flares, and slack 0.35
// and 1 flared alike). d64ccefc's and c8ce1903's formulas give 1 at s = 1:
// they changed nothing. v = 60 dt, a pull the 1 / (60 dt) passes of a 60 fps
// frame add up to as one did at 60 (exact for a small strength). m = r^2,
// r = 60 dt: each pass gravity moves a particle g dt^2 and a link pulls it
// back by its stiffness times the stretch, so the cloth settles where the
// stretch is g dt^2 / stiffness - the sag at 60 needs the stiffness times r^2
// (headless at about 200 fps: 0.37 and 0.25 still flared, r^2 hangs as at 60,
// 0.02 limp). BBHOST_CLOTH_POWER=1-3 tunes the exponent (2). The cloth's
// damping, (1 - d)^dt (0xb6fef4), and its integrator, dt^2 (0xb73f84),
// already follow the frame's time. BBHOST_CLOTH_STIFFNESS=squared: the 90
// FPS++ caves, (60 dt)^2 on the links alone (a quarter at 120: limp).
constexpr Site kClothSites[] = {
#include "engine/cloth_exact_sites.inc"
};
const bool g_cloth_squared = [] {
    const char* e = std::getenv("BBHOST_CLOTH_STIFFNESS");
    return e && std::strcmp(e, "squared") == 0;
}();
template <class F>
decltype(auto) with_cloth_sites(F&& f) {
    return g_cloth_squared ? f(kClothSitesSquared) : f(kClothSites);
}
const float g_cloth_power = [] {
    const char* e = std::getenv("BBHOST_CLOTH_POWER");
    const float p = e && *e ? std::strtof(e, nullptr) : 2.0f;
    return p >= 1.0f && p <= 3.0f ? p : 2.0f;
}();
// The floats the caves read at kClothScalars for r = 60 dt (at most 1): the
// MX link caves' A and B, 1 / m and 0 - their s is the solver's 1.0, so they
// give the links' multiplier m - then the volume caves' v = r, and
// m itself for the three non-MX link caves; the squared form's r^2 x 4.
void cloth_scalars(float r, float out[4]) {
    if (g_cloth_squared) {
        for (int k = 0; k < 4; ++k) out[k] = r * r;
    } else {
        r = std::clamp(r, 0.05f, 1.0f);
        const float m = std::pow(r, g_cloth_power);  // the links' multiplier
        out[0] = 1.0f / m;
        out[1] = 0.0f;
        out[2] = r;
        out[3] = m;
    }
}

// No redirected load is an instruction another table rewrites (the 60 FPS++
// list points some loads at the frame-time slot; those constants are dead).
constexpr std::size_t hex_len(const char* h) {
    std::size_t n = 0;
    while (h[n]) ++n;
    return n / 2;
}
template <std::size_t N>
constexpr bool dt_loads_clear_of(const Site (&sites)[N]) {
    for (const DtLoad& d : kDtLoads) {
        for (const Site& site : sites) {
            if (d.insn < site.at + hex_len(site.was) && site.at < d.insn + d.len) return false;
        }
    }
    return true;
}
static_assert(dt_loads_clear_of(kSixtySites) && dt_loads_clear_of(kFrameTimeSites) && dt_loads_clear_of(kClothSites) &&
                  dt_loads_clear_of(kClothSitesSquared),
              "a redirected load is not rewritten by another table");

// With the frame clock on: the loads of the values handed back to a slot
// (kHandedOver, Load), redirected as kDtLoads' are, and only then - beside
// the generated table, which stays as it is.
constexpr DtLoad kClockLoads[] = {
    // sub_125d370, YEBIS's lens simulation (LensSimu): vmovss xmm0, [30.0];
    // vdivss xmm0, [p+0x1c]; vmulss xmm3, xmm0, [p+0x18] - s = fps / p[0x1c] x
    // p[0x18], uploaded with 1/s at +0x100 - so the 30 is a frame rate (a Rate:
    // 1/dt). Not the camera's motion blur, whose streak is the same with 144 or
    // 60 there; what reads s is still to be found.
    {0x0125d6e1, 8, 4, 0x04c9f358, Kind::Rate, 1, "c5fa10056f1ca403"},
};
constexpr bool clock_loads_handed_over() {
    for (const DtLoad& d : kClockLoads) {
        const HandedOver* h = handed_over(d.constant);
        if (!h || h->how != Handover::Load) return false;
    }
    return true;
}
static_assert(clock_loads_handed_over(), "a clock load reads a value handed back to it (kHandedOver, Load)");
template <std::size_t N>
constexpr bool clock_loads_clear_of(const Site (&sites)[N]) {
    for (const DtLoad& d : kClockLoads) {
        for (const Site& site : sites) {
            if (d.insn < site.at + hex_len(site.was) && site.at < d.insn + d.len) return false;
        }
    }
    return true;
}
constexpr bool clock_loads_apart() {
    for (const DtLoad& c : kClockLoads) {
        for (const DtLoad& d : kDtLoads) {
            if (c.insn < d.insn + d.len && d.insn < c.insn + c.len) return false;
            if (c.constant == d.constant) return false;
        }
    }
    return true;
}
static_assert(clock_loads_clear_of(kSixtySites) && clock_loads_clear_of(kFrameTimeSites) && clock_loads_clear_of(kClothSites) && clock_loads_clear_of(kClothSitesSquared) &&
                  clock_loads_apart(),
              "a clock load is not rewritten by another table, nor one of the redirected loads");
constexpr std::uint32_t kClothScalars = 0x4d3bd00;  // 4 x the stiffness scale
constexpr std::uint8_t kClothScalarsWas[16] = {'D', 'L', 'L', 'i', 'g', 'h', 't', 'M', 'u', 't', 'e', 'x', '.', 'c', 'p', 'p'};

// The rates the Frame rate option lists besides 30 and Uncapped - 60, 90,
// 120, 150, 180, 240, 360, 480, 960 (host/options.cpp, engine/option_menu.cpp)
// - each run the game's mode 2 with a 1/fps target. Uncapped runs the
// display's refresh rate the same way (engine/uncapped_limit.h), whatever it
// is - 144, 165 - and the Custom limit the player's own number, so any rate
// from 10 to 960 can run. Below 30 runs converted the same way: the steps and
// rated constants follow 1/fps there too, so the game keeps real time.

// A frame rate as the game runs it: 30, a converted rate, or 0 (Uncapped).
// Any number from 10 to 960 runs as itself (45 runs at 45, 15 at 15); above
// 960 is 960.
constexpr int kLowestFps = 10;
int mode_of(int fps) {
    if (fps <= 0) return 0;
    return std::clamp(fps, kLowestFps, uncapped_limit::kMaxFps);
}

std::string mode_name(int fps) { return fps == 0 ? std::string("Display-Limited") : std::to_string(fps); }

std::vector<std::uint8_t> hex_bytes(const char* h) {
    std::vector<std::uint8_t> out;
    for (std::size_t i = 0; h[i] && h[i + 1]; i += 2) {
        auto nib = [](char c) { return static_cast<std::uint8_t>(c <= '9' ? c - '0' : (c | 0x20) - 'a' + 10); };
        out.push_back(static_cast<std::uint8_t>(nib(h[i]) << 4 | nib(h[i + 1])));
    }
    return out;
}

float bits_float(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
std::uint32_t float_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// A rated constant at a frame rate (fractional for a frame's own time). At 60
// the table's own value is written instead (the same within a rounding of
// Decay's).
float rated_value(Kind kind, float was, double fps) {
    switch (kind) {
        case Kind::Step: return static_cast<float>(1.0 / fps);
        case Kind::Amount: return static_cast<float>(static_cast<double>(was) * 30.0 / fps);
        case Kind::Decay: return static_cast<float>(1.0 - std::pow(1.0 - static_cast<double>(was), 30.0 / fps));
        case Kind::Keep: return static_cast<float>(std::pow(static_cast<double>(was), 30.0 / fps));
        case Kind::Rate: return static_cast<float>(static_cast<double>(was) * fps / 30.0);
    }
    return was;
}

const Rated* rated(std::uint32_t at) {
    for (const Rated& r : kRated)
        if (r.at == at) return &r;
    return nullptr;
}

// A count's bytes at a frame rate.
void count_bytes(const Counted& c, int fps, std::uint8_t* out) {
    std::uint64_t v = c.kind == Count::Frames ? static_cast<std::uint64_t>(c.was) * static_cast<std::uint64_t>(fps) / 30
                                              : static_cast<std::uint64_t>(c.was) * 30 / static_cast<std::uint64_t>(fps);
    // Below 30 a count of frames shrinks: one that was some is kept at one
    // (a count of 0 frames means "never" or "at once" to the code reading it).
    if (c.kind == Count::Frames && c.was > 0 && v == 0) v = 1;
    if (c.kind == Count::Digits) {
        char d[16];
        std::snprintf(d, sizeof(d), "%05u", static_cast<unsigned>(std::min<std::uint64_t>(v, 99999)));
        std::memcpy(out, d, c.n);
        return;
    }
    const auto u = static_cast<std::uint32_t>(v);
    std::memcpy(out, &u, c.n);
}
void count_was(const Counted& c, std::uint8_t* out) {
    if (c.kind == Count::Digits) {
        char d[16];
        std::snprintf(d, sizeof(d), "%05u", static_cast<unsigned>(c.was));
        std::memcpy(out, d, c.n);
        return;
    }
    std::memcpy(out, &c.was, c.n);
}

// The game's pace: 30, or the rate it was converted to (60 to 960; Uncapped's
// is the display's refresh rate, g_uncapped).
std::atomic<int> g_game_fps{30};
// Whether the game's steps are converted (apply_rate): at the start, or from
// the game's own 30 while it runs (convert_live). A converted run taken to 30
// stays converted - its 30 is a rate like any other - so g_game_fps alone
// does not say it.
std::atomic<bool> g_converted{false};
bool g_uncapped = false;
std::size_t g_sites_applied = 0, g_frame_time_applied = 0, g_cloth_applied = 0;
std::atomic<std::uint64_t> g_frames{0};
// The every-frame values (kRated's each_frame) at every converted rate: where
// each goes and what it started from; above 60 the cloth's stiffness scale,
// over a frame time smoothed across ~10 frames so a hitch does not jolt it.
struct EachFrame {
    std::uint64_t va;
    float was;
    Kind kind;
};
std::vector<EachFrame> g_each;
std::uint64_t g_cloth_va = 0;
float g_cloth_dt = 1.0f / 60.0f;
// The cloth's substeps on a long frame. The 60 FPS++ list fixes the hcl
// solver's substeps at one a frame (0xb6e67a: mov ebx, 1 for the game's
// mov ebx, [rax+0x18] and its default), and the solver steps each by the
// frame's time over that count (0xb6e69d). A frame three or four times as long
// as the ones around it - a hitch - was then one step of that length against a
// stiffness scale for the short ones: by the sag's own model (g dt^2 over the
// stiffness) eight or nine times the stretch for a frame, a cape or a coat
// tail jumping. So the count is ours, a slot the site loads: 1, and on a frame
// much longer than the usual one as many as bring each substep back to about
// the usual frame (kClothSubstepsMost at most). Four long frames in a row are
// the scene's, not a hitch: the usual frame is theirs from there.
// BBHOST_CLOTH_SUBSTEPS=0: one a frame, always.
constexpr std::uint32_t kClothSubsteps = 0xb6e67a;
constexpr char kClothSubstepsWas[] = "bb01000000909090909090";  // as the 60 FPS++ list leaves it
constexpr float kClothLongFrame = 1.6f;
constexpr int kClothSubstepsMost = 6, kClothLongRun = 4;
std::uint64_t g_cloth_steps_va = 0;
float g_cloth_usual = 0.0f;
int g_cloth_longs = 0;
std::uint64_t g_cloth_split_frames = 0, g_cloth_split_steps = 0;
// This frame's count for a frame of `dt`, and the usual frame brought up to date.
int cloth_substeps(float dt) {
    if (!(g_cloth_usual > 0.0f)) g_cloth_usual = dt;
    if (dt > g_cloth_usual * kClothLongFrame) {
        if (++g_cloth_longs >= kClothLongRun) {
            g_cloth_usual = dt;
            g_cloth_longs = 0;
            return 1;
        }
        return std::clamp(static_cast<int>(dt / g_cloth_usual + 0.5f), 2, kClothSubstepsMost);
    }
    g_cloth_longs = 0;
    g_cloth_usual += (dt - g_cloth_usual) * 0.1f;
    return 1;
}
// The play time's count (kPlayTimeAdd) and the part of a millisecond carried.
std::uint64_t g_play_ms_va = 0;
double g_play_ms_carry = 0.0;
// The task step the cave loads (kStepLoad); while it is ours a plugin's time
// scale scales the step, not the frames' pace.
std::uint64_t g_step_va = 0;
std::atomic<bool> g_scale_by_step{false};
// The effects' step (kSfxStepLoad) and the part of a step carried: whole
// 1/N s for N steps a second (1/30 with smooth and 30, when the wind's loads
// read it too; 1/60 with auto, 1/fps with fps).
std::uint64_t g_sfx_step_va = 0;
double g_sfx_carry = 0.0;
// The water interaction's own schedule of whole 1/30 s, while the effects
// step otherwise (in 1/60 s, by the frame's time, or not scheduled at all).
double g_water_carry = 0.0;
// The wind's step (engine/wind_pace.h): half the task step, which 0x2713d8d
// reads in place of the frame-time slot - 30's pace at every rate.
std::uint64_t g_wind_va = 0;
int g_sfx_steps_a_second = 30;
// BBHOST_SFX_SIM_FPS=N (a test mode, 30 to 1000): the effects' step schedule
// of N frames a second whatever the frame's own time - the carry grows 1/N a
// frame - so a renderer far below N (lavapipe, ~3 fps) runs the whole steps
// and the frames between them as at N: at N 60 with whole 1/30 s steps,
// 1/30, 0, 1/30, 0 ... The rest of the game keeps the frame's time, which
// below 30 fps is 1/30 s a frame, so the effects run N/30 times slower than
// it.
double g_sfx_sim_frame = 0.0;
// The frames between whole effect steps hold the effects' counts
// (decomp/sfx/step_gate.cpp): on with fewer effect steps a second than
// frames, BBHOST_SFX_GATE=0|1 either way.
bool g_sfx_gate = false;
// The redirected loads' slots (kDtLoads): one per constant, kind and width,
// 16 bytes each in the image's tail, rewritten every frame from the constant
// as it is then (a .data tunable the debug menu edits keeps working).
struct DtSlot {
    std::uint64_t va, src;
    Kind kind;
    std::uint8_t lanes;
};
std::vector<DtSlot> g_dt_slots;
std::size_t g_dt_loads_applied = 0;
// The values and counts handed back to a decomp (kHandedOver,
// kCountsHandedOver), with the start-time bytes each takes if that decomp is
// not placed (frame_rate_install_late).
struct Late {
    std::uint32_t at;
    std::uint8_t n;
    std::uint8_t now[8];
    const char* decomp;
    double shown;  // the start-time value, for the log
};
std::vector<Late> g_late;
// What a frame rate or an effect timing chosen while the game runs rewrites
// (frame_rate_request, frame_rate_retime), kept by apply_rate: the image, the
// rated constants and the counts it wrote at the rate's values, whether the
// cloth's caves may go in later (a start at 60 leaves them out), and the
// effects' step slot (BN; 0 when SprjSfx::Update's load is not ours to
// move). Used on the main thread, between frames (frame_manager_hook).
ElfImage* g_image = nullptr;
std::vector<const Constant*> g_live_constants;
std::vector<const Counted*> g_live_counts;
bool g_cloth_ok = false;
std::uint64_t g_sfx_bn = 0;
// A rate asked for (0 Display-Limited) and an effect timing changed, taken at
// the next frame.
std::atomic<int> g_rate_asked{-1};
std::atomic<bool> g_retime_asked{false};

template <typename T>
void put(std::uint64_t a, T v) {
    std::memcpy(reinterpret_cast<void*>(static_cast<std::uintptr_t>(a)), &v, sizeof(v));
}
template <typename T>
T get(std::uint64_t a) {
    T v;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(a)), sizeof(v));
    return v;
}

// --- SprjFlipper::Update as source -----------------------------------------
//
// What the eboot's 0x2434770 does, in order, read from its decompile
// (Binary Ninja) with sprj_flipper.h's field names: pick the mode (the
// secondary one for one frame when requested), write the frame-advance
// policy and the target interval for it, take the one-shot overrides, sample
// the clock, shorten this frame's interval when the last frames ran late
// (down to a third), sleep to within 5 ms of the deadline and spin the rest,
// record the frame in the 32-entry history and the 16-sample FPS average,
// decide whether the next frame is "behind", and ask the window for 60 Hz
// once when told to. sub_13e3980, which chose the foreground history count
// and the sleeping wait, returns 1 in this build, so only that path exists.
//
// Ours differs in one thing: which mode runs is the host's choice (the
// Frame rate option), not the game's fields, and above 30 the game's own
// one-shot resets to 30 (the multiplayer route, the "reset to 30" request)
// do not apply. At 60 it is the game's own mode 2; at the other rates the
// same with our target (1/90, 1/180...). The clock and the sleep
// are the host's; the arithmetic is the eboot's, float for float, so compare
// mode can demand equality.

struct FlipClock {
    // The clock as the eboot reads it: gettimeofday in microseconds. In a
    // replay (compare mode) it returns the release time the guest reached,
    // and the sleep does nothing.
    virtual std::int64_t now() = 0;
    virtual void sleep_us(std::int64_t us) = 0;
    // How close to the deadline the wait sleeps before it spins: the eboot's
    // 5 ms, or less for a host sleep that keeps time better (RealClock).
    virtual float spin_margin_s() { return 0.00499999989f; }
    // The least time left that is worth a sleep: the eboot's 1 ms.
    virtual float min_sleep_s() { return 0.00100000005f; }
    // Between two reads of the clock while spinning.
    virtual void spin_pause() {}
    // The wait is over (accounting only).
    virtual void wait_done() {}
    // Whether the frames keep a fixed grid (RealClock, BBHOST_LIMITER_GRID):
    // a frame that ends on time or a little late is stamped with its
    // deadline, so the next deadline is that one plus the interval rather
    // than the wake-up plus the interval. The eboot measures from the wake-up
    // (replay and compare keep that).
    virtual bool grid() { return false; }
    // Whether frame skip and the tearing flag are held off (the
    // real clock; a replay keeps the eboot's arithmetic).
    virtual bool live_flags() { return false; }
    virtual ~FlipClock() = default;
};

// The limiter's margin, learnt from its own sleeps (CPU-04). The eboot
// sleeps to 5 ms before the deadline and spins the rest on gettimeofday: a
// fifth of the main thread's CPU at 60 fps went there (the 2026-10-04
// profile), taken from its SMT sibling - and on an APU (the Radeon 8060S),
// from the GPU's share of the package's power. This is the cost Kyo found in
// KyoPS4x's traces as "the game calls gettimeofday constantly" (Game:Main
// ~30% in posix_gettimeofday at a cap). A fixed 2 ms kept most of it back on
// Linux, where 1 ms cost flip-interval p95 a millisecond on a busy machine;
// how late a sleep wakes is the host's, though: Windows' high-resolution
// waitable timer is usually a few hundred microseconds late, a loaded Linux
// box more. So every sleep's lateness is kept (the last 128), and the margin
// is the second-latest of them plus 200 us, within 0.3-2 ms; it starts at
// 2 ms and moves after 32 sleeps. BBHOST_LIMITER_MARGIN_US=<n> fixes it
// (2000 is the old behaviour).
// The limiter's fixed grid (FlipClock::grid): on by default,
// BBHOST_LIMITER_GRID=0 measures every frame from its wake-up as before.
// Counted for the pacing line: frames stamped with their deadline, and the
// grid started again after a frame that ran a quarter interval past it.
const bool g_limiter_grid = [] {
    const char* e = std::getenv("BBHOST_LIMITER_GRID");
    return !(e && e[0] == '0');
}();
std::atomic<std::uint64_t> g_limiter_on_grid{0}, g_limiter_regrid{0};
// The interval the limiter held this frame to, for the presenter's own pace
// (frame_rate_present_interval_us); 0 when it did not wait.
std::atomic<std::int64_t> g_present_interval_us{0};

struct LimiterTuning {
    std::int64_t fixed_us = -1;  // BBHOST_LIMITER_MARGIN_US, -1 for learnt
    std::int64_t late_us[128] = {};
    std::uint32_t samples = 0;
    std::int64_t margin_us = 2000;
    std::int64_t late_p99_us = 0;  // the second-latest of the window
    // Since the last report (frame_rate_limiter_window): the main thread
    // only writes these, the report thread only reads and resets.
    std::atomic<std::uint64_t> waits{0}, sleeps{0}, spin_us{0}, sleep_late_us{0};
    std::atomic<std::int64_t> shown_margin_us{2000}, shown_late_p99_us{0};
};
LimiterTuning g_limiter;
const bool g_limiter_env = [] {
    if (const char* e = std::getenv("BBHOST_LIMITER_MARGIN_US"); e && *e && std::strcmp(e, "auto") != 0) {
        g_limiter.fixed_us = std::clamp<std::int64_t>(std::strtoll(e, nullptr, 10), 0, 5000);
        g_limiter.margin_us = g_limiter.fixed_us;
        g_limiter.shown_margin_us.store(g_limiter.fixed_us);
    }
    return true;
}();

void limiter_note_sleep(std::int64_t asked_us, std::int64_t took_us) {
    LimiterTuning& t = g_limiter;
    const std::int64_t late = std::max<std::int64_t>(0, took_us - asked_us);
    t.sleeps.fetch_add(1, std::memory_order_relaxed);
    t.sleep_late_us.fetch_add(static_cast<std::uint64_t>(late), std::memory_order_relaxed);
    t.late_us[t.samples % 128] = late;
    ++t.samples;
    if (t.fixed_us >= 0 || t.samples < 32 || (t.samples % 16) != 0) return;
    const std::uint32_t n = std::min<std::uint32_t>(t.samples, 128);
    std::int64_t first = 0, second = 0;
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::int64_t v = t.late_us[i];
        if (v > first) {
            second = first;
            first = v;
        } else if (v > second) {
            second = v;
        }
    }
    t.late_p99_us = second;
    t.margin_us = std::clamp<std::int64_t>(second + 200, 300, 2000);
    t.shown_margin_us.store(t.margin_us, std::memory_order_relaxed);
    t.shown_late_p99_us.store(second, std::memory_order_relaxed);
}

struct RealClock final : FlipClock {
    // The guest's gettimeofday clock (hle/libc.cpp), read the same way.
    std::int64_t now() override { return host_clock_realtime_us(); }
    void sleep_us(std::int64_t us) override {
        const std::int64_t t0 = now();
        host_sleep_us(static_cast<std::uint64_t>(us));
        const std::int64_t t1 = now();
        limiter_note_sleep(us, t1 - t0);
        slept_until_ = t1;
        spun_from_ = 0;
    }
    float spin_margin_s() override { return static_cast<float>(g_limiter.margin_us) * 1e-6f; }
    // A sleep is worth taking down to the margin itself, not only above the
    // eboot's 1 ms: with a margin under 1 ms the remainder would be spun.
    float min_sleep_s() override { return spin_margin_s(); }
    bool grid() override { return g_limiter_grid; }
    bool live_flags() override { return true; }
    // The spin pauses between reads.
    void spin_pause() override {
        if (!spun_from_) spun_from_ = slept_until_ ? slept_until_ : now();
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
    }
    void wait_done() override {
        g_limiter.waits.fetch_add(1, std::memory_order_relaxed);
        spun_us = spun_from_ ? std::max<std::int64_t>(0, now() - spun_from_) : 0;
        if (spun_us) g_limiter.spin_us.fetch_add(static_cast<std::uint64_t>(spun_us), std::memory_order_relaxed);
        slept_until_ = 0;
        spun_from_ = 0;
    }
    // This frame's spin, on a core (the bottleneck meter leaves it out of the
    // main thread's own work).
    std::int64_t spun_us = 0;

private:
    // This frame's wait (one RealClock lives for one update): when its last
    // sleep ended, and when its spin began.
    std::int64_t slept_until_ = 0;
    std::int64_t spun_from_ = 0;
};

struct ReplayClock final : FlipClock {
    std::int64_t at;
    explicit ReplayClock(std::int64_t t) : at(t) {}
    std::int64_t now() override { return at; }
    void sleep_us(std::int64_t) override {}
};

// The unsigned-to-float conversion the compiler emitted for the frame's
// microseconds (a negative count halves and doubles); the count is never
// negative in practice, so this is float(int64).
inline float us_to_float(std::int64_t us) {
    if (us >= 0) return static_cast<float>(us);
    const auto u = static_cast<std::uint64_t>(us);
    const float h = static_cast<float>((u >> 1) | (u & 1));
    return h + h;
}

inline std::int64_t seconds_to_us(float s) {
    const double d = static_cast<double>(s) * 1000000.0;  // the eboot converts to double first
    return d >= 9223372036854775808.0 ? static_cast<std::int64_t>(d - 9223372036854775808.0) ^ INT64_MIN
                                      : static_cast<std::int64_t>(d);
}

// The window object at data_5940e00: told once to run at 60 Hz when the
// flipper is asked to (+0x4c, +0x4d flags and +0x50 = 60).
constexpr std::uint64_t kWindowObjectSlot = 0x5940e00;
std::uint64_t g_slide = 0;
// This frame runs with no target (a loading screen, engine/loading.h); set by
// the hook for its own update only, never for compare mode's replay.
bool g_fast_target = false;
// BBHOST_SIM_FRAME_TIME=1 (a test mode for slow devices, converted rates
// only): each frame counts as its target's length - 1/60 at 60, 1/120 at 120,
// the swing's (BBHOST_TEST_FPS_SWING) when it moves - instead of the time it
// took, so a software device that runs a frame a second still steps the game
// as at that rate: every clock of the game, the effects' schedule with them,
// advances a target's length a frame. The game then runs slower than real
// time; a loading screen (no target) keeps its measured time.
const bool g_sim_frame_time = [] {
    const char* e = std::getenv("BBHOST_SIM_FRAME_TIME");
    const bool on = e && e[0] == '1';
    if (on) host_log("frame rate: BBHOST_SIM_FRAME_TIME=1: each frame counts as its target's length (a test mode)");
    return on;
}();
// BBHOST_BENCH_UNCAPPED=1 (with BBHOST_UNCAP=1, which completes flips at
// once): every frame runs with no target - a measure of how fast the machine
// can run the game's frames, not a way to play it: at 60 and 90 the steps
// Kyo's lists fix at 1/60 then go by faster than real time. Stand still
// to measure. A rate of the option's - or Uncapped's - is the way to play it fast.
const bool g_bench_uncapped = [] {
    const char* e = std::getenv("BBHOST_BENCH_UNCAPPED");
    return e && e[0] == '1';
}();

constexpr float kThirtieth = 0.0333333351f, kSixtieth = 0.0166666675f;  // 0x3d088889, 0x3c888889
// The shortest frame the frame clock's values believe: a guard against a zero
// or negative measurement, not a limit.
constexpr float kShortestFrame = 1.0f / 20000.0f;

// `target`: 0 runs the game's own mode (30); above 0 the converted pace, the
// game's mode 2 with this target - kSixtieth at 60, so 60 is the eboot's own
// mode 2 exactly.
void sprj_flipper_update(SprjFlipper* f, FlipClock& clock, float target) {
    const bool converted = target > 0.0f;
    f->secondary_mode_active = f->secondary_mode_requested;
    f->secondary_mode_requested = 0;
    std::uint32_t mode = f->secondary_mode_active ? f->secondary_flip_mode_raw : f->primary_flip_mode_raw;
    if (converted) mode = static_cast<std::uint32_t>(SprjFlipMode::Fps60WithoutSkip);
    if (mode > 4) mode = 0;
    switch (mode) {
        case 0: f->frame_advance_count = 2; f->allow_frame_skip = 1; f->target_frame_seconds = kThirtieth; f->foreground_history_count = 1; f->background_history_count = 30; break;
        case 1: f->frame_advance_count = 2; f->allow_frame_skip = 1; f->target_frame_seconds = kThirtieth; f->foreground_history_count = 0; f->background_history_count = 30; break;
        case 2: f->frame_advance_count = 1; f->allow_frame_skip = 1; f->target_frame_seconds = kSixtieth; f->foreground_history_count = 0; f->background_history_count = 30; break;
        case 3: f->frame_advance_count = 1; f->allow_frame_skip = 0; f->target_frame_seconds = kThirtieth; f->foreground_history_count = 1; f->background_history_count = 30; break;
        default: f->frame_advance_count = 1; f->allow_frame_skip = 0; f->target_frame_seconds = kThirtieth; f->foreground_history_count = 0; f->background_history_count = 30; break;
    }
    if (converted) {
        f->target_frame_seconds = target;
        // The 60 FPS patch list zeroes both history counts (its two movabs
        // edits); the same here.
        f->foreground_history_count = 0;
        f->background_history_count = 0;
        // A loading screen (engine/loading.h): no target, so no wait; the
        // 60 FPS++ frame-time cave (0x2418e3d) clamps the measured frame time
        // to [target, 1/30], so game time stays real time.
        if (g_fast_target) f->target_frame_seconds = 0.0f;
    }
    bool no_wait = false;
    if (!converted && f->reset_to_30_fps_pending) {
        f->frame_advance_count = 1;
        f->allow_frame_skip = 0;
        f->target_frame_seconds = kThirtieth;
        f->foreground_history_count = 0;
        f->background_history_count = 0;
        f->reset_to_30_fps_pending = 0;
        no_wait = true;
    }
    if (!converted) {
        if (f->override_foreground_history_count >= 0) f->foreground_history_count = static_cast<std::uint32_t>(f->override_foreground_history_count);
        if (f->override_background_history_count >= 0) f->background_history_count = static_cast<std::uint32_t>(f->override_background_history_count);
        if (f->reset_frame_history) {
            f->foreground_history_count = 0;
            f->background_history_count = 0;
            f->reset_frame_history = 0;
        }
        if (f->force_frame_advance) {  // one 64-bit store over both counts; the flag is not cleared here
            f->foreground_history_count = 0;
            f->background_history_count = 0;
        }
    } else {
        f->override_foreground_history_count = -1;
        f->override_background_history_count = -1;
        f->reset_frame_history = 0;
        f->force_frame_advance = 0;
        f->reset_to_30_fps_pending = 0;
    }
    // Frame skip and the tearing flag always off, whatever the flip mode set
    // (the catch-up history counts at +0x268/+0x26c, the flipper's +0x14):
    // with frame skip on, frames after a late one are shortened to catch up,
    // bursts the pacing measured as a 2 ms spread on screen against 0.4 off
    // (2026-12-08); the tearing flag has no say where bbhost's V-Sync
    // presents. Kyo's skip/tear patch list set the same through the eboot's
    // switch, which this update stands in for.
    if (clock.live_flags()) {
        f->foreground_history_count = 0;
        f->background_history_count = 0;
        f->allow_frame_skip = 0;
    }
    f->previous_frame_microseconds = f->current_frame_microseconds;
    std::int64_t now = clock.now();
    f->current_frame_microseconds = static_cast<std::uint64_t>(now);
    // A plugin's time scale (frame_rate_set_time_scale): at 30 the game
    // advances a fixed step a frame, so a longer frame is slower time and a
    // shorter one faster, as far as the machine keeps up. At a converted rate
    // with the step ours (each_frame) the step scales and the pace stays.
    const float pace_scale = converted && g_scale_by_step.load(std::memory_order_relaxed)
                                 ? 1.0f
                                 : g_time_scale.load(std::memory_order_relaxed);
    std::int64_t interval_us = seconds_to_us(f->target_frame_seconds / pace_scale);
    // A game frame that took half its interval more than it had (with the log
    // on; the first 400): the game's own thread - its update and the GX hooks
    // it calls - ran long, before any wait here. The presenter's `hitch:`
    // line (host/window.cpp) says when a frame was held up after this.
    // Where it went: the thread's time on a core, its waits on other threads,
    // its sleeps and file reads (host/frame_stats.h, timed while the
    // bottleneck meter runs); what is left the thread was ready but off a
    // core (another thread had it) or in a page fault. The flip it ends
    // finds the frame's samples (BBHOST_SAMPLE=main, host/sampler.h).
    if (clock.live_flags() && host_tooling() && interval_us > 0) {
        static int game_hitches = 0;
        static std::uint64_t last_run = 0, last_wait[3] = {};
        const std::uint64_t run = host_thread_run_ns();
        std::uint64_t wait[3];
        for (int k = 0; k < 3; ++k) wait[k] = main_thread_waited_total_ns(k);
        const std::int64_t took = now - static_cast<std::int64_t>(f->previous_frame_microseconds);
        if (!loading_screen_up() && last_run != 0 && took > interval_us + std::max<std::int64_t>(interval_us / 2, 4000) &&
            took < 2000000 && game_hitches < 400) {
            ++game_hitches;
            const auto ms = [](std::uint64_t ns) { return static_cast<double>(ns) / 1e6; };
            const double on_core = ms(run - last_run), sync = ms(wait[0] - last_wait[0]), sleep = ms(wait[1] - last_wait[1]),
                         file = ms(wait[2] - last_wait[2]);
            const double off = static_cast<double>(took) / 1e3 - on_core - sync - sleep - file;
            host_log("hitch: the game's frame took %.1f ms (its interval %.1f ms) before the limiter, flip %llu: on a core %.1f, "
                     "waiting on other threads %.1f, sleeping %.1f, files %.1f, off a core %.1f ms",
                     static_cast<double>(took) / 1e3, static_cast<double>(interval_us) / 1e3,
                     static_cast<unsigned long long>(hle_video_flip_count()), on_core, sync, sleep, file, off > 0.0 ? off : 0.0);
        }
        last_run = run;
        for (int k = 0; k < 3; ++k) last_wait[k] = wait[k];
    }

    // The last frames that ran behind, up to the foreground count of them:
    // how much time they took together.
    const std::uint32_t allowance = f->foreground_history_count;
    std::uint32_t walked = 0;
    std::uint64_t behind_us = 0;
    for (int back = 0; walked < allowance; --back) {
        const SprjFlipperFrameHistoryEntry& e = f->frame_history[(f->frame_history_index + static_cast<std::uint32_t>(back)) & 0x1f];
        behind_us += e.elapsed_microseconds;
        ++walked;
        if (e.delayed_or_behind == 0) break;
    }
    if (f->frame_behind) {
        const std::uint64_t budget = static_cast<std::uint64_t>(walked + 1) * static_cast<std::uint64_t>(interval_us);
        if (behind_us + static_cast<std::uint64_t>(interval_us) > budget) {
            const std::uint64_t third = static_cast<std::uint64_t>(interval_us) / 3;
            if (budget <= behind_us) {
                interval_us = static_cast<std::int64_t>(third);
            } else {
                std::uint64_t rem = budget - behind_us;
                if (static_cast<std::uint64_t>(interval_us) < rem) rem = static_cast<std::uint64_t>(interval_us);
                if (third > rem) rem = third;
                interval_us = static_cast<std::int64_t>(rem);
            }
        }
    }
    if (!(no_wait || f->force_no_sleep)) {
        BB_ZONE("pace: the frame limiter's wait");
        const float target_s = us_to_float(interval_us) / 1000000.0f;
        const std::int64_t prev = static_cast<std::int64_t>(f->previous_frame_microseconds);
        float remaining = target_s - us_to_float(now - prev) / 1000000.0f;
        const float margin = clock.spin_margin_s();
        const float min_sleep = clock.min_sleep_s();
        while (!(0.0f > remaining)) {
            const float left = std::min(target_s, remaining);
            if (left <= 0.0f) break;
            if (!(left <= min_sleep) && !(left <= margin)) {
                const auto us = static_cast<std::int32_t>((left - margin) * 1000.0f * 1000.0f);
                if (us > 0) clock.sleep_us(us);
            } else {
                clock.spin_pause();
            }
            now = clock.now();
            f->current_frame_microseconds = static_cast<std::uint64_t>(now);
            remaining = target_s + us_to_float(now - prev) / -1000000.0f;
        }
        clock.wait_done();
        // The fixed grid: a wake-up later than the deadline by no more than a
        // quarter of the interval counts as the deadline itself. The next
        // frame's deadline is then this one plus the interval - the late
        // wake-up is taken back from the next wait instead of pushing every
        // later frame back - and the frame's measured time (the game's step
        // at a converted rate, the FPS average) is the interval, not the
        // timer's jitter. Later than that (a hitch), the grid starts again at
        // the wake-up, as the eboot does every frame.
        if (clock.grid() && interval_us > 0) {
            const std::int64_t deadline = prev + interval_us;
            if (now >= deadline && now - deadline <= interval_us / 4) {
                f->current_frame_microseconds = static_cast<std::uint64_t>(deadline);
                g_limiter_on_grid.fetch_add(1, std::memory_order_relaxed);
            } else if (now > deadline) {
                g_limiter_regrid.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    if (clock.live_flags()) pace_trace::note(pace_trace::kSim);
    if (clock.live_flags())
        g_present_interval_us.store(no_wait || f->force_no_sleep ? 0 : seconds_to_us(f->target_frame_seconds / pace_scale),
                                    std::memory_order_relaxed);
    if (f->force_no_sleep) f->frame_behind = 1;
    const std::uint32_t idx = (f->frame_history_index + 1) & 0x1f;
    f->frame_history_index = idx;
    const std::int64_t frame_us = static_cast<std::int64_t>(f->current_frame_microseconds - f->previous_frame_microseconds);
    f->frame_history[idx].elapsed_microseconds = static_cast<std::uint64_t>(frame_us);
    f->frame_history[idx].delayed_or_behind = f->frame_behind;
    const float frame_s = us_to_float(frame_us) / 1000000.0f;
    f->measured_frame_seconds = frame_s;
    if (g_sim_frame_time && converted && f->target_frame_seconds > 0.0f) f->measured_frame_seconds = f->target_frame_seconds;
    // On time, unless this frame and the late ones before it overran their
    // budget (plus 1% of the target), in which case only when the allowance
    // is used up.
    bool exhausted = allowance == 0;
    if (f->frame_behind) exhausted = walked >= allowance;
    const std::int64_t tolerance_us = seconds_to_us(f->target_frame_seconds * 0.00999999978f);
    const std::int64_t target_us = seconds_to_us(f->target_frame_seconds);
    const std::uint64_t budget = static_cast<std::uint64_t>(walked + 1) * static_cast<std::uint64_t>(target_us) + static_cast<std::uint64_t>(tolerance_us);
    bool on_time = true;
    if (static_cast<std::uint64_t>(frame_us) + behind_us >= budget) on_time = exhausted;
    if (f->force_no_sleep) on_time = false;
    f->frame_behind = on_time ? 0 : 1;
    if (!on_time) f->frame_advance_count = 0;
    float sum = 0.0f;
    for (int k = 0; k < 15; ++k) {
        const float v = f->fps_frame_time_history[k + 1];
        f->fps_frame_time_history[k] = v;
        sum = sum + v;
    }
    f->fps_frame_time_history[15] = frame_s;
    sum = sum + frame_s;
    f->calculated_fps = sum <= 0.00100000005f ? 0.0f : 16.0f / sum;
    f->force_no_sleep = 0;
    if (g_slide) {
        const auto window = get<std::uint64_t>(g_slide + (kWindowObjectSlot - kPreferredGuestSlide));
        if (window && f->request_window_60_hz) {
            put<std::uint8_t>(window + 0x4c, 1);
            put<std::uint8_t>(window + 0x4d, 1);
            put<std::uint32_t>(window + 0x50, 60);
            f->request_window_60_hz = 0;
        }
    }
}

// --- the entry ----------------------------------------------------------------

enum class Source { Guest, Ours, Compare };
Source g_source = Source::Ours;

// Compare mode: the guest's update runs; its caller's return address is
// swapped for frame_ret (asm below), which calls frame_after as the update
// returns. There ours replays the frame from the snapshot taken at entry,
// with the release time the guest reached, and every field the update
// writes is compared before any other code can touch the object.
struct Pending {
    SprjFlipper* flipper;
    std::uint64_t ret;  // the caller's return address
    SprjFlipper before;
};
thread_local Pending t_pending;
std::atomic<std::uint64_t> g_compared{0}, g_mismatched{0};

void compare_fields(const SprjFlipper& ours, const SprjFlipper& guest) {
    static int logged = 0;
    const auto miss = [&](const char* what, double a, double b) {
        g_mismatched.fetch_add(1, std::memory_order_relaxed);
        if (logged++ < 20) {
            const SprjFlipper& b0 = t_pending.before;
            host_log("frame source: compare mismatch %s: ours %g guest %g (before: mode %u/%u active %u fg %u bg %u ovr %d/%d flags %u %u %u %u reset30 %u)",
                     what, a, b, b0.primary_flip_mode_raw, b0.secondary_flip_mode_raw, b0.secondary_mode_active,
                     b0.foreground_history_count, b0.background_history_count, b0.override_foreground_history_count,
                     b0.override_background_history_count, b0.frame_behind, b0.reset_frame_history, b0.force_frame_advance,
                     b0.force_no_sleep, b0.reset_to_30_fps_pending);
        }
    };
    const auto eq = [&](const char* what, auto a, auto b) {
        if (!(a == b)) miss(what, static_cast<double>(a), static_cast<double>(b));
    };
    eq("frame_advance_count", ours.frame_advance_count, guest.frame_advance_count);
    eq("allow_frame_skip", ours.allow_frame_skip, guest.allow_frame_skip);
    eq("target_frame_seconds", ours.target_frame_seconds, guest.target_frame_seconds);
    eq("previous_frame_microseconds", ours.previous_frame_microseconds, guest.previous_frame_microseconds);
    eq("current_frame_microseconds", ours.current_frame_microseconds, guest.current_frame_microseconds);
    eq("frame_history_index", ours.frame_history_index, guest.frame_history_index);
    const std::uint32_t i = guest.frame_history_index & 0x1f;
    eq("history.elapsed", ours.frame_history[i].elapsed_microseconds, guest.frame_history[i].elapsed_microseconds);
    eq("history.behind", ours.frame_history[i].delayed_or_behind, guest.frame_history[i].delayed_or_behind);
    eq("measured_frame_seconds", ours.measured_frame_seconds, guest.measured_frame_seconds);
    eq("foreground_history_count", ours.foreground_history_count, guest.foreground_history_count);
    eq("background_history_count", ours.background_history_count, guest.background_history_count);
    eq("frame_behind", ours.frame_behind, guest.frame_behind);
    eq("reset_frame_history", ours.reset_frame_history, guest.reset_frame_history);
    eq("force_no_sleep", ours.force_no_sleep, guest.force_no_sleep);
    eq("secondary_mode_active", ours.secondary_mode_active, guest.secondary_mode_active);
    eq("secondary_mode_requested", ours.secondary_mode_requested, guest.secondary_mode_requested);
    for (int k = 0; k < 16; ++k) eq("fps_history", ours.fps_frame_time_history[k], guest.fps_frame_time_history[k]);
    eq("calculated_fps", ours.calculated_fps, guest.calculated_fps);
    eq("reset_to_30_fps_pending", ours.reset_to_30_fps_pending, guest.reset_to_30_fps_pending);
    eq("request_window_60_hz", ours.request_window_60_hz, guest.request_window_60_hz);
}

}  // namespace
extern "C" void frame_ret();
extern "C" GUEST_ABI std::uint64_t frame_after();
namespace {

// BBHOST_FRAME_STATS: the main loop's work in the frame that is ending. The
// manager's +0x28 still holds the time (gettimeofday, us) it released the last
// frame at, until the update about to run replaces it.
void note_main_frame_work(std::uint64_t m) {
    if (!frame_stats_enabled()) return;
    // The same clock the guest's gettimeofday reads (hle/libc.cpp), on both
    // platforms.
    const std::int64_t now = host_clock_realtime_us();
    const std::int64_t last = get<std::int64_t>(m + 0x28);
    if (last > 0 && now >= last && now - last < 10000000) frame_stats_main_frame(static_cast<std::uint64_t>(now - last), hle_video_flip_count());
}

// BBHOST_UNCAPPED_FPS=N (30..960): Uncapped's rate whatever the display's
// refresh rate (engine/uncapped_limit.h); 0 when unset.
const int g_uncapped_forced = [] {
    const char* e = std::getenv("BBHOST_UNCAPPED_FPS");
    return uncapped_limit::forced_fps(e && *e ? std::atoi(e) : 0);
}();

// BBHOST_TEST_FPS_SWING (a test switch, converted rates only): the target
// moves while the game runs, so one process can be held at two rates or at a
// rate that keeps changing - what a variable refresh display, a busy scene
// or a debugger does to the frame time. The same heap at both rates is what
// a rate-invariance differential compares (tmp tools: rateinv).
//   square:<lo>:<hi>:<s>   <lo> fps for <s> seconds, then <hi> for <s>, ...
//   random:<lo>:<hi>:<s>   a new rate in [lo, hi] every <s> seconds
//   jitter:<lo>:<hi>       a new rate in [lo, hi] every frame
//   sine:<lo>:<hi>:<s>     from lo to hi and back over <s> seconds
// The code immediates and counts keep the rate's values.
struct FpsSwing {
    enum Kind { Off, Square, Random, Jitter, Sine } kind = Off;
    float lo = 0, hi = 0, period = 1;
};
const FpsSwing g_swing = [] {
    FpsSwing s;
    const char* e = std::getenv("BBHOST_TEST_FPS_SWING");
    if (!e || !*e) return s;
    char kind[16] = {};
    float lo = 0, hi = 0, period = 1;
    const int n = std::sscanf(e, "%15[a-z]:%f:%f:%f", kind, &lo, &hi, &period);
    if (n < 3 || !(lo >= 10.0f) || !(hi >= lo) || !(hi <= 1000.0f) || !(period > 0.0f)) {
        host_log("frame rate: BBHOST_TEST_FPS_SWING=%s not understood (kind:lo:hi[:seconds]); ignored", e);
        return s;
    }
    s.kind = !std::strcmp(kind, "square")   ? FpsSwing::Square
             : !std::strcmp(kind, "random") ? FpsSwing::Random
             : !std::strcmp(kind, "jitter") ? FpsSwing::Jitter
             : !std::strcmp(kind, "sine")   ? FpsSwing::Sine
                                            : FpsSwing::Off;
    s.lo = lo;
    s.hi = hi;
    s.period = period;
    if (s.kind == FpsSwing::Off) host_log("frame rate: BBHOST_TEST_FPS_SWING kind %s unknown; ignored", kind);
    else host_log("frame rate: BBHOST_TEST_FPS_SWING %s %.1f..%.1f fps, %.2f s (a test switch)", kind, static_cast<double>(lo),
                  static_cast<double>(hi), static_cast<double>(period));
    return s;
}();

// The swing's target for this frame, or `base` when it is off.
float swing_target(float base) {
    if (g_swing.kind == FpsSwing::Off) return base;
    static const auto t0 = std::chrono::steady_clock::now();
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    static std::uint64_t rng = 0x9e3779b97f4a7c15ull;
    const auto next_unit = [] {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return static_cast<double>(rng >> 11) * (1.0 / 9007199254740992.0);
    };
    double fps = g_swing.lo;
    switch (g_swing.kind) {
        case FpsSwing::Square: fps = (static_cast<std::int64_t>(t / g_swing.period) & 1) ? g_swing.hi : g_swing.lo; break;
        case FpsSwing::Random: {
            static std::int64_t slot = -1;
            static double held = g_swing.lo;
            const auto now_slot = static_cast<std::int64_t>(t / g_swing.period);
            if (now_slot != slot) {
                slot = now_slot;
                held = g_swing.lo + (g_swing.hi - g_swing.lo) * next_unit();
            }
            fps = held;
            break;
        }
        case FpsSwing::Jitter: fps = g_swing.lo + (g_swing.hi - g_swing.lo) * next_unit(); break;
        case FpsSwing::Sine:
            fps = g_swing.lo + (g_swing.hi - g_swing.lo) * 0.5 * (1.0 - std::cos(2.0 * 3.14159265358979 * t / g_swing.period));
            break;
        case FpsSwing::Off: break;
    }
    return static_cast<float>(1.0 / fps);
}

// The converted pace's target for this frame; 0 at the game's own 30.
float pace_target_of_rate() {
    if (!g_converted) return 0.0f;
    if (g_game_fps == 60) return swing_target(kSixtieth);  // the eboot's own mode 2
    return swing_target(1.0f / static_cast<float>(g_game_fps));
}

// Frame generation's pace (engine/fg_pace.h, host/framegen.h). AMD's
// swapchain shows a generated frame half way between two real ones, timed
// from how far apart the real ones came; it is even only while they come
// evenly. Under a cap the machine reaches, the limiter makes them even. Above
// what it reaches (960, or Display-Limited at 180 Hz with ~80 real frames)
// nothing waits: the GPU is full, the game's frames queue behind it, each
// starts when the queue lets it, and AMD's generation - on the same GPU,
// after the real frame's work - comes out late by whatever the next frame put
// ahead of it. Kyo's 960 cap, 80 real (160 shown): latency, stutter and
// uneven frames.
// So while frames are generated: the real frames are held to half the
// display's refresh rate at most, whatever the cap - real and generated
// together never past the display (Kyo: 960 at 180 Hz is 90 real + 90
// generated; 40 + 40 is fine where that is all the game manages; at 960 the
// game reached 99 real, 197 shown on 180 Hz, and the frames past it tore) -
// Display-Limited among them; and a cap that is not reached is replaced by a
// held one, 3% under the rate the game manages, so the limiter - not the GPU's
// queue - starts each frame (fg_pace::note). The GPU's busy share would say
// when there is room, but AMD's generation is not in it (host/gpu_busy.cpp
// counts our command buffers): 84% there was a full GPU in the 2026-11-06
// runs. BBHOST_FG_PACE=0: the cap as it is.
// A change of the upscaler, its quality, Sharpness, TAA strength or frame
// generation lets the held pace go and skips the next 64 frames (the scene's
// targets made again at a new size, the bridge's context): it was learned
// from a picture that is no longer drawn, and the rebuild's hitch would
// otherwise be held as the pace (Kyo, 2026-11-07: swapping in game "tanks
// performance until restarting" - FSR 3 held at 62 real frames of the 90 it
// made, the limiter waiting 5.7 ms a frame). And a held pace the limiter
// waits on for more than a tenth of each frame comes down at once to what the
// frames take, not 2% each 256 frames.
struct FgPace {
    bool on = true;
    double headroom = 1.03;  // the held interval over the one the frames manage (BBHOST_FG_PACE_HEADROOM=<percent>)
    fg_pace::Pace pace;
    // The window's start, for the log's GPU share.
    std::uint64_t window_ns = 0, busy_ns = 0, gpu_on = 0;
};
FgPace g_fg_pace = [] {
    FgPace p;
    const char* e = std::getenv("BBHOST_FG_PACE");
    p.on = !(e && e[0] == '0');
    if (const char* h = std::getenv("BBHOST_FG_PACE_HEADROOM"); h && *h) p.headroom = 1.0 + std::clamp(std::atof(h), 0.0, 50.0) / 100.0;
    return p;
}();

bool fg_generating() { return framegen_shown_per_frame() > 1.5f; }

// The upscaler's settings a held pace was learned under.
std::uint64_t fg_settings_key() {
    const HostSettings& h = host_settings_ref();
    return static_cast<std::uint64_t>(h.upscaler) | static_cast<std::uint64_t>(h.upscale_quality) << 8 |
           static_cast<std::uint64_t>(h.frame_generation) << 16 | static_cast<std::uint64_t>(h.sharpness * 100.0f + 0.5f) << 24 |
           static_cast<std::uint64_t>(h.taa_strength * 100.0f + 0.5f) << 40 | static_cast<std::uint64_t>(h.char_motion) << 48;
}

// The frame just paced: its interval since the last one and the limiter's
// wait in it, under the cap `cap` (fg_cap_target; 0 on a loading screen).
void fg_pace_note(std::uint64_t now_ns, std::uint64_t wait_ns, float cap) {
    FgPace& f = g_fg_pace;
    fg_pace::Pace& p = f.pace;
    const bool pacing = f.on && cap > 0.0f && fg_generating() && !loading_screen_up();
    const fg_pace::Step s = fg_pace::note(p, now_ns, wait_ns, cap, pacing, pacing ? fg_settings_key() : p.settings_key, f.headroom);
    if (s.kind == fg_pace::Step::LetGo) host_log("frame rate: frame generation's held pace %.1f fps let go", 1.0 / s.before);
    if (s.kind == fg_pace::Step::LetGoSettings)
        host_log("frame rate: frame generation's held pace %.1f fps let go: the upscaler's settings changed", 1.0 / s.before);
    if (s.window_start) {
        f.window_ns = s.window_from_ns;
        const GpuBusy b = host_gpu_busy();
        f.busy_ns = b.busy_ns;
        f.gpu_on = b.on;
    }
    if (s.kind != fg_pace::Step::Window) return;
    if ((s.before > 0.0f) != (p.held_s > 0.0f) || (p.windows % 64 == 0 && p.held_s > 0.0f)) {
        const GpuBusy b = host_gpu_busy();
        const bool gpu_known = f.gpu_on && b.on && now_ns > f.window_ns;
        const double gpu = gpu_known ? static_cast<double>(b.busy_ns - f.busy_ns) / static_cast<double>(now_ns - f.window_ns) : -1.0;
        host_log("frame rate: frame generation's held pace %.1f fps (cap %.1f; real frames %.1f/s, limiter wait %.1f ms, gpu %s)",
                 p.held_s > 0.0f ? 1.0 / p.held_s : 1.0 / cap, 1.0 / cap, 1.0 / s.interval_s, s.wait_s * 1e3,
                 gpu_known ? (std::to_string(static_cast<int>(gpu * 100.0 + 0.5)) + "%").c_str() : "unknown");
    }
}

// The cap's real frame interval: the rate's, and while frames are generated
// at least two refreshes of the display the game is on (fg_pace::cap_s;
// host_display_refresh_hz: safe off the window's thread - the flip clock asks
// it too), the one Display-Limited is the rate of; the cap's alone where no
// display says a rate (headless).
float fg_cap_target() {
    static bool was = false;
    const float t = pace_target_of_rate();
    const bool generating = t > 0.0f && g_fg_pace.on && fg_generating();
    const bool loading = loading_screen_up();
    const float hz = generating && !loading ? host_display_refresh_hz() : 0.0f;
    // With variable refresh the display waits for the frame: no refresh to
    // divide - V-Sync's Variable, or its On on a display seen to do it.
    const bool vsync = host_settings_ref().vsync && !host_settings_ref().vrr && !host_display_vrr_seen();
    const float cap = fg_pace::cap_s(t, generating, loading, hz, vsync);
    const bool on = generating && !loading && cap > t;
    if (on && !was)
        host_log("frame rate: frame generation on: real frames at most %.0f a second, %.0f shown at the display's %.0f Hz%s (the cap %.0f)",
                 static_cast<double>(1.0f / cap), static_cast<double>(2.0f / cap), static_cast<double>(hz),
                 vsync ? ", a whole number of refreshes each with V-Sync" : "", static_cast<double>(1.0f / t));
    if (!on && was)
        host_log("frame rate: frame generation's half-refresh limit off: %s",
                 loading ? "a loading screen (its frames uncapped, none generated)"
                 : !generating ? "no frames generated"
                 : !(hz >= fg_pace::kLeastHz) ? "no display says a rate of 48 Hz or more"
                                               : "the cap is under half the refresh rate");
    was = on;
    return cap;
}

// The steady pace (engine/steady_pace.h): a cap the frames do not reach is
// replaced by a held pace a little under what they manage, found from the
// pipeline's own lag, so the limiter starts each frame on its grid instead of
// the command processor's or the GPU's queue. At the rates whose flips
// complete as their frame is done (above 60: hle/video.cpp), without frame
// generation (fg_pace holds those), and where the display shows a frame when
// it comes - V-Sync off or Variable, or a display seen to refresh so: with
// V-Sync on a fixed refresh the display's own grid shows the frames.
// Off by default since v0.2.39 (BBHOST_STEADY_PACE=1 turns it on): on a
// recording-bound desktop with V-Sync off or a variable refresh rate - where
// it applies, and the command processor holds the frame - the pace stepped
// down each time the limiter's wait halved and cost 15-22% of the frame rate:
// an RTX 4070 on two Xeon Gold 6230, 1080p, V-Sync off, a 960 cap, 134.5 /
// 128.0 / 122.4 fps at Old Yharnam, Central Yharnam and the Nightmare of
// Mensis against 174.8 / 151.9 / 150.0 without it (2026-12-19; the recorder
// not resting under it, BBHOST_STEADY_RECORDER_REST=0, did not change that).
// BBHOST_STEADY_HEADROOM=<percent>, BBHOST_STEADY_LAG=<percent of an
// interval> tune it.
struct Steady {
    bool on = false;
    steady_pace::Tuning tune;
    steady_pace::Pace pace;
    std::uint64_t slows = 0, probes = 0, sets = 0;  // for the log
};
Steady g_steady = [] {
    Steady s;
    const char* e = std::getenv("BBHOST_STEADY_PACE");
    s.on = e && e[0] == '1';
    if (const char* h = std::getenv("BBHOST_STEADY_HEADROOM"); h && *h) s.tune.headroom = 1.0 + std::clamp(std::atof(h), 0.0, 50.0) / 100.0;
    if (const char* h = std::getenv("BBHOST_STEADY_LAG"); h && *h) s.tune.lag_rise = std::clamp(std::atof(h), 1.0, 400.0) / 100.0;
    return s;
}();
// The pipeline's lag and the backlog's holds since the last frame (any thread's).
std::atomic<std::uint64_t> g_lag_sum_ns{0}, g_lag_n{0}, g_held_back_ns{0};

// BBHOST_STEADY_AB=<seconds> (a test; with BBHOST_PACE_TRACE=1): the steady
// pace by turns on and off for that long, each turn's frames - but its first
// three seconds, the pace finding its place - a `pace:` line of their own. A
// run with it against a run without is a comparison of two states of the
// machine as much as of the two paces (a laptop's power limit after minutes of
// load took a third of the frame rate between two such runs).
//
// BBHOST_AB_WHAT=recorder_rest: the turns are the recorder's rest instead
// (host/recorder_rest.h) - always, then never - with the steady pace on
// throughout, and each turn's line is followed by the recorder's spin and
// replay time and the command processor's CPU time in it.
struct SteadyAb {
    std::uint64_t turn_ns = 0;  // 0: not asked for
    std::uint64_t since_ns = 0;
    bool off = false, settled = false;
    int what = 0;  // 0 the steady pace, 1 the recorder's rest
    std::uint64_t spin_at = 0, replay_at = 0, cp_at = 0, counted_at = 0;
};
SteadyAb g_steady_ab = [] {
    SteadyAb a;
    if (const char* e = std::getenv("BBHOST_STEADY_AB")) {
        const long s = std::strtol(e, nullptr, 10);
        if (s >= 5 && s <= 600) a.turn_ns = static_cast<std::uint64_t>(s) * 1000000000ull;
    }
    if (const char* w = std::getenv("BBHOST_AB_WHAT"); w && std::strcmp(w, "recorder_rest") == 0) a.what = 1;
    return a;
}();
void steady_ab_note(std::uint64_t now_ns) {
    SteadyAb& a = g_steady_ab;
    if (!a.turn_ns) return;
    if (!a.since_ns) {
        a.since_ns = now_ns;
        if (a.what == 1) host_gpu_recorder_test_rest(1);
    } else if (!a.settled && now_ns - a.since_ns >= 3000000000ull) {
        a.settled = true;
        pace_trace::mark(nullptr);
        host_gpu_recorder_ns(&a.replay_at, &a.spin_at);
        a.cp_at = gxvk_lists::cp_cpu_ns();
        a.counted_at = now_ns;
    } else if (now_ns - a.since_ns >= a.turn_ns) {
        if (a.what == 1) {
            pace_trace::mark(a.off ? "a turn with the recorder's rest OFF" : "a turn with the recorder's rest ON");
            std::uint64_t replay = 0, spin = 0;
            host_gpu_recorder_ns(&replay, &spin);
            const double span = static_cast<double>(now_ns - a.counted_at) / 100.0;  // for percent
            host_log("pace:   in that turn the recorder spun %.0f%% of its time and replayed %.0f%%; the command processor used %.0f%% of a core",
                     static_cast<double>(spin - a.spin_at) / span, static_cast<double>(replay - a.replay_at) / span,
                     static_cast<double>(gxvk_lists::cp_cpu_ns() - a.cp_at) / span);
        } else {
            pace_trace::mark(a.off ? "a turn with the steady pace OFF" : "a turn with the steady pace ON");
        }
        a.off = !a.off;
        if (a.what == 1) host_gpu_recorder_test_rest(a.off ? 0 : 1);
        a.settled = false;
        a.since_ns = now_ns;
    }
}

bool steady_applies(float cap) {
    if (!g_steady.on || (g_steady_ab.off && g_steady_ab.what == 0) || !(cap > 0.0f) || g_game_fps <= 60 || loading_screen_up() || fg_generating()) return false;
    const HostSettings& h = host_settings_ref();
    return !h.vsync || h.vrr || host_display_vrr_seen();
}

// The frame just paced (as fg_pace_note), under the cap `cap`.
void steady_pace_note(std::uint64_t now_ns, std::uint64_t wait_ns, float cap) {
    Steady& g = g_steady;
    steady_ab_note(now_ns);
    const std::uint64_t lag_n = g_lag_n.exchange(0, std::memory_order_relaxed);
    const std::uint64_t lag_sum = g_lag_sum_ns.exchange(0, std::memory_order_relaxed);
    const std::uint64_t blocked = g_held_back_ns.exchange(0, std::memory_order_relaxed);
    const steady_pace::Step s =
        steady_pace::note(g.pace, now_ns, wait_ns, blocked, lag_n ? lag_sum / lag_n : 0, cap, steady_applies(cap), g.tune);
    using K = steady_pace::Step;
    // BBHOST_STEADY_TRACE=1: every window of a held pace.
    static const bool trace = [] {
        const char* e = std::getenv("BBHOST_STEADY_TRACE");
        return e && e[0] == '1';
    }();
    if (trace && s.window && (s.before > 0.0f || g.pace.held_s > 0.0f))
        host_log("steady: held %.2f ms; frames %.2f (longest %.2f), wait %.2f (least %.2f) of %.2f, lag %.2f (most %.2f) over %.2f, backlog %.1f%%%s%s%s",
                 static_cast<double>(s.before) * 1e3, s.interval_s * 1e3, s.interval_max_s * 1e3, s.wait_s * 1e3, s.wait_min_s * 1e3,
                 static_cast<double>(g.pace.wait_base_s) * 1e3, s.lag_s * 1e3, s.lag_max_s * 1e3, static_cast<double>(g.pace.lag_base_s) * 1e3,
                 s.blocked * 100.0, s.late ? " LATE" : "", s.lag_high ? " LAG" : "", s.wait_low ? " WAIT" : "");
    if (s.kind == K::None) return;
    g.slows += s.kind == K::Slow;
    g.probes += s.kind == K::Probe;
    g.sets += s.kind == K::Hold || s.kind == K::Missed;
    const double held = g.pace.held_s > 0.0f ? 1.0 / static_cast<double>(g.pace.held_s) : 0.0;
    const double was = s.before > 0.0f ? 1.0 / static_cast<double>(s.before) : 0.0;
    switch (s.kind) {
        case K::LetGo: host_log("frame rate: the steady pace %.1f fps let go", was); break;
        case K::Reached: host_log("frame rate: the steady pace %.1f fps let go: the cap %.1f is reached", was, 1.0 / cap); break;
        case K::Hold:
        case K::Missed:
            host_log("frame rate: the steady pace %.1f fps (%s: the frames make %.1f/s; the cap %.1f)", held,
                     s.kind == K::Hold ? "the cap is not reached" : "the frames no longer kept it", 1.0 / s.interval_s, 1.0 / cap);
            break;
        default: {
            // The steps of a held pace: the first hundred, then one in sixteen.
            static std::uint64_t said = 0;
            if (++said > 400 && (said & 15) != 0) break;
            host_log("frame rate: the steady pace %.1f -> %.1f fps (%s; limiter wait %.2f ms of %.2f, lag %.2f ms over %.2f, backlog %.1f%%; "
                     "%llu slower, %llu faster, %llu set so far)",
                     was, held,
                     s.kind == K::Probe   ? "calm, a step faster"
                     : s.kind == K::Taken ? "the lag or the wait stayed so: the scene's, not a queue's"
                     : s.late             ? "frames start late, a step slower"
                     : s.lag_high         ? "the pipeline's lag rose, a step slower"
                                          : "the game is held back for half its slack, a step slower",
                     s.wait_s * 1e3, static_cast<double>(g.pace.wait_base_s) * 1e3, s.lag_s * 1e3,
                     static_cast<double>(g.pace.lag_base_s) * 1e3, s.blocked * 100.0, static_cast<unsigned long long>(g.slows),
                     static_cast<unsigned long long>(g.probes), static_cast<unsigned long long>(g.sets));
        }
    }
}

float pace_target() {
    const float cap = fg_cap_target();
    return steady_pace::target_s(fg_pace::target_s(cap, g_fg_pace.pace.held_s), cap > 0.0f ? g_steady.pace.held_s : 0.0f);
}

// BBHOST_TEST_STEP_FPS=N (a test switch): every frame's step is exactly 1/N
// whatever the frame took - what a machine running N frames a second gives
// the game, at the speed this one manages (game time runs slower than real).
const float g_test_step = [] {
    const char* e = std::getenv("BBHOST_TEST_STEP_FPS");
    const int n = e && *e ? std::atoi(e) : 0;
    return n >= 30 && n <= 2000 ? 1.0f / static_cast<float>(n) : 0.0f;
}();

// After the update, at every converted rate, for the frame about to run: the
// task step (kStepLoad) - the measured frame time clamped to [target, 1/30]
// as the 60 FPS++ cave has it (a loading screen has no target: the measured
// time), times a plugin's time scale, at most 1/30 - the play time's
// milliseconds from it, and the values that follow the frame's seconds, from
// dt: the same with a frame of the rate as the floor while a loading screen
// has no target. Above 60 the cloth's stiffness scale: the square of its
// solver rate (one substep a frame) against the 60 its part files were
// authored at, (60 dt)^2, at most 1 (below 60 the cloth keeps the 60
// tuning), over a smoothed frame time. Each store is one aligned value; a
// reader on a worker sees the last frame's value or this one's.
void each_frame(const SprjFlipper* f) {
    const float scale = g_scale_by_step.load(std::memory_order_relaxed) ? g_time_scale.load(std::memory_order_relaxed) : 1.0f;
    // The longest step: 1/30, or below 30 (a Custom limit of 10 to 29) the
    // rate's own frame - capped at 1/30 a 10 fps frame advanced the game a
    // third of its time, slow motion. A frame longer than that (a stall) is
    // still slow motion, as at every rate.
    const int game_fps = g_game_fps.load(std::memory_order_relaxed);
    const float longest = game_fps > 0 && game_fps < 30 ? 1.0f / static_cast<float>(game_fps) : kThirtieth;
    const auto scaled = [scale, longest](float s) { return scale == 1.0f ? s : std::min(s * scale, longest); };
    // Frame timing's Fixed timestep (host/settings.h fixed_timestep): every
    // frame one frame of the frame rate, whatever it took - what
    // BBHOST_TEST_STEP_FPS does for a test, at the rate chosen. A missed frame
    // is slow motion, not a skip. Display-Limited (frame_cap 0) has no rate of
    // its own to hold, and while another player is in this world every game
    // in the session keeps the same speed: the frame's time, as Delta time
    // (engine/frame_timing.h has the rule).
    frame_timing::Inputs timing;
    timing.fixed = host_settings_ref().fixed_timestep;
    if (timing.fixed) {  // (the world's players read only with it on)
        timing.frame_cap = host_settings_ref().frame_cap;
        timing.game_fps = game_fps;
        timing.others = host_world_others();
        static unsigned logged_others = 0;
        if ((timing.others > 0) != (logged_others > 0)) {
            host_log("frame rate: Fixed timestep %s", timing.others ? "keeps real time: another player is in this world"
                                                                   : "steps by the frame rate again: no other player in this world");
        }
        logged_others = timing.others;
    }
    const float fixed = g_test_step > 0.0f ? g_test_step : frame_timing::fixed_step(timing);
    const float measured = fixed > 0.0f ? fixed : f->measured_frame_seconds;
    const float step = scaled(std::min(std::max(measured, fixed > 0.0f ? fixed : f->target_frame_seconds), longest));
    if (step > 0.0f) {  // also NaN: the cave keeps the last step
        // The frame clock (engine/frame_clock.h): with BBHOST_FRAME_CLOCK=1, or
        // for what counts game time by default (frame_clock::publishing).
        if (frame_clock::on() || frame_clock::publishing()) frame_clock::publish(step);
        frame_tick_frame(step);  // the fixed ticks' count for this frame (engine/frame_tick.h)
        if (g_step_va) put<float>(g_step_va, step);
        if (g_wind_va) put<float>(g_wind_va, wind_pace::step_for(step));
        cloth_wind_frame(step);  // the cloth's gusts hold for 1/30 s of this time (engine/cloth_wind.h)
        if (g_play_ms_va) {
            // The step in whole milliseconds, the rest carried to the next frame.
            g_play_ms_carry += static_cast<double>(step) * 1000.0;
            const auto ms = static_cast<std::int32_t>(g_play_ms_carry);
            g_play_ms_carry -= ms;
            put<std::int32_t>(g_play_ms_va, ms);
        }
        bool water_between = false;
        if (g_sfx_step_va) {
            // The step in whole 1/30 s or 1/60 s (at most one 1/30, or two
            // 1/60), the rest carried (engine/sfx_schedule.h).
            const sfx_schedule::Frame sf =
                sfx_schedule::next(g_sfx_carry, g_sfx_sim_frame > 0.0 ? g_sfx_sim_frame : static_cast<double>(step), g_sfx_steps_a_second);
            put<float>(g_sfx_step_va, sf.seconds);
            decomp_sfx_gate_frame(g_sfx_gate && sf.whole == 0);
            decomp_sfx_step_frame(sf.whole == 0);
            decomp_sfx_frame_time(sf.frame, sf.from, sf.into);
            water_between = sf.whole == 0;
        }
        // The water interaction's steps (decomp/gx/water_gate.cpp): the
        // effects' whole steps when they step in whole 1/30 s - one clock, the
        // same frames - else the same schedule of whole 1/30 s on the same
        // frame time.
        if (!g_sfx_step_va || g_sfx_steps_a_second != 30) {
            water_between =
                sfx_schedule::next(g_water_carry, g_sfx_sim_frame > 0.0 ? g_sfx_sim_frame : static_cast<double>(step), 30).whole == 0;
        }
        decomp_water_step_frame(water_between);
    }
    // With the frame clock on (BBHOST_FRAME_CLOCK=1) these take the task step
    // itself, the clock's one dt, guarded only against a zero measurement
    // (Rate's 1/dt), so they and the step agree on every frame: on a loading
    // screen too, where the step is the measured frame and the rate's floor
    // would hold them at 1/N.
    const float floor_s = std::max(f->target_frame_seconds, 1.0f / static_cast<float>(g_game_fps));
    const float dt = frame_clock::on()  ? std::max(step, kShortestFrame)
                     : fixed > 0.0f       ? scaled(fixed)
                                          : scaled(std::min(std::max(f->measured_frame_seconds, floor_s), longest));
    if (!(dt > 0.0f)) return;  // also NaN
    frame_rate_step::g_frame_seconds.store(dt, std::memory_order_relaxed);
    const double fps = 1.0 / static_cast<double>(dt);
    for (const EachFrame& e : g_each) put<float>(e.va, rated_value(e.kind, e.was, fps));
    for (const DtSlot& d : g_dt_slots) {
        for (std::uint8_t k = 0; k < d.lanes; ++k) put<float>(d.va + 4u * k, rated_value(d.kind, get<float>(d.src + 4u * k), fps));
    }
    // The stiffness scale follows the substeps' length, not a long frame's.
    int substeps = 1;
    if (g_cloth_steps_va) {
        substeps = cloth_substeps(dt);
        put<std::int32_t>(g_cloth_steps_va, substeps);
        if (substeps > 1) {
            ++g_cloth_split_frames;
            g_cloth_split_steps += static_cast<std::uint64_t>(substeps);
            // The first few, and then one in 64.
            if (g_cloth_split_frames <= 6 || (g_cloth_split_frames & 63) == 0)
                host_log("frame rate: a frame of %.1f ms among frames of %.1f: the cloth takes %d substeps (%llu such frames so far)",
                         static_cast<double>(dt) * 1e3, static_cast<double>(g_cloth_usual) * 1e3, substeps,
                         static_cast<unsigned long long>(g_cloth_split_frames));
        }
    }
    g_cloth_dt += (dt / static_cast<float>(substeps) - g_cloth_dt) * 0.1f;
    const float cloth = std::min(1.0f, 60.0f * g_cloth_dt);
    if (g_cloth_va) {
        float scalars[4];
        cloth_scalars(cloth, scalars);
        for (int k = 0; k < 4; ++k) put<float>(g_cloth_va + 4 * static_cast<std::uint64_t>(k), scalars[k]);
    }
    // BBHOST_FRAME_RATE_LOG=1 (or the older BBHOST_UNCAPPED_LOG=1): what this
    // wrote, once a second.
    static const bool log_each = [] {
        const char* e = std::getenv("BBHOST_FRAME_RATE_LOG");
        const char* u = std::getenv("BBHOST_UNCAPPED_LOG");
        return (e && e[0] == '1') || (u && u[0] == '1');
    }();
    if (log_each) {
        static auto last = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        if (now - last >= std::chrono::seconds(1)) {
            last = now;
            host_log("frame rate: frame %.2f ms (%.0f fps, %.0f measured over 16), momentum kept %.5f, sprint test x%.1f, "
                     "cloth r %.3f (%s, power %.2f)",
                     static_cast<double>(dt) * 1000.0, fps, static_cast<double>(f->calculated_fps),
                     static_cast<double>(rated_value(Kind::Keep, 0.95f, fps)),
                     static_cast<double>(rated_value(Kind::Rate, 30.0f, fps)),
                     static_cast<double>(g_cloth_va ? cloth : 1.0f), g_cloth_squared ? "squared" : "exact", static_cast<double>(g_cloth_power));
        }
    }
}

// The 1.09 image's executable segment ends at 0x54d96dc (its first PT_LOAD);
// a site past it is in the read-write data segment, and its page goes back
// to read-write - the frame-time slot (0x575a908) is written every frame.
constexpr std::uint32_t kCodeEnd = 0x54d96dc;

std::uint64_t rate_va(std::uint32_t bn) { return g_image->mem.slide + (bn - kPreferredGuestSlide); }

// One write into the image at a BN address, its pages opened and closed again.
void rate_write(std::uint32_t bn, const void* src, std::size_t n) {
    const std::uint64_t at = rate_va(bn), lo = at & ~0xfffull, hi = (at + n + 0xfff) & ~0xfffull;
    guest_protect_rwx(&g_image->mem, lo, hi - lo);
    std::memcpy(reinterpret_cast<void*>(static_cast<std::uintptr_t>(at)), src, n);
    if (bn < kCodeEnd) guest_protect_rx(&g_image->mem, lo, hi - lo);
    else guest_protect_rw(&g_image->mem, lo, hi - lo);
}

// The rel32 of a load whose instruction ends 4 bytes after it, pointed at
// `to` (a BN address), and where one points now.
void point_load(std::uint32_t at, std::uint64_t to) {
    const auto d = static_cast<std::int32_t>(static_cast<std::int64_t>(to) - static_cast<std::int64_t>(at + 4));
    rate_write(at, &d, 4);
}
std::uint64_t load_target(std::uint32_t at) {
    std::int32_t d;
    std::memcpy(&d, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(rate_va(at))), 4);
    return static_cast<std::uint64_t>(static_cast<std::int64_t>(at) + 4 + d);
}

EffectTiming effect_timing(int fps);

// The effect timing at `fps` while the game runs (Effect timing or the Frame
// rate changed): what apply_rate set at the start, set again - the effects'
// whole steps a second, the gate on the frames between, smooth's steps,
// SprjSfx::Update's load (our step slot, or the frame-time slot for frame),
// the wind's three loads (the effects' step with whole 1/30 s steps, else the
// frame-time slot) and the emission clock's sub-steps. On the main thread
// between frames, so each_frame sees the new state whole.
void retime_effects(int fps) {
    if (!g_sfx_bn) {
        host_log("frame rate: the effects' step is not ours to move (see the start's lines); effect timing applies at the next start");
        return;
    }
    const EffectTiming timing = effect_timing(fps);
    const int steps = timing.steps;
    const bool wind_steps = steps == 30;
    std::size_t wind_moved = 0;
    for (const std::uint32_t at : kWindStepDisps) {
        const std::uint64_t to = load_target(at);
        if (wind_steps && to == kFrameTimeSlot) {
            point_load(at, g_sfx_bn);
            ++wind_moved;
        } else if (!wind_steps && to == g_sfx_bn) {
            point_load(at, kFrameTimeSlot);
            ++wind_moved;
        }
    }
    bool smooth = false;
    if (steps == 0) {
        g_sfx_step_va = 0;  // each_frame stops writing it, and the load reads the frame's time
        point_load(kSfxStepLoad + 4, kFrameTimeSlot);
        g_sfx_gate = false;
        decomp_sfx_gate_frame(false);
        decomp_sfx_step_frame(false);
    } else {
        g_sfx_steps_a_second = steps;
        g_sfx_gate = steps < fps;
        if (const char* e = std::getenv("BBHOST_SFX_GATE"); e && (e[0] == '0' || e[0] == '1')) g_sfx_gate = e[0] == '1';
        smooth = timing.smooth && steps == 30;
        if (smooth) g_sfx_gate = true;
        g_sfx_carry = 0.0;
        const std::uint64_t slot = rate_va(static_cast<std::uint32_t>(g_sfx_bn));
        put<float>(slot, steps == 30 ? kThirtieth : steps == 60 ? kSixtieth : 1.0f / static_cast<float>(steps));
        g_sfx_step_va = slot;
        point_load(kSfxStepLoad + 4, g_sfx_bn);
    }
    decomp_sfx_smooth(smooth);
    if (config_effect_emission() != "30") sfx_node::set_emission_clock(steps == 0 ? 0 : steps == 30 ? 2 : 1);
    const std::string how = steps == 0 ? std::string("the effects step by the frame's time") : "whole 1/" + std::to_string(steps) + " s steps";
    host_log("frame rate: effect timing %s at %d while the game runs: %s%s, the frames between %s, the wind %s (%zu loads moved)",
             timing.readable ? timing.value.c_str() : kEffectTimingDefault, fps, how.c_str(), smooth ? ", smooth" : "",
             g_sfx_gate ? "held" : "counted", wind_steps ? "in whole 1/30 s" : "by the frame's time", wind_moved);
}

// A converted rate to another while the game runs: the rated constants and
// the counts apply_rate wrote, at the new rate's values; the cloth's caves
// put in when the game started at 60 and goes above it; the pace, the
// flips' and the effects' timing. On the main thread between frames. The
// code sites are the same at every converted rate, and the every-frame
// values follow the frame's time already.
void retarget(int want) {
    int fps = want;
    if (fps == 0) fps = uncapped_limit::rate_fps(g_uncapped_forced, g_uncapped_forced ? 0.0f : host_display_refresh_hz());
    g_uncapped = want == 0;
    if (fps == g_game_fps) return;
    if (fps != 60 && !g_cloth_applied) {
        if (!g_cloth_ok) {
            host_log("frame rate: %s needs the cloth's code rewrites, which were refused at the start; it applies at the next start",
                     mode_name(want).c_str());
            return;
        }
        with_cloth_sites([&](const auto& sites) {
            for (const Site& site : sites) {
                const std::vector<std::uint8_t> now = hex_bytes(site.now);
                rate_write(site.at, now.data(), now.size());
                ++g_cloth_applied;
            }
        });
        g_cloth_va = rate_va(kClothScalars);
        guest_keep_writable(&g_image->mem, g_cloth_va & ~0xfffull);
    }
    const int was = g_game_fps;
    for (const Constant* c : g_live_constants) {
        const Rated* r = rated(c->at);
        const std::uint32_t now = fps != 60 ? float_bits(rated_value(r->kind, bits_float(c->was), fps)) : c->now;
        rate_write(c->at, &now, 4);
    }
    for (const Counted* c : g_live_counts) {
        std::uint8_t now[8];
        count_bytes(*c, fps, now);
        rate_write(c->at, now, c->n);
    }
    g_game_fps = fps;
    hle_video_set_game_pace(fps);
    retime_effects(fps);
    host_log("frame rate: %d -> %s%s while the game runs (%zu constants and %zu counts at its values%s)", was, mode_name(fps).c_str(),
             g_uncapped ? " (Display-Limited)" : "", g_live_constants.size(), g_live_counts.size(),
             g_cloth_va ? ", the cloth's stiffness scale above 60" : "");
}

void convert_live(int want);

// rdi: the frame-time manager.
GUEST_ABI std::int64_t frame_manager_hook(std::uint64_t, const std::uint64_t* saved) {
    sound_wake_frame();  // the frame's work is done: its sound requests go to a pass now (engine/sound_wake.h)
    np_test_tick();  // the online test hook wants the main thread, once a frame
    params_tick();   // the param repository walk (engine/params.h)
    lua_events_tick();  // named Lua events queued from any thread (engine/lua_events.h)
    event_flags_tick(); // the one-time check of our flag reader against the game's (engine/event_flags.h)
    player_data_tick(); // the loaded character's numbers, once (engine/player_data.h)
    plugins_frame();    // the plugins' on_frame callbacks (include/bbhost_plugin.h, version 2)
    change_appearance_tick();  // the mirror's editor in character creation's frame (engine/change_appearance.h)
    rebirth_tick();     // the altar's rebirth: the host's half of its talk script (engine/rebirth.h)
    world_chr_tick();   // a test warp a plugin queued this frame (BBHOST_TEST_WARP, engine/world_chr.h)
    chr_rate_tick();    // how many characters move every frame (the Distant characters setting, engine/chr_rate.h)
    loading_tick(hle_video_flip_count());  // the loading screens' lengths and the first in-game frame (engine/loading.h)
    auto* f = reinterpret_cast<SprjFlipper*>(static_cast<std::uintptr_t>(saved[5]));
    // A rate or an effect timing chosen in the menus since the last frame; from
    // the game's own 30, the conversion the start would have made.
    if (g_source == Source::Ours) {
        if (const int asked = g_rate_asked.exchange(-1, std::memory_order_acq_rel); asked >= 0) {
            if (g_converted) retarget(asked);
            else convert_live(asked);
        }
        if (g_retime_asked.exchange(false, std::memory_order_acq_rel) && g_converted) retime_effects(g_game_fps);
    }
    const bool converted = g_converted;
    if (g_source == Source::Ours) {
        note_main_frame_work(saved[5]);
        RealClock clock;
        g_fast_target = converted && (g_bench_uncapped || loading_fast_now());
        const float target = pace_target();
        const std::uint64_t wait_t0 = host_clock_monotonic_ns(), wait_ticks = __rdtsc();
        sprj_flipper_update(f, clock, target);
        task_loop_capped(__rdtsc() - wait_ticks);
        // The bottleneck meter (host/perf_meter.h): the limiter's wait and the
        // rate it held the frame to (none on a loading screen; the game's own 30).
        const std::uint64_t waited_t1 = host_clock_monotonic_ns();
        const std::uint64_t waited_ns = waited_t1 - wait_t0;
        const float cap_fps = g_fast_target ? 0.0f : target > 0.0f ? 1.0f / target : !converted ? 30.0f : 0.0f;
        perf_meter_limiter(waited_ns, static_cast<std::uint64_t>(clock.spun_us) * 1000, cap_fps);
        fg_pace_note(waited_t1, waited_ns, g_fast_target ? 0.0f : fg_cap_target());
        steady_pace_note(waited_t1, waited_ns, g_fast_target ? 0.0f : fg_cap_target());
        // The rests take a waiting limiter for room in the frame; the steady pace's wait is not (engine/steady_pace.h),
        // nor - to the draw pool's duty under its rule 1 - is its held rate a cap that holds the frame.
        const bool paced = g_steady.pace.holding();
        const std::uint64_t rest_ns = paced ? 0 : waited_ns;  // the run commit's and the draw pool's
        gxvk_lists::frame_paced(rest_ns, cap_fps, loading_screen_up(), paced);  // the draw pool's duty (host/gxvk_lists.h resting)
        // The recorder's rest at a cap (host/recorder_rest.h) - under a held pace too (engine/steady_pace.h says why).
        static const bool steady_recorder_rest = [] {
            const char* e = std::getenv("BBHOST_STEADY_RECORDER_REST");
            return !(e && e[0] == '0');
        }();
        host_gpu_recorder_paced(steady_recorder_rest ? waited_ns : rest_ns, cap_fps, loading_screen_up());
        g_fast_target = false;
        host_fps_frame_start();  // the FPS counter: the frame starts as the limiter lets it go (host/window.h)
        hle_gnm_tl_main_frame();  // BBHOST_FLIP_TIMELINE=2: when each frame began (hle/gnm.cpp)
        if (converted) each_frame(f);
        if (g_frames.fetch_add(1, std::memory_order_relaxed) == 0) {
            host_log("frame source: SprjFlipper::Update is ours (0x%llx, %s); the guest's no longer runs",
                     static_cast<unsigned long long>(saved[5]), converted ? mode_name(g_game_fps).c_str() : "the game's own mode");
        }
        return 1;  // done: the stub returns to the caller
    }
    host_fps_frame_start();  // the guest's update, and its wait, follow: once a frame all the same
    if (g_source == Source::Compare) {
        // The snapshot is taken after the hook's own writes below (at 60 it
        // puts the guest in mode 2 and clears the one-shots), so both sides
        // see the same inputs; frame_after replays it as the guest returns.
        t_pending.flipper = f;
        t_pending.ret = saved[6];
        const_cast<std::uint64_t*>(saved)[6] = reinterpret_cast<std::uint64_t>(&frame_ret);
    }
    if (g_game_fps != 60) {
        if (g_source == Source::Compare) t_pending.before = *f;
        return 0;
    }
    const std::uint64_t m = saved[5];
    note_main_frame_work(m);
    if (g_frames.fetch_add(1, std::memory_order_relaxed) == 0) {
        host_log("frame rate: the frame-time manager is 0x%llx, mode %u (one-shot %u), interval %g s",
                 static_cast<unsigned long long>(m), get<std::uint32_t>(m + 8), get<std::uint32_t>(m + 0xc), get<float>(m + 0x18));
    }
    put<std::uint32_t>(m + 8, kModeSixty);
    put<std::uint32_t>(m + 0xc, kModeSixty);
    put<std::int32_t>(m + 0x2bc, -1);
    put<std::int32_t>(m + 0x2c0, -1);
    put<std::uint8_t>(m + 0x271, 0);
    put<std::uint8_t>(m + 0x272, 0);
    put<std::uint8_t>(m + 0x2c4, 0);
    if (g_source == Source::Compare) t_pending.before = *f;
    return 0;
}

// The Frame rate option as the game started with it: 30, a rate of
// the list or the Custom limit's (10 to 960), or 0 for Uncapped (frame_rate_install makes that the display's
// refresh rate). BBHOST_GAME_FPS (frame_rate_override) overrides it.
int wanted_fps() {
    if (const char* e = frame_rate_override()) return mode_of(std::atoi(e));
    return mode_of(host_settings().frame_cap);
}

// The effects' timing at `fps` frames a second (core/config.h's
// config_effect_timing): BBHOST_SFX_STEP, else the Effect timing setting once
// the player chose it (F10, the setup window), else [video] effect_steps, else
// kEffectTimingDefault. Its whole steps a second: 30 for smooth and 30 (whole
// 1/30 s, which the wind's loads read too), 60 for auto, the frame rate for
// fps, a number's own (1 to 960; below 30 to test coarse steps), 0 for frame
// (the effects and the wind by the frame's time); the rest leave the wind on
// the frame's time. Smooth also runs the step gate's smooth steps: whole 1/30
// s for what the effects count in updates and the frame's own time for what
// they integrate, in every instance whose classes the step gate has converted
// (decomp/sfx/step_gate.cpp; the rest hold as 30). BBHOST_SFX_SMOOTH=0|1
// overrides those for a harness.
EffectTiming effect_timing(int fps) {
    EffectTiming t = config_effect_timing(fps, host_settings().effect_timing, host_opt_saved("effect_timing"));
    if (const char* e = std::getenv("BBHOST_SFX_SMOOTH"); e && (e[0] == '0' || e[0] == '1')) t.smooth = e[0] == '1';
    return t;
}

// The follow camera's tuning above 30 fps: the game's own (Original) unless
// BBHOST_CAMERA_TUNING=fps++ (or kyo, 0) asks for Kyo's 60 FPS++ retune. The
// menus no longer offer it; a saved camera_tuning is ignored.
bool camera_original() {
    if (const char* e = std::getenv("BBHOST_CAMERA_TUNING"); e && *e) {
        const std::string v(e);
        if (v == "original" || v == "orig" || v == "1") return true;
        if (v == "fps++" || v == "kyo" || v == "0") return false;
        host_log("frame rate: BBHOST_CAMERA_TUNING=%s is neither fps++ nor original; Original runs", e);
    }
    return true;
}

// Whether every site of a group holds the list's old bytes; the first that
// does not is named.
template <std::size_t N>
bool sites_hold(ElfImage* image, const Site (&sites)[N], const char* group) {
    for (const Site& site : sites) {
        const std::vector<std::uint8_t> was = hex_bytes(site.was);
        const std::uint64_t at = image->mem.slide + (site.at - kPreferredGuestSlide);
        if (std::memcmp(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(at)), was.data(), was.size()) != 0) {
            host_log("frame rate: 0x%x does not hold %s's old bytes (%zu bytes); its %zu code rewrites refused", site.at, group,
                     was.size(), N);
            return false;
        }
    }
    return true;
}

// Checks every value and site, picks the mode they allow, then writes. 30
// (nothing written) if a value table does not hold the eboot's values; 60
// without the code rewrites if those do not hold theirs; 60 if another rate's
// do not. Never part of a group.
int apply_rate(ElfImage* image, int want) {
    g_image = image;
    const auto va = [&](std::uint32_t bn) { return image->mem.slide + (bn - kPreferredGuestSlide); };
    // A value a patch manifest the player turned on changed (Kyo's Movement +
    // Roll-Dodge and Aerial Vectors write some of these) is the manifest's: left
    // as it wrote it, and the rest converted around it - one such value used
    // to refuse the whole conversion and leave the game at 30.
    std::vector<std::uint32_t> skip;
    std::map<std::string, int> owners;
    const auto owned = [&](std::uint32_t at, std::size_t n) {
        const char* o = patch_manifest_owner(at, n);
        if (!o) return false;
        skip.push_back(at);
        ++owners[o];
        return true;
    };
    for (const Constant& c : kConstants) {
        if (owned(c.at, 4)) continue;
        if (get<std::uint32_t>(va(c.at)) != c.was) {
            host_log("frame rate: refused, 0x%x holds 0x%08x, not 0x%08x", c.at, get<std::uint32_t>(va(c.at)), c.was);
            return 30;
        }
    }
    for (const Counted& c : kCounts) {
        if (owned(c.at, c.n)) continue;
        std::uint8_t was[8];
        count_was(c, was);
        if (std::memcmp(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va(c.at))), was, c.n) != 0) {
            host_log("frame rate: refused, 0x%x does not hold %u", c.at, c.was);
            return 30;
        }
    }
    for (const Bytes& b : kBytes) {
        if (owned(b.at, b.n)) continue;
        if (std::memcmp(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va(b.at))), b.was, b.n) != 0) {
            host_log("frame rate: refused, 0x%x does not hold the expected %u bytes", b.at, b.n);
            return 30;
        }
    }
    for (const auto& [name, n] : owners) {
        host_log("frame rate: %d of its values are patch %s's, left as it wrote them", n, name.c_str());
    }
    const auto skipped = [&](std::uint32_t at) { return std::find(skip.begin(), skip.end(), at) != skip.end(); };
    // The code rewrites, by group: all of a group or none of it. The
    // frame-time sites read the slot the 60 FPS++ cave keeps, so they go with
    // the 60 FPS++ sites; the cloth's caves are for rates above 60.
    static const bool sites_on = [] {
        const char* e = std::getenv("BBHOST_SIXTY_SITES");
        return !(e && e[0] == '0');
    }();
    if (!sites_on) host_log("frame rate: BBHOST_SIXTY_SITES=0, the 60 FPS++ code rewrites left out");
    const bool sixty_ok = sites_on && sites_hold(image, kSixtySites, "the 60 FPS++ list") &&
                          sites_hold(image, kFrameTimeSites, "the frame-time sites");
    int mode = want;
    // Checked at 60 too: a rate above it chosen while the game runs puts them in (retarget).
    g_cloth_ok = sixty_ok && with_cloth_sites([&](const auto& sites) { return sites_hold(image, sites, "the cloth caves"); }) &&
                 std::memcmp(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va(kClothScalars))), kClothScalarsWas,
                             sizeof(kClothScalarsWas)) == 0;
    if (mode != 60) {
        if (!g_cloth_ok) {
            host_log("frame rate: %s needs the 60 FPS++, frame-time and cloth code rewrites, which were refused; the game "
                     "runs at 60",
                     mode_name(mode).c_str());
            mode = 60;
        }
    }

    const auto write = rate_write;
    // The Camera tuning: Original leaves Kyo's camera sites and constants out.
    const bool original_camera = camera_original();
    const auto write_sites = [&](const auto& sites) {
        std::size_t n = 0;
        for (const Site& site : sites) {
            if (original_camera && kyo_camera_site(site.at)) continue;
            const std::vector<std::uint8_t> now = hex_bytes(site.now);
            write(site.at, now.data(), now.size());
            ++n;
        }
        return n;
    };
    // The code immediates and frame counts at the rate's own values - the
    // sound thread's update time too (one a frame).
    const int fps = mode;
    // With the frame clock on, the values handed back (kHandedOver) keep the
    // game's, each unless its own switch is 0; with the start-time value each
    // would have had beside it, for the log and for a mechanism not in place.
    // A decomp's needs our SprjFlipper::Update, which publishes the clock.
    const auto handed_back = [&](const HandedOver& h) {
        if (!frame_clock::on() && !h.by_default) return false;
        const char* e = std::getenv(h.env);
        if (e && e[0] == '0') return false;
        return h.how != Handover::Decomp || g_source == Source::Ours;
    };
    std::vector<std::pair<const HandedOver*, std::uint32_t>> kept;
    // A rated constant's rule gives the table's own value at 60.
    std::size_t rated_fixed = 0, camera_kept = 0;
    for (const Constant& c : kConstants) {
        if (skipped(c.at)) continue;
        if (original_camera && kyo_camera_constant(c.at)) {
            ++camera_kept;
            continue;
        }
        std::uint32_t now = c.now;
        const Rated* r = rated(c.at);
        if (r && mode != 60) now = float_bits(rated_value(r->kind, bits_float(c.was), fps));
        if (const HandedOver* h = handed_over(c.at); h && handed_back(*h)) {
            kept.push_back({h, now});
            continue;
        }
        if (r && mode != 60 && !r->each_frame) ++rated_fixed;
        write(c.at, &now, 4);
        if (r) g_live_constants.push_back(&c);
    }
    // The counts handed back (kCountsHandedOver) keep the game's the same way.
    const auto count_handed_back = [&](const CountHandedOver& h) {
        if (!frame_clock::on() && !h.by_default) return false;
        const char* e = std::getenv(h.env);
        if (e && e[0] == '0') return false;
        return h.how != Handover::Decomp || g_source == Source::Ours;
    };
    std::vector<std::pair<const CountHandedOver*, const Counted*>> kept_counts;
    for (const Counted& c : kCounts) {
        if (skipped(c.at)) continue;
        if (const CountHandedOver* h = count_handed_over(c.at); h && count_handed_back(*h)) {
            kept_counts.push_back({h, &c});
            continue;
        }
        std::uint8_t now[8];
        count_bytes(c, fps, now);
        write(c.at, now, c.n);
        g_live_counts.push_back(&c);
    }
    for (const Bytes& b : kBytes) {
        if (!skipped(b.at)) write(b.at, b.now, b.n);
    }
    // The constants whose loads the frame clock redirected (kClockLoads).
    std::vector<std::uint32_t> redirected;
    // After the constants: two frame-time sites rewrite instructions whose
    // immediates kConstants converts (0x1bf9b74, 0x222bcd7, for a run
    // without the code rewrites).
    if (sixty_ok) {
        g_sites_applied = write_sites(kSixtySites);
        g_frame_time_applied = write_sites(kFrameTimeSites);
        // The task step and the play time's count, ours: written by our
        // SprjFlipper::Update every frame, in 16 bytes of the image's tail
        // (with the guest's, BBHOST_FRAME_SOURCE=0 or 2 at 60, the cave and
        // the game's add stay).
        const std::uint64_t block = image->tail_va + image->tail_used + kPreferredGuestSlide;  // as a BN address
        const std::uint64_t step_bn = block, sfx_bn = block + 4, play_bn = block + 8, wind_bn = block + 12, cloth_bn = block + 16;
        const std::int64_t step_disp = static_cast<std::int64_t>(step_bn) - static_cast<std::int64_t>(kStepLoad + 8);
        const std::int64_t sfx_disp = static_cast<std::int64_t>(sfx_bn) - static_cast<std::int64_t>(kSfxStepLoad + 8);
        const std::int64_t play_disp = static_cast<std::int64_t>(play_bn) - static_cast<std::int64_t>(kPlayTimeAdd + 6);
        const auto holds = [&](std::uint32_t at, const char* hex) {
            const std::vector<std::uint8_t> was = hex_bytes(hex);
            return std::memcmp(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va(at))), was.data(), was.size()) == 0;
        };
        const auto rel32 = [](std::int64_t d) { return d >= INT32_MIN && d <= INT32_MAX; };
        if (g_source != Source::Ours) {
            host_log("frame rate: the guest's SprjFlipper::Update runs; the task step and the play time stay the game's");
        } else if (image->tail_used + 20 > image->tail_size || !rel32(step_disp) || !rel32(sfx_disp) || !rel32(play_disp)) {
            host_log("frame rate: no room in the image's tail; the task step and the play time stay the game's");
        } else {
            image->tail_used += 20;
            const auto le = [](std::int64_t d, std::uint8_t* out) {
                const auto u = static_cast<std::uint32_t>(static_cast<std::int32_t>(d));
                for (int k = 0; k < 4; ++k) out[k] = static_cast<std::uint8_t>(u >> (8 * k));
            };
            // The cloth's substep count, ours (g_cloth_steps_va's comment).
            {
                static const bool substeps_on = [] {
                    const char* e = std::getenv("BBHOST_CLOTH_SUBSTEPS");
                    return !(e && e[0] == '0');
                }();
                const std::int64_t cloth_disp = static_cast<std::int64_t>(cloth_bn) - static_cast<std::int64_t>(kClothSubsteps + 6);
                if (!substeps_on) {
                    host_log("frame rate: BBHOST_CLOTH_SUBSTEPS=0: the cloth takes one substep a frame, a long frame's too");
                } else if (!holds(kClothSubsteps, kClothSubstepsWas) || !rel32(cloth_disp)) {
                    host_log("frame rate: 0x%x does not hold the 60 FPS++ list's one substep; the cloth keeps it", kClothSubsteps);
                } else {
                    g_cloth_steps_va = va(static_cast<std::uint32_t>(cloth_bn));
                    put<std::int32_t>(g_cloth_steps_va, 1);
                    std::uint8_t now[11] = {0x8b, 0x1d, 0, 0, 0, 0,           // mov ebx, [count]
                                            0x0f, 0x1f, 0x44, 0x00, 0x00};   // nop5
                    le(cloth_disp, now + 2);
                    write(kClothSubsteps, now, sizeof(now));
                    host_log("frame rate: the cloth's substeps are ours - one a frame, and on a frame %.1f times the usual or longer as "
                             "many as bring each back to the usual frame, %d at most (0x%x; BBHOST_CLOTH_SUBSTEPS=0: always one)",
                             static_cast<double>(kClothLongFrame), kClothSubstepsMost, kClothSubsteps);
                }
            }
            if (holds(kStepLoad, kStepLoadWas)) {
                g_step_va = va(static_cast<std::uint32_t>(step_bn));
                put<float>(g_step_va, 1.0f / static_cast<float>(fps));
                std::uint8_t now[21] = {0xf3, 0x0f, 0x10, 0x05, 0, 0, 0, 0,               // movss xmm0, [step]
                                        0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00,  // nop8
                                        0x0f, 0x1f, 0x44, 0x00, 0x00};                   // nop5
                le(step_disp, now + 4);
                write(kStepLoad, now, sizeof(now));
                g_scale_by_step.store(true, std::memory_order_relaxed);
                if (frame_rate_dev_speed_on())
                    host_log("frame rate: BBHOST_DEV_SPEED - game speed %.2fx (Ctrl+[ slower, Ctrl+] faster, - and = 5%, Ctrl+Backslash 1x)",
                             static_cast<double>(g_time_scale.load(std::memory_order_relaxed)));
            } else {
                host_log("frame rate: 0x%x does not hold the 60 FPS++ cave's step; the cave keeps computing it", kStepLoad);
            }
            if (holds(kPlayTimeAdd, kPlayTimeAddWas)) {
                g_play_ms_va = va(static_cast<std::uint32_t>(play_bn));
                put<std::int32_t>(g_play_ms_va, static_cast<std::int32_t>(1000 / fps));
                std::uint8_t now[13] = {0x8b, 0x0d, 0, 0, 0, 0,                    // mov ecx, [count]
                                        0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00};  // nop7
                le(play_disp, now + 2);
                write(kPlayTimeAdd, now, sizeof(now));
            } else {
                host_log("frame rate: 0x%x does not hold the play time's add; the game's stays", kPlayTimeAdd);
            }
            // The wind at 30's pace (engine/wind_pace.h): its step half the
            // task step, its force weighed by the game's 1/60 as at 30.
            // BBHOST_WIND_PACE=0 leaves both at the frame-time sites' (the
            // frame's step and 1/30: twice 30's pace and bend).
            static const bool wind_pace_on = [] {
                const char* e = std::getenv("BBHOST_WIND_PACE");
                return !(e && e[0] == '0');
            }();
            constexpr std::uint32_t kWindStepAt = 0x2713d8d, kWindForceAt = 0x27149ea, kWindStepConstant = 0x4d29e70;
            std::int32_t step_to = 0, force_to = 0;
            if (!wind_pace_on) {
                host_log("frame rate: BBHOST_WIND_PACE=0: the wind steps by the frame's time with the force weighed by 1/30 - twice "
                         "30's pace and bend above 30");
            } else if (!holds(kWindStepAt, "c5fa1025736b0403") || !holds(kWindForceAt, "c57a103572196102") ||
                       !wind_pace::rel32_to(kWindStepAt, 8, wind_bn, &step_to) ||
                       !wind_pace::rel32_to(kWindForceAt, 8, kWindStepConstant, &force_to)) {
                host_log("frame rate: sub_2713870's step and force loads are not the frame-time sites'; the wind keeps them");
            } else {
                g_wind_va = va(static_cast<std::uint32_t>(wind_bn));
                put<float>(g_wind_va, wind_pace::step_for(1.0f / static_cast<float>(fps)));
                std::uint8_t disp[4];
                le(step_to, disp);
                write(kWindStepAt + 4, disp, sizeof(disp));
                le(force_to, disp);
                write(kWindForceAt + 4, disp, sizeof(disp));
                host_log("frame rate: the wind steps half the task step a frame, its force weighed by 1/60 - 30's pace and bend "
                         "(sub_2713870's loads at 0x%x and 0x%x; BBHOST_WIND_PACE=0 for the frame's step)",
                         kWindStepAt, kWindForceAt);
            }
            // SprjSfx::Update's load as the 60 FPS++ sites leave it: ours to
            // point at our step or back, now and while the game runs.
            if (holds(kSfxStepLoad, kSfxStepLoadSixty)) g_sfx_bn = sfx_bn;
            // The effects' timing, and what decided it (effect_timing).
            const EffectTiming timing = effect_timing(fps);
            const int steps = timing.steps;
            const char* runs = timing.readable ? timing.value.c_str() : kEffectTimingDefault;
            if (timing.readable) {
                host_log("frame rate: effect timing %s, from %s (smooth, 30, auto, fps, 1 to 960 or frame; %s by default)",
                         timing.value.c_str(), timing.from, kEffectTimingDefault);
            } else {
                host_log("frame rate: %s = %s is none of smooth, 30, auto, fps, 1 to 960 and frame; effect timing %s, the default, runs",
                         timing.from, timing.value.c_str(), kEffectTimingDefault);
            }
            if (steps == 0) {
                host_log("frame rate: effect timing frame: the effects and the wind step by the frame's time");
            } else if (holds(kSfxStepLoad, kSfxStepLoadSixty)) {
                g_sfx_steps_a_second = steps;
                if (const char* e = std::getenv("BBHOST_SFX_SIM_FPS"); e && *e) {
                    const int n = std::atoi(e);
                    if (n >= 30 && n <= 1000) {
                        g_sfx_sim_frame = 1.0 / n;
                        host_log("frame rate: BBHOST_SFX_SIM_FPS=%d: the effects' steps fall as at %d frames a second, counted in frames "
                                 "whatever the frame's time (a test mode)",
                                 n, n);
                    } else {
                        host_log("frame rate: BBHOST_SFX_SIM_FPS=%s is not 30 to 1000; the frames' own time counts", e);
                    }
                }
                // Frames between whole steps (fewer steps a second than frames) hold what the effects count: left to count
                // there, Ebrietas's attacks left effects that never ended (1/30 s steps at 60, 1/60 s at 120).
                g_sfx_gate = steps < fps;
                if (const char* e = std::getenv("BBHOST_SFX_GATE"); e && (e[0] == '0' || e[0] == '1')) g_sfx_gate = e[0] == '1';
                // The smooth steps hold what they cannot convert as 30 does: the gate stays on with them.
                const bool smooth = timing.smooth;
                if (smooth && steps != 30) host_log("frame rate: the smooth effect steps need whole 1/30 s steps; effect steps %d runs as asked", steps);
                if (smooth && steps == 30) {
                    g_sfx_gate = true;
                    decomp_sfx_smooth(true);
                    host_log("frame rate: effect timing smooth: what the effects count in updates steps in whole 1/30 s, what they integrate "
                             "by the frame's own time, in the instances whose classes are converted (decomp/sfx/step_gate.cpp; the rest as "
                             "30; BBHOST_SFX_SMOOTH=0 to run them all as 30)");
                }
                host_log("frame rate: the frames between whole effect steps %s (BBHOST_SFX_GATE=%d to %s)",
                         g_sfx_gate ? "run the effects' update without counting - their nodes' state, emission and definitions, "
                                      "their controllers, the lights' flicker phase wait for the next whole step (decomp/sfx/step_gate.cpp)"
                                    : "run the effects' whole update with a step of 0, as before",
                         g_sfx_gate ? 0 : 1, g_sfx_gate ? "let them count" : "hold the counts");
                g_sfx_step_va = va(static_cast<std::uint32_t>(sfx_bn));
                put<float>(g_sfx_step_va, steps == 30 ? kThirtieth : steps == 60 ? kSixtieth : 1.0f / static_cast<float>(steps));
                std::uint8_t disp[4];
                le(sfx_disp, disp);
                write(kSfxStepLoad + 4, disp, sizeof(disp));
                host_log("frame rate: the effects step in whole 1/%d s, the rest carried (SprjSfx::Update's load at 0x%x; effect timing "
                         "%s)",
                         steps, kSfxStepLoad, runs);
                if (steps == 30) {
                    // The wind's three loads, at the frame-time slot by the 60
                    // FPS++ sites, to the effects' step: each checked first.
                    std::size_t moved = 0;
                    for (const std::uint32_t at : kWindStepDisps) {
                        std::int32_t d;
                        std::memcpy(&d, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va(at))), 4);
                        if (static_cast<std::int64_t>(at) + 4 + d != static_cast<std::int64_t>(kFrameTimeSlot)) continue;
                        const std::int64_t to = static_cast<std::int64_t>(sfx_bn) - static_cast<std::int64_t>(at + 4);
                        if (!rel32(to)) continue;
                        std::uint8_t now[4];
                        le(to, now);
                        write(at, now, sizeof(now));
                        ++moved;
                    }
                    if (moved == sizeof(kWindStepDisps) / sizeof(kWindStepDisps[0])) {
                        host_log("frame rate: the wind on grass and trees steps in whole 1/30 s with the effects (sub_2713870's %zu loads)",
                                 moved);
                    } else {
                        host_log("frame rate: %zu of sub_2713870's %zu wind loads read the frame-time slot and now the effects' step; "
                                 "the rest are not the 60 FPS++ sites' loads and stay",
                                 moved, sizeof(kWindStepDisps) / sizeof(kWindStepDisps[0]));
                    }
                } else {
                    host_log("frame rate: the wind on grass and trees steps by the frame's time (effect steps %d)", steps);
                }
            } else {
                host_log("frame rate: 0x%x is not the 60 FPS++ sites' load of the frame-time slot; the effects and the wind step by "
                         "the frame's time",
                         kSfxStepLoad);
            }
        }
        // The redirected loads (kDtLoads): every instruction checked, then
        // the slots placed and the displacements pointed at them.
        bool dt_ok = sizeof(kDtLoads) > 0;
        for (const DtLoad& d : kDtLoads) {
            const std::vector<std::uint8_t> was = hex_bytes(d.bytes);
            const auto* p = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(va(d.insn)));
            std::int32_t disp;
            std::memcpy(&disp, p + d.disp, 4);
            if (was.size() != d.len || std::memcmp(p, was.data(), was.size()) != 0 ||
                static_cast<std::int64_t>(d.insn) + d.len + disp != static_cast<std::int64_t>(d.constant)) {
                host_log("frame rate: 0x%x is not the load of 0x%x the redirected loads expect; the %zu are left out", d.insn,
                         d.constant, sizeof(kDtLoads) / sizeof(kDtLoads[0]));
                dt_ok = false;
                break;
            }
        }
        if (dt_ok) {
            std::vector<std::pair<std::uint64_t, std::uint64_t>> keys;  // (constant | kind | lanes, slot BN address)
            const auto key_of = [](const DtLoad& d) {
                return static_cast<std::uint64_t>(d.constant) << 16 | static_cast<std::uint64_t>(d.kind) << 8 | d.lanes;
            };
            // A constant a patch manifest rewrote keeps its loads: they read
            // the patch's value as it wrote it (Kyo's Aerial Vectors 1/960
            // writes the momentum's 0.95 as its 960 fps value), not that
            // value taken for the 30 fps one and followed by the frame time.
            const auto dt_owned = [](const DtLoad& d) { return patch_manifest_owner(d.constant, 4u * d.lanes) != nullptr; };
            for (const DtLoad& d : kDtLoads) {
                if (dt_owned(d)) continue;
                if (std::none_of(keys.begin(), keys.end(), [&](const auto& k) { return k.first == key_of(d); })) keys.push_back({key_of(d), 0});
            }
            const std::uint64_t start = (image->tail_used + 15) & ~std::uint64_t(15);
            if (start + 16 * keys.size() > image->tail_size) {
                host_log("frame rate: no room in the image's tail for %zu redirected loads' slots; left out", keys.size());
            } else {
                image->tail_used = start + 16 * keys.size();
                for (std::size_t i = 0; i < keys.size(); ++i) {
                    keys[i].second = image->tail_va + start + 16 * i + kPreferredGuestSlide;  // as a BN address
                    DtSlot slot{};
                    slot.va = va(static_cast<std::uint32_t>(keys[i].second));
                    const auto constant = static_cast<std::uint32_t>(keys[i].first >> 16);
                    slot.kind = static_cast<Kind>((keys[i].first >> 8) & 0xff);
                    slot.lanes = static_cast<std::uint8_t>(keys[i].first & 0xff);
                    slot.src = va(constant);
                    for (std::uint8_t k = 0; k < slot.lanes; ++k)
                        put<float>(slot.va + 4u * k, rated_value(slot.kind, get<float>(slot.src + 4u * k), fps));
                    g_dt_slots.push_back(slot);
                }
                for (const DtLoad& d : kDtLoads) {
                    if (dt_owned(d)) continue;
                    const auto it = std::find_if(keys.begin(), keys.end(), [&](const auto& k) { return k.first == key_of(d); });
                    const std::int64_t nd = static_cast<std::int64_t>(it->second) - (static_cast<std::int64_t>(d.insn) + d.len);
                    if (nd < INT32_MIN || nd > INT32_MAX) continue;  // the tail is within reach of all of the code
                    const auto d32 = static_cast<std::int32_t>(nd);
                    write(d.insn + d.disp, &d32, 4);
                    ++g_dt_loads_applied;
                }
            }
        }
        // The frame clock's own loads (kClockLoads), for the values handed back
        // to a slot: each checked as kDtLoads' are, its slot placed beside
        // theirs and rewritten with them every frame.
        for (const DtLoad& d : kClockLoads) {
            if (std::none_of(kept.begin(), kept.end(), [&](const auto& k) { return k.first->at == d.constant; })) continue;
            const std::vector<std::uint8_t> was = hex_bytes(d.bytes);
            const auto* p = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(va(d.insn)));
            std::int32_t disp;
            std::memcpy(&disp, p + d.disp, 4);
            if (was.size() != d.len || std::memcmp(p, was.data(), was.size()) != 0 ||
                static_cast<std::int64_t>(d.insn) + d.len + disp != static_cast<std::int64_t>(d.constant)) {
                host_log("frame rate: 0x%x is not the load of 0x%x the frame clock expects; left as it is", d.insn, d.constant);
                continue;
            }
            const std::uint64_t start = (image->tail_used + 15) & ~std::uint64_t(15);
            const std::uint64_t slot_bn = image->tail_va + start + kPreferredGuestSlide;  // as a BN address
            const std::int64_t nd = static_cast<std::int64_t>(slot_bn) - (static_cast<std::int64_t>(d.insn) + d.len);
            if (start + 16 > image->tail_size || nd < INT32_MIN || nd > INT32_MAX) {
                host_log("frame rate: no room in the image's tail for the frame clock's load of 0x%x; left as it is", d.constant);
                continue;
            }
            image->tail_used = start + 16;
            DtSlot slot{};
            slot.va = va(static_cast<std::uint32_t>(slot_bn));
            slot.src = va(d.constant);
            slot.kind = d.kind;
            slot.lanes = d.lanes;
            for (std::uint8_t k = 0; k < slot.lanes; ++k)
                put<float>(slot.va + 4u * k, rated_value(slot.kind, get<float>(slot.src + 4u * k), fps));
            g_dt_slots.push_back(slot);
            const auto d32 = static_cast<std::int32_t>(nd);
            write(d.insn + d.disp, &d32, 4);
            ++g_dt_loads_applied;
            redirected.push_back(d.constant);
        }
    }
    // The values handed back (kHandedOver), and what keeps each. A decomp's
    // takes its start-time value after all if the decomp is not placed
    // (frame_rate_install_late, once the decomp list is).
    for (const auto& [h, now] : kept) {
        const char* how = "right at every rate";
        if (h->how == Handover::Decomp) {
            Late late{h->at, 4, {}, h->decomp, static_cast<double>(bits_float(now))};
            std::memcpy(late.now, &now, 4);
            g_late.push_back(late);
            how = "converted every frame by its decomp";
        } else if (h->how == Handover::Load) {
            how = "read every frame through a slot of the frame clock's";
            if (std::find(redirected.begin(), redirected.end(), h->at) == redirected.end()) {
                write(h->at, &now, 4);
                host_log("frame rate: 0x%x's load is not redirected; it takes the rate's value at start (%g), as with the frame clock "
                         "off",
                         h->at, static_cast<double>(bits_float(now)));
                continue;
            }
        }
        host_log("frame rate: 0x%x keeps the game's value (%g), %s (%s=0: the rate's, %g)", h->at,
                 static_cast<double>(bits_float(get<std::uint32_t>(va(h->at)))), how, h->env, static_cast<double>(bits_float(now)));
    }
    // The counts handed back (kCountsHandedOver), the same way. The sound
    // thread's wake is placed here; where it cannot be, the rate's count is
    // written after all.
    for (const auto& [h, c] : kept_counts) {
        std::uint8_t now[8] = {};
        count_bytes(*c, fps, now);
        const double was = c->was, then = c->kind == Count::Frames ? static_cast<double>(c->was) * fps / 30
                                                                   : static_cast<double>(c->was) * 30 / fps;
        const char* how = "right at every rate";
        if (h->how == Handover::Decomp) {
            Late late{h->at, c->n, {}, h->decomp, std::floor(then)};
            std::memcpy(late.now, now, c->n);
            g_late.push_back(late);
            how = "counted in game time by its decomp";
        } else if (h->how == Handover::Wake) {
            how = "its thread woken once a frame, at most this long apart";
            if (!sound_wake_install(image)) {
                write(h->at, now, c->n);
                host_log("frame rate: the sound thread's wake could not be placed; 0x%x takes the rate's count at start (%.0f), as "
                         "with the frame clock off",
                         h->at, std::floor(then));
                continue;
            }
        }
        host_log("frame rate: 0x%x keeps the game's count (%.0f), %s (%s=0: the rate's, %.0f)", h->at, was, how, h->env,
                 std::floor(then));
    }
    // The camera's weights hold Kyo's 60 fps values (kConstants' defaults,
    // and his stores with the sites) or, with Original, the game's 30 fps
    // ones: the decomp camera converts them from a frame of that rate to each
    // frame's length (decomp/camera/follow_camera.cpp), from the frame time
    // each_frame keeps, which needs no site.
    frame_rate_step::g_camera_tuned_fps.store(original_camera ? 30 : 60, std::memory_order_relaxed);
    if (original_camera) {
        host_log("frame rate: the follow camera's tuning is Original: the game's own values, converted from its 30 fps "
                 "frames to each frame's length (Kyo's %zu camera sites and the constructor's %zu defaults left as the "
                 "game has them)",
                 sizeof(kKyoCameraSites) / sizeof(kKyoCameraSites[0]), camera_kept);
    } else {
        host_log("frame rate: the follow camera's tuning is FPS++: Kyo's 60 fps retune from his 60 FPS++ list, converted "
                 "from 60 fps frames to each frame's length (Camera tuning: Original for the game's own)");
    }
    if (mode != 60) {
        g_cloth_applied = with_cloth_sites([&](const auto& sites) { return write_sites(sites); });
        g_cloth_va = va(kClothScalars);
        const float scale = std::min(1.0f, 60.0f / static_cast<float>(fps));
        float scalars[4];
        cloth_scalars(scale, scalars);
        write(kClothScalars, scalars, sizeof(scalars));
        g_cloth_dt = 1.0f / static_cast<float>(fps);
    }
    // The every-frame values: their pages stay writable for good (they are
    // .rodata in the executable segment, RWX in case a page also holds code),
    // whatever another writer does to them later - live resolution writes
    // the plate sizes beside the sprint test's value and puts that page back
    // to read-only (core/memory.h).
    std::vector<std::uint64_t> pages;
    for (const Rated& r : kRated) {
        if (!r.each_frame || skipped(r.at)) continue;
        const Constant* c = std::find_if(std::begin(kConstants), std::end(kConstants), [&](const Constant& k) { return k.at == r.at; });
        g_each.push_back({va(r.at), bits_float(c->was), r.kind});
        pages.push_back(va(r.at) & ~0xfffull);
    }
    if (g_cloth_va) pages.push_back(g_cloth_va & ~0xfffull);
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    for (const std::uint64_t p : pages) {
        if (p < va(kCodeEnd)) guest_keep_writable(&image->mem, p);  // .data pages are writable already
    }
    host_log("frame rate: %zu values%s follow the frame time every frame (%zu pages of .rodata kept writable), and %zu loads "
             "read %zu slots of ours that do; %zu other constants follow the rate (code immediates and counts at %d's values), "
             "the rest at their 60 values",
             g_each.size(), g_cloth_va ? " and the cloth's stiffness scale" : "", pages.size(), g_dt_loads_applied, g_dt_slots.size(),
             rated_fixed, fps);
    return mode;
}

// What follows a conversion at the start or while the game runs: the pace,
// the flips, the clock's publishing and the effects' emission at `got`.
void converted_start(int got) {
    g_game_fps = got;
    g_converted = true;
    hle_video_set_game_pace(got);  // above 60: flips complete at once (hle/video.cpp)
    // The replay ghosts and the local player's character sync count game time by
    // default, the frame clock on or off (kHandedOver and kCountsHandedOver's
    // by_default rows, decomp/chr/): they read the clock's 30 fps frames, which
    // our frame-time manager then publishes every frame although nothing else
    // of the clock is on. Each has its own switch.
    {
        const auto off = [](const char* k) {
            const char* e = std::getenv(k);
            return e && e[0] == '0';
        };
        const bool replay = !off("BBHOST_REPLAY_STEP"), sync = !off("BBHOST_CHR_SYNC_STEP"), ragdoll = !off("BBHOST_RAGDOLL_STEP"),
                   yebis = !off("BBHOST_YEBIS_STEP");
        frame_clock::set_publishing(g_source == Source::Ours && (replay || sync || ragdoll || yebis));
        if (frame_clock::publishing() && !frame_clock::on())
            host_log("frame rate: %s%s%s%s%s count game time, not the rate's frames (BBHOST_REPLAY_STEP=0, BBHOST_CHR_SYNC_STEP=0, "
                     "BBHOST_RAGDOLL_STEP=0, BBHOST_YEBIS_STEP=0): the frame clock's step is published for them, nothing else of "
                     "the clock is on (engine/frame_clock.h)",
                     replay ? "the replay ghosts, " : "", sync ? "the character sync, " : "", ragdoll ? "the ragdolls' drive, " : "",
                     yebis ? "YEBIS's elapsed time" : "", replay || sync || ragdoll || yebis ? "" : "nothing");
        if (frame_clock::on() || frame_clock::publishing()) safe_place_install(g_image);
    }
    // Above 30 the effects' whole steps set the clock's sub-steps: two in a whole 1/30 s step, one in any other (a
    // whole 1/60 s step's one event an update is 60 a second already; a shorter step's events wait for their
    // interval); effect timing frame stays the game's.
    if (sfx_node::emission_clock() > 0) {
        const int steps = effect_timing(got).steps;
        if (steps != 30) sfx_node::set_emission_clock(1);
        if (steps == 0) {
            sfx_node::set_emission_clock(0);
            host_log("frame rate: effect timing frame: the effects' emission stays the game's, one event an update");
        }
    }
}

// From the game's own 30 to a converted rate while the game runs (a game
// started at 30 used to need the next start for any other): the conversion
// the start makes for one, on the main thread between frames, as retarget's
// rewrites are, then what the start puts in after it - the values the decomps
// not in place take, the Bloodletter's self-hit. Taken back to 30 later it
// stays converted (retarget), a 30 like the Custom limit's 10 to 29.
void convert_live(int want) {
    int fps = want;
    if (fps == 0) fps = uncapped_limit::rate_fps(g_uncapped_forced, g_uncapped_forced ? 0.0f : host_display_refresh_hz());
    if (fps == 30) return;  // the game's own already
    g_uncapped = want == 0;
    const int got = apply_rate(g_image, fps);
    if (got == 30) {
        host_log("frame rate: the game's steps could not be converted; it stays at its own 30");
        return;
    }
    converted_start(got);
    frame_rate_install_late(g_image);
    frame_rate_atk_params_loaded();
    host_log("frame rate: 30 -> %s%s while the game runs, converted from the game's own mode (%zu constants and %zu counts at its "
             "values, %zu 60 FPS++, %zu frame-time and %zu cloth code sites)",
             mode_name(got).c_str(), g_uncapped ? " (Display-Limited)" : "", g_live_constants.size(), g_live_counts.size(),
             g_sites_applied, g_frame_time_applied, g_cloth_applied);
}

}  // namespace

// As the guest's update returns (compare mode): ours on the snapshot, the
// fields compared, then on to the caller.
extern "C" GUEST_ABI std::uint64_t frame_after() {
    Pending& p = t_pending;
    SprjFlipper replay = p.before;
    ReplayClock clock(static_cast<std::int64_t>(p.flipper->current_frame_microseconds));
    const std::uint64_t slide = g_slide;
    g_slide = 0;  // the window request is not replayed (it would be written twice)
    sprj_flipper_update(&replay, clock, g_game_fps == 60 ? kSixtieth : 0.0f);  // compare runs at 30 and 60 only
    g_slide = slide;
    replay.request_window_60_hz = p.flipper->request_window_60_hz;
    compare_fields(replay, *p.flipper);
    const std::uint64_t n = g_compared.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n % 1800 == 0 || n == 60) {
        host_log("frame source: compare %llu frames, %llu field mismatches", static_cast<unsigned long long>(n),
                 static_cast<unsigned long long>(g_mismatched.load()));
    }
    return p.ret;
}
extern "C" void* g_frame_after_thunk = nullptr;
#if defined(_WIN32)
#define FR_TYPE_(n)
#else
#define FR_TYPE_(n) ".type " #n ", @function\n"
#endif
asm(".text\n.globl frame_ret\n" FR_TYPE_(frame_ret) "frame_ret:\n"
    "push %rax\n push %rdx\n call *g_frame_after_thunk(%rip)\n"
    "mov %rax, %r11\n pop %rdx\n pop %rax\n jmp *%r11\n");

const char* frame_rate_override() {
    const char* e = std::getenv("BBHOST_GAME_FPS");
    return e && *e ? e : nullptr;
}

int frame_rate_game_fps() { return g_game_fps; }

// From the game's own 30 any rate converts (a refused cloth runs 60, as at the
// start); from a converted rate, 30 included, any rate the cloth allows.
bool frame_rate_live(int fps) {
    if (g_source != Source::Ours || !g_image) return false;
    return !g_converted || fps == 60 || g_cloth_applied || g_cloth_ok;
}

bool frame_rate_converted() { return g_converted; }

bool frame_rate_request(int fps) {
    if (!frame_rate_live(fps)) return false;
    g_rate_asked.store(fps, std::memory_order_release);
    return true;
}

void frame_rate_retime() {
    if (g_converted && g_source == Source::Ours) g_retime_asked.store(true, std::memory_order_release);
}

float frame_rate_limit_fps() { return static_cast<float>(g_game_fps); }

void frame_rate_install(ElfImage* image) {
    const std::uint64_t at = image->mem.slide + (kFrameManager - kPreferredGuestSlide);
    g_slide = image->mem.slide;
    loading_bind(image->mem.slide);
    loading_install(image);
    // BBHOST_FRAME_SOURCE: 1 (default) SprjFlipper::Update is ours; 0 the
    // guest's runs with the mode hook; 2 compare, the guest's runs and ours
    // replays each frame beside it.
    if (const char* e = std::getenv("BBHOST_FRAME_SOURCE"); e && e[0]) {
        g_source = e[0] == '0' ? Source::Guest : e[0] == '2' ? Source::Compare : Source::Ours;
    }
    // The frame clock (engine/frame_clock.h), read here, before the decomps are
    // added (they ask it): BBHOST_FRAME_CLOCK=1 or 0, else the Native frame
    // clock setting (F10, the setup window; bbhost.toml's [video] frame_clock
    // its default), off by default (config_frame_clock). Off, nothing here
    // changes; the line says what turned it on, or the switch that kept it off.
    {
        const char* from = "";
        const bool setting = host_settings().frame_clock;
        if (config_frame_clock(setting, host_opt_saved("frame_clock"), &from)) {
            frame_clock::set_on(true);
            host_log("frame rate: the frame clock is on (%s): every frame's step, published before the frame runs, converts "
                     "what follows the frame at any frame length (engine/frame_clock.h)",
                     from);
        } else if (setting) {
            host_log("frame rate: the frame clock is off (%s, over the Native frame clock setting's On)", from);
        }
    }
    // BBHOST_SOUND_CENSUS=1 (a test switch): the sound thread's passes counted
    // against the frames at any rate, its sleep left as it is unless the frame
    // clock's wake takes it over below (engine/sound_wake.h).
    if (const char* e = std::getenv("BBHOST_SOUND_CENSUS"); e && e[0] == '1') sound_wake_census_install(image);
    // The cloth's wind seeds, held by the thirtieth of a second above 30 (engine/cloth_wind.h): placed at every
    // rate, since a rate chosen while the game runs converts it then.
    cloth_wind_install(image);
    int want = wanted_fps();
    // Uncapped: the display's refresh rate, read now (the window opens later, on
    // the primary display: core/portable.h) and run as that fixed rate - its
    // target, steps, immediates and counts - as if the option had offered it
    // (engine/uncapped_limit.h). A display changed while the game runs applies
    // on the next run, as every rate does.
    if (want == 0) {
        const float hz = g_uncapped_forced ? 0.0f : host_display_refresh_hz();
        want = uncapped_limit::rate_fps(g_uncapped_forced, hz);
        g_uncapped = true;
        if (g_uncapped_forced) {
            host_log("frame rate: Display-Limited runs at %d (BBHOST_UNCAPPED_FPS)", want);
        } else if (hz > 0.0f) {
            host_log("frame rate: Display-Limited runs at %d, the display's refresh rate (%.2f Hz)", want, static_cast<double>(hz));
        } else {
            host_log("frame rate: Display-Limited runs at %d: no display says its refresh rate (headless)", want);
        }
    }
    // The effects' emission clock ([video] effect_emission, BBHOST_SFX_EMISSION;
    // decomp/sfx/node_emit.cpp): an effect's emission events - the CPU particles
    // and children its nodes make - at 60 a second at every frame rate, 30
    // included, the rest of what the effects count as at 30. 8,421 of the game's
    // 15,330 CPU emitter records ask for an event every 1/60 s, and one update
    // makes at most one: 30 a second at 30. "30" keeps the game's one an update.
    {
        const std::string v = config_effect_emission();
        const bool on = v != "30";
        if (on && v != "60") host_log("frame rate: effect_emission = %s is neither 60 nor 30; 60 runs", v.c_str());
        sfx_node::set_emission_clock(on ? 2 : 0);
        host_log("frame rate: the effects' emission %s (%s = %s)",
                 on ? "on a 1/60 s clock: their particles and children made as at 60 updates a second at every frame rate, the "
                      "rest of what they count as at 30 (decomp/sfx/node_emit.cpp)"
                    : "the game's own: one event an update, 30 a second at 30 and on whole 1/30 s steps",
                 std::getenv("BBHOST_SFX_EMISSION") && *std::getenv("BBHOST_SFX_EMISSION") ? "BBHOST_SFX_EMISSION" : "[video] effect_emission",
                 on ? "60" : "30");
    }
    // The rates but 30 and 60 set a target the game's own modes do not have:
    // ours runs them (compare and the guest's run at 30 and 60).
    if (want != 30 && want != 60 && g_source != Source::Ours) {
        host_log("frame source: BBHOST_FRAME_SOURCE runs the guest's update at 30 and 60 only; ours runs %s", mode_name(want).c_str());
        g_source = Source::Ours;
    }
    if (g_source == Source::Compare) g_frame_after_thunk = hle_wrap_fn(reinterpret_cast<void*>(&frame_after));
    if (want == 30) {
        host_log("frame rate: the game's own 30; the follow camera is the game's own (the Camera tuning, %s, applies above "
                 "30)",
                 camera_original() ? "Original" : "FPS++");
        // Ours runs the game's own mode at 30 (or the guest's does with
        // BBHOST_FRAME_SOURCE=0, when only the online test tick needs the hook).
        {  // ours runs the game's own mode at 30 (the param walk and the online tick ride on the same hook)
            if (!engine_prologue_hook(image, at, kFrameManagerPrologue, sizeof(kFrameManagerPrologue),
                                      reinterpret_cast<void*>(&frame_manager_hook))) {
                host_log("frame source: refused, 0x%llx is not the frame-time manager's prologue; the guest's runs",
                         static_cast<unsigned long long>(kFrameManager));
                g_source = Source::Guest;
            }
        }
        g_image = image;  // a rate chosen while the game runs converts it then (convert_live)
        hle_video_set_game_pace(30);
        return;
    }
    if (!engine_prologue_hook(image, at, kFrameManagerPrologue, sizeof(kFrameManagerPrologue),
                              reinterpret_cast<void*>(&frame_manager_hook))) {
        host_log("frame rate: refused, 0x%llx is not the frame-time manager's prologue; the game stays at 30",
                 static_cast<unsigned long long>(kFrameManager));
        hle_video_set_game_pace(30);
        return;
    }
    const int got = apply_rate(image, want);
    if (got == 30) {
        host_log("frame rate: the game's steps could not be converted; staying at 30");
        hle_video_set_game_pace(30);
        return;  // the hook keeps mode 2 only while g_game_fps says 60
    }
    converted_start(got);
    frame_tick_install(image);
    const std::size_t kCountsN = sizeof(kCounts) / sizeof(kCounts[0]), kBytesN = sizeof(kBytes) / sizeof(kBytes[0]);
    const std::size_t constants = sizeof(kConstants) / sizeof(kConstants[0]);
    char target[96];
    std::snprintf(target, sizeof(target), "a 1/%d s target", got);
    host_log("frame rate: %s%s (the frame-time manager's mode 2, %s; %zu constants and %zu other values converted, %zu 60 FPS++, "
             "%zu frame-time and %zu cloth code sites%s%s)",
             mode_name(got).c_str(), g_uncapped ? " (Display-Limited)" : "", target, constants, kCountsN + kBytesN, g_sites_applied,
             g_frame_time_applied, g_cloth_applied, g_step_va ? ", the task step ours" : "", g_play_ms_va ? ", the play time's add" : "");
    if (got != want)
        host_log("frame rate: %s was asked for; %s runs (the reason is above)", mode_name(want).c_str(), mode_name(got).c_str());
}

void frame_rate_install_late(ElfImage* image) {
    constexpr std::uint32_t kCodeEnd = 0x54d96dc;  // the 1.09 image's executable segment's end (apply_rate)
    for (const Late& l : g_late) {
        if (decomp_placed(l.decomp) != 0) continue;  // ours (or its compare stand-in) converts it every frame
        const std::uint64_t at = image->mem.slide + (l.at - kPreferredGuestSlide), lo = at & ~0xfffull,
                            hi = (at + l.n + 0xfff) & ~0xfffull;
        guest_protect_rwx(&image->mem, lo, hi - lo);
        std::memcpy(reinterpret_cast<void*>(static_cast<std::uintptr_t>(at)), l.now, l.n);
        if (l.at < kCodeEnd) guest_protect_rx(&image->mem, lo, hi - lo);
        else guest_protect_rw(&image->mem, lo, hi - lo);
        host_log("frame rate: %s is not in place; 0x%x takes the rate's value at start (%g), as with the frame clock off",
                 l.decomp, l.at, l.shown);
    }
    g_late.clear();
}

void frame_rate_atk_params_loaded() {
    if (!g_converted) return;
    std::size_t bytes = 0;
    auto* row = static_cast<std::uint8_t*>(params_row("AtkParam_Pc", kBloodletterSelfHit, &bytes));
    const ParamDefinition* def = params_definition("AtkParam_Pc");
    const ParamField* field = def ? def->field("hit0_Radius") : nullptr;
    const std::uint32_t at = field ? field->offset : 0;  // the first field of ATK_PARAM_ST
    if (!row || (bytes && bytes < at + 4)) {
        host_log("frame rate: AtkParam_Pc has no row %u; the Bloodletter's self-hit stays the game's", kBloodletterSelfHit);
        return;
    }
    std::uint32_t radius;
    std::memcpy(&radius, row + at, sizeof(radius));
    if (radius == kSelfHitRadiusNow) return;
    if (radius != kSelfHitRadiusWas) {
        host_log("frame rate: AtkParam_Pc row %u's hit0_Radius is %g, not the game's 0.4; left as it is", kBloodletterSelfHit,
                 static_cast<double>(bits_float(radius)));
        return;
    }
    std::memcpy(row + at, &kSelfHitRadiusNow, sizeof(kSelfHitRadiusNow));
    host_log("frame rate: AtkParam_Pc row %u's hit0_Radius 0.4 -> 0.6 m (the Bloodletter's L2 self-hit, its frenzy aura "
             "above 30)",
             kBloodletterSelfHit);
}

bool frame_rate_dev_speed_on() { return g_dev_speed_start > 0.0f; }

float frame_rate_dev_speed_nudge(int dir) {
    const float now = g_time_scale.load(std::memory_order_relaxed);
    const float next = std::clamp(std::round(now * 20.0f + static_cast<float>(dir)) / 20.0f, 0.1f, 4.0f);
    frame_rate_set_time_scale(next);
    return next;
}

float frame_rate_dev_speed_step(int dir) {
    static constexpr float kSteps[] = {0.1f, 0.25f, 0.5f, 0.75f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f};
    const float now = g_time_scale.load(std::memory_order_relaxed);
    float next = 1.0f;
    if (dir < 0) {
        next = kSteps[0];
        for (float v : kSteps) {
            if (v < now - 0.001f) next = v;
        }
    } else if (dir > 0) {
        next = kSteps[std::size(kSteps) - 1];
        for (auto it = std::rbegin(kSteps); it != std::rend(kSteps); ++it) {
            if (*it > now + 0.001f) next = *it;
        }
    }
    frame_rate_set_time_scale(next);
    return next;
}

void frame_rate_set_time_scale(float scale) {
    if (!(scale >= 0.1f)) scale = 0.1f;  // also NaN
    if (scale > 4.0f) scale = 4.0f;
    g_time_scale.store(scale, std::memory_order_relaxed);
    // An eased change sets it every frame: logged in steps of a tenth.
    static float logged = 1.0f;
    if (std::fabs(scale - logged) >= 0.1f || (scale == 1.0f && logged != 1.0f)) {
        logged = scale;
        host_log("frame rate: time scale %.2f", static_cast<double>(scale));
    }
}

std::string frame_rate_limiter_window() {
    LimiterTuning& t = g_limiter;
    const std::uint64_t waits = t.waits.exchange(0, std::memory_order_relaxed);
    const std::uint64_t sleeps = t.sleeps.exchange(0, std::memory_order_relaxed);
    const std::uint64_t spin = t.spin_us.exchange(0, std::memory_order_relaxed);
    const std::uint64_t late = t.sleep_late_us.exchange(0, std::memory_order_relaxed);
    if (!waits && !sleeps) return "limiter idle";
    char buf[220];
    std::snprintf(buf, sizeof(buf), "limiter margin %lld us (%s), sleeps %llu late avg %.0f us p99 %lld us, spin %.2f ms a frame over %llu",
                  static_cast<long long>(t.shown_margin_us.load(std::memory_order_relaxed)),
                  t.fixed_us >= 0 ? "BBHOST_LIMITER_MARGIN_US" : "learnt", static_cast<unsigned long long>(sleeps),
                  sleeps ? static_cast<double>(late) / static_cast<double>(sleeps) : 0.0,
                  static_cast<long long>(t.shown_late_p99_us.load(std::memory_order_relaxed)),
                  waits ? static_cast<double>(spin) / 1000.0 / static_cast<double>(waits) : 0.0,
                  static_cast<unsigned long long>(waits));
    std::string out = buf;
    if (g_limiter_grid) {
        std::snprintf(buf, sizeof(buf), "; on the grid %llu, grid restarted %llu",
                      static_cast<unsigned long long>(g_limiter_on_grid.exchange(0, std::memory_order_relaxed)),
                      static_cast<unsigned long long>(g_limiter_regrid.exchange(0, std::memory_order_relaxed)));
        out += buf;
    } else {
        out += "; no grid (BBHOST_LIMITER_GRID=0)";
    }
    return out;
}

std::int64_t frame_rate_present_interval_us() { return g_present_interval_us.load(std::memory_order_relaxed); }

void frame_rate_pipeline_lag(std::uint64_t ns) {
    g_lag_sum_ns.fetch_add(ns, std::memory_order_relaxed);
    g_lag_n.fetch_add(1, std::memory_order_relaxed);
}

void frame_rate_held_back(std::uint64_t ns) { g_held_back_ns.fetch_add(ns, std::memory_order_relaxed); }
