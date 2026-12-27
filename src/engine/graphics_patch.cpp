#include "guest_abi.h"
#include "engine/graphics_patch.h"
#include "engine/look_math.h"

#include "core/elf.h"
#include "core/legacy_cpu.h"
#include "core/legacy_cpu_code.h"
#include "decomp/insn.h"
#include "core/memory.h"
#include "core/portable.h"
#include "core/thunk.h"
#include "engine/addr.h"
#include "engine/camera.h"
#include "engine/entry_jump.h"
#include "host/nativeplus.h"
#include "engine/fmod_probe.h"
#include "engine/facegen_jobs.h"
#include "engine/fmod_ring.h"
#include "engine/gx_resources.h"
#include "engine/sf_text_layout.h"
#include "engine/frame_rate.h"
#include "engine/hud_layout.h"
#include "engine/font_handle_set.h"
#include "engine/live_resolution.h"
#include "engine/renderer_switches.h"
#include "engine/unread_maps.h"
#include "engine/scene_copy.h"
#include "engine/loading.h"
#include "engine/menu_memory.h"
#include "engine/sf_heap_probe.h"
#include "engine/shadow_cadence.h"
#include "hle/modules.h"
#include "host/options.h"
#include "host/plugins.h"
#include "host/post_tiles.h"
#include "host/scene_look.h"
#include "host/settings.h"
#include "host/upscaler.h"
#include "host/window.h"
#include "log.h"

#include <algorithm>
#include <chrono>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#endif

namespace {

// Binary Ninja addresses, which are the shadPS4 patch list's **unchanged**:
// that list gives ELF VAs, and this database is loaded at the preferred
// 0x400000 base, so the two already agree. Adding 0x400000 "to convert" landed
// 4 MiB away, in the middle of unrelated code, and the byte check caught it -
// which is the whole reason every site here checks.
//
// Measured against a warmed stock run at the same flip, floor 0.00%:
//
//   SSAO off        27.84% of pixels, mean 16.5 -> 18.3   recesses lighten
//   AA off           1.16%, worst 224                     edge pixels only
//   depth of field   0.00%                                nothing, in a corridor
//   motion blur off 99.77%, mean 16.5 -> 245.7            the frame blows out
//
// ---- Live ------------------------------------------------------------------
//
// The community patch list turns these off as the game is loaded: SSAO and AA
// as bytes of the renderer constructor's `mov dword [rbx+0x2968], 0x01010101`,
// depth of field and chromatic aberration as code. That only ever takes effect
// on the next run. Every one of them is also a value the game reads again each
// frame, so here they follow their settings live:
//
//   - SSAO and AA are two of the renderer's bools (+0x2968, +0x296a), read by
//     the scene renderer every frame. Their resources do not depend on them:
//     the resource setup (sub_26c39f0) creates SSAO's under capability bit 0x8
//     of the renderer's +0x48 and AA's under 0x10, and only clears a bool when
//     its capability is missing. So a hook on the render-view entry
//     (sub_269e990, the renderer in r9) writes each bool as setting && that
//     bit, for every renderer - there are several (two in the graphics
//     manager, a child of each, and menu views) - before it draws.
//   - Chromatic aberration is an amount the area's lens parameters give each
//     frame: sub_128a710 fills a block on the stack from two parameter sets,
//     and the same function then copies it field by field into the global
//     post-process block at 0x59406e0 - the amount by
//     `mov eax, [rbp-0xa70]; mov [rbx+0xac], eax` at 0x269faa8, the copy the
//     community patch replaces with a store of 0. Here those 12 bytes become
//     a jump to a stub that does the same copy with the amount ANDed with a
//     mask the host owns: all ones for on, 0 for off. The code is written
//     once, at load; turning it on or off is one store to the mask.
//   - Motion blur, depth of field and the light shafts are YEBIS's own
//     switches, cleared in the block each view (kBlurOn, kDofEnable and
//     kLightShaftOn below).
//   - Skin lighting, screen space reflections and the dynamic lights'
//     shadows are switches of the renderer's again
//     (engine/renderer_switches.h), and so is the water interaction, which
//     is held off.
//   - Bloom and vignette are two of the area's draw parameters, changed in the
//     block the game hands YEBIS each frame - "Draw parameters" below.
constexpr std::uint64_t kRenderView = 0x269e990;
// push rbp; mov rbp, rsp; push r15..r12; push rbx; sub rsp, 0xea8
const std::uint8_t kRenderViewPrologue[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                            0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0xa8, 0x0e, 0x00, 0x00};
constexpr std::size_t kCapabilities = 0x48, kSsaoFlag = 0x2968, kAaFlag = 0x296a;
constexpr std::uint64_t kSsaoCapability = 0x8, kAaCapability = 0x10;
constexpr std::uint64_t kCaCopy = 0x269faa8;
// mov eax, [rbp-0xa70] ; mov [rbx+0xac], eax
const std::uint8_t kCaCopyBytes[] = {0x8b, 0x85, 0x90, 0xf5, 0xff, 0xff, 0x89, 0x83, 0xac, 0x00, 0x00, 0x00};

std::atomic<std::uint32_t>* g_ca_mask = nullptr;  // in the stub's page
std::atomic<bool> g_ssao{true}, g_aa{true};
// Motion blur's flag (+0x2969) - what draws the velocity map, which an
// upscaler's or frame generation's motion reads (host/upscale_pass.cpp) - on
// for a renderer that can blur unless the map is left out (blur_update,
// engine/unread_maps.h); and the camera blur's switch (+0x2a10), which HD
// motion blur turns on (engine/patch_manifest.cpp). Both as the start's
// manifests made them until a setting changes.
std::atomic<bool> g_velocity{true}, g_camera_blur{false};
constexpr std::size_t kVelocityFlag = 0x2969, kCameraBlur = 0x2a10;
// The resource setup makes the velocity map under either bit (`test ax, 0x420`
// at 0x26c3d8f); the scene's main renderer has 0x400 alone.
constexpr std::uint64_t kBlurCapability = 0x420;
// Skin lighting, screen space reflections, the dynamic lights' shadows and the
// water interaction (engine/renderer_switches.h).
renderer_switches::Switches g_switches;
// Bumped when the SSAO, AA or HD motion blur settings change: each renderer
// is given the values once a generation (render_view_hook). 0: never
// changed - the game's.
std::atomic<std::uint32_t> g_flags_gen{0};
// The same for the velocity map's flag alone (blur_update): a plugin's look
// turns motion blur on and off as it likes, and the debug menu's switches over
// the other flags stay as they are.
std::atomic<std::uint32_t> g_velocity_gen{0};
// An upscaler that runs - TAA, FSR or DLSS - takes the AA's place: FXAA over
// its picture, after the tone map, only softened it again. Whether one runs
// changes with no setting changing - DLSS and FSR are known once the device is
// up, and a failed evaluate stops them - so each view looks (render_view_hook)
// and a change bumps g_aa_gen, which gives every renderer its AA flag again.
// BBHOST_UPSCALE_GAME_AA=1 keeps the AA under FSR and DLSS, as before (TAA
// alone took it), to compare.
bool upscaler_takes_aa() {
    static const bool game_aa = [] {
        const char* e = std::getenv("BBHOST_UPSCALE_GAME_AA");
        return e && e[0] == '1';
    }();
    const int m = upscaler_method();
    return game_aa ? m == kUpscaleTaa : m != 0;
}
std::atomic<std::uint32_t> g_aa_gen{0};
std::atomic<bool> g_upscaler_took{false};  // what the last view saw (render_view_hook)
// The renderers given them, and the generations each was given (render_view_hook,
// the render thread alone).
struct GivenRenderer {
    std::uint8_t* renderer;
    std::uint32_t gen, aa_gen, velocity_gen;
};
GivenRenderer g_given[16] = {};
unsigned g_given_next = 0;
// Scene contexts constructed since the last view (graphics_scene_context_made):
// the constructor turns SSAO and AA on again, so one made where an earlier
// one stood - a menu's context made on demand, freed and made again at the
// same address - is given the settings again at its next view.
std::mutex g_made_mu;
std::vector<std::uint64_t> g_made;  // under g_made_mu
std::atomic<bool> g_made_any{false};

// ---- Draw parameters ---------------------------------------------------------
//
// Post-processing comes from the area's GPARAM (param/drawparam, read and
// written by tools/gparam.py): the graphics manager keeps one bank per group -
// Tone Map at +0x5978, Bloom at +0x5980, and so on - and each view, the render
// entry (sub_269e990) looks up two entries per bank by the ids the renderer
// holds and blends them field by field (sub_128a710 for the tone map,
// sub_126d790 for bloom) into a block on its stack. From there the values go
// to the global post-process block at 0x59406e0: the tone map's copied by the
// same function, bloom's by sub_25d5050. And then sub_25d4860 records the
// YEBIS pass, which starts by copying all 0x370 bytes of that block into the
// command it records.
//
// So its entry is the one place where every value is this view's and none has
// been used yet, and a change made there is made again the next view from the
// area's own numbers - nothing to keep, nothing to restore, and the area's
// value is what a setting at its default leaves alone. When the YEBIS object's
// +0x2710 byte is set, the game skips all of those copies (the same flag
// guards the tone map's, bloom's and light shafts'), so the block holds what an
// earlier view left - already changed - and is left as it is.
//
//   +0xc8  saturation         tone map, entry +0x20 ("Yebis-ColorS")
//   +0xd0  vignette power     tone map, entry +0x70 ("Yebis-Vignette Power")
//   +0xdc  glare luminance    bloom, entry +0x10 ("Yebis-GlareLuminance")
//
// The tone map's entry is its GPARAM group in order, four bytes a parameter
// from +0x8, and the block takes it from its +0x10 ("Yebis-FilmicContrast",
// +0xa8) through +0x28 ("Yebis-Contrust", +0x248). Neither of those two makes
// a contrast setting: Contrust is 1.0 in every area and so steep that 0.8
// washes the clinic out to grey (mean 15 -> 83) and 1.2 crushes it to black;
// FilmicContrast mostly moves the overall brightness, which the game's own
// Brightness already does.
//
// Nor does motion blur's strength - and +0x1ec, once taken here for
// "Yebis-MotionBlurScale", is not it: it is an int, the blur's sample count
// (4 in Central Yharnam), the first integer the apply hands the blur's
// parameters (ppfx_sub_fb38f0). Scaled there as a float, to half and to
// double, the game never faded in from its loading screen (twice at half,
// three times at double; the glare that eases in as the world starts stayed
// at its first value), while 0, 1x and 1.4x loaded normally. Motion blur
// keeps its on/off setting.
constexpr std::uint64_t kYebisRecord = 0x25d4860;
// push rbp; mov rbp, rsp; push r15..r12; push rbx; sub rsp, 0x28; mov r13, r9
const std::uint8_t kYebisRecordPrologue[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                             0x41, 0x54, 0x53, 0x48, 0x83, 0xec, 0x28, 0x4d, 0x89, 0xcd};
constexpr std::uint64_t kPostBlock = 0x59406e0;
constexpr std::size_t kSaturation = 0xc8, kVignettePower = 0xd0, kGlareLuminance = 0xdc;
constexpr std::size_t kYebisHeld = 0x2710;  // on the YEBIS object: the block was not refreshed
// Depth of field's switch: the block's +0x1ac, the area's "Yebis-DepthOfField:
// Enable", which the game copies in every view (0x25d541e). The flip pass
// (0x25d5f80) hands it to YEBIS's own enable at 0x25d7a98 (ppfx_sub_fb2960:
// the effect's +0x940) and skips the depth of field's parameters on 0 (the
// je at 0x25d7bbc). With the enable 0, YEBIS's effective switch (+0xc4b, set
// in sub_fdb120 from +0x940) stays 0 and the effect chain never calls its
// depth of field (sub_fe6c60, from 0xfec146/0xfec519 only while +0xc4b is
// set): no circle of confusion, downsample, aperture-filter levels or
// composite - the single-level one (d3ca03f3+111fce32) the world's faint far
// blur uses at 1080p, the multi-level ones (+6e2d87e3, +8fcc561d, +b9167b53:
// a smaller picture, the cutscenes, a strong blur). A 1 the next view copies
// in turns it back on, with its parameters fed again from that view.
constexpr std::size_t kDofEnable = 0x1ac;
// Motion blur's switch: the block's +0x1dc, the area's
// "Yebis-MotionBlur-Enable", copied in every view (0x26a0222). The flip pass
// hands it to YEBIS's SetMotionBlurEnable (0x25d7d42, its one caller) for a
// view with a velocity map. With it 0 the effect chain draws none of the
// blur: not the pass that packs its velocity (d3c8bb21), not its two passes,
// nor the scene's depth into its alpha for them (bf368417) - unless light
// shafts are on, which read that depth too: YEBIS keeps one flag for all who
// do (worked out at 0xfe08d5, read at 0xfec16c). That is so whichever build
// of the blur the area's sample count picks ("Yebis-NumBaseSamples", made odd,
// since every area interleaves its samples: 3 the 2-sample one, e0305cef; 4
// and 5, in half the areas and most cutscenes, the 4-sample one, 29e06868; 6
// and 7 the 6-sample one, 157a299c, which no area or cutscene with the blur on
// has - a plugin's look can ask for it). HD motion blur keeps the area's
// build. Until 2026-12-22 the setting's Off patched the first and the last of
// the three to pass every pixel through, and the 4-sample one blurred on.
constexpr std::size_t kBlurOn = 0x1dc;
// The light shafts' switch: the block's +0x130, the area's "Yebis-LightShaft
// Enable", which the flip pass hands to YEBIS for its one light (0x25d75c6,
// ppfx_set_light_shaft_source_enable). The Research Hall with the Astral
// Clocktower and some of the cutscenes have it on.
constexpr std::size_t kLightShaftOn = 0x130;
std::uint8_t* g_post_block = nullptr;
std::atomic<float> g_bloom{1.0f}, g_saturation{1.0f};
std::atomic<bool> g_vignette{true}, g_dof{true}, g_light_shafts{true};

// A plugin's look (plugin API 29's post_look, graphics_look_set): the fields
// it writes in the block, each a 4-byte cell, as YEBIS's apply (sub_25d5f80)
// hands them to the post effect's setters (decomp/yebis/ppfx_setters.cpp):
//
//   +0x50  auto exposure on; +0x54 its middle grey (0..1: what the eye
//          adaptation brings the scene's luminance to;
//          SetAutoExposureMiddleGray)
//   +0x98  the exposure while auto exposure is off (with it on, the apply
//          writes the adapted one there itself); +0x9c gamma (both
//          SetTonemapParameters)
//   +0xc8  saturation, +0xcc value ("Yebis-ColorS", "-ColorV"), +0x248
//          contrast ("-Contrust"): colour-matrix multiplies, skipped at 1
//   +0xd0  the vignette's power (ppfx_sub_fb3670, with +0xd4)
//   +0xac  chromatic aberration on (1.0 where an area's lens has it -
//          Central Yharnam's has not; SetChromaticAberrationEnable),
//          +0xb4/+0xb8 its lateral and +0xbc/+0xc0 its uniform dispersion
//   +0x1ac depth of field on (the cmp before the je at 0x25d7bbc), +0x188
//          its auto focus (0: the focus distance below), +0x1b0 the focus
//          distance, +0x1b4 the aperture (an f-number), +0x1d0 and +0x1d4 the
//          blur's levels in front of and behind the focus
//   +0x1dc motion blur on (SetMotionBlurEnable), +0x1e4 and +0x1e8 its two
//          times, +0x1ec its sample count (an int, "NumBaseSamples"), +0x204
//          its samples interleaved (a byte, "SampleInterleaved"), +0x350 what
//          the apply multiplies +0x1e8 by into the camera blur's amount
//
// The sample count has a ceiling the post effect does not check. YEBIS builds
// each motion blur technique for 1 to 8 samples only (sub_10183a0 loads
// tech_MotionBlur*_S1..S8, eight 0x58-byte rows of a table, and the
// techniques' tables lie back to back) and asserts fewer than 9 where the
// count is set (SetRecursiveBlurBaseSamples, 0x1020770); its passes index the
// tables by the count (0x1033e6e, 0x1034916) - past 8, rows of the next
// technique's table, or past the last one - so a larger count draws with
// shaders that are not the blur's: the picture stopped from 10 samples on, and
// a float written there as a test once kept the game from fading in. 1 and
// below are taken as YEBIS's own 4 or 5. Interleaved sampling makes the count
// odd and its absence even (0x1034916, GetEffectiveRecursiveBlurBaseSamples at
// 0x1031370), so 8 interleaved is 9: a look's count is kept to 2..8, and to 7
// where the area interleaves.
//
// The areas' depth of field is not the lens above but the game's own table:
// each view the apply (the loop at 0x25d9760) fills 2048 floats at the YEBIS
// object's +0xd0, entry i the blur at device depth i/2047 (the last two at
// depth 1), which CustomDofLutCopy.cpo copies to the texture the CoC pass
// reads depth through. An entry is the lens's circle of confusion at that
// depth (sub_fb2dc0 0 -> 3: the focus and aperture above), negative in front
// of the focus - unless +0x2d4 (the custom near ramp on) puts a ramp over
// +0x2dc..+0x2e0 m there, strength +0x2e4, or +0x2d8 (the custom far ramp on)
// one past +0x2ec..+0x2f0 m, strength +0x2f4; then a negative entry times
// +0x2e8, a positive one times +0x2f8, and 0 past +0x2fc m. Every main area
// has both ramps on (its GPARAM's CustomDof), so the lens's numbers never
// reach the table there. With Central Yharnam's own levels (+0x1d0 0 in
// front, +0x1d4 1 behind) YEBIS composites by clamp(k * CoC + b) (111fce32),
// which never blends a negative circle; with a look's 7 and 7 it takes its
// multi-level path (6e2d87e3), whose near levels blur what is in front.
constexpr std::size_t kDofCustomNear = 0x2d4, kDofCustomFar = 0x2d8, kDofNearScale = 0x2e8, kDofFarScale = 0x2f8,
                      kDofCut = 0x2fc;
// The ramps themselves (the debug menu's DofNearDepthStart, DofNearDepthEnd,
// DofNear CocSize; DofFarDepthStart, DofFarDepthEnd, DofFar CocSize), and the
// table's own switch, "CustomDof-Enable" (+0x2d0: the apply hands it to
// sub_fb3600, and with it 0 YEBIS works the lens's circle out itself).
constexpr std::size_t kDofCustom = 0x2d0, kDofNearStart = 0x2dc, kDofNearEnd = 0x2e0, kDofNearSize = 0x2e4, kDofFarStart = 0x2ec,
                      kDofFarEnd = 0x2f0, kDofFarSize = 0x2f4;
// BBHOST_DOF_COC_SCALE=k: a range's circles of confusion times k, to see
// what a strength looks like at another size.
const float g_dof_coc_scale = [] {
    const char* e = std::getenv("BBHOST_DOF_COC_SCALE");
    const float k = e && *e ? std::strtof(e, nullptr) : 1.0f;
    return k > 0.0f && k < 1000.0f ? k : 1.0f;
}();
// A range's lens (apply_look says why): focused at 1 m, f/0.01.
constexpr float kDofRangeFocus = 1.0f, kDofRangeAperture = 0.01f;
constexpr std::size_t kDofTable = 0xd0;  // on the YEBIS object: 2048 floats
constexpr std::size_t kAutoExposure = 0x50, kMiddleGrey = 0x54, kExposure = 0x98, kGamma = 0x9c, kValue = 0xcc,
                      kContrast = 0x248;
constexpr std::size_t kAberration = 0xac, kAberrationDispersion = 0xb4;
// kDofOn is the setting's switch (kDofEnable): the look writes it after the
// setting's Off has cleared it, so the look's depth of field wins either way.
constexpr std::size_t kDofAuto = 0x188, kDofOn = kDofEnable, kDofFocus = 0x1b0, kDofAperture = 0x1b4, kDofNear = 0x1d0,
                      kDofFar = 0x1d4;
constexpr std::size_t kBlurTime = 0x1e4, kBlurLength = 0x1e8, kBlurSamples = 0x1ec, kBlurInterleaved = 0x204, kBlurScale = 0x350;
std::mutex g_look_mu;
GraphicsLook g_look;                       // under g_look_mu
std::atomic<std::uint32_t> g_look_set{0};  // its groups: one load a view while there is none
std::atomic<bool> g_look_logged{true};     // the area's own values logged since the look changed

// Ambient occlusion strength. The SSAO bank (+0x5968) is blended the same way
// (sub_1285500, into a 0x6c-byte block) and copied into the SSAO object the
// renderer keeps at +0x10d0 - to its +0x14c, unless its +0x148 byte holds it -
// right before sub_12669d0 draws the pass with it. Every area uses the second
// version of the pass (UseNewVersion 1), whose output is the visibility times
// "Ver2 AO Scale" (+0x44, 1.0 everywhere) plus "Ver2 AO Offset" (+0x48, 0):
// scale 0 left the clinic black (mean 15.4 -> 3.1) and 2 brightened it. So
// strength k makes the output 1 - k(1 - out) - the scale times k, the offset
// times k plus 1 - k: 0 is no occlusion, 1 the area's, 2 twice as dark.
constexpr std::uint64_t kSsaoDraw = 0x12669d0;
// push rbp; mov rbp, rsp; push r15..r12; push rbx; sub rsp, 0x2a8
const std::uint8_t kSsaoDrawPrologue[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                          0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0xa8, 0x02, 0x00, 0x00};
constexpr std::size_t kSsaoHeld = 0x148, kSsaoBlock = 0x14c;  // on the SSAO object
constexpr std::size_t kSsaoScale = 0x44, kSsaoOffset = 0x48;  // in its block
std::atomic<float> g_ao_strength{1.0f};

// Fog - the haze over distant streets outdoors (Fog 0 in Central Yharnam:
// 41% of the frame, mean 36.7 -> 29.4, the far buildings crisp; the clinic's
// interiors have none, only particles read it there). Not a bank on the
// graphics manager and not one block: the fog manager
// at its +0x5888 (sub_26d7c90 registers its parameters) keeps a table of
// 0x60-byte blocks at +0x250 - 681 of them, count at +0x258 - one per fog the
// area defines, already in the form the shaders read. Each drawable carries
// fog ids that become an index into it (sub_264d020 passes the index in its
// per-draw constants), and a few kinds of object copy their block out
// directly (sub_26dab00: the id map at +0x248, then table + index * 0x60).
// Read against the clinic's GPARAM (Dist 15/80, heightFogDensity 14/6,
// DistOffset 20/15, HeightOffset 20/45, fogContrast 0.46), a block is
//
//   [0] opacity  1/Dist   ?        1/heightFogDensity
//   [1] colour r g b               contrast
//   [2] opacity  DistOffset 1/Dist  1/heightFogDensity
//   [3] height opacity  HeightOffset  ?   -39.1
//   [4] height colour r g b        contrast
//   [5] an int (1)
//
// and sub_26da690, which builds it, says what the opacities are: the fog
// colour's alpha times the area's fogAlpha for [0] and [2], the height
// colour's for [3]. So the Fog setting scales those three.
//
// It has to be done at the right moment. sub_26da690 runs as a command the
// render entry queues (sub_261c270), rebuilds every block from the area's fog
// entries each time, and ends with a tail call - `jmp sub_122e6b0` at
// 0x26daadf, with the table in rdx - that copies the table to the GPU.
// Written any earlier, the rebuild undoes it (tried: the table changed and
// the frame did not). So that jump goes through a stub that scales the fresh
// table and carries on into the copy: nothing to keep, nothing to restore.
// sub_122e6b0 is shared with two other managers' uploads, which is why the
// jump rather than its entry.
constexpr std::uint64_t kGraphicsManager = 0x5940dd8;
constexpr std::size_t kFogManager = 0x5888, kFogMap = 0x248, kFogTable = 0x250, kFogCount = 0x258;
constexpr std::size_t kFogBlock = 0x60;
constexpr int kFogOpacity[] = {0, 8, 12};  // floats within a block
constexpr std::uint64_t kFogUploadJump = 0x26daadf, kTableUpload = 0x122e6b0;
std::atomic<float> g_fog{1.0f};
// BBHOST_FOG_TEST=1=10,10=10: multiply those floats of every block too, at
// the upload, to see which ones the frame answers to; `0+0.8` adds instead,
// for a place whose fog has no opacity to scale.
struct FogTest {
    int index[8];
    float mul[8];
    bool add[8];
    int n = 0;
};
const FogTest g_fog_test = [] {
    FogTest t;
    const char* e = std::getenv("BBHOST_FOG_TEST");
    while (e && *e && t.n < 8) {
        char* end = nullptr;
        const long i = std::strtol(e, &end, 0);
        if (!end || (*end != '=' && *end != '+') || i < 0 || i >= static_cast<long>(kFogBlock / 4)) break;
        t.index[t.n] = static_cast<int>(i);
        t.add[t.n] = *end == '+';
        t.mul[t.n] = std::strtof(end + 1, &end);
        ++t.n;
        e = end && *end == ',' ? end + 1 : nullptr;
    }
    return t;
}();

// Shadow distance. The ShadowParam bank (+0x59d0) goes the same way into a
// block the renderer keeps at +0x80 - sub_266c600 blends it there - and
// sub_269cb70, which draws the directional light's cascades, hands that block
// straight to sub_12ac210 to set the shadow object up. That is the only reader
// of the splits: the lighting pass takes them from the shadow object, so
// everything that uses them sees the same ones. It reads
//
//   +0x34  near             +0x40  cascade 0->1   (kept: close shadows' detail)
//   +0x38  far fade start   +0x44  cascade 1->2
//   +0x3c  far fade length  +0x48  cascade 2->3
//
// and the last cascade reaches to fade start + length, fade start being at
// least the 2->3 split (2 / 8 / 15 m and a 10-15 m fade in the first areas,
// so shadows end near 30 m). The renderer's +0x297c byte, when set, keeps the
// block from being blended again - then it holds what was scaled last time and
// is left alone. Its +0x90 is a shadow-map size index (2048, 1024, 2048, 4096
// from 0x4ca9668); most areas already ask for 4096.
constexpr std::uint64_t kShadowSetup = 0x12ac210;
// push rbp; mov rbp, rsp; push r15; push r14; push rbx; sub rsp, 0x18;
// mov r14, rsi; mov rbx, rdi
const std::uint8_t kShadowSetupPrologue[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x48,
                                             0x83, 0xec, 0x18, 0x49, 0x89, 0xf6, 0x48, 0x89, 0xfb};
constexpr std::size_t kShadowBlock = 0x80, kShadowHeld = 0x297c;  // on the renderer
constexpr std::size_t kShadowScaled[] = {0x38, 0x3c, 0x44, 0x48};
std::atomic<float> g_shadow_scale{1.0f};
// BBHOST_SHADOW_SCALE=0.1 stands in for the setting's x1.0, for an A/B run:
// start there, move the setting in the same run, and the one frame pair shows
// whether this place's shadows depend on the splits at all.
const float g_shadow_scale_env = [] {
    const char* e = std::getenv("BBHOST_SHADOW_SCALE");
    return e && *e ? std::strtof(e, nullptr) : 0.0f;
}();

void set_chromatic_aberration(bool on) {
    if (!g_ca_mask) return;
    const std::uint32_t want = on ? 0xffffffffu : 0u;
    if (g_ca_mask->exchange(want) != want) host_log("graphics: chromatic aberration %s", on ? "on" : "off");
}

void* alloc_exec_near(std::uint64_t at);
void free_exec_page(void* page);

// The copy, through the mask. The stub has to be within a rel32 of the code,
// so its page comes from near it (alloc_exec_near). On Windows there was no
// such page here until 2026-10-14: the stub was never placed, every run said
// "it stays on", and the setting did nothing (Kyo: "chromatic aberration
// disable actually doesn't even currently work").
bool install_ca_stub(ElfImage* image, std::uint64_t at) {
    void* page = alloc_exec_near(at);
    if (!page) return false;
    auto* c = static_cast<std::uint8_t*>(page);
    const std::uint64_t stub = reinterpret_cast<std::uint64_t>(c);
    const std::uint64_t back = at + sizeof(kCaCopyBytes);
    auto rel32 = [](std::uint64_t from_end, std::uint64_t to, std::int32_t* out) {
        const std::int64_t d = static_cast<std::int64_t>(to) - static_cast<std::int64_t>(from_end);
        if (d < INT32_MIN || d > INT32_MAX) return false;
        *out = static_cast<std::int32_t>(d);
        return true;
    };
    std::int32_t to_stub = 0, to_back = 0, to_mask = 0;
    constexpr std::size_t kMaskAt = 0x40;
    // mov eax, [rbp-0xa70]
    std::memcpy(c, kCaCopyBytes, 6);
    // and eax, [rip+mask]
    c[6] = 0x23;
    c[7] = 0x05;
    // mov [rbx+0xac], eax
    std::memcpy(c + 12, kCaCopyBytes + 6, 6);
    // jmp back
    c[18] = 0xe9;
    if (!rel32(stub + 12, stub + kMaskAt, &to_mask) || !rel32(stub + 23, back, &to_back) ||
        !rel32(at + 5, stub, &to_stub)) {
        free_exec_page(page);
        return false;
    }
    std::memcpy(c + 8, &to_mask, 4);
    std::memcpy(c + 19, &to_back, 4);
    g_ca_mask = reinterpret_cast<std::atomic<std::uint32_t>*>(c + kMaskAt);
    g_ca_mask->store(0xffffffffu);
    auto* p = static_cast<std::uint8_t*>(guest_ptr(image->mem, at));
    const std::uint64_t lo = at & ~0xfffull, hi = (at + sizeof(kCaCopyBytes) + 0xfff) & ~0xfffull;
    if (!guest_protect_rwx(&image->mem, lo, hi - lo)) {
        g_ca_mask = nullptr;
        free_exec_page(page);
        return false;
    }
    p[0] = 0xe9;  // jmp stub
    std::memcpy(p + 1, &to_stub, 4);
    std::memset(p + 5, 0x90, sizeof(kCaCopyBytes) - 5);
    guest_protect_rx(&image->mem, lo, hi - lo);
    return true;
}

std::atomic<int> g_lod_bias{0};  // the model detail bias to keep (lod_bias_tick, below)
bool g_lod_bias_env = false;     // BBHOST_LOD_BIAS set: the setting does not move it

// Motion blur's velocity post-pass. Before YEBIS blurs, the scene renderer
// runs sub_1264430 (its only caller, 0x26ab381) when the graphics manager's
// +0x78b4 is set (`cmp byte [r12+0x78b4], 0; je` at 0x26ab345): two
// ping-pong passes over the velocity map into a half-res pair (+0xcf8/+0xd50)
// that only the motion blur reads. With the Motion Blur setting off YEBIS
// draws no blur (kBlurOn, yebis_record_hook), so the pass is work nobody
// looks at. The switch is written at its source instead of the pass
// being skipped by a hook on every call: the manager's constructor's
// immediate (`mov byte [rbx+0x78b4], 1` at 0x2695ce6) and the live manager's
// byte, once when the setting changes - the debug menu's "Enable VeloMap
// Dilation" is the same byte and keeps it in between. The velocity map itself
// goes by its own flag, and by everything that reads it (blur_update).
constexpr std::uint64_t kVelocityCtor = 0x2695ce6;
const std::uint8_t kVelocityCtorBytes[] = {0xc6, 0x83, 0xb4, 0x78, 0x00, 0x00, 0x01};
constexpr std::size_t kVelocitySwitch = 0x78b4;
std::uint8_t* g_velocity_ctor = nullptr;  // the constructor's immediate, when its bytes were the game's
GuestMemory g_velocity_mem{};
std::uint64_t g_velocity_slide = 0;
constexpr std::uint64_t kGraphicsManagerOfBlur = 0x5940dd8;

void motion_blur_apply(bool on) {
    const std::uint8_t want = on ? 1 : 0;
    if (g_velocity_ctor && *g_velocity_ctor != want) {
        const std::uint64_t at = reinterpret_cast<std::uint64_t>(g_velocity_ctor);
        if (guest_protect_rwx(&g_velocity_mem, at & ~0xfffull, 0x1000)) {
            *g_velocity_ctor = want;
            guest_protect_rx(&g_velocity_mem, at & ~0xfffull, 0x1000);
        }
    }
    std::uint64_t gm = 0;
    if (g_velocity_slide)
        std::memcpy(&gm, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(g_velocity_slide + (kGraphicsManagerOfBlur - kPreferredGuestSlide))), 8);
    if (gm) *reinterpret_cast<volatile std::uint8_t*>(static_cast<std::uintptr_t>(gm + kVelocitySwitch)) = want;
    host_log("graphics: motion blur %s (its velocity pass %s)", on ? "on" : "off", on ? "runs" : "skipped at the graphics manager's switch");
}

// [Ssr] Fade To Viewer Param, the graphics manager's +0x7680: what the ssr
// manifest writes into the manager's constructor (-10000 over -0.8), written
// into the live manager when the manifest goes in while the game runs.
constexpr std::size_t kSsrFadeToViewer = 0x7680;
}  // namespace

void graphics_ssr_live_in() {
    std::uint64_t gm = 0;
    if (g_velocity_slide)
        std::memcpy(&gm, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(g_velocity_slide + (kGraphicsManagerOfBlur - kPreferredGuestSlide))), 8);
    if (!gm) return;
    const float fade = -10000.0f;
    std::memcpy(reinterpret_cast<void*>(static_cast<std::uintptr_t>(gm + kSsrFadeToViewer)), &fade, sizeof(fade));
    host_log("graphics: screen space reflections' fade to viewer %g in the graphics manager", static_cast<double>(fade));
}

// The SSR parameter block (made at 0x269a580 by the graphics manager's
// constructor, 0x12a8cc0: +0x20 0.0002, +0x24 2.0, +0x28 5000.0, +0x2c the
// step scale 1.0) at the manager's +0x6080, read each frame (step 0.0 written
// here: 86 fps -> 62, so the pass reads it live). A test aid only (the
// `ssrparam` request, hle/video.cpp); written only when its +0x28 reads 5000.
constexpr std::size_t kSsrParams = 0x6080, kSsrParamFar = 0x28, kSsrParamStep = 0x2c;

void graphics_ssr_param(std::size_t off, float v) {
    std::uint64_t gm = 0, block = 0;
    if (g_velocity_slide)
        std::memcpy(&gm, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(g_velocity_slide + (kGraphicsManagerOfBlur - kPreferredGuestSlide))), 8);
    if (gm) std::memcpy(&block, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(gm + kSsrParams)), 8);
    if (!block || off > 0x2c) return;
    float far_v = 0.0f, was = 0.0f;
    std::memcpy(&far_v, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(block + kSsrParamFar)), 4);
    if (far_v != 5000.0f && off != kSsrParamFar) return;
    std::memcpy(&was, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(block + off)), 4);
    std::memcpy(reinterpret_cast<void*>(static_cast<std::uintptr_t>(block + off)), &v, 4);
    host_log("graphics: ssr parameter +0x%zx %g (was %g)", off, static_cast<double>(v), static_cast<double>(was));
}

namespace {

// Text scale. The menus map their font, MenuFont_01, through Scaleform's
// FontMap::MapFont(map, name, new name, flags, scale) (0x40c240, called at
// 0x235cd2d with the scale loaded from 0x4d2913c, 1.0 - what Kyo's "50% Text
// scale" patch set to 0.5). MapFont keeps the scale in the map's entry for
// the name, and the font manager reads it from there as a movie makes its
// font handles. So the hook scales the argument as the font is mapped and
// keeps the map; a change later rewrites the entry's scale (font_map_write),
// which a menu window takes when it is made again and the HUD at a loading
// screen or the title - the font handles a movie already made keep theirs.
// The map's hash (0x278aa10 reads it): *(map + 0x10) -> {table}; the table
// {count, size mask, entries[mask + 1]}, an entry 40 bytes - next (-2 empty),
// hash, key String, then the value: name String, float scale (+0x20), flags.
// A String is a pointer (low two bits flags) to {size, refs, UTF-8 at +0xc}.
constexpr std::uint64_t kMapFont = 0x40c240;
// push rbp; mov rbp, rsp; push r15..r12; push rbx; sub rsp, 0x48
const std::uint8_t kMapFontPrologue[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41,
                                         0x55, 0x41, 0x54, 0x53, 0x48, 0x83, 0xec, 0x48};
constexpr std::uint64_t kMenuFontScale = 0x4d2913c;  // the scale MapFont is called with (no hook: written once)
std::atomic<float> g_text_scale{1.0f};               // the setting, 0.5 to 1.0
std::mutex g_font_map_mu;
std::uint64_t g_font_map = 0, g_font_map_vtable = 0;  // the map that holds MenuFont_01 (under g_font_map_mu)
float g_font_base = 1.0f;                             // the scale the game mapped it with (a patch's, if one wrote it)

std::uint64_t guest_u64(std::uint64_t a) { return *reinterpret_cast<const std::uint64_t*>(static_cast<std::uintptr_t>(a)); }

// The MenuFont_01 entry's scale set to the base times `k`, in the map the
// hook kept - if that map is still one (its vtable). False if not found.
bool font_map_write(float k) {
    if (!g_font_map || guest_u64(g_font_map) != g_font_map_vtable) return false;
    const std::uint64_t hash = guest_u64(g_font_map + 0x10), table = hash ? guest_u64(hash) : 0;
    if (!table) return false;
    const std::uint64_t mask = guest_u64(table + 8);
    if (mask > 0xffff) return false;
    for (std::uint64_t i = 0; i <= mask; ++i) {
        const std::uint64_t e = table + 0x10 + i * 40;
        if (static_cast<std::int64_t>(guest_u64(e)) == -2) continue;
        const std::uint64_t key = guest_u64(e + 0x10) & ~3ull;
        if (!key || (guest_u64(key) & 0x7fffffffffffffffull) != 11 ||
            std::memcmp(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(key + 0xc)), "MenuFont_01", 11) != 0)
            continue;
        auto* scale = reinterpret_cast<float*>(static_cast<std::uintptr_t>(e + 0x20));
        const float want = g_font_base * k;
        if (*scale != want) {
            host_log("graphics: text scale %g -> %g (MenuFont_01)", static_cast<double>(*scale), static_cast<double>(want));
            *scale = want;
        }
        return true;
    }
    return false;
}

// A change while the game runs is written only with the font-handle set's
// removal fixed as well (font_set_remove_hook, text_scale_install); without it
// the setting takes effect at the next start.
std::atomic<bool> g_text_scale_live{false};

void text_scale_set(float k) {
    k = std::clamp(k, 0.5f, 1.0f);
    g_text_scale.store(k);
    if (!g_text_scale_live.load()) return;
    std::lock_guard<std::mutex> lk(g_font_map_mu);
    if (g_font_map && !font_map_write(k)) host_log("graphics: text scale %g: MenuFont_01's mapping is gone", static_cast<double>(k));
}

// FontMap::MapFont's entry: the map in rdi, the name (UTF-16) in rsi, the
// scale in xmm0.
GUEST_ABI std::int64_t map_font_hook(std::uint64_t, const std::uint64_t* saved) {
    const auto* name = reinterpret_cast<const char16_t*>(static_cast<std::uintptr_t>(saved[4]));
    static const char16_t kName[] = u"MenuFont_01";
    if (!name || !saved[5]) return 0;
    for (std::size_t i = 0; i < sizeof(kName) / sizeof(kName[0]); ++i)
        if (name[i] != kName[i]) return 0;  // stops at the first difference, a shorter name's end included
    auto* scale = reinterpret_cast<float*>(reinterpret_cast<std::uintptr_t>(saved) - 136);  // xmm0
    std::lock_guard<std::mutex> lk(g_font_map_mu);
    g_font_base = *scale;
    g_font_map = saved[5];
    g_font_map_vtable = guest_u64(saved[5]);
    const float k = g_text_scale.load();
    *scale = g_font_base * k;
    // A second mapping of the name keeps the first entry (MapFont adds only
    // a new one): that entry gets the scale too.
    font_map_write(k);
    host_log("graphics: MenuFont_01 mapped at %g (the game's %g, text scale %g)", static_cast<double>(*scale),
             static_cast<double>(g_font_base), static_cast<double>(k));
    return 0;
}

// Scaleform's FontManager keeps the font handles its movie made in a set keyed
// by font name and flags (CreatedFonts), and every removal from it goes
// through one function, HashSet RemoveAlt (0x27d6a80: from the FontHandle
// destructor 0x27d6ca0, RemoveFontHandle 0x4fbaa0 and FindOrCreateHandle
// 0x4fbaf0). FindOrCreateHandle reuses a handle only at the scale the font map
// asks for (the handle's +0x28); at another it makes a new handle with the
// same font, name and flags and adds it at its chain's head (0x27d6250) - two
// entries with one key. The stock game never maps a font at two scales; Text
// scale changed while the game runs does (font_map_write): a movie made before
// the change - the HUD's - makes MenuFont_01's new handle beside its old one.
// RemoveAlt takes the first entry of the chain that is the handle OR has its
// name and flags, so freeing the old handle unlinked the new one's entry and
// left the freed handle's in the set, read by the next lookup: a crash at
// 0x27d69f1 (sub_27d6980) as the Hunter's Dream's cutscene ended, 2 of 2 after
// a live change. This hook removes the entry that holds the handle itself
// (engine/font_handle_set.h), as RemoveAlt unlinks one, and leaves every other
// call - a key no entry holds - to the game's RemoveAlt, so the stock game,
// whose sets never hold two entries of one key, removes exactly as before.
constexpr std::uint64_t kFontSetRemove = 0x27d6a80;
// push rbp; mov rbp, rsp; push r15..r12; push rbx; sub rsp, 0x18
const std::uint8_t kFontSetRemovePrologue[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41,
                                               0x55, 0x41, 0x54, 0x53, 0x48, 0x83, 0xec, 0x18};

// BBHOST_FONT_SET_TRACE=1 (a test): each removal through the hook that the
// game's matching would have made differently - another entry of the chain
// holding the handle's name and flags - logged with the set's count, and the
// largest count such a set reached.
bool font_trace_on() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_FONT_SET_TRACE");
        return e && e[0] == '1';
    }();
    return on;
}
std::uint32_t font_handle_flags(std::uint64_t h) {
    std::uint32_t f = 0, g = 0;
    std::memcpy(&f, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(h + 0x18)), 4);
    if (const std::uint64_t font = guest_u64(h + 0x30))
        std::memcpy(&g, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(font + 0x18)), 4);
    return f | g;
}
// The handle's own name (+0x20, a String: low two bits flags, UTF-8 at +0xc), or
// null where the name is its font's (RemoveAlt asks the font then).
const char* font_handle_name(std::uint64_t h) {
    const std::uint64_t s = guest_u64(h + 0x20) & ~3ull;
    if (!s || (guest_u64(s) & 0x7fffffffffffffffull) == 0) return nullptr;
    return reinterpret_cast<const char*>(static_cast<std::uintptr_t>(s + 0xc));
}
bool font_names_same(const char* a, const char* b) {
    for (;; ++a, ++b) {
        const char x = static_cast<char>((*a >= 'A' && *a <= 'Z') ? *a + 32 : *a), y = static_cast<char>((*b >= 'A' && *b <= 'Z') ? *b + 32 : *b);
        if (x != y) return false;
        if (!x) return true;
    }
}
void font_trace(std::uint64_t table, std::uint64_t handle) {
    const std::uint64_t count = guest_u64(table), mask = guest_u64(table + 8);
    if (mask > 0xffff) return;
    const char* name = font_handle_name(handle);
    const std::uint32_t flags = font_handle_flags(handle);
    int same = 0;
    for (std::uint64_t i = 0; i <= mask; ++i) {
        const std::uint64_t e = table + 16 + i * 32;
        const std::uint64_t h = guest_u64(e + 16);
        if (static_cast<std::int64_t>(guest_u64(e)) == -2 || h == handle || !name) continue;
        const char* other = font_handle_name(h);
        if (other && ((font_handle_flags(h) ^ flags) & 0x313) == 0 && font_names_same(name, other)) ++same;
    }
    static std::atomic<std::uint64_t> most{0};
    static std::atomic<int> logs{0};
    if (!same) return;
    std::uint64_t was = most.load();
    while (count > was && !most.compare_exchange_weak(was, count)) {
    }
    if (logs.fetch_add(1) < 64)
        host_log("graphics: font set: %s's handle 0x%llx removed by itself, %d more of its name in the set (%llu handles; the most "
                 "such a set held %llu)",
                 name ? name : "?", static_cast<unsigned long long>(handle), same, static_cast<unsigned long long>(count),
                 static_cast<unsigned long long>(most.load()));
}

// HashSet RemoveAlt's entry: the set in rdi (its table pointer first), a
// pointer to the FontHandle* in rsi. Returns what RemoveAlt returns (1:
// removed) when it removed the entry itself.
GUEST_ABI std::int64_t font_set_remove_hook(std::uint64_t, const std::uint64_t* saved) {
    const std::uint64_t set = saved[5], key = saved[4];
    const std::uint64_t table = set ? guest_u64(set) : 0, handle = key ? guest_u64(key) : 0;
    if (!table || !handle) return 0;
    if (font_trace_on()) font_trace(table, handle);
    if (!font_set_remove_handle(reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(table)), handle)) return 0;
    const_cast<std::uint64_t*>(saved)[-1] = 1;
    return 1;
}

}  // namespace

namespace {

// Motion blur as the settings have it: what the views' records clear YEBIS's
// own switch by (yebis_record_hook, kBlurOn), a plugin's look over it
// (apply_look). And the blur's velocity switch (motion_blur_apply): the
// setting's, unless a look that can show sets motion blur on or off
// (graphics_look_set). Called from the settings' thread and the look's, one
// at a time.
//
// And the velocity map, by who reads it (engine/unread_maps.h): its flag is
// given to each renderer at its next view. The scene context's constructor
// turns it on, but for a start in Performance mode that nothing takes motion
// in (engine/patch_manifest.cpp's motion-blur site).
std::atomic<bool> g_blur_setting{true};
std::atomic<int> g_blur_look{-1};
int unread_maps_mode() {
    static const int m = unread_maps::mode_of(std::getenv("BBHOST_UNREAD_MAPS"));
    return m;
}
std::atomic<bool> g_map_read{true};  // whether anything reads the map: what BBHOST_UNREAD_MAPS=1 draws it by
void blur_update() {
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    static bool was = true;  // the constructor's own
    const int look = graphics_look_available() & kLookMotionBlur ? g_blur_look.load(std::memory_order_relaxed) : -1;
    const bool want = look >= 0 ? look != 0 : g_blur_setting.load(std::memory_order_relaxed);
    if (want != was) {
        was = want;
        motion_blur_apply(want);
    }
    const bool motion = host_opt_motion_wanted(), performance = host_settings_ref().performance_mode;
    static bool map_was = unread_maps::map_drawn(unread_maps::kDrawn, motion, performance, true);
    const bool map = unread_maps::map_drawn(unread_maps_mode(), motion, performance, want);
    g_map_read.store(unread_maps::map_drawn(unread_maps::kLeftOut, motion, performance, want), std::memory_order_relaxed);
    g_velocity.store(map);
    if (map != map_was) {
        map_was = map;
        g_velocity_gen.fetch_add(1, std::memory_order_release);
        host_log("graphics: the velocity map is %s", map ? "drawn" : "left out: no motion blur, and nothing takes motion from it");
    }
}

// The settings' listener (host_settings_listen, from live_install): told each
// change once, on the thread that made it (the store calls its listeners one
// at a time), it keeps the values the hooks below apply - the hooks read these
// and never the settings, so a view costs no settings lookup at all. The
// hooks that scale an area's blended values (bloom, vignette, saturation, fog,
// AO strength, shadow distance) write every view, as they must: the game
// derives those values again for each view (the area's draw parameters), and
// a value applied once would last one view. SSAO and AA are given to each
// renderer once a generation (render_view_hook) and motion blur's switch is
// written once (motion_blur_apply), so the debug menu's switches over the same
// bytes keep what they set in between.
void settings_changed(const HostSettings& hs) {
    // SSAO and AA go to the renderers once each when they change - or at the
    // first view when the file asks for other than the game's own
    // (render_view_hook); never while they are the game's.
    static bool ssao_was = true, aa_was = true;
    // The camera blur as the start's manifests left it (hd-motion-blur),
    // followed once one of these changes; the velocity map with motion blur
    // (blur_update).
    static bool camera_blur_was = hs.hd_motion_blur;
    // Performance mode's blur off (its velocity map kept for the upscaler).
    // Rebuilt motion vectors hold what the blur cannot read: it goes too.
    g_blur_setting.store(hs.motion_blur && !hs.performance_mode && !host_opt_motion_rebuilt_bits());
    blur_update();
    // A plugin's 3D brought up nearest (host/scene_look.h, the Bloodborne PS1's):
    // the AA (FXAA, after YEBIS's copy at the output size) would smooth its
    // pixels again, so it is off while it is.
    // Performance mode clears both (its patch's constructor writes until
    // 2026-11-05), and with it on or off while the game runs they follow.
    // A plugin's own anti-aliasing takes the AA's place (plugin API 27,
    // host/plugins.h: aa_claim's BB_AA_TAKE), and so does an upscaler that runs
    // (upscaler_takes_aa, applied each view).
    const bool aa = hs.anti_alias && !scene_look_scale() && !hs.performance_mode && plugins_aa_claim() != kAaTake;
    const bool ssao = hs.ssao && !hs.performance_mode;
    if (ssao != ssao_was || aa != aa_was || hs.hd_motion_blur != camera_blur_was) {
        ssao_was = ssao;
        aa_was = aa;
        camera_blur_was = hs.hd_motion_blur;
        g_ssao.store(ssao);
        g_aa.store(aa);
        g_camera_blur.store(hs.hd_motion_blur);
        g_flags_gen.fetch_add(1, std::memory_order_release);
    }
    // The effects Performance mode takes off with the rest.
    const bool shafts = hs.light_shafts && !hs.performance_mode, skin = hs.skin_lighting && !hs.performance_mode,
               light_shadows = hs.dynamic_shadows && !hs.performance_mode;
    g_light_shafts.store(shafts);
    // The water interaction, of which nothing ever shows (docs/rendering.md):
    // BBHOST_WATER_INTERACTION=1 has it run as the game does.
    static const bool water = [] {
        const char* e = std::getenv("BBHOST_WATER_INTERACTION");
        return e && e[0] == '1';
    }();
    bool on[renderer_switches::kSwitches] = {};
    on[renderer_switches::kSkinLighting] = skin;
    on[renderer_switches::kReflections] = hs.ssr;
    on[renderer_switches::kLightShadows] = light_shadows;
    on[renderer_switches::kWaterInteraction] = water;
    g_switches.want(on);
    static int said = -1;
    const int now = shafts | skin << 1 | hs.ssr << 2 | light_shadows << 3;
    if (now != said) {
        said = now;
        const auto word = [](bool b) { return b ? "on" : "off"; };
        host_log("graphics: light shafts %s, skin lighting %s, screen space reflections %s, dynamic light shadows %s, water interaction %s",
                 word(shafts), word(skin), word(hs.ssr), word(light_shadows), word(water));
    }
    text_scale_set(hs.text_scale);
    set_chromatic_aberration(hs.chromatic_aberration && !hs.performance_mode);
    g_bloom.store(hs.bloom);
    g_saturation.store(hs.saturation);
    g_fog.store(hs.fog);
    g_ao_strength.store(hs.ao_strength);
    g_vignette.store(hs.vignette);
    // Performance mode's too: its patch jumps past the flip pass's depth of
    // field parameters (0x25d7bbc) but not past the enable before them
    // (0x25d7a98), so with it switched on while the game runs YEBIS kept
    // drawing depth of field with the last view's focus.
    g_dof.store(hs.depth_of_field && !hs.performance_mode);
    if (!g_lod_bias_env) g_lod_bias.store(hs.lod_bias);
    g_shadow_scale.store(hs.shadow_scale > 1.0f ? hs.shadow_scale
                                                : g_shadow_scale_env > 0.0f ? g_shadow_scale_env : 1.0f);
}

// sub_12669d0's entry: the SSAO object in rdi, its block just copied in.
GUEST_ABI std::int64_t ssao_draw_hook(std::uint64_t, const std::uint64_t* saved) {
    auto* ssao = reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(saved[5]));
    const float k = g_ao_strength.load(std::memory_order_relaxed);
    if (!ssao || k == 1.0f || ssao[kSsaoHeld]) return 0;
    float v = 0, o = 0;
    std::memcpy(&v, ssao + kSsaoBlock + kSsaoScale, 4);
    std::memcpy(&o, ssao + kSsaoBlock + kSsaoOffset, 4);
    const float scale = v * k, offset = o * k + (1.0f - k);
    std::memcpy(ssao + kSsaoBlock + kSsaoScale, &scale, 4);
    std::memcpy(ssao + kSsaoBlock + kSsaoOffset, &offset, 4);
    static float logged = -1, logged_k = -1;
    static std::atomic<int> logs{0};
    if ((v != logged || k != logged_k) && logs.fetch_add(1) < 16) {
        host_log("graphics: area AO scale %g offset %g, strength x%g", v, o, k);
        logged = v;
        logged_k = k;
    }
    return 0;
}

// sub_12ac210's entry: the shadow object in rdi, the renderer's block in rsi.
GUEST_ABI std::int64_t shadow_setup_hook(std::uint64_t, const std::uint64_t* saved) {
    auto* block = reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(saved[4]));
    const float k = g_shadow_scale.load(std::memory_order_relaxed);
    if (!block || k == 1.0f || block[kShadowHeld - kShadowBlock]) return 0;
    float v[4];
    for (int i = 0; i < 4; ++i) {
        std::memcpy(&v[i], block + kShadowScaled[i], 4);
        const float scaled = v[i] * k;
        std::memcpy(block + kShadowScaled[i], &scaled, 4);
    }
    static float logged = -1, logged_k = -1;
    static std::atomic<int> logs{0};
    if ((v[3] != logged || k != logged_k) && logs.fetch_add(1) < 16) {
        host_log("graphics: shadow splits 1->2 %g, 2->3 %g, fade %g + %g, x%g", v[2], v[3], v[0], v[1], k);
        logged = v[3];
        logged_k = k;
    }
    return 0;
}

// BBHOST_POST_POKE=0xc8=0,0xa8=0.8: floats written into the post-process
// block at the YEBIS record, after the settings - to see what a field does
// before a setting is built on it.
struct PostPoke {
    std::uint32_t off[8];
    float value[8];
    int n = 0;
};
const PostPoke g_post_poke = [] {
    PostPoke p;
    const char* e = std::getenv("BBHOST_POST_POKE");
    while (e && *e && p.n < 8) {
        char* end = nullptr;
        const unsigned long off = std::strtoul(e, &end, 0);
        if (!end || *end != '=' || off + 4 > 0x370) break;
        p.off[p.n] = static_cast<std::uint32_t>(off);
        p.value[p.n] = std::strtof(end + 1, &end);
        ++p.n;
        e = end && *end == ',' ? end + 1 : nullptr;
    }
    return p;
}();

// What Bloom does to YEBIS's glare, read from the eboot (2026-10-08). The
// executor of the pass this hook records (sub_25d5f80) hands the block's
// glare luminance (+0xdc) to YEBIS (0x25d72eb -> sub_fd4b60, which keeps it
// at +0x6bc of YEBIS's context), and YEBIS's glare (sub_fdd560) draws a
// camera's glare - the bright pass, the blurred pyramid and its sum - only
// when that camera's glare is enabled and the luminance is above 0: at
// 0xfdd688 `0 >= luminance` skips the camera's whole glare. Anywhere else the
// luminance is one factor of a shader constant (0xfed5f5, divided by +0x710).
// So:
//   - Bloom 0 is the game's own no-glare path: none of the glare's passes
//     run, and the frame is cheaper by all of them. That is the whole
//     difference players see between 0 and the rest.
//   - Bloom 1-9 is the same passes as 10, at another strength: it costs what
//     the game's own glare costs, no more.
//   - Neither a change of the setting nor the area's own value easing from one
//     lighting set to the next (a new value every view for a second or so)
//     makes YEBIS rebuild anything: the value is stored and read, and this
//     hook only multiplies it in place.
// What it did cost: the log line below, on every change of either value - so
// the first transition used up its 24 lines in under a second and nothing
// after it said what Bloom was doing. A line now comes once per value that
// settles (unchanged for kGlareSettle views) or per setting changed, with the
// views since the last and how many had no glare; the 300-flip report
// counts them too (graphics_glare_report).
constexpr int kGlareSettle = 30;     // views a value holds before it is logged
constexpr int kGlareLogLines = 200;  // per run
std::atomic<std::uint64_t> g_glare_views{0}, g_glare_skipped{0};

struct GlareLog {
    float seen_glare = -1, seen_power = -1;  // the area's values in the last view
    int stable = 0;                          // views they have held
    float glare = -1, power = -1;            // as last logged
    float bloom = -1;
    bool vignette = true;
    int lines = 0;
    std::uint64_t views = 0, skipped = 0;  // the counters at the last line
};
GlareLog g_glare_log;  // the YEBIS record hook's
std::atomic_flag g_glare_log_busy = ATOMIC_FLAG_INIT;  // one render thread records the views; a second skips the line

void log_glare(float glare, float power, float bloom, bool vignette) {
    if (g_glare_log_busy.test_and_set(std::memory_order_acquire)) return;
    struct Release {
        ~Release() { g_glare_log_busy.clear(std::memory_order_release); }
    } release;
    GlareLog& l = g_glare_log;
    if (glare != l.seen_glare || power != l.seen_power) {
        l.seen_glare = glare;
        l.seen_power = power;
        l.stable = 0;
    } else if (l.stable < kGlareSettle) {
        ++l.stable;
    }
    const bool first = l.lines == 0;
    if (!first && (l.stable < kGlareSettle || l.lines >= kGlareLogLines)) return;
    if (!first && glare == l.glare && power == l.power && bloom == l.bloom && vignette == l.vignette) return;
    const std::uint64_t views = g_glare_views.load(std::memory_order_relaxed);
    const std::uint64_t skipped = g_glare_skipped.load(std::memory_order_relaxed);
    const float sent = glare * bloom;
    // The area's own values, as they arrive: 0 vignette means the place has
    // none, which is why turning it off there changes nothing.
    host_log("graphics: area glare luminance %g (bloom %d/10: YEBIS gets %g%s), vignette power %g (%s); "
             "%llu views since the last line, %llu of them with no glare",
             glare, static_cast<int>(bloom * 10.0f + 0.5f), sent, sent > 0.0f ? "" : " - its glare passes skipped", power,
             vignette ? "on" : "off", static_cast<unsigned long long>(views - l.views),
             static_cast<unsigned long long>(skipped - l.skipped));
    if (++l.lines == kGlareLogLines) host_log("graphics: no more glare lines this run (the 300-flip report still counts them)");
    l.glare = glare;
    l.power = power;
    l.bloom = bloom;
    l.vignette = vignette;
    l.views = views;
    l.skipped = skipped;
}

int yebis_dof_ready();  // below, beside the slide they read
int yebis_dof_on();

// A plugin's look over this view's block (graphics_look_set), after the
// settings: the area's numbers times its factors, or its own where it sets
// them.
void apply_look(std::uint8_t* b) {
    GraphicsLook l;
    {
        std::lock_guard<std::mutex> lk(g_look_mu);
        l = g_look;
    }
    l.set &= graphics_look_available();  // as the settings are now: what Performance mode leaves out stays off
    const auto getf = [b](std::size_t at) {
        float v = 0;
        std::memcpy(&v, b + at, 4);
        return v;
    };
    const auto geti = [b](std::size_t at) {
        std::int32_t v = 0;
        std::memcpy(&v, b + at, 4);
        return v;
    };
    const auto setf = [b](std::size_t at, float v) { std::memcpy(b + at, &v, 4); };
    const auto seti = [b](std::size_t at, std::int32_t v) { std::memcpy(b + at, &v, 4); };
    if (!g_look_logged.exchange(true)) {
        host_log("graphics: a look over the area's exposure %g (auto %d, middle grey %g), gamma %g, saturation %g, value %g, "
                 "contrast %g, vignette %g; aberration %g (%g %g, %g %g); depth of field %d (auto focus %d, focus %g, aperture "
                 "%g, levels %d %d; its table %d, custom near %d (%g..%g m, size %g) far %d (%g..%g m, size %g), scales %g %g, "
                 "cut past %g m; the post effect's part %d, on %d); motion blur %d (%g %g, %d samples%s, scale %g)",
                 getf(kExposure), geti(kAutoExposure), getf(kMiddleGrey), getf(kGamma), getf(kSaturation), getf(kValue),
                 getf(kContrast), getf(kVignettePower), getf(kAberration), getf(kAberrationDispersion),
                 getf(kAberrationDispersion + 4), getf(kAberrationDispersion + 8), getf(kAberrationDispersion + 12),
                 geti(kDofOn), geti(kDofAuto), getf(kDofFocus), getf(kDofAperture), geti(kDofNear), geti(kDofFar),
                 geti(kDofCustom), geti(kDofCustomNear), getf(kDofNearStart), getf(kDofNearEnd), getf(kDofNearSize),
                 geti(kDofCustomFar), getf(kDofFarStart), getf(kDofFarEnd), getf(kDofFarSize), getf(kDofNearScale),
                 getf(kDofFarScale), getf(kDofCut), yebis_dof_ready(), yebis_dof_on(), geti(kBlurOn), getf(kBlurTime),
                 getf(kBlurLength), geti(kBlurSamples), b[kBlurInterleaved] ? ", interleaved" : "", getf(kBlurScale));
    }
    if (l.set & kLookTone) {
        // The exposure: the adapted one's target with auto exposure on (the
        // middle grey, which SetAutoExposureMiddleGray keeps inside 0..1),
        // the fixed one with it off.
        if (geti(kAutoExposure) != 0)
            setf(kMiddleGrey, std::clamp(getf(kMiddleGrey) * l.exposure, 0.001f, 0.999f));
        else
            setf(kExposure, getf(kExposure) * l.exposure);
        setf(kGamma, getf(kGamma) * l.gamma);
        setf(kSaturation, getf(kSaturation) * l.saturation);
        setf(kValue, getf(kValue) * l.brightness);
        setf(kContrast, getf(kContrast) * l.contrast);
    }
    if (l.set & kLookVignette) setf(kVignettePower, l.vignette);
    if (l.set & kLookAberration) {
        setf(kAberration, l.aberration ? 1.0f : 0.0f);
        setf(kAberrationDispersion, l.lateral[0]);
        setf(kAberrationDispersion + 4, l.lateral[1]);
        setf(kAberrationDispersion + 8, l.uniform[0]);
        setf(kAberrationDispersion + 12, l.uniform[1]);
    }
    if (l.set & kLookDof) {
        seti(kDofOn, l.dof ? 1 : 0);
        if (l.dof) {
            seti(kDofAuto, 0);
            setf(kDofFocus, l.dof_focus);
            setf(kDofAperture, l.dof_aperture);
            seti(kDofNear, l.dof_near_levels);
            seti(kDofFar, l.dof_far_levels);
            // The table from the lens instead of the area's ramps, every
            // entry kept (nothing cut by distance) and as the lens gives it:
            // negative in front of the focus, which the multi-level path's
            // near levels blur at any focus distance (0 without blur in
            // front), positive behind it (0 without blur behind). Turned to
            // count as what is behind, the front went to the far side's
            // levels, which YEBIS counts by the circle at the far end
            // (0x1068b60) - none from a focus of about 50 m on, and no front
            // blur with them. The block is the area's again at the next view
            // without the look.
            seti(kDofCustomNear, 0);
            seti(kDofCustomFar, 0);
            setf(kDofNearScale, l.dof_near_levels > 0 ? 1.0f : 0.0f);
            setf(kDofFarScale, l.dof_far_levels > 0 ? 1.0f : 0.0f);
            setf(kDofCut, 1.0e9f);
            if (l.set & kLookDofRange) {
                // By distance instead: the game's own ramps, placed where the
                // look says, the near one always on so that the lens never
                // reaches the table - sharp between them, each side's blur as
                // strong as its levels (engine/look_math.h).
                const look_math::DofRange r = look_math::dof_range(l.dof_near_end, l.dof_far_start, l.dof_near_fade,
                                                                   l.dof_far_fade, l.dof_near_levels, l.dof_far_levels,
                                                                   g_dof_coc_scale);
                seti(kDofCustom, 1);
                seti(kDofCustomNear, r.near_on);
                setf(kDofNearStart, r.near_start);
                setf(kDofNearEnd, r.near_end);
                setf(kDofNearSize, r.near_size);
                setf(kDofNearScale, r.near_scale);
                seti(kDofCustomFar, r.far_on);
                setf(kDofFarStart, r.far_start);
                setf(kDofFarEnd, r.far_end);
                setf(kDofFarSize, r.far_size);
                setf(kDofFarScale, r.far_scale);
                setf(kDofCut, r.cut);
                seti(kDofNear, r.near_levels);
                seti(kDofFar, r.far_levels);
                // The lens only counts the levels here: YEBIS draws a side
                // with as many levels as the lens's circle at that side's end
                // of the view reaches (0x1068b60; behind, the circle at the
                // far clip from the focus and the aperture), while the table
                // sets each pixel's blur. Focused at the far end of the sharp
                // range at f/5.6, that circle reached no level and nothing
                // behind was blurred; focused near and wide open it reaches
                // every level on both sides, so the counts above are the
                // levels drawn.
                setf(kDofFocus, kDofRangeFocus);
                setf(kDofAperture, kDofRangeAperture);
            }
        }
    }
    if (l.set & kLookMotionBlur) {
        seti(kBlurOn, l.motion_blur ? 1 : 0);
        if (l.motion_blur) {
            setf(kBlurTime, l.blur_time);
            setf(kBlurLength, l.blur_length);
            seti(kBlurSamples, look_math::blur_samples(l.blur_samples, b[kBlurInterleaved] != 0));
            setf(kBlurScale, l.blur_scale);
        }
    }
}

// BBHOST_DOF_TABLE_LOG=1: the depth of field's table as the last view's apply
// filled it (the YEBIS object's +0xd0), a hash and its range each time it
// changes - the area's table before a look's depth of field and after it is
// byte for byte the same.
void log_dof_table(const std::uint8_t* yebis) {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_DOF_TABLE_LOG");
        return e && e[0] == '1';
    }();
    if (!on) return;
    std::uint64_t h = 1469598103934665603ull;
    float lo = 0, hi = 0;
    int neg = 0, pos = 0;
    for (int i = 0; i < 2048; ++i) {
        std::uint32_t u = 0;
        std::memcpy(&u, yebis + kDofTable + i * 4, 4);
        h = (h ^ u) * 1099511628211ull;
        float v = 0;
        std::memcpy(&v, &u, 4);
        lo = i ? std::min(lo, v) : v;
        hi = i ? std::max(hi, v) : v;
        neg += v < 0.0f;
        pos += v > 0.0f;
    }
    static std::uint64_t last = 0;
    if (h == last) return;
    last = h;
    float at[6] = {};
    const int idx[6] = {1024, 1945, 2013, 2037, 2045, 2047};  // ~0.1, 1, 3, 10, 50 m and depth 1
    for (int i = 0; i < 6; ++i) std::memcpy(&at[i], yebis + kDofTable + idx[i] * 4, 4);
    host_log("graphics: the depth of field's table %016llx: %d entries < 0, %d > 0, %g..%g; at 1024 %g, 1945 %g, 2013 %g, 2037 %g, "
             "2045 %g, 2047 %g",
             static_cast<unsigned long long>(h), neg, pos, static_cast<double>(lo), static_cast<double>(hi), static_cast<double>(at[0]),
             static_cast<double>(at[1]), static_cast<double>(at[2]), static_cast<double>(at[3]), static_cast<double>(at[4]),
             static_cast<double>(at[5]));
}

// Depth of field's blend at the 1080-line look, at any Resolution. YEBIS
// blends a level's blurred image in by t = clamp(k * CoC + b): for the first
// level k = s / (1.25 r0 - 0.25 r0) and b = -0.25 r0 / (1.25 r0 - 0.25 r0) =
// -0.250125 (sub_1055af0, from the level's radius r0 in pixels and s, the
// circle of confusion's size in pixels, which grows with the height: k is
// 0.291 at 360 lines, 0.874 at 1080, 1.747 at 2160). The circle is the same
// share of the picture at every size, and a level's blur is a fixed number
// of pixels in a target a fixed share of the picture's size, so on the screen
// it is a smaller blur the larger the picture: the look stays the same only if
// t grows with the height. k * CoC does, b does not - so the areas' faint far
// blur faded below 1080 lines (none at 640x360, two thirds of it at 720p) and
// came out up to 18% stronger above (1440p; t clamps at 1 by 2160p). With b
// times height / 1080, t = (height / 1080) * its 1080-line value for every
// circle: the 1080-line look at every size.
// Where: CDepthOfField's aperture-filter levels (sub_1068b60, called only from
// its ApplyDepthOfField right after sub_1055af0 writes the levels' factors
// afresh), each level's two (k, b) pairs - behind the focus at +0xd0/+0xd4,
// in front at +0xd8/+0xdc of the level's 0x108 bytes, the array at the
// object's +0x470, the count at +0xc0 - which the level choice and the
// composites' constants read after it. Once a call, from values written that
// call: nothing compounds. Only the world's view: the source's height (its
// +0x54) is the picture's - a menu's preview keeps its look - and no Remo
// cutscene runs (a cutscene's blur stays as YEBIS draws it), and only on a
// side drawn with one level (below). Nothing at 1080 lines, and with Depth of
// field off YEBIS never calls the function. With an upscaler the height is
// the picture's, the one YEBIS works at: the blend is the native size's, and
// what the upscaler's picture lacks before the blur is the upscaler's.
constexpr std::uint64_t kDofLevels = 0x1068b60;
// push rbp; mov rbp, rsp; push r15..r12; push rbx; sub rsp, 0x148
const std::uint8_t kDofLevelsPrologue[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                           0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0x48, 0x01, 0x00, 0x00};
constexpr std::size_t kDofLevelCount = 0xc0, kDofLevelArray = 0x470, kDofLevelSize = 0x108;
constexpr std::size_t kDofLevelFarB = 0xd4, kDofLevelNearB = 0xdc, kGpuTextureHeight = 0x54;

// BBHOST_DOF_1080_LOOK=0 (a test): the blend as YEBIS has it at every size.
const bool g_dof_1080_look = [] {
    const char* e = std::getenv("BBHOST_DOF_1080_LOOK");
    return !(e && e[0] == '0');
}();

// BBHOST_DOF_TRACE=1 (a test): the levels YEBIS drew each side with at its
// last call (in front, behind) and what it counted them from - the lens's
// circle at infinity (+0x1b0, as a share of the picture), its focus, the
// view's clip distances and each level's threshold, the circle at which it
// starts (-b/k of its pair, unscaled) - said each time they change.
constexpr std::size_t kDofObjNearClip = 0x15c, kDofObjFarClip = 0x160, kDofObjFocus = 0x17c, kDofObjCoc = 0x1b0,
                      kDofObjCaps = 0x1c4, kDofObjCounted = 0x1d8, kDofObjDrawn = 0x1e0, kDofLevelFarK = 0xd0,
                      kDofLevelNearK = 0xd8;
const bool g_dof_trace = [] {
    const char* e = std::getenv("BBHOST_DOF_TRACE");
    return e && e[0] == '1';
}();

void trace_dof_levels(std::uint64_t dof) {
    const auto* o = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(dof));
    float near_clip = 0, far_clip = 0, focus = 0, coc = 0;
    std::int32_t caps[4] = {}, counted[2] = {}, drawn[2] = {}, n = 0;
    std::uint64_t levels = 0;
    std::memcpy(&near_clip, o + kDofObjNearClip, 4);
    std::memcpy(&far_clip, o + kDofObjFarClip, 4);
    std::memcpy(&focus, o + kDofObjFocus, 4);
    std::memcpy(&coc, o + kDofObjCoc, 4);
    std::memcpy(caps, o + kDofObjCaps, 16);
    std::memcpy(counted, o + kDofObjCounted, 8);
    std::memcpy(drawn, o + kDofObjDrawn, 8);
    std::memcpy(&n, o + kDofLevelCount, 4);
    std::memcpy(&levels, o + kDofLevelArray, 8);
    char far_at[128] = "", near_at[128] = "";
    int fl = 0, nl = 0;
    for (std::int32_t i = 0; levels && i < n && i < 8 && coc != 0.0f; ++i) {
        const auto* l = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(levels + static_cast<std::uint64_t>(i) * kDofLevelSize));
        float kb[4] = {};
        std::memcpy(kb, l + kDofLevelFarK, 8);
        std::memcpy(kb + 2, l + kDofLevelNearK, 8);
        if (fl < 120) fl += std::snprintf(far_at + fl, sizeof(far_at) - fl, " %.3g", kb[0] != 0.0f ? -kb[1] * coc / kb[0] : 0.0f);
        if (nl < 120) nl += std::snprintf(near_at + nl, sizeof(near_at) - nl, " %.3g", kb[2] != 0.0f ? -kb[3] * coc / kb[2] : 0.0f);
    }
    std::uint64_t key = 1469598103934665603ull;
    for (const std::uint8_t* p : {o + kDofObjNearClip, o + kDofObjFarClip, o + kDofObjFocus, o + kDofObjCoc})
        for (int i = 0; i < 4; ++i) key = (key ^ p[i]) * 1099511628211ull;
    for (std::int32_t v : {caps[0], caps[1], caps[2], caps[3], counted[0], counted[1], drawn[0], drawn[1], n})
        key = (key ^ static_cast<std::uint32_t>(v)) * 1099511628211ull;
    static std::atomic<std::uint64_t> last{0};
    static std::atomic<int> lines{0};
    if (last.exchange(key, std::memory_order_relaxed) == key || lines.fetch_add(1, std::memory_order_relaxed) >= 400) return;
    host_log("graphics: depth of field's levels: %d in front, %d behind (counted %d, %d; caps %d %d %d %d) - the lens's circle "
             "at infinity %g, focus %g m, clip %g..%g m; the levels start behind at%s, in front at%s",
             drawn[0], drawn[1], counted[0], counted[1], caps[0], caps[1], caps[2], caps[3], coc, focus, near_clip, far_clip,
             far_at, near_at);
}

GUEST_ABI std::int64_t dof_levels_hook(std::uint64_t, const std::uint64_t* saved) {
    if (g_dof_trace && saved[5]) trace_dof_levels(saved[5]);
    if (!g_dof_1080_look) return 0;
    // A cutscene's blur as YEBIS draws it: said once each time one starts.
    static std::atomic<bool> in_cutscene{false};
    const bool cutscene = loading_cutscene();
    if (in_cutscene.exchange(cutscene, std::memory_order_relaxed) != cutscene && cutscene) {
        static std::atomic<int> said{0};
        if (said.fetch_add(1, std::memory_order_relaxed) < 8)
            host_log("graphics: a cutscene plays: its depth of field's blend left as YEBIS has it at this size");
    }
    if (cutscene) return 0;
    const std::uint64_t dof = saved[5], src = saved[4];
    if (!dof || !src) return 0;
    std::uint32_t height = 0;
    std::memcpy(&height, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(src + kGpuTextureHeight)), 4);
    unsigned picture_h = 0;
    live_resolution_current(nullptr, &picture_h);
    if (height != picture_h || height < 64 || height > 16384 || height == 1080) return 0;
    std::int32_t n = 0;
    std::uint64_t levels = 0;
    std::memcpy(&n, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(dof + kDofLevelCount)), 4);
    std::memcpy(&levels, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(dof + kDofLevelArray)), 8);
    if (n <= 0 || n > 16 || !levels || !g_post_block) return 0;
    // Only a side the view draws with one level (the block's level counts,
    // the areas' own far blur: near 0, far 1). With more, a circle that grows
    // with the picture moves on to the next level, twice as large, which keeps
    // the look by itself - a look's lens (photo mode's 7 and 7) and the
    // cutscenes' come out at 0.92-1.00x of 1080p's at 2160p as YEBIS has them,
    // and larger offsets would hold the circle back on the smaller levels
    // (0.64x).
    std::int32_t near_levels = 0, far_levels = 0;
    std::memcpy(&near_levels, g_post_block + kDofNear, 4);
    std::memcpy(&far_levels, g_post_block + kDofFar, 4);
    const bool far_one = far_levels == 1, near_one = near_levels == 1;
    if (!far_one && !near_one) return 0;
    const float f = static_cast<float>(height) / 1080.0f;
    float b0 = 0;
    for (std::int32_t i = 0; i < n; ++i) {
        auto* l = reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(levels + static_cast<std::uint64_t>(i) * kDofLevelSize));
        float far_b = 0, near_b = 0;
        std::memcpy(&far_b, l + kDofLevelFarB, 4);
        std::memcpy(&near_b, l + kDofLevelNearB, 4);
        if (i == 0) b0 = far_one ? far_b : near_b;
        if (far_one) far_b *= f;
        if (near_one) near_b *= f;
        std::memcpy(l + kDofLevelFarB, &far_b, 4);
        std::memcpy(l + kDofLevelNearB, &near_b, 4);
    }
    static std::atomic<std::uint64_t> logged{0};
    static std::atomic<int> lines{0};
    std::uint32_t bb = 0;
    std::memcpy(&bb, &b0, 4);
    const std::uint64_t key = (static_cast<std::uint64_t>(height) << 40) ^ (static_cast<std::uint64_t>(far_one * 2 + near_one) << 32) ^ bb;
    if (logged.exchange(key, std::memory_order_relaxed) != key && lines.fetch_add(1, std::memory_order_relaxed) < 16)
        host_log("graphics: depth of field's blend at the 1080-line look: the picture %u lines high, the %s side%s drawn with one "
                 "level, its first offset %g given, %g used",
                 height, far_one && near_one ? "far and near" : far_one ? "far" : "near", far_one && near_one ? "s" : "", b0, b0 * f);
    return 0;
}

// sub_25d4860's entry: the YEBIS object in rdi.
GUEST_ABI std::int64_t yebis_record_hook(std::uint64_t, const std::uint64_t* saved) {
    const auto* yebis = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(saved[5]));
    if (yebis) log_dof_table(yebis);
    if (!g_post_block || !yebis || yebis[kYebisHeld]) return 0;
    // Native+ HDR (host/nativeplus.h) grades the picture itself - its Bloom, Saturation and the
    // rest in its HDR page: the game's own are left as the area sets them, as Lantern Native+
    // leaves the game's PC colour settings.
    const bool native_plus = nativeplus::on();
    const float bloom = native_plus ? 1.0f : g_bloom.load(std::memory_order_relaxed);
    const bool vignette = g_vignette.load(std::memory_order_relaxed);
    const float saturation = native_plus ? 1.0f : g_saturation.load(std::memory_order_relaxed);
    if (saturation != 1.0f) {
        float s = 0;
        std::memcpy(&s, g_post_block + kSaturation, 4);
        s *= saturation;
        std::memcpy(g_post_block + kSaturation, &s, 4);
    }
    float glare = 0, power = 0;
    std::memcpy(&glare, g_post_block + kGlareLuminance, 4);
    std::memcpy(&power, g_post_block + kVignettePower, 4);
    g_glare_views.fetch_add(1, std::memory_order_relaxed);
    if (!(glare * bloom > 0.0f)) g_glare_skipped.fetch_add(1, std::memory_order_relaxed);
    log_glare(glare, power, bloom, vignette);
    if (bloom != 1.0f) {
        glare *= bloom;
        std::memcpy(g_post_block + kGlareLuminance, &glare, 4);
    }
    if (!vignette && power != 0.0f) {
        power = 0.0f;
        std::memcpy(g_post_block + kVignettePower, &power, 4);
    }
    // Depth of field, motion blur and the light shafts off: YEBIS's own switches, every view
    // (kDofEnable, kBlurOn, kLightShaftOn).
    const std::int32_t off = 0;
    if (!g_dof.load(std::memory_order_relaxed)) std::memcpy(g_post_block + kDofEnable, &off, 4);
    if (!g_blur_setting.load(std::memory_order_relaxed)) std::memcpy(g_post_block + kBlurOn, &off, 4);
    if (!g_light_shafts.load(std::memory_order_relaxed)) std::memcpy(g_post_block + kLightShaftOn, &off, 4);
    for (int i = 0; i < g_post_poke.n; ++i) {
        std::memcpy(g_post_block + g_post_poke.off[i], &g_post_poke.value[i], 4);
    }
    if (g_look_set.load(std::memory_order_acquire)) apply_look(g_post_block);
    return 0;
}

// Where the copy lands: the post-process block's chromatic aberration amount.
constexpr std::uint64_t kCaAmount = 0x594078c;
const float* g_ca_amount = nullptr;

// BBHOST_DRAWPARAM_PROBE=1: which draw-parameter entries each view asks for,
// and whether they exist. sub_269e990 fetches two entries from each of twelve
// banks on the graphics manager (+0x5970..+0x59c8) by two ids the renderer
// holds (from +0x2a78 and +0x2ae0, blended by a float from +0x2b48 - but not
// in bank order, so the table below has them pair by pair), and a bank that
// has no entry for an id - nor for bank 1's id 0, which the lookup tries next
// - answers with the built-in entry it carries. That entry is at a different
// place in each bank: the lookup's last `add r15, N` before it returns says
// where (+0x1f0 Setting Info, +0x230 Dof, +0x2d8 Tone Map ...), and the
// Setting Info's - DepthOfFieldQuality 1 - is how a view can end up with a
// depth-of-field context that refuses its area's edge quality.
// Logged when the ids change. The banks follow the GPARAM's groups: +0x5968
// SSAO, +0x5970 Setting Info, +0x5978 Tone Map, +0x5980 Bloom, +0x5988
// LightShaft, +0x5990 Dof, +0x5998 Anti-Alias, +0x59a0 MotionBlur, +0x59a8
// FeedBackBlur, +0x59b0 ColorGrading, +0x59d0 ShadowParam.
struct BankLookup {
    std::uint32_t bank;      // on the manager
    std::uint64_t lookup;    // the function sub_269e990 calls for it
    std::uint32_t a, b;      // the renderer's two ids for it
    std::uint32_t weight;    // and the float that blends them
    std::uint32_t fallback;  // its built-in entry, what an id it has no entry for gets
};
// Pairs as sub_269e990 makes them - the ids are not in bank order.
const BankLookup kBanks[12] = {
    {0x5970, 0x25fe970, 0x2a78, 0x2ae0, 0x2b48, 0x1f0}, {0x5978, 0x26044a0, 0x2a80, 0x2ae8, 0x2b4c, 0x2d8},
    {0x5980, 0x25e62d0, 0x2a90, 0x2af8, 0x2b54, 0x2d0}, {0x5988, 0x25f68b0, 0x2ac0, 0x2b28, 0x2b6c, 0x210},
    {0x5990, 0x25ef2e0, 0x2a88, 0x2af0, 0x2b50, 0x230}, {0x5998, 0x25e14c0, 0x2ab0, 0x2b18, 0x2b64, 0x168},
    {0x59a0, 0x25fa460, 0x2aa8, 0x2b10, 0x2b60, 0x190}, {0x59a8, 0x25f2b90, 0x2aa0, 0x2b08, 0x2b5c, 0x160},
    {0x59b0, 0x25ea1e0, 0x2a98, 0x2b00, 0x2b58, 0x5a0}, {0x59b8, 0x127b3b0, 0x2ac8, 0x2b30, 0x2b70, 0x140},
    {0x59c0, 0x1274bd0, 0x2ad0, 0x2b38, 0x2b74, 0x1f0}, {0x59c8, 0x127dad0, 0x2ad8, 0x2b40, 0x2b78, 0x1c0},
};
std::uint64_t g_slide = 0;

// YEBIS's post effect (s_pSinglePostEffect) and its +0x140 byte: depth of
// field's part made at its initialisation. Without it the effect's setters
// keep the pass off whatever they are handed (sub_fd2a90 writes its enable
// byte, +0x940, only while it is set).
constexpr std::uint64_t kSinglePostEffect = 0x5865ed0;
constexpr std::size_t kEffectDofReady = 0x140, kEffectDofOn = 0x940;
std::uint64_t yebis_effect() {
    std::uint64_t effect = 0;
    if (g_slide)
        std::memcpy(&effect, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(g_slide + (kSinglePostEffect - kPreferredGuestSlide))), 8);
    return effect;
}
int yebis_effect_byte(std::size_t at) {  // -1 before the effect is made
    const std::uint64_t effect = yebis_effect();
    return effect ? *reinterpret_cast<const volatile std::uint8_t*>(static_cast<std::uintptr_t>(effect + at)) : -1;
}
int yebis_dof_ready() { return yebis_effect_byte(kEffectDofReady) > 0 ? 1 : yebis_effect_byte(kEffectDofReady); }
int yebis_dof_on() { return yebis_effect_byte(kEffectDofOn); }  // as the last view's apply left it

// BBHOST_DRAWPARAM_POKE=<bank>:<offset>:<float>:<expect>: write that float
// into both entries a view asks that bank for, every view - to see whether a
// field is read live, before anything is built on it. It is also how to test a
// setting where the area has nothing to change: 0x5978:0x70:0.4:0 gives the
// clinic a vignette, which Vignette Off then has to take away again. Only into an entry whose
// field holds <expect> (or the value already): the title's views ask with ids
// ffffffff:ffffffff and get an entry laid out differently, and a float in its
// int field fails an assert.
struct Poke {
    std::uint32_t bank = 0, offset = 0;
    float value = 0, expect = 0;
};
const Poke g_poke = [] {
    Poke p;
    if (const char* e = std::getenv("BBHOST_DRAWPARAM_POKE")) {
        char* end = nullptr;
        p.bank = static_cast<std::uint32_t>(std::strtoul(e, &end, 0));
        if (end && *end == ':') p.offset = static_cast<std::uint32_t>(std::strtoul(end + 1, &end, 0));
        if (end && *end == ':') p.value = std::strtof(end + 1, &end);
        if (end && *end == ':') p.expect = std::strtof(end + 1, nullptr);
    }
    return p;
}();

void drawparam_poke(const std::uint8_t* mgr, const std::uint8_t* r) {
    if (!g_poke.bank || !mgr || !r) return;
    for (int b = 0; b < 12; ++b) {
        if (kBanks[b].bank != g_poke.bank) continue;
        std::uint64_t bank = 0;
        std::memcpy(&bank, mgr + kBanks[b].bank, 8);
        if (!bank) return;
        void* fn = reinterpret_cast<void*>(static_cast<std::uintptr_t>(g_slide + (kBanks[b].lookup - kPreferredGuestSlide)));
        for (std::uint32_t id : {kBanks[b].a, kBanks[b].b}) {
            std::uint32_t key[2];
            std::memcpy(key, r + id, sizeof(key));
            if (key[0] == 0xffffffffu || key[1] == 0xffffffffu) continue;
            const std::uint64_t e = hle_call_guest<std::uint64_t>(fn, bank, r + id);
            if (!e) continue;
            float* f = reinterpret_cast<float*>(static_cast<std::uintptr_t>(e + g_poke.offset));
            if (*f != g_poke.value && std::fabs(*f - g_poke.expect) < 1e-4f) {
                static int logs = 0;
                if (logs++ < 4) host_log("drawparam: poke bank +0x%x entry %p +0x%x: %g -> %g", g_poke.bank,
                                         reinterpret_cast<void*>(static_cast<std::uintptr_t>(e)), g_poke.offset, *f,
                                         g_poke.value);
                *f = g_poke.value;
            }
        }
    }
}

// BBHOST_FOG_PROBE=1: the fog table, once the world is up - the fog manager
// at the graphics manager's +0x5888, its 0x60-byte blocks at +0x250, their
// count at +0x258.
void fog_probe(const std::uint8_t* mgr, const std::uint8_t* r) {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_FOG_PROBE");
        return e && e[0] == '1';
    }();
    static int views = 0;
    if (!on || !mgr || !r || views < 0) return;
    std::uint64_t probe_id = 0;
    std::memcpy(&probe_id, r + 0x2a80, 8);
    if (static_cast<std::uint32_t>(probe_id) == 0xffffffffu || ++views < 200) return;
    views = -1;
    std::uint64_t gm = 0, fm = 0, table = 0;
    std::memcpy(&gm, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(g_slide + (0x5940dd8 - kPreferredGuestSlide))), 8);
    if (gm) std::memcpy(&fm, reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(gm)) + 0x5888, 8);
    host_log("fog: graphics manager %p (render view's %p), fog manager %p", reinterpret_cast<void*>(static_cast<std::uintptr_t>(gm)),
             static_cast<const void*>(mgr), reinterpret_cast<void*>(static_cast<std::uintptr_t>(fm)));
    if (!fm) return;
    std::memcpy(&table, reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(fm)) + 0x250, 8);
    std::uint32_t count = 0;
    std::memcpy(&count, reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(fm)) + 0x258, 4);
    host_log("fog: manager %p table %p count %u", reinterpret_cast<void*>(static_cast<std::uintptr_t>(fm)),
             reinterpret_cast<void*>(static_cast<std::uintptr_t>(table)), count);
    if (!table || count > 4096) return;
    int shown = 0;
    for (std::uint32_t i = 0; i < count && shown < 24; ++i) {
        const auto* q = reinterpret_cast<const float*>(static_cast<std::uintptr_t>(table + i * 0x60ull));
        bool any = false;
        for (int k = 0; k < 24; ++k) any |= q[k] != 0.0f;
        if (!any) continue;
        ++shown;
        char line[600];
        int n = std::snprintf(line, sizeof(line), "fog: [%u]", i);
        for (int k = 0; k < 24 && n < 560; ++k) n += std::snprintf(line + n, sizeof(line) - n, "%s%g", k % 4 ? " " : " | ", static_cast<double>(q[k]));
        host_log("%s", line);
    }
}

void drawparam_probe(const std::uint8_t* mgr, const std::uint8_t* r) {
    drawparam_poke(mgr, r);
    fog_probe(mgr, r);
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_DRAWPARAM_PROBE");
        return e && e[0] == '1';
    }();
    if (!on || !mgr || !r) return;
    // Once: each bank's built-in entry, the one a missing id gets.
    static bool dumped = false;
    std::uint64_t probe_id = 0;
    std::memcpy(&probe_id, r + 0x2a80, 8);
    if (!dumped && static_cast<std::uint32_t>(probe_id) != 0xffffffffu) {
        dumped = true;
        for (const BankLookup& bk : kBanks) {
            std::uint64_t bank = 0;
            std::memcpy(&bank, mgr + bk.bank, 8);
            if (!bank || !hle_kernel_va_mapped(bank + bk.fallback, 0x60)) {
                host_log("drawparam: slot +0x%x = %p (not a bank)", bk.bank, reinterpret_cast<void*>(static_cast<std::uintptr_t>(bank)));
                continue;
            }
            const auto* q = reinterpret_cast<const std::uint32_t*>(static_cast<std::uintptr_t>(bank + bk.fallback));
            char line[400];
            int n = std::snprintf(line, sizeof(line), "drawparam: slot +0x%x default (+0x%x):", bk.bank, bk.fallback);
            for (int k = 0; k < 20 && n < 380; ++k) {
                float f;
                std::memcpy(&f, &q[k], 4);
                const bool looks_float = q[k] > 0x100 && (q[k] & 0x7fffffffu) < 0x7f800000u && (f > 1e-4f || f < -1e-4f);
                if (looks_float) {
                    n += std::snprintf(line + n, sizeof(line) - n, " %g", static_cast<double>(f));
                } else {
                    n += std::snprintf(line + n, sizeof(line) - n, " %x", q[k]);
                }
            }
            host_log("%s", line);
        }
    }
    static std::uint64_t last[12][2] = {};
    static int logs = 0;
    for (int b = 0; b < 12 && logs < 400; ++b) {
        std::uint64_t ida = 0, idb = 0;
        float w = 0;
        std::memcpy(&ida, r + kBanks[b].a, 8);
        std::memcpy(&idb, r + kBanks[b].b, 8);
        std::memcpy(&w, r + kBanks[b].weight, 4);
        if (ida == last[b][0] && idb == last[b][1]) continue;
        last[b][0] = ida;
        last[b][1] = idb;
        std::uint64_t bank = 0;
        std::memcpy(&bank, mgr + kBanks[b].bank, 8);
        if (!bank) continue;
        void* fn = reinterpret_cast<void*>(static_cast<std::uintptr_t>(g_slide + (kBanks[b].lookup - kPreferredGuestSlide)));
        const std::uint64_t ea = hle_call_guest<std::uint64_t>(fn, bank, r + kBanks[b].a);
        const std::uint64_t eb = hle_call_guest<std::uint64_t>(fn, bank, r + kBanks[b].b);
        ++logs;
        const std::uint64_t fallback = bank + kBanks[b].fallback;
        if (ea && ea != fallback) {
            const auto* q = reinterpret_cast<const std::uint32_t*>(static_cast<std::uintptr_t>(ea));
            host_log("drawparam:   entry %p: %08x %08x %08x %08x %08x %08x %08x %08x | %08x %08x %08x %08x %08x %08x %08x %08x",
                     reinterpret_cast<const void*>(q), q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8], q[9], q[10],
                     q[11], q[12], q[13], q[14], q[15]);
        }
        host_log("drawparam: bank +0x%x (%p): A %08x:%08x -> %s, B %08x:%08x -> %s, weight %g", kBanks[b].bank,
                 reinterpret_cast<void*>(static_cast<std::uintptr_t>(bank)), static_cast<unsigned>(ida),
                 static_cast<unsigned>(ida >> 32), ea == fallback ? "DEFAULT" : "entry",
                 static_cast<unsigned>(idb), static_cast<unsigned>(idb >> 32), eb == fallback ? "DEFAULT" : "entry",
                 w);
    }
}

// The render-view entry, before the renderer in r9 draws the view.
// At the fog table's upload: rdi the id map, rsi the command context, rdx
// the table, all three checked against the fog manager before anything is
// written.
GUEST_ABI std::int64_t fog_upload_hook(std::uint64_t, const std::uint64_t* saved) {
    const float k = g_fog.load(std::memory_order_relaxed);
    GraphicsLook look;
    if (g_look_set.load(std::memory_order_acquire) & kLookFog) {
        std::lock_guard<std::mutex> lk(g_look_mu);
        look = g_look;
    }
    const bool look_fog = look.set & kLookFog;
    if (k == 1.0f && g_fog_test.n == 0 && !look_fog) return 0;
    std::uint64_t gm = 0, fm = 0;
    std::memcpy(&gm, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(g_slide + (kGraphicsManager - kPreferredGuestSlide))), 8);
    if (gm) std::memcpy(&fm, reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(gm)) + kFogManager, 8);
    if (!fm) return 0;
    const auto* f = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(fm));
    std::uint64_t map = 0, table = 0;
    std::uint32_t count = 0;
    std::memcpy(&map, f + kFogMap, 8);
    std::memcpy(&table, f + kFogTable, 8);
    std::memcpy(&count, f + kFogCount, 4);
    if (map != saved[5] || table != saved[3] || !table || count == 0 || count > 4096) return 0;
    auto* blocks = reinterpret_cast<float*>(static_cast<std::uintptr_t>(table));
    for (std::uint32_t i = 0; i < count; ++i) {
        float* b = blocks + i * (kFogBlock / 4);
        for (int o : kFogOpacity) b[o] *= k;
        if (look_fog) {
            // A plugin's look (post_look): the distance (1/Dist at [1] and
            // [10]), the density (the three opacities), the contrast ([7], the
            // colour's, and [19], the height colour's) and the offsets
            // (DistOffset [9], HeightOffset [13]).
            if (look.fog_distance > 0.0f) {
                b[1] /= look.fog_distance;
                b[10] /= look.fog_distance;
            }
            for (int o : kFogOpacity) b[o] *= look.fog_density;
            b[7] *= look.fog_contrast;
            b[19] *= look.fog_contrast;
            b[9] += look.fog_distance_offset;
            b[13] += look.fog_height_offset;
        }
        for (int t = 0; t < g_fog_test.n; ++t) {
            float& v = b[g_fog_test.index[t]];
            v = g_fog_test.add[t] ? v + g_fog_test.mul[t] : v * g_fog_test.mul[t];
        }
    }
    static float logged = -1.0f;
    if (k != logged) {
        host_log("graphics: fog x%g over %u blocks", k, count);
        logged = k;
    }
    return 0;
}

void free_exec_page(void* page) {
#if defined(_WIN32)
    VirtualFree(page, 0, MEM_RELEASE);
#else
    munmap(page, 0x1000);
#endif
}

// An executable page within a rel32 of `at`, for a stub a jump or call there
// can reach. Null when none is free.
void* alloc_exec_near(std::uint64_t at) {
#if defined(_WIN32)
    // Downwards from `at` and then upwards, a 64 KiB allocation granule at a
    // time, inside the reach of a rel32.
    const std::uint64_t reach = 0x7ff00000ull, base = at & ~0xffffull;
    for (std::uint64_t a = base - 0x10000; a > 0x10000 && base - a < reach; a -= 0x10000)
        if (void* p = VirtualAlloc(reinterpret_cast<void*>(a), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE)) return p;
    for (std::uint64_t a = base + 0x10000; a - base < reach; a += 0x10000)
        if (void* p = VirtualAlloc(reinterpret_cast<void*>(a), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE)) return p;
    return nullptr;
#else
    constexpr int kProt = PROT_READ | PROT_WRITE | PROT_EXEC, kFlags = MAP_PRIVATE | MAP_ANONYMOUS;
    const auto reached = [at](void* page) -> void* {
        if (page == MAP_FAILED) return nullptr;
        const std::int64_t d = static_cast<std::int64_t>(reinterpret_cast<std::uint64_t>(page)) - static_cast<std::int64_t>(at);
        if (d >= INT32_MIN + 0x1000ll && d <= INT32_MAX - 0x1000ll) return page;
        munmap(page, 0x1000);
        return nullptr;
    };
    // The low 2 GiB, which reach the image at its own address. An image that
    // is not there (BBHOST_GUEST_FALLBACK=1) has no page in them: then as on
    // Windows, away from it a step at a time. (A kernel without
    // MAP_FIXED_NOREPLACE takes the address as a hint: `reached` decides.)
    if (void* p = reached(mmap(nullptr, 0x1000, kProt, kFlags | MAP_32BIT, -1, 0))) return p;
    const std::uint64_t reach = 0x7ff00000ull, base = at & ~0xffffull;
    for (std::uint64_t a = base - 0x10000; a > 0x10000 && base - a < reach; a -= 0x10000)
        if (void* p = reached(mmap(reinterpret_cast<void*>(a), 0x1000, kProt, kFlags | MAP_FIXED_NOREPLACE, -1, 0))) return p;
    for (std::uint64_t a = base + 0x10000; a - base < reach; a += 0x10000)
        if (void* p = reached(mmap(reinterpret_cast<void*>(a), 0x1000, kProt, kFlags | MAP_FIXED_NOREPLACE, -1, 0))) return p;
    return nullptr;
#endif
}

// One hook is placed at a time.
std::mutex g_gates_mu;

// The jump by which a function already leads elsewhere, its entry at `p`: the whole one there (a hook's), or the one its
// first instruction, a jump of five bytes, goes to - a gate (engine/entry_jump.h), or the far leg of a function bbhost has
// rewritten (decomp/decomp.cpp). Null where it has none.
std::uint8_t* leads_by(std::uint8_t* p) {
    if (entry_jump::is_jump(p)) return p;
    if (p[0] != 0xe9) return nullptr;
    std::int32_t rel = 0;
    std::memcpy(&rel, p + 1, sizeof(rel));
    std::uint8_t* const to = p + 5 + rel;
    std::uint8_t there[entry_jump::kBytes];
    return host_read_safe(to, there, sizeof(there)) && entry_jump::is_jump(there) ? to : nullptr;
}

// Executable memory at exactly [at, at + n) for a gate: pages where nothing was, or pages an earlier gate brought. Null
// where something else is, or a gate already. Under g_gates_mu.
std::uint8_t* gate_memory(std::uint64_t at, std::size_t n) {
#if defined(_WIN32)
    constexpr std::uint64_t kBlock = 0x10000;  // (an allocation starts at one)
#else
    constexpr std::uint64_t kBlock = 0x1000;
#endif
    static std::vector<std::uint64_t> ours;
    for (std::uint64_t b = at & ~(kBlock - 1); b < at + n; b += kBlock) {
        if (std::find(ours.begin(), ours.end(), b) != ours.end()) continue;
        void* const want = reinterpret_cast<void*>(b);
#if defined(_WIN32)
        if (VirtualAlloc(want, kBlock, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) != want) return nullptr;
#else
        void* const p = mmap(want, kBlock, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (p == MAP_FAILED) return nullptr;
        if (p != want) {  // (a kernel before 4.17 takes the address for a hint)
            munmap(p, kBlock);
            return nullptr;
        }
#endif
        ours.push_back(b);
    }
    auto* const p = reinterpret_cast<std::uint8_t*>(at);
    return std::all_of(p, p + n, [](std::uint8_t b) { return b == 0; }) ? p : nullptr;
}

// A `jmp rel32` (or `call rel32`) at `at` sent through a stub that calls
// `host` with the argument registers and then goes on to `target` - or, when
// host returns nonzero, returns to the call's return address instead (for a
// call: host ran the target itself, around its own work). For a jump the
// stack is as at a function's entry (a tail call).
bool install_jump_hook(ElfImage* image, std::uint64_t at, std::uint64_t target, void* host) {
    if (legacy_cpu_meets(at, 5)) return false;  // a rewritten site there (core/legacy_cpu.h): not a call
    auto* p = static_cast<std::uint8_t*>(guest_ptr(image->mem, at));
    std::int32_t rel = 0;
    std::memcpy(&rel, p + 1, 4);
    if ((p[0] != 0xe9 && p[0] != 0xe8) || at + 5 + static_cast<std::int64_t>(rel) != target) return false;
    void* page = alloc_exec_near(at);
    if (!page) return false;
    const std::uint64_t stub = reinterpret_cast<std::uint64_t>(page);
    const std::int64_t d = static_cast<std::int64_t>(stub) - static_cast<std::int64_t>(at + 5);
    thunk_emit_prologue_stub(static_cast<std::uint8_t*>(page), 0, thunk_wrap(host), target, nullptr, 0);
    const std::uint64_t lo = at & ~0xfffull, hi = (at + 5 + 0xfff) & ~0xfffull;
    if (!guest_protect_rwx(&image->mem, lo, hi - lo)) return false;  // the page stays; it is one
    const std::int32_t to_stub = static_cast<std::int32_t>(d);
    std::memcpy(p + 1, &to_stub, 4);
    guest_protect_rx(&image->mem, lo, hi - lo);
    return true;
}

// ---- Light grid ----------------------------------------------------------------
//
// The deferred renderer's local lights (types 0x65-0x6d) are not drawn once
// each: every frame sub_26a0a30 cuts the light pass's target - its width
// (+0x7c of the pass's camera record) and height (+0x80) plus twice a guard
// band (+0x78) - into tiles of the GraphicsManager's "DynamicLightGridSize"
// (+0x78a8 / +0x78ac, 128 x 128 from its constructor sub_26958d0; the
// manager is at 0x5940dd8), splits the tiles into "Light Grid Div" x by y
// jobs (0x553ae80 / 0x553ae84, 3 and 3 in .data), and each job (sub_26b4660)
// bins every light into each tile it touches (sub_12a4410) and draws the
// tile's lights under the tile's scissor. A light over k tiles is drawn k
// times: a light filling a 1920x1080 frame is 135 draws of the same pixels.
//
// Bigger tiles are the same image - a tile's rect is clamped to the frame
// (0x26a5e3e) - with fewer draws and less binning; the community patches
// "REAL LightGrid 1080p" and "Light Grid Div 1x1" make it one 1920x1080 tile
// in one job. But a tile's lights are shaded as the tile's quad, so a light
// in a frame-sized tile shades the whole frame. Measured (2026-10-03, pinned,
// the frozen seed in Cathedral Ward, 1080p; GPU ms a frame / main-loop work
// ms; the game's own 5.8-5.9 / 12.7-13.1, 454k draws per 300 frames):
//
//   one tile, the frame        6.32-6.40 / 12.2-12.3   363k draws
//   2 x 2 tiles (960x540)      6.14 / 12.1
//   4 x 4 tiles (480x270)      5.98 / 12.5             373k draws
//
// so the tile here is a quarter of the frame on each axis - most of the CPU
// saved, none of the GPU added - and the frame is the larger of the
// presented image (window, or display in fullscreen) and the render size,
// with one job ("Div" 1x1). Written on every view when it changed: the size
// is read each frame (0x26a5d22, 0x26b4cb7) and the bins are allocated per
// frame, so a resize or a new render size takes effect on the next frame.
// Never 0 - it is a divisor (0x26a5d43). BBHOST_LIGHT_GRID=0 keeps the
// game's tiles and jobs; =<N> N tiles a side (1: one tile, the frame); =WxH
// a fixed tile, for measuring.
constexpr std::uint64_t kGraphicsManagerSlot = 0x5940dd8;
constexpr std::uint64_t kLightGridDiv = 0x553ae80;  // x, y
constexpr std::size_t kLightTileW = 0x78a8, kLightTileH = 0x78ac;
const std::uint64_t* g_graphics_manager = nullptr;  // the slot, slid; null when off
const std::uint32_t* g_res_words = nullptr;         // render width, height
std::uint32_t g_tile_fixed[2] = {0, 0};             // BBHOST_LIGHT_GRID=WxH: that tile instead (experiments)
// Tiles a side: 4 - a quarter of the window each way, in one job ("Light
// Grid Div 1x1"); 1 with BBHOST_LIGHT_GRID=window: one tile the window's size,
// Kyo's "REAL LightGrid 1080p" (the constructor's 1920x1080) at whatever size
// the window or display is, each light binned and drawn once (=quarter names
// the default). The picture is the same - a tile only bounds where a light is
// shaded, and its rect is clamped to the frame - but a light in a frame-sized
// tile shades the whole frame. Measured: a Radeon 8060S, 2026-10-08, the
// Hunter's Dream, GPU ms per 300 flips, 4 a side 1,878-2,027 and one tile
// 1,960-2,096; 2026-10-12, Kyo's area uncapped and GPU-bound, Model detail
// Normal, 45 s each: one tile 160.2 fps, 4 a side 159.2, the game's own
// 128x128 tiles in 3x3 jobs (BBHOST_LIGHT_GRID=0) 165.1. 2026-10-14 at the
// Central Yharnam lamp, Uncapped: a Steam Deck at its 6 W limit (GPU-bound)
// one tile 23.3-24.0 fps, 4 a side 25.8-26.2, the game's 25.5-26.3, and the
// same picture (eight frames of each, twice: the pairs across configurations
// differ no more than two runs of one); an RTX 3070 Ti laptop one tile
// 83.0-83.5, 4 a side 90.7-91.5; an RTX 4070 (main-loop-bound) the same fps,
// one tile +10% GPU time. 2026-10-14 (Kyo), the room NVIDIA players drop to
// ~35 fps in (Kyo's save; 1080p, headless, the light pass's GPU ms a frame /
// draws a frame / the command processor's ms a frame, two runs each in
// A-B-C-C-B-A order): one tile 1.45-1.51 / 885, the game's tiles 0.87 / 1162,
// 4 a side 0.83-0.86 / 918 / 6.8, 6 a side 0.74-0.76 / 961 / 6.5-6.7, 8 a side
// 0.73-0.76 / 1020 / 7.3. BBHOST_LIGHT_GRID=<N> sets N tiles a side (=1 or
// =window one tile, =quarter 4).
std::uint32_t g_tiles_per_axis = 4;
// The tile is the GraphicsManager's own, written once by its constructor
// (sub_26958d0: mov dword [rbx+0x78a8], 128 at 0x2695cb6 and [rbx+0x78ac] at
// 0x2695cc0 - Kyo's "REAL LightGrid 1080p" puts 1920 and 1080 there) and
// never by the game again, so bbhost sets it the same way: the constructor's
// immediates at install, the live manager's two words only when the window's
// or display's size changes (light_grid_window, told by the window on a
// resize or fullscreen toggle). Nothing for it runs in a frame.
constexpr std::uint64_t kTileCtorW = 0x2695cb6, kTileCtorH = 0x2695cc0;  // 10 bytes each, the imm32 at +6
constexpr std::uint8_t kTileCtorWas[2][10] = {{0xc7, 0x83, 0xa8, 0x78, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00},
                                              {0xc7, 0x83, 0xac, 0x78, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00}};
GuestMemory g_tile_mem{};
std::uint64_t g_tile_ctor[2] = {0, 0};  // the immediates' addresses, slid (0: not ours to write)
std::mutex g_tile_mu;

// The tile for a frame of fw x fh (the window, the display in fullscreen, or
// the render size headless): the frame over the tiles a side, or a fixed
// tile (BBHOST_LIGHT_GRID=WxH). Written into the constructor's immediates and
// the live manager, under g_tile_mu; nothing happens when they hold it already.
void light_grid_apply(std::uint32_t fw, std::uint32_t fh) {
    if (!fw || !fh) return;
    const std::uint32_t tiles = g_tiles_per_axis;
    std::uint32_t tw = std::clamp<std::uint32_t>((fw + tiles - 1) / tiles, 128u, 16384u);
    std::uint32_t th = std::clamp<std::uint32_t>((fh + tiles - 1) / tiles, 128u, 16384u);
    if (g_tile_fixed[0]) {
        tw = std::clamp<std::uint32_t>(g_tile_fixed[0], 16u, 16384u);
        th = std::clamp<std::uint32_t>(g_tile_fixed[1], 16u, 16384u);
    }
    const std::uint32_t want[2] = {tw, th};
    for (int k = 0; k < 2; ++k) {
        if (!g_tile_ctor[k]) continue;
        auto* imm = static_cast<std::uint32_t*>(guest_ptr(g_tile_mem, g_tile_ctor[k] + 6));
        if (*imm == want[k]) continue;
        const std::uint64_t page = g_tile_ctor[k] & ~0xfffull;
        if (!guest_protect_rwx(&g_tile_mem, page, 0x2000)) continue;
        std::memcpy(imm, &want[k], 4);
        guest_protect_rx(&g_tile_mem, page, 0x2000);
    }
    const std::uint64_t gm = g_graphics_manager ? *g_graphics_manager : 0;
    if (!gm) return;  // not made yet: its constructor writes the size
    auto* tile = reinterpret_cast<std::uint32_t*>(static_cast<std::uintptr_t>(gm + kLightTileW));
    if (tile[0] == tw && tile[1] == th) return;
    static std::atomic<int> logs{0};
    if (logs.fetch_add(1) < 8) host_log("graphics: light grid tile %ux%u -> %ux%u (a %ux%u frame)", tile[0], tile[1], tw, th, fw, fh);
    tile[0] = tw;
    tile[1] = th;
    static_assert(kLightTileH == kLightTileW + 4, "the tile's height follows its width");
}

// The presented image's size (light_grid_window) and the render size the tile
// was last made for, under g_tile_mu.
std::uint32_t g_window_px[2] = {0, 0};
std::uint32_t g_render_px[2] = {0, 0};

// The tile for the larger of the presented image and the render size on each
// side: sized to the window alone, a window a little smaller than the render
// (a 1910x1015 one over 1920x1080, a Linux player's) made the grid 2x2 tiles,
// every light drawn once a tile it touches and each tile's lights a pass of
// their own - ~100 render passes a frame against ~25.
void light_grid_refresh_locked() {
    g_render_px[0] = g_res_words ? g_res_words[0] : 0;
    g_render_px[1] = g_res_words ? g_res_words[1] : 0;
    light_grid_apply(std::max(g_window_px[0], g_render_px[0]), std::max(g_window_px[1], g_render_px[1]));
}

// The window's pixel size, now and whenever it changes (host_window_on_pixels).
void light_grid_window(int w, int h) {
    std::lock_guard<std::mutex> lock(g_tile_mu);
    g_window_px[0] = static_cast<std::uint32_t>(std::max(w, 0));
    g_window_px[1] = static_cast<std::uint32_t>(std::max(h, 0));
    light_grid_refresh_locked();
}

// A view's check that the render size is the one the tile was made for (a
// live resolution change, PC Graphics' Resolution): two words a view.
void light_grid_render_size_tick() {
    if (!g_res_words || (g_res_words[0] == g_render_px[0] && g_res_words[1] == g_render_px[1])) return;
    std::lock_guard<std::mutex> lock(g_tile_mu);
    light_grid_refresh_locked();
}

// Model detail. Every mesh draw (sub_216f9d0, 0x216fc09) picks its level as
// clamp(bias + the model's own distance level, 0, 2), the bias a global
// (0x5987d20) that sub_2141d60 copies every frame from the render manager's
// settings (*(RendMan 0x5940298 + 0x10) + 0x530, the debug menu's "LodLvBias")
// - five other readers take it from there too. So the bias is written at its
// source, where all of them agree: the Model detail setting (Full -2,
// Normal 0, Low 1, Lowest 2), or BBHOST_LOD_BIAS=N for an experiment.
// Measured (2026-10-03, pinned, the frozen seed at the Cathedral Ward
// doors): Lowest -7.5% GPU and 3.5% fewer draws, the relief over the doors
// melted to blobs; Full no measurable cost there.
constexpr std::uint64_t kRendManSlot = 0x5940298;
const std::uint64_t* g_rend_man = nullptr;

// The game makes those settings with every stage it enters (sub_22dc310, the
// debug menu's "REND MAN/STAGEREND": 0x560 bytes, the bias 0) and ends them
// when it leaves it, so the next ones can lie where the last ones lay.
// Counted as they are made: until v0.2.42 their address alone told new ones
// from old, and a place whose settings lay where the last one's had been (27
// of 274 arrivals on the Steam Deck) kept the game's own detail.
constexpr std::uint64_t kStageRendMake = 0x22dc310;
// push rbp; mov rbp, rsp; push r15..r12; push rbx; sub rsp, 0xa8
const std::uint8_t kStageRendMakePrologue[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                               0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0xa8, 0x00, 0x00, 0x00};
std::atomic<std::uint32_t> g_stages_made{0};

GUEST_ABI std::int64_t stage_rend_made_hook(std::uint64_t, const std::uint64_t*) {
    g_stages_made.fetch_add(1, std::memory_order_release);
    return 0;
}

// BBHOST_ONEPASS=1 (a probe): the debug menu's "OnePass CubeShadow" (the
// graphics manager's +0x78b3, copied each frame into the light shadow
// manager's +0x190 at 0x26aff57) held on, and the light shadow manager's
// object and vtable logged once.
void onepass_probe_tick() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_ONEPASS");
        return e && e[0] == '1';
    }();
    if (!on || !g_velocity_slide) return;
    // BBHOST_ONEPASS_AT=<s>: on only from that many seconds after the first frame (an A/B in one run).
    static const double at_s = [] {
        const char* e = std::getenv("BBHOST_ONEPASS_AT");
        return e ? std::atof(e) : 0.0;
    }();
    static const auto t0 = std::chrono::steady_clock::now();
    if (at_s > 0.0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < at_s) return;
    std::uint64_t gm = 0;
    std::memcpy(&gm, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(g_velocity_slide + (kGraphicsManager - kPreferredGuestSlide))), 8);
    if (!gm) return;
    auto* g8 = reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(gm));
    g8[0x78b3] = 1;
    static int logged = 0;
    std::uint64_t lsm = 0;
    std::memcpy(&lsm, g8 + 0x5878, 8);
    if (lsm && logged < 2 && ++logged) {
        const auto* q = reinterpret_cast<const std::uint64_t*>(static_cast<std::uintptr_t>(lsm));
        const std::uint64_t base = g_velocity_slide - kPreferredGuestSlide;
        std::string words;
        for (int k = 0; k < 64; ++k) {
            char b[40];
            const std::uint64_t v = q[k];
            const bool code = v > base && v - base < 0x5400000;
            std::snprintf(b, sizeof b, " %x:%llx%s", k * 8, static_cast<unsigned long long>(code ? v - base : v), code ? "*" : "");
            words += b;
        }
        host_log("graphics: onepass probe: light shadow manager 0x%llx, +0x190 = %u;%s", static_cast<unsigned long long>(lsm),
                 reinterpret_cast<const std::uint8_t*>(q)[0x190], words.c_str());
    }
}

// Written when the setting changes or a stage's settings are made, not held
// every frame: the debug menu's LodLvBias changes it in between and keeps it.
void lod_bias_tick() {
    if (!g_rend_man || !*g_rend_man) return;
    const int want = g_lod_bias.load(std::memory_order_relaxed);
    const std::uint64_t settings = *reinterpret_cast<const std::uint64_t*>(static_cast<std::uintptr_t>(*g_rend_man + 0x10));
    if (!settings) return;
    const std::uint32_t stage = g_stages_made.load(std::memory_order_acquire);
    static std::uint64_t applied_at = 0;
    static std::uint32_t applied_stage = 0;
    static int applied = 0;
    if (settings == applied_at && stage == applied_stage && want == applied) return;
    applied_at = settings;
    applied_stage = stage;
    applied = want;
    auto* bias = reinterpret_cast<std::int32_t*>(static_cast<std::uintptr_t>(settings + 0x530));
    if (*bias == want) return;
    host_log("graphics: model detail bias %d -> %d (stage %u)", *bias, want, stage);
    *bias = want;
}

void lod_bias_install(ElfImage* image) {
    g_rend_man = static_cast<const std::uint64_t*>(guest_ptr(image->mem, image->mem.slide + (kRendManSlot - kPreferredGuestSlide)));
    if (const char* e = std::getenv("BBHOST_LOD_BIAS"); e && *e) {
        g_lod_bias.store(std::clamp(std::atoi(e), -2, 2));
        g_lod_bias_env = true;
        host_log("graphics: model detail bias %d (BBHOST_LOD_BIAS)", g_lod_bias.load());
    }
}

// ---- The render jobs' task stealing ---------------------------------------------
//
// "Enable Task Stealing" is the game's own, in its debug menu, and off: the
// GraphicsManager's +0x78bd, which its constructor clears (sub_26958d0: mov
// byte [rbx+0x78bd], 0 at 0x2695cfe), nothing else writes, and each render
// queue is given (0x26b0e1c). Off, a run of draws long enough to be cut becomes
// equal parts, each fixed beforehand to one of the threads that record it. On,
// it is one job in about as many parts, and a thread done early takes half of
// what another still has (src/decomp/gx/render_queue.cpp): the same draws in
// the same order in the frame. What bbhost's own queue does above 60 fps is
// built on it, and it was on in the Performance patch bbhost had built in from
// v0.2.27 to v0.3.1. BBHOST_TASK_STEALING=0: off, as the game has it.
constexpr std::uint64_t kTaskStealingCtor = 0x2695cfe;
void task_stealing_install(ElfImage* image) {
    if (const char* e = std::getenv("BBHOST_TASK_STEALING"); e && e[0] == '0') {
        host_log("graphics: the render jobs' task stealing off, as the game has it (BBHOST_TASK_STEALING=0)");
        return;
    }
    static constexpr std::uint8_t kClears[6] = {0xc6, 0x83, 0xbd, 0x78, 0x00, 0x00};  // and the byte it writes
    const std::uint64_t at = image->mem.slide + (kTaskStealingCtor - kPreferredGuestSlide);
    auto* p = static_cast<std::uint8_t*>(guest_ptr(image->mem, at));
    if (std::memcmp(p, kClears, sizeof kClears) != 0) {
        host_log("graphics: refused, 0x%llx is not where the GraphicsManager's constructor clears its task stealing",
                 static_cast<unsigned long long>(kTaskStealingCtor));
        return;
    }
    if (p[6] == 0) {  // (a player's patch file may have set it)
        if (!guest_protect_rwx(&image->mem, at & ~0xfffull, 0x1000)) {
            host_log("graphics: cannot unprotect the GraphicsManager's constructor; the render jobs' task stealing stays off");
            return;
        }
        p[6] = 1;
        guest_protect_rx(&image->mem, at & ~0xfffull, 0x1000);
    }
    host_log("graphics: the render jobs' task stealing on (the game's own option; BBHOST_TASK_STEALING=0: off)");
}

void light_grid_install(ElfImage* image) {
    if (const char* e = std::getenv("BBHOST_LIGHT_GRID"); e && e[0] == '0') {
        host_log("graphics: light grid as the game has it (BBHOST_LIGHT_GRID=0)");
        return;
    }
    if (const char* e = std::getenv("BBHOST_LIGHT_GRID"); e && std::strcmp(e, "window") == 0) g_tiles_per_axis = 1;
    // =<N>: N tiles a side (1 is one tile the frame's size).
    if (const char* e = std::getenv("BBHOST_LIGHT_GRID"); e && *e >= '1' && *e <= '9' && !std::strchr(e, 'x')) {
        g_tiles_per_axis = static_cast<std::uint32_t>(std::clamp(std::atoi(e), 1, 32));
    }
    if (const char* e = std::getenv("BBHOST_LIGHT_GRID"); e && std::strchr(e, 'x')) {
        g_tile_fixed[0] = static_cast<std::uint32_t>(std::atoi(e));
        g_tile_fixed[1] = static_cast<std::uint32_t>(std::atoi(std::strchr(e, 'x') + 1));
    }
    const auto at = [&](std::uint64_t bn) { return image->mem.slide + (bn - kPreferredGuestSlide); };
    // The game's 3x3, or 1x1 already: a patch list's (Performance Patch v3
    // writes the split and a 1920x1080 tile, and with it applied this
    // refused, so the tile never followed the window - Kyo's log, 2026-10-14).
    auto* div = static_cast<std::uint32_t*>(guest_ptr(image->mem, at(kLightGridDiv)));
    const bool patched = div[0] == 1 && div[1] == 1;
    if (!patched && (div[0] != 3 || div[1] != 3)) {
        host_log("graphics: refused, the light grid's job split at 0x%llx holds %ux%u, not 3x3",
                 static_cast<unsigned long long>(kLightGridDiv), div[0], div[1]);
        return;
    }
    if (!patched && !guest_protect_rw(&image->mem, at(kLightGridDiv) & ~0xfffull, 0x1000)) {
        host_log("graphics: cannot unprotect the light grid's job split");
        return;
    }
    if (!patched) {
        div[0] = 1;
        div[1] = 1;
    }
    g_res_words = static_cast<const std::uint32_t*>(guest_ptr(image->mem, at(0x55289f8)));  // res_width, res_height (below)
    g_graphics_manager = static_cast<const std::uint64_t*>(guest_ptr(image->mem, at(kGraphicsManagerSlot)));
    g_tile_mem = image->mem;
    const std::uint64_t ctor[2] = {at(kTileCtorW), at(kTileCtorH)};
    for (int k = 0; k < 2; ++k) {
        // The instruction with any immediate: a patch list may have put its own size there already.
        if (std::memcmp(guest_ptr(image->mem, ctor[k]), kTileCtorWas[k], 6) == 0) g_tile_ctor[k] = ctor[k];
    }
    if (!g_tile_ctor[0] || !g_tile_ctor[1]) {
        host_log("graphics: the GraphicsManager constructor's 128x128 tile is not at 0x%llx/0x%llx; the size is written into the "
                 "manager alone", static_cast<unsigned long long>(kTileCtorW), static_cast<unsigned long long>(kTileCtorH));
        g_tile_ctor[0] = g_tile_ctor[1] = 0;
    }
    {
        // The render size until the window says otherwise (headless, it stays).
        std::lock_guard<std::mutex> lock(g_tile_mu);
        light_grid_refresh_locked();
    }
    host_window_on_pixels(&light_grid_window);
    host_log("graphics: light grid - one job of %ux%u tiles sized to the larger of the window and the render size, set by the "
             "manager's constructor and again only when either changes (was 3x3 jobs of 128x128 tiles%s; BBHOST_LIGHT_GRID=<N>: N "
             "a side, =1 or =window one tile, =0 the game's)",
             g_tiles_per_axis, g_tiles_per_axis, patched ? "; the split was 1x1 already, a patch's" : "");
}

// The flip during which the scene's view was last drawn, plus one (0: none
// yet): the title, loading screens and movies draw none (engine_scene_view_flip).
std::atomic<std::uint64_t> g_scene_view_flip{0};

GUEST_ABI std::int64_t render_view_hook(std::uint64_t, const std::uint64_t* saved) {
    g_scene_view_flip.store(hle_video_flip_count() + 1, std::memory_order_relaxed);
    camera_tick();
    lod_bias_tick();
    onepass_probe_tick();
    if (g_graphics_manager) light_grid_render_size_tick();
    drawparam_probe(reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(saved[5])),
                    reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(saved[0])));
    if (g_ca_amount) {
        // What the last view copied, logged when it changes: the area's own
        // amount through the mask. 0 with the setting on means this place has
        // none, which is why a test of the setting there shows nothing.
        static float last = -1.0f;
        static std::atomic<int> logs{0};
        const float now = *reinterpret_cast<const volatile float*>(g_ca_amount);
        if (now != last && logs.fetch_add(1) < 16) {
            host_log("graphics: chromatic aberration amount %g", now);
        }
        last = now;
    }
    // SSAO and AA: a renderer's two flags, written once a generation - when
    // the setting changes, or at its first view when the file asks for other
    // than the game's own - and left alone in between, so the debug menu's
    // "Enable SSAO" and "Enable AntiAliasing" (the same bytes) keep what they
    // set. Held every view until 2026-10-14, the PC graphics settings off
    // included, which turned the debug menu's switches back on.
    // (An upscaler starting or stopping: the AA flag given again.)
    const bool took = upscaler_takes_aa();
    if (g_upscaler_took.exchange(took, std::memory_order_relaxed) != took) {
        g_aa_gen.fetch_add(1, std::memory_order_release);
        host_log("graphics: the game's anti-aliasing %s", took ? "off: an upscaler runs and does the anti-aliasing itself"
                                                               : "as its setting says: no upscaler runs");
    }
    const std::uint32_t gen = g_flags_gen.load(std::memory_order_acquire), aa_gen = g_aa_gen.load(std::memory_order_acquire),
                        velocity_gen = g_velocity_gen.load(std::memory_order_acquire);
    if (g_made_any.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(g_made_mu);
        for (const std::uint64_t c : g_made) {
            for (GivenRenderer& e : g_given) {
                if (reinterpret_cast<std::uint64_t>(e.renderer) == c) e = GivenRenderer{};
            }
            g_switches.made(reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(c)));
        }
        g_made.clear();
        g_made_any.store(false, std::memory_order_relaxed);
    }
    auto* r = reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(saved[0]));
    if (r) g_switches.view(r);
    // The velocity map, while an upscaler or frame generation takes motion
    // from it: on every view, whatever turned it off in between - the debug
    // menu's sgScene motion blur switch is the same byte. The upscaler learns
    // which meshes move from its draws (host/upscale_pass.cpp's capture).
    if (r && host_opt_motion_wanted()) {
        std::uint64_t caps = 0;
        std::memcpy(&caps, r + kCapabilities, sizeof(caps));
        if ((caps & kBlurCapability) && !r[kVelocityFlag]) r[kVelocityFlag] = 1;
    }
    if (r && (gen || aa_gen || velocity_gen)) {
        GivenRenderer* g = nullptr;
        for (GivenRenderer& c : g_given) g = c.renderer == r ? &c : g;
        if (!g) {
            g = &g_given[g_given_next++ % 16];
            *g = GivenRenderer{r, ~0u, ~0u, ~0u};
        }
        std::uint64_t caps = 0;
        std::memcpy(&caps, r + kCapabilities, sizeof(caps));
        const std::uint8_t aa = g_aa.load(std::memory_order_relaxed) && !took && (caps & kAaCapability);
        const std::uint8_t velocity = g_velocity.load(std::memory_order_relaxed) && (caps & kBlurCapability);
        if (gen && g->gen != gen) {
            const std::uint8_t ssao = g_ssao.load(std::memory_order_relaxed) && (caps & kSsaoCapability);
            const std::uint8_t camera_blur = g_camera_blur.load(std::memory_order_relaxed) && (caps & kBlurCapability);
            static std::atomic<int> logs{0};
            if (logs.fetch_add(1) < 24) {
                host_log("graphics: renderer %p (capabilities 0x%llx): SSAO %u -> %u, AA %u -> %u, velocity map %u -> %u, camera blur %u -> %u",
                         static_cast<void*>(r), static_cast<unsigned long long>(caps), r[kSsaoFlag], ssao, r[kAaFlag], aa, r[kVelocityFlag],
                         velocity, r[kCameraBlur], camera_blur);
            }
            r[kSsaoFlag] = ssao;
            r[kAaFlag] = aa;
            r[kVelocityFlag] = velocity;
            r[kCameraBlur] = camera_blur;
        } else {
            // An upscaler started or stopped, or the velocity map is read again
            // or no longer, no other setting changed since this renderer's last
            // flags (or none ever did - the rest the game's): that flag alone.
            if (aa_gen && g->aa_gen != aa_gen) r[kAaFlag] = aa;
            if (velocity_gen && g->velocity_gen != velocity_gen) r[kVelocityFlag] = velocity;
        }
        g->gen = gen;
        g->aa_gen = aa_gen;
        g->velocity_gen = velocity_gen;
    }
    return 0;  // and the view renders as it would
}

// ---- The small depths, and maps nobody reads --------------------------------------
//
// sub_125b220(the renderer's +0x24f8, context, pass, 0, the scene's depth)
// records two draws, the scene's depth at half its size and that at half
// again. The scene renderer calls it twice: at pass 0xc for screen space
// reflections, when they are on, and at pass 0x1b, before the velocity map's
// draws, for everything after (0x26ab09c). The second is left out of a view in
// which nobody reads the pair any more (engine/unread_maps.h).
constexpr std::uint64_t kSmallDepthsDraw = 0x125b220;
// push rbp; mov rbp, rsp; push r15..r12; push rbx; sub rsp, 0x28
const std::uint8_t kSmallDepthsPrologue[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41,
                                             0x55, 0x41, 0x54, 0x53, 0x48, 0x83, 0xec, 0x28};
constexpr std::uint32_t kSmallDepthsPass = 0x1b;
constexpr std::size_t kSmallDepths = 0x24f8, kHalfDepth = 0x2520, kQuarterDepth = 0x2578;  // the object, its two textures
constexpr std::size_t kVelocityMaps[2] = {0xcf8, 0xd50};                                   // the map's texture and the spread one's
constexpr std::size_t kOldFocusFlag = 0x2970, kOldBlurFlag = 0x2971;                       // the game's own, before YEBIS's
constexpr std::size_t kWaterView = 0x120, kViewAsked = 0x2a1c, kWaterFlag = 0x2976;        // the waves' pass (0x26aa21b)
constexpr std::size_t kTextureView = 0x48;  // a texture object's shader resource view

// One effect type takes the half-size depth after that (10001,
// "WanderingVision" by its shaders' names; five of the common effects have a
// part of it: 20002, 20050-20052, 20102): it draws its particles into a
// half-size target of its own over that depth (sub_130f8e0). Where one lives
// the pair is drawn: counted as they are made and destroyed. (Six of
// Cainhurst's effects, its falling snow, hold the number as one of a run of
// states' and make none.)
constexpr std::uint64_t kHalfEffectMake = 0x12fb560, kHalfEffectEnd = 0x13099c0;
constexpr std::uint64_t kHalfEffectTable = 0x56eb3e0;  // the lea the second's prologue ends with
// push rbp; mov rbp, rsp; push r15..r12; push rbx; push rax
const std::uint8_t kHalfEffectMakePrologue[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x53, 0x50};
// push rbp; mov rbp, rsp; push rbx; push rax; mov rbx, rdi; lea rax, [rip+0x43e1a10]
const std::uint8_t kHalfEffectEndPrologue[] = {0x55, 0x48, 0x89, 0xe5, 0x53, 0x50, 0x48, 0x89,
                                               0xfb, 0x48, 0x8d, 0x05, 0x10, 0x1a, 0x3e, 0x04};
std::atomic<int> g_half_effects{0};

GUEST_ABI std::int64_t half_effect_made_hook(std::uint64_t, const std::uint64_t*) {
    g_half_effects.fetch_add(1, std::memory_order_relaxed);
    static std::atomic<int> logs{0};
    if (logs.fetch_add(1, std::memory_order_relaxed) < 4)
        host_log("graphics: an effect that draws over the half-size depth is made: the small depths are drawn while it lives");
    return 0;
}
GUEST_ABI std::int64_t half_effect_ended_hook(std::uint64_t, const std::uint64_t*) {
    g_half_effects.fetch_sub(1, std::memory_order_relaxed);
    return 0;
}

struct UnreadCounts {
    std::atomic<std::uint64_t> views{0}, map{0}, depths{0};  // the views recorded, and those that leave either out
    std::atomic<std::uint64_t> draws{0}, reads{0};           // compare: the draws looked at, and those that read one all the same
};
UnreadCounts g_unread;

// BBHOST_UNREAD_MAPS=compare: the images that would have been left out, each
// with the resource it is (the game gives a freed one's memory to another) and
// the flips it has been unread since and was last noted at. The command
// processor draws a frame some flips after it is recorded, so a draw counts
// once its image has been unread that long.
constexpr std::uint64_t kUnreadLagFlips = 8;
struct UnreadImage {
    std::uint64_t memory = 0, bytes = 0, gen = 0, since = 0, last = 0;
};
std::mutex g_unread_mu;
std::vector<UnreadImage> g_unread_images;  // under g_unread_mu

void unread_note(const std::uint8_t* r, std::size_t texture, bool unread) {
    std::uint64_t t = 0, view = 0;
    std::memcpy(&t, r + texture, 8);
    if (t) std::memcpy(&view, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(t + kTextureView)), 8);
    GxResourceInfo info;
    if (!view || !gx_view_resource(view, &info) || !info.memory) return;
    const std::uint64_t now = hle_video_flip_count();
    std::lock_guard<std::mutex> lk(g_unread_mu);
    std::erase_if(g_unread_images, [&](const UnreadImage& u) {
        return u.last + 600 < now || (u.memory == info.memory && (!unread || u.gen != info.gen));
    });
    if (!unread) return;
    for (UnreadImage& u : g_unread_images) {
        if (u.memory == info.memory) {
            u.last = now;
            return;
        }
    }
    static std::atomic<int> logs{0};
    if (logs.fetch_add(1) < 8)
        host_log("graphics: unread maps: the image at 0x%llx (the renderer's +0x%zx, %u bytes) would be left out from here",
                 static_cast<unsigned long long>(info.memory), texture, info.bytes);
    g_unread_images.push_back(UnreadImage{info.memory, std::max<std::uint64_t>(info.bytes, 1), info.gen, now, now});
}

GUEST_ABI std::int64_t small_depths_hook(std::uint64_t, const std::uint64_t* saved) {
    if (static_cast<std::uint32_t>(saved[3]) != kSmallDepthsPass) return 0;
    const int mode = unread_maps_mode();
    const auto* r = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(saved[5] - kSmallDepths));
    std::uint64_t caps = 0, water = 0;
    std::memcpy(&caps, r + kCapabilities, sizeof(caps));
    std::memcpy(&water, r + kWaterView, sizeof(water));
    unread_maps::Readers who;
    who.velocity = r[kVelocityFlag] && (mode == unread_maps::kLeftOut || g_map_read.load(std::memory_order_relaxed));
    who.reflections = r[renderer_switches::kPlaces[renderer_switches::kReflections].at] != 0;
    who.old_blurs = r[kOldFocusFlag] || r[kOldBlurFlag];
    who.water = water && !live_resolution_water_wave_full() && reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(water))[kViewAsked] &&
                r[kWaterFlag];
    who.effects = g_half_effects.load(std::memory_order_relaxed) > 0;
    const bool map = (caps & kBlurCapability) && !who.velocity, depths = !unread_maps::small_depths_read(who);
    g_unread.views.fetch_add(1, std::memory_order_relaxed);
    if (map) g_unread.map.fetch_add(1, std::memory_order_relaxed);
    if (depths) g_unread.depths.fetch_add(1, std::memory_order_relaxed);
    if (mode == unread_maps::kCompare) {
        for (const std::size_t t : kVelocityMaps) unread_note(r, t, map);
        unread_note(r, kHalfDepth, depths);
        unread_note(r, kQuarterDepth, depths);
        return 0;
    }
    return depths ? 1 : 0;
}

}  // namespace

bool unread_maps_comparing() {
    static const bool on = unread_maps_mode() == unread_maps::kCompare;
    return on;
}

void unread_maps_draw(const char* pipeline, const std::uint64_t* colors, int ncolors, std::uint64_t depth, const std::uint64_t* sampled,
                      std::size_t nsampled) {
    scene_copy::drawn(pipeline, sampled, nsampled);
    g_unread.draws.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_unread_mu);
    if (g_unread_images.empty()) return;
    const std::uint64_t now = hle_video_flip_count();
    const auto unread = [&](std::uint64_t at) -> const UnreadImage* {
        for (const UnreadImage& u : g_unread_images) {
            if (at < u.memory || at >= u.memory + u.bytes) continue;
            GxResourceInfo info;
            return gx_resource_at(at, 1, &info) && info.gen == u.gen ? &u : nullptr;
        }
        return nullptr;
    };
    // What draws into one of them - a colour target, or a depth target with no
    // colour written beside it, as the pass that makes the small depths - is
    // left out with it.
    bool any_color = false;
    for (int i = 0; i < ncolors; ++i) {
        if (!colors[i]) continue;
        any_color = true;
        if (unread(colors[i])) return;
    }
    const UnreadImage* at_depth = depth ? unread(depth) : nullptr;
    if (at_depth && !any_color) return;
    const UnreadImage* read = at_depth;
    for (std::size_t i = 0; i < nsampled && !read; ++i) read = unread(sampled[i]);
    if (!read || read->since + kUnreadLagFlips > now) return;
    if (g_unread.reads.fetch_add(1, std::memory_order_relaxed) < 16)
        host_log("graphics: unread maps: %s reads the image at 0x%llx as %s at flip %llu, unread since flip %llu", pipeline,
                 static_cast<unsigned long long>(read->memory), read == at_depth ? "its depth" : "a texture",
                 static_cast<unsigned long long>(now), static_cast<unsigned long long>(read->since));
}

std::string unread_maps_report() {
    const std::uint64_t views = g_unread.views.load(std::memory_order_relaxed);
    if (!views) return {};
    char buf[320];
    const bool compare = unread_maps_comparing();
    int n = std::snprintf(buf, sizeof(buf), "unread maps (BBHOST_UNREAD_MAPS=%s): %llu views, the velocity map %s %llu of them and the small depths %s %llu",
                          compare ? "compare" : "1", static_cast<unsigned long long>(views), compare ? "unread in" : "left out of",
                          static_cast<unsigned long long>(g_unread.map.load(std::memory_order_relaxed)), compare ? "in" : "of",
                          static_cast<unsigned long long>(g_unread.depths.load(std::memory_order_relaxed)));
    if (compare && n > 0 && static_cast<std::size_t>(n) < sizeof(buf))
        std::snprintf(buf + n, sizeof(buf) - n, "; of %llu draws, reading one of them there %llu",
                      static_cast<unsigned long long>(g_unread.draws.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(g_unread.reads.load(std::memory_order_relaxed)));
    return buf;
}

void graphics_scene_context_made(std::uint64_t ctx) {
    std::lock_guard<std::mutex> lk(g_made_mu);
    if (g_made.size() < 64) g_made.push_back(ctx);
    g_made_any.store(true, std::memory_order_release);
}

namespace {

std::atomic<bool> g_game_runs{false};  // engine_game_runs: the game's threads are there from here on

// A jump at a function's entry to a prologue stub (core/thunk.h) that calls
// `host` with its argument registers, then runs the `n` bytes it displaced.
// `exec`/`m`: the bytes the stub runs in place of the displaced prologue when
// it cannot run them verbatim (a rip-relative lea rewritten as a movabs of the
// slid address); null runs the prologue itself.
// Whether the bytes hold an instruction core/legacy_cpu.h rewrites.
bool has_legacy_insn(const std::uint8_t* code, std::size_t n) {
    for (std::size_t i = 0; i < n;) {
        LegacyInsn li;
        if (legacy_decode(code + i, n - i, &li)) return true;
        const X86Insn x = x86_decode(code + i, n - i);
        if (!x.len) return false;
        i += x.len;
    }
    return false;
}

bool install_prologue_hook(ElfImage* image, std::uint64_t at, const std::uint8_t* prologue, std::size_t n,
                           void* host, std::uint64_t id = 0, const std::uint8_t* exec = nullptr, std::size_t m = 0,
                           bool keep_rax = false, bool site = false) {
    auto* p = static_cast<std::uint8_t*>(guest_ptr(image->mem, at));
    // The bytes as the game has them (a site rewritten for an older processor,
    // core/legacy_cpu.h, compares as its own instruction), and none of those
    // sites cut in two by the hook's jump.
    std::uint8_t have[256];
    if (n < 14 || n > sizeof(have)) return false;
    legacy_cpu_original(at, n, have);
    if (std::memcmp(have, prologue, n) != 0) return false;
    if (legacy_cpu_meets(at, n) < 0) {
        host_log("hook: 0x%llx's %zu bytes cut a site rewritten for this processor; not hooked",
                 static_cast<unsigned long long>(at - image->mem.slide + kPreferredGuestSlide), n);
        return false;
    }
    // A function hooked before, or one of bbhost's own by now: this hook's stub goes on to where its jump led.
    std::lock_guard<std::mutex> gates(g_gates_mu);
    std::uint8_t* const first = leads_by(p);
    std::uint8_t onward[entry_jump::kBytes];
    if (first) {
        if (g_game_runs.load(std::memory_order_relaxed) && !entry_jump::in_one_line(reinterpret_cast<std::uint64_t>(first))) return false;
        entry_jump::jump(onward, entry_jump::dest_of(first));
        exec = onward;
        m = sizeof(onward);
    } else if (!exec && (prologue[0] == 0xe9 || prologue[0] == 0xeb)) {
        host_log("hook: 0x%llx begins with a jump, which leads elsewhere from the hook's stub; not hooked",
                 static_cast<unsigned long long>(at - image->mem.slide + kPreferredGuestSlide));
        return false;
    }
    if (!exec) {
        exec = prologue;
        m = n;
    }
    // Displaced instructions the processor lacks run as their routines in the stub.
    std::uint8_t expanded[512];
    if (legacy_cpu_on() && has_legacy_insn(exec, m)) {
        const std::size_t k = legacy_relocate(exec, m, at, expanded, 0, sizeof(expanded));
        if (!k) return false;
        exec = expanded;
        m = k;
    }
#if defined(_WIN32)
    void* page = VirtualAlloc(nullptr, 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    const bool placed = page != nullptr;
#else
    void* page = mmap(nullptr, 0x1000, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    const bool placed = page != MAP_FAILED;
#endif
    const std::uint64_t lo = at & ~0xfffull, hi = (at + n + 0xfff) & ~0xfffull;
    if (!placed || !guest_protect_rwx(&image->mem, lo, hi - lo)) return false;
    auto* stub = static_cast<std::uint8_t*>(page);
    thunk_emit_prologue_stub(stub, id, thunk_wrap(host), at + n, exec, m, keep_rax, site);
    const std::uint64_t dest = reinterpret_cast<std::uint64_t>(stub);
    if (first) {
        entry_jump::lead_to(first, dest);
        guest_protect_rx(&image->mem, lo, hi - lo);
        return true;
    }
    if (g_game_runs.load(std::memory_order_relaxed)) {
        // The game's threads may be in it: by its first byte alone, where that can be (engine/entry_jump.h).
        const std::uint64_t to = entry_jump::gate_of(p, at);
        std::uint8_t* const gate = to ? gate_memory(to, entry_jump::kBytes) : nullptr;
        host_log("hook: 0x%llx hooked while the game runs%s", static_cast<unsigned long long>(at - image->mem.slide + kPreferredGuestSlide),
                 gate ? ", by its first byte" : " (the whole jump)");
        if (gate) {
            entry_jump::jump(gate, dest);
            entry_jump::write_first_byte(p);
            guest_protect_rx(&image->mem, lo, hi - lo);
            return true;
        }
    }
    legacy_cpu_release(at, n, "a hook");
    entry_jump::write_whole(p, n, dest);
    guest_protect_rx(&image->mem, lo, hi - lo);
    return true;
}

// ---- The scene's copy, for what bends the view (engine/scene_copy.h) -----------------
//
// sub_26b0c70(manager, context, _, renderer, items) runs a view. Its call at
// 0x26b0e42 (sub_12c6f80) records the view's items, on this thread or by jobs
// on GX's workers, and comes back once the last of them is done: behind it, all
// the view draws is known. What they recorded is played at the frame's end.
constexpr std::uint64_t kViewRun = 0x26b0c70;
// push rbp; mov rbp, rsp; push r15..r12; push rbx; sub rsp, 0x3aa8
constexpr std::uint8_t kViewRunPrologue[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                             0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0xa8, 0x3a, 0x00, 0x00};
constexpr std::uint64_t kViewRecorded = 0x26b0e47;
// mov rax, [r12+8]; mov rcx, [r13+0x160]; mov rdx, [r13+0x170]
constexpr std::uint8_t kViewRecordedBytes[] = {0x49, 0x8b, 0x44, 0x24, 0x08, 0x49, 0x8b, 0x8d, 0x60, 0x01,
                                               0x00, 0x00, 0x49, 0x8b, 0x95, 0x70, 0x01, 0x00, 0x00};
constexpr std::uint64_t kSceneRenderer = 0x57b8450;  // the renderer's vtable (its constructor: sub_26c1050)
std::uint64_t g_scene_renderer = 0;                  // and where it is loaded

GUEST_ABI std::int64_t view_run_hook(std::uint64_t, const std::uint64_t* saved) {
    const std::uint64_t renderer = saved[2];  // rcx
    const bool known = renderer && guest_u64(renderer) == g_scene_renderer;
    scene_copy::begin(known ? reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(renderer)) : nullptr);
    return 0;
}

GUEST_ABI std::int64_t view_recorded_hook(std::uint64_t, const std::uint64_t*) {
    scene_copy::recorded();
    return 0;
}

void scene_copy_install(ElfImage* image) {
    const auto at = [&](std::uint64_t bn) { return image->mem.slide + (bn - kPreferredGuestSlide); };
    g_scene_renderer = at(kSceneRenderer);
    const bool end = install_prologue_hook(image, at(kViewRecorded), kViewRecordedBytes, sizeof(kViewRecordedBytes),
                                           reinterpret_cast<void*>(&view_recorded_hook), 0, nullptr, 0, false, true);
    if (end && install_prologue_hook(image, at(kViewRun), kViewRunPrologue, sizeof(kViewRunPrologue), reinterpret_cast<void*>(&view_run_hook)))
        return;
    host_log("graphics: refused, 0x%llx is not %s (or no room for its hook); the scene's copy is made in every view",
             static_cast<unsigned long long>(end ? kViewRun : kViewRecorded), end ? "the prologue of a view's run" : "what follows a view's recording");
}

// The small depths left out where nobody reads them: with the count of the
// effects that do, or not at all.
void small_depths_install(ElfImage* image) {
    const auto at = [&](std::uint64_t bn) { return image->mem.slide + (bn - kPreferredGuestSlide); };
    std::uint8_t end[19];  // the second prologue with its lea as a movabs of the slid address
    std::memcpy(end, kHalfEffectEndPrologue, 9);
    end[9] = 0x48;
    end[10] = 0xb8;
    const std::uint64_t table = at(kHalfEffectTable);
    std::memcpy(end + 11, &table, 8);
    const bool counted = install_prologue_hook(image, at(kHalfEffectMake), kHalfEffectMakePrologue, sizeof(kHalfEffectMakePrologue),
                                               reinterpret_cast<void*>(&half_effect_made_hook)) &&
                         install_prologue_hook(image, at(kHalfEffectEnd), kHalfEffectEndPrologue, sizeof(kHalfEffectEndPrologue),
                                               reinterpret_cast<void*>(&half_effect_ended_hook), 0, end, sizeof(end));
    if (counted && install_prologue_hook(image, at(kSmallDepthsDraw), kSmallDepthsPrologue, sizeof(kSmallDepthsPrologue),
                                         reinterpret_cast<void*>(&small_depths_hook)))
        return;
    host_log("graphics: refused, 0x%llx is not %s prologue (or no room for its hook); the small depths are drawn in every view",
             static_cast<unsigned long long>(counted ? kSmallDepthsDraw : kHalfEffectMake), counted ? "the small depths'" : "the half-size effect's");
}

// ---- The sun shadow's blur, its count among its constants ---------------------------
//
// sub_12af4b0(filter, context, params) softens the sun's shadow over the
// screen: it fills the blur's constants, then draws the blur params +0x18
// times - the area's Blur Count - from one image into the other and back. The
// constants' first vector is {A, B, 0, 0}; the renderer draws the passes by
// tiles (BBHOST_POST_TILES, host/post_tiles.h), one another way than two, and
// has to know how many there are before the first, so the count goes in the
// vector's last word, which the shader does not read. At 0x12af602
//
//   vxorps    xmm0, xmm0, xmm0
//   vmovaps   xmm1, [rbp-0x180]                 {A, B, 0, 0}
//   vinsertps xmm0, xmm1, xmm0, 0x30            the last word: 0
//
// becomes the last two with the count in the zero's place (r14: params).
constexpr std::uint64_t kBlurCount = 0x12af602;
constexpr std::uint8_t kBlurCountBytes[18] = {0xc5, 0xf8, 0x57, 0xc0, 0xc5, 0xf8, 0x28, 0x8d, 0x80,
                                              0xfe, 0xff, 0xff, 0xc4, 0xe3, 0x71, 0x21, 0xc0, 0x30};
constexpr std::uint8_t kBlurCountGiven[18] = {0xc5, 0xf8, 0x28, 0x8d, 0x80, 0xfe, 0xff, 0xff,         // vmovaps xmm1, [rbp-0x180]
                                              0xc4, 0xc3, 0x71, 0x21, 0x46, 0x18, 0x30,               // vinsertps xmm0, xmm1, [r14+0x18], 0x30
                                              0x0f, 0x1f, 0x00};                                      // nop
void blur_count_install(ElfImage* image) {
    const std::uint64_t at = image->mem.slide + (kBlurCount - kPreferredGuestSlide);
    std::uint8_t have[sizeof(kBlurCountBytes)];
    legacy_cpu_original(at, sizeof(have), have);
    if (std::memcmp(have, kBlurCountBytes, sizeof(have)) != 0 || legacy_cpu_meets(at, sizeof(have)) != 0) {
        host_log("graphics: refused, 0x%llx is not where the sun shadow's blur fills its constants; it is drawn whole",
                 static_cast<unsigned long long>(kBlurCount));
        return;
    }
    const std::uint64_t page = at & ~0xfffull;
    if (!guest_protect_rwx(&image->mem, page, 0x1000)) {
        host_log("graphics: cannot unprotect the sun shadow's blur; it is drawn whole");
        return;
    }
    std::memcpy(guest_ptr(image->mem, at), kBlurCountGiven, sizeof(kBlurCountGiven));
    guest_protect_rx(&image->mem, page, 0x1000);
    host_log("graphics: the sun shadow's blur says its count (0x%llx), for its tiles (BBHOST_POST_TILES)", static_cast<unsigned long long>(kBlurCount));
}

void live_install(ElfImage* image) {
    g_slide = image->mem.slide;
    light_grid_install(image);
    lod_bias_install(image);
    task_stealing_install(image);
    const auto at = [&](std::uint64_t bn) { return image->mem.slide + (bn - kPreferredGuestSlide); };
    const std::uint64_t ca = at(kCaCopy);
    {
        auto* v = static_cast<std::uint8_t*>(guest_ptr(image->mem, at(kVelocityCtor)));
        g_velocity_slide = image->mem.slide;
        if (std::memcmp(v, kVelocityCtorBytes, sizeof(kVelocityCtorBytes)) == 0) {
            g_velocity_mem = image->mem;
            g_velocity_ctor = v + 6;
        } else {
            host_log("graphics: 0x%llx is not the graphics manager's motion blur switch; the velocity pass runs with blur off too",
                     static_cast<unsigned long long>(kVelocityCtor));
        }
    }
    if (std::memcmp(guest_ptr(image->mem, ca), kCaCopyBytes, sizeof(kCaCopyBytes)) != 0) {
        host_log("graphics: refused, 0x%llx is not chromatic aberration's copy; it stays on",
                 static_cast<unsigned long long>(kCaCopy));
    } else if (!install_ca_stub(image, ca)) {
        host_log("graphics: cannot place chromatic aberration's stub; it stays on");
    } else {
        g_ca_amount = static_cast<const float*>(guest_ptr(image->mem, at(kCaAmount)));
    }
    if (!install_prologue_hook(image, at(kRenderView), kRenderViewPrologue, sizeof(kRenderViewPrologue),
                               reinterpret_cast<void*>(&render_view_hook))) {
        host_log("graphics: refused, 0x%llx is not the render-view prologue (or no room for its hook); SSAO "
                 "and AA stay on",
                 static_cast<unsigned long long>(kRenderView));
    }
    if (!install_prologue_hook(image, at(kStageRendMake), kStageRendMakePrologue, sizeof(kStageRendMakePrologue),
                               reinterpret_cast<void*>(&stage_rend_made_hook))) {
        host_log("graphics: refused, 0x%llx is not the stage settings' constructor (or no room for its hook); a stage whose "
                 "settings lie where the last one's lay keeps the game's own model detail",
                 static_cast<unsigned long long>(kStageRendMake));
    }
    if (!install_prologue_hook(image, at(kYebisRecord), kYebisRecordPrologue, sizeof(kYebisRecordPrologue),
                               reinterpret_cast<void*>(&yebis_record_hook))) {
        host_log("graphics: refused, 0x%llx is not the YEBIS record's prologue (or no room for its hook); "
                 "bloom, vignette, depth of field and motion blur stay as the area has them",
                 static_cast<unsigned long long>(kYebisRecord));
    } else {
        g_post_block = static_cast<std::uint8_t*>(guest_ptr(image->mem, at(kPostBlock)));
    }
    if (!install_prologue_hook(image, at(kDofLevels), kDofLevelsPrologue, sizeof(kDofLevelsPrologue),
                               reinterpret_cast<void*>(&dof_levels_hook))) {
        host_log("graphics: refused, 0x%llx is not the depth of field levels' prologue (or no room for its hook); its blend "
                 "stays as the size has it",
                 static_cast<unsigned long long>(kDofLevels));
    }
    if (!install_prologue_hook(image, at(kSsaoDraw), kSsaoDrawPrologue, sizeof(kSsaoDrawPrologue),
                               reinterpret_cast<void*>(&ssao_draw_hook))) {
        host_log("graphics: refused, 0x%llx is not the SSAO draw's prologue (or no room for its hook); "
                 "AO strength stays as the area has it",
                 static_cast<unsigned long long>(kSsaoDraw));
    }
    if (unread_maps_mode() != unread_maps::kDrawn) {
        small_depths_install(image);
        scene_copy_install(image);
    }
    if (post_tiles::mode_of(std::getenv("BBHOST_POST_TILES")) != post_tiles::kWhole) blur_count_install(image);
    if (!install_jump_hook(image, at(kFogUploadJump), at(kTableUpload), reinterpret_cast<void*>(&fog_upload_hook))) {
        host_log("graphics: refused, 0x%llx is not the fog table's jump to its upload (or no room for a stub); "
                 "fog stays as the area has it",
                 static_cast<unsigned long long>(kFogUploadJump));
    }
    if (!install_prologue_hook(image, at(kShadowSetup), kShadowSetupPrologue, sizeof(kShadowSetupPrologue),
                               reinterpret_cast<void*>(&shadow_setup_hook))) {
        host_log("graphics: refused, 0x%llx is not the shadow setup's prologue (or no room for its hook); "
                 "shadow distance stays as the area has it",
                 static_cast<unsigned long long>(kShadowSetup));
    }
    host_settings_listen(&settings_changed);  // and at once with the settings as they are
    host_log("graphics: SSAO, anti-aliasing and motion blur's pass are written when they change (the debug menu's "
             "switches over the same bytes keep theirs in between); AO strength, bloom, vignette, saturation, fog and "
             "shadow distance follow their settings every view; chromatic aberration through its mask%s",
             g_ca_mask ? "" : " (not this run: its stub could not be placed)");
}

// The rest of the flag block, for probing.
//
// The constructor writes **seven** adjacent bools, not four, and it writes
// them with three different stores, so their immediates are not contiguous:
//
//   26c2532  c6 83 6e 29 00 00 01            mov byte  [rbx+0x296e], 1
//   26c2539  66 c7 83 6c 29 00 00 01 01      mov word  [rbx+0x296c], 0x0101
//   26c2542  c7 83 68 29 00 00 01 01 01 01   mov dword [rbx+0x2968], 0x01010101
//
// Reading the four bytes after 0x26c254b as more flags is reading the next
// instruction (`48 c7 83 77 29 ...`), which is what a first pass at this did:
// three probe runs refused with "holds 72/199/131, not 1" and quietly measured
// stock against stock. So the probe is addressed by **field offset** and the
// mapping lives here, where it can be checked against the disassembly above.
struct Flag {
    std::uint16_t field;   // +0x29xx on the object
    std::uint64_t at;      // the immediate byte in the constructor
    const char* what;      // "" when nothing names it
};
const Flag kFlags[] = {
    {0x2968, 0x26c2548, "SSAO"},
    {0x2969, 0x26c2549, "motion blur"},
    {0x296a, 0x26c254a, "anti-aliasing"},
    {0x296b, 0x26c254b, ""},
    {0x296c, 0x26c2540, ""},
    {0x296d, 0x26c2541, ""},
    {0x296e, 0x26c2538, ""},
};

// BBHOST_GFX_FLAG=0x296c zeroes one of them. It refuses a field that is not in
// the table and any byte that is not currently 1.
void probe_patch(ElfImage* image) {
    const char* env = std::getenv("BBHOST_GFX_FLAG");
    if (!env || !*env) {
        return;
    }
    const std::uint64_t field = std::strtoull(env, nullptr, 0);
    const Flag* f = nullptr;
    for (const Flag& c : kFlags) {
        if (c.field == field) {
            f = &c;
            break;
        }
    }
    if (!f) {
        host_log("graphics: BBHOST_GFX_FLAG=%s is not one of +0x2968..+0x296e", env);
        return;
    }
    const std::uint64_t at = image->mem.slide + (f->at - kPreferredGuestSlide);
    auto* q = static_cast<std::uint8_t*>(guest_ptr(image->mem, at));
    if (*q != 1) {
        host_log("graphics: refused, the immediate for +0x%llx (0x%llx) holds %u, not 1",
                 static_cast<unsigned long long>(f->field),
                 static_cast<unsigned long long>(f->at), *q);
        return;
    }
    if (!guest_protect_rwx(&image->mem, at & ~0xfffull, 0x1000)) {
        host_log("graphics: cannot unprotect the flag block");
        return;
    }
    *q = 0;
    guest_protect_rx(&image->mem, at & ~0xfffull, 0x1000);
    host_log("graphics: probe - +0x%llx (%s, immediate at 0x%llx) forced to 0",
             static_cast<unsigned long long>(f->field), f->what[0] ? f->what : "unnamed",
             static_cast<unsigned long long>(f->at));
}

// The render resolution, which is two int32s in .data.
//
//   0x55289f8  res_width   0x780 (1920)
//   0x55289fc  res_height  0x438 (1080)
//
// Fifty-odd sites read them, nearly every one as `lea rax, [rip+res_width];
// mov eax, [rax]`. The game writes them once, at start: SprjInitStuff
// (0x241786e) stores back what a SystemProperties lookup returns - its
// default is the current value - and derives the UI scale and the window
// size (0x59404d8/dc) from them, so a value written here before it runs is
// the one the game keeps (two setters, sub_2417700 and sub_219e850, have no
// callers). So they are a size the build put in .data rather than a mode the
// game negotiates. The
// shadPS4 resolution patches rewrite each of those reads into a `mov eax,
// imm32`, which is how they give different passes different sizes (their
// "Optimal 1080p" runs the globals at 160x90 and pins the main renders to
// 1920x1080). Changing the two words instead scales every pass together,
// which is one 8-byte data write and no code patched at all.
//
// Chosen on the PC Graphics row, or by BBHOST_RES=WxH for an A/B run.
constexpr std::uint64_t kResWidth = 0x55289f8, kResHeight = 0x55289fc;

// The Scaleform stage stays 1920x1080 whatever the render size: SprjInitStuff
// derives the UI scale (0x59404d0/d4 = res/1920, res/1080) from the two words
// above and the menus draw through it. Nine reads of the words are not render
// passes but stage-space users, and they go wrong the moment the words change:
//
//   sub_1a439b0  0x1a44357/65  floating plates over other players: clip xy
//                              times (res_width, res_height) is the plate's
//                              stage position, so at 720p a cooperator's name
//                              and HP landed two thirds of the way to the
//                              top-left corner
//   sub_1a448f0  0x1a44c55/63  the same projection for the enemy gauges
//   sub_1a44cf0  0x1a452c7/d5  and for the lock-on marker
//   sub_1ffb2a0  0x1ffd491/d1  "is the plate on screen": 0 <= x < res_width
//   sub_19e7ce0  0x19e83af     a cursor placed relative to res_width / 2
//   sub_1a54d80  0x1a54df6/e1c "F20_open_eneny_HP": the enemy gauge is shown
//                0x1a55611/28  only when 0 <= its stage position < res, and
//                              placed in a res-sized rect
//   sub_1ab3320  0x1ab3372/98  "F20_LockCursor": the lock-on marker the same,
//                              its position written by sub_1a44cf0 above in
//                              stage space - so at 1280x720 a marker past
//                              x 1280 or y 720 was hidden
//
// Each is `lea rax, [rip+res_width]; mov eax, [rax]` (9 bytes) - one, the
// lock cursor's width, the same through rcx - and becomes `mov eax, 1920`
// (or 1080; `mov ecx` for that one) and a 4-byte nop. The shadPS4 community
// patches pin the first nine (facts from Bloodborne.xml, "proper lock-on/
// enemy/ally hp bar coordinates"), which is how they were confirmed; the
// last six turned up reading that list's "Optimal 1080p" (2026-10-03,
// docs/modding.md), which does not pin them either.
struct StageSite {
    std::uint64_t at;
    std::uint64_t reads;  // res_width or res_height
    std::uint32_t value;
    bool rcx = false;     // lea rcx / mov ecx, [rcx]
};
constexpr StageSite kStageSites[] = {
    {0x19e83af, kResWidth, 1920},  {0x1ffd491, kResWidth, 1920},  {0x1ffd4d1, kResHeight, 1080},
    {0x1a44357, kResWidth, 1920},  {0x1a44365, kResHeight, 1080}, {0x1a44c55, kResWidth, 1920},
    {0x1a44c63, kResHeight, 1080}, {0x1a452c7, kResWidth, 1920},  {0x1a452d5, kResHeight, 1080},
    {0x1a54df6, kResWidth, 1920},  {0x1a54e1c, kResHeight, 1080}, {0x1a55611, kResHeight, 1080},
    {0x1a55628, kResWidth, 1920},  {0x1ab3372, kResWidth, 1920, true}, {0x1ab3398, kResHeight, 1080},
};

void ui_stage_pin(ElfImage* image) {
    int done = 0;
    for (const StageSite& site : kStageSites) {
        const std::uint64_t at = image->mem.slide + (site.at - kPreferredGuestSlide);
        auto* p = static_cast<std::uint8_t*>(guest_ptr(image->mem, at));
        // lea rax, [rip+disp32]; mov eax, [rax]
        const std::int32_t disp = static_cast<std::int32_t>(static_cast<std::int64_t>(site.reads) -
                                                            static_cast<std::int64_t>(site.at + 7));
        std::uint8_t want[9] = {0x48, 0x8d, 0x05, 0, 0, 0, 0, 0x8b, 0x00};
        if (site.rcx) {
            want[2] = 0x0d;
            want[8] = 0x09;
        }
        std::memcpy(want + 3, &disp, 4);
        if (std::memcmp(p, want, 9) != 0) {
            host_log("graphics: stage site 0x%llx is not the read expected, left alone",
                     static_cast<unsigned long long>(site.at));
            continue;
        }
        const std::uint64_t lo = at & ~0xfffull, hi = (at + 9 + 0xfff) & ~0xfffull;
        if (!guest_protect_rwx(&image->mem, lo, hi - lo)) {
            host_log("graphics: cannot unprotect the stage site 0x%llx", static_cast<unsigned long long>(site.at));
            continue;
        }
        std::uint8_t code[9] = {0xb8, 0, 0, 0, 0, 0x0f, 0x1f, 0x40, 0x00};  // mov eax, imm32; nop4
        if (site.rcx) code[0] = 0xb9;                                         // mov ecx, imm32
        std::memcpy(p, code, 9);
        std::memcpy(p + 1, &site.value, 4);
        guest_protect_rx(&image->mem, lo, hi - lo);
        ++done;
    }
    host_log("graphics: UI stage pinned to 1920x1080 at %d of %d sites", done,
             static_cast<int>(sizeof(kStageSites) / sizeof(kStageSites[0])));
}

void resolution_patch(ElfImage* image, bool live) {
    int w = 0, h = 0;
    // The game's size: the Resolution, or the window's with a smaller
    // Resolution (the 3D then drawn at the Resolution, render_scale.cpp).
    if (!host_opt_output_size(&w, &h) || (w == 1920 && h == 1080)) {
        // What it shipped with: nothing to write - but the words change
        // under a live resolution change, so the stage readers are pinned.
        if (live) ui_stage_pin(image);
        return;
    }
    // Up to the Resolution setting's widest and tallest entries: three 16:9
    // 4K screens (11520x2160) and 8K (7680x4320).
    if (w < 256 || h < 144 || w > 11520 || h > 4320) {
        host_log("graphics: %dx%d is outside the range this will write", w, h);
        return;
    }
    const std::uint64_t at = image->mem.slide + (kResWidth - kPreferredGuestSlide);
    auto* q = static_cast<std::uint32_t*>(guest_ptr(image->mem, at));
    if (q[0] != 1920 || q[1] != 1080) {
        host_log("graphics: refused, 0x%llx holds %ux%u, not 1920x1080",
                 static_cast<unsigned long long>(kResWidth), q[0], q[1]);
        return;
    }
    if (!guest_protect_rw(&image->mem, at & ~0xfffull, 0x1000)) {
        host_log("graphics: cannot unprotect the resolution");
        return;
    }
    q[0] = static_cast<std::uint32_t>(w);
    q[1] = static_cast<std::uint32_t>(h);
    host_log("graphics: render resolution %dx%d (was 1920x1080)", w, h);
    ui_stage_pin(image);
}

}  // namespace

void engine_game_runs() { g_game_runs.store(true, std::memory_order_relaxed); }

bool engine_prologue_hook(ElfImage* image, std::uint64_t at, const std::uint8_t* prologue, std::size_t n, void* host,
                          std::uint64_t id) {
    return install_prologue_hook(image, at, prologue, n, host, id);
}

bool engine_prologue_hook_exec(ElfImage* image, std::uint64_t at, const std::uint8_t* prologue, std::size_t n,
                               const std::uint8_t* exec, std::size_t m, void* host, std::uint64_t id) {
    return install_prologue_hook(image, at, prologue, n, host, id, exec, m);
}

bool engine_site_hook(ElfImage* image, std::uint64_t at, const std::uint8_t* bytes, std::size_t n, void* host,
                      std::uint64_t id) {
    return install_prologue_hook(image, at, bytes, n, host, id, nullptr, 0, false, true);
}

bool engine_site_hook_rax(ElfImage* image, std::uint64_t at, const std::uint8_t* bytes, std::size_t n, void* host,
                          std::uint64_t id) {
    return install_prologue_hook(image, at, bytes, n, host, id, nullptr, 0, true, true);
}

void* engine_exec_page_near(std::uint64_t at) { return alloc_exec_near(at); }

bool engine_call_site_hook(ElfImage* image, std::uint64_t at, std::uint64_t target, void* host) {
    return install_jump_hook(image, at, target, host);
}

bool engine_prologue_hook_variadic(ElfImage* image, std::uint64_t at, const std::uint8_t* prologue, std::size_t n,
                                   void* host, std::uint64_t id) {
    return install_prologue_hook(image, at, prologue, n, host, id, nullptr, 0, true);
}

std::uint64_t engine_scene_view_flip() { return g_scene_view_flip.load(std::memory_order_relaxed); }

std::string graphics_glare_report() {
    static std::uint64_t last_views = 0, last_skipped = 0;
    const std::uint64_t views = g_glare_views.load(std::memory_order_relaxed);
    const std::uint64_t skipped = g_glare_skipped.load(std::memory_order_relaxed);
    if (views == last_views) return {};
    char buf[224];
    std::snprintf(buf, sizeof(buf),
                  "glare: bloom %d/10; %llu YEBIS views, %llu with a glare luminance above 0, %llu with none (YEBIS's "
                  "no-glare path: its glare passes skipped)",
                  static_cast<int>(g_bloom.load(std::memory_order_relaxed) * 10.0f + 0.5f),
                  static_cast<unsigned long long>(views - last_views),
                  static_cast<unsigned long long>((views - last_views) - (skipped - last_skipped)),
                  static_cast<unsigned long long>(skipped - last_skipped));
    last_views = views;
    last_skipped = skipped;
    return buf;
}

std::uint32_t graphics_look_available() {
    const HostSettings& hs = host_settings_ref();
    std::uint32_t a = kLookAll;
    if (hs.performance_mode || yebis_dof_ready() == 0) a &= ~(kLookDof | kLookDofRange);
    if (hs.performance_mode) a &= ~kLookMotionBlur;
    if (host_opt_motion_rebuilt_bits()) a &= ~kLookMotionBlur;  // what the blur cannot read
    return a;
}

void graphics_look_set(const GraphicsLook& look) {
    GraphicsLook l = look;
    l.set &= kLookAll;
    {
        std::lock_guard<std::mutex> lk(g_look_mu);
        g_look = l;
    }
    g_look_logged.store(l.set == 0);
    g_look_set.store(l.set, std::memory_order_release);
    // Motion blur and depth of field on or off whatever their settings say:
    // apply_look writes the block's switches after the settings' Off has
    // cleared them (kBlurOn, kDofOn). The blur's velocity switch follows here.
    g_blur_look.store(l.set & kLookMotionBlur ? (l.motion_blur ? 1 : 0) : -1, std::memory_order_relaxed);
    blur_update();
}

// Text scale: the hook on FontMap::MapFont (map_font_hook, above).
void text_scale_install(ElfImage* image) {
    const std::uint64_t at = image->mem.slide + (kMapFont - kPreferredGuestSlide);
    if (install_prologue_hook(image, at, kMapFontPrologue, sizeof(kMapFontPrologue), reinterpret_cast<void*>(&map_font_hook))) {
        // Live only with the font-handle set's removal fixed: a change while
        // the game runs makes a second MenuFont_01 handle in the movies made
        // before it (font_set_remove_hook).
        const std::uint64_t rm = image->mem.slide + (kFontSetRemove - kPreferredGuestSlide);
        const bool live = install_prologue_hook(image, rm, kFontSetRemovePrologue, sizeof(kFontSetRemovePrologue),
                                                reinterpret_cast<void*>(&font_set_remove_hook));
        g_text_scale_live.store(live);
        if (live)
            host_log("graphics: text scale %g, live (MenuFont_01's mapping hooked; Scaleform's font-handle set removes the handle it is "
                     "given)",
                     static_cast<double>(g_text_scale.load()));
        else
            host_log("graphics: text scale %g, at each start: 0x%llx is not Scaleform's font-handle removal, which a change while the "
                     "game runs needs",
                     static_cast<double>(g_text_scale.load()), static_cast<unsigned long long>(kFontSetRemove));
        return;
    }
    // No hook: the constant MapFont is called with, read once - the setting
    // applies at the next start.
    const float want = g_text_scale.load();
    host_log("graphics: refused, 0x%llx is not Scaleform's FontMap::MapFont prologue; text scale %g at the next start",
             static_cast<unsigned long long>(kMapFont), static_cast<double>(want));
    if (want == 1.0f) return;
    const std::uint64_t c = image->mem.slide + (kMenuFontScale - kPreferredGuestSlide);
    auto* p = static_cast<float*>(guest_ptr(image->mem, c));
    if (*p != 1.0f) {
        host_log("graphics: text scale %g left as %g (a patch wrote it, or another eboot)", static_cast<double>(want),
                 static_cast<double>(*p));
        return;
    }
    guest_protect_rwx(&image->mem, c & ~0xfffull, 0x1000);
    *p = want;
    guest_protect_rx(&image->mem, c & ~0xfffull, 0x1000);
}

void graphics_patch_install(ElfImage* image) {
    resolution_patch(image, live_resolution_install(image));
    text_scale_install(image);
    menu_memory_install(image);
    frame_rate_install(image);
    camera_install(image);
    fmod_probe_install(image);
    fmod_ring_install(image);
    sf_text_layout_install(image);
    hud_layout_install(image);
    sf_heap_probe_install(image);
    facegen_jobs_install(image);
    probe_patch(image);
    live_install(image);
    shadow_cadence_install(image);
}
