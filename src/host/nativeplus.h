// SPDX-FileCopyrightText: Copyright 2026 LRF17 (Native+ HDR)
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Native+ HDR (docs/nativeplus.md), the Lantern Engine Native+ HDR mod on bbhost: the game's scene
// tone mapped to the display's peak in its own final composite, by Vanilla+ (souperman9's, from
// his RenoDX Bloodborne mod) or PsychoV (RenoDX's PsychoV-30), and a 16-bit chain from there to
// the screen, presented in HDR10 or scRGB.
//
// - The chain: the game draws its post-composite image in 8 bits, clipped at white. The targets of
//   the composite, of the passes after it (its copies, the glow's addition, DLAA, the color table)
//   and the display buffers become RGBA16F (chain_format), so the light above white reaches the
//   presenter. A target joins the chain from the draw after the one that showed it is part of it.
// - The composite: right after the game's draw of one of its 1380 composite variants
//   (nativeplus_variants.h), a second draw with the same inputs adds the HDR part to the game's
//   (shaders/nativeplus/np_composite.frag): composite_stage builds it on the game shader's own
//   interface, so it draws with the game's pipeline layout and bound descriptors.
// - The color table, the display copy and the glow's source copy are Native+'s own shaders on
//   the game's interface (replacement_stage); the glow's addition takes the menu's Bloom as its
//   blend constant (glow_add).
// - The HUD: its share of each pixel's light is told against a copy of the frame taken just
//   before the game's first Scaleform draw, in a pass beside the display copy, into an image of
//   the display buffer's own (render.cpp, np_share_record_locked); the presenter reads it with
//   the picture and shows that share at HUD Brightness (host/nativeplus_present.h).
// - The settings are Lantern Native+'s, with the same keys and presets (nativeplus.ini beside
//   the options file); the shaders read the live ones from a buffer of the host's
//   (gpu_settings_address).
#pragma once

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gcn {
struct TranslateResult;
}

namespace nativeplus {

// ---- Settings (Lantern Native+'s, nativeplus.ini) ----

// hdr_tonemapper: 5 Vanilla+ (the default) or 4 PsychoV; 7, Lantern 0.9.38.2's PsychoV, reads as
// PsychoV with Vanilla+ Highlights and Hue Correction at 100 %; any other value as Vanilla+.
inline constexpr int kToneMapperPsychoV = 4;
inline constexpr int kToneMapperVanillaPlus = 5;
inline constexpr int kToneMapperPsychoVPlus = 7;
inline constexpr float kPaperWhiteDefault = 203.0f, kPaperWhiteMin = 10.0f, kPaperWhiteMax = 500.0f;
inline constexpr float kPeakDefault = 1000.0f, kPeakMin = 10.0f, kPeakMax = 4000.0f;
inline constexpr float kPeakSliderMin = 200.0f;  // the menu's lowest Peak Brightness
inline constexpr float kUiNitsDefault = 203.0f, kUiNitsMin = 20.0f, kUiNitsMax = 500.0f;
inline constexpr float kHighlightBoostMin = 1.0f, kHighlightBoostMax = 3.0f;
inline constexpr int kPresetCount = 4;  // Off and three of the player's
enum Output : int { OutputHdr10 = 1, OutputScRgb = 2 };
enum Compare : int { CompareHdr = 0, CompareSdr = 1 };

struct Values {
    // HDR output (restart): Native+ on, and the swapchain's encoding.
    std::atomic<bool> hdr{false};
    std::atomic<int> hdr_output{OutputHdr10};
    std::atomic<float> hdr_paper_white{kPaperWhiteDefault};  // Game Brightness
    std::atomic<float> hdr_peak{kPeakDefault};
    std::atomic<bool> hdr_peak_auto{true};       // the display's peak when it reports one
    std::atomic<float> hdr_display_peak{0.0f};   // what the display reports (DXGI), 0: nothing
    std::atomic<float> hdr_ui_nits{kUiNitsDefault};
    std::atomic<float> hdr_highlight_boost{kHighlightBoostMin};  // Vanilla+: 1 the scene's own light, to 3
    std::atomic<int> hdr_tonemapper{kToneMapperVanillaPlus};
    std::atomic<float> hdr_exposure{1.0f};
    std::atomic<float> hdr_contrast{50.0f};
    std::atomic<float> hdr_grade_highlights{50.0f};
    std::atomic<float> hdr_shadows{50.0f};
    std::atomic<float> hdr_saturation{50.0f};
    std::atomic<float> hdr_hue_correction{0.0f};    // PsychoV, 0..100 %
    std::atomic<float> hdr_vplus_highlights{0.0f};  // PsychoV, 0..100 %
    std::atomic<float> hdr_vplus_shadows{0.0f};     // PsychoV, 0..100 %
    std::atomic<bool> hdr_vplus_shadows_deeper{false};
    std::atomic<float> hdr_bloom{50.0f};          // 0..100, 50 the game's
    std::atomic<float> hdr_scene_grading{100.0f}; // the game's color table, 0..100 %
    std::atomic<float> hdr_black_floor{0.0f};     // nits of the game's black taken down to 0 (0..2)
    std::atomic<int> hdr16_compare{CompareHdr};   // not saved: F9 with the menu closed cycles it
    std::atomic<int> hdr_preset{1};               // 0 Off (the game's own look), 1..3 the player's
    std::atomic<int> hdr_settings_mode{0};        // the menu's Simple, Intermediate, Advanced
    std::atomic<bool> live{false};                // set by the presenter: the frame shown is Native+'s
    bool startup_hdr = false;                     // `hdr` as the game started
};

Values& settings();
// Reads nativeplus.ini (beside the options file; BBHOST_NATIVEPLUS_INI names another). Once, at
// the start, before the window: whether Native+ runs is decided here (`hdr`, BBHOST_HDR=0|1 wins).
void load();
// Writes the file: the settings, and the selected preset's as that preset's.
void save();
void select_preset(int preset);
void reset_preset();  // the selected preset's settings back to their defaults
float default_peak_nits();
float peak_nits();  // the display's (hdr_peak_auto) or hdr_peak, kPeakMin..kPeakMax
float hue_correction_percent();
float vplus_highlights_percent();
float vplus_shadows_percent();
// The game's own look in the chain (preset Off, or Compare on SDR).
bool game_look();

// ---- Whether Native+ runs ----

// Asked for at the start (settings' hdr as the game started).
bool wanted();
// Running: asked for, and the presenter's swapchain is HDR10 or scRGB (set_output, before the
// first frame). Fixed for the run from the first draw it answers.
bool on();
void set_output(bool hdr_swapchain);

// ---- The game shaders it acts on (by program hash, the GX name) ----

enum class Pass {
    None,
    Composite,     // one of the 1380 standard variants
    ColorGrading,  // ed4c7668: replaced
    DisplayCopy,   // 38d65b32: replaced
    GlowSource,    // 57f3b8c2 EmissiveToGlowPS: replaced (clamped copy)
    GlowAdd,       // 8c08444c Sample13WeightforGlow: the menu's Bloom as its blend constant
    Copy,          // f7229091 PointSampleColor1: its target joins the chain
    Dlaa,          // da1faca9: its target joins the chain
};
Pass pass_of(std::uint32_t ps_hash);
// A program name's hash ("ed4c7668", "ColorGrading.ppo@ed4c7668"): its last eight hex digits.
std::uint32_t hash_of_name(const std::string& name);

// A replacement pixel stage, made once per game stage and kept for the run: its module and the
// translation it stands in for (the game's own bindings; spirv is Native+'s).
struct Stage {
    std::shared_ptr<const gcn::TranslateResult> meta;
    VkShaderModule module = VK_NULL_HANDLE;
};
// The color table, display copy or glow source in place of the game's pixel stage `game`
// (cb_set: the set its constant buffers are bound in, 2 when they are pushed). Null: keep the
// game's (another interface; logged once).
Stage replacement_stage(Pass pass, std::uint32_t ps_hash, const gcn::TranslateResult& game, std::uint32_t cb_set);
// The composite variant's HDR draw's fragment stage, on the game stage's interface. Null: none.
Stage composite_stage(std::uint32_t ps_hash, const gcn::TranslateResult& game, std::uint32_t cb_set);
// The HDR draw's blend: the HDR part added to the target's colour, alpha untouched.
VkPipelineColorBlendAttachmentState delta_blend();
// The glow's addition: a blend that takes the constant as its source factor (Lantern's scaled
// glow); false to keep the game's.
bool glow_add_blend(VkPipelineColorBlendAttachmentState& blend);
// The blend constant the glow's addition draws with (the menu's Bloom over 50; 1: the game's).
float glow_add_constant();
// Whether the composite's HDR draw is recorded (not in the game's own look).
bool delta_wanted();

// ---- The 16-bit chain ----

inline constexpr VkFormat kChainFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
// A draw's colour target 0 with the pixel shader `ps_hash`: the composite's and the chain passes'
// 8-bit targets of the composite's size join the chain. True when it newly joined (the caller's
// target lookups then answer again).
bool note_target(std::uint32_t ps_hash, std::uint64_t base, std::uint32_t width, std::uint32_t height, VkFormat format);
// A copy (image to image) from a chain target: its destination, if 8-bit and of the same size,
// joins the chain from its next lookup. True when it newly joined.
bool note_copy(std::uint64_t src, std::uint64_t dst, std::uint32_t width, std::uint32_t height, VkFormat dst_format);
// The format a colour target at `base` is drawn in: kChainFormat for a chain target in an 8-bit
// RGBA or BGRA format, else `format`.
VkFormat chain_format(std::uint64_t base, std::uint32_t width, std::uint32_t height, VkFormat format);
bool in_chain(std::uint64_t base);

// ---- The settings buffer the game-pass replacements read ----

// Its device address (made on the first call, on the renderer's device); 0 when it cannot be.
VkDeviceAddress gpu_settings_address();
// Writes the current settings into it (the presenter, every frame: a few words).
void gpu_settings_update();

// ---- The HUD's share (render.cpp) ----

// The renderer copies a chain target just before the frame's first Scaleform draw (the HUD,
// menus, subtitles), and beside the display copy draws the HUD's share of each pixel's light -
// what the frame holds beyond that copy (shaders/nativeplus/np_hud_share.frag) - into an R8 image
// that belongs to the display buffer the copy writes: 0 everywhere for a frame with no HUD or no
// scene (a loading screen, the title: the game's own picture at Game Brightness). The share is
// written in the same place of the command stream as the picture, so the two a present reads are
// always one frame's, however far the command processor has recorded ahead of the frame shown
// and whichever of that display buffer's frames the GPU has reached. (Before, a copy was kept a
// frame in a ring and looked up by display buffer when the frame was presented: with the game's
// two display buffers that was the copy of the frame two later as soon as the game had recorded
// it - above 60 fps, where a frame is shown once the GPU has run it and the game goes on at that
// moment, nearly every present - and the HUD was then told against another frame: the lights'
// HDR part went missing wherever the two frames differed, a highlight trailing or jumping off its
// object as the camera moved.)
struct HudShare {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;  // R8_UNORM, in GENERAL, the display image's size
    std::uint32_t width = 0, height = 0;
    // The display copy the share was last recorded with (host_gpu_display_copy_serial), and whether that
    // frame had a HUD told (else the share is 0 everywhere: no scene, or no HUD drawn).
    std::uint64_t serial = 0;
    bool hud = false;
};
// The share of the display buffer at `display_va`, for the image the buffer is now: false when it
// has none yet (before its first display copy as a chain target, or just made again in another
// size - a frame or two shown without the HUD told apart, as the game's picture). Caller holds
// the renderer's lock.
bool hud_share_for_display(std::uint64_t display_va, HudShare& out);

// ---- The HDR page of F10 and of the setup window (host/nativeplus_menu.cpp) ----

// Draws the page into the current ImGui window (the presenter's thread).
void menu_draw();
// The same page in the setup window (host/launcher.cpp), before the game: its status line says
// whether Windows HDR is on for the window's display (`windows_hdr` 1 on, 0 off, -1 not known);
// no Compare (a look at the running game).
void setup_page_draw(int windows_hdr);
// The setup window's Save or Play: nativeplus.ini written when a setting changed, and HDR output
// as the page now has it is this run's (BBHOST_HDR=0|1 still wins): no restart.
void setup_saved();
// Whether a setting changed since the last call (the file is written when the menu closes).
bool menu_take_dirty();
// F8 with the menus closed: Compare between HDR and the game's own SDR picture (not saved).
void toggle_compare();

}  // namespace nativeplus
