// SPDX-FileCopyrightText: Copyright 2026 LRF17 (Native+ HDR)
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Native+ HDR's page of the F10 menu (host/options.cpp) and of the setup window
// (host/launcher.cpp), laid out as Lantern Native+'s in-game menu, itself a RenoDX mod's: HDR
// output (next start), then Preset (Off and three of the player's), Settings Mode, Tone Mapping
// (with Peak, Game and HUD Brightness and Vanilla+'s Highlight Boost),
// Vanilla+ Blend (PsychoV), Color Grading, Effects and, in Advanced, Debug (F10 only). Every
// setting but HDR output applies at once; nativeplus.ini is written when the menu closes, or at
// the setup window's Save or Play (where HDR output applies from Play).

#include "host/nativeplus.h"
#include "host/launcher_ui.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace nativeplus {

namespace {

namespace ui = launcher_ui;

bool g_dirty = false;

float control_width() {
    const float w = ImGui::GetContentRegionAvail().x;
    return std::min(std::round(330 * ui::scale()), w * 0.55f);
}

// A row: its label on the left, the control at the right, `tip` in a bubble over the label.
void row_begin(const char* label, const char* tip) {
    const float w = ImGui::GetContentRegionAvail().x;
    const ImVec2 p = ImGui::GetCursorScreenPos();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    if (tip) ui::tooltip_for_item(label, tip);
    ImGui::SameLine();
    ImGui::SetCursorScreenPos(ImVec2(p.x + w - control_width(), p.y));
}

void rule() {
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float y = at.y - ImGui::GetStyle().ItemSpacing.y * 0.5f + 1;
    ImGui::GetWindowDrawList()->AddLine(ImVec2(at.x, y), ImVec2(at.x + ImGui::GetContentRegionAvail().x, y), ui::alpha(ui::kViolet, 40));
}

// A slider with a reset button beside it (Lantern's SliderReset): back to `reset`.
void slider(const char* label, std::atomic<float>& value, float lo, float hi, float reset, const char* format, const char* tip) {
    ImGui::PushID(label);
    row_begin(label, tip);
    const float cw = control_width();
    const float bw = std::round(64 * ui::scale());
    float v = value.load();
    ImGui::SetNextItemWidth(cw - bw - ImGui::GetStyle().ItemSpacing.x);
    if (ImGui::SliderFloat("##v", &v, lo, hi, format, ImGuiSliderFlags_AlwaysClamp)) {
        value.store(v);
        g_dirty = true;
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(value.load() == reset);
    if (ui::ghost_button("Reset", ImVec2(bw, 0))) {
        value.store(reset);
        g_dirty = true;
    }
    ImGui::EndDisabled();
    ImGui::PopID();
    rule();
}

// Two choices side by side; more in a dropdown (their labels would not fit the row's width).
void choice(const char* label, int* v, const char* const* labels, int n, const char* tip) {
    ImGui::PushID(label);
    row_begin(label, tip);
    if (n > 2) {
        ImGui::SetNextItemWidth(control_width());
        ui::combo("##v", v, labels, n);
    } else {
        ui::segmented("##v", v, labels, n, control_width());
    }
    ImGui::PopID();
    rule();
}

// The page; `setup`: in the setup window, before the game (windows_hdr: 1, 0 or -1 not known).
void draw(bool setup, int windows_hdr) {
    Values& s = settings();
    const float full = ImGui::GetContentRegionAvail().x;

    ui::card_begin("##hdr_output", ImVec2(full, 0), "HDR OUTPUT");
    {
        bool hdr = s.hdr.load();
        if (ui::toggle_row("HDR output", setup ? "Needs Windows HDR on for the display" : "Applies at the next start", &hdr,
                           "Native+ HDR: the game's scene tone mapped to your display's peak (Vanilla+ or PsychoV), a 16-bit "
                           "chain to the screen. Windows HDR must be on for the display (Settings > Display > Use HDR); the "
                           "Windows HDR Calibration app, run once, gives its real peak.")) {
            s.hdr.store(hdr);
            g_dirty = true;
        }
        rule();
        static const char* outputs[] = {"HDR10", "scRGB"};
        int out = s.hdr_output.load() == OutputScRgb ? 1 : 0;
        const int was = out;
        choice("Signal", &out, outputs, 2, "HDR10 (BT.2020, PQ, the default) or scRGB (linear FP16). Applies at the next start.");
        if (out != was) {
            s.hdr_output.store(out == 1 ? OutputScRgb : OutputHdr10);
            g_dirty = true;
        }
        ImGui::AlignTextToFramePadding();
        const ImVec4 warn(1.0f, 0.75f, 0.3f, 1.0f), good(0.45f, 0.9f, 0.45f, 1.0f);
        if (setup) {
            if (!s.hdr.load()) {
                ImGui::TextDisabled("HDR output is off: the game runs in SDR.");
            } else if (windows_hdr == 1) {
                ImGui::TextColored(good, "Windows HDR is on for this display: Native+ HDR starts with the game.");
            } else if (windows_hdr == 0) {
                ImGui::TextColored(warn, "Windows HDR is off for this display: the game runs in SDR (Settings > Display > Use HDR).");
            } else {
                ImGui::TextDisabled("Native+ HDR starts with the game where Windows HDR is on for its display.");
            }
        } else if (s.hdr.load() != s.startup_hdr) {
            ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1.0f), "%s", s.hdr.load() ? "Native+ starts at the next game start." : "Native+ stays on until the game restarts.");
        } else if (!s.startup_hdr) {
            ImGui::TextDisabled("HDR output is off.");
        } else if (!on()) {
            ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1.0f), "Native+: not active (the display offers no HDR: is Windows HDR on?)");
        } else if (s.live.load()) {
            ImGui::TextColored(ImVec4(0.45f, 0.9f, 0.45f, 1.0f), "Native+: active");
        } else {
            ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1.0f), "Native+: not active here (shown in SDR)");
        }
    }
    ui::card_end();
    ImGui::Spacing();

    ui::card_begin("##hdr_native", ImVec2(full, 0), "NATIVE+");
    static const char* presets[] = {"Off", "Preset #1", "Preset #2", "Preset #3"};
    int preset = std::clamp(s.hdr_preset.load(), 0, kPresetCount - 1);
    const int preset_was = preset;
    choice("Preset", &preset, presets, kPresetCount,
           "Off: the game's own SDR look, shown in HDR. Preset #1 to #3: your own settings, each saved on its own; the settings "
           "below change the one selected.");
    if (preset != preset_was) {
        select_preset(preset);
        g_dirty = true;
    }
    static const char* modes[] = {"Simple", "Intermediate", "Advanced"};
    int level = std::clamp(s.hdr_settings_mode.load(), 0, 2);
    const int level_was = level;
    choice("Settings Mode", &level, modes, 3,
           "How many settings the menu shows. Intermediate adds Exposure, Highlights, Shadows and PsychoV's Vanilla+ Blend; "
           "Advanced, Color Grade Strength, Black Floor and Compare. A hidden setting keeps its value.");
    if (level != level_was) {
        s.hdr_settings_mode.store(level);
        g_dirty = true;
    }
    ui::card_end();
    ImGui::Spacing();

    ImGui::BeginDisabled(preset == 0);
    ui::card_begin("##hdr_tone", ImVec2(full, 0), "TONE MAPPING");
    static const char* tonemappers[] = {"Vanilla+", "PsychoV"};
    int tone = s.hdr_tonemapper.load() == kToneMapperPsychoV ? 1 : 0;
    const int tone_was = tone;
    choice("Tone Mapper", &tone, tonemappers, 2,
           "Vanilla+ (by souperman9, from his RenoDX Bloodborne mod): the game's own image up to mid grey, the lights continued "
           "above it and rolled off to your display's peak per color channel. PsychoV: RenoDX's PsychoV-30 on the game's scene "
           "with Vanilla+'s bloom (deeper blacks, softer highlights that keep the most detail near the peak); the Vanilla+ Blend "
           "section (from Intermediate) takes it towards Vanilla+'s brightness, blacks and hues. Live.");
    if (tone != tone_was) {
        s.hdr_tonemapper.store(tone == 1 ? kToneMapperPsychoV : kToneMapperVanillaPlus);
        g_dirty = true;
    }
    {
        // The peak in use (the display's while hdr_peak_auto and it reports one); moving the slider
        // sets it by hand, the reset button goes back to the display's.
        char tip[240];
        const float display_peak = s.hdr_display_peak.load();
        if (display_peak > 0.0f) {
            std::snprintf(tip, sizeof(tip),
                          "The brightest your display can show. Windows reports %.0f nits. Above its real peak nothing more "
                          "shows: Highlight Boost is what brings more of the lights up to it.",
                          display_peak);
        } else {
            std::snprintf(tip, sizeof(tip),
                          "The brightest your display can show (Windows does not report it: 1000 by default). Above its real "
                          "peak nothing more shows.");
        }
        ImGui::PushID("Peak Brightness");
        row_begin("Peak Brightness", tip);
        const float cw = control_width();
        const float bw = std::round(64 * ui::scale());
        float v = peak_nits();
        ImGui::SetNextItemWidth(cw - bw - ImGui::GetStyle().ItemSpacing.x);
        if (ImGui::SliderFloat("##v", &v, kPeakSliderMin, kPeakMax, "%.0f nits", ImGuiSliderFlags_AlwaysClamp)) {
            s.hdr_peak.store(v);
            s.hdr_peak_auto.store(false);
            g_dirty = true;
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(s.hdr_peak_auto.load());
        if (ui::ghost_button("Reset", ImVec2(bw, 0))) {
            s.hdr_peak.store(default_peak_nits());
            s.hdr_peak_auto.store(true);
            g_dirty = true;
        }
        ImGui::EndDisabled();
        ImGui::PopID();
        rule();
    }
    slider("Game Brightness", s.hdr_paper_white, 80.0f, 500.0f, kPaperWhiteDefault, "%.0f nits",
           "Brightness of the game's white: 203 nits by default (the HDR reference white).");
    slider("HUD Brightness", s.hdr_ui_nits, kUiNitsMin, kUiNitsMax, kUiNitsDefault, "%.0f nits",
           "Brightness of the game's HUD and menus' white, whatever Game Brightness: 203 nits by default (RenoDX's UI "
           "Brightness). It dims the HUD's own light evenly; the scene behind see-through panels keeps its brightness.");
    if (tone == 0) {
        slider("Highlight Boost", s.hdr_highlight_boost, kHighlightBoostMin, kHighlightBoostMax, kHighlightBoostMin, "%.2f",
               "Vanilla+: how fast the lights climb towards the peak. 1.00 is the scene's own light; higher brings lamps, fire "
               "and the moon nearer your display's peak. Darks and mid tones do not change.");
    }
    ui::card_end();
    ImGui::Spacing();

    // PsychoV towards Vanilla+ (its highlights, shadows and hues), a section of its own from
    // Intermediate; in Simple the values set stay in effect, as the other hidden settings.
    if (tone == 1 && level >= 1) {
        ui::card_begin("##hdr_blend", ImVec2(full, 0), "VANILLA+ BLEND");
        slider("Vanilla+ Highlights", s.hdr_vplus_highlights, 0.0f, 100.0f, 0.0f, "%.0f %%",
               "PsychoV's highlights from its own curve (0: the most detail near the peak) to Vanilla+'s (100: Vanilla+'s "
               "brightness, the moon and lamps brighter, less detail at the very top), still compressed to your display's peak by "
               "PsychoV-30. Shadows and colors do not change.");
        slider("Vanilla+ Shadows", s.hdr_vplus_shadows, 0.0f, 100.0f, 0.0f, "%.0f %%",
               "PsychoV's shadows from its own curve (0) to the game's own, as Vanilla+'s (100). PsychoV's blacks are deeper than "
               "the game's in some places and lighter in others. Highlights and colors do not change.");
        ImGui::BeginDisabled(s.hdr_vplus_shadows.load() <= 0.0f);
        bool deeper = s.hdr_vplus_shadows_deeper.load();
        if (ui::toggle_row("Keep Deeper Blacks", nullptr, &deeper,
                           "With Vanilla+ Shadows above 0: it only darkens. Where PsychoV's blacks are already deeper than the game's, "
                           "they stay (at 100: the deeper of the two everywhere).")) {
            s.hdr_vplus_shadows_deeper.store(deeper);
            g_dirty = true;
        }
        ImGui::EndDisabled();
        rule();
        slider("Hue Correction", s.hdr_hue_correction, 0.0f, 100.0f, 0.0f, "%.0f %%",
               "How far the colors take Vanilla+'s hues (RenoDX's hue correction): 0 keeps PsychoV-30's own (bright fires more "
               "yellow), 100 Vanilla+'s (fires more orange). Brightness and saturation do not change.");
        ui::card_end();
        ImGui::Spacing();
    }

    ui::card_begin("##hdr_grading", ImVec2(full, 0), "COLOR GRADING");
    // PsychoV: PsychoV-30's own parameters; Vanilla+: RenoDX's user grading. Exposure, Highlights
    // and Shadows from Intermediate, as RenoDX's mods show them.
    static const char* kNeutral = "Neutral at 1.00 and 50. Vanilla+: RenoDX's grading; PsychoV: PsychoV-30's own parameters.";
    if (level >= 1) {
        slider("Exposure", s.hdr_exposure, 0.0f, 2.0f, 1.0f, "%.2f", kNeutral);
        slider("Highlights", s.hdr_grade_highlights, 0.0f, 100.0f, 50.0f, "%.0f", kNeutral);
        slider("Shadows", s.hdr_shadows, 0.0f, 100.0f, 50.0f, "%.0f", kNeutral);
    }
    slider("Contrast", s.hdr_contrast, 0.0f, 100.0f, 50.0f, "%.0f", kNeutral);
    slider("Saturation", s.hdr_saturation, 0.0f, 100.0f, 50.0f, "%.0f", kNeutral);
    if (on()) {
        ImGui::TextDisabled("With Native+, the Graphics page's Bloom and Saturation are left as the game sets them: these are used.");
    }
    // Advanced only: the game's own grading and the black floor.
    if (level >= 2) {
        slider("Color Grade Strength", s.hdr_scene_grading, 0.0f, 100.0f, 100.0f, "%.0f %%",
               "The game's own color grading: 100 is the game's look, 0 the image before it. Some places have none.");
        slider("Black Floor", s.hdr_black_floor, 0.0f, 2.0f, 0.0f, "%.2f nits",
               "Takes the game's darkest greys down to true black (OLED). 0 keeps the game's own blacks; keep the game's Brightness "
               "option at 5.");
    }
    ui::card_end();
    ImGui::Spacing();

    ui::card_begin("##hdr_effects", ImVec2(full, 0), "EFFECTS");
    slider("Bloom", s.hdr_bloom, 0.0f, 100.0f, 50.0f, "%.0f", "The glow around lights: 50 is the game's, 0 removes it.");
    if (ui::ghost_button("Reset all")) {
        reset_preset();
        g_dirty = true;
    }
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled("Puts the selected preset's settings back to their defaults.");
    ui::card_end();
    ImGui::EndDisabled();
    ImGui::Spacing();

    if (level >= 2 && !setup) {
        ui::card_begin("##hdr_debug", ImVec2(full, 0), "DEBUG");
        static const char* compares[] = {"HDR", "SDR (the game's image)"};
        int compare = std::clamp(s.hdr16_compare.load(), 0, 1);
        choice("Compare", &compare, compares, 2,
               "F8 switches it with the menu closed. SDR draws the game's own picture (its own tone curve, at Game Brightness). "
               "Not saved.");
        s.hdr16_compare.store(compare);
        ui::card_end();
        ImGui::Spacing();
    }

    ui::card_begin("##hdr_about", ImVec2(full, 0), "ABOUT");
    ImGui::TextDisabled("Native+ HDR by LRF17.");
    ImGui::TextDisabled("PsychoV-30, hue correction and this menu's layout from RenoDX");
    ImGui::TextDisabled("(github.com/clshortfuse/renodx, Carlos Lopez and contributors, MIT).");
    ImGui::TextDisabled("Tone mapper Vanilla+ by souperman9 (from his RenoDX Bloodborne mod).");
    ui::card_end();
}

}  // namespace

void menu_draw() { draw(false, -1); }

void setup_page_draw(int windows_hdr) { draw(true, windows_hdr); }

bool menu_take_dirty() {
    const bool d = g_dirty;
    g_dirty = false;
    return d;
}

}  // namespace nativeplus
