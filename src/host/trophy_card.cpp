#include "host/trophy_card.h"

#include "core/trophies.h"
#include "host/launcher_ui.h"

#include "imgui.h"

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <vector>

namespace ui = launcher_ui;

void trophy_card_draw(float w, bool in_game, bool shot) {
    const float scale = ui::scale();
    const TrophyCount c = trophy_count();
    char head[96];
    std::snprintf(head, sizeof head, "TROPHIES");
    ui::card_begin("##trophies", ImVec2(w, 0), head);
    static const char* const kGradeName[5] = {"", "Platinum", "Gold", "Silver", "Bronze"};
    static const ImU32 kGradeCol[5] = {0, IM_COL32(170, 212, 238, 255), IM_COL32(242, 206, 120, 255), IM_COL32(210, 218, 228, 255),
                                       IM_COL32(205, 150, 104, 255)};
    // The count large, the progress bar, then each grade's tally.
    ImGui::PushFont(ui::font_title(), 26.0f);
    ImGui::Text("%d / %d", c.unlocked, c.total);
    ImGui::PopFont();
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, ui::kTextDim);
    ImGui::TextUnformatted(c.unlocked == c.total && c.total ? "every trophy unlocked" : "trophies unlocked");
    ImGui::PopStyleColor();
    ui::progress(c.total ? static_cast<float>(c.unlocked) / static_cast<float>(c.total) : 0.0f, nullptr, 6 * scale);
    for (int g = 1; g <= 4; ++g) {
        if (!c.by_grade_total[g]) continue;
        if (g > 1) ImGui::SameLine(0, 18 * scale);
        ImGui::PushStyleColor(ImGuiCol_Text, kGradeCol[g]);
        ImGui::Text("%s %d/%d", kGradeName[g], c.by_grade_unlocked[g], c.by_grade_total[g]);
        ImGui::PopStyleColor();
    }
    // The setup window's list is open as the page comes up - the trophies have
    // a page of their own, the list is what it is for - and still folds away;
    // F10's page is the list, scrolled with the page.
    static bool open = true;
    if (shot) open = true;
    if (!in_game) ui::disclosure("Every trophy", &open);
    if (open || in_game) {
        const std::vector<TrophyState> all = trophy_states();
        if (in_game) ImGui::Dummy(ImVec2(0, 4 * scale));
        else ImGui::BeginChild("##trophy_list", ImVec2(0, std::min(320.0f * scale, ImGui::GetTextLineHeightWithSpacing() * 2.2f * all.size())), false);
        for (const TrophyState& t : all) {
            const int g = static_cast<int>(t.def->grade);
            const ImVec2 at = ImGui::GetCursorScreenPos();
            const float r = 5.5f * scale, lh = ImGui::GetTextLineHeight();
            const ImVec2 c0(at.x + r + 2 * scale, at.y + lh * 0.55f);
            ImDrawList* dl = ImGui::GetWindowDrawList();
            const ImU32 col = t.unlocked ? kGradeCol[g] : ui::alpha(kGradeCol[g], 70);
            dl->AddQuadFilled(ImVec2(c0.x, c0.y - r), ImVec2(c0.x + r * 0.75f, c0.y), ImVec2(c0.x, c0.y + r), ImVec2(c0.x - r * 0.75f, c0.y), col);
            ImGui::Dummy(ImVec2(2 * r + 6 * scale, lh));
            ImGui::SameLine();
            ImGui::PushStyleColor(ImGuiCol_Text, t.unlocked ? ui::kText : ui::kTextFaint);
            ImGui::TextUnformatted(t.def->name);
            ImGui::PopStyleColor();
            if (t.unlocked && t.when > 0) {
                char date[32];
                const std::time_t tt = static_cast<std::time_t>(t.when);
                std::tm tmv{};
#if defined(_WIN32)
                localtime_s(&tmv, &tt);
#else
                localtime_r(&tt, &tmv);
#endif
                std::strftime(date, sizeof date, "%Y-%m-%d", &tmv);
                ImGui::SameLine();
                ImGui::PushStyleColor(ImGuiCol_Text, ui::kTextFaint);
                ImGui::TextUnformatted(date);
                ImGui::PopStyleColor();
            }
            ImGui::Indent(2 * r + 6 * scale + ImGui::GetStyle().ItemSpacing.x);
            ImGui::PushStyleColor(ImGuiCol_Text, ui::kTextDim);
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(t.def->description);
            ImGui::PopTextWrapPos();
            ImGui::PopStyleColor();
            ImGui::Unindent(2 * r + 6 * scale + ImGui::GetStyle().ItemSpacing.x);
        }
        if (!in_game) ImGui::EndChild();
    }
    // Reset: two presses, the second within five seconds - the setup window's
    // alone (in the game it would race the game's own unlocks).
    if (in_game) {
        ui::card_end();
        return;
    }
    static double armed_at = -100.0;
    const bool armed = ImGui::GetTime() - armed_at < 5.0;
    ImGui::Dummy(ImVec2(0, 2 * scale));
    if (ui::ghost_button(armed ? "Press again to reset every trophy" : "Reset trophies")) {
        if (armed) {
            trophies_reset();
            armed_at = -100.0;
        } else {
            armed_at = ImGui::GetTime();
        }
    }
    ui::tooltip_for_item(nullptr, "Forgets every unlocked trophy: they unlock again as you play. The list before is kept as trophies.toml.bak in the data folder.");
    ui::card_end();
    if (shot) ImGui::SetScrollHereY(1.0f);
}

