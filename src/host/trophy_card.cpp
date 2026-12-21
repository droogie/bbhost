#include "host/trophy_card.h"

#include "core/trophies.h"
#include "core/trophy_art.h"
#include "host/launcher_ui.h"

#include "imgui.h"
#include "imgui_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <memory>
#include <vector>

namespace ui = launcher_ui;

namespace {

// The pictures as a texture of the current ImGui context - the setup window's
// or the in-game menu's, one after the other in a run that has both - made
// again when another game folder's are read. Null while there are none.
ImTextureData* art_texture(const std::shared_ptr<const trophy_art::Atlas>& art) {
    static ImTextureData* tex = nullptr;
    static std::shared_ptr<const trophy_art::Atlas> in_tex;
    if (!art) return nullptr;
    const bool changed = in_tex != art;
    if (!tex) {
        tex = IM_NEW(ImTextureData)();
        tex->Create(ImTextureFormat_RGBA32, art->width, art->height);
        tex->UseColors = true;
    }
    if (changed) {
        std::memcpy(tex->GetPixels(), art->rgba.data(), art->rgba.size());
        in_tex = art;
    }
    if (!ImGui::GetCurrentContext()->UserTextures.contains(tex)) {
        tex->RefCount = 0;
        tex->SetStatus(ImTextureStatus_WantCreate);
        ImGui::RegisterUserTexture(tex);
    } else if (changed && tex->Status == ImTextureStatus_OK) {
        const ImTextureRect all{0, 0, static_cast<unsigned short>(tex->Width), static_cast<unsigned short>(tex->Height)};
        tex->UpdateRect = all;
        tex->Updates.resize(0);
        tex->Updates.push_back(all);
        tex->SetStatus(ImTextureStatus_WantUpdates);
    }
    return tex;
}

}  // namespace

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
    // The setup window's list folds away (the page has more than this); F10's
    // page is the list, scrolled with the page.
    static bool open = false;
    if (shot) open = true;
    if (!in_game) ui::disclosure("Every trophy", &open);
    if (open || in_game) {
        const std::vector<TrophyState> all = trophy_states();
        const std::shared_ptr<const trophy_art::Atlas> art = trophy_art::atlas();
        ImTextureData* const pictures = art_texture(art);
        if (in_game) ImGui::Dummy(ImVec2(0, 4 * scale));
        else ImGui::BeginChild("##trophy_list", ImVec2(0, std::min(320.0f * scale, ImGui::GetTextLineHeightWithSpacing() * 2.2f * all.size())), false);
        for (const TrophyState& t : all) {
            const int g = static_cast<int>(t.def->grade);
            const ImVec2 at = ImGui::GetCursorScreenPos();
            const float r = 5.5f * scale, lh = ImGui::GetTextLineHeight();
            ImDrawList* dl = ImGui::GetWindowDrawList();
            const ImU32 col = t.unlocked ? kGradeCol[g] : ui::alpha(kGradeCol[g], 70);
            // The game's picture framed in the grade's colour, dim while it is
            // locked; without one, the grade's gem.
            const trophy_art::Atlas::Cell* pic = pictures ? art->find(t.def->id) : nullptr;
            const float side = 2 * lh + ImGui::GetStyle().ItemSpacing.y;  // the name's line and the description's
            const float mark = pic ? side + 4 * scale : 2 * r + 6 * scale;
            if (pic) {
                const ImVec2 to(at.x + side, at.y + side);
                dl->AddImage(pictures->GetTexRef(), at, to, ImVec2(pic->u0, pic->v0), ImVec2(pic->u1, pic->v1),
                             ui::alpha(IM_COL32_WHITE, t.unlocked ? 255 : 80));
                dl->AddRect(at, to, col, 0.0f, 0, std::max(1.0f, 1.5f * scale));
            } else {
                const ImVec2 c0(at.x + r + 2 * scale, at.y + lh * 0.55f);
                dl->AddQuadFilled(ImVec2(c0.x, c0.y - r), ImVec2(c0.x + r * 0.75f, c0.y), ImVec2(c0.x, c0.y + r), ImVec2(c0.x - r * 0.75f, c0.y), col);
            }
            ImGui::Dummy(ImVec2(mark, lh));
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
            ImGui::Indent(mark + ImGui::GetStyle().ItemSpacing.x);
            ImGui::PushStyleColor(ImGuiCol_Text, ui::kTextDim);
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(t.def->description);
            ImGui::PopTextWrapPos();
            ImGui::PopStyleColor();
            ImGui::Unindent(mark + ImGui::GetStyle().ItemSpacing.x);
            if (pic) ImGui::Dummy(ImVec2(0, 3 * scale));  // the pictures apart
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

