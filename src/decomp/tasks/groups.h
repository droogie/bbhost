// The main loop's 76 task groups by name (bbhost/engine/sprj/task.hpp has the
// game's own names and their order). In what a person reads, the lead most of
// them share is left out: "TaskLineIdx_InGame_MoveMapStep" is MoveMapStep,
// unless another group has the short name already (RemoStep).
#pragma once

#include "bbhost/engine/sprj/task.hpp"

#include <cstring>
#include <string>

constexpr int kTaskGroups = static_cast<int>(bb::SPRJ_TASK_GROUP_COUNT);

inline const char* task_group_name(int group) {
    const char* const full = bb::SPRJ_TASK_GROUP_NAMES[group];
    const char* name = full;
    for (const char* lead : {"TaskLineIdx_InGame_", "TaskLineIdx_"}) {
        if (std::strncmp(full, lead, std::strlen(lead)) != 0) continue;
        name = full + std::strlen(lead);
        break;
    }
    for (int g = 0; g < kTaskGroups && name != full; ++g)
        if (std::strcmp(bb::SPRJ_TASK_GROUP_NAMES[g], name) == 0) return full;
    return name;
}

// A group by the game's name or the short one; -1: there is none.
inline int task_group_index(const char* name) {
    if (!name) return -1;
    for (int g = 0; g < kTaskGroups; ++g)
        if (std::strcmp(bb::SPRJ_TASK_GROUP_NAMES[g], name) == 0 || std::strcmp(task_group_name(g), name) == 0) return g;
    return -1;
}
