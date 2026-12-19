// Trophies, bbhost's own: the game's unlock calls (sceNpTrophyUnlockTrophy,
// hle/system.cpp) recorded in a file of ours beside the saves, the trophies
// themselves described by bbhost's own table (core/trophy_defs.h: ids, grades
// and short descriptions written for bbhost from what awards each one), not
// by the game's TROPHY.TRP. The setup window's Game page shows them and can
// reset them; the game shows a card when one unlocks (host/window.cpp).
//
// The file, <data>/trophies.toml:
//   # bbhost trophies ...
//   [unlocked]
//   12 = 1765843200   # trophy id = when it unlocked, Unix seconds
// The older <data>/trophies.txt (one "id time" pair a line) is read once and
// carried over. The platinum has no unlock call of its own: it is given here
// when every other trophy of the base game is unlocked, as the PS4 does.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

enum class TrophyGrade : std::uint8_t { Platinum = 1, Gold = 2, Silver = 3, Bronze = 4 };  // SceNpTrophyGrade

struct TrophyDef {
    int id;
    TrophyGrade grade;
    bool hidden;  // the PS4's hidden flag (the game's trophy details); the launcher's list shows them all
    bool dlc;     // The Old Hunters: not counted toward the platinum
    const char* name;
    const char* description;
};

struct TrophyState {
    const TrophyDef* def;
    bool unlocked;
    std::int64_t when;  // Unix seconds, 0 when locked
};

// Where the file is: <data>/trophies.toml (the folder the game's /data maps
// to). Read on the first call that needs it; set again, the next read is the
// new folder's.
void trophies_set_data_dir(const std::string& data_dir);

const std::vector<TrophyDef>& trophy_defs();
const TrophyDef* trophy_def(int id);

// The game's unlock: false when it was unlocked already (or the id is none of
// ours: recorded all the same, so the game's own count stays right). A new
// unlock is saved at once and queued for the card; the platinum follows when
// it completes the base game, its id in *platinum (else -1).
bool trophy_unlock(int id, int* platinum);
bool trophy_unlocked(int id, std::int64_t* when);

// Every trophy in the table's order with its state; the counts.
std::vector<TrophyState> trophy_states();
struct TrophyCount {
    int unlocked = 0, total = 0;
    int by_grade_unlocked[5] = {}, by_grade_total[5] = {};  // indexed by TrophyGrade
};
TrophyCount trophy_count();

// Forgets every unlock (the setup window's Reset Trophies): the file is kept
// as trophies.toml.bak first.
bool trophies_reset();

// The next unlock the game's card has not shown yet: false when none.
bool trophy_take_popup(TrophyDef& out, std::int64_t& when);
