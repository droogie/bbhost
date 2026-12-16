// bbhost's trophy table (core/trophies.h): what awards each of the game's 40
// trophy ids, in names and descriptions written for bbhost - not the game's
// TROPHY.TRP text. The ids, grades, hidden flags and groups are the game's
// (its unlock calls name the ids); the triggers were traced in the 1.09 eboot
// and the game's own data:
//   - event scripts, instruction 2003[28] (the "unlock trophy" instruction,
//     eboot 0x1bc1445): the endings (m21_00), the bosses, the areas reached,
//     the chalice dungeon queen (m29's template event 12901684);
//   - item pickup (eboot 0x18ce401-0x18cfe80): a param row's trophySeqId (the
//     +10 weapons, the chalices) or its compTrophySedId, a collect-all check
//     (weapons 0x232bce0, tools 0x231eec0);
//   - gem pickup (eboot 0x18cdeb8-0x18cdf9b): the first blood gem and rune,
//     and GemeffectParam's effectRank past 14 (gems) or 2 (runes).
// The platinum (0) is never asked for by the game: core/trophies.cpp gives it
// when 1-33 are all unlocked. 34-39 are The Old Hunters' and do not count.
#pragma once

#include "core/trophies.h"

inline constexpr TrophyDef kTrophyDefs[] = {
    {0, TrophyGrade::Platinum, false, false, "The Hunt Complete", "Unlocked every other trophy of the base game."},
    // The endings.
    {1, TrophyGrade::Gold, true, false, "Morning Comes", "Accepted Gehrman's mercy and woke to a Yharnam morning."},
    {2, TrophyGrade::Gold, true, false, "Keeper of the Dream", "Refused Gehrman, defeated him, and took his place in the Hunter's Dream."},
    {3, TrophyGrade::Gold, true, false, "Beyond the Moon", "Defeated the Moon Presence and ended the night as something more than human."},
    {4, TrophyGrade::Gold, true, false, "Queen Beneath", "Defeated the Pthumerian Queen in the depths of the chalice dungeons."},
    // Collections and upgrades.
    {5, TrophyGrade::Gold, false, false, "Full Arsenal", "Collected every hunter weapon of the base game."},
    {6, TrophyGrade::Gold, false, false, "Tools of the Trade", "Collected every special hunter tool."},
    {7, TrophyGrade::Silver, false, false, "Honed to the Limit", "Strengthened a weapon to +10."},
    {8, TrophyGrade::Silver, false, false, "Gem of Renown", "Obtained a blood gem of the highest ranks."},
    {9, TrophyGrade::Silver, false, false, "Deep Inscription", "Obtained one of the most powerful Caryll runes."},
    // Places reached.
    {10, TrophyGrade::Silver, true, false, "The Hidden Castle", "Arrived at Forsaken Cainhurst Castle."},
    {11, TrophyGrade::Silver, true, false, "Among the Choir", "Reached the Upper Cathedral Ward."},
    {12, TrophyGrade::Silver, true, false, "The Old Workshop", "Found the Abandoned Old Workshop."},
    {13, TrophyGrade::Silver, true, false, "Lecture in the Nightmare", "Reached the Lecture Building."},
    // The bosses.
    {14, TrophyGrade::Bronze, true, false, "Father Gascoigne", "Defeated Father Gascoigne."},
    {15, TrophyGrade::Bronze, true, false, "Vicar Amelia", "Defeated Vicar Amelia."},
    {16, TrophyGrade::Bronze, true, false, "Shadow of Yharnam", "Defeated the Shadow of Yharnam."},
    {17, TrophyGrade::Bronze, true, false, "Rom", "Defeated Rom, the Vacuous Spider."},
    {18, TrophyGrade::Bronze, true, false, "The One Reborn", "Defeated the One Reborn."},
    {19, TrophyGrade::Bronze, true, false, "Micolash", "Defeated Micolash, Host of the Nightmare."},
    {20, TrophyGrade::Bronze, true, false, "Mergo's Wet Nurse", "Defeated Mergo's Wet Nurse."},
    {21, TrophyGrade::Bronze, true, false, "Cleric Beast", "Defeated the Cleric Beast."},
    {22, TrophyGrade::Bronze, true, false, "Blood-starved Beast", "Defeated the Blood-starved Beast."},
    {23, TrophyGrade::Bronze, true, false, "Witch of Hemwick", "Defeated the Witch of Hemwick."},
    {24, TrophyGrade::Bronze, true, false, "Darkbeast Paarl", "Defeated Darkbeast Paarl."},
    {25, TrophyGrade::Bronze, true, false, "Amygdala", "Defeated Amygdala."},
    {26, TrophyGrade::Bronze, true, false, "Martyr Logarius", "Defeated Martyr Logarius."},
    {27, TrophyGrade::Bronze, true, false, "Celestial Emissary", "Defeated the Celestial Emissary."},
    {28, TrophyGrade::Bronze, true, false, "Ebrietas", "Defeated Ebrietas, Daughter of the Cosmos."},
    // Gems and chalices.
    {29, TrophyGrade::Bronze, false, false, "First Blood Gem", "Obtained a blood gem."},
    {30, TrophyGrade::Bronze, false, false, "First Rune", "Obtained a Caryll rune."},
    {31, TrophyGrade::Bronze, false, false, "Into Pthumeru", "Obtained a Pthumeru chalice."},
    {32, TrophyGrade::Bronze, true, false, "Ashen Loran", "Obtained a Loran chalice."},
    {33, TrophyGrade::Bronze, true, false, "The Isz Chalice", "Obtained the Great Isz Chalice."},
    // The Old Hunters.
    {34, TrophyGrade::Gold, false, true, "Old Hunters' Arsenal", "Collected every weapon of The Old Hunters."},
    {35, TrophyGrade::Silver, true, true, "Orphan of Kos", "Defeated the Orphan of Kos."},
    {36, TrophyGrade::Bronze, true, true, "Ludwig", "Defeated Ludwig, the Holy Blade."},
    {37, TrophyGrade::Bronze, true, true, "Lady Maria", "Defeated Lady Maria of the Astral Clocktower."},
    {38, TrophyGrade::Bronze, true, true, "Living Failures", "Defeated the Living Failures."},
    {39, TrophyGrade::Bronze, true, true, "Laurence", "Defeated Laurence, the First Vicar."},
};
