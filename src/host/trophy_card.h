#pragma once

// The trophies (core/trophies.h) as a card, the same in the setup window's
// Trophies page and F10's (Kyo, 2026-12-18: "trophies work but no in-game menu
// for them"): the count, each grade's, and the list - every trophy's name and
// how to get it, the PS4's hidden ones too (a player cannot work towards a
// trophy whose name says nothing), with the day each unlocked and the game's
// picture of it where the dump has them (core/trophy_art.h). The setup
// window's list folds away and ends in Reset trophies, behind a second press;
// F10's is open and has no reset. `w` the card's width; `shot` a test's
// picture (the list open, the card scrolled into view). The trophies' data
// folder is set before (trophies_set_data_dir).
void trophy_card_draw(float w, bool in_game, bool shot = false);
