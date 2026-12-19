#pragma once

// The player's mods (the setup window's Mods tab, hle/fs.cpp's overlay).
//
// The mods folder (paths.mods, else <data>/mods) is the asset overlay: files
// at its top level (dvdroot_ps4/..., as in the game folder) shadow the game's,
// as they always have. Each folder in it named for a mod is a mod as well -
// one package, switched on or off as a whole - laid out either way:
//
//   <mods>/Better Snow/dvdroot_ps4/...   as in the game folder
//   <mods>/Better Snow/map/...           as in dvdroot_ps4 (as JSGME's mods
//                                        are: a top folder the game has -
//                                        map, chr, parts, menu, ...)
//   <mods>/Better Snow/mod.toml          name, version, author, description,
//                                        enabled = false (all optional)
//
// A mod is on unless bbhost.toml's [mods] says `<folder> = false`. They load
// in the player's order, [mod_order] `<folder> = N` (the Mods tab's arrows),
// one after another: where two change the same file, the one loaded later
// wins. A mod with no place there comes after those that have one, by
// mod.toml's `priority = N` (lower first), then by name. The loose files win
// over every mod.

#include <cstddef>
#include <string>
#include <vector>

struct ModInfo {
    std::string folder;       // the folder's name: [mods]'s key
    std::string dir;          // its full path
    std::string name;         // mod.toml's name, else the folder's
    std::string version, author, description;
    int priority = 0;         // mod.toml's priority (lower first)
    int order = -1;           // [mod_order]'s place (1 first), -1 none
    bool has_manifest = false;
    bool has_files = false;   // it has a dvdroot_ps4, or game folders laid out as in one (bare)
    bool bare = false;        // its game folders are at its top (JSGME's layout): the overlay reads it as dvdroot_ps4
    bool enabled = true;      // [mods]'s switch, else mod.toml's `enabled` (true by default)
    bool switchable = true;   // [mods] can hold its name (any name without = or ")
    std::size_t file_count = 0;
    std::string error;        // mod.toml did not read
};

// The mods folder for a config: paths.mods, else <data>/mods ("" when no data folder is known).
std::string mods_root(const std::string& paths_mods, const std::string& data_dir);
// Whether the mods folder has loose files of its own (anything at the top
// level that is not a mod folder): how many files, 0 for none.
std::size_t mods_loose_files(const std::string& root);
// Every mod in the folder, in load order (the last wins). The switches and the
// order are the loaded config's (config_value("mods.<folder>"), "mod_order.<folder>").
std::vector<ModInfo> mods_scan(const std::string& root);
// The enabled mods' folders, the overlay's way round: the one that wins first;
// `bare` (if given) whether each is laid out as dvdroot_ps4 (ModInfo::bare).
std::vector<std::string> mods_enabled_dirs(const std::string& root, std::vector<bool>* bare = nullptr);
// A mod folder's name as bbhost.toml's key in [mods] and [mod_order]: as it
// is when a bare key (letters, digits, - and _), else in double quotes.
std::string mods_key(const std::string& folder);
// Makes <root>/Example-Mod (and root): a mod with no game files, switched off
// by its mod.toml (enabled = false), its readme and its dvdroot_ps4's note
// saying in plain words where a mod's files go. False when it could not be
// written; an Example-Mod already there is left as it is (true).
bool mods_make_example(const std::string& root);
