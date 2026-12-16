#pragma once

// The player's mods (the setup window's Mods tab, hle/fs.cpp's overlay).
//
// The mods folder (paths.mods, else <data>/mods) is the asset overlay: files
// at its top level (dvdroot_ps4/..., as in the game folder) shadow the game's,
// as they always have. Each folder in it that has a mod.toml or a dvdroot_ps4
// of its own is a mod as well - one package, switched on or off as a whole:
//
//   <mods>/better-snow/mod.toml     name, version, author, description (all optional)
//   <mods>/better-snow/dvdroot_ps4/...
//
// A mod is on unless bbhost.toml's [mods] says `<folder> = false`. The loose
// files win over every mod; between mods, the folder first by name wins
// (`priority = N` in mod.toml, lower first, orders them otherwise).

#include <cstddef>
#include <string>
#include <vector>

struct ModInfo {
    std::string folder;       // the folder's name: [mods]'s key
    std::string dir;          // its full path
    std::string name;         // mod.toml's name, else the folder's
    std::string version, author, description;
    int priority = 0;         // mod.toml's priority (lower first)
    bool has_manifest = false;
    bool has_files = false;   // it has a dvdroot_ps4 (or anything beside mod.toml)
    bool enabled = true;
    bool switchable = true;   // its folder name is a bare TOML key: [mods] can hold it
    std::size_t file_count = 0;
    std::string error;        // mod.toml did not read
};

// The mods folder for a config: paths.mods, else <data>/mods ("" when no data folder is known).
std::string mods_root(const std::string& paths_mods, const std::string& data_dir);
// Whether the mods folder has loose files of its own (anything at the top
// level that is not a mod folder): how many files, 0 for none.
std::size_t mods_loose_files(const std::string& root);
// Every mod in the folder, in the order the overlay reads them (the first wins);
// The switches are the loaded config's (config_value("mods.<folder>")).
std::vector<ModInfo> mods_scan(const std::string& root);
// The enabled mods' folders, in that order.
std::vector<std::string> mods_enabled_dirs(const std::string& root);
