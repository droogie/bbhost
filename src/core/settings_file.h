// A small file of the player's (bbhost.toml, bbhost-options.toml, the
// trophies), rewritten so that a save that fails leaves the one before it.
#pragma once

#include <cstdio>
#include <string>

// Written beside `path` and renamed over it once every byte is written. Opened
// with "w" instead, a full disk or a bbhost that ends in the middle of a save
// left the file cut short or empty: the game's paths, the key bindings, the
// account's sign-in gone.
//
// A link stays a link (the file it names is replaced) and the file keeps its
// permissions. Written in place, as before, where no other way works: `path`
// is no regular file, or its folder takes no new files. Nothing waits for the
// device (core/paced_file.h does): a setting changed in the game's menu is
// saved on the thread that changed it.
class HostSettingsFile {
public:
    // text: line ends as the system writes them, as fopen's "w".
    explicit HostSettingsFile(const std::string& path, bool text = true);
    ~HostSettingsFile();  // not committed: the old file stays
    HostSettingsFile(const HostSettingsFile&) = delete;
    HostSettingsFile& operator=(const HostSettingsFile&) = delete;
    // Null when it could not be opened.
    std::FILE* file() const { return f_; }
    bool write(const std::string& s);
    // False when any of it failed, writes made through file() included: the
    // temporary removed, the old file kept.
    bool commit();

private:
    std::string path_, tmp_;  // tmp_ empty: written in place
    std::FILE* f_ = nullptr;
};
