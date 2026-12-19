#include "core/mods.h"

#include "core/config.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <system_error>

namespace fs = std::filesystem;

namespace {

bool bare(const std::string& k) {
    if (k.empty()) return false;
    for (char ch : k) {
        if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '_' || ch == '-')) return false;
    }
    return true;
}

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// A folder at the mods folder's top level that belongs to the game's own
// layout (loose files), not a mod.
bool game_layout_dir(const std::string& name) {
    const std::string n = lower(name);
    return n == "dvdroot_ps4" || n == "sce_sys" || n == "sce_module" || n == "sce_discmedia";
}

// A folder dvdroot_ps4 holds (the game's own top folders): a mod with one of
// them at its top is laid out as in dvdroot_ps4, as JSGME's mods are.
bool dvdroot_dir(const std::string& name) {
    static const char* const kDirs[] = {"action", "adhoc", "chr",   "event",    "facegen", "font",  "map",   "menu",
                                        "movie",  "msg",   "mtd",   "obj",      "other",   "param", "paramdef",
                                        "parts",  "remo",  "script", "sfx",     "shader",  "sound"};
    const std::string n = lower(name);
    for (const char* d : kDirs) {
        if (n == d) return true;
    }
    return false;
}

std::size_t count_files(const fs::path& dir, std::size_t cap = 100000) {
    std::error_code ec;
    std::size_t n = 0;
    for (fs::recursive_directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->is_regular_file(ec)) ++n;
        if (n >= cap) break;
    }
    return n;
}

std::string unquote(const std::string& v) {
    if (v.size() >= 2 && (v.front() == '"' || v.front() == '\'') && v.back() == v.front()) return v.substr(1, v.size() - 2);
    return v;
}

}  // namespace

std::string mods_key(const std::string& folder) {
    return bare(folder) ? folder : "\"" + folder + "\"";
}

std::string mods_root(const std::string& paths_mods, const std::string& data_dir) {
    if (!paths_mods.empty()) return paths_mods;
    if (data_dir.empty()) return {};
    return (fs::path(data_dir) / "mods").generic_string();
}

std::size_t mods_loose_files(const std::string& root) {
    std::error_code ec;
    if (root.empty() || !fs::is_directory(root, ec)) return 0;
    std::size_t n = 0;
    for (const auto& e : fs::directory_iterator(root, fs::directory_options::skip_permission_denied, ec)) {
        const std::string name = e.path().filename().string();
        if (e.is_directory(ec)) {
            if (game_layout_dir(name)) n += count_files(e.path());
        } else if (e.is_regular_file(ec) && lower(name) != "readme.txt") {
            ++n;
        }
    }
    return n;
}

std::vector<ModInfo> mods_scan(const std::string& root) {
    std::vector<ModInfo> out;
    std::error_code ec;
    if (root.empty() || !fs::is_directory(root, ec)) return out;
    for (const auto& e : fs::directory_iterator(root, fs::directory_options::skip_permission_denied, ec)) {
        if (!e.is_directory(ec)) continue;
        const std::string folder = e.path().filename().string();
        if (folder.empty() || folder[0] == '.' || game_layout_dir(folder)) continue;
        ModInfo m;
        m.folder = folder;
        m.dir = e.path().generic_string();
        m.name = folder;
        const fs::path manifest = e.path() / "mod.toml";
        m.has_manifest = fs::is_regular_file(manifest, ec);
        m.has_files = fs::is_directory(e.path() / "dvdroot_ps4", ec);
        std::size_t bare_files = 0;
        if (!m.has_files) {  // laid out as in dvdroot_ps4 (JSGME's way)?
            for (const auto& sub : fs::directory_iterator(e.path(), fs::directory_options::skip_permission_denied, ec)) {
                if (sub.is_directory(ec) && dvdroot_dir(sub.path().filename().string())) {
                    m.bare = true;
                    bare_files += count_files(sub.path());
                }
            }
            m.has_files = m.bare;
        }
        if (!m.has_manifest && !m.has_files) continue;  // some other folder: not a mod
        if (m.has_manifest) {
            std::map<std::string, std::string> kv;
            std::string err;
            if (config_parse_toml(manifest.string(), &kv, &err)) {
                auto get = [&](const char* k) {
                    auto it = kv.find(k);
                    if (it == kv.end()) it = kv.find(std::string("mod.") + k);
                    return it == kv.end() ? std::string() : unquote(it->second);
                };
                if (!get("name").empty()) m.name = get("name");
                m.version = get("version");
                m.author = get("author");
                m.description = get("description");
                if (!get("priority").empty()) m.priority = std::atoi(get("priority").c_str());
                if (get("enabled") == "false") m.enabled = false;  // off until switched on (the example)
            } else {
                m.error = err.empty() ? "mod.toml could not be read" : err;
            }
        }
        m.file_count = m.bare ? bare_files : m.has_files ? count_files(e.path() / "dvdroot_ps4") : 0;
        m.switchable = folder.find('=') == std::string::npos && folder.find('"') == std::string::npos;
        if (m.switchable) {
            const std::string sw = config_value("mods." + mods_key(folder));
            if (!sw.empty()) m.enabled = sw != "false";
            const std::string o = config_value("mod_order." + mods_key(folder));
            if (!o.empty() && std::isdigit(static_cast<unsigned char>(o[0]))) m.order = std::atoi(o.c_str());
        }
        out.push_back(std::move(m));
    }
    std::sort(out.begin(), out.end(), [](const ModInfo& a, const ModInfo& b) {
        if ((a.order >= 0) != (b.order >= 0)) return a.order >= 0;
        if (a.order >= 0 && a.order != b.order) return a.order < b.order;
        if (a.priority != b.priority) return a.priority < b.priority;
        return lower(a.folder) < lower(b.folder);
    });
    return out;
}

std::vector<std::string> mods_enabled_dirs(const std::string& root, std::vector<bool>* bare_out) {
    std::vector<std::string> out;
    std::vector<bool> bares;
    for (const ModInfo& m : mods_scan(root)) {
        if (m.enabled && m.has_files && m.error.empty()) {
            out.push_back(m.dir);
            bares.push_back(m.bare);
        }
    }
    std::reverse(out.begin(), out.end());  // loaded last, read first: it wins
    std::reverse(bares.begin(), bares.end());
    if (bare_out) *bare_out = std::move(bares);
    return out;
}

bool mods_make_example(const std::string& root) {
    if (root.empty()) return false;
    std::error_code ec;
    const fs::path mod = fs::path(root) / "Example-Mod";
    if (fs::exists(mod, ec)) return true;
    fs::create_directories(mod / "dvdroot_ps4", ec);
    if (ec) return false;
    auto write = [](const fs::path& p, const char* text) {
        std::FILE* f = std::fopen(p.string().c_str(), "wb");
        if (!f) return false;
        const bool ok = std::fputs(text, f) >= 0;
        return std::fclose(f) == 0 && ok;
    };
    return write(mod / "mod.toml",
                 "# This file is optional. It gives the mod a name and a description in\n"
                 "# bbhost's launcher (Mods). Delete the line enabled = false and the mod\n"
                 "# starts switched on.\n"
                 "name = \"Example Mod\"\n"
                 "version = \"1.0\"\n"
                 "author = \"bbhost\"\n"
                 "description = \"An empty mod that shows where a mod's files go. Open its folder and read README.txt.\"\n"
                 "enabled = false\n") &&
           write(mod / "README.txt",
                 "HOW A MOD IS LAID OUT\r\n"
                 "=====================\r\n"
                 "\r\n"
                 "Every mod is one folder inside the mods folder, named for the mod:\r\n"
                 "\r\n"
                 "    mods\\\r\n"
                 "        Example-Mod\\            <- this folder (the mod's name)\r\n"
                 "            dvdroot_ps4\\        <- the game's files the mod replaces go in here\r\n"
                 "            mod.toml            <- optional: the name and description bbhost shows\r\n"
                 "            README.txt          <- this file\r\n"
                 "\r\n"
                 "Inside dvdroot_ps4, a file goes in the same place as the game file it\r\n"
                 "replaces. For example, to replace the game's\r\n"
                 "\r\n"
                 "    CUSA03173\\dvdroot_ps4\\menu\\caption.gfx\r\n"
                 "\r\n"
                 "the mod has\r\n"
                 "\r\n"
                 "    mods\\Example-Mod\\dvdroot_ps4\\menu\\caption.gfx\r\n"
                 "\r\n"
                 "Keep the file's name exactly as the game has it.\r\n"
                 "\r\n"
                 "A mod made for JSGME (Generic Mod Enabler) works too, as it comes: its\r\n"
                 "folders (map, chr, parts, menu, ...) straight inside the mod's folder,\r\n"
                 "without the dvdroot_ps4 folder around them.\r\n"
                 "\r\n"
                 "bbhost never changes the game dump. In the launcher, Mods lists every\r\n"
                 "mod: switch each one on or off, and use the arrows to set the order they\r\n"
                 "load in. Where two mods replace the same file, the one lower in the list\r\n"
                 "wins.\r\n") &&
           write(mod / "dvdroot_ps4" / "PUT THE MOD'S GAME FILES IN THIS FOLDER.txt",
                 "This folder stands for the game's dvdroot_ps4 folder. Put the mod's\r\n"
                 "files here in the same folders the game has them in (menu, map, chr,\r\n"
                 "parts, ...). See README.txt one folder up.\r\n");
}
