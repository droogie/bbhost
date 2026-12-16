#include "core/mods.h"

#include "core/config.h"

#include <algorithm>
#include <cctype>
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
            } else {
                m.error = err.empty() ? "mod.toml could not be read" : err;
            }
        }
        m.file_count = m.has_files ? count_files(e.path() / "dvdroot_ps4") : 0;
        m.switchable = bare(folder);
        if (m.switchable) {
            m.enabled = config_value("mods." + folder) != "false";
        }
        out.push_back(std::move(m));
    }
    std::sort(out.begin(), out.end(), [](const ModInfo& a, const ModInfo& b) {
        if (a.priority != b.priority) return a.priority < b.priority;
        return lower(a.folder) < lower(b.folder);
    });
    return out;
}

std::vector<std::string> mods_enabled_dirs(const std::string& root) {
    std::vector<std::string> out;
    for (const ModInfo& m : mods_scan(root)) {
        if (m.enabled && m.has_files && m.error.empty()) out.push_back(m.dir);
    }
    return out;
}
