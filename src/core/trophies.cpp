#include "core/trophies.h"

#include "core/trophy_defs.h"
#include "log.h"

#include <cstdio>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>

namespace {

std::mutex g_mu;
std::string g_dir;
bool g_loaded = false;
std::map<int, std::int64_t> g_unlocked;  // id -> Unix seconds
std::deque<int> g_popups;

std::string file_path() { return g_dir + "/trophies.toml"; }

void save_locked() {
    if (g_dir.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(g_dir, ec);
    const std::string path = file_path(), tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            host_log("trophies: could not write %s", tmp.c_str());
            return;
        }
        out << "# bbhost trophies: each unlocked trophy's id = when it unlocked (Unix seconds).\n"
               "# The setup window's Game page lists them and can reset them; deleting this file resets them too.\n"
               "[unlocked]\n";
        for (const auto& [id, when] : g_unlocked) {
            const TrophyDef* d = trophy_def(id);
            out << id << " = " << when;
            if (d) out << "   # " << d->name;
            out << "\n";
        }
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) host_log("trophies: could not replace %s (%s)", path.c_str(), ec.message().c_str());
}

void load_locked() {
    if (g_loaded) return;
    g_loaded = true;
    g_unlocked.clear();
    if (g_dir.empty()) return;
    bool from_old = false;
    if (std::ifstream in(file_path()); in) {
        std::string line;
        bool section = false;
        while (std::getline(in, line)) {
            if (const auto hash = line.find('#'); hash != std::string::npos) line.erase(hash);
            const auto first = line.find_first_not_of(" \t\r");
            if (first == std::string::npos) continue;
            if (line[first] == '[') {
                section = line.compare(first, 10, "[unlocked]") == 0;
                continue;
            }
            int id = 0;
            long long when = 0;
            if (section && std::sscanf(line.c_str() + first, "%d = %lld", &id, &when) == 2 && id >= 0) g_unlocked[id] = when;
        }
    } else if (std::ifstream old(g_dir + "/trophies.txt"); old) {
        // hle/system.cpp's file before this one: "id time" a line.
        int id = 0;
        long long when = 0;
        while (old >> id >> when) {
            if (id >= 0 && !g_unlocked.count(id)) g_unlocked[id] = when;
        }
        from_old = true;
    }
    host_log("trophies: %zu unlocked (%s%s)", g_unlocked.size(), file_path().c_str(), from_old ? ", carried over from trophies.txt" : "");
    if (from_old) save_locked();
}

const TrophyDef* platinum_def() {
    for (const TrophyDef& d : trophy_defs()) {
        if (d.grade == TrophyGrade::Platinum) return &d;
    }
    return nullptr;
}

bool base_complete_locked() {
    for (const TrophyDef& d : trophy_defs()) {
        if (d.grade != TrophyGrade::Platinum && !d.dlc && !g_unlocked.count(d.id)) return false;
    }
    return true;
}

}  // namespace

const std::vector<TrophyDef>& trophy_defs() {
    static const std::vector<TrophyDef> defs(std::begin(kTrophyDefs), std::end(kTrophyDefs));
    return defs;
}

const TrophyDef* trophy_def(int id) {
    for (const TrophyDef& d : trophy_defs()) {
        if (d.id == id) return &d;
    }
    return nullptr;
}

void trophies_set_data_dir(const std::string& data_dir) {
    std::lock_guard<std::mutex> lock(g_mu);
    if (data_dir == g_dir) return;
    g_dir = data_dir;
    g_loaded = false;
}

bool trophy_unlock(int id, int* platinum) {
    if (platinum) *platinum = -1;
    std::lock_guard<std::mutex> lock(g_mu);
    load_locked();
    if (g_unlocked.count(id)) return false;
    const std::int64_t now = static_cast<std::int64_t>(std::time(nullptr));
    g_unlocked[id] = now;
    g_popups.push_back(id);
    const TrophyDef* d = trophy_def(id);
    host_log("trophies: unlocked %d (%s)", id, d ? d->name : "not in bbhost's table");
    const TrophyDef* plat = platinum_def();
    if (plat && id != plat->id && !g_unlocked.count(plat->id) && base_complete_locked()) {
        g_unlocked[plat->id] = now;
        g_popups.push_back(plat->id);
        if (platinum) *platinum = plat->id;
        host_log("trophies: every trophy of the base game: the platinum, %s", plat->name);
    }
    save_locked();
    return true;
}

bool trophy_unlocked(int id, std::int64_t* when) {
    std::lock_guard<std::mutex> lock(g_mu);
    load_locked();
    const auto it = g_unlocked.find(id);
    if (it == g_unlocked.end()) return false;
    if (when) *when = it->second;
    return true;
}

std::vector<TrophyState> trophy_states() {
    std::lock_guard<std::mutex> lock(g_mu);
    load_locked();
    std::vector<TrophyState> out;
    for (const TrophyDef& d : trophy_defs()) {
        const auto it = g_unlocked.find(d.id);
        out.push_back({&d, it != g_unlocked.end(), it != g_unlocked.end() ? it->second : 0});
    }
    return out;
}

TrophyCount trophy_count() {
    std::lock_guard<std::mutex> lock(g_mu);
    load_locked();
    TrophyCount c;
    for (const TrophyDef& d : trophy_defs()) {
        const int g = static_cast<int>(d.grade);
        const bool on = g_unlocked.count(d.id) != 0;
        ++c.total;
        ++c.by_grade_total[g];
        if (on) {
            ++c.unlocked;
            ++c.by_grade_unlocked[g];
        }
    }
    return c;
}

bool trophies_reset() {
    std::lock_guard<std::mutex> lock(g_mu);
    load_locked();
    if (g_dir.empty()) return false;
    std::error_code ec;
    if (std::filesystem::exists(file_path(), ec)) std::filesystem::copy_file(file_path(), file_path() + ".bak",
                                                                             std::filesystem::copy_options::overwrite_existing, ec);
    // The old file too, or the next read would carry its unlocks over again.
    std::filesystem::remove(g_dir + "/trophies.txt", ec);
    const std::size_t had = g_unlocked.size();
    g_unlocked.clear();
    g_popups.clear();
    save_locked();
    host_log("trophies: reset (%zu unlocks forgotten; the file before kept as trophies.toml.bak)", had);
    return true;
}

bool trophy_take_popup(TrophyDef& out, std::int64_t& when) {
    std::lock_guard<std::mutex> lock(g_mu);
    while (!g_popups.empty()) {
        const int id = g_popups.front();
        g_popups.pop_front();
        if (const TrophyDef* d = trophy_def(id)) {
            out = *d;
            const auto it = g_unlocked.find(id);
            when = it != g_unlocked.end() ? it->second : 0;
            return true;
        }
    }
    return false;
}
