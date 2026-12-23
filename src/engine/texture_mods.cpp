// Loose-file textures (engine/texture_mods.h): the index of the mods folder's
// replacement DDS files and the reads of their levels.
#include "engine/texture_mods.h"

#include "core/portable.h"
#include "engine/texture_origin.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <system_error>
#include <thread>
#include <unordered_map>

namespace texture_mods {
namespace {

namespace fs = std::filesystem;

// The walk's bounds: folders inside a textures folder (a pack's own folders, parts/WP_A_0400.tpf/), and files looked at.
constexpr int kMaxDepth = 8;
constexpr std::size_t kMaxFiles = 200000;
// A file whose read failed is read again this long after, then twice as long after each failure more (retry_after_ms);
// BBHOST_TEX_MODS_RETRY_MS=<ms> sets it (the unit test's).
std::int64_t retry_read_ms() {
    static const std::int64_t ms = [] {
        const char* e = std::getenv("BBHOST_TEX_MODS_RETRY_MS");
        return e && std::atoll(e) > 0 ? static_cast<std::int64_t>(std::atoll(e)) : std::int64_t{30000};
    }();
    return ms;
}

struct Index {
    std::unordered_map<std::string, std::shared_ptr<const Source>> by_name;   // "pack/entry", lower-case
    std::unordered_map<std::string, std::shared_ptr<const Source>> by_entry;  // "entry", lower-case: straight under textures/
    std::unordered_map<std::string, std::shared_ptr<const Source>> by_path;   // every taken file by its path: a re-walk's
};
// What one walk found: the first walk's are the report's.
struct Counts {
    std::uint64_t files = 0, folders = 0, named = 0, entries = 0, shadowed = 0, unreadable = 0, not_dds = 0, cut_short = 0;
    std::string error;  // why a walk stopped part way (walk's false), for the log
    std::uint64_t refused[static_cast<int>(gpu::dds::Refusal::kCount)] = {};
    std::vector<std::string> refused_names;  // the first few
};

std::atomic<bool> g_on{false};
std::atomic<bool> g_ready{false};
std::atomic<std::uint64_t> g_epoch{0};  // moved by every change the watcher publishes
std::mutex g_mu;
std::shared_ptr<const Index> g_index;                                       // under g_mu
std::unordered_map<std::uint32_t, std::shared_ptr<const Source>> g_by_id;   // under g_mu: the answer a name had
std::set<std::uint32_t> g_failed;                                           // under g_mu: Source ids not read when made
Counts g_first;           // the first walk's (written before g_ready)
std::uint64_t g_walk_ms = 0;
// The replacements made into images: live counts and bytes (note_made).
std::atomic<std::uint64_t> g_made{0}, g_live{0}, g_bytes{0}, g_game_bytes{0}, g_failed_reads{0}, g_changes{0}, g_walks_cut{0};
std::atomic<std::int64_t> g_most_over{0};

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// A name part as the texture dump writes it (host/textures.cpp's dump_path_part): backslashes and colons as folder
// separators, characters no file name may hold as '_', no "." or ".." or empty parts.
std::string path_part(const std::string& s0) {
    std::string s = s0;
    for (char& c : s) {
        if (c == '\\' || c == ':') c = '/';
        else if (static_cast<unsigned char>(c) < 0x20 || c == '"' || c == '*' || c == '?' || c == '<' || c == '>' || c == '|') c = '_';
    }
    std::string out;
    std::size_t at = 0;
    while (at <= s.size()) {
        const std::size_t end = std::min(s.find('/', at), s.size());
        const std::string part = s.substr(at, end - at);
        if (!part.empty() && part != "." && part != "..") out += (out.empty() ? "" : "/") + part;
        at = end + 1;
    }
    return out;
}

// A listed file's length and time, as the directory listing has them where the library keeps them from it (Windows'
// listing carries both), else asked of the file.
std::uint64_t size_of(const fs::directory_entry& e, std::error_code& ec) { return static_cast<std::uint64_t>(e.file_size(ec)); }
std::int64_t mtime_of(const fs::directory_entry& e) {
    std::error_code ec;
    const auto t = e.last_write_time(ec);
    return ec ? 0 : static_cast<std::int64_t>(t.time_since_epoch().count());
}

// How long after its failed read `s` is read again: retry_read_ms(), twice as long for each read of the unchanged file that
// failed before it, up to 64 times (32 minutes) - its texture is made of zeros for a frame or two each time, which a file
// that never reads (its header right, its data not) showed every 30 s.
std::int64_t retry_after_ms(const Source& s) { return retry_read_ms() << std::min<std::uint32_t>(s.failed_before, 6); }
// A file whose read failed when its texture was made (note_failed), retry_after_ms() ago or more: read again (a new Source,
// which the next publish hands the texture) - not one left out for what the game does with its texture (exclude).
std::int64_t steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
bool read_again(const Source& s) {
    const std::int64_t at = s.read_failed_ms.load(std::memory_order_relaxed);
    return at && steady_ms() - at >= retry_after_ms(s);
}

// One textures folder (`dir`, shown as `label`): its DDS files into `ix`, a name already there kept (the folders are
// walked in the order that wins first). A file `known` holds unchanged (its length and time) keeps its Source - the
// same object, which the images made from it keep - and its header is not read again. False: the walk stopped part
// way, on an error listing the folder (a share or a drive gone for a moment, a folder gone between its parent's listing
// and the walk into it, no file descriptor left) - what it found is not the folder's, and the watcher keeps the index it
// has. Only the textures folder itself not being there is no error: it has no files (a pack removed, or none made).
bool walk(const fs::path& dir, const std::string& label, Index& ix, std::uint32_t& next_id, const Index* known, Counts& c) {
    std::error_code ec;
    fs::recursive_directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), end;
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory) return true;
        c.error = label + ": " + ec.message();
        return false;
    }
    ++c.folders;
    for (; it != end; it.increment(ec)) {
        if (ec) {
            c.error = label + ": " + ec.message();
            return false;
        }
        if (c.files >= kMaxFiles) {
            ++c.cut_short;
            break;
        }
        // The iterator does not follow a symlinked folder (no follow_directory_symlink); deeper than kMaxDepth is
        // not looked into.
        if (it.depth() >= kMaxDepth) it.disable_recursion_pending();
        const fs::directory_entry& e = *it;
        std::error_code sec;
        const fs::file_status st = e.symlink_status(sec);
        if (sec || !fs::is_regular_file(st)) continue;
        // A name the library cannot convert (path::string on Windows) or any other throw: that file is left out, the walk goes on.
        try {
            const fs::path& p = e.path();
            if (lower(p.extension().string()) != ".dds") {
                ++c.not_dds;
                continue;
            }
            ++c.files;
            const fs::path rel = p.lexically_relative(dir);
            std::string key;
            for (const fs::path& part : rel.parent_path()) key += (key.empty() ? "" : "/") + part.string();
            const std::string entry = rel.stem().string();
            const std::string shown = label + "/" + rel.generic_string();
            std::error_code zec;
            const std::uint64_t size = size_of(e, zec);
            const std::int64_t mtime = mtime_of(e);
            std::shared_ptr<const Source> src;
            std::uint32_t failed_before = 0;
            if (known && !zec) {
                if (auto k = known->by_path.find(p.string()); k != known->by_path.end() && k->second->size == size && k->second->mtime == mtime) {
                    if (!read_again(*k->second)) src = k->second;
                    else failed_before = k->second->failed_before + 1;
                }
            }
            if (!src) {
                std::uint8_t head[gpu::dds::kHeaderBytes + gpu::dds::kDx10Bytes] = {};
                std::size_t got = 0;
                {
                    std::ifstream f(p, std::ios::binary);
                    if (!f || zec) {
                        ++c.unreadable;
                        if (c.refused_names.size() < 6) c.refused_names.push_back(shown + " (not readable)");
                        continue;
                    }
                    f.read(reinterpret_cast<char*>(head), sizeof(head));
                    got = static_cast<std::size_t>(f.gcount());
                }
                auto made = std::make_shared<Source>();
                const gpu::dds::Refusal r = gpu::dds::read(head, got, size, &made->info);
                if (r != gpu::dds::Refusal::kNone) {
                    ++c.refused[static_cast<int>(r)];
                    if (c.refused_names.size() < 6) c.refused_names.push_back(shown + " (" + gpu::dds::refusal_text(r) + ")");
                    continue;
                }
                made->file = p;
                made->shown = shown;
                made->size = size;
                made->mtime = mtime;
                made->failed_before = failed_before;
                made->id = next_id++;
                src = std::move(made);
            }
            const std::string name = key.empty() ? lower(path_part(entry)) : lower(path_part(key) + "/" + path_part(entry));
            auto& map = key.empty() ? ix.by_entry : ix.by_name;
            if (map.emplace(name, src).second) {
                ++(key.empty() ? c.entries : c.named);
                ix.by_path.emplace(p.string(), src);
            } else {
                ++c.shadowed;
            }
        } catch (const std::exception&) {
            ++c.unreadable;
        }
    }
    // A step that fails makes the iterator the end one (the standard's rule): the loop has left on it, and its error is
    // the increment's own (the calls in the body keep theirs).
    if (ec) {
        c.error = label + ": " + ec.message();
        return false;
    }
    return true;
}

std::string counts_text(const Counts& c) {
    std::uint64_t refused = c.unreadable;
    std::string why;
    for (int k = 1; k < static_cast<int>(gpu::dds::Refusal::kCount); ++k) {
        if (!c.refused[k]) continue;
        refused += c.refused[k];
        why += (why.empty() ? "" : ", ") + std::string(gpu::dds::refusal_text(static_cast<gpu::dds::Refusal>(k))) + " " + std::to_string(c.refused[k]);
    }
    if (c.unreadable) why += (why.empty() ? "" : ", ") + std::string("not readable ") + std::to_string(c.unreadable);
    std::string first;
    for (const std::string& n : c.refused_names) first += (first.empty() ? "" : "; ") + n;
    char buf[384];
    std::snprintf(buf, sizeof(buf), "%llu DDS files in %llu textures folder(s): %llu replace a texture by pack/entry, %llu an entry in every pack, "
                  "%llu behind a file that wins over them; %llu refused",
                  static_cast<unsigned long long>(c.files), static_cast<unsigned long long>(c.folders), static_cast<unsigned long long>(c.named),
                  static_cast<unsigned long long>(c.entries), static_cast<unsigned long long>(c.shadowed), static_cast<unsigned long long>(refused));
    std::string out = buf;
    if (!why.empty()) out += " (" + why + ")";
    if (!first.empty()) out += "; first: " + first;
    if (c.cut_short) out += "; the walk stopped at " + std::to_string(kMaxFiles) + " files";
    return out;
}

// The names whose file differs between two indexes (another Source, or none on one side).
std::size_t differences(const Index& a, const Index& b, std::size_t* added, std::size_t* removed) {
    std::size_t changed = 0;
    *added = *removed = 0;
    for (auto m : {&Index::by_name, &Index::by_entry}) {
        for (const auto& kv : a.*m) {
            auto o = (b.*m).find(kv.first);
            if (o == (b.*m).end()) ++*removed;
            else if (o->second != kv.second) ++changed;
        }
        for (const auto& kv : b.*m) {
            if (!(a.*m).count(kv.first)) ++*added;
        }
    }
    return changed;
}

// The index's thread, at the lowest priority there is: the first walk, then another after a pause of 50 times the last
// walk's time, 2 s at least and 30 s at most (so never more than 2% of one core: a pack of thousands of files on a slow
// disk is looked at less often) - the change watcher. A walk that finds another file for any name - changed, added or
// removed - publishes its index and moves the epoch: the GPU side then makes again every image whose file is no longer
// the index's and every texture of a name that has a file now (textures_follow_mods_locked). The first walk moves it too
// when it found any file, for the textures made before it was done (the title's, a slow disk's). Anything thrown here
// stops the watching, logged once, with the last index kept.
// BBHOST_TEX_MODS_PAUSE_MS=<ms>: the pause between walks fixed at that (the unit test's, tests/texture_mods_test.cpp).
std::chrono::steady_clock::duration pause_after(std::chrono::steady_clock::duration took) {
    static const long fixed_ms = [] {
        const char* e = std::getenv("BBHOST_TEX_MODS_PAUSE_MS");
        return e ? std::atol(e) : 0L;
    }();
    if (fixed_ms > 0) return std::chrono::milliseconds(fixed_ms);
    return std::clamp<std::chrono::steady_clock::duration>(took * 50, std::chrono::seconds(2), std::chrono::seconds(30));
}

void build(std::vector<std::pair<fs::path, std::string>> dirs) {
    host_thread_set_name("bb-texmods");
    host_thread_background();
    try {
        // BBHOST_TEX_MODS_DELAY_S=<s>: the first walk waits that long - a slow disk's, for a test of the textures made before it.
        if (const char* e = std::getenv("BBHOST_TEX_MODS_DELAY_S"); e && std::atoi(e) > 0) {
            host_log("texture mods: the first walk waits %d s (BBHOST_TEX_MODS_DELAY_S)", std::atoi(e));
            std::this_thread::sleep_for(std::chrono::seconds(std::atoi(e)));
        }
        auto t0 = std::chrono::steady_clock::now();
        auto ix = std::make_shared<Index>();
        std::uint32_t next_id = 1;
        for (const auto& d : dirs) walk(d.first, d.second, *ix, next_id, nullptr, g_first);  // (cut short: what it found, until a whole walk)
        auto took = std::chrono::steady_clock::now() - t0;
        if (!g_first.error.empty()) host_log("texture mods: the first walk stopped part way (%s): the files found so far are used", g_first.error.c_str());
        g_walk_ms = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(took).count());
        host_log("texture mods: %s; %llu ms; the folders are looked at again every %.0f s (less often for a very large pack)",
                 counts_text(g_first).c_str(), static_cast<unsigned long long>(g_walk_ms),
                 std::chrono::duration<double>(pause_after(took)).count());
        bool any = !ix->by_name.empty() || !ix->by_entry.empty();
        bool cut_off = false;  // the last walk stopped part way (logged once a streak)
        std::shared_ptr<const Index> cur = ix;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            g_index = cur;
        }
        g_ready.store(true, std::memory_order_release);
        if (!any) g_on.store(false, std::memory_order_relaxed);  // nothing to replace: as with no folder, one load a texture
        else g_epoch.fetch_add(1, std::memory_order_release);    // the textures made before this walk was done
        for (;;) {
            std::this_thread::sleep_for(pause_after(took));
            t0 = std::chrono::steady_clock::now();
            auto next = std::make_shared<Index>();
            Counts c;
            bool whole = true;
            for (const auto& d : dirs) whole = walk(d.first, d.second, *next, next_id, cur.get(), c) && whole;
            took = std::chrono::steady_clock::now() - t0;
            // A walk cut short by an error is not the folders' contents: the index stays as it is for this round (a
            // pack on a share or a drive gone for a moment is not taken for removed files, to be made again after).
            if (!whole) {
                if (!cut_off) host_log("texture mods: a walk of the textures folders stopped part way (%s): the index stays as it is until "
                                       "one reads them whole", c.error.c_str());
                cut_off = true;
                g_walks_cut.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            if (cut_off) host_log("texture mods: the textures folders are read whole again");
            cut_off = false;
            std::size_t added = 0, removed = 0;
            const std::size_t changed = differences(*cur, *next, &added, &removed);
            if (!changed && !added && !removed) continue;
            any = !next->by_name.empty() || !next->by_entry.empty();
            {
                std::lock_guard<std::mutex> lk(g_mu);
                g_index = next;
                g_by_id.clear();  // every name answered again
            }
            cur = next;
            if (any) g_on.store(true, std::memory_order_relaxed);
            g_changes.fetch_add(changed + added + removed, std::memory_order_relaxed);
            g_epoch.fetch_add(1, std::memory_order_release);
            host_log("texture mods: files changed while the game runs - %zu changed, %zu added, %zu removed (now %s): the textures they "
                     "replace are made again", changed, added, removed, counts_text(c).c_str());
            if (!any) g_on.store(false, std::memory_order_relaxed);  // after the epoch: the images made from files still go
        }
    } catch (const std::exception& ex) {
        host_log("texture mods: the textures folders' watcher stopped (%s): the files indexed so far stay, changes are no longer seen",
                 ex.what());
    } catch (...) {
        host_log("texture mods: the textures folders' watcher stopped: the files indexed so far stay, changes are no longer seen");
    }
    g_ready.store(true, std::memory_order_release);  // (a throw before the first publish: nothing indexed, nothing replaced)
}

}  // namespace

void start(const std::string& root, const std::vector<std::string>& mod_dirs) {
    std::vector<std::pair<fs::path, std::string>> dirs;
    auto add = [&](const std::string& base, const std::string& label) {
        if (base.empty()) return;
        std::error_code ec;
        const fs::path d = fs::path(base) / "textures";
        // A textures folder that is a folder of its own - not a link to one somewhere else.
        const fs::file_status st = fs::symlink_status(d, ec);
        if (!ec && fs::is_directory(st)) dirs.emplace_back(d, label);
    };
    add(root, "mods");
    for (const std::string& m : mod_dirs) add(m, "mods/" + fs::path(m).filename().string());
    if (dirs.empty()) return;  // g_on stays false: nothing else is ever done
    g_on.store(true, std::memory_order_relaxed);
    std::thread(build, std::move(dirs)).detach();
}

bool on() { return g_on.load(std::memory_order_relaxed); }

std::uint64_t epoch() { return g_epoch.load(std::memory_order_acquire); }

bool current(const Source& s) {
    if (s.failed.load(std::memory_order_relaxed)) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_index) return false;
    auto it = g_index->by_path.find(s.file.string());
    return it != g_index->by_path.end() && it->second.get() == &s;
}

std::shared_ptr<const Source> source_for(std::uint32_t name) {
    if (!name || !g_on.load(std::memory_order_relaxed) || !g_ready.load(std::memory_order_acquire)) return nullptr;
    std::lock_guard<std::mutex> lk(g_mu);
    if (auto it = g_by_id.find(name); it != g_by_id.end()) return it->second;
    std::shared_ptr<const Source> found;
    std::string pack, entry;
    if (g_index && texture_name_of(name, &pack, &entry) && !entry.empty()) {
        const std::string e = lower(path_part(entry));
        if (auto a = g_index->by_name.find(lower(path_part(pack)) + "/" + e); a != g_index->by_name.end()) found = a->second;
        else if (auto b = g_index->by_entry.find(e); b != g_index->by_entry.end()) found = b->second;
        if (found && g_failed.count(found->id)) found.reset();
    }
    g_by_id.emplace(name, found);
    return found;
}

bool read_levels(const Source& s, std::uint32_t first, std::uint8_t* dst, const std::vector<std::size_t>& dst_off,
                 const std::vector<std::size_t>& dst_slice) {
    const gpu::dds::Info& i = s.info;
    if (first >= i.levels || dst_off.size() < i.levels - first || dst_slice.size() < i.levels - first) return false;
    std::ifstream f(s.file, std::ios::binary);
    std::error_code ec;
    const std::uint64_t size = static_cast<std::uint64_t>(fs::file_size(s.file, ec));
    if (!f || ec || !gpu::dds::fits(i, size)) return false;  // changed since the index: not read past its end
    for (std::uint32_t l = first; l < i.levels; ++l) {
        const std::uint64_t bytes = gpu::dds::level_bytes(i, l);
        if (bytes != dst_slice[l - first]) return false;
        for (std::uint32_t k = 0; k < i.layers; ++k) {
            const std::uint64_t at = gpu::dds::level_offset(i, k, l);
            if (at > size || bytes > size - at) return false;
            f.seekg(static_cast<std::streamoff>(at));
            f.read(reinterpret_cast<char*>(dst + dst_off[l - first] + static_cast<std::size_t>(k) * dst_slice[l - first]),
                   static_cast<std::streamsize>(bytes));
            if (!f || static_cast<std::uint64_t>(f.gcount()) != bytes) return false;
        }
    }
    return true;
}

void note_made(const Source& s, std::uint64_t bytes, std::uint64_t game_bytes, bool add) {
    (void)s;
    if (add) {
        g_made.fetch_add(1, std::memory_order_relaxed);
        g_live.fetch_add(1, std::memory_order_relaxed);
        const std::uint64_t b = g_bytes.fetch_add(bytes, std::memory_order_relaxed) + bytes;
        const std::uint64_t gb = g_game_bytes.fetch_add(game_bytes, std::memory_order_relaxed) + game_bytes;
        const std::int64_t over = static_cast<std::int64_t>(b) - static_cast<std::int64_t>(gb);
        for (std::int64_t m = g_most_over.load(std::memory_order_relaxed); over > m && !g_most_over.compare_exchange_weak(m, over);) {
        }
    } else {
        g_live.fetch_sub(1, std::memory_order_relaxed);
        g_bytes.fetch_sub(bytes, std::memory_order_relaxed);
        g_game_bytes.fetch_sub(game_bytes, std::memory_order_relaxed);
    }
}

void note_failed(const Source& s) {
    g_failed_reads.fetch_add(1, std::memory_order_relaxed);
    s.failed.store(true, std::memory_order_relaxed);
    s.read_failed_ms.store(steady_ms(), std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (!g_failed.insert(s.id).second) return;
        for (auto& kv : g_by_id) {
            if (kv.second && kv.second->id == s.id) kv.second.reset();
        }
    }
    // The image made from it holds zeros: the epoch makes it again from the game's data at its next bind
    // (textures_follow_mods_locked, current() false for a failed file) - the views remembered for it go with it.
    g_epoch.fetch_add(1, std::memory_order_release);
    host_log("texture mods: %s could not be read when its texture was made (changed, gone or held by another program): the game's "
             "texture until the file can be read - tried again in %lld s, or as soon as it changes",
             s.shown.c_str(), static_cast<long long>(retry_after_ms(s) / 1000));
}

void exclude(const Source& s, const char* why) {
    {
        std::lock_guard<std::mutex> lk(g_mu);
        s.failed.store(true, std::memory_order_relaxed);
        if (!g_failed.insert(s.id).second) return;
        for (auto& kv : g_by_id) {
            if (kv.second && kv.second->id == s.id) kv.second.reset();
        }
    }
    // An image made from it that is still there (one whose making failed, kept as failed) goes at the next submission
    // (textures_follow_mods_locked: current() false), and the game's texture is made at its next bind.
    g_epoch.fetch_add(1, std::memory_order_release);
    host_log("texture mods: %s left out from now on: %s, so the game's texture is used", s.shown.c_str(), why);
}

std::string memory_line() {
    if (!g_made.load(std::memory_order_relaxed)) return std::string();
    const double mib = 1.0 / (1024.0 * 1024.0);
    const std::uint64_t b = g_bytes.load(std::memory_order_relaxed), gb = g_game_bytes.load(std::memory_order_relaxed);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "replacement textures (mods folder): %llu live, %.1f MiB of video memory in place of %.1f MiB (%+.1f MiB), "
                  "%+.1f MiB at the most",
                  static_cast<unsigned long long>(g_live.load(std::memory_order_relaxed)), b * mib, gb * mib,
                  (static_cast<double>(b) - static_cast<double>(gb)) * mib, static_cast<double>(g_most_over.load(std::memory_order_relaxed)) * mib);
    return buf;
}

std::string report() {
    if (!g_ready.load(std::memory_order_acquire)) return std::string();
    char buf[400];
    std::snprintf(buf, sizeof(buf), "texture mods: %llu files indexed at the start (%llu by pack/entry, %llu by entry), %llu file changes "
                  "picked up while the game ran; %llu textures replaced in all, %llu files unreadable when their texture was made; %llu "
                  "walks stopped part way (the index kept)",
                  static_cast<unsigned long long>(g_first.named + g_first.entries), static_cast<unsigned long long>(g_first.named),
                  static_cast<unsigned long long>(g_first.entries), static_cast<unsigned long long>(g_changes.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(g_made.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(g_failed_reads.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(g_walks_cut.load(std::memory_order_relaxed)));
    std::string out = buf;
    const std::string m = memory_line();
    if (!m.empty()) out += "; " + m;
    return out;
}

}  // namespace texture_mods
