// The game's file calls (hle/fs.cpp).
//
// Which file a path names: folders laid over the game's (the player's mods, a mod package laid out as dvdroot_ps4, a plugin's,
// the host's generated files), the game's update and the game itself, made at random with names in any case, asked for as the
// game does; what each path finds against a plain search written here, while files come and go in the layers that may change.
// Links inside the game's folder are followed, and refused where they lead out of it.
//
// The calls themselves: errors, folders, places. And that a read that waits for its drive holds up nobody but itself: the read
// of a pipe nobody writes to, with every other call made beside it, its own file's close included.
//
// All of it with the game's files opened by the call that asks for them and opened behind it (BBHOST_OPEN_AHEAD), and once more
// with each of the host's opens held for a fifth of a second, as a virus scanner may hold it: then nothing but a read waits.

#include "core/config.h"
#include "guest_abi.h"
#include "hle/fs.h"
#include "host/frame_stats.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

// ---- what fs.cpp needs from elsewhere ----
static std::map<std::string, void*> g_fns;
void register_hle_fn(const char* name, void* fn) { g_fns[name] = fn; }
MainThreadWait::MainThreadWait(int kind) : kind_(kind) {}
MainThreadWait::~MainThreadWait() { (void)kind_; (void)t0_; }
bool write_watch_release(void*, std::size_t) { return false; }
GameFolders config_game_folders(const std::string& app0) {
    GameFolders g{app0, {}};
    if (fs::is_directory(app0 + "-UPDATE")) g.update = app0 + "-UPDATE";
    return g;
}

namespace {

int g_failed = 0;
bool g_behind = false, g_held = false;  // the way this process has its files opened
#define CHECK(ok, ...)                                                       \
    do {                                                                     \
        if (!(ok)) {                                                         \
            if (++g_failed <= 12) {                                          \
                std::printf("FAILED %s:%d: ", __FILE__, __LINE__);           \
                std::printf(__VA_ARGS__);                                    \
                std::printf("\n");                                           \
            }                                                                \
        }                                                                    \
    } while (0)

using Open = GUEST_ABI int (*)(const char*, int, int);
using Close = GUEST_ABI int (*)(int);
using Read = GUEST_ABI std::int64_t (*)(int, void*, std::uint64_t);
using Write = GUEST_ABI std::int64_t (*)(int, const void*, std::uint64_t);
using Seek = GUEST_ABI std::int64_t (*)(int, std::int64_t, int);
using Dents = GUEST_ABI int (*)(int, char*, int, std::int64_t*);
using Fstat = GUEST_ABI int (*)(int, void*);
using Ftruncate = GUEST_ABI int (*)(int, std::int64_t);
Open f_open;
Close f_close;
Read f_read;
Write f_write;
Seek f_seek;
Dents f_dents;
Fstat f_fstat;
Ftruncate f_ftruncate;

constexpr int kWrOnly = 1, kRdWr = 2, kCreat = 0x200, kTrunc = 0x400, kDir = 0x20000;
constexpr int bsd(int e) { return static_cast<int>(0x80020000u | static_cast<unsigned>(e)); }
constexpr int kNoEnt = bsd(2), kBadF = bsd(9), kNoAccess = bsd(13), kNotDir = bsd(20), kIsDir = bsd(21), kInval = bsd(22);

std::mt19937 g_rng(20271227);
int pick(int n) { return static_cast<int>(g_rng() % static_cast<unsigned>(n)); }

void put(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream(p, std::ios::binary) << text;
}
std::string get(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}

// ---- which file a path names ----

const char* const kFolders[] = {"map", "Chr", "font", "m24_01_00_00", "FontShader", "event"};
const char* const kFiles[] = {"a.dcx", "Table.dcx", "c2632.tpf", "DbgFont14h.ccm", "b.txt"};

std::string any_case(std::string s) {
    for (char& c : s) {
        if (pick(4) == 0) c = static_cast<char>(pick(2) ? std::toupper(static_cast<unsigned char>(c)) : std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}
std::string random_rel() {
    std::string r;
    for (int n = pick(4); n > 0; --n) r += std::string(kFolders[pick(6)]) + "/";
    return r + kFiles[pick(5)];
}

bool same_name(const std::string& a, const std::string& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
               return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
           });
}
// The plain search: every file under `dir` whose path is `rel` when case is ignored; the one written just so first.
std::vector<std::string> search(const std::string& dir, const std::string& rel) {
    std::vector<std::string> at{dir};
    std::size_t pos = 0;
    while (pos <= rel.size()) {
        std::size_t end = rel.find('/', pos);
        if (end == std::string::npos) end = rel.size();
        const std::string part = rel.substr(pos, end - pos);
        pos = end + 1;
        if (part.empty() || part == ".") continue;
        std::vector<std::string> next;
        for (const std::string& d : at) {
            std::error_code ec;
            for (const auto& e : fs::directory_iterator(d, ec)) {
                if (same_name(e.path().filename().string(), part)) next.push_back(e.path().string());
            }
        }
        at = std::move(next);
    }
    const std::string exact = dir + "/" + rel;
    std::stable_sort(at.begin(), at.end(), [&](const std::string& a, const std::string& b) { return (a == exact) > (b == exact); });
    return at;
}

struct Layer {
    std::string dir;
    bool bare = false;     // laid out as dvdroot_ps4 itself
    bool changes = false;  // files come and go while the game runs
};

void check_lookups(const std::string& top) {
    const std::string app0 = top + "/CUSA", update = app0 + "-UPDATE", mods = top + "/mods", pack = top + "/pack", plugin = top + "/plugin",
                      generated = top + "/data/generated";
    // The layers in the order a path tries them.
    const std::vector<Layer> layers{{mods, false, false}, {pack, true, false}, {plugin, false, true}, {generated, false, false}, {update}, {app0}};
    for (const Layer& l : layers) {
        const int n = l.dir == app0 ? 60 : l.dir == update ? 25 : 10;
        fs::create_directories(l.dir);
        for (int i = 0; i < n; ++i) {
            // One spelling of a name in a folder, as the game's own files have it.
            const std::string rel = (l.bare ? "" : "dvdroot_ps4/") + random_rel();
            if (search(l.dir, rel).empty()) put(l.dir + "/" + rel, l.dir + ":" + rel);
        }
    }
    hle_fs_set_roots(app0.c_str(), (top + "/data").c_str(), (top + "/tmp").c_str(), (app0 + "/eboot.bin").c_str(), mods.c_str());
    hle_fs_set_mod_layers({pack}, {true});
    hle_fs_add_plugin_overlay(plugin.c_str());
    hle_fs_set_generated_root(generated.c_str());

    int found = 0, by_layer[6] = {}, missing = 0;
    for (int i = 0; i < 6000; ++i) {
        if (i % 50 == 49) {  // the plugin writes a file, or takes one away
            const std::string rel = "dvdroot_ps4/" + random_rel(), p = plugin + "/" + rel;
            const auto there = search(plugin, rel);
            if (there.empty()) put(p, plugin + ":" + rel);
            else fs::remove(there[0]);
        }
        const std::string rel = "dvdroot_ps4/" + random_rel();
        std::string asked = pick(3) == 0 ? any_case(rel) : rel;
        if (pick(8) == 0) asked.insert(asked.find('/') + 1, pick(2) ? "/" : "./");
        const std::string got = hle_fs_map_path(("/app0/" + asked).c_str());
        std::string want;
        int layer = 0;
        for (const Layer& l : layers) {
            std::string r = rel;
            if (l.bare) r = r.substr(sizeof("dvdroot_ps4/") - 1);
            // A name asked for in another case finds the only one that fits; one that has just come may be missed only where it
            // was asked for in another case before it was there (the answers for those are kept).
            const auto hits = search(l.dir, r);
            if (!hits.empty()) {
                want = hits[0];
                break;
            }
            ++layer;
        }
        const bool written_as_is = asked == rel && (want.empty() || want.size() < rel.size() || want.compare(want.size() - rel.size(), rel.size(), rel) == 0);
        if (want.empty()) {
            ++missing;
            CHECK(!fs::exists(got), "%s: found %s, and there is no such file", asked.c_str(), got.c_str());
            CHECK(got.compare(0, app0.size() + 1, app0 + "/") == 0, "%s: the name of a file that is not there: %s", asked.c_str(), got.c_str());
            continue;
        }
        ++found;
        ++by_layer[layer];
        std::error_code ec;
        const bool same = fs::equivalent(got, want, ec) && !ec;
        const bool plugin_in_between = !same && !written_as_is && (want.compare(0, plugin.size(), plugin) == 0 || got.compare(0, plugin.size(), plugin) == 0);
        CHECK(same || plugin_in_between, "%s: %s instead of %s", asked.c_str(), got.c_str(), want.c_str());
    }
    CHECK(found > 1500 && missing > 500, "%d found, %d missing: too few to say anything", found, missing);
    for (int i = 0; i < 6; ++i) CHECK(by_layer[i] > 40, "layer %d answered %d paths only", i, by_layer[i]);

    // Links: inside the game's folder followed, out of it refused, for a file and for its folder, the second time too.
    put(top + "/secret/key.txt", "not the game's");
    put(app0 + "/dvdroot_ps4/real/in.txt", "in");
    fs::create_directory_symlink("real", app0 + "/dvdroot_ps4/linked");
    fs::create_symlink("in.txt", app0 + "/dvdroot_ps4/real/also.txt");
    fs::create_directory_symlink(top + "/secret", app0 + "/dvdroot_ps4/out");
    fs::create_symlink(top + "/secret/key.txt", app0 + "/dvdroot_ps4/real/out.txt");
    fs::create_symlink("nothing.txt", app0 + "/dvdroot_ps4/real/broken.txt");
    for (int i = 0; i < 3; ++i) {
        CHECK(get(hle_fs_map_path("/app0/dvdroot_ps4/linked/in.txt")) == "in", "a linked folder's file");
        CHECK(get(hle_fs_map_path("/app0/dvdroot_ps4/real/also.txt")) == "in", "a linked file");
        CHECK(hle_fs_map_path("/app0/dvdroot_ps4/out/key.txt").empty(), "a folder's link out of the game's folder was followed");
        CHECK(hle_fs_map_path("/app0/dvdroot_ps4/real/out.txt").empty(), "a file's link out of the game's folder was followed");
        CHECK(!fs::exists(hle_fs_map_path("/app0/dvdroot_ps4/real/broken.txt")), "a link to nothing");
        CHECK(hle_fs_map_path("/app0/dvdroot_ps4/../../secret/key.txt").empty(), "a way out by its name");
    }
    // A file put into a folder of the game already looked into is found.
    CHECK(!fs::exists(hle_fs_map_path("/app0/dvdroot_ps4/real/late.txt")), "not there yet");
    put(app0 + "/dvdroot_ps4/real/late.txt", "late");
    CHECK(get(hle_fs_map_path("/app0/dvdroot_ps4/real/late.txt")) == "late", "a file that has come since");
    // A folder that can change is followed anew each time: one of the player's data, and one of a mod, that has become a link
    // out of its place since it was last looked into.
    const std::pair<std::string, std::string> open_places[] = {{top + "/data/slot", "/data/slot/key.txt"},
                                                               {mods + "/dvdroot_ps4/slot", "/app0/dvdroot_ps4/slot/key.txt"}};
    for (const auto& [folder, asked] : open_places) {
        put(folder + "/key.txt", "own");
        CHECK(get(hle_fs_map_path(asked.c_str())) == "own", "%s: a folder of its own", asked.c_str());
        fs::remove_all(folder);
        fs::create_directory_symlink(top + "/secret", folder);
        CHECK(get(hle_fs_map_path(asked.c_str())) != "not the game's", "%s: a folder that has become a link out was followed", asked.c_str());
    }
    std::printf("lookups: %d found (%d %d %d %d %d %d by layer), %d missing\n", found, by_layer[0], by_layer[1], by_layer[2], by_layer[3], by_layer[4],
                by_layer[5], missing);
}

// ---- the calls ----

void check_calls(const std::string& top) {
    const std::string app0 = top + "/CUSA";
    std::string text;
    for (int i = 0; i < 100000; ++i) text += static_cast<char>(g_rng());
    put(app0 + "/dvdroot_ps4/real/big.bin", text);
    const FsTotals before = hle_fs_totals();
    const int fd = f_open("/app0/dvdroot_ps4/real/big.bin", 0, 0);
    CHECK(fd >= 0, "open: 0x%x", fd);
    std::vector<char> b(200000);
    CHECK(f_read(fd, b.data(), 65536) == 65536 && std::memcmp(b.data(), text.data(), 65536) == 0, "the first 64 KiB");
    CHECK(f_read(fd, b.data(), 65536) == 100000 - 65536 && std::memcmp(b.data(), text.data() + 65536, 100000 - 65536) == 0, "the rest");
    CHECK(f_read(fd, b.data(), 65536) == 0, "its end");
    CHECK(f_seek(fd, 1000, 0) == 1000 && f_seek(fd, 24, 1) == 1024 && f_read(fd, b.data(), 16) == 16 && std::memcmp(b.data(), text.data() + 1024, 16) == 0,
          "a place in it");
    CHECK(f_seek(fd, 0, 2) == 100000 && f_seek(fd, -8, 2) == 99992 && f_read(fd, b.data(), 16) == 8 && std::memcmp(b.data(), text.data() + 99992, 8) == 0,
          "its size by its end, and its last bytes");
    CHECK(f_seek(fd, -1, 0) == kInval && f_seek(fd, 0, 7) == kInval && f_seek(fd, 0, 1) == 100000, "places there are none of");
    CHECK(f_seek(fd, 200000, 0) == 200000 && f_read(fd, b.data(), 16) == 0, "a place past its end");
    CHECK(f_read(fd, nullptr, 16) < 0 && f_read(fd, nullptr, 0) == 0, "no buffer");
    unsigned char sb[120];
    std::uint64_t size = 0;
    CHECK(f_fstat(fd, sb) == 0, "fstat");
    std::memcpy(&size, sb + 72, 8);
    CHECK(size == 100000, "fstat's size: %llu", static_cast<unsigned long long>(size));
    CHECK(f_close(fd) == 0 && f_close(fd) == kBadF && f_read(fd, b.data(), 1) == kBadF && f_seek(fd, 0, 0) == kBadF && f_fstat(fd, sb) == kBadF, "closed");
    const FsTotals after = hle_fs_totals();
    CHECK(after.opens - before.opens == 1 && after.read_bytes - before.read_bytes == 100024 && after.open_ns > before.open_ns && after.read_ns > before.read_ns,
          "what the calls cost: %llu opens, %llu bytes", static_cast<unsigned long long>(after.opens - before.opens),
          static_cast<unsigned long long>(after.read_bytes - before.read_bytes));

    CHECK(after.behind - before.behind == (g_behind ? 1 : 0), "opened behind the call: %llu", static_cast<unsigned long long>(after.behind - before.behind));

    // A file that is there and cannot be opened: the open says so, or, made behind the call, the read.
    if (::geteuid() != 0) {
        put(app0 + "/dvdroot_ps4/real/closed.bin", "closed");
        fs::permissions(app0 + "/dvdroot_ps4/real/closed.bin", fs::perms::none);
        const int d = f_open("/app0/dvdroot_ps4/real/closed.bin", 0, 0);
        CHECK(g_behind ? d >= 0 && f_read(d, b.data(), 4) == kNoAccess && f_close(d) == 0 : d == kNoAccess, "a file that may not be read: 0x%x", d);
    }
    CHECK(f_open("/app0/dvdroot_ps4/real/none.bin", 0, 0) == kNoEnt, "a file that is not there");
    CHECK(f_open("/app0/dvdroot_ps4/none", kDir, 0) == kNoEnt, "a folder that is not there");
    CHECK(f_open("/app0/dvdroot_ps4/real/big.bin", kDir, 0) == kNotDir, "a file asked for as a folder");
    for (const int flags : {0, kDir}) {
        const int d = f_open("/app0/dvdroot_ps4/real", flags, 0);
        CHECK(d >= 0, "a folder: 0x%x", d);
        CHECK(f_read(d, b.data(), 16) == kIsDir && f_ftruncate(d, 0) == kBadF, "a folder's bytes");
        std::map<std::string, int> names;
        std::int64_t base = 0;
        for (int n; (n = f_dents(d, b.data(), 512, &base)) > 0;) {
            for (int at = 0; at < n;) {
                std::uint16_t len;
                std::memcpy(&len, b.data() + at + 4, 2);
                names[std::string(b.data() + at + 8, static_cast<unsigned char>(b[static_cast<std::size_t>(at) + 7]))] = b[static_cast<std::size_t>(at) + 6];
                at += len;
            }
        }
        CHECK(names.count("big.bin") == 1 && names.count("in.txt") == 1 && names["in.txt"] == 8, "a folder's names: %zu", names.size());
        CHECK(f_close(d) == 0, "a folder closed");
    }
    const int w = f_open("/data/save.bin", kRdWr | kCreat | kTrunc, 0644);
    CHECK(w >= 0 && f_write(w, "0123456789", 10) == 10 && f_ftruncate(w, 4) == 0 && f_seek(w, 0, 0) == 0 && f_read(w, b.data(), 16) == 4, "a file written");
    CHECK(f_close(w) == 0 && get(top + "/data/save.bin") == "0123", "what it holds");
    // A file of the game that is written too is opened by the call, and its one place serves both.
    put(app0 + "/dvdroot_ps4/real/both.bin", "0123456789");
    const auto behind = hle_fs_totals().behind;
    const int both = f_open("/app0/dvdroot_ps4/real/both.bin", kRdWr, 0);
    CHECK(both >= 0 && f_read(both, b.data(), 4) == 4 && f_write(both, "xy", 2) == 2 && f_read(both, b.data(), 16) == 4 && std::memcmp(b.data(), "6789", 4) == 0 &&
              f_close(both) == 0 && get(app0 + "/dvdroot_ps4/real/both.bin") == "0123xy6789",
          "a file read and written");
    CHECK(hle_fs_totals().behind == behind, "a file to be written, opened behind the call");
    CHECK(f_open("/data", kWrOnly, 0) >= 0, "a folder opened to be written is a folder");
}

// ---- a read that waits ----

void check_waiting(const std::string& top) {
    const std::string app0 = top + "/CUSA", pipe = app0 + "/dvdroot_ps4/real/pipe";
    CHECK(::mkfifo(pipe.c_str(), 0600) == 0, "a pipe");
    // (Its other end first, open and quiet: the game's open of it does not wait then, and its read does.)
    const int end = ::open(pipe.c_str(), O_RDWR);
    const int fd = f_open("/app0/dvdroot_ps4/real/pipe", 0, 0);
    CHECK(fd >= 0, "the pipe opened: 0x%x", fd);
    std::atomic<int> state{0};
    std::int64_t got = -1;
    char b[16] = {};
    std::thread reader([&] {
        state = 1;
        got = f_read(fd, b, 4);
        state = 2;
    });
    while (state == 0) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    std::thread([&] {  // everything another thread may ask for meanwhile
        std::vector<char> c(100000);
        for (int i = 0; i < (g_held ? 4 : 200); ++i) {
            const int other = f_open("/app0/dvdroot_ps4/real/big.bin", 0, 0);
            CHECK(other >= 0 && f_read(other, c.data(), 1000) == 1000 && f_seek(other, 0, 0) == 0 && f_close(other) == 0, "a call beside the read that waits");
        }
        CHECK(state == 1, "the read did not wait");
        CHECK(f_close(fd) == 0 && f_read(fd, c.data(), 1) == kBadF, "its own file's close beside it");
        CHECK(state == 1, "the read did not go on waiting");
        state = 3;
        CHECK(::write(end, "done", 4) == 4, "the drive answers");
    }).join();
    reader.join();
    CHECK(got == 4 && std::memcmp(b, "done", 4) == 0, "what the read waited for: %lld", static_cast<long long>(got));
    ::close(end);
}

// Many threads at once, each opening files and reading them whole, in pieces.
void check_threads(const std::string& top) {
    const std::string app0 = top + "/CUSA";
    std::vector<std::string> texts;
    for (int i = 0; i < 16; ++i) {
        std::string t;
        for (int n = 1000 + pick(30000); n > 0; --n) t += static_cast<char>(g_rng());
        put(app0 + "/dvdroot_ps4/many/f" + std::to_string(i), t);
        texts.push_back(t);
    }
    std::atomic<int> wrong{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t] {
            std::mt19937 rng(static_cast<unsigned>(t));
            std::vector<char> b(65536);
            for (int i = 0; i < (g_held ? 8 : 400); ++i) {
                const std::size_t k = rng() % 16;
                const int fd = f_open(("/app0/dvdroot_ps4/many/f" + std::to_string(k)).c_str(), 0, 0);
                std::string all;
                for (std::int64_t n; (n = f_read(fd, b.data(), 1 + rng() % 9000)) > 0;) all.append(b.data(), static_cast<std::size_t>(n));
                if (fd < 0 || all != texts[k] || f_close(fd) != 0) ++wrong;
            }
        });
    }
    for (auto& t : threads) t.join();
    CHECK(wrong == 0, "%d files read wrong by eight threads", wrong.load());
}

// Nothing but a read waits for a file that is still being opened, and one closed before its turn is not opened at all.
void check_held(const std::string& top) {
    const std::string app0 = top + "/CUSA";
    const auto ms = [t0 = std::chrono::steady_clock::now()] {
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    };
    std::vector<int> fds;
    for (int i = 0; i < 80; ++i) {
        const std::string path = "/app0/dvdroot_ps4/many/f" + std::to_string(i % 16);
        const int fd = f_open(path.c_str(), 0, 0);
        const std::int64_t want = static_cast<std::int64_t>(fs::file_size(app0 + path.substr(5)));
        unsigned char sb[120];
        std::int64_t size = 0;
        CHECK(fd >= 0 && f_fstat(fd, sb) == 0, "opened: 0x%x", fd);
        std::memcpy(&size, sb + 72, 8);
        CHECK(size == want && f_seek(fd, 0, 2) == want && f_seek(fd, 0, 0) == 0, "its size while it is being opened: %lld", static_cast<long long>(size));
        fds.push_back(fd);
    }
    const FsTotals before = hle_fs_totals();
    for (std::size_t i = 0; i < 76; ++i) CHECK(f_close(fds[i]) == 0, "closed while it is being opened");
    const long long calls = ms();
    CHECK(calls < 1000, "the calls waited: %lld ms, and eighty opens one after another take 16,000", calls);
    std::vector<char> b(65536);
    for (std::size_t i = 76; i < 80; ++i) {
        std::string all;
        for (std::int64_t n; (n = f_read(fds[i], b.data(), 5000)) > 0;) all.append(b.data(), static_cast<std::size_t>(n));
        CHECK(all == get(app0 + "/dvdroot_ps4/many/f" + std::to_string(i % 16)) && f_close(fds[i]) == 0, "read once it is open");
    }
    const auto opened = hle_fs_totals().behind - before.behind;
    CHECK(opened >= 4 && opened < 40, "%llu files opened, and 76 of 80 were closed before their turn", static_cast<unsigned long long>(opened));

    // Several are opened at a time.
    const long long from = ms();
    fds.clear();
    for (int i = 0; i < 16; ++i) fds.push_back(f_open(("/app0/dvdroot_ps4/many/f" + std::to_string(i)).c_str(), 0, 0));
    for (const int fd : fds) CHECK(f_read(fd, b.data(), 16) == 16 && f_close(fd) == 0, "a file's first bytes");
    const long long took = ms() - from;
    CHECK(took < 2400, "sixteen files took %lld ms, and one after another they take 3,200", took);
}

int run() {
    const char* limit = std::getenv("FS_TEST_ALARM");
    ::alarm(limit ? static_cast<unsigned>(std::atoi(limit)) : 120);  // a call that waits where it should not
    char name[] = "/tmp/bbhost-fs-XXXXXX";
    const char* tmp = std::getenv("TMPDIR");
    std::string at = tmp && *tmp ? std::string(tmp) + "/bbhost-fs-XXXXXX" : name;
    if (!::mkdtemp(at.data())) {
        std::printf("no folder for the test\n");
        return 1;
    }
    const std::string top = fs::canonical(at).string();
    hle_register_fs();
    f_open = reinterpret_cast<Open>(g_fns["sceKernelOpen"]);
    f_close = reinterpret_cast<Close>(g_fns["sceKernelClose"]);
    f_read = reinterpret_cast<Read>(g_fns["sceKernelRead"]);
    f_write = reinterpret_cast<Write>(g_fns["sceKernelWrite"]);
    f_seek = reinterpret_cast<Seek>(g_fns["sceKernelLseek"]);
    f_dents = reinterpret_cast<Dents>(g_fns["sceKernelGetdirentries"]);
    f_fstat = reinterpret_cast<Fstat>(g_fns["sceKernelFstat"]);
    f_ftruncate = reinterpret_cast<Ftruncate>(g_fns["sceKernelFtruncate"]);
    fs::create_directories(top + "/data");
    check_lookups(top);
    check_calls(top);
    check_waiting(top);
    check_threads(top);
    if (g_held) check_held(top);
    std::error_code ec;
    fs::remove_all(top, ec);
    return g_failed ? 1 : 0;
}

}  // namespace

int main() {
    // Each way in a process of its own: the switches are read once.
    struct Way {
        const char *what, *ahead, *hold;
    };
    int failed = 0;
    for (const Way& w : {Way{"as the system has it", "", "0"}, Way{"opened by the call", "0", "0"}, Way{"opened behind it", "1", "0"},
                         Way{"opened behind it, each open held", "1", "200"}}) {
        std::printf("%s:\n", w.what);
        std::fflush(stdout);
        const pid_t child = ::fork();
        if (child == 0) {
            ::setenv("BBHOST_OPEN_AHEAD", w.ahead, 1);
            ::setenv("BBHOST_TEST_OPEN_MS", w.hold, 1);
            g_behind = *w.ahead == '1';
            g_held = *w.hold != '0';
            const int rc = run();
            std::fflush(stdout);
            ::_exit(rc);
        }
        int end = 0;
        ::waitpid(child, &end, 0);
        if (end != 0) ++failed;
        if (WIFSIGNALED(end)) std::printf("ended by signal %d\n", WTERMSIG(end));
    }
    std::printf("fs_test: %s\n", failed ? "FAILED" : "ok");
    return failed ? 1 : 0;
}
