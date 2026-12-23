// The mods folder's texture index (engine/texture_mods.cpp) with its watcher running, on a folder of its own:
// - a walk cut short by an error keeps the index - the files are not taken for removed, the epoch does not move -
//   whether it fails at its opening (the textures folder briefly a file, as a share or a drive gone for a moment
//   lists) or part way (no file descriptor left to go down into the pack's folder: the failed step ends the listing's
//   loop), and the next walk goes on;
// - a file that cannot be read when its texture is made moves the epoch at once (so the image made from it, zeros, is
//   made again from the game's data) and is read again a while later: once it can be, it replaces the texture again;
//   failed once more, it waits twice as long.
// The watcher's pause and the retry's delay are shortened (BBHOST_TEX_MODS_PAUSE_MS, BBHOST_TEX_MODS_RETRY_MS).
#include "engine/texture_mods.h"
#include "engine/texture_origin.h"
#include "host/dds.h"

#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

// The game's side the index asks: a texture's pack and entry by its name id, and the thread calls.
bool texture_name_of(std::uint32_t name, std::string* pack, std::string* entry) {
    if (name != 1 && name != 2) return false;
    *pack = "pack.tpf";
    *entry = name == 1 ? "a" : "b";
    return true;
}
void host_thread_set_name(const char*) {}
void host_thread_background() {}

namespace {

int g_fail = 0;
#define CHECK(c)                                                      \
    do {                                                              \
        if (!(c)) {                                                   \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

namespace fs = std::filesystem;

void write_dds(const fs::path& p, std::uint8_t fill) {
    std::vector<std::uint8_t> block(8, fill);  // one BC1 block: a 4x4 texture, one level
    const std::vector<std::uint8_t> f = gpu::dds::file(71, 4, 4, 1, 1, false, 8, 4, {{block.data(), block.size()}});
    std::ofstream(p, std::ios::binary).write(reinterpret_cast<const char*>(f.data()), static_cast<std::streamsize>(f.size()));
}

// The walks the index counted as stopped part way (its report's).
std::uint64_t walks_cut() {
    const std::string r = texture_mods::report();
    const std::size_t at = r.find(" walks stopped part way");
    if (at == std::string::npos) return 0;
    std::size_t from = at;
    while (from > 0 && r[from - 1] >= '0' && r[from - 1] <= '9') --from;
    return std::strtoull(r.c_str() + from, nullptr, 10);
}

// The lowest descriptor not open from `from` on (no descriptor is used to find it).
int free_fd(int from) {
    for (int fd = from; fd < (1 << 20); ++fd)
        if (fcntl(fd, F_GETFD) == -1 && errno == EBADF) return fd;
    return -1;
}

// Two names' contents exchanged in one step. Renamed one after the other, a walk could fall between the two and find no
// folder at all, which is a change (its files removed).
bool swap_names(const fs::path& a, const fs::path& b) {
    return syscall(SYS_renameat2, AT_FDCWD, a.c_str(), AT_FDCWD, b.c_str(), 2u /* RENAME_EXCHANGE */) == 0;
}

// The test's folder with an empty pack in it and a file beside the textures folder to exchange it with: in the temporary
// folder, or in memory where that one's file system exchanges no names (a network share).
fs::path make_root() {
    for (const fs::path& base : {fs::temp_directory_path(), fs::path("/dev/shm")}) {
        const fs::path root = base / ("texture_mods_test-" + std::to_string(getpid()));
        std::error_code ec;
        fs::remove_all(root, ec);
        if (!fs::create_directories(root / "textures" / "pack.tpf", ec)) continue;
        std::ofstream(root / "textures.file") << "not a folder";
        if (swap_names(root / "textures", root / "textures.file") && swap_names(root / "textures", root / "textures.file")) return root;
        fs::remove_all(root, ec);
    }
    return {};
}

std::int64_t ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t).count();
}

constexpr int kLongMs = 30000;  // how long a wait may take on a machine busy with other tests; it ends when its condition holds
constexpr int kRetryMs = 300;   // BBHOST_TEX_MODS_RETRY_MS, below

template <class F>
bool wait_until(F&& ok, int ms) {
    for (int t = 0; t < ms; t += 10) {
        if (ok()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return ok();
}

}  // namespace

int main() {
    setenv("BBHOST_TEX_MODS_PAUSE_MS", "40", 1);
    setenv("BBHOST_TEX_MODS_RETRY_MS", std::to_string(kRetryMs).c_str(), 1);
    const fs::path root = make_root();
    if (root.empty()) {
        std::printf("no folder whose file system exchanges two names (the temporary folder, /dev/shm)\n");
        return 1;
    }
    write_dds(root / "textures" / "pack.tpf" / "a.dds", 0x11);
    write_dds(root / "textures" / "pack.tpf" / "b.dds", 0x22);

    texture_mods::start(root.string(), {});
    CHECK(texture_mods::on());
    CHECK(wait_until([] { return texture_mods::source_for(1) != nullptr; }, kLongMs));
    const auto a = texture_mods::source_for(1);
    const auto b = texture_mods::source_for(2);
    CHECK(a && b && texture_mods::current(*a) && texture_mods::current(*b));
    if (!a || !b) {
        std::printf("%d checks failed\n", g_fail);
        return 1;
    }

    // A walk cut short: the textures folder is a file for a few walks, then the folder again.
    const std::uint64_t e0 = texture_mods::epoch();
    CHECK(swap_names(root / "textures", root / "textures.file"));
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    CHECK(texture_mods::epoch() == e0);           // nothing published
    CHECK(texture_mods::current(*a));             // the index still has the files
    CHECK(texture_mods::source_for(1) == a);
    CHECK(swap_names(root / "textures", root / "textures.file"));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    CHECK(texture_mods::epoch() == e0);           // the same files: no change either
    CHECK(texture_mods::source_for(2) == b);

    // A file that cannot be read as its texture is made (another program holds it): the game's texture at once, the
    // file read again a while later and used again.
    if (geteuid() != 0) {  // (root reads a file whatever its mode)
        const fs::path fa = root / "textures" / "pack.tpf" / "a.dds";
        chmod(fa.c_str(), 0);
        std::vector<std::uint8_t> buf(8);
        CHECK(!texture_mods::read_levels(*a, 0, buf.data(), {0}, {8}));
        const std::uint64_t e1 = texture_mods::epoch();
        const auto first_failed_at = std::chrono::steady_clock::now();
        texture_mods::note_failed(*a);                // as the texture cache's read does
        CHECK(texture_mods::epoch() > e1);            // the image of zeros goes at the next submission
        CHECK(!texture_mods::current(*a));
        const bool none = texture_mods::source_for(1) == nullptr;
        CHECK(none || ms_since(first_failed_at) >= kRetryMs);  // (this thread kept off its core until the file was read again)
        chmod(fa.c_str(), 0644);                      // free again, its length and time as they were
        CHECK(wait_until([&] { auto s = texture_mods::source_for(1); return s && s != a; }, kLongMs));
        const auto again = texture_mods::source_for(1);
        CHECK(again && texture_mods::current(*again));
        CHECK(again && texture_mods::read_levels(*again, 0, buf.data(), {0}, {8}) && buf[0] == 0x11);
        CHECK(texture_mods::source_for(2) == b);      // the other file untouched
        // Failed again: twice as long until the next read, so a file that never reads is not tried every 30 s.
        const auto failed_at = std::chrono::steady_clock::now();
        texture_mods::note_failed(*again);
        const bool none_again = texture_mods::source_for(1) == nullptr;
        CHECK(none_again || ms_since(failed_at) >= 2 * kRetryMs);
        CHECK(wait_until([&] { auto s = texture_mods::source_for(1); return s && s != again; }, kLongMs));
        CHECK(ms_since(failed_at) >= 2 * kRetryMs);
        CHECK(texture_mods::source_for(1)->failed_before == 2);
        // Changed on disk: another file, its count its own.
        write_dds(fa, 0x44);
        CHECK(wait_until([&] { auto s = texture_mods::source_for(1); return s && s->failed_before == 0; }, kLongMs));
    } else {
        std::printf("texture_mods_test: the unreadable file's case skipped (running as root)\n");
    }

    // A walk that fails part way: the process may open one descriptor more, so the textures folder opens and its pack's
    // folder does not - the step down fails, which makes the listing's iterator its end and ends the loop. The index
    // stays, and once descriptors are there again the next walk sees a change.
    {
        const std::uint64_t cut0 = walks_cut(), e2 = texture_mods::epoch();
        const auto b_now = texture_mods::source_for(2);
        rlimit was{};
        getrlimit(RLIMIT_NOFILE, &was);
        const int first = free_fd(0), second = free_fd(first + 1);
        rlimit low = was;
        low.rlim_cur = static_cast<rlim_t>(second);
        CHECK(first >= 0 && second > first && setrlimit(RLIMIT_NOFILE, &low) == 0);
        const bool cut = wait_until([&] { return walks_cut() > cut0; }, kLongMs);
        setrlimit(RLIMIT_NOFILE, &was);
        CHECK(cut);                                   // a walk stopped part way was counted
        CHECK(texture_mods::epoch() == e2);           // and nothing published
        CHECK(b_now && texture_mods::source_for(2) == b_now && texture_mods::current(*b_now));
        write_dds(root / "textures" / "pack.tpf" / "b.dds", 0x33);  // the same length, another time
        CHECK(wait_until([&] { return texture_mods::epoch() > e2; }, kLongMs));
        const auto b2 = texture_mods::source_for(2);
        CHECK(b2 && b2 != b_now && texture_mods::current(*b2));
    }

    fs::remove_all(root);
    std::printf(g_fail ? "%d checks failed\n" : "texture_mods_test: ok\n", g_fail);
    return g_fail != 0;
}
