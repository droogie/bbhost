// HostSettingsFile (core/settings_file.h) and the saves made through it: a
// save the disk has no room for (RLIMIT_FSIZE stands in for the full disk)
// leaves bbhost.toml and trophies.toml as they were, with no temporary beside
// them; a link and the permissions stay; a file that cannot be read is not
// replaced by the edits alone.
#include "core/config.h"
#include "core/settings_file.h"
#include "core/trophies.h"

#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

void host_log(const char*, ...) {}

namespace fs = std::filesystem;

namespace {

int g_failures = 0;
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

std::string read_all(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

int files_in(const fs::path& dir) {
    int n = 0;
    for (const auto& e : fs::directory_iterator(dir)) n += e.is_directory() ? 0 : 1;
    return n;
}

// No file grows past `bytes` while this lives: writes fail as on a full disk.
struct FullDisk {
    rlimit was{};
    explicit FullDisk(rlim_t bytes) {
        std::signal(SIGXFSZ, SIG_IGN);
        getrlimit(RLIMIT_FSIZE, &was);
        const rlimit now{bytes, was.rlim_max};
        setrlimit(RLIMIT_FSIZE, &now);
    }
    ~FullDisk() { setrlimit(RLIMIT_FSIZE, &was); }
};

}  // namespace

int main() {
    char made[] = "/tmp/bbhost-settings-file-test-XXXXXX";
    if (!mkdtemp(made)) return 1;
    const fs::path dir = made;

    const fs::path plain = dir / "plain";
    fs::create_directories(plain);
    const fs::path file = plain / "a.toml";
    {
        HostSettingsFile f(file.string());
        CHECK(f.file() && f.write("one\n"));
        CHECK(!fs::exists(file));  // not before the commit
        CHECK(f.commit());
    }
    CHECK(read_all(file) == "one\n" && files_in(plain) == 1);
    {  // never committed
        HostSettingsFile f(file.string());
        CHECK(f.write("two\n"));
    }
    CHECK(read_all(file) == "one\n" && files_in(plain) == 1);
    {  // a write through file() that fails is the commit's to tell
        FullDisk full(16);
        HostSettingsFile f(file.string());
        for (int i = 0; i < 100; ++i) std::fprintf(f.file(), "line %d\n", i);
        CHECK(!f.commit());
    }
    CHECK(read_all(file) == "one\n" && files_in(plain) == 1);
    {  // two at once, as two processes' saves: the last committed wins, whole
        HostSettingsFile a(file.string()), b(file.string());
        CHECK(a.write("from a\n") && b.write("from b\n"));
        CHECK(a.commit() && b.commit());
    }
    CHECK(read_all(file) == "from b\n" && files_in(plain) == 1);
    {  // a folder that is not there
        HostSettingsFile f((dir / "missing" / "a.toml").string());
        CHECK(!f.file() && !f.write("x") && !f.commit());
    }

    // Permissions, and a link to a file elsewhere (settings kept in a
    // dotfiles folder), relative and through a second link.
    CHECK(::chmod(file.c_str(), 0600) == 0);
    const fs::path links = dir / "links";
    fs::create_directories(links);
    fs::create_symlink("../plain/a.toml", links / "one.toml");
    fs::create_symlink("one.toml", links / "two.toml");
    {
        HostSettingsFile f((links / "two.toml").string());
        CHECK(f.write("through links\n") && f.commit());
    }
    CHECK(fs::is_symlink(links / "one.toml") && fs::is_symlink(links / "two.toml"));
    CHECK(read_all(file) == "through links\n" && files_in(plain) == 1);
    CHECK((fs::status(file).permissions() & fs::perms::mask) == (fs::perms::owner_read | fs::perms::owner_write));
    {  // no regular file: written in place, not replaced
        HostSettingsFile f("/dev/null");
        CHECK(f.write("x") && f.commit());
    }
    CHECK(fs::is_character_file("/dev/null"));

    // bbhost.toml, longer than the disk has room for.
    const fs::path conf = dir / "conf";
    fs::create_directories(conf);
    const fs::path toml = conf / "bbhost.toml";
    CHECK(config_write_template(toml.string()));
    const std::string before = read_all(toml);
    CHECK(before.size() > 4096);
    {
        FullDisk full(1024);
        CHECK(!config_set_values(toml.string(), {{"online", "online_id", "\"Someone\""}}));
        CHECK(!config_write_template(toml.string()));
    }
    CHECK(read_all(toml) == before && files_in(conf) == 1);
    CHECK(config_set_values(toml.string(), {{"online", "online_id", "\"Someone\""}}));
    CHECK(read_all(toml).find("online_id = \"Someone\"") != std::string::npos && files_in(conf) == 1);
    // One that cannot be read, a folder in its place here (root reads any file).
    fs::create_directories(conf / "folder.toml");
    CHECK(!config_set_values((conf / "folder.toml").string(), {{"online", "online_id", "\"x\""}}));
    if (::geteuid() != 0) {
        const std::string whole = read_all(toml);
        CHECK(::chmod(toml.c_str(), 0) == 0);
        CHECK(!config_set_values(toml.string(), {{"online", "online_id", "\"x\""}}));
        CHECK(::chmod(toml.c_str(), 0644) == 0);
        CHECK(read_all(toml) == whole);
        // A folder that takes no new files: written in place.
        CHECK(::chmod(conf.c_str(), 0555) == 0);
        CHECK(config_set_values(toml.string(), {{"online", "online_id", "\"Again\""}}));
        CHECK(::chmod(conf.c_str(), 0755) == 0);
        CHECK(read_all(toml).find("online_id = \"Again\"") != std::string::npos);
    }

    // The trophies: an unlock with no room keeps the ones on disk.
    const fs::path data = dir / "data";
    trophies_set_data_dir(data.string());
    for (int id = 1; id <= 20; ++id) CHECK(trophy_unlock(id, nullptr));
    const std::string twenty = read_all(data / "trophies.toml");
    {
        FullDisk full(300);
        CHECK(trophy_unlock(21, nullptr));
    }
    CHECK(read_all(data / "trophies.toml") == twenty && files_in(data) == 1);
    CHECK(trophy_unlock(22, nullptr));  // with room again: both are written
    trophies_set_data_dir((dir / "elsewhere").string());
    trophies_set_data_dir(data.string());
    CHECK(trophy_count().unlocked == 22);

    std::error_code ec;
    fs::remove_all(dir, ec);
    if (g_failures) {
        std::fprintf(stderr, "%d failures\n", g_failures);
        return 1;
    }
    std::printf("settings file: ok\n");
    return 0;
}
