// core/trophies.h: unlocks saved and read back, the platinum given when the
// base game's 1-33 are unlocked (the DLC's 34-39 not needed), the old
// trophies.txt carried over, and a reset that keeps a backup.
#include "core/trophies.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

void host_log(const char* fmt, ...) { (void)fmt; }

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
}  // namespace

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(argc > 1 ? argv[1] : "trophies_test_dir");
    fs::remove_all(dir);
    fs::create_directories(dir);
    {
        std::ofstream old(dir / "trophies.txt");
        old << "14 1000\n29 2000\n";
    }
    trophies_set_data_dir(dir.string());
    std::int64_t when = 0;
    expect(trophy_unlocked(14, &when) && when == 1000, "the old file's unlocks carried over");
    expect(fs::exists(dir / "trophies.toml"), "carried over into trophies.toml");
    expect(trophy_defs().size() == 40, "40 trophies");
    int plat = 0;
    expect(!trophy_unlock(14, &plat) && plat == -1, "an unlocked one again: false");
    for (int id = 34; id <= 39; ++id) trophy_unlock(id, &plat);
    expect(plat == -1 && !trophy_unlocked(0, nullptr), "the DLC alone: no platinum");
    for (int id = 1; id <= 32; ++id) {
        trophy_unlock(id, &plat);
        if (plat != -1) break;
    }
    expect(plat == -1 && !trophy_unlocked(0, nullptr), "32 of 33: no platinum yet");
    expect(trophy_unlock(33, &plat) && plat == 0 && trophy_unlocked(0, nullptr), "the 33rd: the platinum");
    const TrophyCount c = trophy_count();
    expect(c.unlocked == 40 && c.total == 40 && c.by_grade_unlocked[1] == 1, "every one counted");
    // Read back from the file by a fresh load.
    trophies_set_data_dir((dir / "elsewhere").string());
    trophies_set_data_dir(dir.string());
    expect(trophy_count().unlocked == 40, "read back from trophies.toml");
    TrophyDef d{};
    int popups = 0;
    while (trophy_take_popup(d, when)) ++popups;
    expect(popups == 38, "a card for each new unlock and the platinum (not the carried-over two)");
    expect(trophies_reset() && trophy_count().unlocked == 0, "reset");
    expect(fs::exists(dir / "trophies.toml.bak") && !fs::exists(dir / "trophies.txt"), "reset keeps a backup, drops the old file");
    trophies_set_data_dir((dir / "elsewhere").string());
    trophies_set_data_dir(dir.string());
    expect(trophy_count().unlocked == 0, "the reset holds after a fresh read");
    fs::remove_all(dir);
    if (failures) return 1;
    std::printf("trophies_test ok\n");
    return 0;
}
