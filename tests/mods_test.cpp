// core/mods: the mods folder's packages - both layouts (dvdroot_ps4 inside the
// mod's folder, or the game folders at its top as JSGME's mods are), any
// folder name in [mods] and [mod_order], mod.toml's enabled = false, the load
// order (the last loaded wins: the overlay gets it the other way round), and
// the example mod.
#include "core/config.h"
#include "core/mods.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

void touch(const fs::path& p, const char* text = "x") {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << text;
}

const ModInfo* find(const std::vector<ModInfo>& v, const std::string& folder) {
    for (const ModInfo& m : v) {
        if (m.folder == folder) return &m;
    }
    return nullptr;
}

}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / "bbhost_mods_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    touch(root / "Snow Mod" / "dvdroot_ps4" / "map" / "a.txt");
    touch(root / "Snow Mod" / "dvdroot_ps4" / "map" / "b.txt");
    touch(root / "00 KYO'S FPS MOD LITE" / "map" / "m24" / "c.txt");  // JSGME's layout
    touch(root / "00 KYO'S FPS MOD LITE" / "desktop.ini");
    touch(root / "notes" / "readme.txt");  // not a mod: no game folders, no mod.toml
    touch(root / "Off Mod" / "mod.toml", "name = \"Off\"\nenabled = false\n");
    touch(root / "Off Mod" / "dvdroot_ps4" / "menu" / "d.txt");
    touch(root / "a=b" / "dvdroot_ps4" / "chr" / "e.txt");  // a name [mods] cannot hold
    check(mods_make_example(root.string()), "the example is written");
    check(fs::exists(root / "Example-Mod" / "README.txt") && fs::exists(root / "Example-Mod" / "mod.toml"), "the example's files");
    check(mods_make_example(root.string()), "an example already there is left");

    check(mods_key("snow-mod_2") == "snow-mod_2", "a bare key stays bare");
    check(mods_key("Snow Mod") == "\"Snow Mod\"", "any other name is quoted");

    std::vector<ModInfo> v = mods_scan(root.string());
    check(v.size() == 5, "five mods (notes is not one)");
    const ModInfo* snow = find(v, "Snow Mod");
    const ModInfo* kyo = find(v, "00 KYO'S FPS MOD LITE");
    const ModInfo* off = find(v, "Off Mod");
    const ModInfo* ex = find(v, "Example-Mod");
    const ModInfo* eq = find(v, "a=b");
    check(snow && snow->has_files && !snow->bare && snow->file_count == 2 && snow->enabled && snow->switchable, "dvdroot_ps4 layout");
    check(kyo && kyo->has_files && kyo->bare && kyo->file_count == 1 && kyo->enabled && kyo->switchable, "JSGME layout, name with ' and spaces");
    check(off && !off->enabled && off->name == "Off", "mod.toml's enabled = false");
    check(ex && !ex->enabled && ex->has_files && !ex->bare, "the example is off");
    check(eq && !eq->switchable, "a name with = cannot be switched");
    check(!find(v, "notes"), "a folder with no game folders is not a mod");

    // Switches and the order from bbhost.toml, keys quoted as the launcher writes them.
    config_value_set("mods.\"Off Mod\"", "true");
    config_value_set("mods.\"Snow Mod\"", "true");
    config_value_set("mod_order.\"Snow Mod\"", "2");
    config_value_set("mod_order.\"00 KYO'S FPS MOD LITE\"", "1");
    v = mods_scan(root.string());
    check(v.size() == 5 && v[0].folder == "00 KYO'S FPS MOD LITE" && v[1].folder == "Snow Mod", "the order: ordered mods first, by their place");
    check(find(v, "Off Mod") && find(v, "Off Mod")->enabled, "[mods] wins over mod.toml's enabled");

    std::vector<bool> bare;
    const std::vector<std::string> dirs = mods_enabled_dirs(root.string(), &bare);
    // Enabled, in load order: KYO (1), Snow (2), then by name: a=b, Off Mod (Example is off).
    check(dirs.size() == 4 && bare.size() == 4, "four enabled");
    if (dirs.size() == 4 && bare.size() == 4) {
        check(fs::path(dirs.back()).filename() == "00 KYO'S FPS MOD LITE" && bare.back(), "the first loaded is read last");
        check(fs::path(dirs[2]).filename() == "Snow Mod" && !bare[2], "then the second");
        check(fs::path(dirs[0]).filename() == "Off Mod" && fs::path(dirs[1]).filename() == "a=b", "the last loaded is read first: it wins");
    }
    fs::remove_all(root, ec);
    std::printf("%s\n", g_fail ? "mods_test: FAILED" : "mods_test: ok");
    return g_fail ? 1 : 0;
}
