// The patches that ship (patches/*.toml), read as the game reads them
// (engine/patch_manifest_file.h): the ones on by default - their own [patch]
// enabled on, nothing in bbhost.toml - are exactly the list below, and Enable
// Screen Space Reflections is not among them. A manifest without `enabled`
// reads as on, so a dropped line, a typo in it or a parser change that turns a
// patch on for every player fails here first. Nor does anything a player
// starts from turn one on: the first-start template (config_write_template)
// and the example config the packages ship have no [patches] key set to true.
#include "core/config.h"
#include "engine/patch_manifest_file.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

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

// The patches on by their own switch as of v0.2.25, each with the setting it
// also waits for ("" none): one more or one fewer is a decision, made here.
const std::map<std::string, std::string> kOnByDefault = {
    {"easier-run-range", ""},
    {"ingame-post-processors", "streaming.all_post_processors"},
    {"quick-reentry", "loading.quick_reentry"},
};

// The [patches] keys a config file sets to on.
std::set<std::string> patches_turned_on(const fs::path& file) {
    std::map<std::string, std::string> kv;
    std::string err;
    std::set<std::string> on;
    if (!config_parse_toml(file.string(), &kv, &err)) {
        std::printf("  %s: %s\n", file.string().c_str(), err.c_str());
        CHECK(false);
        return on;
    }
    for (const auto& [k, v] : kv) {
        if (k.rfind("patches.", 0) == 0 && !(v == "false" || v == "0" || v == "\"false\"")) on.insert(k);
    }
    return on;
}

}  // namespace

int main() {
    std::map<std::string, std::string> on;  // name -> option
    std::set<std::string> seen;
    for (const auto& e : fs::directory_iterator(BB_PATCHES_DIR)) {
        if (e.path().extension() != ".toml") continue;
        patch_file::Manifest m;
        std::string err;
        const bool ok = patch_file::parse(e.path().string(), &m, &err);
        CHECK(ok);
        if (!ok) {
            std::printf("  %s: %s\n", e.path().string().c_str(), err.c_str());
            continue;
        }
        CHECK(seen.insert(m.name).second);  // one file a name
        if (m.enabled) on[m.name] = m.option;
    }
    CHECK(seen.size() > kOnByDefault.size());
    for (const auto& [name, option] : on) {
        if (!kOnByDefault.count(name)) std::printf("  %s is on by default and not on the list\n", name.c_str());
        else if (kOnByDefault.at(name) != option) std::printf("  %s now waits for \"%s\"\n", name.c_str(), option.c_str());
    }
    for (const auto& [name, option] : kOnByDefault) {
        if (!on.count(name)) std::printf("  %s is on the list and not on by default\n", name.c_str());
    }
    CHECK(on == kOnByDefault);
    // Screen Space Reflections is a setting now (engine/patch_manifest.cpp's
    // ssr): no file of its own.
    CHECK(seen.count("screen-space-reflections") == 0);
    // The two "(Perf Increase)" patches left the list (2026-11-06): rgba8f
    // colour space lives on as bbhost's own scene-rgba8 (plugin API 18).
    CHECK(seen.count("rgba8f-color-space") == 0);
    CHECK(seen.count("lower-specific-renders") == 0);
    // 50% Text scale is the Text scale setting (2026-11-13): no file of its own.
    CHECK(seen.count("text-scale-50") == 0);
    // Disable Camera Auto Rotation is Camera auto-rotate's Off (2026-12-21): no
    // file of its own. Auto-Refill From Storage is one: it refills at every area
    // reload, where the Auto-Replenish Items setting adds items to the refill
    // the game makes after a death and in the Hunter's Dream.
    CHECK(seen.count("disable-camera-auto-rotation") == 0);
    CHECK(seen.count("auto-refill-from-storage") == 1);

    // The guard catches a dropped line: Smaller Hunter's own file without its
    // `enabled = false` reads as on.
    const fs::path dir = fs::temp_directory_path() / ("patch_defaults_test." + std::to_string(::getpid()));
    fs::create_directories(dir);
    {
        std::ifstream in(fs::path(BB_PATCHES_DIR) / "smaller-hunter.toml");
        std::stringstream all;
        all << in.rdbuf();
        std::string text = all.str(), kept;
        int dropped = 0;
        std::istringstream lines(text);
        for (std::string line; std::getline(lines, line);) {
            if (line.rfind("enabled", 0) == 0) {
                ++dropped;
                continue;
            }
            kept += line + "\n";
        }
        CHECK(dropped == 1);
        std::ofstream(dir / "without-enabled.toml") << kept;
        patch_file::Manifest m;
        std::string err;
        CHECK(patch_file::parse((dir / "without-enabled.toml").string(), &m, &err));
        CHECK(m.name == "smaller-hunter" && m.enabled);
    }

    // The built-in Performance patch (engine/performance_v3_sites.inc, always
    // on) leaves the scene's depth and G-buffer copies to the game: none of its
    // sites writes the three calls of the copy recorder (0x268f180) in the
    // scene's render, which the list turned into NOPs. Without them SSAO,
    // depth of field and the passes after the G-buffer read a target nothing
    // wrote that frame.
    // Nor does one take an effect of the game's out (engine/renderer_switches.h):
    // the places where the scene renderer's set-up turns the reflections'
    // neighbours on, the skin's target and the debug menu's "Force Disable" of
    // it, the sea wave's threshold, YEBIS's light shafts. Nor the lit scene's
    // format, which Colour precision decides.
    {
        const std::vector<patch_file::Site> perf = {
#include "engine/performance_v3_sites.inc"
        };
        constexpr std::uint64_t kCopyCalls[] = {0x026a10c0, 0x026a2829, 0x026a283f};  // 5-byte calls each
        struct Span {
            std::uint64_t at, bytes;
            const char* what;
        };
        constexpr Span kEffects[] = {{0x026c4659, 8, "the sea waves' switch"},          {0x026c4c68, 8, "skin lighting's switch"},
                                     {0x026c4fd0, 8, "the water interaction's switch"}, {0x026c513f, 8, "the light scattering's switch"},
                                     {0x026c4bf8, 4, "skin lighting's target"},         {0x058b0870, 1, "skin lighting's Force Disable"},
                                     {0x026a9579, 4, "the sea waves' threshold"},       {0x00fd3420, 0xa4, "the light shafts' enable"},
                                     {0x026c4074, 4, "the lit scene's format"}};
        int over = 0;
        for (const patch_file::Site& s : perf) {
            CHECK(s.expect.size() == s.bytes.size() && !s.bytes.empty());
            for (const std::uint64_t call : kCopyCalls) {
                if (s.address < call + 5 && call < s.address + s.bytes.size()) {
                    std::printf("  performance site %s (0x%llx) writes the copy call at 0x%llx\n", s.id.c_str(),
                                static_cast<unsigned long long>(s.address), static_cast<unsigned long long>(call));
                    ++over;
                }
            }
        }
        for (const patch_file::Site& s : perf) {
            for (const Span& e : kEffects) {
                if (s.address < e.at + e.bytes && e.at < s.address + s.bytes.size()) {
                    std::printf("  performance site %s (0x%llx) writes %s\n", s.id.c_str(), static_cast<unsigned long long>(s.address), e.what);
                    ++over;
                }
            }
        }
        CHECK(over == 0);
        CHECK(perf.size() == 162);  // the list's 177 less the camera blur's force, Model detail's, the three copies, the effects' nine and the lit scene's format
    }

    // What a player starts from turns nothing on.
    CHECK(config_write_template((dir / "template.toml").string()));
    CHECK(patches_turned_on(dir / "template.toml").empty());
    CHECK(patches_turned_on(fs::path(BB_PATCHES_DIR).parent_path() / "bbhost.example.toml").empty());
    fs::remove_all(dir);

    std::printf("patch_defaults_test: %zu manifests, %zu on by default; %s\n", seen.size(), on.size(), g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
