// examples/plugins/draw_probe (plugin API 31's per-draw hook's example) on a
// host of our own: no game, no GPU. Loaded as the host loads plugins, with a
// config naming a pass to hide, one to draw as lines, one to draw with no face
// culled (a rasterizer description made once), one whose draws of a
// pixel shader take an edited source, and two textures to swap; then handed
// draws as the GX trace makes them. Checked: it asks for nothing on a host
// older than API 31 and is opt-in; a hidden pass's draws dropped and a lined
// one's restyled BB_DRAW_LINES, other passes' and untagged draws left alone;
// the shader's own source asked for until met, then handed back as
// "<shader>#1" with its first output tinted, and from then on that shader's
// draws in the edit pass - and only those - given variant 1; the texture to
// bind found by its name and bound, by a swap, in every slot whose view is
// the one to replace, and in a swap_all pass's first four slots; one frame's
// draws listed by pass once the frame after it began.
//
//   draw_probe_test <draw_probe.so>
#include "bbhost_plugin.h"

#include <dlfcn.h>

#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static int g_failures = 0;
#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

namespace {

const char* const kShader = "GXTest.ppo@0b0acf50.ps";
const char* const kSource =
    "// 0b0acf50\nstatic float4 mrt0;\nvoid lifted_main() {\n    mrt0 = 1.0f.xxxx;\n    return;\n}\n\n"
    "float4 main() : SV_Target0 {\n    lifted_main();\n    return mrt0;\n}\n";

struct Host {
    std::map<std::string, std::string> config = {{"draw_probe.list_frame", "2"},       {"draw_probe.hide", "3e/05"},
                                                 {"draw_probe.lines", "3e0c"},         {"draw_probe.edit", "3e/04"},
                                                 {"draw_probe.edit_shader", kShader},  {"draw_probe.swap_from", "wall"},
                                                 {"draw_probe.swap_to", "floor"},      {"draw_probe.no_cull", "3e/07"},
                                                 {"draw_probe.swap_all", "3e/08"},     {"draw_probe.wire", "3e/09"}};
    void (*frame_fn)(void*) = nullptr;
    BbDrawFn draw_fn = nullptr;
    void* draw_user = nullptr;
    int sources_asked = 0, met_after = 2, names_asked = 0, states_made = 0;
    std::vector<std::pair<std::string, std::string>> overrides;  // (shader, text)
    std::vector<std::string> log;
} H;

void fake_log(const char* fmt, ...) {
    char b[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    H.log.push_back(b);
}
const char* fake_config(const char* key) {
    static std::string v;
    const auto it = H.config.find(key);
    v = it == H.config.end() ? "" : it->second;
    return v.c_str();
}
int fake_on_frame(void (*fn)(void*), void*) {
    H.frame_fn = fn;
    return 0;
}
int fake_on_draw(const char* name, BbDrawFn fn, void* user) {
    CHECK(std::strcmp(name, "draw_probe") == 0);
    H.draw_fn = fn;
    H.draw_user = user;
    return 0;
}
int fake_texture_name(std::uint64_t view, std::uint32_t id, char* out, std::size_t n) {
    ++H.names_asked;
    CHECK(view == 0x7000000000ull + id);
    const char* name = id == 10 ? "m24_00_0000.tpfbhd/m24_00_wall_a" : id == 11 ? "m24_00_0000.tpfbhd/m24_00_floor_b" : "parts/other";
    std::snprintf(out, n, "%s", name);
    return 0;
}
int fake_draw_state(std::uint32_t id, void* out, std::size_t size) {
    std::memset(out, 0, size);
    if ((id >> 30) == BB_STATE_RASTER && size >= sizeof(BbRasterState)) static_cast<BbRasterState*>(out)->cull = 2;
    return static_cast<int>(id >> 30);
}
std::uint32_t fake_draw_state_make(std::uint32_t kind, const void* desc, std::size_t size) {
    ++H.states_made;
    const auto* rs = static_cast<const BbRasterState*>(desc);
    CHECK(kind == BB_STATE_RASTER && size == sizeof(BbRasterState) && rs->cull == 0);
    return BB_STATE_RASTER << 30 | (rs->fill ? 78u : 77u);  // the wireframe's own id
}
int fake_shader_source(const char* shader, const char** hlsl, std::size_t* size) {
    CHECK(std::strcmp(shader, kShader) == 0);
    if (++H.sources_asked < H.met_after) return 1;  // not met yet
    *hlsl = kSource;
    *size = std::strlen(kSource);
    return 0;
}
int fake_shader_override(const char* name, const char* shader, const char* hlsl) {
    CHECK(std::strcmp(name, "draw_probe") == 0);
    H.overrides.emplace_back(shader, hlsl ? hlsl : "");
    return 0;
}
int fake_shader_state(const char*, const char*, char* why, std::size_t n) {
    if (why && n) why[0] = 0;
    return BB_SHADER_TAKEN;
}

BbHostApi make_api(std::uint32_t version) {
    BbHostApi api{};
    api.version = version;
    api.size = version >= 31 ? sizeof(BbHostApi) : static_cast<std::uint32_t>(offsetof(BbHostApi, on_draw));
    api.log = &fake_log;
    api.config = &fake_config;
    api.on_frame = &fake_on_frame;
    api.shader_override = &fake_shader_override;
    api.shader_state = &fake_shader_state;
    api.shader_source = &fake_shader_source;
    if (version >= 31) {
        api.on_draw = &fake_on_draw;
        api.draw_texture_name = &fake_texture_name;
        api.draw_state = &fake_draw_state;
        api.draw_state_make = &fake_draw_state_make;
    }
    return api;
}

// A GX draw of pass cat/sub (0xff: untagged) in `frame`, binding the views `ids` in the pixel stage's slots 0, 1...
BbDraw draw(unsigned cat, unsigned sub, std::uint32_t frame, const char* ps, std::vector<std::uint32_t> ids = {}) {
    BbDraw d{};
    d.size = sizeof d;
    d.from = BB_DRAW_FROM_GX;
    d.tagged = cat != 0xff;
    d.category = static_cast<std::uint8_t>(cat);
    d.sub = static_cast<std::uint8_t>(sub);
    d.key = (cat << 22) | (sub << 16);
    d.frame = frame;
    d.count = 3;
    d.instances = 1;
    d.blend = 1u << 30 | 1;
    d.raster = 3u << 30 | 5;
    d.shader[BB_STAGE_PS] = ps;
    for (std::size_t k = 0; k < ids.size(); ++k) {
        d.view[k].view = 0x7000000000ull + ids[k];
        d.view[k].id = ids[k];
        d.view[k].stage = BB_STAGE_PS;
        d.view[k].slot = static_cast<std::uint8_t>(k);
    }
    d.n_views = static_cast<std::uint32_t>(ids.size());
    return d;
}
BbDrawEdit offer(const BbDraw& d) {
    BbDrawEdit e{};
    e.size = sizeof e;
    H.draw_fn(&d, &e, H.draw_user);
    return e;
}
bool logged(const char* part) {
    for (const std::string& l : H.log)
        if (l.find(part) != std::string::npos) return true;
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: draw_probe_test <draw_probe.so>\n");
        return 2;
    }
    void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::fprintf(stderr, "cannot load %s: %s\n", argv[1], dlerror());
        return 1;
    }
    const auto* info = static_cast<const BbPluginInfo*>(dlsym(lib, "bb_plugin_info"));
    const auto image = reinterpret_cast<int (*)(const BbHostApi*)>(dlsym(lib, "bb_plugin_image"));
    CHECK(info && image);
    if (!info || !image) return 1;
    CHECK(std::strcmp(info->name, "draw_probe") == 0 && (info->flags & BB_PLUGIN_OPT_IN));

    // An API 30 host: refused before it asks for anything.
    const BbHostApi old = make_api(30);
    CHECK(image(&old) != 0 && !H.draw_fn && !H.frame_fn);

    const BbHostApi api = make_api(31);
    CHECK(image(&api) == 0 && H.draw_fn && H.frame_fn);
    if (!H.draw_fn || !H.frame_fn) return 1;

    // Hidden, lined, and left alone (another pass; untagged).
    CHECK(offer(draw(0x3e, 5, 100, kShader)).drop == 1);
    const BbDrawEdit lined = offer(draw(0x3e, 0x0c, 100, kShader));
    CHECK(lined.style == BB_DRAW_LINES && !lined.drop);
    const BbDrawEdit other = offer(draw(0x3e, 6, 100, kShader)), untagged = offer(draw(0xff, 0xff, 100, kShader));
    CHECK(!other.drop && !other.style && !other.variant && !untagged.drop && !untagged.style);

    // No face culled: the plugin's own description, made once for the game's.
    const BbDrawEdit nc = offer(draw(0x3e, 7, 100, kShader)), nc2 = offer(draw(0x3e, 7, 100, kShader));
    CHECK(nc.raster == (BB_STATE_RASTER << 30 | 77) && nc2.raster == nc.raster && H.states_made == 1 && !nc.blend);
    CHECK(offer(draw(0x3e, 6, 100, kShader)).raster == 0);
    // A wireframe that writes the depth: another description, made once too.
    const BbDrawEdit wf = offer(draw(0x3e, 9, 100, kShader)), wf2 = offer(draw(0x3e, 9, 100, kShader));
    CHECK(wf.raster == (BB_STATE_RASTER << 30 | 78) && wf2.raster == wf.raster && H.states_made == 2 && !wf.style);

    // The edit: no variant until its source is handed over (on_frame, once the shader is met).
    CHECK(offer(draw(0x3e, 4, 100, kShader)).variant == 0);
    H.frame_fn(nullptr);  // not met yet
    CHECK(H.overrides.empty());
    H.frame_fn(nullptr);  // met: patched and handed over as "<shader>#1"
    CHECK(H.sources_asked == 2 && H.overrides.size() == 1);
    if (!H.overrides.empty()) {
        CHECK(H.overrides[0].first == std::string(kShader) + "#1");
        const std::string& t = H.overrides[0].second;
        const std::size_t call = t.rfind("    lifted_main();\n");
        CHECK(call != std::string::npos && t.compare(call + 19, 14, "    mrt0.rgb =") == 0 && t.find("return mrt0;") != std::string::npos);
    }
    H.frame_fn(nullptr);
    CHECK(H.sources_asked == 2);  // never again
    CHECK(offer(draw(0x3e, 4, 100, kShader)).variant == 1);
    CHECK(offer(draw(0x3e, 4, 100, "GXOther.ppo@11111111.ps")).variant == 0);  // another shader in the pass
    CHECK(offer(draw(0x3e, 6, 100, kShader)).variant == 0);                    // the shader in another pass

    // The swap: nothing until the texture to bind is seen; then it goes in every slot the replaced one has.
    CHECK(offer(draw(0x3e, 6, 100, kShader, {12, 10})).n_swaps == 0);
    offer(draw(0x3e, 6, 100, kShader, {11}));
    const BbDrawEdit sw = offer(draw(0x3e, 6, 100, kShader, {12, 10}));
    CHECK(sw.n_swaps == 1 && sw.swap[0].stage == BB_STAGE_PS && sw.swap[0].slot == 1 && sw.swap[0].id == 11 &&
          sw.swap[0].view == 0x7000000000ull + 11);
    const int asked = H.names_asked;
    offer(draw(0x3e, 6, 100, kShader, {12, 10, 11}));
    CHECK(H.names_asked == asked);  // a view's name asked once
    CHECK(asked == 3);
    // swap_all: a pass's draws have their first four textures swapped for the one to bind (not that one itself).
    const BbDrawEdit all = offer(draw(0x3e, 8, 100, kShader, {12, 11, 13, 14, 15, 16}));
    CHECK(all.n_swaps == 4 && all.swap[0].slot == 0 && all.swap[1].slot == 2 && all.swap[2].slot == 3 && all.swap[3].slot == 4);
    for (std::uint32_t k = 0; k < all.n_swaps; ++k) CHECK(all.swap[k].id == 11);

    // The list: frames 100 and 101 have scene draws - each counted as the next
    // one's first scene draw comes in - so at 102's the next frame, 103, is the
    // one listed, logged once 104 began.
    offer(draw(0x3e, 6, 101, kShader));
    offer(draw(0x3e, 6, 102, kShader));
    offer(draw(0x3e, 5, 103, kShader));
    offer(draw(0x3e, 6, 103, kShader, {10}));
    offer(draw(0xff, 0xff, 103, nullptr));
    offer(draw(0x3e, 6, 104, kShader));
    H.frame_fn(nullptr);
    CHECK(logged("draw_probe: frame 103's draws (after the 2 frames with scene draws before it): 3 (0 past the list)"));
    CHECK(logged("draw_probe: pass 3e/05: 1 draws") && logged("draw_probe: pass 3e/06: 1 draws") &&
          logged("draw_probe: not from a render queue item: 1 draws"));
    CHECK(logged("ps t0 m24_00_0000.tpfbhd/m24_00_wall_a"));
    dlclose(lib);
    if (g_failures) {
        std::fprintf(stderr, "%d failures\n", g_failures);
        for (const std::string& l : H.log) std::fprintf(stderr, "  %s\n", l.c_str());
        return 1;
    }
    std::printf("draw probe plugin: ok (%zu log lines)\n", H.log.size());
    return 0;
}
