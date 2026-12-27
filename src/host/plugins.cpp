#include "host/plugins.h"
#include "host/plugin_address.h"

#include "bbhost_plugin.h"
#include "core/config.h"
#include "core/elf.h"
#include "core/imports.h"
#include "core/legacy_cpu.h"
#include "core/memory.h"
#include "core/portable.h"
#include "engine/addr.h"
#include "engine/camera.h"
#include "engine/camera_target.h"
#include "engine/code_store.h"
#include "engine/debug_menu.h"
#include "engine/frame_rate.h"
#include "engine/graphics_patch.h"
#include "engine/gx_resources.h"
#include "engine/gx_state.h"
#include "engine/image_changes.h"
#include "engine/image_text.h"
#include "engine/texture_origin.h"
#include "decomp/events/flag_store.h"
#include "decomp/gx/render_queue.h"
#include "decomp/tasks/runner.h"
#include "gcn/container.h"
#include "engine/event_flags.h"
#include "engine/player_data.h"
#include "engine/plugin_dialog.h"
#include "engine/world_chr.h"
#include "engine/lua_events.h"
#include "engine/loading.h"
#include "engine/menu_pointer.h"
#include "engine/world_pause.h"
#include "engine/paramdef.h"
#include "engine/params.h"
#include "engine/patch_manifest.h"
#include "bbhost/engine/symbols.hpp"
#include "bbhost/sdk.hpp"
#include "core/thunk.h"
#include "guest_abi.h"
#include "hle/fs.h"
#include "hle/modules.h"
#include "hle/np.h"
#include "host/audio_crush.h"
#include "host/bindings.h"
#include "host/chr_hooks.h"
#include "host/chr_sets.h"
#include "host/options.h"
#include "host/plugin_files.h"
#include "host/plugin_panel.h"
#include "host/ruleset.h"
#include "host/pixel_cutaway.h"
#include "host/draw_hooks.h"
#include "host/render_api.h"
#include "host/render_hooks.h"
#include "host/shader_overrides.h"
#include "host/scene_look.h"
#include "host/stable_list.h"
#include "host/script_hooks.h"
#include "host/task_hooks.h"
#include "host/updater.h"
#include "host/window.h"
#include "host/overlay.h"
#include "log.h"

#include <x86intrin.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {

// A library function a plugin has replaced (register_hle), and what was there.
struct Replaced {
    std::string name;
    void* fn = nullptr;
    RegisteredHle was;
};

struct Plugin {
    std::string name, path;
    void* handle = nullptr;
    int (*init)(const BbHostApi*) = nullptr;
    int (*image)(const BbHostApi*) = nullptr;
    const BbPluginInfo* info = nullptr;
    const BbOption* options = nullptr;  // bb_plugin_options, ended by a zero type
    bool official = false;  // signed with the release key
    bool visitor = false;   // off, but loaded to play other players' worlds (BB_PLUGIN_ADOPTS_RULES)
    bool dormant = false;   // off, but loaded to be turned on in game (BB_PLUGIN_LIVE_SWITCH); main thread
    int shader_owner = 0;   // its shader overrides' owner (host/shader_overrides.h): its place in the load order, from 1
    std::vector<Replaced> replaced;  // in its init
};

// A plugin that turns on and off while the game runs (BB_PLUGIN_LIVE_SWITCH):
// opt-in and not a gameplay plugin, whose rules are the session's.
bool live_switch(std::uint32_t flags) {
    return (flags & BB_PLUGIN_LIVE_SWITCH) && (flags & BB_PLUGIN_OPT_IN) && !(flags & BB_PLUGIN_GAMEPLAY);
}
// Changed by the main thread alone (a plugin loaded, one that gives up, a live switch), under the lock: its own reads need
// none. A plugin's own threads may call while the start still adds plugins, so what a call asks of the plugin it names
// (known, below) is read under it.
std::vector<Plugin> g_plugins;
std::mutex g_plugins_mu;
ElfImage* g_image = nullptr;
bool g_early = true;  // register_hle allowed
bool g_in_image = false;  // the plugins' image phase: replace_text allowed
std::string g_config_value;

struct Known {
    bool here = false, visitor = false, dormant = false;
    std::uint32_t flags = 0;
    const BbOption* options = nullptr;
};
Known known(const char* name) {
    std::lock_guard<std::mutex> lk(g_plugins_mu);
    for (const Plugin& p : g_plugins)
        if (name && p.name == name) return {true, p.visitor, p.dormant, p.info ? p.info->flags : 0, p.options};
    return {};
}

// What a plugin changes in a phase that may yet give up (drop_plugin): the library functions it replaces in its init, the
// image's bytes on the thread that runs its image phase.
std::vector<Replaced> g_replaced;
thread_local ImageChanges* t_changes = nullptr;

struct Hook {
    BbHookFn fn;
    BbHookFn2 fn2;  // version 8: hook2
    void* user;
};
// The hooks by id, from 1. The game's threads look theirs up each time a hooked function runs, while the main thread may
// add more (a plugin that places one from a callback): one added never moves (host/stable_list.h).
StableList<Hook, 64, 256> g_hooks;
std::mutex g_hook_mu;  // for the adding ones

void* sym(void* handle, const char* name) {
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name));
#else
    return dlsym(handle, name);
#endif
}

void* open_lib(const std::string& path, std::string* err) {
#if defined(_WIN32)
    HMODULE h = LoadLibraryA(path.c_str());
    if (!h) *err = "error " + std::to_string(GetLastError());
    return h;
#else
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) *err = dlerror();
    return h;
#endif
}

void close_lib(void* handle) {
#if defined(_WIN32)
    FreeLibrary(static_cast<HMODULE>(handle));
#else
    dlclose(handle);
#endif
}

// --- the API -----------------------------------------------------------

void api_log(const char* fmt, ...) {
    char line[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    host_log("plugin: %s", line);
}

const char* api_config(const char* key) {
    g_config_value = key ? config_value(key) : "";
    return g_config_value.c_str();
}

const char* api_data_dir() { return hle_fs_data_root(); }
const char* api_mods_dir() { return hle_fs_mods_root(); }

int api_register_hle(const char* name, void* fn) {
    if (!g_early || !name || !fn) return 1;
    g_replaced.push_back({name, fn, registered_hle(name)});
    register_hle_fn(name, fn);
    host_log("plugin: %s replaced by a plugin", name);
    return 0;
}

const char* api_eboot_sha256() { return g_image ? g_image->sha256.c_str() : ""; }
int api_eboot_is_109() { return g_image && g_image->sha256 == kEboot109Sha256; }

// A Binary Ninja address inside the image, else (above the image's own
// range) a runtime address as given.
std::uint64_t runtime_of(std::uint64_t bn, std::size_t n) {
    if (!g_image) return 0;
    const GuestMemory& mem = g_image->mem;
    if (bn >= kPreferredGuestSlide && bn - kPreferredGuestSlide + n <= mem.size) return mem.slide + (bn - kPreferredGuestSlide);
    return 0;
}

std::uint64_t api_guest_addr(std::uint64_t bn) { return api_eboot_is_109() ? runtime_of(bn, 1) : 0; }

// A Binary Ninja address inside the image, else a runtime address: above the
// image, or anywhere the guest has mapped - under Windows its heaps lie below
// the slid image too (host/plugin_address.h).
int api_read(std::uint64_t bn, void* out, std::size_t n) {
    if (!g_image) return 1;
    const std::uint64_t at = plugin_address::read_address(bn, n, g_image->mem.slide, g_image->mem.size,
                                                          [](std::uint64_t a, std::size_t len) { return hle_kernel_va_mapped(a, len); });
    if (!at) return 1;
    if (!host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(at)), out, n)) return 1;
    // The game's code reads as the game has it where a site was rewritten
    // for this processor (core/legacy_cpu.h).
    if (legacy_cpu_meets(at, n)) legacy_cpu_original(at, n, static_cast<std::uint8_t*>(out));
    return 0;
}

int api_write(std::uint64_t bn, const void* data, std::size_t n) {
    const std::uint64_t at = runtime_of(bn, n);
    if (!at || !api_eboot_is_109()) return 1;
    if (legacy_cpu_meets(at, n)) {
        // A site rewritten for this processor (core/legacy_cpu.h): its jump would break.
        host_log("plugin: a write to 0x%llx refused: it covers a site rewritten for this processor (api_patch can replace it)",
                 static_cast<unsigned long long>(bn));
        return 1;
    }
    GuestMemory& mem = g_image->mem;
    const std::uint64_t lo = at & ~0xfffull, hi = (at + n + 0xfff) & ~0xfffull;
    if (!guest_protect_rw(&mem, lo, hi - lo)) return 2;
    if (t_changes) t_changes->note(*g_image, at, n);
    std::memcpy(guest_ptr(mem, at), data, n);
    return 0;
}

// Version 11 (engine/image_text.h).
int api_replace_text(const BbText* texts, std::size_t count) {
    if (!g_in_image || !g_image || !api_eboot_is_109() || (!texts && count)) return -1;
    std::vector<ImageText> items;
    items.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (texts[i].bn_addr < kPreferredGuestSlide || !texts[i].text) continue;
        ImageText t;
        t.at = texts[i].bn_addr - kPreferredGuestSlide;
        for (const std::uint16_t* c = texts[i].text; *c && t.text.size() < 4096; ++c) t.text.push_back(static_cast<char16_t>(*c));
        items.push_back(std::move(t));
    }
    const ImageTextResult r = image_replace_text(g_image, items.data(), items.size(), t_changes);
    host_log("plugin: text: %zu strings replaced (%zu instructions, %zu pointers); %zu named by nothing found, %zu refused",
             r.strings, r.leas, r.pointers, r.unreferenced, r.rejected + (count - items.size()));
    return static_cast<int>(r.leas + r.pointers);
}

int api_patch(std::uint64_t bn, const void* expect, const void* bytes, std::size_t n) {
    const std::uint64_t at = runtime_of(bn, n);
    if (!at || !api_eboot_is_109()) return 1;
    GuestMemory& mem = g_image->mem;
    auto* p = static_cast<std::uint8_t*>(guest_ptr(mem, at));
    // Against the bytes as the game has them; a site rewritten for this
    // processor (core/legacy_cpu.h) is given up to a patch that replaces it
    // whole, and refused to one that would cut its jump.
    std::vector<std::uint8_t> have(n);
    legacy_cpu_original(at, n, have.data());
    if (std::memcmp(have.data(), expect, n) != 0) return std::memcmp(have.data(), bytes, n) == 0 ? 0 : 1;
    if (legacy_cpu_meets(at, n) < 0) {
        host_log("plugin: a patch at 0x%llx refused: it cuts a site rewritten for this processor",
                 static_cast<unsigned long long>(bn));
        return 1;
    }
    const std::uint64_t lo = at & ~0xfffull, hi = (at + n + 0xfff) & ~0xfffull;
    if (!guest_protect_rwx(&mem, lo, hi - lo)) return 2;
    if (t_changes) t_changes->note(*g_image, at, n);
    legacy_cpu_release(at, n, "a plugin's patch");
    code_store::write(p, static_cast<const std::uint8_t*>(bytes), n, true);
    if (!guest_protect_rx(&mem, lo, hi - lo)) {
        host_log("plugin: cannot restore the protection of 0x%llx", static_cast<unsigned long long>(bn));
        std::abort();
    }
    return 0;
}

// Every plugin hook's stub calls this with its id; the saved registers are
// r9, r8, rcx, rdx, rsi, rdi.
GUEST_ABI std::int64_t hook_dispatch(std::uint64_t id, const std::uint64_t* saved) {
    const Hook* const hook = id ? g_hooks.at(id - 1) : nullptr;
    if (!hook || (!hook->fn && !hook->fn2)) return 0;  // (neither: its plugin gave up, drop_plugin)
    const Hook& h = *hook;
    if (h.fn2) {
        // The stub's frame (core/thunk.h): saved[0..5] = r9 r8 rcx rdx rsi
        // rdi, saved[-1] the return slot, xmm0-7 16 bytes apart 136 bytes
        // below saved.
        auto* regs = const_cast<std::uint64_t*>(saved);
        auto* xmm = reinterpret_cast<std::uint8_t*>(regs) - 136;
        BbHookCtx c{};
        for (int i = 0; i < 6; ++i) c.arg[i] = regs[5 - i];
        for (int i = 0; i < 8; ++i) std::memcpy(&c.xmm[i], xmm + 16 * i, 8);
        const int skip = h.fn2(&c, h.user);
        for (int i = 0; i < 6; ++i) regs[5 - i] = c.arg[i];
        for (int i = 0; i < 8; ++i) std::memcpy(xmm + 16 * i, &c.xmm[i], 8);
        if (skip) regs[-1] = c.ret;
        return skip ? 1 : 0;
    }
    const BbHookFrame f{saved[5], saved[4], saved[3], saved[2], saved[1], saved[0]};
    return h.fn(&f, h.user) ? 1 : 0;
}

// A hook of bbhost's own at a place inside a function, for what a plugin asks: it goes with a plugin that gives up at the
// start.
bool site_hook(std::uint64_t bn, const std::uint8_t* bytes, std::size_t n, void* host) {
    const std::uint64_t at = runtime_of(bn, n);
    if (!at) return false;
    if (t_changes) t_changes->note(*g_image, at, n);
    return engine_site_hook(g_image, at, bytes, n, host);
}

// A hook in the list, then the jump to it at its function's entry (`head`: the `n` bytes it takes the place of). 0, or 2
// where it can't be placed.
int add_hook(std::uint64_t at, const std::uint8_t* head, std::size_t n, const Hook& h) {
    std::lock_guard<std::mutex> lk(g_hook_mu);
    if (!g_hooks.push(h)) return 2;
    if (t_changes) t_changes->note(*g_image, at, n);
    if (engine_prologue_hook(g_image, at, head, n, reinterpret_cast<void*>(&hook_dispatch), g_hooks.size())) return 0;
    g_hooks.pop();
    return 2;
}

int api_hook(std::uint64_t bn, const void* prologue, std::size_t n, BbHookFn fn, void* user) {
    if (!fn || n < 14 || !api_eboot_is_109()) return 1;
    const std::uint64_t at = runtime_of(bn, n);
    if (!at) return 1;
    std::uint8_t have[64];
    if (n > sizeof(have)) return 1;
    legacy_cpu_original(at, n, have);  // as the game has them (core/legacy_cpu.h)
    if (std::memcmp(have, prologue, n) != 0) return 1;
    return add_hook(at, static_cast<const std::uint8_t*>(prologue), n, {fn, nullptr, user});
}

// Version 2: the engine's services.
struct FrameCallback {
    void (*fn)(void*);
    void* user;
};
std::mutex g_frame_mu;
std::vector<FrameCallback> g_frame_callbacks;  // under g_frame_mu

int api_on_frame(void (*fn)(void*), void* user) {
    if (!fn) return 1;
    std::lock_guard<std::mutex> lk(g_frame_mu);
    g_frame_callbacks.push_back({fn, user});
    return 0;
}

void* api_param_row(const char* table, std::uint32_t id, std::size_t* bytes) {
    if (!api_eboot_is_109() || !table) return nullptr;
    return params_row(table, id, bytes);
}

// "name" or "name[i]" of the table's definition, and the row it lives in.
const ParamField* param_field(const char* table, std::uint32_t id, const char* field, std::uint8_t** row, std::uint32_t* index) {
    if (!api_eboot_is_109() || !table || !field) return nullptr;
    const ParamDefinition* def = params_definition(table);
    if (!def) return nullptr;
    std::string name = field;
    *index = 0;
    if (const std::size_t br = name.find('['); br != std::string::npos) {
        *index = static_cast<std::uint32_t>(std::strtoul(name.c_str() + br + 1, nullptr, 10));
        name.resize(br);
    }
    const ParamField* f = def->field(name);
    *row = static_cast<std::uint8_t*>(params_row(table, id, nullptr));
    return f && *row ? f : nullptr;
}

int api_param_get(const char* table, std::uint32_t id, const char* field, char* out, std::size_t n) {
    std::uint8_t* row = nullptr;
    std::uint32_t index = 0;
    const ParamField* f = param_field(table, id, field, &row, &index);
    if (!f || !out || !n) return 1;
    const std::string v = paramdef_read(*f, row, index);
    if (v.empty()) return 1;
    std::snprintf(out, n, "%s", v.c_str());
    return 0;
}

int api_param_set(const char* table, std::uint32_t id, const char* field, const char* value) {
    std::uint8_t* row = nullptr;
    std::uint32_t index = 0;
    const ParamField* f = param_field(table, id, field, &row, &index);
    return f && value && paramdef_write(*f, row, value, index) ? 0 : 1;
}

int api_lua_event(const char* name) { return lua_event_queue(name) ? 0 : 1; }

int api_event_flag_get(std::uint32_t id, int* value) {
    bool v = false;
    if (!api_eboot_is_109() || !event_flag_get(id, &v)) return 1;
    if (value) *value = v ? 1 : 0;
    return 0;
}

int api_event_flag_set(std::uint32_t id, int value) { return api_eboot_is_109() && event_flag_set(id, value != 0) ? 0 : 1; }

int api_player_stat_get(const char* name, std::int64_t* value) { return api_eboot_is_109() && player_stat_get(name, value) ? 0 : 1; }
int api_player_stat_set(const char* name, std::int64_t value) { return api_eboot_is_109() && player_stat_set(name, value) ? 0 : 1; }

// Version 4: flag changes. The callbacks are only read on the main thread
// after registration (plugins register from bb_plugin_image, before the game
// runs), under the frame mutex all the same.
struct FlagCallback {
    void (*fn)(std::uint32_t, int, void*);
    void* user;
};
std::vector<FlagCallback> g_flag_callbacks;  // under g_frame_mu

int api_player_position(float xyz[3], float* yaw) { return api_eboot_is_109() && world_player_position(xyz, yaw) ? 0 : 1; }
int api_camera_get(float pos[3], float focus[3]) { return api_eboot_is_109() && world_camera(pos, focus) ? 0 : 1; }
int api_player_block(std::uint32_t* block) { return api_eboot_is_109() && world_player_block(block) ? 0 : 1; }
int api_lamp_warp(std::int32_t return_point) { return api_eboot_is_109() && world_lamp_warp_queue(return_point) ? 0 : 1; }
int api_player_warp(std::uint32_t block, const float xyz[3], float yaw) { return api_eboot_is_109() && world_player_warp_queue(block, xyz, yaw) ? 0 : 1; }
// Version 12: the loading screen, as the host's own test last saw it (engine/loading.h).
int api_loading_screen() { return loading_screen_up() ? 1 : 0; }

int api_on_camera_target(void* (*fn)(void*, void*), void* user) {
    return g_in_image && api_eboot_is_109() && camera_target::register_callback(fn, user) ? 0 : 1;
}

int api_on_event_flag(void (*fn)(std::uint32_t, int, void*), void* user) {
    if (!fn || !api_eboot_is_109()) return 1;
    {
        std::lock_guard<std::mutex> lk(g_frame_mu);
        g_flag_callbacks.push_back({fn, user});
    }
    event_flag_watch(true);
    return 0;
}

// Version 8.
std::uint64_t api_symbol(const char* name) {
    if (!api_eboot_is_109() || !name) return 0;
    const bb::NamedSymbol* s = bb::find_symbol(name);
    return s ? s->addr.bn() : 0;
}

int api_call_guest(std::uint64_t bn, BbCallRegs* regs) {
    const std::uint64_t at = api_eboot_is_109() ? runtime_of(bn, 1) : 0;
    if (!at || !regs) return 1;
    GuestCallRegs r{};
    r.fn = reinterpret_cast<void*>(static_cast<std::uintptr_t>(at));
    std::memcpy(r.ints, regs->arg, sizeof(r.ints));
    std::memcpy(r.xmm, regs->xmm, sizeof(r.xmm));
    std::memcpy(r.stack, regs->stack, sizeof(r.stack));
    hle_call_guest_regs(&r);
    regs->ret = r.ret;
    regs->ret_xmm0 = r.ret_xmm0;
    return 0;
}

int api_hook2(std::uint64_t bn, const void* prologue, std::size_t n, BbHookFn2 fn, void* user) {
    if (!fn || n < 14 || n > 64 || !api_eboot_is_109()) return 1;
    const std::uint64_t at = runtime_of(bn, n);
    if (!at) return 1;
    std::uint8_t have[64];
    legacy_cpu_original(at, n, have);  // as the game has them (core/legacy_cpu.h): what the stub runs, expanded there
    if (prologue && std::memcmp(have, prologue, n) != 0) return 1;
    return add_hook(at, have, n, {nullptr, fn, user});
}

int api_param_ids(const char* table, std::uint32_t* ids, std::size_t max, std::size_t* count) {
    return api_eboot_is_109() && table && params_ids(table, ids, max, count) ? 0 : 1;
}

struct WorldLoadCallback {
    void (*fn)(std::uint32_t, void*);
    void* user;
};
std::vector<WorldLoadCallback> g_world_callbacks;  // under g_frame_mu
std::uint64_t g_last_player = 0;
std::uint32_t g_last_block = 0;

int api_on_world_load(void (*fn)(std::uint32_t, void*), void* user) {
    if (!fn) return 1;
    std::lock_guard<std::mutex> lk(g_frame_mu);
    g_world_callbacks.push_back({fn, user});
    return 0;
}

// The world's characters, read through the layouts in include/bbhost/engine
// (sprj/world_chr_man.hpp, chr_ins.hpp, chr_module.hpp) by offset, with every
// pointer read checked: a set can change under a load.
template <typename T>
bool rd(std::uint64_t at, T* out) {
    return at && host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(at)), out, sizeof(T));
}
std::uint64_t rp(std::uint64_t at) {
    std::uint64_t v = 0;
    return rd(at, &v) ? v : 0;
}
std::uint64_t world_chr_man() {
    return g_image && api_eboot_is_109() ? rp(runtime_of(bb::WORLD_CHR_MAN_SINGLETON_PTR.bn(), 8)) : 0;
}

// For host/chr_sets.h, which walks the sets and reads a character in as few of these as it takes.
const auto read_chr = [](std::uint64_t at, void* out, std::size_t bytes) {
    return at && host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(at)), out, bytes);
};

int api_chr_list(BbChr* out, std::size_t max, std::size_t* count) {
    const std::uint64_t man = world_chr_man();
    const std::uint64_t main = man ? rp(man + 0x60) : 0;
    if (!main) return 1;
    const std::uint64_t player_vt = rp(main);
    std::vector<std::uint64_t> seen{main};
    std::size_t n = 0;
    const auto add = [&](std::uint64_t ins, bool is_main) {
        BbChr c;
        if (!bbhost::chr_sets::fill(ins, player_vt, read_chr, &c)) return;
        c.is_player = is_main ? 1 : 0;
        if (out && n < max) out[n] = c;
        ++n;
    };
    add(main, true);
    // The handle-indexed sets: every set a character can be looked up
    // through, players' included.
    bbhost::chr_sets::each(man, read_chr, [&](std::uint64_t ins) {
        for (const std::uint64_t s2 : seen) {
            if (s2 == ins) return true;
        }
        seen.push_back(ins);
        add(ins, false);
        return true;
    });
    if (count) *count = n;
    return 0;
}

std::uint64_t chr_or_player(void* chr) {
    if (chr) return reinterpret_cast<std::uint64_t>(chr);
    const std::uint64_t man = world_chr_man();
    return man ? rp(man + 0x60) : 0;
}

// Whether `ins` is a character the world holds now: the one its own handle leads to - the set in bits 14-19, the place
// in it below (WorldChrMan::chr_ins_by_handle) - or, where that leads elsewhere, any set's.
bool chr_in_world(std::uint64_t ins) {
    const std::uint64_t man = world_chr_man();
    if (!man || !ins) return false;
    if (ins == rp(man + 0x60)) return true;
    const auto set_at = [&](std::size_t i, std::uint32_t* cap) {
        const std::uint64_t set = rp(man + 0x850 + i * 8);
        const std::uint64_t entries = set ? rp(set + 0x08) : 0;
        return entries && rd(set, cap) && *cap <= 4096 ? entries : std::uint64_t{0};
    };
    std::uint32_t handle = 0, cap = 0;
    if (rd(ins + 0x08, &handle) && ((handle >> 14) & 0x3f) < 0x3e) {
        const std::uint64_t entries = set_at((handle >> 14) & 0x3f, &cap);
        const std::uint32_t at = handle & 0x3fff;
        if (entries && at < cap && rp(entries + at * 0x38) == ins) return true;
    }
    return !bbhost::chr_sets::each(man, read_chr, [&](std::uint64_t other) { return other != ins; });
}

int api_sp_effect_apply(void* chr, std::int32_t id) {
    const std::uint64_t ins = chr_or_player(chr);
    // A character kept from an earlier frame may be gone, and the call below goes through whatever is there now.
    if (!chr_in_world(ins)) return 1;
    const std::uint64_t vt = ins ? rp(ins) : 0;
    const std::uint64_t fn = vt ? rp(vt + 0x3f0) : 0;
    if (!fn) return 1;
    // As Lua_MultiDoping (0x178bc70) calls it: target, effect, source = the
    // target, then zeros, five 1.0 multipliers in xmm0-4, a zero on the stack.
    GuestCallRegs r{};
    r.fn = reinterpret_cast<void*>(static_cast<std::uintptr_t>(fn));
    r.ints[0] = ins;
    r.ints[1] = static_cast<std::uint32_t>(id);
    r.ints[2] = ins;
    for (int i = 0; i < 5; ++i) r.xmm[i] = 0x3f800000u;
    hle_call_guest_regs(&r);
    return 0;
}

int api_sp_effect_has(void* chr, std::int32_t id) {
    const std::uint64_t ins = chr_or_player(chr);
    const std::uint64_t list = ins ? rp(ins + 0x1c8) : 0;  // CHR_INS_SP_EFFECT_OFFSET
    std::uint64_t node = list ? rp(list + 0x08) : 0;       // SPEFFECT_LIST_HEAD_OFFSET
    for (int guard = 0; node && guard < 1024; ++guard) {
        std::int32_t have = 0;
        if (rd(node + 0x40, &have) && have == id) return 1;  // SPEFFECT_NODE_ID_OFFSET
        node = rp(node + 0x58);                              // SPEFFECT_NODE_NEXT_OFFSET
    }
    return 0;
}

// BBHOST_SPEFFECT_TEST=<id>[,<seconds>]: how a SpEffect ticks at the frame
// rate in use. <seconds> (20) into the world the effect is put on the player,
// again each half second until its node is on the list (a status effect's
// buildup fills first); then each change of the player's HP and each tick
// (the node's timer reloaded) is logged with the time and frames since, and
// the totals as the node goes. Once a session.
void speffect_test_tick() {
    static const struct Test {
        std::int32_t id = 0;
        double delay = 20.0;
    } test = [] {
        Test t;
        const char* e = std::getenv("BBHOST_SPEFFECT_TEST");
        if (!e || !e[0]) return t;
        t.id = std::atoi(e);
        if (const char* comma = std::strchr(e, ',')) t.delay = std::atof(comma + 1);
        return t;
    }();
    if (!test.id) return;
    using Clock = std::chrono::steady_clock;
    static int stage = 0;  // 0 waiting, 1 applying, 2 on, 3 done
    static Clock::time_point world_since{}, last_apply{}, on_since{};
    static std::uint64_t on_frames = 0;
    static int attempts = 0, hp_changes = 0, ticks = 0, hp_at_on = 0, last_hp = 0;
    static float last_timer = 0.0f;
    if (stage == 3) return;
    const std::uint64_t man = world_chr_man();
    const std::uint64_t player = man ? rp(man + 0x60) : 0;
    if (!player || loading_screen_up()) {
        if (stage == 0) world_since = Clock::time_point{};
        return;
    }
    const auto now = Clock::now();
    if (world_since == Clock::time_point{}) world_since = now;
    const auto secs = [&](Clock::time_point a) { return std::chrono::duration<double>(now - a).count(); };
    if (stage == 0 && secs(world_since) < test.delay) return;
    const std::uint64_t list = rp(player + 0x1c8);  // CHR_INS_SP_EFFECT_OFFSET
    std::uint64_t node = list ? rp(list + 0x08) : 0;
    for (int guard = 0; node && guard < 1024; ++guard) {
        std::int32_t have = 0;
        if (rd(node + 0x40, &have) && have == test.id) break;
        node = rp(node + 0x58);
    }
    const std::uint64_t modules = rp(player + 0x3b0);
    const std::uint64_t data = modules ? rp(modules + 0x20) : 0;
    std::int32_t hp = 0, max_hp = 0;
    if (data) {
        rd(data + 0xf8, &hp);
        rd(data + 0xfc, &max_hp);
    }
    float remaining = 0.0f, timer = 0.0f;
    std::uint32_t flags = 0;
    if (node) {
        rd(node + 0x00, &remaining);
        rd(node + 0x08, &timer);
        rd(node + 0x1c, &flags);
    }
    if (stage < 2) {
        if (node) {
            stage = 2;
            on_since = now;
            on_frames = 0;
            hp_at_on = last_hp = hp;
            last_timer = timer;
            const std::uint64_t row = rp(node + 0x48);
            float interval = 0.0f;
            if (row) rd(row + 0x0c, &interval);
            host_log("speffect test: %d on after %d application(s): remaining %.3f s, timer %.3f s, interval %.3f s, "
                     "flags 0x%x, HP %d/%d", test.id, attempts, static_cast<double>(remaining), static_cast<double>(timer),
                     static_cast<double>(interval), flags, hp, max_hp);
        } else if (attempts < 60 && (stage == 0 || secs(last_apply) >= 0.5)) {
            stage = 1;
            last_apply = now;
            ++attempts;
            api_sp_effect_apply(nullptr, test.id);
        }
        return;
    }
    ++on_frames;
    if (!node) {
        const double t = secs(on_since);
        host_log("speffect test: %d off after %.3f s, %llu frames (%.1f fps): %d ticks (%.2f a second), %d HP changes, "
                 "HP %d -> %d", test.id, t, static_cast<unsigned long long>(on_frames),
                 t > 0 ? static_cast<double>(on_frames) / t : 0.0, ticks, t > 0 ? ticks / t : 0.0, hp_changes, hp_at_on, hp);
        stage = 3;
        return;
    }
    const bool tick = timer > last_timer + 1e-4f;  // reloaded from the interval
    last_timer = timer;
    if (tick) ++ticks;
    if (hp != last_hp || tick) {
        if (hp != last_hp) ++hp_changes;
        host_log("speffect test: %d +%.3f s frame %llu: %s HP %d -> %d (%+d), remaining %.3f, timer %.3f, flags 0x%x",
                 test.id, secs(on_since), static_cast<unsigned long long>(on_frames), tick ? "tick" : "    ", last_hp, hp,
                 hp - last_hp, static_cast<double>(remaining), static_cast<double>(timer), flags);
        last_hp = hp;
    }
}

// BBHOST_CHR_WATCH=<model>[,god][,<SpEffect id>...]: a fight left to run by
// itself, measured. The first character of that model (2510: Ebrietas) is
// found in the world; each SpEffect listed is logged as it goes on and off
// it, and once a second its HP, the SpEffects on it and the bullets: those
// alive in the bullet manager's pool (the 0x80 entries off its free list)
// and those made in that second. "god" keeps the player's HP full; "near=<m>"
// puts the player that far from it, facing it, 3 s after it is found (the
// game's own warp: BBHOST_TEST_WARP=1 or an opt-in gameplay plugin on).
void chr_watch_tick() {
    static const struct Watch {
        std::uint32_t model = 0;
        bool god = false;
        float approach = 0.0f;
        std::vector<std::int32_t> ids;
    } watch = [] {
        Watch w;
        const char* e = std::getenv("BBHOST_CHR_WATCH");
        if (!e || !e[0]) return w;
        std::string s(e);
        std::size_t at = 0;
        for (int k = 0; at <= s.size(); ++k) {
            const std::size_t comma = std::min(s.find(',', at), s.size());
            const std::string part = s.substr(at, comma - at);
            if (k == 0) w.model = static_cast<std::uint32_t>(std::atoi(part.c_str()));
            else if (part == "god") w.god = true;
            else if (part.rfind("near=", 0) == 0) w.approach = static_cast<float>(std::atof(part.c_str() + 5));
            else if (!part.empty()) w.ids.push_back(std::atoi(part.c_str()));
            at = comma + 1;
        }
        return w;
    }();
    if (!watch.model) return;
    using Clock = std::chrono::steady_clock;
    static Clock::time_point since{}, last_report{};
    static std::uint64_t ins = 0, frames = 0;
    static std::vector<std::int32_t> on;  // the listed ids on it last frame
    static std::vector<std::uint64_t> live;  // bullet entries alive last frame
    static int made = 0;
    static std::int64_t stamina_min = INT64_MAX;
    const std::uint64_t man = world_chr_man();
    const std::uint64_t player = man ? rp(man + 0x60) : 0;
    if (!player || loading_screen_up()) {
        ins = 0;
        return;
    }
    if (watch.god) {
        const std::uint64_t modules = rp(player + 0x3b0);
        const std::uint64_t data = modules ? rp(modules + 0x20) : 0;
        std::int32_t hp = 0, max_hp = 0;
        if (data && rd(data + 0xf8, &hp) && rd(data + 0xfc, &max_hp) && max_hp > 0 && hp > 0 && hp < max_hp) {
            *reinterpret_cast<std::int32_t*>(static_cast<std::uintptr_t>(data + 0xf8)) = max_hp;
        }
    }
    const auto now = Clock::now();
    ++frames;
    if (!ins && frames % 30 == 0) {
        static BbChr chrs[512];
        std::size_t n = 0;
        api_chr_list(chrs, 512, &n);
        for (std::size_t i = 0; i < std::min<std::size_t>(n, 512); ++i) {
            if (chrs[i].model != watch.model) continue;
            ins = reinterpret_cast<std::uint64_t>(chrs[i].ins);
            since = last_report = now;
            host_log("chr watch: c%04u found (npc %d, hp %d/%d) at %.1f %.1f %.1f", watch.model, chrs[i].npc_param,
                     chrs[i].hp, chrs[i].max_hp, static_cast<double>(chrs[i].pos[0]), static_cast<double>(chrs[i].pos[1]),
                     static_cast<double>(chrs[i].pos[2]));
            break;
        }
    }
    if (!ins) return;
    const double t = std::chrono::duration<double>(now - since).count();
    if (std::int64_t st = 0; player_stat_get("stamina", &st)) stamina_min = std::min(stamina_min, st);
    static bool warped = false;
    if (watch.approach > 0.0f && !warped && t >= 3.0) {
        warped = true;
        const std::uint64_t modules = rp(ins + 0x3b0);
        const std::uint64_t phys = modules ? rp(modules + 0x68) : 0;
        float at[3] = {}, me[3] = {}, yaw = 0.0f;
        if (phys && rd(phys + 0x1e0, &at) && world_player_position(me, &yaw)) {
            const float dx = me[0] - at[0], dz = me[2] - at[2];
            const float len = std::sqrt(dx * dx + dz * dz);
            if (len > 0.01f) {
                const float to[3] = {at[0] + dx / len * watch.approach, at[1] + 0.2f, at[2] + dz / len * watch.approach};
                const float face = std::atan2(dx / len, dz / len);  // a thing at yaw y faces (-sin y, -cos y)
                const bool ok = world_player_warp_queue(0, to, face);
                host_log("chr watch: player to %.1f %.1f %.1f (%.1f m from it), %s", static_cast<double>(to[0]),
                         static_cast<double>(to[1]), static_cast<double>(to[2]), static_cast<double>(watch.approach),
                         ok ? "queued" : "warp is off");
            }
        }
    }
    // Its SpEffects this frame.
    std::vector<std::int32_t> ids;
    const std::uint64_t list = rp(ins + 0x1c8);
    std::uint64_t node = list ? rp(list + 0x08) : 0;
    for (int guard = 0; node && guard < 256; ++guard) {
        std::int32_t id = 0;
        if (rd(node + 0x40, &id)) ids.push_back(id);
        node = rp(node + 0x58);
    }
    std::vector<std::int32_t> now_on;
    for (std::int32_t id : watch.ids) {
        if (std::find(ids.begin(), ids.end(), id) != ids.end()) now_on.push_back(id);
    }
    for (std::int32_t id : now_on) {
        if (std::find(on.begin(), on.end(), id) == on.end()) host_log("chr watch: +%.3f s: %d on", t, id);
    }
    for (std::int32_t id : on) {
        if (std::find(now_on.begin(), now_on.end(), id) == now_on.end()) host_log("chr watch: +%.3f s: %d off", t, id);
    }
    on.swap(now_on);
    // The bullets: the pool's entries not on its free list.
    const std::uint64_t bm = g_image && api_eboot_is_109() ? rp(runtime_of(bb::SPRJ_BULLET_MANAGER_SINGLETON_PTR.bn(), 8)) : 0;
    const std::uint64_t pool = bm ? rp(bm + 0x00) : 0;
    std::vector<std::uint64_t> free_list;
    for (std::uint64_t e = bm ? rp(bm + 0x10) : 0; e && free_list.size() < 0x80; e = rp(e + 0x868)) free_list.push_back(e);
    std::vector<std::uint64_t> alive;
    if (pool) {
        for (std::uint64_t k = 0; k < 0x80; ++k) {
            const std::uint64_t e = pool + k * 0x890;
            if (std::find(free_list.begin(), free_list.end(), e) == free_list.end()) alive.push_back(e);
        }
    }
    for (std::uint64_t e : alive) {
        if (std::find(live.begin(), live.end(), e) == live.end()) ++made;
    }
    live.swap(alive);
    if (std::chrono::duration<double>(now - last_report).count() >= 1.0) {
        last_report = now;
        const std::uint64_t modules = rp(ins + 0x3b0);
        const std::uint64_t data = modules ? rp(modules + 0x20) : 0;
        std::int32_t hp = 0;
        if (data) rd(data + 0xf8, &hp);
        std::sort(ids.begin(), ids.end());
        std::string s;
        for (std::int32_t id : ids) s += " " + std::to_string(id);
        float me[3] = {};
        world_player_position(me, nullptr);
        host_log("chr watch: +%.1f s: hp %d, bullets %zu alive, %d made; SpEffects%s; player at %.1f %.1f %.1f, stamina down to %lld",
                 t, hp, live.size(), made, s.c_str(), static_cast<double>(me[0]), static_cast<double>(me[1]),
                 static_cast<double>(me[2]), static_cast<long long>(stamina_min == INT64_MAX ? -1 : stamina_min));
        made = 0;
        stamina_min = INT64_MAX;
    }
}

std::string g_plugin_dir;
const char* api_plugin_dir(const char* name) {
    const char* data = hle_fs_data_root();
    if (!name || !name[0] || !data || !data[0] || std::strpbrk(name, "/\\.:")) return "";
    g_plugin_dir = std::string(data) + "/plugins/" + name;
    std::error_code ec;
    std::filesystem::create_directories(g_plugin_dir, ec);
    return g_plugin_dir.c_str();
}

int api_show_message(const char* text, float seconds) {
    if (!text) return 1;
    host_log("plugin: on screen: %s", text);
    host_message_show(text, seconds);
    return 0;
}

int api_show_text(const char* text, float seconds, float x, float y, float scale, std::uint32_t align) {
    if (!text) return 1;
    host_text_show(text, seconds, x, y, scale, align);
    return 0;
}

int api_set_time_scale(float scale) {
    frame_rate_set_time_scale(scale);
    return 0;
}

// Version 9: the plugin menus' settings and actions, and plugin overlays.
struct OptionCallback {
    std::string name;
    void (*fn)(const char*, const char*, void*);
    void* user;
};
struct ActionCallback {
    std::string name;
    void (*fn)(const char*, void*);
    void* user;
};
std::vector<OptionCallback> g_option_callbacks;  // under g_frame_mu
std::vector<ActionCallback> g_action_callbacks;  // under g_frame_mu
// What the menus asked for, run on the main thread at the next frame.
struct MenuRequest {
    bool action;
    std::string name, key, value;
    bool kept = true;  // a setting the config keeps; false: a menu's run-time row (panel_rows), on_option only
};
std::vector<MenuRequest> g_menu_requests;  // under g_frame_mu

int api_on_option(const char* name, void (*fn)(const char*, const char*, void*), void* user) {
    if (!name || !fn) return 1;
    std::lock_guard<std::mutex> lk(g_frame_mu);
    g_option_callbacks.push_back({name, fn, user});
    return 0;
}

int api_on_action(const char* name, void (*fn)(const char*, void*), void* user) {
    if (!name || !fn) return 1;
    std::lock_guard<std::mutex> lk(g_frame_mu);
    g_action_callbacks.push_back({name, fn, user});
    return 0;
}

// Per thread: a world change calls plugins on the network and game threads
// while another plugin may read on the main one. Good until that thread's next call.
thread_local std::vector<std::uint8_t> g_game_file;
int api_game_file(const char* path, const void** data, std::size_t* size) {
    if (!path || path[0] != '/' || !data || !size) return 1;
    const std::string host = hle_fs_map_path_base(("/app0" + std::string(path)).c_str());
    std::vector<std::uint8_t> raw;
    if (host.empty() || !gcn::read_file(host, raw)) return 1;
    std::string err;
    g_game_file = gcn::dcx_decompress(raw, &err);
    if (g_game_file.empty() && !raw.empty()) return 1;
    *data = g_game_file.data();
    *size = g_game_file.size();
    return 0;
}

// A map layout a plugin rewrote is read again at that map's next load, the
// map the player stands in too. The game asks for a layout through
// 0x18235e0 (SprjFile, path, key): a file holder already in its table under
// the key - the world being left, while the next one loads - is taken as it
// is, and a co-op summons or a warp within one map never reads the file.
// Each rewrite of a layout gives it a new generation, and the key a request
// carries becomes "<key>#<file>.<generation>": a holder made before the
// rewrite no longer matches, and the file is read.
std::mutex g_layout_gen_mu;
std::map<std::string, unsigned> g_layout_gen;        // layout file name (m27_00_00_01) -> rewrites, under g_layout_gen_mu
std::map<std::string, std::uint64_t> g_layout_hash;  // overlay path -> its content's hash, under g_layout_gen_mu

// "/dvdroot_ps4/map/mapstudio/m27_00_00_01.msb.dcx" -> "m27_00_00_01"; "" for any other file.
std::string layout_name(std::string path) {
    for (char& c : path) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    static const std::string dir = "/map/mapstudio/", ext = ".msb.dcx";
    const std::size_t at = path.rfind(dir);
    if (at == std::string::npos || path.size() < ext.size() || path.compare(path.size() - ext.size(), ext.size(), ext) != 0) return {};
    return path.substr(at + dir.size(), path.size() - ext.size() - at - dir.size());
}

void layout_written(const std::string& path, const std::vector<std::uint8_t>& raw) {
    const std::string name = layout_name(path);
    if (name.empty()) return;
    std::uint64_t h = 1469598103934665603ull;
    for (const std::uint8_t b : raw) h = (h ^ b) * 1099511628211ull;
    std::lock_guard<std::mutex> lk(g_layout_gen_mu);
    auto [it, fresh] = g_layout_hash.emplace(path, h);
    if (!fresh && it->second == h) return;  // the same layout again: what the game holds is right
    it->second = h;
    ++g_layout_gen[name];
}

thread_local char16_t t_layout_key[160];
int layout_request_hook(BbHookCtx* c, void*) {
    const auto* path = reinterpret_cast<const char16_t*>(c->arg[1]);
    const auto* key = reinterpret_cast<const char16_t*>(c->arg[2] ? c->arg[2] : c->arg[1]);
    if (!path || !key) return 0;
    // "mapstudio:/m27_00_00_01.msb": the file's name after the last '/'.
    std::string file;
    for (const char16_t* p = path; *p && file.size() < 64; ++p) {
        if (*p == u'/' || *p == u'\\' || *p == u':') file.clear();
        else file += static_cast<char>(*p < 0x80 ? std::tolower(static_cast<int>(*p)) : '?');
    }
    if (file.size() > 4 && file.compare(file.size() - 4, 4, ".msb") == 0) file.resize(file.size() - 4);
    unsigned gen = 0;
    {
        std::lock_guard<std::mutex> lk(g_layout_gen_mu);
        if (auto it = g_layout_gen.find(file); it != g_layout_gen.end()) gen = it->second;
    }
    if (!gen) return 0;
    const std::string suffix = "#" + file + "." + std::to_string(gen);
    std::size_t n = 0;
    for (; key[n] && n + suffix.size() + 1 < std::size(t_layout_key); ++n) t_layout_key[n] = key[n];
    if (key[n]) return 0;  // a key this long is not a layout's
    for (const char ch : suffix) t_layout_key[n++] = static_cast<char16_t>(ch);
    t_layout_key[n] = 0;
    c->arg[2] = reinterpret_cast<std::uint64_t>(t_layout_key);
    return 0;
}

// A DL wide string in a game object: the characters inline at `at` up to 7,
// else a pointer there; the capacity 0x18 on.
std::string guest_wstring(std::uint64_t at, std::size_t max = 128) {
    std::uint64_t cap = 0, chars = at;
    if (!rd(at + 0x18, &cap)) return {};
    if (cap >= 8) chars = rp(at);
    std::string out;
    for (std::uint16_t ch = 0; chars && out.size() < max && rd(chars + 2 * out.size(), &ch) && ch;)
        out += static_cast<char>(ch < 0x80 ? std::tolower(ch) : '?');
    return out;
}

// One hold of the file is not enough: the parsed layout (MsbResCap) sits in
// MsbRepository under the map's name ("m24_01_00_00", the key's text after its
// last '/' up to the first '.'), held by whatever uses it. A summons into the
// map the player stands in keeps that map resident and rebuilds its
// characters from the parse already there - even after the file was read
// again, MsbFileCap's load (0x18094e0) finds the name taken and takes the
// old parse. So when a layout read under a new key ('#', above) finishes,
// the old parse leaves the repository's table first; its holders keep it,
// and its last release frees it (the release unlinks only what it finds).
int layout_loaded_hook(BbHookCtx* c, void*) {
    const std::uint64_t cap = c->arg[0];
    const std::string key = cap ? guest_wstring(cap + 0x18) : std::string();
    if (key.find('#') == std::string::npos) return 0;
    std::size_t from = key.find_last_of("/\\");
    from = from == std::string::npos ? 0 : from + 1;
    const std::string name = key.substr(from, key.find('.', from) - from);
    const std::uint64_t repo = rp(runtime_of(0x59402f0, 8));
    std::uint32_t buckets = 0;
    const std::uint64_t table = repo ? repo + 0x68 : 0;
    const std::uint64_t heads = table ? rp(table + 0x20) : 0;
    if (!heads || !rd(table + 0x1c, &buckets) || buckets > 1u << 20) return 0;
    for (std::uint32_t b = 0; b < buckets; ++b) {
        std::uint64_t prev = 0;
        for (std::uint64_t node = rp(heads + 8ull * b), hops = 0; node && hops < 4096; ++hops) {
            const std::uint64_t next = rp(node + 0x58);
            if (guest_wstring(node + 0x18) == name) {
                *reinterpret_cast<std::uint64_t*>(static_cast<std::uintptr_t>(prev ? prev + 0x58 : heads + 8ull * b)) = next;
                *reinterpret_cast<std::uint64_t*>(static_cast<std::uintptr_t>(node + 0x58)) = 0;
                *reinterpret_cast<std::uint64_t*>(static_cast<std::uintptr_t>(node + 0x50)) = 0;
                host_log("plugin: layout %s rewritten: the next parse replaces the one held", name.c_str());
                return 0;
            }
            prev = node;
            node = next;
        }
    }
    return 0;
}

// <data>/bbhost/plugin-overlays/<name>: cleared at every start (plugins_load),
// made and mounted on a plugin's first write.
std::string overlay_root() {
    const char* data = hle_fs_data_root();
    return data && data[0] ? std::string(data) + "/bbhost/plugin-overlays" : std::string();
}

int api_overlay_file(const char* name, const char* path, const void* data, std::size_t size) {
    const std::string root = overlay_root();
    if (root.empty() || !name || !name[0] || std::strpbrk(name, "/\\.:") || !path || path[0] != '/' ||
        std::strstr(path, "..") || (!data && size))
        return 1;
    const std::string dir = root + "/" + name;
    const std::filesystem::path file = std::filesystem::path(dir + path);
    std::error_code ec;
    std::filesystem::create_directories(file.parent_path(), ec);
    std::vector<std::uint8_t> bytes(static_cast<const std::uint8_t*>(data), static_cast<const std::uint8_t*>(data) + size);
    const std::string p = path;
    const std::vector<std::uint8_t> raw = bytes;
    // Level 1: written at run time too (a re-seed between maps); the game
    // reads any level, and 22 layouts take ~0.3 s instead of ~3.
    if (p.size() > 4 && p.compare(p.size() - 4, 4, ".dcx") == 0) bytes = gcn::dcx_compress(bytes, 1);
    if (bytes.empty() && size) return 1;
    // Written beside it and renamed over it: a map load may read the file while
    // it is rewritten (a co-op join, a re-seed), and must see one whole layout.
    std::filesystem::path tmp = file;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out || !out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
            out.close();
            std::filesystem::remove(tmp, ec);
            return 1;
        }
    }
    std::filesystem::rename(tmp, file, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return 1;
    }
    hle_fs_add_plugin_overlay(dir.c_str());
    layout_written(p, raw);
    return 0;
}

// Version 10.
// Play other players' modded worlds by their rules when summoned -
// the visitor, X-BBHost-Adopt. On unless plugins.join_modded_worlds = false
// (the account setting on the site turns it off server side too).
bool join_modded_worlds() { return config_value("plugins.join_modded_worlds") != "false"; }

std::mutex g_ruleset_mu;
std::string g_ruleset;  // own_ruleset's answer once it is final; under g_ruleset_mu
std::mutex g_rules_mu;
std::map<std::string, std::string> g_rules;  // a plugin's own entry (set_rules), under g_rules_mu
std::string g_visiting;                       // the host's rules while a guest plays by them, under g_rules_mu
struct WorldRulesCallback {
    std::string name;
    void (*fn)(const char*, void*);
    void* user;
};
std::vector<WorldRulesCallback> g_world_rules_callbacks;  // under g_rules_mu

int api_visitor(const char* name) { return known(name).visitor ? 1 : 0; }

int api_set_rules(const char* name, const char* rules) {
    if (!name || !rules || known(name).visitor) return 1;  // a visitor plays no rules of its own
    std::lock_guard<std::mutex> lk(g_rules_mu);
    g_rules[name] = rules;
    return 0;
}

int api_on_world_rules(const char* name, void (*fn)(const char*, void*), void* user) {
    if (!name || !fn) return 1;
    std::lock_guard<std::mutex> lk(g_rules_mu);
    g_world_rules_callbacks.push_back({name, fn, user});
    return 0;
}

// Version 13: controls and a view of a plugin's own.
int input_read(const char* reader, BbInput* out) {
    PluginInput in;
    const bool ok = host_plugin_input(reader, in);
    std::memcpy(out->key, in.key, sizeof(out->key));
    out->buttons = in.buttons;
    out->pressed = in.pressed;
    out->dx = in.dx;
    out->dy = in.dy;
    out->wheel = in.wheel;
    out->playing = in.playing ? 1 : 0;
    return ok ? 0 : 1;
}

// The read of the plugins that do not name themselves (input_as names one).
int api_input(BbInput* out) { return out ? input_read("", out) : 1; }

// The take of the plugins that do not name themselves (input_take_as names one).
int api_input_take(const std::uint16_t* scancodes, std::size_t n, std::uint32_t buttons, int wheel, int motion) {
    if (n && !scancodes) return 1;
    host_plugin_input_take("", scancodes, n, buttons, wheel != 0, motion != 0);
    return 0;
}

// The camera. The game state's update (sub_1d3ac10) runs the camera
// manager's blend (sub_18368b0: the follow camera's update and the blend of
// the cameras the manager owns into its own, at +0x10), then copies the
// manager's camera into the scene's - which a scripted camera then replaces
// while one plays. Between the two, at 0x1d3be5a, the manager is still in rdi
// (sub_18377d0, called in between, is a leaf that leaves it there): a hook
// there hands the plugins its camera, which BbCamera lays out. The other game
// state's update (sub_1d39bb0) runs the blend at 0x1d39c2d, and its hook finds
// the manager from the camera root.
struct CameraCallback {
    void (*fn)(BbCamera*, void*);
    void* user;
};
std::vector<CameraCallback> g_camera_callbacks;  // under g_frame_mu
bool g_camera_hooked = false;

void camera_callbacks(std::uint64_t manager) {
    if (!manager) return;
    std::vector<CameraCallback> now;
    {
        std::lock_guard<std::mutex> lk(g_frame_mu);
        now = g_camera_callbacks;
    }
    auto* cam = reinterpret_cast<BbCamera*>(static_cast<std::uintptr_t>(manager + 0x10));
    for (const CameraCallback& c : now) c.fn(cam, c.user);
}

GUEST_ABI std::int64_t camera_hook(std::uint64_t, const std::uint64_t* saved) {
    camera_callbacks(saved[5]);  // rdi
    return 0;
}

GUEST_ABI std::int64_t camera_hook_other(std::uint64_t, const std::uint64_t*) {
    camera_callbacks(world_camera_owner());
    return 0;
}

int api_on_camera(void (*fn)(BbCamera*, void*), void* user) {
    if (!fn || !g_image || !api_eboot_is_109()) return 1;
    {
        std::lock_guard<std::mutex> lk(g_frame_mu);
        g_camera_callbacks.push_back({fn, user});
    }
    if (g_camera_hooked) return 0;
    g_camera_hooked = true;
    // mov rax, [r13+0x128]; vmovss xmm0, [rax+0x50]; vmovss [r15+0x50], xmm0 - the copy's start
    static const std::uint8_t copy[18] = {0x49, 0x8b, 0x85, 0x28, 0x01, 0x00, 0x00, 0xc5, 0xfa,
                                          0x10, 0x40, 0x50, 0xc4, 0xc1, 0x7a, 0x11, 0x47, 0x50};
    // mov rax, [r14+0x118]; mov rdi, [rax+0x68]; mov esi, [rax+0x20] - after the other update's blend
    static const std::uint8_t other[14] = {0x49, 0x8b, 0x86, 0x18, 0x01, 0x00, 0x00, 0x48, 0x8b, 0x78, 0x68, 0x8b, 0x70, 0x20};
    if (!site_hook(0x1d3be5a, copy, sizeof copy, reinterpret_cast<void*>(&camera_hook))) {
        host_log("plugin: 0x1d3be5a is not the scene camera's copy; on_camera is not called");
    }
    if (!site_hook(0x1d39c32, other, sizeof other, reinterpret_cast<void*>(&camera_hook_other))) {
        host_log("plugin: 0x1d39c32 is not the other game state's blend return; on_camera is not called there");
    }
    return 0;
}

// The scene's camera, after the copy above: the game state's update keeps it
// in r15, loaded at 0x1d3bb93 from the object the slot at 0x594f880 holds
// (+0x10). At 0x1d3bec5 the copy is done and the debug free camera's replacing
// it is still to come (mov rax, [r13+0x110]; cmp dword [rax+0xc4], 0 - its switch;
// set, its camera at +0xd0 is copied over the scene's). The stub keeps only the
// argument registers, so the camera is found again through the slot rather than r15.
std::vector<CameraCallback> g_view_callbacks;  // under g_frame_mu
bool g_view_hooked = false;
// world_state's BB_WORLD_VIEW: one more than the flip at which a plugin's
// on_view last changed the view (0: never) - another camera's picture.
std::atomic<std::uint64_t> g_view_moved{0};

GUEST_ABI std::int64_t view_hook(std::uint64_t, const std::uint64_t*) {
    // A cutscene's own camera, left as it places it (plugin API 29).
    if (loading_cutscene()) return 0;
    const std::uint64_t slot = runtime_of(0x594f880, 8);
    std::uint64_t holder = 0, scene = 0;
    if (!slot || !host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(slot)), &holder, 8) || !holder ||
        !host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(holder + 0x10)), &scene, 8) || !scene)
        return 0;
    std::vector<CameraCallback> now;
    {
        std::lock_guard<std::mutex> lk(g_frame_mu);
        now = g_view_callbacks;
    }
    auto* cam = reinterpret_cast<BbCamera*>(static_cast<std::uintptr_t>(scene + 0x10));
    BbCamera before;
    std::memcpy(&before, cam, sizeof before);
    for (const CameraCallback& c : now) c.fn(cam, c.user);
    if (std::memcmp(&before, cam, sizeof before) != 0) g_view_moved.store(hle_video_flip_count() + 1, std::memory_order_relaxed);
    return 0;
}

int api_on_view(void (*fn)(BbCamera*, void*), void* user) {
    if (!fn || !g_image || !api_eboot_is_109()) return 1;
    {
        std::lock_guard<std::mutex> lk(g_frame_mu);
        g_view_callbacks.push_back({fn, user});
    }
    if (g_view_hooked) return 0;
    g_view_hooked = true;
    static const std::uint8_t after_copy[14] = {0x49, 0x8b, 0x85, 0x10, 0x01, 0x00, 0x00,
                                                0x83, 0xb8, 0xc4, 0x00, 0x00, 0x00, 0x00};
    if (!site_hook(0x1d3bec5, after_copy, sizeof after_copy, reinterpret_cast<void*>(&view_hook))) {
        host_log("plugin: 0x1d3bec5 is not the end of the scene camera's copy; on_view is not called");
    }
    return 0;
}

// Version 29: a cutscene asked for or playing (engine/loading.h).
int api_cutscene() { return loading_cutscene() ? 1 : 0; }

// Version 30: the plugins' 2D over the picture (screen_shapes), drawn by the
// window's pump into the host overlay (plugins_draw_screen_shapes), which the
// presenter puts over the frame after the HUD: frame generation takes it for
// UI. Each plugin's list goes a quarter of a second after it was last given.
struct ScreenShapes {
    std::vector<BbScreenTri> tris;
    std::chrono::steady_clock::time_point at;
};
std::mutex g_screen_mu;
std::map<std::string, ScreenShapes> g_screen;
constexpr std::size_t kMaxScreenTris = 2048;
constexpr auto kScreenHold = std::chrono::milliseconds(250);

int api_screen_shapes(const char* name, const BbScreenTri* tris, std::size_t n) {
    if (!name || !*name || (n && !tris) || n > kMaxScreenTris) return 1;
    if (n) {
        if (const Known k = known(name); !k.here || k.dormant) return 1;
    }
    std::lock_guard<std::mutex> lk(g_screen_mu);
    if (!n) {
        g_screen.erase(name);
        return 0;
    }
    ScreenShapes& s = g_screen[name];
    s.tris.assign(tris, tris + n);
    s.at = std::chrono::steady_clock::now();
    return 0;
}

// Version 31: the game's draws one by one (host/draw_hooks.h, hle/gx_trace.cpp).
int shader_owner(const char* name);
bool too_early(const char* name, const char* call) {
    if (g_early) host_log("plugin: %s: %s before the image phase - refused (from bb_plugin_image on)", name ? name : "", call);
    return g_early;
}
int api_on_task(const char* name, const char* group, std::uint32_t when, BbTaskFn fn, void* user) {
    if (too_early(name, "on_task")) return 1;
    if (!known(name).here) {  // it would be called whether its plugin is on or off
        host_log("plugin: on_task: no plugin's name is \"%s\" - refused", name ? name : "");
        return 1;
    }
    return task_hooks::add(name, group, when, fn, user);
}

// Plugin API 32's lines of the scripts (host/script_hooks.h): for a plugin
// that says it changes the game, whose worlds are its own online.
bool changes_the_game(const char* name) { return (known(name).flags & BB_PLUGIN_GAMEPLAY) != 0; }
int api_event_instruction(const char* name, std::int32_t bank, std::int32_t id, BbEventInstructionFn fn, void* user) {
    return too_early(name, "event_instruction") ? 1 : script_hooks::event_instruction(name, changes_the_game(name), bank, id, fn, user);
}
int api_event_condition(const char* name, std::int32_t bank, std::int32_t id, BbEventConditionFn fn, void* user) {
    return too_early(name, "event_condition") ? 1 : script_hooks::event_condition(name, changes_the_game(name), bank, id, fn, user);
}
int api_talk_function(const char* name, std::int32_t id, BbTalkFn fn, void* user) {
    return too_early(name, "talk_function") ? 1 : script_hooks::talk_function(name, changes_the_game(name), id, fn, user);
}
int api_talk_command(const char* name, std::int32_t id, BbTalkFn fn, void* user) {
    return too_early(name, "talk_command") ? 1 : script_hooks::talk_command(name, changes_the_game(name), id, fn, user);
}
// Version 33: a character's own time (host/chr_hooks.h).
int api_on_chr_update(const char* name, BbChrUpdateFn fn, void* user) {
    return too_early(name, "on_chr_update") ? 1 : chr_hooks::add(name, changes_the_game(name), fn, user);
}

int api_on_draw(const char* name, BbDrawFn fn, void* user) { return draw_hooks::add(name, name ? shader_owner(name) : 0, fn, user); }

int api_draw_texture_name(std::uint64_t view, std::uint32_t id, char* out, std::size_t n) {
    if (!view || !id || gx_object_id(view) != id) return 2;
    GxResourceInfo info{};
    if (!gx_view_resource(view, &info) || !info.name) return 1;
    const std::string text = texture_name_text(info.name);
    if (text.empty()) return 1;
    if (out && n) {
        const std::size_t k = std::min(n - 1, text.size());
        std::memcpy(out, text.data(), k);
        out[k] = 0;
    }
    return 0;
}

// The public descriptions are the registry's own, byte for byte.
static_assert(sizeof(BbBlendState) == sizeof(GxBlendDesc) && sizeof(BbDepthStencilState) == sizeof(GxDepthStencilDesc) &&
              sizeof(BbRasterState) == sizeof(GxRasterDesc));
static_assert(offsetof(BbBlendState, target) == offsetof(GxBlendDesc, rt) && offsetof(BbBlendTarget, op_alpha) == offsetof(GxBlendTarget, op_alpha));
static_assert(offsetof(BbDepthStencilState, back) == offsetof(GxDepthStencilDesc, back) &&
              offsetof(BbRasterState, gl_clip_space) == offsetof(GxRasterDesc, gl_clip_space) &&
              offsetof(BbRasterState, slope_bias) == offsetof(GxRasterDesc, slope_bias));
static_assert(BB_STATE_BLEND == 1 && BB_STATE_DEPTH_STENCIL == 2 && BB_STATE_RASTER == 3, "gx_state.cpp's kinds");
static_assert(BB_DRAW_FROM_GX == draw_hooks::kGx && BB_DRAW_FROM_WRAPPER == draw_hooks::kWrapper);

int api_draw_state(std::uint32_t id, void* out, std::size_t size) { return gx_state_copy(id, out, size); }

std::uint32_t api_draw_state_make(std::uint32_t kind, const void* desc, std::size_t size) {
    return gx_state_make(static_cast<int>(kind), desc, size);
}

int api_key_bound(std::uint16_t scancode) {
    if (scancode == 0) return 0;
    // A plugin's own keys work in play, where a menu's actions press nothing
    // (host/bindings.h host_binding_in_menus): a menu's keys leave a
    // plugin free to use them in play.
    for (int a = 0; a < kBindCount; ++a) {
        if (host_binding_in_menus(a) <= 0 && host_binding_key(a) == scancode) return 1;
    }
    return 0;
}

void api_draw_style(int style) { gx_draw_style(style & kGxDrawAll); }

struct SceneCallback {
    void (*fn)(std::uint64_t, void*);
    void* user;
    bool operator==(const SceneCallback&) const = default;
};
std::vector<SceneCallback> g_scene_callbacks;  // those ever given to the render queue; under g_frame_mu

int api_on_scene_category(std::int32_t pass, void (*fn)(std::uint64_t, void*), void* user) {
    if (!g_image || !api_eboot_is_109()) return 1;
    {
        std::lock_guard<std::mutex> lk(g_frame_mu);
        const SceneCallback c{fn, user};
        if (fn && std::find(g_scene_callbacks.begin(), g_scene_callbacks.end(), c) == g_scene_callbacks.end()) g_scene_callbacks.push_back(c);
    }
    render_queue_scene_insert(pass, fn, user);
    return 0;
}

// Version 18: the 3D's look (host/scene_look.h).
void api_scene_snap(std::uint32_t lines) {
    scene_look_set_snap(lines);
    if (!lines) host_log("plugin: the 3D's vertices as they are");
    else if (lines == kSnapPixels) host_log("plugin: the 3D's vertices snapped to its pixels");
    else host_log("plugin: the 3D's vertices snapped to a grid %u lines high", lines);
}
void api_scene_filter(int filter) { scene_look_set_nearest(filter == BB_FILTER_NEAREST); }
void api_scene_scale(int scale, std::uint32_t lines) { scene_look_set_scale(scale == BB_SCALE_NEAREST, lines); }
void api_scene_colour_bits(int bits) { scene_look_set_colour_8bit(bits == 8); }
void api_grading_filter(int filter) { scene_look_set_grading_nearest(filter == BB_FILTER_NEAREST); }
void api_gbuffer_ambient(float level) { gx_gbuffer_ambient(level); }

// Version 22: the cutaway (host/vertex_cutaway.h, host/scene_look.h).
void api_view_cutaway(float tan_x, float tan_y, float near_z, float radius) {
    const bool was = scene_look_cutaway(nullptr);
    scene_look_set_cutaway(tan_x, tan_y, near_z, radius);
    const bool on = scene_look_cutaway(nullptr);
    if (on) host_log("plugin: cutaway within %.2f m of the view's axis nearer than %.2f m", static_cast<double>(radius), static_cast<double>(near_z));
    else if (was) host_log("plugin: no cutaway");
}

// Version 23: the cutaway per pixel (host/pixel_cutaway.h, host/scene_look.h).
void api_view_cutaway2(const BbCutaway* c) {
    PixelCut p{};
    if (c && c->radius > 0.0f) {
        p.distance = c->distance;
        p.sin_pitch = std::sin(c->pitch);
        p.cos_pitch = std::cos(c->pitch);
        p.radius = c->radius;
        p.widen = c->widen;
        p.height = c->height;
        p.margin = c->margin;
        p.feather = c->feather;
    }
    const bool was = scene_look_pixel_cut(nullptr);
    scene_look_set_pixel_cut(p);
    // Said when it turns on: a zoom sets it each frame.
    if (scene_look_pixel_cut(nullptr) && !was)
        host_log("plugin: cutaway per pixel within %.2f m (+%.2f a metre nearer) of the view's axis, %.2f m up and %.2f m in front "
                 "of the point %.2f m off, faded over %.2f m",
                 static_cast<double>(p.radius), static_cast<double>(p.widen), static_cast<double>(p.height),
                 static_cast<double>(p.margin), static_cast<double>(p.distance), static_cast<double>(p.feather));
    else if (was)
        host_log("plugin: no cutaway per pixel");
}

// Version 24: the objects' cone (host/scene_look.h).
void api_view_cutaway_objects(float start) {
    const bool was = scene_look_object_cut() >= 0.0f;
    scene_look_set_object_cut(start);
    if (start >= 0.0f && start < 1.0f && !was)
        host_log("plugin: the map's objects cut too, by the same cone from %.2f of the way to the camera", static_cast<double>(start));
}

// Version 26: the Camera Zoom presses for the plugin (engine/camera.h).
int api_camera_zoom(int* steps, int* reset) {
    bool r = false;
    const int n = camera_zoom_take(&r);
    if (steps) *steps = n;
    if (reset) *reset = r ? 1 : 0;
    static std::atomic<bool> said{false};
    if (!said.exchange(true)) host_log("plugin: the Camera Zoom keys zoom a plugin's view, not the game's camera");
    return 0;
}

// Version 25: the PS1's dither over the finished picture (host/scene_look.h).
void api_scene_dither(std::uint32_t bits) {
    scene_look_set_dither(bits);
    if (scene_look_dither()) host_log("plugin: the picture dithered to %u bits a channel before the HUD", scene_look_dither());
    else host_log("plugin: the picture not dithered");
}

// A change the settings' listeners follow (the velocity map's patches, the
// render size, the game's own anti-aliasing pass): the settings published
// again, on the options' thread - nothing before the start, which reads them
// itself.
void republish_settings() {
    if (g_early) return;
    if (host_window_active())
        host_options_post([] { host_opt_republish(); });
    else
        host_opt_republish();
}

// Version 27: the frame as it is drawn, and plugins' compute work in it
// (host/render_hooks.h, host/upscale_pass.cpp).
int api_frame_info(BbFrameInfo* out) { return render_frame_info(out); }

int api_on_render(const char* name, std::uint32_t points, BbRenderFn fn, void* user) {
    bool motion_changed = false;
    if (render_hooks_add(name, points, fn, user, &motion_changed) != 0) return 1;
    if (motion_changed) republish_settings();  // host_opt_motion_wanted follows
    return 0;
}

// Who does the anti-aliasing (aa_claim, BbPluginInfo.flags' BB_PLUGIN_AA_*):
// each plugin's claim by its name, and the one that holds over the plugins
// that are on (render_api.h aa_resolve) - kept in g_aa, which upscaler_method
// reads at every draw. Worked out again on the main thread: at each claim,
// once the plugins are loaded, after their image phase, and at a live switch.
std::mutex g_aa_mu;
std::map<std::string, int> g_aa_claims;  // under g_aa_mu
std::vector<std::string> g_aa_takers;    // the titles of the plugins on that take it over, in load order (under g_aa_mu)
std::atomic<int> g_aa{kAaNone};

const char* aa_name(int claim) { return claim == kAaTake ? "takes it over" : claim == kAaLeave ? "leaves it to bbhost" : "none"; }

void aa_update() {
    std::vector<int> claims;
    std::vector<char> on;
    std::vector<std::string> titles;
    {
        std::lock_guard<std::mutex> lk(g_aa_mu);
        for (const Plugin& p : g_plugins) {
            const auto it = g_aa_claims.find(p.name);
            claims.push_back(it == g_aa_claims.end() ? kAaNone : it->second);
            on.push_back(!p.visitor && !p.dormant);
            titles.push_back(p.info && p.info->title && p.info->title[0] ? p.info->title : p.name);
        }
    }
    std::unique_ptr<bool[]> on_a(new bool[on.size() + 1]);
    for (std::size_t k = 0; k < on.size(); ++k) on_a[k] = on[k] != 0;
    std::size_t first = 0;
    const int held = render_api::aa_resolve(claims.data(), on_a.get(), claims.size(), &first);
    std::vector<std::string> takers;
    for (std::size_t k = 0; k < claims.size(); ++k) {
        if (on[k] && claims[k] == kAaTake) takers.push_back(titles[k]);
    }
    bool changed;
    {
        std::lock_guard<std::mutex> lk(g_aa_mu);
        changed = takers != g_aa_takers;
        g_aa_takers = takers;
    }
    const int was = g_aa.exchange(held);
    if (held != was || changed) {
        if (held == kAaTake && takers.size() > 1) {
            std::string all;
            for (std::size_t k = 0; k < takers.size(); ++k) all += (k ? k + 1 == takers.size() ? " and " : ", " : "") + takers[k];
            host_log("plugin: %s all take the anti-aliasing over: each runs its own; the menus name %s", all.c_str(), takers[0].c_str());
        } else if (held == kAaTake) {
            host_log("plugin: %s takes the anti-aliasing over: no jitter, TAA, FSR, DLSS or game anti-aliasing pass while it is on; the 3D at "
                     "the Resolution",
                     takers[0].c_str());
        } else if (held == kAaLeave) {
            host_log("plugin: the anti-aliasing is left to bbhost: TAA runs even beside a Vulkan layer that would keep it off");
        } else if (was != kAaNone) {
            host_log("plugin: the anti-aliasing is bbhost's again");
        }
    }
    // The render size, the game's own size and its anti-aliasing pass follow.
    if (held != was) republish_settings();
}

int api_aa_claim(const char* name, int claim) {
    if (!name || !name[0] || claim < BB_AA_NONE || claim > BB_AA_TAKE || render_hooks_in_call()) return 1;
    {
        std::lock_guard<std::mutex> lk(g_aa_mu);
        int& c = g_aa_claims[name];
        if (c == claim) return 0;
        c = claim;
    }
    host_log("plugin: %s: its anti-aliasing claim: %s", name, aa_name(claim));
    aa_update();
    return 0;
}

// Version 27: shader overrides (host/shader_overrides.h). Each plugin is an
// owner of its own, in the order the plugins load (after the player's
// folder); off while the plugin is (a visitor, a live switch off).
static_assert(BB_SHADER_NONE == gpu::kOverrideNone && BB_SHADER_WAITING == gpu::kOverrideWaiting && BB_SHADER_TAKEN == gpu::kOverrideTaken &&
                  BB_SHADER_REFUSED == gpu::kOverrideRefused && BB_SHADER_SHADOWED == gpu::kOverrideShadowed && BB_SHADER_OFF == gpu::kOverrideOff,
              "shader_state's values are the overrides' states");
static_assert(BB_SHADER_DATA_BYTES == gpu::kOverrideDataBytes, "a plugin's shader data");
std::mutex g_shader_owner_mu;
std::map<std::string, int> g_shader_owners;  // under g_shader_owner_mu: a plugin's name -> its owner
int shader_owner(const char* name) {
    if (!name) return 0;
    std::lock_guard<std::mutex> lk(g_shader_owner_mu);
    const auto it = g_shader_owners.find(name);
    return it == g_shader_owners.end() ? 0 : it->second;
}

int api_shader_override(const char* name, const char* shader, const char* hlsl) {
    const int owner = shader_owner(name);
    if (!owner || !shader) return 1;
    const int r = gpu::overrides_set_text(owner, shader, hlsl);
    static std::atomic<int> logs{0};
    if (logs.fetch_add(1) < 32) {
        host_log("plugin: %s: shader %s %s%s", name, shader, hlsl ? "replaced" : "given back to the game",
                 r ? " - refused: no shader is named so, or the text is over 4 MiB" : "");
    }
    return r;
}

int api_shader_folder(const char* name, const char* dir) {
    const int owner = shader_owner(name);
    if (!owner) return -1;
    const int n = gpu::overrides_add_folder(owner, dir);
    if (dir && *dir) host_log("plugin: %s: shaders from %s: %d", name, dir, n);
    return n;
}

int api_shader_state(const char* name, const char* shader, char* why, std::size_t n) {
    const int owner = shader_owner(name);
    std::string w;
    const int state = owner && shader ? gpu::overrides_state(owner, shader, &w) : BB_SHADER_NONE;
    if (why && n) {
        const std::size_t k = std::min(n - 1, w.size());
        std::memcpy(why, w.data(), k);
        why[k] = '\0';
    }
    return state;
}

// Per thread, as game_file's: good until that thread's next call.
thread_local std::string g_shader_source;
int api_shader_source(const char* shader, const char** hlsl, std::size_t* size) {
    if (!shader || !hlsl || !size) return 1;
    // The game's first frames come before the renderer starts: nothing met
    // yet, and nothing known to be off (gpu::overrides_started).
    if (!gpu::overrides_started()) return 1;
    if (const int r = gpu::hlsl_override_source(shader, g_shader_source)) return r;
    *hlsl = g_shader_source.c_str();
    *size = g_shader_source.size();
    return 0;
}

int api_shader_data(const char* name, std::uint32_t offset, const void* data, std::uint32_t size) {
    const int owner = shader_owner(name);
    return owner ? gpu::overrides_data_write(owner, offset, data, size) : 1;
}

// Version 21: old-hardware sound (host/audio_crush.h).
void api_audio_crush(int rate_hz, int bits, float lowpass_hz) {
    audio_crush_set(rate_hz, bits, lowpass_hz);
    if (!audio_crush_on()) host_log("plugin: the game's sound as it is");
    else host_log("plugin: the game's sound held to %d Hz, %d bits, low-passed at %.0f Hz (0: off)", rate_hz, bits,
                  static_cast<double>(lowpass_hz));
}

// Version 29: the world held still, the controller, and who else is in the
// world.
bool plugin_named(const char* name) {
    const Known k = known(name);
    return k.here && !k.visitor;
}

int api_world_pause(const char* name, int paused) {
    if (!g_image || !api_eboot_is_109() || !plugin_named(name)) return 1;
    return world_pause_set(name, paused != 0) ? 0 : 1;
}

int api_world_step(const char* name, std::uint32_t updates) {
    if (!plugin_named(name)) return 1;
    return world_pause_step(name, updates) ? 0 : 1;
}

int api_pad(BbPad* out) {
    if (!out || out->size < 8) return 1;
    PluginPad pad;
    host_plugin_pad(pad);
    const auto axis = [](std::uint8_t v) {
        return std::clamp((static_cast<float>(v) - static_cast<float>(kStickRest)) / 127.0f, -1.0f, 1.0f);
    };
    BbPad o{};
    o.buttons = pad.buttons;
    o.pressed = pad.pressed;
    o.play = pad.play;
    o.connected = pad.connected ? 1 : 0;
    o.lx = axis(pad.lx);
    o.ly = axis(pad.ly);
    o.rx = axis(pad.rx);
    o.ry = axis(pad.ry);
    o.l2 = static_cast<float>(pad.l2) / 255.0f;
    o.r2 = static_cast<float>(pad.r2) / 255.0f;
    o.size = std::min<std::uint32_t>(out->size, sizeof(BbPad));
    std::memcpy(out, &o, o.size);
    return 0;
}

int api_pad_take(const char* name, std::uint32_t buttons, std::uint32_t axes) {
    static_assert(BB_PAD_LEFT_STICK == kPadTakeLeftStick && BB_PAD_RIGHT_STICK == kPadTakeRightStick &&
                      BB_PAD_TRIGGERS == kPadTakeTriggers,
                  "pad_take's axes");
    if (!plugin_named(name)) return 1;
    host_plugin_pad_take(name, buttons, axes & (BB_PAD_LEFT_STICK | BB_PAD_RIGHT_STICK | BB_PAD_TRIGGERS));
    return 0;
}

int api_input_take_as(const char* name, const std::uint16_t* scancodes, std::size_t n, std::uint32_t buttons, int wheel, int motion) {
    if ((n && !scancodes) || !plugin_named(name)) return 1;
    host_plugin_input_take(name, scancodes, n, buttons, wheel != 0, motion != 0);
    return 0;
}

int api_input_as(const char* name, BbInput* out) {
    if (!out || !plugin_named(name)) return 1;
    return input_read(name, out);
}

// Other players' characters in this world: the player set's entries after the
// main player's (WorldChrMan +0x30: the local player, then up to four remote
// ones, bbhost/engine/sprj/world_chr_man.hpp), each a character still there.
std::uint32_t other_players() {
    const std::uint64_t man = world_chr_man();
    const std::uint64_t main = man ? rp(man + 0x60) : 0;
    if (!main) return 0;
    std::uint32_t cap = 0;
    const std::uint64_t entries = rp(man + 0x38);
    if (!entries || !rd(man + 0x30, &cap) || cap > 16) return 0;
    std::uint32_t n = 0;
    for (std::uint32_t k = 0; k < cap; ++k) {
        const std::uint64_t ins = rp(entries + k * 0x38);
        if (ins && ins != main && rp(ins)) ++n;
    }
    return n;
}

// The session's members besides the player: SprjSessionManager's route
// configurations (+0xf0, one a member, 0x20 bytes each - the in-game update's
// own "two or more" test at its start reads them) less one.
std::uint32_t session_members(std::uint64_t sm) {
    const std::uint64_t begin = rp(sm + 0xf8), end = rp(sm + 0x100);
    if (!begin || end < begin || (end - begin) % 0x20 || (end - begin) > 0x20 * 16) return 0;
    const std::uint32_t routes = static_cast<std::uint32_t>((end - begin) / 0x20);
    return routes > 1 ? routes - 1 : 0;
}

// The picture's look over the area's own (engine/graphics_patch.h): one for
// all plugins, the last call's, and its plugin, whose turning off takes it away.
std::mutex g_look_mu;
std::string g_look_owner;  // under g_look_mu

float look_value(float v, float lo, float hi, float otherwise) { return std::isfinite(v) ? std::clamp(v, lo, hi) : otherwise; }

int api_post_look(const char* name, const BbLook* look, std::uint32_t* available) {
    static_assert(BB_LOOK_TONE == kLookTone && BB_LOOK_VIGNETTE == kLookVignette && BB_LOOK_DOF == kLookDof &&
                      BB_LOOK_ABERRATION == kLookAberration && BB_LOOK_MOTION_BLUR == kLookMotionBlur && BB_LOOK_FOG == kLookFog &&
                      BB_LOOK_DOF_RANGE == kLookDofRange,
                  "post_look's groups");
    if (!plugin_named(name) || (look && look->size < 8)) return 1;
    GraphicsLook l;
    if (look && look->set) {
        BbLook b{};
        std::memcpy(&b, look, std::min<std::size_t>(look->size, sizeof(BbLook)));
        // A group the plugin's BbLook does not reach to the end of stays the area's.
        const std::uint32_t size = look->size;
        std::uint32_t set = b.set & kLookAll;
        if (size < offsetof(BbLook, vignette)) set &= ~kLookTone;
        if (size < offsetof(BbLook, dof)) set &= ~kLookVignette;
        if (size < offsetof(BbLook, aberration)) set &= ~kLookDof;
        if (size < offsetof(BbLook, motion_blur)) set &= ~kLookAberration;
        if (size < offsetof(BbLook, fog_distance)) set &= ~kLookMotionBlur;
        if (size < offsetof(BbLook, dof_near_end)) set &= ~kLookFog;
        if (size < sizeof(BbLook)) set &= ~kLookDofRange;
        l.set = set;
        // Inside what the post effect's setters take (some assert outside it).
        l.exposure = look_value(b.exposure, 0.0f, 16.0f, 1.0f);
        l.gamma = look_value(b.gamma, 0.05f, 16.0f, 1.0f);
        l.saturation = look_value(b.saturation, 0.0f, 16.0f, 1.0f);
        l.brightness = look_value(b.brightness, 0.0f, 16.0f, 1.0f);
        l.contrast = look_value(b.contrast, 0.0f, 16.0f, 1.0f);
        l.vignette = look_value(b.vignette, 0.0f, 4.0f, 0.0f);
        l.dof = b.dof != 0;
        l.dof_focus = look_value(b.dof_focus, 0.01f, 10000.0f, 10.0f);
        l.dof_aperture = look_value(b.dof_aperture, 0.5f, 64.0f, 5.6f);
        l.dof_near_levels = std::clamp(b.dof_near_levels, 0, 7);
        l.dof_far_levels = std::clamp(b.dof_far_levels, 0, 7);
        l.aberration = b.aberration != 0;
        for (int i = 0; i < 2; ++i) {
            l.lateral[i] = look_value(b.lateral[i], -1.0f, 1.0f, 0.0f);
            l.uniform[i] = look_value(b.uniform[i], -1.0f, 1.0f, 0.0f);
        }
        l.motion_blur = b.motion_blur != 0;
        l.blur_time = look_value(b.blur_time, 0.0f, 100.0f, 0.0f);
        l.blur_length = look_value(b.blur_length, 0.0f, 100.0f, 0.0f);
        l.blur_scale = look_value(b.blur_scale, 0.0f, 100.0f, 0.0f);
        // YEBIS's motion blur is built for 1 to 8 samples and draws with
        // shaders that are not the blur's past that (engine/graphics_patch.cpp);
        // 1 is its own 4 or 5. The look's apply keeps it to 7 where the area
        // interleaves its samples.
        l.blur_samples = std::clamp(b.blur_samples, 2, 8);
        l.fog_distance = look_value(b.fog_distance, 0.01f, 100.0f, 1.0f);
        l.fog_density = look_value(b.fog_density, 0.0f, 16.0f, 1.0f);
        l.fog_contrast = look_value(b.fog_contrast, 0.0f, 16.0f, 1.0f);
        l.fog_distance_offset = look_value(b.fog_distance_offset, -10000.0f, 10000.0f, 0.0f);
        l.fog_height_offset = look_value(b.fog_height_offset, -10000.0f, 10000.0f, 0.0f);
        l.dof_near_end = look_value(b.dof_near_end, 0.0f, 10000.0f, 0.0f);
        l.dof_far_start = look_value(b.dof_far_start, 0.0f, 10000.0f, 10000.0f);
        l.dof_near_fade = look_value(b.dof_near_fade, 0.0f, 10000.0f, 0.0f);
        l.dof_far_fade = look_value(b.dof_far_fade, 0.0f, 10000.0f, 0.0f);
    }
    std::uint32_t was = 0;
    {
        std::lock_guard<std::mutex> lk(g_look_mu);
        static std::uint32_t groups = 0;
        was = groups;
        groups = l.set;
        g_look_owner = l.set ? name : std::string();
    }
    graphics_look_set(l);
    const std::uint32_t avail = graphics_look_available();
    if (available) *available = avail;
    if (was != l.set) host_log("plugin: %s's look over the area's: groups %x (%x can show now)", name, l.set, avail);
    return 0;
}

// The plugin's look taken away as it is turned off.
void drop_look(const std::string& name) {
    {
        std::lock_guard<std::mutex> lk(g_look_mu);
        if (g_look_owner != name) return;
        g_look_owner.clear();
    }
    graphics_look_set(GraphicsLook{});
    host_log("plugin: %s turned off; its look taken away", name.c_str());
}

// The plugin's panel (host/plugin_panel.h).
int api_panel_show(const char* name, const BbPanel* panel) {
    if (!plugin_named(name)) return 1;
    if (!panel) {
        plugin_panel_hide(name);
        return 0;
    }
    if (panel->size < 8) return 1;
    BbPanel b{};
    std::memcpy(&b, panel, std::min<std::size_t>(panel->size, sizeof(BbPanel)));
    PluginPanelShow how;
    how.page = b.page ? b.page : "";
    how.guide = b.guide ? b.guide : "";
    how.guide_keys = b.guide_keys ? b.guide_keys : "";
    how.defaults = (b.flags & BB_PANEL_DEFAULTS) != 0;
    how.corner = (b.flags & BB_PANEL_CORNER) != 0;
    if (b.pages) {
        for (std::uint32_t i = 0; i < b.page_count; ++i) {
            if (!b.pages[i]) return 1;
            how.pages.emplace_back(b.pages[i]);
        }
    }
    return plugin_panel_show(name, how) ? 0 : 1;
}

PluginOptionDesc option_desc(const BbOption& o);

int api_panel_rows(const char* name, const char* page, const BbOption* rows, size_t n) {
    if (!plugin_named(name) || !page || (n && !rows)) return 1;
    std::vector<PluginOptionDesc> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) out.push_back(option_desc(rows[i]));
    return plugin_panel_rows(name, page, out) ? 0 : 1;
}

int api_panel_value(const char* name, const char* page, const char* key, const char* value) {
    if (!plugin_named(name) || !page || !key) return 1;
    return plugin_panel_value(name, page, key, value ? value : "") ? 0 : 1;
}

int api_panel_open(const char* name, const char* page) {
    if (!plugin_named(name) || !page) return 1;
    return plugin_panel_open(name, page) ? 0 : 1;
}

int api_panel_state(const char* name, BbPanelState* out) {
    if (!out || out->size < 8 || !plugin_named(name)) return 1;
    PluginPanelState st;
    plugin_panel_state(name, st);
    BbPanelState o{};
    o.shown = st.shown ? 1 : 0;
    o.closed = st.closed ? 1 : 0;
    std::snprintf(o.page, sizeof(o.page), "%s", st.page.c_str());
    o.size = std::min<std::uint32_t>(out->size, sizeof(BbPanelState));
    std::memcpy(out, &o, o.size);
    return 0;
}

int api_option_set(const char* name, const char* key, const char* value) {
    const Known k = known(name);
    if (!key || !value || !k.here || k.visitor) return 1;
    for (const BbOption* o = k.options; o && o->type != BB_OPT_END; ++o) {
        if (o->key && std::strcmp(o->key, key) == 0 && (o->type & 0xffu) != BB_OPT_HEADING && (o->type & 0xffu) != BB_OPT_ACTION) {
            plugins_set_option(name, key, value);
            return 0;
        }
    }
    return 1;
}

int api_hud_hide(const char* name, int hidden) {
    if (!plugin_named(name)) return 1;
    const bool was = scene_look_hud_hidden(), was_shown = scene_look_hud_shown();
    if (hidden < 0) scene_look_set_hud_shown(name, true);  // shown, whatever the game's HUD option says
    else scene_look_set_hud_hidden(name, hidden != 0);     // left out, or let go (of either ask)
    if (hidden == 0) scene_look_set_hud_shown(name, false);
    if (was != scene_look_hud_hidden() || was_shown != scene_look_hud_shown())
        host_log("plugin: the game's HUD %s (%s)",
                 scene_look_hud_hidden() ? "left out of the picture"
                 : scene_look_hud_shown() ? "shown, its own option held on"
                                          : "as the game has it",
                 name);
    return 0;
}

// BbWorldState's flags from the game's own state: its world, loads,
// cutscenes and menus, the plugins' hold and their views (world_state; the
// in-game menus' interruptions, plugins_frame).
std::uint32_t world_flags() {
    std::uint32_t f = 0;
    if (loading_in_world()) f |= BB_WORLD_IN;
    if (loading_screen_up()) f |= BB_WORLD_LOADING;
    if (loading_cutscene()) f |= BB_WORLD_CUTSCENE;
    // A plugin's own menu in the game's dialog (engine/plugin_dialog.h) is not one of the game's.
    if ((menu_pointer_in_menu() && !plugin_dialog::alone()) || debug_menu_open()) f |= BB_WORLD_MENU;
    if (world_pause_held()) f |= BB_WORLD_PAUSED;
    // A plugin's view drawn this flip or the last (view_hook).
    if (const std::uint64_t moved = g_view_moved.load(std::memory_order_relaxed); moved && moved + 1 >= hle_video_flip_count())
        f |= BB_WORLD_VIEW;
    return f;
}

int api_world_state(BbWorldState* out) {
    if (!out || out->size < 8 || !g_image || !api_eboot_is_109()) return 1;
    BbWorldState w{};
    w.flags = world_flags();
    w.others = other_players();
    // Who is on the way: the matchmaking room's other members - the earliest a
    // player coming in shows, at the server's member-joined event - or the
    // game's session's, whichever counts more.
    std::uint32_t members = hle_np_room_others();
    if (const std::uint64_t sm = rp(runtime_of(bb::SPRJ_SESSION_MANAGER_SINGLETON_PTR.bn(), 8))) {
        std::int32_t role = 0;
        if (rd(sm + 0x124, &role) && role >= BB_SESSION_NONE && role <= BB_SESSION_LEAVING) w.session = role;
        members = std::max(members, session_members(sm));
    }
    if (w.session == BB_SESSION_JOINING || w.session == BB_SESSION_GUEST) w.flags |= BB_WORLD_VISITING;
    if (w.session == BB_SESSION_HOSTING || w.session == BB_SESSION_HOST || w.others) w.flags |= BB_WORLD_OPEN;
    w.arriving = members > w.others ? members - w.others : 0;
    // Logged as who else is in the world changes (the menus, loads and cutscenes
    // come and go too often to log each).
    static BbWorldState logged{};
    if (w.others != logged.others || w.arriving != logged.arriving || w.session != logged.session) {
        host_log("plugin: world state: session %d, %u other player(s), %u arriving (flags %x)", w.session, w.others, w.arriving,
                 w.flags);
        logged = w;
    }
    w.size = std::min<std::uint32_t>(out->size, sizeof(BbWorldState));
    std::memcpy(out, &w, w.size);
    return 0;
}

const BbHostApi g_api = {
    BB_PLUGIN_API_VERSION, sizeof(BbHostApi), &api_log, &api_config, &api_data_dir, &api_mods_dir, &api_register_hle,
    &api_eboot_sha256, &api_eboot_is_109, &api_guest_addr, &api_read, &api_write, &api_patch, &api_hook,
    &api_on_frame, &api_param_row, &api_param_get, &api_param_set, &api_lua_event, &api_event_flag_get, &api_event_flag_set,
    &api_player_stat_get, &api_player_stat_set, &api_on_event_flag, &api_player_position, &api_camera_get,
    &api_player_block, &api_player_warp,
    &api_lamp_warp,
    &api_symbol, &api_call_guest, &api_hook2, &api_param_ids, &api_on_world_load, &api_chr_list,
    &api_sp_effect_apply, &api_sp_effect_has, &api_plugin_dir, &api_show_message, &api_set_time_scale,
    &api_on_option, &api_on_action, &api_game_file, &api_overlay_file,
    &api_set_rules, &api_on_world_rules, &api_visitor,
    &api_replace_text,
    &api_loading_screen,
    &api_input, &api_input_take, &api_on_camera, &api_key_bound,
    &api_show_text,
    &api_on_scene_category,
    &api_draw_style,
    &api_scene_snap, &api_scene_filter, &api_scene_scale, &api_scene_colour_bits, &api_grading_filter,
    &api_gbuffer_ambient,
    &api_on_view,
    &api_audio_crush,
    &api_view_cutaway,
    &api_view_cutaway2,
    &api_view_cutaway_objects,
    &api_scene_dither,
    &api_camera_zoom,
    &api_frame_info,
    &api_on_render,
    &api_aa_claim,
    &api_shader_override, &api_shader_folder, &api_shader_state, &api_shader_source, &api_shader_data,
    &api_on_camera_target,
    &api_world_pause, &api_world_step, &api_pad, &api_pad_take, &api_world_state, &api_hud_hide, &api_post_look,
    &api_panel_show, &api_panel_state, &api_option_set, &api_input_take_as, &api_input_as,
    &api_panel_rows, &api_panel_value, &api_panel_open,
    &api_cutscene,
    &api_screen_shapes,
    &api_on_draw, &api_draw_texture_name, &api_draw_state, &api_draw_state_make,
    &api_on_task, &api_event_instruction, &api_event_condition, &api_talk_function, &api_talk_command,
    &api_on_chr_update,
};

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return f ? std::string(std::istreambuf_iterator<char>(f), {}) : std::string();
}

// `plugins.<name>` in the config: "true"/"1" enables, "false"/"0" disables,
// "" leaves the plugin's own default (an opt-in plugin is off).
int config_switch(const std::string& name) {
    const std::string v = config_value(("plugins." + name).c_str());
    if (v == "true" || v == "1") return 1;
    if (v == "false" || v == "0") return 0;
    return -1;
}

// A setting as the config file holds it: true/false and numbers bare,
// anything else a quoted string.
std::string toml_value(const std::string& v) {
    if (v == "true" || v == "false") return v;
    char* end = nullptr;
    if (!v.empty()) {
        std::strtod(v.c_str(), &end);
        if (end && *end == '\0') return v;
    }
    std::string q = "\"";
    for (char c : v) {
        if (c == '"' || c == '\\') q += '\\';
        q += c;
    }
    return q + "\"";
}

// One BbOption as the menus keep it (copied, strings too): its type, flags,
// texts and range; BB_OPT_WHEN's condition from `choices` (anything but a
// CHOICE).
PluginOptionDesc option_desc(const BbOption& o) {
    PluginOptionDesc d;
    d.type = o.type & 0xffu;
    d.flags = o.type & ~0xffu;
    d.live = (o.type & BB_OPT_LIVE) != 0;
    d.key = o.key ? o.key : "";
    d.label = o.label ? o.label : d.key;
    d.help = o.help ? o.help : "";
    d.def = o.def ? o.def : "";
    d.choices = o.choices ? o.choices : "";
    if ((o.type & BB_OPT_WHEN) && d.type != BB_OPT_CHOICE) d.when = d.choices;
    d.min = o.min;
    d.max = o.max;
    return d;
}

PluginEntry entry_of(const std::string& file_name, const std::string& path, const BbPluginInfo* info, const BbOption* options) {
    PluginEntry e;
    e.file = file_name;
    e.path = path;
    e.name = file_name.substr(0, file_name.rfind('.'));
    if (info) {
        if (info->name && info->name[0]) e.name = info->name;
        e.flags = info->flags;
        e.title = info->title ? info->title : "";
        e.version = info->version ? info->version : "";
        e.author = info->author ? info->author : "";
        e.description = info->description ? info->description : "";
    }
    if (e.title.empty()) e.title = e.name;
    std::string group_when;  // the last heading's BB_OPT_WHEN
    std::string group_page;  // the last heading's key, when it starts a panel page (BB_OPT_PANEL)
    for (const BbOption* o = options; o && o->type != BB_OPT_END; ++o) {
        PluginOptionDesc d = option_desc(*o);
        // A heading's condition covers the rows under it, up to the next heading.
        if (d.type == BB_OPT_HEADING) group_when = d.when;
        else if (d.when.empty()) d.when = group_when;
        // A panel page: its heading and the rows under it, up to the next heading.
        if (d.type == BB_OPT_HEADING) group_page = (o->type & BB_OPT_PANEL) && !d.key.empty() ? d.key : std::string();
        d.page = group_page;
        e.options.push_back(std::move(d));
    }
    return e;
}

bool is_plugin_file(const std::string& n) {
#if defined(_WIN32)
    return n.size() > 4 && n.compare(n.size() - 4, 4, ".dll") == 0;
#else
    return n.size() > 3 && n.compare(n.size() - 3, 3, ".so") == 0;
#endif
}

// The file of each plugin's name in `dirs` (host/plugin_files.h): a later folder's, but for an official copy fetched into
// the player's folder that is older than the one the package brought. Only a name that lies in two folders is opened.
std::map<std::string, std::string> plugin_files_of(const std::vector<std::string>& dirs, bool say) {
    const bool signed_only = config_value("plugins.signed_only") == "true";
    // 1: signed with the release key; 0: not signed; -1: changed since it was.
    const auto signature = [](const std::string& path) {
        const std::string sig = read_file(path + ".sig");
        if (sig.empty()) return 0;
        return updater::signature_ok(read_file(path), sig, updater::release_key()) ? 1 : -1;
    };
    return bbhost::plugin_files::pick(
        dirs,
        [](const std::string& dir) {
            std::vector<std::string> names, out;
            if (!host_list_dir(dir.c_str(), &names)) return out;
            for (const std::string& n : names) {
                if (is_plugin_file(n)) out.push_back(n);
            }
            return out;
        },
        [&](const std::string& path) { return signature(path) == 1; },
        [&](const std::string& path) {
            std::string version, err;
            const int s = signature(path);
            if (s < 0 || (s == 0 && signed_only)) return version;  // (plugins_load would refuse it)
            void* h = open_lib(path, &err);
            if (!h) return version;
            const auto* info = static_cast<const BbPluginInfo*>(sym(h, "bb_plugin_info"));
            if (info && info->version) version = info->version;
            close_lib(h);
            return version;
        },
        [&](const std::string& path, const std::string& version, const std::string& taken, const std::string& newer) {
            if (say) host_log("plugin: %s is version %s; %s, version %s, is loaded in its place", path.c_str(), version.c_str(), taken.c_str(), newer.c_str());
        });
}

}  // namespace

// Other players connected to this world - their characters here or the game's
// session's other members, whichever counts more, as the plugins' world state
// reads them (api_world_state): engine/frame_rate.cpp's Fixed timestep keeps
// real time while there are any. Safe reads only.
std::uint32_t host_world_others() {
    if (!g_image || !api_eboot_is_109()) return 0;
    std::uint32_t n = other_players();
    if (const std::uint64_t sm = rp(runtime_of(bb::SPRJ_SESSION_MANAGER_SINGLETON_PTR.bn(), 8))) n = std::max(n, session_members(sm));
    return n;
}

// The characters and param fields as the plugins see them, for the host's own
// readers (host/discord_presence.cpp): safe reads only, from any thread.
int host_chr_list(BbChr* out, std::size_t max, std::size_t* count) { return api_chr_list(out, max, count); }
int host_param_get(const char* table, std::uint32_t id, const char* field, char* out, std::size_t n) {
    return api_param_get(table, id, field, out, n);
}

namespace {

// What a plugin holds of the game: let go as it is turned off, or gives up at the start.
void let_go(const std::string& name) {
    world_pause_drop(name);                // the world
    scene_look_drop_hud(name.c_str());     // the HUD
    drop_look(name);                       // its look
    plugin_panel_hide(name);               // its panel
    host_plugin_take_drop(name.c_str());   // the controls it takes
}

// Whether `fn` is code of the plugin's library.
bool its_own(const Plugin& p, const void* fn) {
#if defined(_WIN32)
    HMODULE h = nullptr;
    return fn && GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, static_cast<LPCSTR>(fn), &h) &&
           h == p.handle;
#else
    Dl_info here{}, there{};
    const void* const entry = p.image ? reinterpret_cast<const void*>(p.image) : reinterpret_cast<const void*>(p.init);
    return fn && dladdr(fn, &there) && dladdr(entry, &here) && there.dli_fbase == here.dli_fbase;
#endif
}

// One that gives up, in its init or its image phase (`changes`): the game goes on as if it had not been there. What it has
// registered goes, by its name where the call took that, else by whose code it is; what it has changed in the image and
// the library functions it has replaced are as they were. The looks set by calls without a name (draw_style, scene_*,
// audio_crush, view_cutaway) stay as it left them.
//
// Its library stays loaded: its code has run, and a thread of its own may still be in it.
void drop_plugin(const Plugin& p, ImageChanges* changes) {
    render_hooks_drop(p.name);
    draw_hooks::drop_plugin(p.name);
    task_hooks::drop_plugin(p.name);
    script_hooks::drop_plugin(p.name);
    chr_hooks::drop_plugin(p.name);
    let_go(p.name);
    const auto its = [&](const auto& c) { return its_own(p, reinterpret_cast<const void*>(c.fn)); };
    {
        std::lock_guard<std::mutex> lk(g_frame_mu);
        std::erase_if(g_frame_callbacks, its);
        std::erase_if(g_flag_callbacks, its);
        std::erase_if(g_world_callbacks, its);
        std::erase_if(g_option_callbacks, its);
        std::erase_if(g_action_callbacks, its);
        std::erase_if(g_camera_callbacks, its);
        std::erase_if(g_view_callbacks, its);
        std::erase_if(g_scene_callbacks, [&](const SceneCallback& c) {
            if (!its(c)) return false;
            render_queue_scene_insert(-1, c.fn, c.user);
            return true;
        });
    }
    if (its_own(p, reinterpret_cast<const void*>(camera_target::callback))) camera_target::drop();
    {
        std::lock_guard<std::mutex> lk(g_rules_mu);
        std::erase_if(g_world_rules_callbacks, its);
        g_rules.erase(p.name);
    }
    {
        std::lock_guard<std::mutex> lk(g_screen_mu);
        g_screen.erase(p.name);
    }
    {
        std::lock_guard<std::mutex> lk(g_aa_mu);
        g_aa_claims.erase(p.name);
    }
    gpu::overrides_drop_owner(p.shader_owner);
    {
        std::lock_guard<std::mutex> lk(g_shader_owner_mu);
        g_shader_owners.erase(p.name);
    }
    if (const std::string root = overlay_root(); !root.empty() && !p.name.empty() && !std::strpbrk(p.name.c_str(), "/\\.:")) {
        std::error_code ec;
        std::filesystem::remove_all(root + "/" + p.name, ec);  // the files it wrote for this run (overlay_file)
    }
    for (auto r = p.replaced.rbegin(); r != p.replaced.rend(); ++r) {
        for (Plugin& later : g_plugins)
            for (Replaced& x : later.replaced)
                if (x.name == r->name && x.was.fn == r->fn) x.was = r->was;
        if (registered_hle(r->name.c_str()).fn != r->fn) continue;  // another has replaced it since
        register_hle_again(r->name.c_str(), r->was);
        if (g_image) rebind_import(g_image, r->name);
    }
    // Its hooks: the image is as it was, and where another's was placed over one of them that leads nowhere now.
    std::lock_guard<std::mutex> lk(g_hook_mu);
    for (std::size_t i = 0; i < g_hooks.size(); ++i) {
        Hook& h = *g_hooks.own(i);
        if (its_own(p, reinterpret_cast<const void*>(h.fn)) || its_own(p, reinterpret_cast<const void*>(h.fn2))) h = {};
    }
    if (changes) changes->undo(g_image);
}

}  // namespace

void plugins_load() {
    if (const char* e = std::getenv("BBHOST_PLUGINS"); e && e[0] == '0') {
        host_log("plugin: none loaded (BBHOST_PLUGINS=0)");
        return;
    }
    // Last run's plugin overlays go: a plugin writes what this run needs.
    if (const std::string root = overlay_root(); !root.empty()) {
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
    }
    const std::vector<std::string> dirs = plugins_dirs();
    // Official plugins fetched while their old copy was loaded wait as .new.
    for (const std::string& dir : dirs) {
        std::vector<std::string> names;
        if (!host_list_dir(dir.c_str(), &names)) continue;
        for (const std::string& n : names) {
            if (n.size() < 5 || n.compare(n.size() - 4, 4, ".new") != 0) continue;
            const std::string base = dir + "/" + n.substr(0, n.size() - 4);
            std::error_code ec;
            std::filesystem::rename(dir + "/" + n, base, ec);
            if (!ec) {
                std::filesystem::rename(dir + "/" + n + ".sig", base + ".sig", ec);
                host_log("plugin: %s updated from its fetched copy", base.c_str());
            }
        }
    }
    const std::map<std::string, std::string> files = plugin_files_of(dirs, true);
    // Official plugins carry <file>.sig: the release key's Ed25519 signature
    // over the file, made by the release workflow. A plugin with a signature
    // that does not verify was changed after signing and is not loaded;
    // plugins.signed_only = true loads official plugins alone.
    const bool signed_only = config_value("plugins.signed_only") == "true";
    // A photo_mode plugin - Nox-'s photo mode, carried on in his own
    // repository on the plugin API made for his bbphoto - replaces bbphoto:
    // while one is in the plugins folders and not switched off, bbphoto is not
    // loaded - nor started, for a renamed copy found by its name - so the two
    // never both answer L3 and P. [plugins] photo_mode = false loads bbphoto
    // again.
    const auto stem = [](const std::string& n) { return n.substr(0, n.rfind('.')); };
    bool photo_mode_on = false;
    if (config_switch("photo_mode") != 0) {
        for (const auto& [name, path] : files) photo_mode_on = photo_mode_on || stem(name) == "photo_mode";
    }
    const auto replaced = [&](const std::string& plugin) {
        if (!photo_mode_on || plugin != "bbphoto") return false;
        host_log("plugin: bbphoto: not loaded - photo mode replaces it ([plugins] photo_mode = false loads bbphoto instead)");
        return true;
    };
    for (const auto& [name, path] : files) {
        if (replaced(stem(name))) continue;
        bool official = false;
        if (const std::string sig = read_file(path + ".sig"); !sig.empty()) {
            if (!updater::signature_ok(read_file(path), sig, updater::release_key())) {
                host_log("plugin: %s: its signature does not match the file; not loaded", path.c_str());
                continue;
            }
            official = true;
        } else if (signed_only) {
            host_log("plugin: %s: not signed, and plugins.signed_only is set; not loaded", path.c_str());
            continue;
        }
        std::string err;
        void* h = open_lib(path, &err);
        if (!h) {
            host_log("plugin: %s: cannot load: %s", path.c_str(), err.c_str());
            continue;
        }
        Plugin p;
        p.name = name.substr(0, name.rfind('.'));
        p.path = path;
        p.handle = h;
        p.init = reinterpret_cast<int (*)(const BbHostApi*)>(sym(h, "bb_plugin_init"));
        p.image = reinterpret_cast<int (*)(const BbHostApi*)>(sym(h, "bb_plugin_image"));
        p.info = static_cast<const BbPluginInfo*>(sym(h, "bb_plugin_info"));
        p.options = static_cast<const BbOption*>(sym(h, "bb_plugin_options"));
        if (!p.init && !p.image) {
            host_log("plugin: %s: no bb_plugin_init or bb_plugin_image; not a plugin", path.c_str());
            close_lib(h);
            continue;
        }
        if (p.info && p.info->name && p.info->name[0]) p.name = p.info->name;
        if (replaced(p.name)) {
            close_lib(h);
            continue;
        }
        const std::uint32_t flags = p.info ? p.info->flags : 0;
        const int sw = config_switch(p.name);
        const bool off = sw == 0 || (sw < 0 && (flags & BB_PLUGIN_OPT_IN));
        // A plugin that can play by another player's rules is loaded even
        // when off - as a visitor, changing nothing of the player's own -
        // so a vanilla player summoned into a randomizer world plays that
        // world and comes home to vanilla. plugins.join_modded_worlds = false
        // turns it off.
        if (off && (flags & BB_PLUGIN_ADOPTS_RULES) && join_modded_worlds()) {
            p.visitor = true;
        } else if (off && live_switch(flags)) {
            // Off, and asks for nothing until the player turns it on in game.
            p.dormant = true;
        } else if (off) {
            if (sw == 0) host_log("plugin: %s: off (plugins.%s = false)", p.name.c_str(), p.name.c_str());
            else host_log("plugin: %s: off until turned on ([plugins] %s = true)", p.name.c_str(), p.name.c_str());
            close_lib(h);
            continue;
        }

        // Its render hooks (plugin API 27) are not called while it is off, and
        // its flags' anti-aliasing claim is the one it starts with.
        if (p.visitor || p.dormant) {
            render_hooks_plugin_on(p.name, false);
            draw_hooks::plugin_on(p.name, false);
            task_hooks::plugin_on(p.name, false);
            script_hooks::plugin_on(p.name, false);
            chr_hooks::plugin_on(p.name, false);
        }
        if (const int aa = render_api::aa_of_flags(flags); aa != kAaNone) {
            std::lock_guard<std::mutex> lk(g_aa_mu);
            g_aa_claims[p.name] = aa;
        }
        // Its shader overrides' owner, before its init can ask for one: after
        // the player's folder and the plugins loaded before it; off while it is.
        {
            static int owners = 0;
            p.shader_owner = ++owners;
            const char* data = hle_fs_data_root();
            const bool plain = !std::strpbrk(p.name.c_str(), "/\\.:");
            gpu::overrides_owner(p.shader_owner, "plugin " + p.name,
                                 data && *data && plain ? std::string(data) + "/plugins/" + p.name : std::string(), !(p.visitor || p.dormant));
            std::lock_guard<std::mutex> lk(g_shader_owner_mu);
            g_shader_owners[p.name] = p.shader_owner;
        }
        if (p.init) {
            const int r = p.init(&g_api);
            p.replaced = std::exchange(g_replaced, {});
            if (r != 0) {
                host_log("plugin: %s: init returned %d; out, with all it has registered", p.name.c_str(), r);
                drop_plugin(p, nullptr);
                continue;
            }
        }
        p.official = official;
        // A plugin the player turned on that says it changes the game (a boss
        // rush) may move the player; the test switch is the other way.
        if ((flags & BB_PLUGIN_OPT_IN) && (flags & BB_PLUGIN_GAMEPLAY) && sw == 1 && !p.visitor) world_warp_allow();
        if (p.info) {
            host_log("plugin: %s %s loaded%s%s (%s)", p.name.c_str(), p.info->version ? p.info->version : "",
                     official ? ", official" : "",
                     p.visitor   ? ", off: only to play other players' worlds"
                     : p.dormant ? ", off until turned on in game"
                     : (flags & BB_PLUGIN_GAMEPLAY) ? ", changes the game"
                                                    : "",
                     path.c_str());
        } else {
            host_log("plugin: %s loaded%s (%s)", p.name.c_str(), official ? ", official" : "", path.c_str());
        }
        const std::lock_guard<std::mutex> lk(g_plugins_mu);
        g_plugins.push_back(p);
    }
    aa_update();
    // A plugin with a panel (BB_OPT_PANEL pages): the game's menu art read now,
    // on a thread of its own, not on the presenter's at the panel's first frame.
    for (const Plugin& p : g_plugins) {
        bool panel = false;
        for (const BbOption* o = p.options; o && o->type != BB_OPT_END && !panel; ++o)
            panel = (o->type & 0xffu) == BB_OPT_HEADING && (o->type & BB_OPT_PANEL) != 0;
        if (panel) {
            plugin_panel_preload();
            break;
        }
    }
    g_early = false;
}

void plugins_image(ElfImage* image) {
    g_image = image;
    script_hooks::install();
    if (!g_plugins.empty() && api_eboot_is_109()) {
        world_pause_install(image);  // plugin API 29's world_pause
        static const std::uint8_t prologue[17] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41,
                                                  0x55, 0x41, 0x54, 0x53, 0x48, 0x83, 0xec, 0x28};
        if (api_hook2(0x18235e0, prologue, sizeof(prologue), &layout_request_hook, nullptr) != 0)
            host_log("plugin: the layout request hook did not go in: a rewritten layout waits for another map's load");
        static const std::uint8_t loaded[20] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                                0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0xd8, 0x00, 0x00, 0x00};
        if (api_hook2(0x18094e0, loaded, sizeof(loaded), &layout_loaded_hook, nullptr) != 0)
            host_log("plugin: the layout parse hook did not go in: a summons keeps the resident map's enemies");
    }
    // on_draw: the trace said whether the game's draws are offered once it was armed; not armed, they are not.
    draw_hooks::settle_offered("this run does not take GX's draws (another eboot than 1.09's, or the GX trace not placed)");
    g_in_image = true;
    for (std::size_t i = 0; i < g_plugins.size();) {
        Plugin& p = g_plugins[i];
        if (p.image) {
            ImageChanges changes;
            const bool camera = g_camera_hooked, view = g_view_hooked;
            t_changes = &changes;
            const int r = p.image(&g_api);
            t_changes = nullptr;
            if (r != 0) {
                host_log("plugin: %s: image phase returned %d; out, with all it has registered and changed", p.name.c_str(), r);
                drop_plugin(p, &changes);
                g_camera_hooked = camera, g_view_hooked = view;  // (site_hook)
                {
                    const std::lock_guard<std::mutex> lk(g_plugins_mu);
                    g_plugins.erase(g_plugins.begin() + static_cast<std::ptrdiff_t>(i));
                }
                const std::lock_guard<std::mutex> lk(g_ruleset_mu);
                g_ruleset.clear();  // it counted as one of this session's rules
                continue;
            }
        }
        ++i;
    }
    g_in_image = false;
    aa_update();
}

void clash_check();
void plugins_frame() {
    speffect_test_tick();  // BBHOST_SPEFFECT_TEST
    chr_watch_tick();      // BBHOST_CHR_WATCH
    // A plugin's HUD shown (hud_hide with -1): the game's own HUD option held
    // on, and the player's put back once none asks (before the early return,
    // so a plugin turned off lets it go). A plugin's HUD left out while a
    // plugin's page is up in the game's dialog: the option held off instead -
    // the picture keeps the game's 2D for the page (host/render.cpp), and the
    // HUD stays out of it.
    player_hud_option_hold(scene_look_hud_shown()                         ? 1
                           : scene_look_hud_hidden() && plugin_dialog::up() ? 0
                                                                            : -1);
    // A plugin's panel's sounds (the cursor, a change, a page, opening and
    // closing): the game's own menu sounds, posted as its widgets post them.
    {
        int priority = 0;
        const int id = plugin_panel_take_sound(&priority);
        menu_sound_post(id, priority);
    }
    // A plugin's menu in the game's own dialog: opened, closed and followed
    // on this thread (engine/plugin_dialog.h).
    plugin_dialog::frame();
    // The game's own interruptions close a plugin's centred menu: a loading
    // screen coming up, a cutscene starting, the player's character dying.
    if (g_image && api_eboot_is_109()) {
        std::int64_t hp = -1;
        if (!player_stat_get("hp", &hp)) hp = -1;
        plugin_panel_world(world_flags(), hp);
    }
    // Plugins that clash (plugins_clash): told once in game, at the first
    // frame and after a switch or setting changes.
    static bool clash_first = true;
    if (clash_first) {
        clash_first = false;
        clash_check();
    }
    std::vector<FrameCallback> now;
    std::vector<WorldLoadCallback> loads;
    std::vector<MenuRequest> requests;
    std::vector<OptionCallback> options;
    std::vector<ActionCallback> actions;
    {
        std::lock_guard<std::mutex> lk(g_frame_mu);
        requests.swap(g_menu_requests);
        if (!requests.empty()) {
            options = g_option_callbacks;
            actions = g_action_callbacks;
        }
        if (g_frame_callbacks.empty() && g_world_callbacks.empty() && requests.empty()) return;
        now = g_frame_callbacks;
        loads = g_world_callbacks;
    }
    const std::uint64_t called = __rdtsc();
    for (const MenuRequest& r : requests) {
        if (r.action) {
            host_log("plugin: %s: action %s", r.name.c_str(), r.key.c_str());
            for (const ActionCallback& c : actions) {
                if (c.name == r.name) c.fn(r.key.c_str(), c.user);
            }
            continue;
        }
        if (r.key.empty()) {
            // A live switch (plugins_set_enabled): the plugin on or off.
            const bool on = r.value == "true";
            for (Plugin& p : g_plugins) {
                if (p.name != r.name) continue;
                {
                    const std::lock_guard<std::mutex> lk(g_plugins_mu);
                    p.dormant = !on;
                }
                gpu::overrides_owner_on(p.shader_owner, on);  // its shader overrides with it
            }
            if (!on) let_go(r.name);
            host_log("plugin: %s turned %s", r.name.c_str(), on ? "on" : "off");
            if (render_hooks_plugin_on(r.name, on)) republish_settings();
            draw_hooks::plugin_on(r.name, on);
            task_hooks::plugin_on(r.name, on);
            script_hooks::plugin_on(r.name, on);
            chr_hooks::plugin_on(r.name, on);
            aa_update();
        } else if (r.kept) {
            const std::string raw = toml_value(r.value);
            config_value_set(r.name + "." + r.key, raw);
            config_set_values(config_user_file(), {{r.name, r.key, raw}});
        }
        for (const OptionCallback& c : options) {
            if (c.name == r.name) c.fn(r.key.c_str(), r.value.c_str(), c.user);
        }
    }
    if (!requests.empty()) clash_check();
    if (!loads.empty()) {
        // A world load is a new main player (every load builds one) or the
        // player in another block (a warp that keeps it).
        const std::uint64_t man = world_chr_man();
        const std::uint64_t player = man ? rp(man + 0x60) : 0;
        std::uint32_t block = 0;
        if (!player || !world_player_block(&block)) {
            g_last_player = 0;
        } else if (player != g_last_player || block != g_last_block) {
            g_last_player = player;
            g_last_block = block;
            for (const WorldLoadCallback& c : loads) c.fn(block, c.user);
        }
    }
    host_plugin_pad_frame();  // the controller's presses since the last frame, the same for every reader (pad)
    for (const FrameCallback& c : now) c.fn(c.user);
    task_loop_called(__rdtsc() - called);  // the plugins' part of the frame, in the performance lines (decomp/tasks/runner.h)
}

void plugins_event_flag(unsigned id, bool value) {
    std::vector<FlagCallback> now;
    {
        std::lock_guard<std::mutex> lk(g_frame_mu);
        if (g_flag_callbacks.empty()) return;
        now = g_flag_callbacks;
    }
    for (const FlagCallback& c : now) c.fn(id, value ? 1 : 0, c.user);
}

// --- the plugin manager -----------------------------------------------------

std::vector<std::string> plugins_dirs() {
    std::vector<std::string> dirs = {config_exe_dir() + "/plugins", config_user_dir() + "/plugins"};
    if (const char* d = hle_fs_data_root(); d && d[0]) dirs.push_back(std::string(d) + "/plugins");
    return dirs;
}

std::vector<PluginEntry> plugins_scan() {
    const std::map<std::string, std::string> files = plugin_files_of(plugins_dirs(), false);
    std::vector<PluginEntry> out;
    for (const auto& [name, path] : files) {
        PluginEntry e;
        bool bad = false, official = false;
        if (const std::string sig = read_file(path + ".sig"); !sig.empty()) {
            official = updater::signature_ok(read_file(path), sig, updater::release_key());
            bad = !official;
        }
        std::string err;
        void* h = bad ? nullptr : open_lib(path, &err);
        if (h) {
            e = entry_of(name, path, static_cast<const BbPluginInfo*>(sym(h, "bb_plugin_info")),
                         static_cast<const BbOption*>(sym(h, "bb_plugin_options")));
            close_lib(h);
        } else {
            e = entry_of(name, path, nullptr, nullptr);
        }
        e.official = official;
        e.bad_signature = bad;
        e.aa = render_api::aa_of_flags(e.flags);
        const int sw = config_switch(e.name);
        e.enabled = !bad && (sw == 1 || (sw < 0 && !(e.flags & BB_PLUGIN_OPT_IN)));
        out.push_back(std::move(e));
    }
    return out;
}

std::vector<PluginEntry> plugins_catalog() {
    std::vector<PluginEntry> out;
    for (const Plugin& p : g_plugins) {
        PluginEntry e = entry_of(p.path.substr(p.path.find_last_of("/\\") + 1), p.path, p.info, p.options);
        e.name = p.name;
        e.official = p.official;
        e.loaded = true;
        e.visitor = p.visitor;
        e.enabled = !p.visitor && !p.dormant;
        {
            std::lock_guard<std::mutex> lk(g_aa_mu);
            const auto it = g_aa_claims.find(p.name);
            e.aa = it == g_aa_claims.end() ? kAaNone : it->second;
        }
        out.push_back(std::move(e));
    }
    return out;
}

void plugins_set_enabled(const std::string& name, bool on) {
    config_set_values(config_user_file(), {{"plugins", name, on ? "true" : "false"}});
    config_value_set("plugins." + name, on ? "true" : "false");
    // In game, a live switch's plugin is told at once (plugins_frame).
    for (const Plugin& p : g_plugins) {
        if (p.name != name || !p.info || !live_switch(p.info->flags) || p.visitor) continue;
        std::lock_guard<std::mutex> lk(g_frame_mu);
        g_menu_requests.push_back({false, name, "", on ? "true" : "false"});
    }
}

bool plugins_live_switch(const PluginEntry& p) { return p.loaded && live_switch(p.flags); }

std::string plugins_option_value(const PluginEntry& p, const PluginOptionDesc& o) {
    const std::string v = config_value(p.name + "." + o.key);
    return v.empty() ? o.def : v;
}

void plugins_set_option(const std::string& name, const std::string& key, const std::string& value) {
    if (g_plugins.empty()) {
        // The launcher: nothing runs yet, so the file and the loaded values are all.
        const std::string raw = toml_value(value);
        config_set_values(config_user_file(), {{name, key, raw}});
        config_value_set(name + "." + key, raw);
        return;
    }
    std::lock_guard<std::mutex> lk(g_frame_mu);
    g_menu_requests.push_back({false, name, key, value});
}

void plugins_run_action(const std::string& name, const std::string& action) {
    std::lock_guard<std::mutex> lk(g_frame_mu);
    g_menu_requests.push_back({true, name, action, ""});
}

void plugins_menu_option(const std::string& name, const std::string& key, const std::string& value) {
    std::lock_guard<std::mutex> lk(g_frame_mu);
    g_menu_requests.push_back({false, name, key, value, false});
}

namespace {
bool has_seed_option(const Plugin& p) {
    for (const BbOption* o = p.options; o && o->type; ++o) {
        if (o->key && std::strcmp(o->key, "seed") == 0) return true;
    }
    return false;
}

// The seed a gameplay plugin plays: its "seed" setting, else the one it made
// and kept in <data>/plugins/<name>/seed.txt (the randomizer's way).
std::string plugin_seed(const Plugin& p) {
    std::string seed = config_value((p.name + ".seed").c_str());
    if (seed.empty()) {
        const char* data = hle_fs_data_root();
        if (data && data[0]) {
            std::ifstream in(std::string(data) + "/plugins/" + p.name + "/seed.txt");
            if (in) std::getline(in, seed);
        }
    }
    while (!seed.empty() && (seed.back() == '\r' || seed.back() == ' ')) seed.pop_back();
    return seed;
}

// A seed as the server takes it ([a-z0-9_.-], up to 40): kept when it is
// that already, else a hash of it, so "My Run" and "my run" stay two worlds.
std::string ruleset_seed(const std::string& seed) { return bb::seed_token(seed); }
}  // namespace

namespace {
// The rules this session's own world is played by (not a host's).
std::string own_ruleset() {
    std::lock_guard<std::mutex> lk(g_ruleset_mu);
    std::map<std::string, std::string> own;
    {
        std::lock_guard<std::mutex> rk(g_rules_mu);
        own = g_rules;
    }
    if (!g_ruleset.empty() && own.empty()) return g_ruleset;
    std::vector<std::string> parts;
    bool unseeded = false;
    for (const Plugin& p : g_plugins) {
        if (!p.info || !(p.info->flags & BB_PLUGIN_GAMEPLAY) || p.visitor) continue;
        if (auto it = own.find(p.name); it != own.end()) {
            parts.push_back(it->second);  // what the plugin says it plays (set_rules)
            continue;
        }
        std::string token;
        for (const char ch : p.name) token += (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
        if (has_seed_option(p)) {
            const std::string seed = plugin_seed(p);
            if (seed.empty()) unseeded = true;  // not made yet: ask again next request
            else token += ";seed=" + ruleset_seed(seed);
        }
        parts.push_back(token);
    }
    // The patch manifests that change the game (debug dash, the rally window,
    // bigger weapons, ...: engine/patch_manifest.h), one entry each. Final once
    // the manifests have applied, so the rules are kept only from then on.
    for (const std::string& name : patch_manifests_gameplay()) parts.push_back(patch_rule_token(name));
    const std::string out = ruleset_join(parts);
    if (!unseeded && patch_manifests_done()) g_ruleset = out;
    static std::string logged;
    if (out != logged) {
        logged = out;
        host_log("plugin: this session's online rules (X-BBHost-Ruleset): %s", out.c_str());
    }
    return out;
}

// "boss_rush,randomizer;seed=x" -> its entries without the named plugins'.
std::vector<std::string> rules_without(const std::string& rules, const std::vector<std::string>& names) {
    std::vector<std::string> out;
    std::size_t at = 0;
    while (at <= rules.size()) {
        const std::size_t end = std::min(rules.find(',', at), rules.size());
        const std::string part = rules.substr(at, end - at);
        at = end + 1;
        if (part.empty() || part == "vanilla") continue;
        const std::string name = part.substr(0, part.find(';'));
        if (std::find(names.begin(), names.end(), name) == names.end()) out.push_back(part);
    }
    std::sort(out.begin(), out.end());
    return out;
}
}  // namespace

namespace {
// The pairs, each by its plugins' names and their main switch (a BB_OPT_BOOL
// key; "" for the plugin's on/off alone).
struct Clash {
    const char *a, *a_switch, *b, *b_switch, *text;
};
constexpr Clash kClashes[] = {
    {"quake", "enabled", "iso", "enabled",
     "Quake and Isometric don't work together: both take over the camera. Turn one of them off."},
    // Hunter Cam beside either: Quake's first person and Isometric's view both
    // replace its camera (under Isometric's view it gives the hunter back, as
    // to any other camera's picture), and its facing fights Quake's movement.
    {"quake", "enabled", "hunter_cam", "",
     "Quake and Hunter Cam don't work together: both take over the camera. Turn one of them off."},
    {"iso", "enabled", "hunter_cam", "",
     "Isometric and Hunter Cam don't work together: both take over the camera. Turn one of them off."},
};

bool truthy(const std::string& v) { return v == "true" || v == "1" || v == "on" || v == "yes"; }

// A plugin turned on, with its switch on, as `list` and the config say.
bool entry_on(const std::vector<PluginEntry>& list, const char* name, const char* key) {
    for (const PluginEntry& p : list) {
        if (p.name != name || !p.enabled) continue;
        if (!*key) return true;
        for (const PluginOptionDesc& o : p.options)
            if (o.key == key) return truthy(plugins_option_value(p, o));
        return true;
    }
    return false;
}
}  // namespace

std::string plugins_clash(const std::vector<PluginEntry>& list, const std::string& name) {
    // Every pair it is in that is on - Quake beside both Isometric and Hunter Cam has two - a line each.
    std::string out;
    for (const Clash& c : kClashes) {
        if (name != c.a && name != c.b) continue;
        if (entry_on(list, c.a, c.a_switch) && entry_on(list, c.b, c.b_switch)) out += (out.empty() ? "" : "\n") + std::string(c.text);
    }
    return out;
}

// In game: a banner the first time a pair is on together, and again only
// after they have been apart.
void clash_check() {
    static std::vector<bool> was(sizeof(kClashes) / sizeof(kClashes[0]), false);
    const std::vector<PluginEntry> list = plugins_catalog();
    for (std::size_t i = 0; i < was.size(); ++i) {
        const Clash& c = kClashes[i];
        const bool now = entry_on(list, c.a, c.a_switch) && entry_on(list, c.b, c.b_switch);
        if (now && !was[i]) {
            host_log("plugin: %s and %s are both on: %s", c.a, c.b, c.text);
            host_message_show(c.text, 8.0f);
        }
        was[i] = now;
    }
}

bool plugins_active(const std::string& name) {
    for (const Plugin& p : g_plugins) {
        if (p.name == name && !p.visitor && !p.dormant) return true;
    }
    return false;
}

std::string plugins_ruleset() {
    {
        std::lock_guard<std::mutex> rk(g_rules_mu);
        // A guest playing by its host's rules says so (plugins_enter_world).
        if (!g_visiting.empty()) return g_visiting;
    }
    return own_ruleset();
}

int plugins_aa_claim() { return g_aa.load(std::memory_order_relaxed); }

std::string plugins_aa_owner() {
    std::lock_guard<std::mutex> lk(g_aa_mu);
    return g_aa_takers.empty() ? std::string() : g_aa_takers.front();
}

std::string plugins_aa_owner_scanned() {
    // The files as the setup window found them (they do not change under it);
    // each one's switch as the config holds it now - the Plugins tab changes it.
    static const std::vector<PluginEntry> files = plugins_scan();
    for (const PluginEntry& e : files) {
        const int sw = config_switch(e.name);
        const bool on = !e.bad_signature && (sw == 1 || (sw < 0 && !(e.flags & BB_PLUGIN_OPT_IN)));
        if (on && render_api::aa_of_flags(e.flags) == kAaTake) return e.title;
    }
    return {};
}

std::string plugins_adopts() {
    // As the visitor (plugins_load): with plugins.join_modded_worlds = false
    // the server matches this player only within its own rules.
    if (!join_modded_worlds()) return {};
    std::string out;
    for (const Plugin& p : g_plugins) {
        if (p.info && (p.info->flags & BB_PLUGIN_ADOPTS_RULES)) out += (out.empty() ? "" : ",") + p.name;
    }
    return out;
}

void plugins_enter_world(const std::string& host_rules) {
    if (!host_rules.empty()) {
        // From the server: what bbhost would send itself ([a-z0-9_.;=,-], short),
        // and different from this session's own rules only in plugins it can
        // adopt - else it is not a world this client can play.
        bool ok = host_rules.size() <= 256;
        for (const char ch : host_rules) {
            if (!((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_' || ch == '.' || ch == ';' ||
                  ch == '=' || ch == ',' || ch == '-'))
                ok = false;
        }
        std::vector<std::string> adopt;
        for (const Plugin& p : g_plugins) {
            if (p.info && (p.info->flags & BB_PLUGIN_ADOPTS_RULES)) adopt.push_back(p.name);
        }
        if (ok && rules_without(host_rules, adopt) != rules_without(own_ruleset(), adopt)) ok = false;
        if (!ok) {
            host_log("plugin: the host's rules (%zu bytes) are not ones this session can play by; keeping its own",
                     host_rules.size());
            return;
        }
    }
    std::vector<WorldRulesCallback> calls;
    {
        std::lock_guard<std::mutex> lk(g_rules_mu);
        if (host_rules == g_visiting) return;
        g_visiting = host_rules;
        calls = g_world_rules_callbacks;
    }
    host_log("plugin: %s", host_rules.empty() ? "back to the player's own rules" : ("playing by the host's rules: " + host_rules).c_str());
    for (const WorldRulesCallback& c : calls) {
        if (host_rules.empty()) {
            c.fn(nullptr, c.user);
            continue;
        }
        // The host's entry for this plugin: "randomizer;seed=x" in "boss_rush,randomizer;seed=x".
        std::string entry;
        std::size_t at = 0;
        while (at <= host_rules.size()) {
            const std::size_t end = std::min(host_rules.find(',', at), host_rules.size());
            const std::string part = host_rules.substr(at, end - at);
            if (part == c.name || part.rfind(c.name + ";", 0) == 0) entry = part;
            at = end + 1;
        }
        c.fn(entry.c_str(), c.user);  // "" when the host plays without this plugin
    }
}

void plugins_draw_screen_shapes(float display_w, float display_h) {
    std::lock_guard<std::mutex> lk(g_screen_mu);
    const auto now = std::chrono::steady_clock::now();
    for (auto it = g_screen.begin(); it != g_screen.end();) {
        if (now - it->second.at > kScreenHold) {
            it = g_screen.erase(it);
            continue;
        }
        for (const BbScreenTri& t : it->second.tris)
            host_overlay_tri(t.x[0] * display_w, t.y[0] * display_h, t.x[1] * display_w, t.y[1] * display_h,
                             t.x[2] * display_w, t.y[2] * display_h, t.rgba);
        ++it;
    }
}
