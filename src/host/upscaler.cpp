#include "host/upscaler.h"

#include "bbhost_version.h"
#include "core/config.h"
#include "host/ffx_memory.h"
#include "host/plugins.h"
#include "host/settings.h"
#include "log.h"

#include <cmath>
#include <cstdlib>
#include <string>

namespace {

// The method asked for, run here or not: BBHOST_UPSCALE over Graphics >
// Upscaling (the settings' 0 off, 1 DLSS, 2 FSR, 3 FSR 3, 4 TAA).
int method_asked() {
    static const int env = [] {
        const char* e = std::getenv("BBHOST_UPSCALE");
        if (!e || !*e) return -1;
        const std::string v = e;
        return v == "dlss" ? 1 : v == "fsr" || v == "fsr3" ? 2 : v == "taa" ? kUpscaleTaa : 0;
    }();
    if (env >= 0) return env;
    const int setting = host_settings_ref().upscaler;
    return setting == 3 ? 2 : setting == 4 ? kUpscaleTaa : setting;
}

float halton(std::uint32_t i, std::uint32_t base) {
    float f = 1.0f, r = 0.0f;
    for (; i; i /= base) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(i % base);
    }
    return r;
}

// TAA's jitter: Halton (2, 3) over 8 phases, centred, never phase 0 (the
// centre itself); and its LOD bias, none (Numity1504's step 9: the negative
// bias is for upscaling only).
void taa_jitter(std::uint32_t frame, float* x, float* y) {
    const std::uint32_t phase = frame % 8 + 1;
    *x = halton(phase, 2) - 0.5f;
    *y = halton(phase, 3) - 0.5f;
}
constexpr float kTaaMipBias = 0.0f;

}  // namespace

#if defined(_WIN32) || defined(__linux__)
#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "host/upscaler_ffx.h"
#include "upscaler_bridge.h"

#include <algorithm>
#include <cmath>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <filesystem>
#include <atomic>
#include <mutex>
#include <string>
#include <vector>

namespace {

// The upscaler bridge: DLSS and FSR on Windows (Numity1504's upscaler_bridge.dll), DLSS on Linux (bbhost's NGX bridge).
const ub_api* g_ub = nullptr;
ub_context* g_ctx = nullptr;
bool g_attached = false;
#if !defined(_WIN32)
// FSR on Linux: bbhost's FidelityFX library behind the same API, in bbhost itself (host/upscaler_ffx.h).
const ub_api* g_fsr = nullptr;
ub_context* g_fsr_ctx = nullptr;
bool g_fsr_attached = false;
// FSR 4 on Linux: AMD's own Windows DLLs behind the same API through bbhost's PE loader (host/upscaler_ffx.h
// upscaler_ffx_pe_api). Used for FSR when FSR 4 is chosen and the DLLs offer it here; FSR 3 (and FSR 4 where it is not
// offered) stays bbhost's own library.
const ub_api* g_fsr4 = nullptr;
ub_context* g_fsr4_ctx = nullptr;
bool g_fsr4_attached = false;
std::atomic<bool> g_caps_fsr4{false};
#endif
// The table, context and attachment a method goes through (1 DLSS, 2 FSR).
struct Route {
    const ub_api* api;
    ub_context* ctx;
    bool attached;
};
Route route(int method) {
#if !defined(_WIN32)
    if (method == 2 && g_fsr4_attached && g_caps_fsr4.load(std::memory_order_relaxed) && !upscaler_fsr3_override())
        return {g_fsr4, g_fsr4_ctx, g_fsr4_attached};
    if (method == 2) return {g_fsr, g_fsr_ctx, g_fsr_attached};
#else
    (void)method;
#endif
    return {g_ub, g_ctx, g_attached};
}
std::mutex g_caps_mu;
UpscalerCaps g_caps;  // under g_caps_mu
// Its two methods' availability, read at every draw (upscaler_method) without
// the lock or a copy of the caps' four strings: the copy's allocations and the
// lock's contention between the run parts were ~4% of the command processor.
std::atomic<bool> g_caps_dlss{false}, g_caps_fsr{false};

void UB_CALL bridge_log(void*, int32_t level, const char* line) {
    host_log("upscaler: %s%s", level == UB_LOG_ERROR ? "error: " : level == UB_LOG_WARNING ? "warning: " : "", line);
}

// upscaler_open has run: from then on the device's caps say what can run.
std::atomic<bool> g_tried{false};

#if !defined(_WIN32)
// The bridges bbhost loads on Linux, beside the executable, the first found:
// the upscaler bridge's own source built for Linux under the Windows DLL's
// name (upscaler_bridge.so), Numity1504's own under a library's name, should
// he make one, else bbhost's NGX bridge (src/ngx_bridge: DLSS through NVIDIA's
// NGX). The same API, so each takes the place of those after it.
constexpr const char* kNgxBridge = "libbbhost_ngx_bridge.so";
constexpr const char* kLinuxBridges[] = {"upscaler_bridge.so", "libupscaler_bridge.so", kNgxBridge};

bool bridge_beside_exe() {
    static const bool beside = [] {
        for (const char* name : kLinuxBridges) {
            std::error_code ec;
            if (std::filesystem::is_regular_file(std::filesystem::path(config_exe_dir()) / name, ec)) return true;
        }
        return false;
    }();
    return beside;
}

// bbhost's FidelityFX library beside the executable (FSR 3, host/upscaler_ffx.h).
bool ffx_beside_exe() {
    static const bool beside = [] {
        std::error_code ec;
        return std::filesystem::is_regular_file(std::filesystem::path(config_exe_dir()) / kFfxLibrary, ec);
    }();
    return beside;
}

// FSR 3: bbhost's FidelityFX library, opened through its table (its own lines say what it found).
bool open_fsr(const std::string& dir) {
    if (!ffx_beside_exe()) {
        host_log("upscaler: no %s beside bbhost (%s): FSR 3 is not available", kFfxLibrary, dir.c_str());
        return false;
    }
    const ub_api* api = upscaler_ffx_api();
    ub_open_desc od{};
    od.struct_size = sizeof(od);
    od.vendor_folder = dir.c_str();
    od.engine_version = BBHOST_VERSION;
    od.log = &bridge_log;
    if (!api || api->open_context(&od, &g_fsr_ctx) != UB_OK) {
        host_log("upscaler: FSR 3 is not available: %s", api ? api->last_error(nullptr) : "no FidelityFX path in this build");
        return false;
    }
    g_fsr = api;
    return true;
}

// FSR 4 through AMD's DLLs, unless BBHOST_LINUX_FSR4=0 or [upscaler] linux_fsr4 = false in bbhost.toml: then they are
// never loaded.
bool linux_fsr4_wanted() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_LINUX_FSR4");
        if (e && *e) return e[0] != '0';
        return config_value("upscaler.linux_fsr4") != "false";
    }();
    return on;
}
bool fsr4_dlls_beside_exe() {
    static const bool beside = [] {
        std::error_code ec;
        const std::filesystem::path dir = config_exe_dir();
        return std::filesystem::is_regular_file(dir / "amd_fidelityfx_loader_vk.dll", ec) &&
               std::filesystem::is_regular_file(dir / "amd_fidelityfx_upscaler_vk.dll", ec);
    }();
    return beside;
}
// What keeps FSR 4 off before there is a device, "" for nothing (upscaler_open, before any other thread).
std::string g_fsr4_off;
void open_fsr4(const std::string& dir) {
    const ub_api* api = upscaler_ffx_pe_api();
    g_fsr4_off = !linux_fsr4_wanted() ? "turned off: linux_fsr4 = false in bbhost.toml, or BBHOST_LINUX_FSR4=0"
                 : !api               ? "this build has no loader for AMD's DLLs: x86-64 Linux only"
                 : !fsr4_dlls_beside_exe()
                     ? "AMD's amd_fidelityfx_loader_vk.dll and amd_fidelityfx_upscaler_vk.dll are not beside bbhost"
                     : "";
    if (!g_fsr4_off.empty()) {
        host_log("upscaler: FSR 4 is not available: %s", g_fsr4_off.c_str());
        return;
    }
    ub_open_desc od{};
    od.struct_size = sizeof(od);
    od.vendor_folder = dir.c_str();
    od.engine_version = BBHOST_VERSION;
    od.log = &bridge_log;
    if (api->open_context(&od, &g_fsr4_ctx) != UB_OK) {
        g_fsr4_off = api->last_error(nullptr);
        host_log("upscaler: FSR 4 is not available: %s", g_fsr4_off.c_str());
        return;
    }
    g_fsr4 = api;
}
#endif

}  // namespace

bool upscaler_open() {
    g_tried.store(true, std::memory_order_release);
    if (const char* e = std::getenv("BBHOST_UPSCALER"); e && e[0] == '0') {
        host_log("upscaler: off (BBHOST_UPSCALER=0)");
        return false;
    }
#if defined(_WIN32)
    const std::filesystem::path dll = std::filesystem::path(config_exe_dir()) / "upscaler_bridge.dll";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(dll, ec)) {
        host_log("upscaler: no upscaler_bridge.dll beside bbhost.exe: DLSS and FSR 3/4 are not available");
        return false;
    }
    // Its own folder first for what it loads (the vendors' files beside it).
    HMODULE h = LoadLibraryExW(dll.wstring().c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!h) {
        host_log("upscaler: %s did not load (error %lu)", dll.string().c_str(), GetLastError());
        return false;
    }
    auto get_api = reinterpret_cast<PFN_ub_get_api>(reinterpret_cast<void*>(GetProcAddress(h, "ub_get_api")));
    const ub_api* api = get_api ? get_api(UB_API_VERSION) : nullptr;
    if (!api) {
        host_log("upscaler: %s is not a bridge of API %u", dll.string().c_str(), UB_API_VERSION);
        return false;
    }
    const std::string folder = dll.parent_path().string();
    ub_open_desc od{};
    od.struct_size = sizeof(od);
    od.vendor_folder = folder.c_str();
    od.engine_version = BBHOST_VERSION;
    od.log = &bridge_log;
    if (api->open_context(&od, &g_ctx) != UB_OK) {
        host_log("upscaler: the bridge did not open: %s", api->last_error(nullptr));
        return false;
    }
    g_ub = api;
    host_log("upscaler: %s loaded", dll.string().c_str());
    return true;
#else
    // From the executable's own folder (/proc/self/exe's, never a library
    // path), RTLD_LOCAL: nothing of the bridge's reaches anything else.
    const std::string dir = config_exe_dir();
    void* h = nullptr;
    std::string path;
    bool seen = false;
    for (const char* name : kLinuxBridges) {
        const std::string p = dir + "/" + name;
        std::error_code ec;
        if (!std::filesystem::is_regular_file(p, ec)) continue;
        seen = true;
        if ((h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL))) {
            path = p;
            break;
        }
        host_log("upscaler: %s did not load: %s", p.c_str(), dlerror());
    }
    // FSR 3 whatever the bridge: bbhost's FidelityFX library; FSR 4 beside it, from AMD's DLLs.
    const bool fsr = open_fsr(dir);
    open_fsr4(dir);
    if (!h) {
        if (!seen) host_log("upscaler: no %s beside bbhost (%s): DLSS is not available", kNgxBridge, dir.c_str());
        return fsr;
    }
    auto get_api = reinterpret_cast<PFN_ub_get_api>(dlsym(h, "ub_get_api"));
    const ub_api* api = get_api ? get_api(UB_API_VERSION) : nullptr;
    if (!api) {
        host_log("upscaler: %s is not a bridge of API %u", path.c_str(), UB_API_VERSION);
        return fsr;
    }
    // NGX's data folder (its logs, when it logs) under the run's own settings
    // folder: BBHOST_CONFIG_DIR's in a test, never the player's then.
    const std::string data = config_user_dir() + "/ngx";
    ub_open_desc od{};
    od.struct_size = sizeof(od);
    od.vendor_folder = dir.c_str();
    od.data_folder = data.c_str();
    od.engine_version = BBHOST_VERSION;
    od.log = &bridge_log;
    if (api->open_context(&od, &g_ctx) != UB_OK) {
        host_log("upscaler: the bridge did not open: %s", api->last_error(nullptr));
        return fsr;
    }
    g_ub = api;
    host_log("upscaler: %s loaded", path.c_str());
    return true;
#endif
}

const VkInstanceCreateInfo* upscaler_prepare_instance(const VkInstanceCreateInfo* in) {
    if (!g_ub) return in;
    const VkInstanceCreateInfo* out = in;
    g_ub->prepare_instance(g_ctx, vkGetInstanceProcAddr, in, &out);
    return out ? out : in;
}

void upscaler_instance_done(VkResult r) {
    if (g_ub) g_ub->instance_done(g_ctx, r);
}

bool upscaler_instance_retry(const VkInstanceCreateInfo* in, const VkInstanceCreateInfo* used) { return g_ub && used != in; }

const VkDeviceCreateInfo* upscaler_prepare_device(VkInstance instance, VkPhysicalDevice phys, const VkDeviceCreateInfo* in) {
    if (!g_ub) return in;
    const VkDeviceCreateInfo* out = in;
    g_ub->prepare_device(g_ctx, instance, phys, in, &out);
    return out ? out : in;
}

void upscaler_device_done(VkResult r) {
    if (g_ub) g_ub->device_done(g_ctx, r);
}

void upscaler_attach(VkInstance instance, VkPhysicalDevice phys, VkDevice device, std::uint32_t frames_in_flight) {
    ub_device_desc dd{};
    dd.struct_size = sizeof(dd);
    dd.frames_in_flight = frames_in_flight;
    dd.instance = instance;
    dd.physical_device = phys;
    dd.device = device;
    dd.get_instance_proc_addr = vkGetInstanceProcAddr;
    VkPhysicalDeviceMemoryProperties mp{};
    if (auto memory = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceMemoryProperties")))
        memory(phys, &mp);
    dd.get_device_proc_addr = ffx_memory::look_up(mp);
    UpscalerCaps c;
    if (g_ub && g_ub->attach_device(g_ctx, &dd) != UB_OK) {
        host_log("upscaler: attach failed: %s", g_ub->last_error(g_ctx));
    } else if (g_ub) {
        g_attached = true;
        ub_caps caps{};
        caps.struct_size = sizeof(caps);
        if (g_ub->get_caps(g_ctx, &caps) == UB_OK) {
            c.loaded = true;
            c.dlss = caps.dlss_available != 0;
            c.fsr = caps.fsr_available != 0;
            c.fsr4 = caps.fsr4_available != 0;
            c.dlss_version = caps.dlss_version;
            c.fsr_versions = caps.fsr_versions;
            c.dlss_reason = caps.dlss_reason;
            c.fsr_reason = caps.fsr_reason;
#if defined(_WIN32)
            host_log("upscaler: bridge %s; DLSS %s%s%s; FSR %s%s%s%s", caps.bridge_version, c.dlss ? "available " : "not available",
                     c.dlss ? caps.dlss_version : "", c.dlss || !caps.dlss_reason[0] ? "" : (std::string(" (") + caps.dlss_reason + ")").c_str(),
                     c.fsr ? "available: " : "not available", c.fsr ? caps.fsr_versions : "", c.fsr4 ? " (FSR 4 here)" : "",
                     c.fsr || !caps.fsr_reason[0] ? "" : (std::string(" (") + caps.fsr_reason + ")").c_str());
#else
            host_log("upscaler: bridge %s; DLSS %s%s%s", caps.bridge_version, c.dlss ? "available " : "not available",
                     c.dlss ? caps.dlss_version : "", c.dlss || !caps.dlss_reason[0] ? "" : (std::string(" (") + caps.dlss_reason + ")").c_str());
#endif
        }
    }
#if !defined(_WIN32)
    // FSR on Linux: bbhost's FidelityFX library, whatever the bridge says of FSR (its own FSR, should a bridge have one,
    // is not used: one FSR, the same everywhere on Linux).
    c.fsr = c.fsr4 = false;
    c.fsr_versions.clear();
    c.fsr_reason = "no " + std::string(kFfxLibrary) + " beside bbhost";
    if (g_fsr && g_fsr->attach_device(g_fsr_ctx, &dd) != UB_OK) {
        c.fsr_reason = g_fsr->last_error(g_fsr_ctx);
        host_log("upscaler: FSR 3's attach failed: %s", c.fsr_reason.c_str());
    } else if (g_fsr) {
        g_fsr_attached = true;
        ub_caps caps{};
        caps.struct_size = sizeof(caps);
        if (g_fsr->get_caps(g_fsr_ctx, &caps) == UB_OK) {
            c.fsr_loaded = true;
            c.fsr = caps.fsr_available != 0;
            c.fsr_versions = caps.fsr_versions;
            c.fsr_reason = caps.fsr_reason;
        }
        host_log("upscaler: FSR %s%s%s", c.fsr ? "available: " : "not available", c.fsr ? c.fsr_versions.c_str() : "",
                 c.fsr || c.fsr_reason.empty() ? "" : (" (" + c.fsr_reason + ")").c_str());
    }
    c.fsr4_reason = g_fsr4_off;
    if (g_fsr4 && g_fsr4->attach_device(g_fsr4_ctx, &dd) != UB_OK) {
        c.fsr4_reason = g_fsr4->last_error(g_fsr4_ctx);
        host_log("upscaler: FSR 4's attach failed: %s", c.fsr4_reason.c_str());
    } else if (g_fsr4) {
        g_fsr4_attached = true;
        ub_caps caps{};
        caps.struct_size = sizeof(caps);
        if (g_fsr4->get_caps(g_fsr4_ctx, &caps) == UB_OK) {
            c.fsr4 = caps.fsr4_available != 0;
            c.fsr4_reason = caps.fsr_reason;
            if (c.fsr4) c.fsr_versions = caps.fsr_versions;  // (AMD's list, newest first)
            host_log("upscaler: FSR 4 (AMD's DLLs) %s%s", c.fsr4 ? "available: " : "not available",
                     c.fsr4 ? caps.fsr_versions : (std::string(" (") + caps.fsr_reason + ")").c_str());
        }
    }
    g_caps_fsr4.store(c.fsr4, std::memory_order_relaxed);
    host_log("upscaler: the Upscaling list offers Off, TAA%s%s%s", c.fsr ? ", FSR 3" : "", c.fsr4 ? ", FSR 4" : "", c.dlss ? ", DLSS" : "");
#endif
    std::lock_guard<std::mutex> lk(g_caps_mu);
    g_caps = c;
    g_caps_dlss.store(c.dlss, std::memory_order_relaxed);
    g_caps_fsr.store(c.fsr, std::memory_order_relaxed);
}

UpscalerCaps upscaler_caps() {
    std::lock_guard<std::mutex> lk(g_caps_mu);
    return g_caps;
}

bool upscaler_wants_compute_derivatives() {
#if defined(_WIN32)
    return false;
#else
    return g_fsr != nullptr || g_fsr4 != nullptr;
#endif
}

bool upscaler_wants_fsr4(std::uint32_t vendor) {
#if defined(_WIN32)
    (void)vendor;
    return false;
#else
    return g_fsr4 != nullptr && vendor == 0x1002;  // (AMD: FSR 4 runs on no other)
#endif
}

namespace {
std::atomic<bool> g_failed{false};  // an evaluate failed: the plain picture from then on
}  // namespace

// BBsuite's layer beside the exe (a vulkan-1.dll whose version resource's
// ProductName does not start with "Vulkan": not the loader). It runs its own
// TAA and jitter, so ours stays off with it - the bridge's UB_ERR_BLOCKED for
// TAA, which has no bridge to ask (Numity1504's step 9, "Only one AA") -
// unless a plugin leaves the anti-aliasing to bbhost (plugin API 27,
// host/plugins.h): then the layer is that plugin's, and runs no TAA of its own.
// BBHOST_UPSCALE_LAYER=1 (a test): as if one were there, on any platform.
static bool layer_test() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_UPSCALE_LAYER");
        const bool layer = e && e[0] == '1';
        if (layer)
            host_log("upscaler: BBHOST_UPSCALE_LAYER=1: as if a Vulkan layer were beside bbhost - TAA stays off unless a plugin leaves "
                     "the anti-aliasing to bbhost");
        return layer;
    }();
    return on;
}
#if defined(_WIN32)
bool bbsuite_layer_present() {
    if (layer_test()) return true;
    static const bool present = [] {
        wchar_t exe[MAX_PATH];
        const DWORD n = GetModuleFileNameW(nullptr, exe, MAX_PATH);
        if (!n || n >= MAX_PATH) return false;
        const std::filesystem::path dll = std::filesystem::path(exe).parent_path() / L"vulkan-1.dll";
        std::error_code ec;
        if (!std::filesystem::exists(dll, ec)) return false;
        DWORD handle = 0;
        const DWORD size = GetFileVersionInfoSizeW(dll.c_str(), &handle);
        std::wstring product;
        if (size) {
            std::vector<unsigned char> info(size);
            struct Lang {
                WORD lang, page;
            }* langs = nullptr;
            UINT len = 0;
            if (GetFileVersionInfoW(dll.c_str(), 0, size, info.data()) &&
                VerQueryValueW(info.data(), L"\\VarFileInfo\\Translation", reinterpret_cast<void**>(&langs), &len) && len >= sizeof(Lang)) {
                wchar_t key[64];
                swprintf(key, 64, L"\\StringFileInfo\\%04x%04x\\ProductName", langs[0].lang, langs[0].page);
                wchar_t* name = nullptr;
                if (VerQueryValueW(info.data(), key, reinterpret_cast<void**>(&name), &len) && name && len) product = name;
            }
        }
        const bool other = product.rfind(L"Vulkan", 0) != 0;
        host_log("upscaler: a vulkan-1.dll beside bbhost.exe (%ls): %s", product.empty() ? L"no product name" : product.c_str(),
                 other ? "BBsuite's or another layer - TAA stays off (it runs its own) unless a plugin leaves the anti-aliasing to bbhost"
                       : "the Vulkan loader");
        return other;
    }();
    return present;
}
#else
bool bbsuite_layer_present() { return layer_test(); }  // (BBsuite is a Windows layer)
#endif

bool upscaler_layer_blocks_taa() { return bbsuite_layer_present() && plugins_aa_claim() != kAaLeave; }

bool upscaler_offered(int index) {
#if defined(_WIN32)
    return index >= 0 && index <= 4;
#else
    if (index == 0 || index == 1) return true;  // Off, TAA
    const bool tried = g_tried.load(std::memory_order_acquire);
    // FSR 3: the device's answer, or before there is one (the setup window) bbhost's FidelityFX library beside bbhost.
    if (index == 2) return tried ? g_caps_fsr.load(std::memory_order_relaxed) : ffx_beside_exe();
    // FSR 4: the device's answer, or before there is one AMD's DLLs beside bbhost.
    if (index == 3) return linux_fsr4_wanted() && (tried ? g_caps_fsr4.load(std::memory_order_relaxed) : fsr4_dlls_beside_exe());
    if (index != 4) return false;
    // DLSS: the device's answer, or before there is one a bridge beside bbhost.
    return tried ? g_caps_dlss.load(std::memory_order_relaxed) : bridge_beside_exe();
#endif
}

int upscaler_method() {
    // A plugin that does the anti-aliasing itself (plugin API 27,
    // host/plugins.h): none of bbhost's runs while it is on - and so no jitter
    // and no mip bias either, which follow the method.
    const int claim = plugins_aa_claim();
    if (claim == kAaTake) return 0;
    // Chosen, it wins over a plugin's 3D at a size of its own (host/scene_look.h).
    // TAA is bbhost's own: it needs neither the bridge nor its caps - only no
    // BBsuite beside it, or a plugin that leaves the anti-aliasing to bbhost.
    const int asked = method_asked();
    if (asked == kUpscaleTaa) {
        if (!bbsuite_layer_present()) return kUpscaleTaa;
        if (claim != kAaLeave) return 0;
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            host_log("upscaler: a plugin leaves the anti-aliasing to bbhost: TAA runs beside the Vulkan layer");
        return kUpscaleTaa;
    }
    if (!asked || !route(asked).attached || g_failed.load(std::memory_order_relaxed)) return 0;
    // (FSR: route(2) picks FSR 4 or FSR 3, and is attached only where its library is.)
    return (asked == 1 && g_caps_dlss.load(std::memory_order_relaxed)) || (asked == 2 && (g_caps_fsr.load(std::memory_order_relaxed) ||
#if !defined(_WIN32)
                                                                                          g_caps_fsr4.load(std::memory_order_relaxed) ||
#endif
                                                                                          false))
               ? asked
               : 0;
}

void upscaler_jitter(int method, std::uint32_t quality, std::uint32_t output_w, std::uint32_t output_h, std::uint32_t frame, float* x,
                     float* y) {
    *x = *y = 0.0f;
    if (method == kUpscaleTaa) return taa_jitter(frame, x, y);
    const Route r = route(method);
    if (!r.api || !method) return;
    ub_render_info ri{};
    ri.struct_size = sizeof(ri);
    if (r.api->get_render_info(r.ctx, method == 1 ? UB_METHOD_DLSS : UB_METHOD_FSR, quality, output_w, output_h, &ri) != UB_OK ||
        !ri.jitter_phases)
        return;
    r.api->get_jitter(frame % ri.jitter_phases, ri.jitter_phases, x, y);
}

float upscaler_mip_bias(int method, std::uint32_t quality, std::uint32_t output_w, std::uint32_t output_h) {
    if (method == kUpscaleTaa) return kTaaMipBias;
    const Route r = route(method);
    if (!r.api || !method) return 0.0f;
    ub_render_info ri{};
    ri.struct_size = sizeof(ri);
    if (r.api->get_render_info(r.ctx, method == 1 ? UB_METHOD_DLSS : UB_METHOD_FSR, quality, output_w, output_h, &ri) != UB_OK) return 0.0f;
    return ri.mip_bias;
}

void upscaler_jitter_sized(int method, std::uint32_t render_w, std::uint32_t output_w, std::uint32_t frame, float* x, float* y) {
    *x = *y = 0.0f;
    if (method == kUpscaleTaa) return taa_jitter(frame, x, y);
    const Route rt = route(method);
    if (!rt.api || !method || !render_w || !output_w) return;
    const double r = static_cast<double>(output_w) / render_w;
    const auto phases = static_cast<std::uint32_t>(std::max(8.0, std::ceil(8.0 * r * r)));
    rt.api->get_jitter(frame % phases, phases, x, y);
}

float upscaler_mip_bias_sized(int method, std::uint32_t render_w, std::uint32_t output_w) {
    // TAA's own, and as the others below the output: by the ratio.
    if (method == kUpscaleTaa)
        return kTaaMipBias + (render_w && output_w ? static_cast<float>(std::log2(static_cast<double>(render_w) / output_w)) : 0.0f);
    if (!route(method).api || !method || !render_w || !output_w) return 0.0f;
    return static_cast<float>(std::log2(static_cast<double>(render_w) / output_w) - 1.0);
}

bool upscaler_fsr3_override() {
    const char* e = std::getenv("BBHOST_UPSCALE");
    if (e && *e) return std::strcmp(e, "fsr3") == 0;
    return host_settings_ref().upscaler == 3;
}

bool upscaler_evaluate(VkCommandBuffer cb, const UpscaleCall& c) {
    const Route r = route(c.method);
    if (!r.api || !r.attached || g_failed.load(std::memory_order_relaxed)) return false;
    auto img = [](const UpscaleImage& i) {
        ub_image u{};
        u.image = i.image;
        u.view = i.view;
        u.format = i.format;
        u.layout = i.layout;
        return u;
    };
    ub_evaluate_desc d{};
    d.struct_size = sizeof(d);
    d.method = c.method == 1 ? UB_METHOD_DLSS : UB_METHOD_FSR;
    d.quality = c.quality;
    d.flags = (c.reset ? UB_EVAL_RESET : 0u) | (c.method == 2 && upscaler_fsr3_override() ? UB_EVAL_FSR3 : 0u) |
              (c.depth_inverted ? UB_EVAL_DEPTH_INVERTED : 0u);
    d.render_width = c.render_w;
    d.render_height = c.render_h;
    d.output_width = c.output_w;
    d.output_height = c.output_h;
    d.color = img(c.color);
    d.depth = img(c.depth);
    d.motion = img(c.motion);
    d.output = img(c.output);
    d.jitter_x = c.jitter_x;
    d.jitter_y = c.jitter_y;
    d.motion_scale_x = d.motion_scale_y = c.motion_scale;
    d.frame_time_ms = c.frame_ms;
    d.camera_near = c.near_m;
    d.camera_far = c.far_m;
    d.camera_fov_y = c.fov_y;
    d.dlss_preset = c.dlss_preset;  // a 1.0.0 bridge (no such field) reads its struct only as far as its own
    if (r.api->evaluate(r.ctx, cb, &d) == UB_OK) return true;
#if !defined(_WIN32)
    // FSR 4 failed and FSR 3 is there: only FSR 4 goes, and the next frame's route is FSR 3's.
    if (r.api == g_fsr4 && g_caps_fsr.load(std::memory_order_relaxed)) {
        const std::string why = r.api->last_error(r.ctx);
        g_caps_fsr4.store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(g_caps_mu);
            g_caps.fsr4 = false;
            g_caps.fsr4_reason = why;
        }
        host_log("upscaler: FSR 4's evaluate failed, FSR 3 from now on: %s", why.c_str());
        return false;
    }
#endif
    g_failed.store(true, std::memory_order_relaxed);
    host_log("upscaler: evaluate failed, the plain picture from now on: %s", r.api->last_error(r.ctx));
    return false;
}

#else  // no bridge outside Windows and Linux

bool upscaler_open() { return false; }
bool upscaler_wants_compute_derivatives() { return false; }
bool upscaler_wants_fsr4(std::uint32_t) { return false; }
bool upscaler_offered(int index) { return index == 0 || index == 1; }
const VkInstanceCreateInfo* upscaler_prepare_instance(const VkInstanceCreateInfo* in) { return in; }
void upscaler_instance_done(VkResult) {}
bool upscaler_instance_retry(const VkInstanceCreateInfo*, const VkInstanceCreateInfo*) { return false; }
const VkDeviceCreateInfo* upscaler_prepare_device(VkInstance, VkPhysicalDevice, const VkDeviceCreateInfo* in) { return in; }
void upscaler_device_done(VkResult) {}
void upscaler_attach(VkInstance, VkPhysicalDevice, VkDevice, std::uint32_t) {}
UpscalerCaps upscaler_caps() { return {}; }
int upscaler_method() { return plugins_aa_claim() != kAaTake && method_asked() == kUpscaleTaa ? kUpscaleTaa : 0; }
bool upscaler_layer_blocks_taa() { return false; }
bool upscaler_fsr3_override() { return false; }
void upscaler_jitter_sized(int method, std::uint32_t, std::uint32_t, std::uint32_t frame, float* x, float* y) {
    *x = *y = 0.0f;
    if (method == kUpscaleTaa) taa_jitter(frame, x, y);
}
float upscaler_mip_bias_sized(int method, std::uint32_t render_w, std::uint32_t output_w) {
    if (method != kUpscaleTaa) return 0.0f;
    return kTaaMipBias + (render_w && output_w ? static_cast<float>(std::log2(static_cast<double>(render_w) / output_w)) : 0.0f);
}
bool upscaler_evaluate(VkCommandBuffer, const UpscaleCall&) { return false; }
void upscaler_jitter(int method, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t frame, float* x, float* y) {
    *x = *y = 0.0f;
    if (method == kUpscaleTaa) taa_jitter(frame, x, y);
}
float upscaler_mip_bias(int method, std::uint32_t, std::uint32_t, std::uint32_t) { return method == kUpscaleTaa ? kTaaMipBias : 0.0f; }

#endif
