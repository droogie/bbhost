#include "host/foreign_hooks.h"

#include "log.h"

#include <atomic>
#include <cstring>
#include <cctype>
#include <cwchar>
#include <cwctype>

#if defined(_WIN32)
#include <windows.h>
#include <winternl.h>
#else
#include <link.h>
#endif

namespace {

struct Hook {
    const char* module;  // the file a process holds when the hook is in (Linux: part of the name)
    const char* what;
    bool obs;
    bool in_present = true;  // draws its own image inside the present (an OSD, an overlay)
    bool guarded = false;    // kept inert under Overlays: None (host_foreign_hooks_guard)
};

#if defined(_WIN32)
constexpr Hook kHooks[] = {
    {"graphics-hook64.dll", "OBS game capture", true, false, true},
    {"RTSSHooks64.dll", "RivaTuner Statistics Server", false, true, true},
    {"GameOverlayRenderer64.dll", "the Steam overlay", false},
    {"DiscordHook64.dll", "the Discord overlay", false, true, true},
    {"EOSOverlayRenderer-Win64-Shipping.dll", "the Epic overlay", false, true, true},
    {"ow-graphics-hook64.dll", "the Overwolf overlay", false, true, true},
    {"ReShade64.dll", "ReShade", false},
    {"fraps64.dll", "Fraps", false, true, true},
};
#else
constexpr Hook kHooks[] = {
    {"libobs_vkcapture", "OBS game capture (obs-vkcapture)", true, false},
    {"libMangoHud", "MangoHud", false},
    {"gameoverlayrenderer", "the Steam overlay", false},
    {"libVkLayer_MESA_overlay", "Mesa's overlay layer", false},
};
#endif

// The guarded hooks kept inert (host_foreign_hooks_guard), a bit each by kHooks' place.
std::atomic<unsigned> g_inert{0};

bool inert(const Hook& h) { return (g_inert.load(std::memory_order_relaxed) >> (&h - kHooks)) & 1u; }

bool loaded(const char* module) {
#if defined(_WIN32)
    return GetModuleHandleA(module) != nullptr;
#else
    struct Find {
        const char* name;
        bool found;
    } f{module, false};
    dl_iterate_phdr(
        [](dl_phdr_info* info, size_t, void* user) {
            auto* f = static_cast<Find*>(user);
            if (info->dlpi_name && std::strstr(info->dlpi_name, f->name)) {
                f->found = true;
                return 1;
            }
            return 0;
        },
        &f);
    return f.found;
#endif
}

#if defined(_WIN32)
// LdrRegisterDllNotification's (ntdll, documented): a DLL mapped, before its
// imports are bound and its entry point runs.
struct DllLoaded {
    ULONG flags;
    const UNICODE_STRING* full_name;
    const UNICODE_STRING* base_name;
    void* base;
    ULONG size;
};
using DllNotify = VOID(CALLBACK*)(ULONG reason, const void* data, void* context);
using LdrRegisterDllNotificationFn = LONG(NTAPI*)(ULONG flags, DllNotify cb, void* context, void** cookie);

bool same_name(const UNICODE_STRING* u, const char* name) {
    if (!u || !u->Buffer) return false;
    const std::size_t n = u->Length / sizeof(wchar_t), m = std::strlen(name);
    if (n != m) return false;
    for (std::size_t i = 0; i < n; ++i) {
        const wchar_t a = u->Buffer[i];
        const char b = name[i];
        if (std::towlower(a) != static_cast<wchar_t>(std::tolower(static_cast<unsigned char>(b)))) return false;
    }
    return true;
}

// The DLL's entry point made `mov eax, 1; ret`: DllMain answers TRUE and does
// nothing, for every reason (attach, detach, threads).
bool answer_entry(void* base) {
    auto* dos = static_cast<IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
    auto* nt = reinterpret_cast<IMAGE_NT_HEADERS*>(static_cast<unsigned char*>(base) + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || !nt->OptionalHeader.AddressOfEntryPoint) return false;
    unsigned char* entry = static_cast<unsigned char*>(base) + nt->OptionalHeader.AddressOfEntryPoint;
    static const unsigned char kStub[] = {0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3};
    DWORD old = 0;
    if (!VirtualProtect(entry, sizeof(kStub), PAGE_EXECUTE_READWRITE, &old)) return false;
    std::memcpy(entry, kStub, sizeof(kStub));
    VirtualProtect(entry, sizeof(kStub), old, &old);
    FlushInstructionCache(GetCurrentProcess(), entry, sizeof(kStub));
    return true;
}

VOID CALLBACK on_dll(ULONG reason, const void* data, void*) {
    if (reason != 1 || !data) return;  // LDR_DLL_NOTIFICATION_REASON_LOADED
    const auto* d = static_cast<const DllLoaded*>(data);
    for (const Hook& h : kHooks) {
        if (!h.guarded || !same_name(d->base_name, h.module)) continue;
        const bool ok = answer_entry(d->base);
        if (ok) g_inert.fetch_or(1u << (&h - kHooks), std::memory_order_relaxed);
        host_log("overlays: %s (%s) came into the process - %s (Overlays: None)", h.what, h.module,
                 ok ? "kept inert: its entry point answered, nothing of it runs" : "could not be kept inert");
        return;
    }
}
#endif

}  // namespace

void host_foreign_hooks_guard(bool on) {
#if defined(_WIN32)
    static std::atomic<bool> done{false};
    if (!on || done.exchange(true)) return;
    // Global window hooks (SetWindowsHookEx from another process: RivaTuner's way
    // in, OBS's anti-cheat-compatible one), AppInit DLLs and legacy IMEs: off.
    PROCESS_MITIGATION_EXTENSION_POINT_DISABLE_POLICY ext{};
    ext.DisableExtensionPoints = 1;
    const bool ext_ok = SetProcessMitigationPolicy(ProcessExtensionPointDisablePolicy, &ext, sizeof(ext)) != 0;
    bool notify_ok = false;
    if (HMODULE ntdll = GetModuleHandleW(L"ntdll.dll")) {
        auto reg = reinterpret_cast<LdrRegisterDllNotificationFn>(reinterpret_cast<void*>(GetProcAddress(ntdll, "LdrRegisterDllNotification")));
        void* cookie = nullptr;
        notify_ok = reg && reg(0, on_dll, nullptr, &cookie) == 0;
    }
    std::string already;
    for (const Hook& h : kHooks) {
        if (h.guarded && loaded(h.module)) already += std::string(already.empty() ? "" : ", ") + h.what + " (" + h.module + ")";
    }
    host_log("overlays: None - injected overlay hooks kept out (window hooks off: %s; hook DLLs kept inert: %s)%s%s",
             ext_ok ? "yes" : "no", notify_ok ? "yes" : "no", already.empty() ? "" : "; already in before this: ", already.c_str());
#else
    (void)on;
#endif
}

std::string host_foreign_hooks() {
    std::string out;
    for (const Hook& h : kHooks) {
        if (inert(h) || !loaded(h.module)) continue;
        if (!out.empty()) out += ", ";
        out += std::string(h.what) + " (" + h.module + ")";
    }
    return out;
}

std::string host_foreign_hooks_present_overlay() {
    std::string out;
    for (const Hook& h : kHooks) {
        if (!h.in_present || inert(h) || !loaded(h.module)) continue;
        if (!out.empty()) out += ", ";
        out += std::string(h.what) + " (" + h.module + ")";
    }
    return out;
}

bool host_foreign_hooks_obs() {
    for (const Hook& h : kHooks) {
        if (h.obs && !inert(h) && loaded(h.module)) return true;
    }
    return false;
}

std::string host_graphics_modules() {
#if defined(_WIN32)
    // D3D12Core.dll comes with d3d12.dll once a D3D12 device is made.
    static const char* const kModules[] = {"dxgi.dll", "d3d11.dll", "d3d12.dll", "D3D12Core.dll", "dcomp.dll"};
    std::string out;
    for (const char* m : kModules) {
        if (!loaded(m)) continue;
        if (!out.empty()) out += " ";
        out += m;
    }
    return out;
#else
    return {};
#endif
}
