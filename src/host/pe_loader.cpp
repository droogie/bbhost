// AMD's FidelityFX Vulkan DLLs in bbhost on Linux (host/pe_loader.h says
// what this is and what it refuses). Experimental: written without a Linux
// machine to run it on; tests/pe_loader_test.cpp loads AMD's loader DLL
// through it on Windows.
#include "host/pe_loader.h"

#if defined(BBHOST_HAVE_PE_LOADER)

#include "log.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#if defined(__linux__)
#include <asm/prctl.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/auxv.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#else
#include <windows.h>
#endif

namespace pe {
namespace {

// ---------------------------------------------------------------- the PE format

constexpr std::uint32_t kPe = 0x00004550;
constexpr std::uint16_t kAmd64 = 0x8664;
constexpr std::uint16_t kPe32Plus = 0x20b;
constexpr std::uint16_t kFileDll = 0x2000, kRelocsStripped = 0x0001;
constexpr std::uint32_t kScnExecute = 0x20000000, kScnRead = 0x40000000, kScnWrite = 0x80000000;
constexpr std::uint32_t kScnUninit = 0x00000080;
enum Dir { kDirExport = 0, kDirImport = 1, kDirResource = 2, kDirReloc = 5, kDirTls = 9 };

#pragma pack(push, 1)
struct FileHeader {
    std::uint16_t machine, sections;
    std::uint32_t time, symtab, symbols;
    std::uint16_t optional_size, characteristics;
};
struct DataDir {
    std::uint32_t rva, size;
};
struct OptionalHeader64 {
    std::uint16_t magic;
    std::uint8_t linker_major, linker_minor;
    std::uint32_t code_size, data_size, bss_size, entry, code_base;
    std::uint64_t image_base;
    std::uint32_t section_alignment, file_alignment;
    std::uint16_t os_major, os_minor, image_major, image_minor, subsys_major, subsys_minor;
    std::uint32_t win32_version, image_size, headers_size, checksum;
    std::uint16_t subsystem, dll_characteristics;
    std::uint64_t stack_reserve, stack_commit, heap_reserve, heap_commit;
    std::uint32_t loader_flags, dir_count;
    DataDir dirs[16];
};
struct SectionHeader {
    char name[8];
    std::uint32_t virtual_size, rva, raw_size, raw_offset, reloc_offset, lines_offset;
    std::uint16_t relocs, lines;
    std::uint32_t characteristics;
};
struct ExportDir {
    std::uint32_t characteristics, time;
    std::uint16_t major, minor;
    std::uint32_t name, base, functions, names, functions_rva, names_rva, ordinals_rva;
};
struct ImportDesc {
    std::uint32_t lookup_rva, time, forwarder, name_rva, iat_rva;
};
struct TlsDir64 {
    std::uint64_t raw_start, raw_end, index_va, callbacks_va;
    std::uint32_t zero_fill, characteristics;
};
#pragma pack(pop)

// ---------------------------------------------------------------- failure

std::atomic<bool> g_failed{false};
std::mutex g_failure_mu;
std::string g_failure;  // under g_failure_mu
thread_local std::jmp_buf* t_guard = nullptr;
thread_local int t_depth = 0;

[[noreturn]] void fatal(const std::string& why) {
    {
        std::lock_guard<std::mutex> lk(g_failure_mu);
        if (g_failure.empty()) g_failure = why;
    }
    g_failed.store(true);
    host_log("pe_loader: %s - FSR 4 is off for this run", why.c_str());
    if (t_guard) std::longjmp(*t_guard, 1);
    // (Every call into the DLLs goes through pe::run; reaching here is a bug in this file.)
    std::abort();
}

// ---------------------------------------------------------------- modules

constexpr int kMaxTls = 8;

struct Export {
    std::string name;
    void* address;
};

}  // namespace

struct Module {
    std::string name;  // lower case
    std::string path;  // as given to the DLLs (GetModuleFileName): Z:\... in Wine's way
    std::uint8_t* base = nullptr;
    std::size_t size = 0;
    std::vector<Export> exports;
    int tls_index = -1;
    const std::uint8_t* tls_template = nullptr;
    std::size_t tls_template_size = 0, tls_zero_fill = 0;
    std::vector<std::uint64_t> tls_callbacks;
    std::uint64_t entry = 0;
};

namespace {

std::recursive_mutex g_mu;  // the module list, loads (a DllMain may load another DLL)
std::vector<std::unique_ptr<Module>> g_modules;
std::string g_root;
std::vector<std::string> g_allowed;
std::vector<Module*> g_tls_modules;  // index = the module's TLS index

std::string lower(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}
// The file name of a path in either convention ("Z:\a\b.dll", "/a/b.dll", "b.dll").
std::string base_name(const std::string& p) {
    const std::size_t at = p.find_last_of("/\\");
    return at == std::string::npos ? p : p.substr(at + 1);
}
std::string windows_path(const std::string& unix_path) {
    std::string w = "Z:" + unix_path;
    std::replace(w.begin(), w.end(), '/', '\\');
    return w;
}

Module* module_at(const void* address) {
    const auto* p = static_cast<const std::uint8_t*>(address);
    for (const auto& m : g_modules)
        if (p >= m->base && p < m->base + m->size) return m.get();
    return nullptr;
}
Module* module_named(const std::string& file) {
    const std::string n = lower(base_name(file));
    for (const auto& m : g_modules)
        if (m->name == n) return m.get();
    return nullptr;
}

// ---------------------------------------------------------------- per-thread environment

// The thread block's fields the DLLs read (gs:0x10, 0x30, 0x58) and the
// ones near them that MSVC code is known to read: self, stack, TLS, PEB.
struct ThreadEnv {
    alignas(16) std::uint8_t teb[0x1000] = {};
    void* tls[kMaxTls] = {};
    ~ThreadEnv() {
        for (void* p : tls) std::free(p);
    }
};
alignas(16) std::uint8_t g_peb[0x1000] = {};
thread_local ThreadEnv* t_env = nullptr;
thread_local std::uint32_t t_last_error = 0;

void put64(std::uint8_t* p, std::size_t at, std::uint64_t v) { std::memcpy(p + at, &v, 8); }

ThreadEnv& thread_env() {
    static thread_local std::unique_ptr<ThreadEnv> owned;
    if (!t_env) {
        owned = std::make_unique<ThreadEnv>();
        t_env = owned.get();
        std::uint8_t* teb = t_env->teb;
        std::uint64_t stack_lo = 0, stack_hi = 0;
#if defined(__linux__)
        pthread_attr_t attr;
        if (pthread_getattr_np(pthread_self(), &attr) == 0) {
            void* lo = nullptr;
            std::size_t size = 0;
            if (pthread_attr_getstack(&attr, &lo, &size) == 0) {
                stack_lo = reinterpret_cast<std::uint64_t>(lo);
                stack_hi = stack_lo + size;
            }
            pthread_attr_destroy(&attr);
        }
        put64(teb, 0x40, static_cast<std::uint64_t>(getpid()));
        put64(teb, 0x48, static_cast<std::uint64_t>(syscall(SYS_gettid)));
#endif
        put64(teb, 0x00, ~0ull);  // ExceptionList: none
        put64(teb, 0x08, stack_hi);
        put64(teb, 0x10, stack_lo);  // __chkstk probes down to here at most
        put64(teb, 0x30, reinterpret_cast<std::uint64_t>(teb));
        put64(teb, 0x58, reinterpret_cast<std::uint64_t>(t_env->tls));
        put64(teb, 0x60, reinterpret_cast<std::uint64_t>(g_peb));
    }
    // Each TLS module's block for this thread: its template, then zeros.
    for (std::size_t i = 0; i < g_tls_modules.size(); ++i) {
        if (t_env->tls[i]) continue;
        const Module* m = g_tls_modules[i];
        const std::size_t n = m->tls_template_size + m->tls_zero_fill;
        auto* block = static_cast<std::uint8_t*>(std::calloc(1, n + 64));
        if (!block) fatal("no memory for a thread's TLS block");
        std::memcpy(block, m->tls_template, m->tls_template_size);
        t_env->tls[i] = block;
    }
    return *t_env;
}

#if defined(__linux__)
bool fsgsbase() {
    static const bool has = (getauxval(AT_HWCAP2) & 2) != 0;  // HWCAP2_FSGSBASE
    return has;
}
std::uint64_t get_gs() {
    std::uint64_t v = 0;
    if (fsgsbase())
        asm volatile("rdgsbase %0" : "=r"(v));
    else
        syscall(SYS_arch_prctl, ARCH_GET_GS, &v);
    return v;
}
void set_gs(std::uint64_t v) {
    if (fsgsbase())
        asm volatile("wrgsbase %0" : : "r"(v) : "memory");
    else
        syscall(SYS_arch_prctl, ARCH_SET_GS, v);
}
#endif

// Entering the DLLs' code on this thread (outermost: the thread block into GS,
// the caller's GS kept for the way out).
struct Enter {
    std::uint64_t saved = 0;
    bool outer;
    Enter() : outer(t_depth++ == 0) {
        ThreadEnv& env = thread_env();
#if defined(__linux__)
        if (outer) {
            saved = get_gs();
            set_gs(reinterpret_cast<std::uint64_t>(env.teb));
        }
#else
        (void)env;
#endif
    }
    ~Enter() {
        --t_depth;
#if defined(__linux__)
        if (outer) set_gs(saved);
#endif
    }
};

// ---------------------------------------------------------------- UTF-16 (Windows' wchar_t)

using wchar = char16_t;

std::string utf8_of(const wchar* s, std::size_t n = std::string::npos) {
    std::string out;
    if (!s) return out;
    for (std::size_t i = 0; i < n && s[i]; ++i) {
        std::uint32_t c = s[i];
        if (c >= 0xd800 && c < 0xdc00 && i + 1 < n && s[i + 1] >= 0xdc00 && s[i + 1] < 0xe000) {
            c = 0x10000 + ((c - 0xd800) << 10) + (s[i + 1] - 0xdc00);
            ++i;
        } else if (c >= 0xd800 && c < 0xe000) {
            c = 0xfffd;
        }
        if (c < 0x80) {
            out += static_cast<char>(c);
        } else if (c < 0x800) {
            out += static_cast<char>(0xc0 | (c >> 6));
            out += static_cast<char>(0x80 | (c & 0x3f));
        } else if (c < 0x10000) {
            out += static_cast<char>(0xe0 | (c >> 12));
            out += static_cast<char>(0x80 | ((c >> 6) & 0x3f));
            out += static_cast<char>(0x80 | (c & 0x3f));
        } else {
            out += static_cast<char>(0xf0 | (c >> 18));
            out += static_cast<char>(0x80 | ((c >> 12) & 0x3f));
            out += static_cast<char>(0x80 | ((c >> 6) & 0x3f));
            out += static_cast<char>(0x80 | (c & 0x3f));
        }
    }
    return out;
}

std::u16string utf16_of(const char* s, std::size_t n = std::string::npos) {
    std::u16string out;
    if (!s) return out;
    const auto* p = reinterpret_cast<const unsigned char*>(s);
    std::size_t i = 0;
    auto more = [&](std::size_t k) { return i + k < n && p[i + k] && (p[i + k] & 0xc0) == 0x80; };
    while (i < n && p[i]) {
        std::uint32_t c = p[i];
        std::size_t len = 1;
        if (c >= 0xf0 && c < 0xf5 && more(1) && more(2) && more(3)) {
            c = ((c & 7) << 18) | ((p[i + 1] & 0x3f) << 12) | ((p[i + 2] & 0x3f) << 6) | (p[i + 3] & 0x3f);
            len = 4;
        } else if (c >= 0xe0 && c < 0xf0 && more(1) && more(2)) {
            c = ((c & 0xf) << 12) | ((p[i + 1] & 0x3f) << 6) | (p[i + 2] & 0x3f);
            len = 3;
        } else if (c >= 0xc2 && c < 0xe0 && more(1)) {
            c = ((c & 0x1f) << 6) | (p[i + 1] & 0x3f);
            len = 2;
        } else if (c >= 0x80) {
            c = 0xfffd;
        }
        if (c >= 0x10000) {
            c -= 0x10000;
            out += static_cast<char16_t>(0xd800 + (c >> 10));
            out += static_cast<char16_t>(0xdc00 + (c & 0x3ff));
        } else {
            out += static_cast<char16_t>(c);
        }
        i += len;
    }
    return out;
}

std::size_t wlen(const wchar* s) {
    std::size_t n = 0;
    while (s && s[n]) ++n;
    return n;
}

// ---------------------------------------------------------------- Windows' printf

// The Microsoft x64 ABI's va_list is a pointer to 8-byte slots (doubles as
// doubles, everything else as an integer or a pointer). The format is
// Microsoft's: l is 32 bits, I64/I32/I, %s wide in the wide functions, %S the
// other width. %n is ignored.
std::string ms_format(const std::string& fmt, bool wide_default, const std::uint64_t* slot) {
    std::string out;
    char spec[64];
    char buf[512];
    for (std::size_t i = 0; i < fmt.size(); ++i) {
        if (fmt[i] != '%') {
            out += fmt[i];
            continue;
        }
        std::size_t j = i + 1;
        if (j < fmt.size() && fmt[j] == '%') {
            out += '%';
            i = j;
            continue;
        }
        std::string flags, width, prec;
        while (j < fmt.size() && std::strchr("-+ #0", fmt[j])) flags += fmt[j++];
        if (j < fmt.size() && fmt[j] == '*') {
            width = std::to_string(static_cast<int>(*slot++));
            ++j;
        } else {
            while (j < fmt.size() && std::isdigit(static_cast<unsigned char>(fmt[j]))) width += fmt[j++];
        }
        bool has_prec = false;
        if (j < fmt.size() && fmt[j] == '.') {
            has_prec = true;
            ++j;
            if (j < fmt.size() && fmt[j] == '*') {
                prec = std::to_string(static_cast<int>(*slot++));
                ++j;
            } else {
                while (j < fmt.size() && std::isdigit(static_cast<unsigned char>(fmt[j]))) prec += fmt[j++];
            }
        }
        int bits = 32;
        int text = 0;  // 0 the default, 1 narrow, 2 wide
        if (fmt.compare(j, 3, "I64") == 0) {
            bits = 64;
            j += 3;
        } else if (fmt.compare(j, 3, "I32") == 0) {
            j += 3;
        } else if (fmt.compare(j, 2, "ll") == 0) {
            bits = 64;
            j += 2;
        } else if (fmt.compare(j, 2, "hh") == 0) {
            bits = 8;
            j += 2;
        } else if (j < fmt.size() && std::strchr("IzjtlhwL", fmt[j])) {
            const char m = fmt[j++];
            if (m == 'I' || m == 'z' || m == 'j' || m == 't') bits = 64;
            if (m == 'h') bits = 16, text = 1;
            if (m == 'l' || m == 'w') text = 2;  // (l on an integer: 32 bits, as Windows' long)
        }
        if (j >= fmt.size()) break;
        const char conv = fmt[j];
        i = j;
        const std::string head = "%" + flags + width + (has_prec ? "." + prec : "");
        switch (conv) {
        case 'd':
        case 'i': {
            const std::uint64_t v = *slot++;
            const long long s = bits == 64 ? static_cast<long long>(v)
                              : bits == 16 ? static_cast<short>(v)
                              : bits == 8  ? static_cast<signed char>(v)
                                           : static_cast<int>(v);
            std::snprintf(spec, sizeof(spec), "%slld", head.c_str());
            std::snprintf(buf, sizeof(buf), spec, s);
            out += buf;
            break;
        }
        case 'u':
        case 'o':
        case 'x':
        case 'X': {
            std::uint64_t v = *slot++;
            if (bits == 32) v &= 0xffffffffull;
            if (bits == 16) v &= 0xffffull;
            if (bits == 8) v &= 0xffull;
            std::snprintf(spec, sizeof(spec), "%sll%c", head.c_str(), conv);
            std::snprintf(buf, sizeof(buf), spec, static_cast<unsigned long long>(v));
            out += buf;
            break;
        }
        case 'f':
        case 'F':
        case 'e':
        case 'E':
        case 'g':
        case 'G':
        case 'a':
        case 'A': {
            double d;
            std::memcpy(&d, slot++, 8);
            std::snprintf(spec, sizeof(spec), "%s%c", head.c_str(), conv);
            std::snprintf(buf, sizeof(buf), spec, d);
            out += buf;
            break;
        }
        case 'p': {
            std::snprintf(buf, sizeof(buf), "%016llX", static_cast<unsigned long long>(*slot++));
            out += buf;
            break;
        }
        case 'c':
        case 'C':
        case 's':
        case 'S': {
            const bool upper = conv == 'C' || conv == 'S';
            const bool wide = text == 2 || (text == 0 && (wide_default != upper));
            std::string s;
            if (conv == 'c' || conv == 'C') {
                const std::uint64_t v = *slot++;
                if (wide) {
                    const wchar w[2] = {static_cast<wchar>(v), 0};
                    s = utf8_of(w);
                } else {
                    s = std::string(1, static_cast<char>(v));
                }
            } else {
                const void* p = reinterpret_cast<const void*>(*slot++);
                if (!p) {
                    s = "(null)";
                } else if (wide) {
                    s = utf8_of(static_cast<const wchar*>(p));
                } else {
                    s = static_cast<const char*>(p);
                }
            }
            std::snprintf(spec, sizeof(spec), "%ss", head.c_str());
            std::snprintf(buf, sizeof(buf), spec, s.c_str());
            out += buf;
            break;
        }
        case 'n':
            ++slot;  // (not written: Windows' CRT refuses %n too)
            break;
        default:
            out += head;
            out += conv;
            break;
        }
    }
    return out;
}

// ---------------------------------------------------------------- KERNEL32

constexpr std::uint32_t kErrorTimeout = 1460, kErrorModNotFound = 126, kErrorProcNotFound = 127, kErrorBadArgs = 87;

// Pseudo handles for the libraries this file stands in for.
alignas(16) std::uint8_t g_pseudo[8][16];
enum Pseudo { kKernel32, kVulkan, kGdi32, kVersion, kCrt, kMsvcp, kVcruntime, kExe };
void* pseudo(Pseudo p) { return g_pseudo[p]; }
int pseudo_of(const void* h) {
    for (int i = 0; i < 8; ++i)
        if (h == g_pseudo[i]) return i;
    return -1;
}
int pseudo_named(const std::string& file) {
    const std::string n = lower(base_name(file));
    if (n == "kernel32.dll" || n == "kernel32" || n == "kernelbase.dll") return kKernel32;
    if (n == "vulkan-1.dll" || n == "vulkan-1") return kVulkan;
    if (n == "gdi32.dll" || n == "gdi32") return kGdi32;
    if (n == "version.dll") return kVersion;
    if (n.rfind("api-ms-win-crt-", 0) == 0 || n == "ucrtbase.dll") return kCrt;
    if (n == "msvcp140.dll") return kMsvcp;
    if (n == "vcruntime140.dll" || n == "vcruntime140_1.dll") return kVcruntime;
    return -1;
}

void* lookup(int group, const char* name);  // the tables, at the end

PE_ABI std::uint32_t k_GetLastError() { return t_last_error; }
PE_ABI void k_SetLastError(std::uint32_t e) { t_last_error = e; }
PE_ABI void* k_GetCurrentProcess() { return reinterpret_cast<void*>(~0ull); }
PE_ABI std::uint32_t k_GetCurrentProcessId() {
#if defined(__linux__)
    return static_cast<std::uint32_t>(getpid());
#else
    return GetCurrentProcessId();
#endif
}
PE_ABI std::uint32_t k_GetCurrentThreadId() {
#if defined(__linux__)
    return static_cast<std::uint32_t>(syscall(SYS_gettid));
#else
    return GetCurrentThreadId();
#endif
}
PE_ABI void k_GetSystemTimeAsFileTime(std::uint64_t* ft) {
    // 100 ns units since 1601-01-01.
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    if (ft) *ft = static_cast<std::uint64_t>(ns / 100) + 116444736000000000ull;
}
std::uint64_t mono_ns() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}
PE_ABI std::uint64_t k_GetTickCount64() { return mono_ns() / 1000000ull; }
PE_ABI std::int32_t k_QueryPerformanceCounter(std::int64_t* c) {
    if (c) *c = static_cast<std::int64_t>(mono_ns());
    return 1;
}
PE_ABI std::int32_t k_QueryPerformanceFrequency(std::int64_t* f) {
    if (f) *f = 1000000000ll;
    return 1;
}
PE_ABI void k_InitializeSListHead(void* head) {
    if (head) std::memset(head, 0, 16);
}
PE_ABI std::int32_t k_IsDebuggerPresent() { return 0; }
PE_ABI std::int32_t k_IsProcessorFeaturePresent(std::uint32_t f) {
    // What the CPU has, never more (a yes it does not have would run instructions it lacks).
    switch (f) {
    case 6: return __builtin_cpu_supports("sse");
    case 7: return 0;  // 3DNow!
    case 8: return 1;  // RDTSC
    case 10: return __builtin_cpu_supports("sse2");
    case 13: return __builtin_cpu_supports("sse3");
    case 14: return 1;  // CMPXCHG16B (any x86-64 a Vulkan 1.1 driver runs on)
    case 36: return __builtin_cpu_supports("ssse3");
    case 37: return __builtin_cpu_supports("sse4.1");
    case 38: return __builtin_cpu_supports("sse4.2");
    case 39: return __builtin_cpu_supports("avx");
    case 40: return __builtin_cpu_supports("avx2");
    case 41: return __builtin_cpu_supports("avx512f");
    default: return 0;  // (23, __fastfail: not here - the CRT falls back to its handlers, which end in fatal())
    }
}
PE_ABI void k_OutputDebugStringA(const char* s) {
    static std::atomic<int> said{0};
    if (s && said.fetch_add(1) < 50) host_log("pe_loader: AMD: %s", s);
}
PE_ABI void k_OutputDebugStringW(const wchar* s) {
    static std::atomic<int> said{0};
    if (s && said.fetch_add(1) < 50) host_log("pe_loader: AMD: %s", utf8_of(s).c_str());
}
PE_ABI void k_DebugBreak() { fatal("AMD's code reached DebugBreak"); }
PE_ABI std::int32_t k_TerminateProcess(void*, std::uint32_t code) {
    fatal("AMD's code asked to end the process (code " + std::to_string(code) + ")");
}
PE_ABI std::int32_t k_UnhandledExceptionFilter(void*) { fatal("AMD's code reached its unhandled-exception filter"); }
PE_ABI void* k_SetUnhandledExceptionFilter(void*) { return nullptr; }
PE_ABI void k_RtlCaptureContext(void* ctx) {
    if (ctx) std::memset(ctx, 0, 0x4d0);  // (CONTEXT: only the failure reports read it, and they end in fatal())
}
PE_ABI void* k_RtlLookupFunctionEntry(std::uint64_t, std::uint64_t* base, void*) {
    if (base) *base = 0;
    return nullptr;
}
PE_ABI void* k_RtlVirtualUnwind(std::uint32_t, std::uint64_t, std::uint64_t, void*, void*, void** data, std::uint64_t* frame, void*) {
    if (data) *data = nullptr;
    if (frame) *frame = 0;
    return nullptr;
}
PE_ABI std::int32_t k_DisableThreadLibraryCalls(void*) { return 1; }
PE_ABI std::int32_t k_AreFileApisANSI() { return 1; }
PE_ABI std::int32_t k_GetLocaleInfoEx(const wchar*, std::uint32_t, wchar*, std::int32_t) {
    t_last_error = kErrorBadArgs;
    return 0;
}
PE_ABI std::uint32_t k_FormatMessageA(std::uint32_t, const void*, std::uint32_t, std::uint32_t, char*, std::uint32_t, void*) {
    t_last_error = kErrorBadArgs;
    return 0;  // (nothing allocated, so a LocalFree after it frees nothing)
}
PE_ABI void* k_LocalFree(void*) { return nullptr; }

// Code pages: UTF-8 for CP_ACP (0), CP_THREAD_ACP (3) and CP_UTF8 (65001); a byte a character for the others.
PE_ABI std::int32_t k_MultiByteToWideChar(std::uint32_t cp, std::uint32_t, const char* src, std::int32_t n, wchar* dst, std::int32_t cap) {
    if (!src || n == 0 || cap < 0) {
        t_last_error = kErrorBadArgs;
        return 0;
    }
    const std::size_t len = n < 0 ? std::strlen(src) + 1 : static_cast<std::size_t>(n);
    std::u16string w;
    if (cp == 0 || cp == 3 || cp == 65001) {
        // (utf16_of stops at a NUL: the pieces between them, NULs kept)
        std::size_t at = 0;
        while (at < len) {
            const std::size_t end = std::find(src + at, src + len, '\0') - src;
            w += utf16_of(src + at, end - at);
            if (end < len) w += u'\0';
            at = end + 1;
        }
    } else {
        for (std::size_t i = 0; i < len; ++i) w += static_cast<char16_t>(static_cast<unsigned char>(src[i]));
    }
    if (cap == 0) return static_cast<std::int32_t>(w.size());
    if (w.size() > static_cast<std::size_t>(cap)) {
        t_last_error = 122;  // ERROR_INSUFFICIENT_BUFFER
        return 0;
    }
    std::memcpy(dst, w.data(), w.size() * 2);
    return static_cast<std::int32_t>(w.size());
}
PE_ABI std::int32_t k_WideCharToMultiByte(std::uint32_t cp, std::uint32_t, const wchar* src, std::int32_t n, char* dst, std::int32_t cap,
                                          const char*, std::int32_t* used_default) {
    if (!src || n == 0 || cap < 0) {
        t_last_error = kErrorBadArgs;
        return 0;
    }
    if (used_default) *used_default = 0;
    const std::size_t len = n < 0 ? wlen(src) + 1 : static_cast<std::size_t>(n);
    std::string s;
    std::size_t at = 0;
    while (at < len) {
        std::size_t end = at;
        while (end < len && src[end]) ++end;
        if (cp == 0 || cp == 3 || cp == 65001) {
            s += utf8_of(src + at, end - at);
        } else {
            for (std::size_t i = at; i < end; ++i) s += src[i] < 256 ? static_cast<char>(src[i]) : '?';
        }
        if (end < len) s += '\0';
        at = end + 1;
    }
    if (cap == 0) return static_cast<std::int32_t>(s.size());
    if (s.size() > static_cast<std::size_t>(cap)) {
        t_last_error = 122;
        return 0;
    }
    std::memcpy(dst, s.data(), s.size());
    return static_cast<std::int32_t>(s.size());
}

// SRW locks and condition variables: the 8 bytes Windows gives each hold a
// pointer to a mutex or condition variable of ours, made on first use (an
// SRWLOCK_INIT and a CONDITION_VARIABLE_INIT are zero). Never freed: AMD's
// are static objects.
template <class T>
T* lazy(void* slot) {
    auto* p = static_cast<std::atomic<T*>*>(slot);
    T* now = p->load(std::memory_order_acquire);
    if (now) return now;
    T* made = new T();
    if (p->compare_exchange_strong(now, made, std::memory_order_acq_rel)) return made;
    delete made;
    return now;
}
static_assert(sizeof(std::atomic<std::mutex*>) == 8, "a Windows SRWLOCK holds a pointer");
PE_ABI void k_AcquireSRWLockExclusive(void* l) { lazy<std::mutex>(l)->lock(); }
PE_ABI void k_ReleaseSRWLockExclusive(void* l) { lazy<std::mutex>(l)->unlock(); }
PE_ABI std::int32_t k_SleepConditionVariableSRW(void* cv, void* l, std::uint32_t ms, std::uint32_t flags) {
    if (flags & 1) fatal("AMD's code waited on a condition variable with a shared SRW lock, which this loader does not have");
    std::unique_lock<std::mutex> lk(*lazy<std::mutex>(l), std::adopt_lock);
    std::condition_variable* c = lazy<std::condition_variable>(cv);
    bool woke = true;
    if (ms == 0xffffffffu)
        c->wait(lk);
    else
        woke = c->wait_for(lk, std::chrono::milliseconds(ms)) == std::cv_status::no_timeout;
    lk.release();  // (still held, as Windows returns it)
    if (!woke) {
        t_last_error = kErrorTimeout;
        return 0;
    }
    return 1;
}
PE_ABI void k_WakeAllConditionVariable(void* cv) { lazy<std::condition_variable>(cv)->notify_all(); }
PE_ABI void k_WakeConditionVariable(void* cv) { lazy<std::condition_variable>(cv)->notify_one(); }

// Libraries: the allowed DLLs from the root folder; the ones this file stands in for as pseudo handles.
void* load_for_dll(const std::string& asked) {
    const int p = pseudo_named(asked);
    if (p >= 0) return pseudo(static_cast<Pseudo>(p));
    std::string error;
    Module* m = load(base_name(asked).c_str(), &error);
    if (!m) {
        host_log("pe_loader: a DLL asked for %s: not loaded (%s)", asked.c_str(), error.c_str());
        t_last_error = kErrorModNotFound;
        return nullptr;
    }
    return m->base;
}
PE_ABI void* k_LoadLibraryA(const char* name) { return name ? load_for_dll(name) : nullptr; }
PE_ABI void* k_LoadLibraryExA(const char* name, void*, std::uint32_t) { return name ? load_for_dll(name) : nullptr; }
PE_ABI void* k_LoadLibraryW(const wchar* name) { return name ? load_for_dll(utf8_of(name)) : nullptr; }
PE_ABI void* k_LoadLibraryExW(const wchar* name, void*, std::uint32_t) { return name ? load_for_dll(utf8_of(name)) : nullptr; }
PE_ABI std::int32_t k_FreeLibrary(void*) { return 1; }  // (loaded for good)
PE_ABI void* k_GetProcAddress(void* h, const char* name) {
    if (!h || !name || reinterpret_cast<std::uintptr_t>(name) < 0x10000) {  // (by ordinal: none of ours)
        t_last_error = kErrorProcNotFound;
        return nullptr;
    }
    const int p = pseudo_of(h);
    void* f = nullptr;
    if (p >= 0) {
        f = lookup(p, name);
    } else {
        std::lock_guard<std::recursive_mutex> lk(g_mu);
        for (const auto& m : g_modules)
            if (m->base == h) f = symbol(m.get(), name);
    }
    if (!f) t_last_error = kErrorProcNotFound;
    return f;
}
void* module_handle(const std::string& name) {
    const int p = pseudo_named(name);
    if (p >= 0) return pseudo(static_cast<Pseudo>(p));
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    Module* m = module_named(name);
    return m ? m->base : nullptr;  // (amdihk64.dll, AMD's driver hook: not here)
}
PE_ABI void* k_GetModuleHandleA(const char* name) {
    if (!name) return pseudo(kExe);
    void* h = module_handle(name);
    if (!h) t_last_error = kErrorModNotFound;
    return h;
}
PE_ABI void* k_GetModuleHandleW(const wchar* name) {
    if (!name) return pseudo(kExe);
    void* h = module_handle(utf8_of(name));
    if (!h) t_last_error = kErrorModNotFound;
    return h;
}
PE_ABI std::int32_t k_GetModuleHandleExW(std::uint32_t flags, const wchar* name, void** out) {
    if (!out) return 0;
    *out = nullptr;
    if (flags & 4) {  // GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
        std::lock_guard<std::recursive_mutex> lk(g_mu);
        Module* m = module_at(name);
        *out = m ? m->base : nullptr;
    } else {
        *out = name ? module_handle(utf8_of(name)) : pseudo(kExe);
    }
    if (!*out) t_last_error = kErrorModNotFound;
    return *out ? 1 : 0;
}
std::string module_file(void* h) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    for (const auto& m : g_modules)
        if (m->base == h) return m->path;
    return windows_path(g_root + "/bbhost");  // (the executable, or a library of ours)
}
PE_ABI std::uint32_t k_GetModuleFileNameA(void* h, char* out, std::uint32_t cap) {
    if (!out || !cap) return 0;
    const std::string p = module_file(h);
    const std::size_t n = std::min<std::size_t>(p.size(), cap - 1);
    std::memcpy(out, p.data(), n);
    out[n] = 0;
    if (n < p.size()) t_last_error = 122;
    return static_cast<std::uint32_t>(n < p.size() ? cap : n);
}
PE_ABI std::uint32_t k_GetModuleFileNameW(void* h, wchar* out, std::uint32_t cap) {
    if (!out || !cap) return 0;
    const std::u16string p = utf16_of(module_file(h).c_str());
    const std::size_t n = std::min<std::size_t>(p.size(), cap - 1);
    std::memcpy(out, p.data(), n * 2);
    out[n] = 0;
    if (n < p.size()) t_last_error = 122;
    return static_cast<std::uint32_t>(n < p.size() ? cap : n);
}

// ---------------------------------------------------------------- VERSION (the DLLs' own version resource)

// The RT_VERSION resource of a loaded module (its first name, first language), found at load (read_version).
std::map<const Module*, std::pair<std::uint32_t, std::uint32_t>> g_versions;  // module -> (rva, size)
bool version_block(const Module* m, const std::uint8_t** data, std::uint32_t* size) {
    auto it = g_versions.find(m);
    if (it == g_versions.end() || !it->second.second) return false;
    *data = m->base + it->second.first;
    *size = it->second.second;
    return true;
}

const Module* module_for_file(const std::string& path) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    return module_named(path);
}
PE_ABI std::uint32_t v_GetFileVersionInfoSizeA(const char* path, std::uint32_t* handle) {
    if (handle) *handle = 0;
    const std::uint8_t* d = nullptr;
    std::uint32_t n = 0;
    const Module* m = path ? module_for_file(path) : nullptr;
    if (!m || !version_block(m, &d, &n)) {
        t_last_error = 1813;  // ERROR_RESOURCE_TYPE_NOT_FOUND
        return 0;
    }
    return n;
}
PE_ABI std::int32_t v_GetFileVersionInfoA(const char* path, std::uint32_t, std::uint32_t cap, void* out) {
    const std::uint8_t* d = nullptr;
    std::uint32_t n = 0;
    const Module* m = path ? module_for_file(path) : nullptr;
    if (!m || !out || !version_block(m, &d, &n)) return 0;
    std::memcpy(out, d, std::min(n, cap));
    return 1;
}
// Only the root block ("\"): VS_FIXEDFILEINFO, after VS_VERSIONINFO's header and its key.
PE_ABI std::int32_t v_VerQueryValueA(const void* block, const char* sub, void** out, std::uint32_t* len) {
    if (!block || !sub || !out || std::strcmp(sub, "\\") != 0) return 0;
    const auto* b = static_cast<const std::uint8_t*>(block);
    std::uint16_t total = 0, value_len = 0;
    std::memcpy(&total, b, 2);
    std::memcpy(&value_len, b + 2, 2);
    constexpr std::size_t kAt = 40;  // 6 + "VS_VERSION_INFO\0" in UTF-16 (32), to 4
    std::uint32_t sig = 0;
    if (value_len < 52 || total < kAt + 52) return 0;
    std::memcpy(&sig, b + kAt, 4);
    if (sig != 0xfeef04bdu) return 0;
    *out = const_cast<std::uint8_t*>(b + kAt);
    if (len) *len = 52;
    return 1;
}

// ---------------------------------------------------------------- GDI32: the adapter queries

// The upscaler matches its Vulkan device to a Windows adapter by LUID and asks
// the driver about it. One adapter, LUID 1 (the Vulkan device's ID properties
// say the same, vk_GetPhysicalDeviceProperties2); its private data with the
// GPU family and revision where #236 found the upscaler reads them, from the
// amdgpu kernel driver's AMDGPU_INFO_DEV_INFO (a read-only query).
constexpr std::uint8_t kLuid[8] = {1, 0, 0, 0, 0, 0, 0, 0};
// The Vulkan device's own render node (VK_EXT_physical_device_drm, set_vulkan): a computer with two AMD GPUs, a laptop's
// processor and its card, has two, and the family of the other one picks a network made for other hardware. -1: not known.
std::atomic<int> g_render_minor{-1};
struct KmtAdapterInfo {
    std::uint32_t handle;
    std::uint8_t luid[8];
    std::uint32_t sources;
    std::int32_t move_regions;
};
struct KmtEnumAdapters {
    std::uint32_t count;
    KmtAdapterInfo adapters[16];
};
struct KmtEnumAdapters2 {
    std::uint32_t count;
    KmtAdapterInfo* adapters;
};
struct KmtQueryAdapterInfo {
    std::uint32_t adapter, type;
    void* data;
    std::uint32_t size;
};
constexpr std::uint32_t kStatusOk = 0, kStatusBadArg = 0xc000000du;
void fill_adapter(KmtAdapterInfo& a) {
    a.handle = 1;
    std::memcpy(a.luid, kLuid, 8);
    a.sources = 1;
    a.move_regions = 0;
}
PE_ABI std::uint32_t g_D3DKMTEnumAdapters(KmtEnumAdapters* e) {
    if (!e) return kStatusBadArg;
    e->count = 1;
    fill_adapter(e->adapters[0]);
    return kStatusOk;
}
PE_ABI std::uint32_t g_D3DKMTEnumAdapters2(KmtEnumAdapters2* e) {
    if (!e) return kStatusBadArg;
    if (e->adapters) fill_adapter(e->adapters[0]);
    e->count = 1;
    return kStatusOk;
}
PE_ABI std::uint32_t g_D3DKMTCloseAdapter(void*) { return kStatusOk; }
PE_ABI std::uint32_t g_D3DKMTQueryAdapterInfo(const KmtQueryAdapterInfo* q) {
    if (!q || !q->data) return kStatusBadArg;
    std::uint32_t family = 0, external_rev = 0;
#if defined(__linux__)
    struct DevInfo {
        std::uint32_t device_id, chip_rev, external_rev, pci_rev, family, se, sa, freq;
        std::uint64_t engine_clock, memory_clock;
        std::uint32_t cu;
    };
    struct InfoReq {
        std::uint64_t out;
        std::uint32_t size, query;
        std::uint8_t pad[16];
    };
    const int own = g_render_minor.load(std::memory_order_relaxed);
    for (int minor = own >= 0 ? own : 128; minor <= (own >= 0 ? own : 135); ++minor) {
        const int fd = open(("/dev/dri/renderD" + std::to_string(minor)).c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) continue;
        DevInfo info{};
        InfoReq req{};
        req.out = reinterpret_cast<std::uint64_t>(&info);
        req.size = sizeof(info);
        req.query = 0x16;                                  // AMDGPU_INFO_DEV_INFO
        const bool ok = ioctl(fd, 0x40206445, &req) == 0;  // DRM_IOCTL_AMDGPU_INFO
        close(fd);
        if (ok && info.family) {
            family = info.family;
            external_rev = info.external_rev;
            break;
        }
    }
#endif
    std::memset(q->data, 0, q->size);
    if (q->size >= 0x38) {
        std::memcpy(static_cast<std::uint8_t*>(q->data) + 0x30, &family, 4);
        std::memcpy(static_cast<std::uint8_t*>(q->data) + 0x34, &external_rev, 4);
    }
    static std::atomic<bool> said{false};
    if (!said.exchange(true))
        host_log("pe_loader: the upscaler asked for the adapter's driver data (type %u, %u bytes): family 0x%x, revision 0x%x", q->type, q->size,
                 family, external_rev);
    return kStatusOk;
}

// ---------------------------------------------------------------- the C runtime (UCRT, VCRUNTIME140, MSVCP140)

using Pfv = PE_ABI void (*)();
using Pfi = PE_ABI int (*)();
PE_ABI void c_initterm(Pfv* a, Pfv* b) {
    for (; a < b; ++a)
        if (*a) (*a)();
}
PE_ABI int c_initterm_e(Pfi* a, Pfi* b) {
    for (; a < b; ++a)
        if (*a)
            if (const int r = (*a)()) return r;
    return 0;
}
std::mutex g_onexit_mu;
std::map<void*, std::vector<Pfv>> g_onexit;  // (run never: the DLLs stay loaded until the process ends)
PE_ABI int c_initialize_onexit_table(void* t) {
    if (t) std::memset(t, 0, 24);
    return 0;
}
PE_ABI int c_register_onexit_function(void* t, Pfv f) {
    std::lock_guard<std::mutex> lk(g_onexit_mu);
    g_onexit[t].push_back(f);
    return 0;
}
PE_ABI int c_crt_atexit(Pfv f) { return c_register_onexit_function(nullptr, f); }
PE_ABI int c_execute_onexit_table(void*) { return 0; }
PE_ABI void c_cexit() {}
PE_ABI int c_configure_narrow_argv(int) { return 0; }
PE_ABI int c_initialize_narrow_environment() { return 0; }
PE_ABI int c_seh_filter_dll(std::uint32_t, void*) { return 0; }  // EXCEPTION_CONTINUE_SEARCH
PE_ABI void c_invoke_watson(const wchar*, const wchar*, const wchar*, std::uint32_t, std::uintptr_t) {
    fatal("AMD's code reached the CRT's invalid-parameter handler");
}
PE_ABI int c_callnewh(std::size_t) { return 0; }
PE_ABI std::uint32_t c_lc_codepage() { return 0; }  // (the C locale)
PE_ABI void* c_malloc(std::size_t n) { return std::malloc(n ? n : 1); }
PE_ABI void* c_calloc(std::size_t n, std::size_t s) { return std::calloc(n ? n : 1, s ? s : 1); }
PE_ABI void c_free(void* p) { std::free(p); }
PE_ABI void* c_memcpy(void* d, const void* s, std::size_t n) { return std::memcpy(d, s, n); }
PE_ABI void* c_memmove(void* d, const void* s, std::size_t n) { return std::memmove(d, s, n); }
PE_ABI void* c_memset(void* d, int v, std::size_t n) { return std::memset(d, v, n); }
PE_ABI int c_memcmp(const void* a, const void* b, std::size_t n) { return std::memcmp(a, b, n); }
PE_ABI std::size_t c_strlen(const char* s) { return std::strlen(s); }
PE_ABI int c_strcmp(const char* a, const char* b) { return std::strcmp(a, b); }
constexpr int kEinval = 22, kErange = 34;
PE_ABI int c_strncpy_s(char* d, std::size_t cap, const char* s, std::size_t count) {
    if (!d || !cap) return kEinval;
    if (!s) {
        d[0] = 0;
        return kEinval;
    }
    const bool truncate = count == static_cast<std::size_t>(-1);
    std::size_t n = 0;
    while (n < count && s[n]) ++n;
    if (n >= cap) {
        if (!truncate) {
            d[0] = 0;
            return kErange;
        }
        n = cap - 1;
        std::memcpy(d, s, n);
        d[n] = 0;
        return 80;  // STRUNCATE
    }
    std::memcpy(d, s, n);
    d[n] = 0;
    return 0;
}
PE_ABI int c_wcscpy_s(wchar* d, std::size_t cap, const wchar* s) {
    if (!d || !cap) return kEinval;
    if (!s) {
        d[0] = 0;
        return kEinval;
    }
    const std::size_t n = wlen(s);
    if (n >= cap) {
        d[0] = 0;
        return kErange;
    }
    std::memcpy(d, s, (n + 1) * 2);
    return 0;
}
// No environment for the DLLs: their overrides (AMD's debug switches) stay at their defaults.
PE_ABI int c_getenv_s(std::size_t* needed, char* out, std::size_t cap, const char*) {
    if (needed) *needed = 0;
    if (out && cap) out[0] = 0;
    return 0;
}
PE_ABI int c_stdio_vsprintf(std::uint64_t options, char* out, std::size_t cap, const char* fmt, void*, const std::uint64_t* args) {
    if (!fmt) return -1;
    const std::string s = ms_format(fmt, false, args);
    if (out && cap) {
        const std::size_t n = std::min(s.size(), cap - 1);
        std::memcpy(out, s.data(), n);
        out[n] = 0;
        // _CRT_INTERNAL_PRINTF_STANDARD_SNPRINTF_BEHAVIOR (2): C99's length; else -1 when cut.
        if (s.size() >= cap && !(options & 2)) return -1;
    }
    return static_cast<int>(s.size());
}
PE_ABI int c_stdio_vswprintf_s(std::uint64_t, wchar* out, std::size_t cap, const wchar* fmt, void*, const std::uint64_t* args) {
    if (!out || !cap || !fmt) return -1;
    const std::u16string w = utf16_of(ms_format(utf8_of(fmt), true, args).c_str());
    if (w.size() >= cap) {
        out[0] = 0;
        return -1;
    }
    std::memcpy(out, w.data(), (w.size() + 1) * 2);
    return static_cast<int>(w.size());
}
// Microsoft's classification values (math.h): not glibc's. Windows' long double is a double.
int ms_class(double x) {
    switch (std::fpclassify(x)) {
    case FP_INFINITE: return 1;
    case FP_NAN: return 2;
    case FP_NORMAL: return -1;
    case FP_SUBNORMAL: return -2;
    default: return 0;  // FP_ZERO
    }
}
PE_ABI short c_dclass(double x) { return static_cast<short>(ms_class(x)); }
PE_ABI short c_fdclass(float x) { return static_cast<short>(ms_class(x)); }
PE_ABI short c_ldclass(double x) { return static_cast<short>(ms_class(x)); }
PE_ABI int c_dsign(double x) { return std::signbit(x) ? 0x8000 : 0; }
PE_ABI int c_fdsign(float x) { return std::signbit(x) ? 0x8000 : 0; }
PE_ABI int c_ldsign(double x) { return std::signbit(x) ? 0x8000 : 0; }
PE_ABI float c_atanf(float x) { return std::atan(x); }
PE_ABI float c_cosf(float x) { return std::cos(x); }
PE_ABI float c_sinf(float x) { return std::sin(x); }
PE_ABI float c_tanf(float x) { return std::tan(x); }
PE_ABI float c_exp2f(float x) { return std::exp2(x); }
PE_ABI float c_floorf(float x) { return std::floor(x); }
PE_ABI double c_floor(double x) { return std::floor(x); }
PE_ABI double c_log2(double x) { return std::log2(x); }
PE_ABI float c_log2f(float x) { return std::log2(x); }
PE_ABI float c_powf(float x, float y) { return std::pow(x, y); }
PE_ABI float c_roundf(float x) { return std::round(x); }

// VCRUNTIME140: no C++ exceptions or SEH here. A throw is fatal (pe::run
// returns false); the frame handlers are only reached by an unwinder, which
// there is none of.
PE_ABI void c_CxxThrowException(void*, void*) { fatal("AMD's code threw a C++ exception"); }
PE_ABI int c_frame_handler(void*, void*, void*, void*) { return 1; }  // ExceptionContinueSearch
struct StdExceptionData {
    const char* what;
    bool do_free;
};
PE_ABI void c_std_exception_copy(const StdExceptionData* from, StdExceptionData* to) {
    to->what = nullptr;
    to->do_free = false;
    if (from && from->what) {
        if (from->do_free) {
            to->what = strdup(from->what);
            to->do_free = to->what != nullptr;
        } else {
            to->what = from->what;
        }
    }
}
PE_ABI void c_std_exception_destroy(StdExceptionData* d) {
    if (d && d->do_free) std::free(const_cast<char*>(d->what));
    if (d) {
        d->what = nullptr;
        d->do_free = false;
    }
}
PE_ABI void c_std_terminate() { fatal("AMD's code called std::terminate"); }
PE_ABI void c_purecall() { fatal("AMD's code called a pure virtual function"); }
PE_ABI void c_type_info_destroy_list(void*) {}

// MSVCP140: its mutexes, and the parts of its locales the upscaler links
// (its number formatting). The mutex's in-place storage keeps a pointer to
// ours after its type field; the locale objects are blank, as #236 had them.
PE_ABI void m_Mtx_init_in_situ(void* m, int) {
    auto* p = static_cast<std::uint8_t*>(m);
    auto* mu = new std::recursive_mutex();
    std::memcpy(p + 8, &mu, sizeof(mu));
}
std::recursive_mutex* mtx_of(void* m) {
    std::recursive_mutex* mu = nullptr;
    std::memcpy(&mu, static_cast<std::uint8_t*>(m) + 8, sizeof(mu));
    if (!mu) fatal("AMD's code used a std::mutex that was never initialized");
    return mu;
}
PE_ABI int m_Mtx_lock(void* m) {
    mtx_of(m)->lock();
    return 0;  // _Thrd_success
}
PE_ABI int m_Mtx_unlock(void* m) {
    mtx_of(m)->unlock();
    return 0;
}
PE_ABI int m_Mbrtowc(wchar* out, const char* s, std::size_t n, void*, const void*) {
    if (!s || !n) return 0;
    if (out) *out = static_cast<unsigned char>(*s);
    return *s ? 1 : 0;
}
std::recursive_mutex g_lockit;
PE_ABI void m_Lockit_ctor(void*, int) { g_lockit.lock(); }
PE_ABI void m_Lockit_dtor(void*) { g_lockit.unlock(); }
PE_ABI void m_Locinfo_ctor(void* self, const char*) { std::memset(self, 0, 32); }
PE_ABI void m_Locinfo_dtor(void*) {}
PE_ABI void m_facet_ctor(void* self, std::size_t) { std::memset(static_cast<std::uint8_t*>(self) + 8, 0, 8); }
PE_ABI void m_facet_dtor(void*) {}
PE_ABI void* m_facet_Decref(void*) { return nullptr; }
PE_ABI void m_facet_Incref(void*) {}
struct Cvtvec {
    std::uint32_t page, mb_max, c_locale;
    std::uint8_t lead[32];
};
PE_ABI void* m_Locinfo_Getcvt(void*, void* out) {
    auto* c = static_cast<Cvtvec*>(out);
    if (c) {
        std::memset(c, 0, sizeof(*c));
        c->page = 65001;
        c->mb_max = 4;
        c->c_locale = 1;
    }
    return out;
}
PE_ABI const char* m_Locinfo_Getfalse(const void*) { return "false"; }
PE_ABI const char* m_Locinfo_Gettrue(const void*) { return "true"; }
struct MsLconv {  // (Windows' lconv: char* fields, then a few chars, then wchar_t* fields)
    const char* fields[10] = {".", "", "", "", "", "", "", "", "", ""};
    char chars[8] = {127, 127, 127, 127, 127, 127, 127, 127};
    const wchar* wide[6] = {u".", u"", u"", u"", u"", u""};
};
MsLconv g_lconv;
PE_ABI const void* m_Locinfo_Getlconv(const void*) { return &g_lconv; }
alignas(16) std::uint8_t g_locimp[256];
PE_ABI void* m_Getgloballocale() { return g_locimp; }
PE_ABI void* m_locale_Init(bool) { return g_locimp; }
PE_ABI const char* m_Syserror_map(int) { return "error"; }
PE_ABI int m_Winerror_map(int) { return 0; }
PE_ABI void m_Throw_Cpp_error(int code) { fatal("AMD's code threw a std::system_error (" + std::to_string(code) + ")"); }
PE_ABI void m_Xbad_alloc() { fatal("AMD's code ran out of memory (std::bad_alloc)"); }
PE_ABI void m_Xlength_error(const char* w) { fatal(std::string("AMD's code threw std::length_error: ") + (w ? w : "")); }
PE_ABI void m_Xout_of_range(const char* w) { fatal(std::string("AMD's code threw std::out_of_range: ") + (w ? w : "")); }
// The locale ids (data the DLL reads and writes).
alignas(8) std::int32_t g_id_cnt = 0;
alignas(8) std::uint64_t g_numpunct_char_id = 0, g_numpunct_wchar_id = 0;

// ---------------------------------------------------------------- vulkan-1

PFN_vkGetInstanceProcAddr g_gipa = nullptr;
PFN_vkGetDeviceProcAddr g_gdpa = nullptr;
VkInstance g_instance = VK_NULL_HANDLE;
VkDevice g_device = VK_NULL_HANDLE;

// The Vulkan functions the DLLs import or ask for by name (their own strings):
// each a Microsoft-ABI wrapper the compiler makes from Vulkan's own function
// type, calling the device's (or the instance's) function. A name outside the
// list gets NULL, as from a driver without it.
#define BBHOST_PE_VK(X)                         \
    X(vkAllocateDescriptorSets)                 \
    X(vkAllocateMemory)                         \
    X(vkBindBufferMemory)                       \
    X(vkBindImageMemory)                        \
    X(vkCmdBeginDebugUtilsLabelEXT)             \
    X(vkCmdBindDescriptorSets)                  \
    X(vkCmdBindPipeline)                        \
    X(vkCmdClearColorImage)                     \
    X(vkCmdCopyBuffer)                          \
    X(vkCmdCopyBufferToImage)                   \
    X(vkCmdCopyImage)                           \
    X(vkCmdDispatch)                            \
    X(vkCmdDispatchIndirect)                    \
    X(vkCmdEndDebugUtilsLabelEXT)               \
    X(vkCmdFillBuffer)                          \
    X(vkCmdPipelineBarrier)                     \
    X(vkCmdPushConstants)                       \
    X(vkCmdWriteBufferMarker2AMD)               \
    X(vkCmdWriteBufferMarkerAMD)                \
    X(vkCreateBuffer)                           \
    X(vkCreateBufferView)                       \
    X(vkCreateComputePipelines)                 \
    X(vkCreateDescriptorPool)                   \
    X(vkCreateDescriptorSetLayout)              \
    X(vkCreateImage)                            \
    X(vkCreateImageView)                        \
    X(vkCreatePipelineLayout)                   \
    X(vkCreateSampler)                          \
    X(vkCreateShaderModule)                     \
    X(vkDestroyBuffer)                          \
    X(vkDestroyBufferView)                      \
    X(vkDestroyDescriptorPool)                  \
    X(vkDestroyDescriptorSetLayout)             \
    X(vkDestroyImage)                           \
    X(vkDestroyImageView)                       \
    X(vkDestroyPipeline)                        \
    X(vkDestroyPipelineLayout)                  \
    X(vkDestroySampler)                         \
    X(vkDestroyShaderModule)                    \
    X(vkEnumerateDeviceExtensionProperties)     \
    X(vkFlushMappedMemoryRanges)                \
    X(vkFreeDescriptorSets)                     \
    X(vkFreeMemory)                             \
    X(vkGetBufferMemoryRequirements)            \
    X(vkGetBufferMemoryRequirements2)           \
    X(vkGetBufferMemoryRequirements2KHR)        \
    X(vkGetImageMemoryRequirements)             \
    X(vkGetPhysicalDeviceFeatures2)             \
    X(vkGetPhysicalDeviceFeatures2KHR)          \
    X(vkGetPhysicalDeviceMemoryProperties)      \
    X(vkGetPhysicalDeviceProperties)            \
    X(vkMapMemory)                              \
    X(vkResetDescriptorPool)                    \
    X(vkSetDebugUtilsObjectNameEXT)             \
    X(vkUnmapMemory)                            \
    X(vkUpdateDescriptorSets)

enum VkId {
#define BBHOST_PE_VK_ID(n) kVk_##n,
    BBHOST_PE_VK(BBHOST_PE_VK_ID)
#undef BBHOST_PE_VK_ID
        kVkCount
};
const char* const kVkNames[kVkCount] = {
#define BBHOST_PE_VK_NAME(n) #n,
    BBHOST_PE_VK(BBHOST_PE_VK_NAME)
#undef BBHOST_PE_VK_NAME
};
std::atomic<PFN_vkVoidFunction> g_vk_real[kVkCount];

template <int Id, class F>
struct VkWrap;
template <int Id, class R, class... A>
struct VkWrap<Id, R(VKAPI_PTR*)(A...)> {
    static PE_ABI R call(A... a) {
        auto f = reinterpret_cast<R(VKAPI_PTR*)(A...)>(g_vk_real[Id].load(std::memory_order_acquire));
        if (!f) fatal(std::string("AMD's code called ") + kVkNames[Id] + ", which the device does not have");
        return f(a...);
    }
};
void* const kVkWrappers[kVkCount] = {
#define BBHOST_PE_VK_WRAP(n) reinterpret_cast<void*>(&VkWrap<kVk_##n, PFN_##n>::call),
    BBHOST_PE_VK(BBHOST_PE_VK_WRAP)
#undef BBHOST_PE_VK_WRAP
};

int vk_id(const char* name) {
    for (int i = 0; i < kVkCount; ++i)
        if (std::strcmp(kVkNames[i], name) == 0) return i;
    return -1;
}

// The physical device's properties with an adapter LUID, valid, the one the adapter queries above give.
void with_luid(VkPhysicalDeviceProperties2* p) {
    for (auto* h = p ? static_cast<VkBaseOutStructure*>(p->pNext) : nullptr; h; h = h->pNext) {
        if (h->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES) continue;
        auto* id = reinterpret_cast<VkPhysicalDeviceIDProperties*>(h);
        if (!id->deviceLUIDValid) {
            std::memcpy(id->deviceLUID, kLuid, 8);
            id->deviceNodeMask = 1;
            id->deviceLUIDValid = VK_TRUE;
        }
    }
}
PE_ABI void vk_GetPhysicalDeviceProperties2(VkPhysicalDevice d, VkPhysicalDeviceProperties2* p) {
    auto f = g_gipa ? reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(g_gipa(g_instance, "vkGetPhysicalDeviceProperties2")) : nullptr;
    if (!f) fatal("the instance has no vkGetPhysicalDeviceProperties2");
    f(d, p);
    with_luid(p);
}
PE_ABI PFN_vkVoidFunction vk_GetDeviceProcAddr(VkDevice, const char* name);
PE_ABI PFN_vkVoidFunction vk_GetInstanceProcAddr(VkInstance, const char* name);
PFN_vkVoidFunction vk_named(const char* name) {
    if (!name) return nullptr;
    if (!std::strcmp(name, "vkGetDeviceProcAddr")) return reinterpret_cast<PFN_vkVoidFunction>(&vk_GetDeviceProcAddr);
    if (!std::strcmp(name, "vkGetInstanceProcAddr")) return reinterpret_cast<PFN_vkVoidFunction>(&vk_GetInstanceProcAddr);
    if (!std::strcmp(name, "vkGetPhysicalDeviceProperties2") || !std::strcmp(name, "vkGetPhysicalDeviceProperties2KHR"))
        return reinterpret_cast<PFN_vkVoidFunction>(&vk_GetPhysicalDeviceProperties2);
    const int id = vk_id(name);
    if (id < 0 || !g_vk_real[id].load(std::memory_order_acquire)) {
        static std::mutex mu;
        static std::vector<std::string> said;
        std::lock_guard<std::mutex> lk(mu);
        if (std::find(said.begin(), said.end(), name) == said.end() && said.size() < 64) {
            said.emplace_back(name);
            host_log("pe_loader: AMD's code asked for %s: %s", name, id < 0 ? "not one this loader passes on" : "the device has none");
        }
        return nullptr;
    }
    return reinterpret_cast<PFN_vkVoidFunction>(kVkWrappers[id]);
}
PE_ABI PFN_vkVoidFunction vk_GetDeviceProcAddr(VkDevice, const char* name) { return vk_named(name); }
PE_ABI PFN_vkVoidFunction vk_GetInstanceProcAddr(VkInstance, const char* name) { return vk_named(name); }

// ---------------------------------------------------------------- the import tables

struct Entry {
    const char* name;
    void* fn;
};
#define E(n, f) {n, reinterpret_cast<void*>(&f)}
const Entry kKernel32Table[] = {
    E("AcquireSRWLockExclusive", k_AcquireSRWLockExclusive),
    E("AreFileApisANSI", k_AreFileApisANSI),
    E("DebugBreak", k_DebugBreak),
    E("DisableThreadLibraryCalls", k_DisableThreadLibraryCalls),
    E("FormatMessageA", k_FormatMessageA),
    E("FreeLibrary", k_FreeLibrary),
    E("GetCurrentProcess", k_GetCurrentProcess),
    E("GetCurrentProcessId", k_GetCurrentProcessId),
    E("GetCurrentThreadId", k_GetCurrentThreadId),
    E("GetLastError", k_GetLastError),
    E("GetLocaleInfoEx", k_GetLocaleInfoEx),
    E("GetModuleFileNameA", k_GetModuleFileNameA),
    E("GetModuleFileNameW", k_GetModuleFileNameW),
    E("GetModuleHandleA", k_GetModuleHandleA),
    E("GetModuleHandleW", k_GetModuleHandleW),
    E("GetModuleHandleExW", k_GetModuleHandleExW),
    E("GetProcAddress", k_GetProcAddress),
    E("GetSystemTimeAsFileTime", k_GetSystemTimeAsFileTime),
    E("GetTickCount64", k_GetTickCount64),
    E("InitializeSListHead", k_InitializeSListHead),
    E("IsDebuggerPresent", k_IsDebuggerPresent),
    E("IsProcessorFeaturePresent", k_IsProcessorFeaturePresent),
    E("LoadLibraryA", k_LoadLibraryA),
    E("LoadLibraryW", k_LoadLibraryW),
    E("LoadLibraryExA", k_LoadLibraryExA),
    E("LoadLibraryExW", k_LoadLibraryExW),
    E("LocalFree", k_LocalFree),
    E("MultiByteToWideChar", k_MultiByteToWideChar),
    E("OutputDebugStringA", k_OutputDebugStringA),
    E("OutputDebugStringW", k_OutputDebugStringW),
    E("QueryPerformanceCounter", k_QueryPerformanceCounter),
    E("QueryPerformanceFrequency", k_QueryPerformanceFrequency),
    E("ReleaseSRWLockExclusive", k_ReleaseSRWLockExclusive),
    E("RtlCaptureContext", k_RtlCaptureContext),
    E("RtlLookupFunctionEntry", k_RtlLookupFunctionEntry),
    E("RtlVirtualUnwind", k_RtlVirtualUnwind),
    E("SetLastError", k_SetLastError),
    E("SetUnhandledExceptionFilter", k_SetUnhandledExceptionFilter),
    E("SleepConditionVariableSRW", k_SleepConditionVariableSRW),
    E("TerminateProcess", k_TerminateProcess),
    E("UnhandledExceptionFilter", k_UnhandledExceptionFilter),
    E("WakeAllConditionVariable", k_WakeAllConditionVariable),
    E("WakeConditionVariable", k_WakeConditionVariable),
    E("WideCharToMultiByte", k_WideCharToMultiByte),
};
const Entry kVersionTable[] = {
    E("GetFileVersionInfoA", v_GetFileVersionInfoA),
    E("GetFileVersionInfoSizeA", v_GetFileVersionInfoSizeA),
    E("VerQueryValueA", v_VerQueryValueA),
};
const Entry kGdi32Table[] = {
    E("D3DKMTCloseAdapter", g_D3DKMTCloseAdapter),
    E("D3DKMTEnumAdapters", g_D3DKMTEnumAdapters),
    E("D3DKMTEnumAdapters2", g_D3DKMTEnumAdapters2),
    E("D3DKMTQueryAdapterInfo", g_D3DKMTQueryAdapterInfo),
};
const Entry kCrtTable[] = {
    E("___lc_codepage_func", c_lc_codepage),
    E("__stdio_common_vsprintf", c_stdio_vsprintf),
    E("__stdio_common_vswprintf_s", c_stdio_vswprintf_s),
    E("_callnewh", c_callnewh),
    E("_cexit", c_cexit),
    E("_configure_narrow_argv", c_configure_narrow_argv),
    E("_crt_atexit", c_crt_atexit),
    E("_dclass", c_dclass),
    E("_dsign", c_dsign),
    E("_execute_onexit_table", c_execute_onexit_table),
    E("_fdclass", c_fdclass),
    E("_fdsign", c_fdsign),
    E("_initialize_narrow_environment", c_initialize_narrow_environment),
    E("_initialize_onexit_table", c_initialize_onexit_table),
    E("_initterm", c_initterm),
    E("_initterm_e", c_initterm_e),
    E("_invoke_watson", c_invoke_watson),
    E("_ldclass", c_ldclass),
    E("_ldsign", c_ldsign),
    E("_register_onexit_function", c_register_onexit_function),
    E("_seh_filter_dll", c_seh_filter_dll),
    E("atanf", c_atanf),
    E("calloc", c_calloc),
    E("cosf", c_cosf),
    E("exp2f", c_exp2f),
    E("floor", c_floor),
    E("floorf", c_floorf),
    E("free", c_free),
    E("getenv_s", c_getenv_s),
    E("log2", c_log2),
    E("log2f", c_log2f),
    E("malloc", c_malloc),
    E("powf", c_powf),
    E("roundf", c_roundf),
    E("sinf", c_sinf),
    E("strcmp", c_strcmp),
    E("strlen", c_strlen),
    E("strncpy_s", c_strncpy_s),
    E("tanf", c_tanf),
    E("wcscpy_s", c_wcscpy_s),
};
const Entry kVcruntimeTable[] = {
    E("_CxxThrowException", c_CxxThrowException),
    E("__C_specific_handler", c_frame_handler),
    E("__CxxFrameHandler4", c_frame_handler),
    E("__std_exception_copy", c_std_exception_copy),
    E("__std_exception_destroy", c_std_exception_destroy),
    E("__std_terminate", c_std_terminate),
    E("__std_type_info_destroy_list", c_type_info_destroy_list),
    E("_purecall", c_purecall),
    E("memcmp", c_memcmp),
    E("memcpy", c_memcpy),
    E("memmove", c_memmove),
    E("memset", c_memset),
};
#define D(n, v) {n, reinterpret_cast<void*>(&v)}
const Entry kMsvcpTable[] = {
    E("??0_Locinfo@std@@QEAA@PEBD@Z", m_Locinfo_ctor),
    E("??0_Lockit@std@@QEAA@H@Z", m_Lockit_ctor),
    E("??0facet@locale@std@@IEAA@_K@Z", m_facet_ctor),
    E("??1_Locinfo@std@@QEAA@XZ", m_Locinfo_dtor),
    E("??1_Lockit@std@@QEAA@XZ", m_Lockit_dtor),
    E("??1facet@locale@std@@MEAA@XZ", m_facet_dtor),
    E("?_Decref@facet@locale@std@@UEAAPEAV_Facet_base@3@XZ", m_facet_Decref),
    E("?_Getcvt@_Locinfo@std@@QEBA?AU_Cvtvec@@XZ", m_Locinfo_Getcvt),
    E("?_Getfalse@_Locinfo@std@@QEBAPEBDXZ", m_Locinfo_Getfalse),
    E("?_Getgloballocale@locale@std@@CAPEAV_Locimp@12@XZ", m_Getgloballocale),
    E("?_Getlconv@_Locinfo@std@@QEBAPEBUlconv@@XZ", m_Locinfo_Getlconv),
    E("?_Gettrue@_Locinfo@std@@QEBAPEBDXZ", m_Locinfo_Gettrue),
    D("?_Id_cnt@id@locale@std@@0HA", g_id_cnt),
    E("?_Incref@facet@locale@std@@UEAAXXZ", m_facet_Incref),
    E("?_Init@locale@std@@CAPEAV_Locimp@12@_N@Z", m_locale_Init),
    E("?_Syserror_map@std@@YAPEBDH@Z", m_Syserror_map),
    E("?_Throw_Cpp_error@std@@YAXH@Z", m_Throw_Cpp_error),
    E("?_Winerror_map@std@@YAHH@Z", m_Winerror_map),
    E("?_Xbad_alloc@std@@YAXXZ", m_Xbad_alloc),
    E("?_Xlength_error@std@@YAXPEBD@Z", m_Xlength_error),
    E("?_Xout_of_range@std@@YAXPEBD@Z", m_Xout_of_range),
    D("?id@?$numpunct@D@std@@2V0locale@2@A", g_numpunct_char_id),
    D("?id@?$numpunct@_W@std@@2V0locale@2@A", g_numpunct_wchar_id),
    E("_Mbrtowc", m_Mbrtowc),
    E("_Mtx_init_in_situ", m_Mtx_init_in_situ),
    E("_Mtx_lock", m_Mtx_lock),
    E("_Mtx_unlock", m_Mtx_unlock),
};
#undef D
#undef E

template <std::size_t N>
void* find_in(const Entry (&t)[N], const char* name) {
    for (const Entry& e : t)
        if (std::strcmp(e.name, name) == 0) return e.fn;
    return nullptr;
}
void* lookup(int group, const char* name) {
    switch (group) {
    case kKernel32: return find_in(kKernel32Table, name);
    case kVersion: return find_in(kVersionTable, name);
    case kGdi32: return find_in(kGdi32Table, name);
    case kCrt: return find_in(kCrtTable, name);
    case kVcruntime: return find_in(kVcruntimeTable, name);
    case kMsvcp: return find_in(kMsvcpTable, name);
    case kVulkan: return reinterpret_cast<void*>(vk_named(name));
    default: return nullptr;
    }
}
// An import of a DLL being linked: vulkan-1's even before the device is
// known (the wrapper finds the device's function at its first call).
void* resolve_import(const std::string& dll, const char* name) {
    const int p = pseudo_named(dll);
    if (p == kVulkan) {
        if (!std::strcmp(name, "vkGetDeviceProcAddr")) return reinterpret_cast<void*>(&vk_GetDeviceProcAddr);
        if (!std::strcmp(name, "vkGetInstanceProcAddr")) return reinterpret_cast<void*>(&vk_GetInstanceProcAddr);
        if (!std::strcmp(name, "vkGetPhysicalDeviceProperties2")) return reinterpret_cast<void*>(&vk_GetPhysicalDeviceProperties2);
        const int id = vk_id(name);
        return id < 0 ? nullptr : kVkWrappers[id];
    }
    if (p >= 0) return lookup(p, name);
    return nullptr;  // (another DLL's exports: AMD's two import none of each other's)
}

// ---------------------------------------------------------------- mapping and linking

struct Image {
    std::vector<std::uint8_t> file;
    const OptionalHeader64* opt = nullptr;
    const SectionHeader* sections = nullptr;
    std::uint16_t section_count = 0;
    std::uint8_t* base = nullptr;
    std::size_t size = 0;
};

bool in_file(const Image& im, std::uint64_t at, std::uint64_t n) { return at <= im.file.size() && n <= im.file.size() - at; }
bool in_image(const Image& im, std::uint64_t rva, std::uint64_t n) { return rva <= im.size && n <= im.size - rva; }
template <class T>
const T* at_rva(const Image& im, std::uint64_t rva, std::uint64_t count = 1) {
    if (count > (1ull << 32) || !in_image(im, rva, sizeof(T) * count)) return nullptr;
    return reinterpret_cast<const T*>(im.base + rva);
}
// A NUL-terminated string inside the image, or nullptr.
const char* str_at(const Image& im, std::uint64_t rva) {
    if (rva >= im.size) return nullptr;
    const void* end = std::memchr(im.base + rva, 0, im.size - rva);
    return end ? reinterpret_cast<const char*>(im.base + rva) : nullptr;
}

std::size_t page_size() {
#if defined(__linux__)
    static const std::size_t n = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
#else
    static const std::size_t n = 4096;
#endif
    return n;
}

bool parse(Image& im, std::string* error) {
    auto bad = [&](const char* why) {
        *error = why;
        return false;
    };
    const auto& f = im.file;
    if (f.size() < 0x40) return bad("too small for a PE file");
    if (f[0] != 'M' || f[1] != 'Z') return bad("not a PE file (no MZ)");
    std::uint32_t lfanew = 0;
    std::memcpy(&lfanew, f.data() + 0x3c, 4);
    if (lfanew & 7 || !in_file(im, lfanew, 4 + sizeof(FileHeader))) return bad("a bad PE header offset");
    std::uint32_t sig = 0;
    std::memcpy(&sig, f.data() + lfanew, 4);
    if (sig != kPe) return bad("not a PE file (no PE signature)");
    const auto* fh = reinterpret_cast<const FileHeader*>(f.data() + lfanew + 4);
    if (fh->machine != kAmd64) return bad("not an x86-64 PE file");
    if (!(fh->characteristics & kFileDll)) return bad("not a DLL");
    if (fh->characteristics & kRelocsStripped) return bad("a DLL without relocations");
    if (fh->optional_size < sizeof(OptionalHeader64) || fh->sections == 0 || fh->sections > 96) return bad("a bad PE optional header or section count");
    const std::uint64_t opt_at = lfanew + 4ull + sizeof(FileHeader);
    if (!in_file(im, opt_at, fh->optional_size) || !in_file(im, opt_at + fh->optional_size, sizeof(SectionHeader) * fh->sections))
        return bad("the PE headers run past the file");
    im.opt = reinterpret_cast<const OptionalHeader64*>(f.data() + opt_at);
    const OptionalHeader64& o = *im.opt;
    if (o.magic != kPe32Plus) return bad("not PE32+");
    if (o.dir_count < 16) return bad("fewer than 16 data directories");
    if (o.section_alignment < page_size() || o.section_alignment % page_size()) return bad("sections not page-aligned");
    if (o.image_size == 0 || o.image_size > (512u << 20) || o.headers_size > o.image_size || o.headers_size > f.size())
        return bad("a bad image or header size");
    im.sections = reinterpret_cast<const SectionHeader*>(f.data() + opt_at + fh->optional_size);
    im.section_count = fh->sections;
    im.size = (static_cast<std::size_t>(o.image_size) + page_size() - 1) & ~(page_size() - 1);
    for (std::uint16_t i = 0; i < im.section_count; ++i) {
        const SectionHeader& s = im.sections[i];
        const std::uint64_t vsize = s.virtual_size ? s.virtual_size : s.raw_size;
        if (s.rva % o.section_alignment || s.rva < o.headers_size || s.rva + vsize > im.size) return bad("a section outside the image");
        if (!(s.characteristics & kScnUninit) && s.raw_size && !in_file(im, s.raw_offset, s.raw_size)) return bad("a section's data outside the file");
        if ((s.characteristics & kScnWrite) && (s.characteristics & kScnExecute)) return bad("a section both writable and executable");
        for (std::uint16_t j = 0; j < i; ++j) {
            const SectionHeader& t = im.sections[j];
            const std::uint64_t tsize = t.virtual_size ? t.virtual_size : t.raw_size;
            if (s.rva < t.rva + tsize && t.rva < s.rva + vsize) return bad("overlapping sections");
        }
    }
    return true;
}

bool map(Image& im, std::string* error) {
#if defined(__linux__)
    void* p = mmap(nullptr, im.size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        *error = "no memory for the image";
        return false;
    }
#else
    void* p = VirtualAlloc(nullptr, im.size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) {
        *error = "no memory for the image";
        return false;
    }
#endif
    im.base = static_cast<std::uint8_t*>(p);
    std::memcpy(im.base, im.file.data(), im.opt->headers_size);
    for (std::uint16_t i = 0; i < im.section_count; ++i) {
        const SectionHeader& s = im.sections[i];
        if (s.characteristics & kScnUninit || !s.raw_size) continue;
        const std::uint64_t vsize = s.virtual_size ? s.virtual_size : s.raw_size;
        std::memcpy(im.base + s.rva, im.file.data() + s.raw_offset, std::min<std::uint64_t>(s.raw_size, vsize));
    }
    return true;
}

void unmap(Image& im) {
    if (!im.base) return;
#if defined(__linux__)
    munmap(im.base, im.size);
#else
    VirtualFree(im.base, 0, MEM_RELEASE);
#endif
    im.base = nullptr;
}

bool relocate(Image& im, std::string* error) {
    const DataDir d = im.opt->dirs[kDirReloc];
    const std::int64_t delta = static_cast<std::int64_t>(reinterpret_cast<std::uint64_t>(im.base) - im.opt->image_base);
    if (!d.size) {
        *error = "no relocations";
        return false;
    }
    if (!in_image(im, d.rva, d.size)) {
        *error = "relocations outside the image";
        return false;
    }
    std::uint64_t at = d.rva;
    const std::uint64_t end = static_cast<std::uint64_t>(d.rva) + d.size;
    while (at + 8 <= end) {
        std::uint32_t page = 0, block = 0;
        std::memcpy(&page, im.base + at, 4);
        std::memcpy(&block, im.base + at + 4, 4);
        if (block < 8 || at + block > end || (block & 1)) {
            *error = "a bad relocation block";
            return false;
        }
        for (std::uint64_t e = at + 8; e + 2 <= at + block; e += 2) {
            std::uint16_t v = 0;
            std::memcpy(&v, im.base + e, 2);
            const unsigned type = v >> 12;
            const std::uint64_t rva = static_cast<std::uint64_t>(page) + (v & 0xfff);
            if (type == 0) continue;  // IMAGE_REL_BASED_ABSOLUTE: padding
            if (type != 10 || !in_image(im, rva, 8)) {
                *error = "a relocation of type " + std::to_string(type) + " or outside the image";
                return false;
            }
            std::uint64_t x = 0;
            std::memcpy(&x, im.base + rva, 8);
            x += static_cast<std::uint64_t>(delta);
            std::memcpy(im.base + rva, &x, 8);
        }
        at += block;
    }
    return true;
}

bool link(Image& im, std::string* error) {
    const DataDir d = im.opt->dirs[kDirImport];
    if (!d.size) return true;
    std::vector<std::string> missing;
    for (std::uint64_t at = d.rva;; at += sizeof(ImportDesc)) {
        const auto* desc = at_rva<ImportDesc>(im, at);
        if (!desc) {
            *error = "imports outside the image";
            return false;
        }
        if (!desc->name_rva && !desc->iat_rva) break;
        const char* dll = str_at(im, desc->name_rva);
        if (!dll) {
            *error = "an import's library name outside the image";
            return false;
        }
        const std::uint32_t lookup_rva = desc->lookup_rva ? desc->lookup_rva : desc->iat_rva;
        for (std::uint64_t i = 0;; ++i) {
            const auto* entry = at_rva<std::uint64_t>(im, lookup_rva + i * 8);
            const auto* slot = at_rva<std::uint64_t>(im, desc->iat_rva + i * 8);
            if (!entry || !slot) {
                *error = std::string("the imports from ") + dll + " run outside the image";
                return false;
            }
            if (!*entry) break;
            void* fn = nullptr;
            std::string name;
            if (*entry >> 63) {
                name = "#" + std::to_string(*entry & 0xffff);
            } else {
                const char* n = str_at(im, (*entry & 0x7fffffffull) + 2);
                if (!n) {
                    *error = std::string("an import name from ") + dll + " outside the image";
                    return false;
                }
                name = n;
                fn = resolve_import(dll, n);
            }
            if (!fn) {
                missing.push_back(std::string(dll) + "!" + name);
                continue;
            }
            const std::uint64_t v = reinterpret_cast<std::uint64_t>(fn);
            std::memcpy(im.base + desc->iat_rva + i * 8, &v, 8);
        }
    }
    if (!missing.empty()) {
        *error = std::to_string(missing.size()) + " imports this loader does not have:";
        for (const std::string& m : missing) *error += " " + m;
        return false;
    }
    return true;
}

bool read_exports(const Image& im, Module& m, std::string* error) {
    const DataDir d = im.opt->dirs[kDirExport];
    if (!d.size) return true;
    const auto* e = at_rva<ExportDir>(im, d.rva);
    if (!e) {
        *error = "exports outside the image";
        return false;
    }
    const auto* fns = at_rva<std::uint32_t>(im, e->functions_rva, e->functions);
    const auto* names = at_rva<std::uint32_t>(im, e->names_rva, e->names);
    const auto* ords = at_rva<std::uint16_t>(im, e->ordinals_rva, e->names);
    if ((e->functions && !fns) || (e->names && (!names || !ords))) {
        *error = "export tables outside the image";
        return false;
    }
    for (std::uint32_t i = 0; i < e->names; ++i) {
        const char* n = str_at(im, names[i]);
        if (!n || ords[i] >= e->functions) continue;
        const std::uint32_t rva = fns[ords[i]];
        // (A forwarder, an export whose address is inside the export directory: none of AMD's; left out.)
        if (rva >= d.rva && rva < static_cast<std::uint64_t>(d.rva) + d.size) continue;
        if (!in_image(im, rva, 1)) continue;
        m.exports.push_back({n, im.base + rva});
    }
    return true;
}

bool read_tls(const Image& im, Module& m, std::string* error) {
    const DataDir d = im.opt->dirs[kDirTls];
    if (!d.size) return true;
#if !defined(__linux__)
    (void)m;
    *error = "a DLL with TLS, which only the Linux build gives a thread block for";
    return false;
#else
    const auto* t = at_rva<TlsDir64>(im, d.rva);
    const std::uint64_t b = reinterpret_cast<std::uint64_t>(im.base);
    auto rva_of = [&](std::uint64_t va) { return va - b; };  // (after relocation: VAs in this mapping)
    if (!t || t->raw_end < t->raw_start || !in_image(im, rva_of(t->raw_start), t->raw_end - t->raw_start) ||
        !in_image(im, rva_of(t->index_va), 4) || t->zero_fill > (64u << 20)) {
        *error = "a bad TLS directory";
        return false;
    }
    if (g_tls_modules.size() >= kMaxTls) {
        *error = "too many DLLs with TLS";
        return false;
    }
    m.tls_index = static_cast<int>(g_tls_modules.size());
    m.tls_template = im.base + rva_of(t->raw_start);
    m.tls_template_size = t->raw_end - t->raw_start;
    m.tls_zero_fill = t->zero_fill;
    const std::uint32_t index = static_cast<std::uint32_t>(m.tls_index);
    std::memcpy(im.base + rva_of(t->index_va), &index, 4);
    if (t->callbacks_va) {
        for (std::uint64_t i = 0; i < 64; ++i) {
            const auto* cb = at_rva<std::uint64_t>(im, rva_of(t->callbacks_va) + i * 8);
            if (!cb) {
                *error = "TLS callbacks outside the image";
                return false;
            }
            if (!*cb) break;
            if (!in_image(im, rva_of(*cb), 1)) {
                *error = "a TLS callback outside the image";
                return false;
            }
            m.tls_callbacks.push_back(*cb);
        }
    }
    return true;
#endif
}

bool protect(Image& im, std::string* error) {
    auto set = [&](std::uint64_t rva, std::uint64_t n, std::uint32_t ch) {
        const std::uint64_t start = rva & ~(page_size() - 1);
        const std::uint64_t len = ((rva + n + page_size() - 1) & ~(page_size() - 1)) - start;
#if defined(__linux__)
        int prot = 0;
        if (ch & kScnRead) prot |= PROT_READ;
        if (ch & kScnWrite) prot |= PROT_READ | PROT_WRITE;
        if (ch & kScnExecute) prot |= PROT_READ | PROT_EXEC;
        return mprotect(im.base + start, len, prot) == 0;
#else
        DWORD prot = PAGE_NOACCESS, old = 0;
        if (ch & kScnExecute)
            prot = PAGE_EXECUTE_READ;
        else if (ch & kScnWrite)
            prot = PAGE_READWRITE;
        else if (ch & kScnRead)
            prot = PAGE_READONLY;
        return VirtualProtect(im.base + start, len, prot, &old) != 0;
#endif
    };
    if (!set(0, im.opt->headers_size, kScnRead)) {
        *error = "the headers could not be made read-only";
        return false;
    }
    for (std::uint16_t i = 0; i < im.section_count; ++i) {
        const SectionHeader& s = im.sections[i];
        if (!set(s.rva, s.virtual_size ? s.virtual_size : s.raw_size, s.characteristics)) {
            *error = "a section's protection could not be set";
            return false;
        }
    }
    return true;
}

// The resource tree's first entry under an id (or the first of any when id < 0).
const std::uint8_t* resource_child(const Image& im, std::uint64_t root, std::uint64_t dir, int id, bool* leaf) {
    const auto* hdr = at_rva<std::uint8_t>(im, root + dir, 16);
    if (!hdr) return nullptr;
    std::uint16_t named = 0, ids = 0;
    std::memcpy(&named, hdr + 12, 2);
    std::memcpy(&ids, hdr + 14, 2);
    for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(named) + ids; ++i) {
        const auto* e = at_rva<std::uint8_t>(im, root + dir + 16 + i * 8, 8);
        if (!e) return nullptr;
        std::uint32_t name = 0, off = 0;
        std::memcpy(&name, e, 4);
        std::memcpy(&off, e + 4, 4);
        if (id >= 0 && (name & 0x80000000u || name != static_cast<std::uint32_t>(id))) continue;
        *leaf = !(off & 0x80000000u);
        return reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(off & 0x7fffffffu));
    }
    return nullptr;
}

void read_version(const Image& im, const Module& m) {
    const DataDir d = im.opt->dirs[kDirResource];
    if (!d.size || !in_image(im, d.rva, d.size)) return;
    bool leaf = false;
    auto off = [](const std::uint8_t* p) { return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p)); };
    const std::uint8_t* type = resource_child(im, d.rva, 0, 16, &leaf);  // RT_VERSION
    if (!type || leaf) return;
    const std::uint8_t* name = resource_child(im, d.rva, off(type), -1, &leaf);
    if (!name || leaf) return;
    const std::uint8_t* lang = resource_child(im, d.rva, off(name), -1, &leaf);
    if (!lang || !leaf) return;
    const auto* entry = at_rva<std::uint32_t>(im, d.rva + off(lang), 4);
    if (!entry || !in_image(im, entry[0], entry[1]) || entry[1] < 92) return;
    g_versions[&m] = {entry[0], entry[1]};
}

using DllMainFn = PE_ABI std::int32_t (*)(void*, std::uint32_t, void*);

}  // namespace

// ---------------------------------------------------------------- the API

void set_root(const std::string& dir) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    g_root = dir;
    while (g_root.size() > 1 && (g_root.back() == '/' || g_root.back() == '\\')) g_root.pop_back();
}

void allow(const char* file_name) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    g_allowed.push_back(lower(file_name));
}

Module* load(const char* file_name, std::string* error) {
    std::string scratch;
    if (!error) error = &scratch;
    if (g_failed.load()) {
        *error = failure();
        return nullptr;
    }
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    const std::string name = lower(base_name(file_name ? file_name : ""));
    if (Module* m = module_named(name)) return m;
    if (g_root.empty() || std::find(g_allowed.begin(), g_allowed.end(), name) == g_allowed.end()) {
        *error = name + " is not one of the DLLs allowed";
        return nullptr;
    }
    const std::string path = g_root + "/" + base_name(file_name);
    Image im;
    {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            *error = "no " + path;
            return nullptr;
        }
        f.seekg(0, std::ios::end);
        const std::streamoff n = f.tellg();
        if (n <= 0 || n > (256 << 20)) {
            *error = path + " is empty or too large";
            return nullptr;
        }
        im.file.resize(static_cast<std::size_t>(n));
        f.seekg(0);
        f.read(reinterpret_cast<char*>(im.file.data()), n);
        if (!f) {
            *error = path + " could not be read";
            return nullptr;
        }
    }
    auto m = std::make_unique<Module>();
    m->name = name;
    m->path = windows_path(path);
    if (!parse(im, error) || !map(im, error)) return nullptr;
    if (!relocate(im, error) || !read_exports(im, *m, error) || !read_tls(im, *m, error) || !link(im, error) || !protect(im, error)) {
        unmap(im);
        return nullptr;
    }
    m->base = im.base;
    m->size = im.size;
    if (im.opt->entry) {
        if (!in_image(im, im.opt->entry, 1)) {
            *error = "the entry point is outside the image";
            unmap(im);
            return nullptr;
        }
        m->entry = reinterpret_cast<std::uint64_t>(im.base) + im.opt->entry;
    }
    read_version(im, *m);
    Module* mod = m.get();
    g_modules.push_back(std::move(m));
    if (mod->tls_index >= 0) g_tls_modules.push_back(mod);
    // TLS callbacks, then DllMain(DLL_PROCESS_ATTACH).
    std::int32_t ok = 1;
    const bool ran = run([&] {
        for (const std::uint64_t cb : mod->tls_callbacks) reinterpret_cast<DllMainFn>(cb)(mod->base, 1, nullptr);
        if (mod->entry) ok = reinterpret_cast<DllMainFn>(mod->entry)(mod->base, 1, nullptr);
    });
    if (!ran || !ok) {
        *error = !ran ? failure() : name + "'s DllMain returned FALSE";
        // (Left mapped: its code may still be referenced. FSR 4 stays off.)
        g_failed.store(true);
        return nullptr;
    }
    host_log("pe_loader: %s loaded at %p (%zu KiB, %zu exports%s)", path.c_str(), static_cast<void*>(mod->base), mod->size / 1024,
             mod->exports.size(), mod->tls_index >= 0 ? ", TLS" : "");
    return mod;
}

void* symbol(Module* m, const char* name) {
    if (!m || !name) return nullptr;
    for (const Export& e : m->exports)
        if (e.name == name) return e.address;
    return nullptr;
}

void set_vulkan(PFN_vkGetInstanceProcAddr gipa, VkInstance instance, VkPhysicalDevice phys, PFN_vkGetDeviceProcAddr gdpa, VkDevice device) {
    g_gipa = gipa;
    g_instance = instance;
    g_gdpa = gdpa;
    g_device = device;
    int found = 0;
    for (int i = 0; i < kVkCount; ++i) {
        // (A physical device's functions are the instance's to give, never the device's.)
        const bool of_instance = !std::strncmp(kVkNames[i], "vkGetPhysicalDevice", 19) || !std::strcmp(kVkNames[i], "vkEnumerateDeviceExtensionProperties");
        PFN_vkVoidFunction f = gdpa && device && !of_instance ? gdpa(device, kVkNames[i]) : nullptr;
        if (!f && gipa) f = gipa(instance, kVkNames[i]);
        g_vk_real[i].store(f, std::memory_order_release);
        found += f != nullptr;
    }
    // (A driver without the extension leaves the structure as it was: no render node.)
    VkPhysicalDeviceDrmPropertiesEXT drm{};
    drm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &drm;
    const auto props2 = gipa ? reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(gipa(instance, "vkGetPhysicalDeviceProperties2")) : nullptr;
    if (props2 && phys) props2(phys, &p2);
    g_render_minor.store(drm.hasRender ? static_cast<int>(drm.renderMinor) : -1, std::memory_order_relaxed);
    host_log("pe_loader: %d of %d Vulkan functions the DLLs use are on this device (render node %d)", found, static_cast<int>(kVkCount),
             g_render_minor.load(std::memory_order_relaxed));
}

PFN_vkGetDeviceProcAddr device_proc_addr_for_dlls() { return reinterpret_cast<PFN_vkGetDeviceProcAddr>(&vk_GetDeviceProcAddr); }

bool run(void (*fn)(void*), void* user) {
    if (g_failed.load()) return false;
    std::jmp_buf guard;
    std::jmp_buf* outer = t_guard;
    const int depth = t_depth;
#if defined(__linux__)
    const std::uint64_t gs = get_gs();
#endif
    if (setjmp(guard)) {
        // Back from fatal(): this thread's GS and depth as they were.
        t_guard = outer;
        t_depth = depth;
#if defined(__linux__)
        set_gs(gs);
#endif
        if (outer) std::longjmp(*outer, 1);  // (a nested run: out to the outermost)
        return false;
    }
    t_guard = &guard;
    {
        Enter in;
        fn(user);
    }
    t_guard = outer;
    return true;
}

bool failed() { return g_failed.load(); }

std::string failure() {
    std::lock_guard<std::mutex> lk(g_failure_mu);
    return g_failure;
}

}  // namespace pe

#endif
