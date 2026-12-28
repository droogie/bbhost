#include "engine/frame_pool.h"
#include "engine/graphics_patch.h"
#include "engine/key_prompts.h"
#include "engine/light_angles.h"
#include "engine/texture_mods.h"
#include "decomp/decomp.h"
#include "engine/mouse_camera.h"
#include "core/config.h"
#include "core/config_move.h"
#include "core/host_clock.h"
#include "core/portable.h"
#include "core/thunk.h"
#include "core/elf.h"
#include "core/imports.h"
#include "core/legacy_cpu.h"
#include "core/start_hooks.h"
#include "core/win_watch.h"
#include "core/write_watch.h"
#include "core/access_watch.h"
#include "engine/addr.h"
#include "engine/guest.h"
#include "engine/np_test.h"
#include "engine/gx_resources.h"
#include "engine/params.h"
#include "engine/facegen_jobs.h"
#include "engine/nav_faces.h"
#include "engine/fmod_ring.h"
#include "engine/sf_text_layout.h"
#include "engine/sf_heap_probe.h"
#include "guest_abi.h"
#include "hle/fs.h"
#include "hle/guest_console.h"
#include "core/mods.h"
#include "hle/hle.h"
#include "hle/modules.h"
#include "host/pace_trace.h"
#include "host/discord_presence.h"
#include "host/gpu.h"
#include "host/options.h"
#include "host/updater.h"
#if defined(BBHOST_HAVE_SDL3)
#include "host/launcher.h"
#include "host/shader_compile.h"
#include "host/plugin_ui.h"
#endif
#include "host/settings.h"
#include "engine/debug_menu.h"
#include "host/plugin_calls.h"
#include "host/script_hooks.h"
#include "host/plugins.h"
#include "host/sampler.h"
#include "host/audio.h"
#include "host/box_lines.h"
#include "host/foreign_hooks.h"
#include "host/frame_stats.h"
#include "host/perf_meter.h"
#include "host/win_crash.h"
#include "host/window.h"
#include "log.h"

#include "bbhost_version.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <cwchar>
#include <stdexcept>
#include <thread>
#include <string>
#include <vector>

#include <cpuid.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <tlhelp32.h>
#include <io.h>
#else
#include <csignal>
#include <signal.h>
#include <ucontext.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <dlfcn.h>
#include <link.h>
#endif

void exit_reports();  // the reports a run prints when ended from outside (below)
[[noreturn]] void device_lost_exit(bool windowed);  // the GPU is gone: tell the player, end (below)

namespace {
// The exit's steps, for the watchdog (host/sampler.h sampler_note_exit): one
// line when a step stands still 4 s, every thread's stack past 30 s. On the
// window's thread (g_exit_pumps set there) the window is pumped between them,
// so a long exit reads "Not Responding" only while one step is stuck.
std::atomic<bool> g_exit_pumps{false};
std::atomic<const char*> g_exit_at{nullptr};  // the exit's step now, for its deadline's line
void exit_step(const char* step) {
    g_exit_at.store(step, std::memory_order_relaxed);
    sampler_note_exit(step);
    if (g_exit_pumps.load(std::memory_order_relaxed)) {
        sampler_note_pump();
        host_window_pump();
    }
}

// Ended from outside - SIGTERM (`timeout`, a harness, the desktop or Steam stopping the game), Ctrl-C, a terminal or a
// console closed: once the game runs (g_end_taken), the window's thread ends the run as it does for a closed window, so
// that a save being written finishes and what was compiled since the last periodic write is kept (on_term).
std::atomic<bool> g_end_asked{false}, g_end_taken{false};

// Saves first: an exit waits while the game has a save mounted for writing
// (its threads keep running, so the write ends), up to 30 s - a mount still
// open then is a save thread stuck itself. Nothing here waits on the
// renderer, the GPU or the driver. `pump`: on the window's thread, its
// messages go on being read (exit_step).
void exit_wait_for_saves(bool pump) {
    for (int i = 0; i < 300 && hle_save_writable_mounts() > 0; ++i) {
        if (pump) exit_step("waiting for a save to be written");
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (hle_save_writable_mounts() > 0) host_log("exit: a save still mounted for writing after 30 s; ending without waiting more");
}

// The exit's deadline. A present stuck in the graphics driver holds the
// renderer's lock, the presenting thread and the driver's own lock for good
// (a freeze on a laptop, 11-10: AMD's frame generation presenter inside
// NVIDIA's present), and the exit's later steps wait on one of them - the
// pipeline cache's save (the driver), the reports (the renderer's lock), the
// window's end (the presenting thread, AMD's swapchain, the device). Past
// `seconds` the rest is skipped: a helper waits for saves once more and ends
// the process. What a skip loses: the pipeline cache since its last periodic
// save (written whole or not at all), the reports, the window's orderly end.
void exit_deadline(int code, double seconds) {
    std::thread([code, seconds] {
        std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
        const char* at = g_exit_at.load(std::memory_order_relaxed);
        host_log("exit: not done %.0f s on, at %s - the rest skipped (the renderer, the GPU or the driver is stuck), saves first, then the end",
                 seconds, at ? at : "its start");
        exit_wait_for_saves(false);
        host_end_process(code);
    }).detach();
}

// BBHOST_TEST_EXIT_STALL=1 (a test switch): the exit's start takes the
// renderer's lock on a thread of its own and keeps it - as a present stuck in
// the driver does - so the deadline has steps to skip.
void exit_test_stall() {
    if (!std::getenv("BBHOST_TEST_EXIT_STALL")) return;
    host_log("exit: BBHOST_TEST_EXIT_STALL - the renderer's lock taken for good (a test switch)");
    std::thread([] {
        host_gpu_lock();
        for (;;) std::this_thread::sleep_for(std::chrono::hours(1));
    }).detach();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
}
}  // namespace

namespace {

struct GuestLaunch {
    GuestStart fn = nullptr;
    void* argv = nullptr;
};

#if defined(_WIN32)
DWORD WINAPI guest_main_thread(void* p) {
    auto* g = static_cast<GuestLaunch*>(p);
    sampler_note_main_thread();
    frame_stats_mark_main_thread();
    perf_meter_note_main_thread();
    host_thread_set_name("main");  // Windows threads inherit no name, unlike Linux comm
    host_thread_place(HostThreadRole::GameMain, "main");  // a core of its own where the CPU has them to spare (core/host_clock.h)
    void* tcb = hle_thread_enter_guest();  // the TCB in this thread's TLS slot, which the rewritten fs:[0] reads
    g->fn(g->argv, nullptr);
    hle_thread_leave_guest(tcb);
    return 0;
}
#else
void* guest_main_thread(void* p) {
    auto* g = static_cast<GuestLaunch*>(p);
    sampler_note_main_thread();  // not renamed: the guest threads it creates would inherit the name
    frame_stats_mark_main_thread();
    perf_meter_note_main_thread();
    void* tcb = hle_thread_enter_guest();
    g->fn(g->argv, nullptr);
    hle_thread_leave_guest(tcb);
    return nullptr;
}
#endif

// Boot thread: GX walk leaks ~8 bytes/node and visits millions of nodes.
constexpr std::size_t kGuestMainStack = 128ull * 1024 * 1024;

#if defined(BBHOST_PGO_GENERATE)
extern "C" int __llvm_profile_write_file(void);
#endif
// An instrumented build's profile (BBHOST_PGO=generate), which the profile
// runtime writes at exit - and the ends below skip the exit handlers.
#if defined(_WIN32)
// An earlier bbhost.exe stuck for good: a present that never came back out of
// the graphics driver keeps its process from ending - one thread left in a
// kernel wait, and the guest's memory, which the driver keeps locked while it
// is imported, held until Windows restarts (End task cannot end it). Told at
// start in the log and in a box nothing waits on. A working copy - a test's
// second game, co-op on one machine - has a hundred threads and is left alone:
// only one with at most 2 threads and 1 GiB or more in use counts.
// BBHOST_TEST_STUCK_WARNING=1 (a test switch) counts this process as one.
void warn_stuck_instances() {
    using MemInfo = BOOL(WINAPI*)(HANDLE, PPROCESS_MEMORY_COUNTERS, DWORD);
    const auto mem_info = reinterpret_cast<MemInfo>(
        reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "K32GetProcessMemoryInfo")));
    const bool test = std::getenv("BBHOST_TEST_STUCK_WARNING") != nullptr;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (!mem_info || snap == INVALID_HANDLE_VALUE) return;
    PROCESSENTRY32W pe{};
    pe.dwSize = sizeof(pe);
    const DWORD self = GetCurrentProcessId();
    int stuck = 0;
    double gib_all = 0.0;
    for (BOOL ok = Process32FirstW(snap, &pe); ok; ok = Process32NextW(snap, &pe)) {
        const bool me = pe.th32ProcessID == self;
        if (_wcsicmp(pe.szExeFile, L"bbhost.exe") != 0 || (me && !test) || (!me && pe.cntThreads > 2)) continue;
        HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, FALSE, pe.th32ProcessID);
        if (!h) continue;
        PROCESS_MEMORY_COUNTERS pmc{};
        pmc.cb = sizeof(pmc);
        const bool got = mem_info(h, &pmc, sizeof(pmc)) != FALSE;
        CloseHandle(h);
        if (!got || (!me && pmc.WorkingSetSize < (1ull << 30))) continue;
        const double gib = static_cast<double>(pmc.WorkingSetSize) / static_cast<double>(1ull << 30);
        host_log("start: an earlier bbhost.exe (PID %lu, %lu thread%s, %.1f GiB) is stuck in the graphics driver; Windows frees its "
                 "memory only when it restarts%s",
                 static_cast<unsigned long>(pe.th32ProcessID), static_cast<unsigned long>(pe.cntThreads), pe.cntThreads == 1 ? "" : "s", gib,
                 me ? " (BBHOST_TEST_STUCK_WARNING: this one)" : "");
        ++stuck;
        gib_all += gib;
    }
    CloseHandle(snap);
    if (!stuck) return;
    static wchar_t text[512];
    std::swprintf(text, sizeof(text) / sizeof(text[0]),
                  L"%ls still in memory, stuck in the graphics driver, and holding %.1f GB. It cannot be ended from Task Manager: "
                  L"Windows frees that memory when it restarts.\n\nThis game goes on; restart Windows when it suits you.",
                  stuck == 1 ? L"An earlier bbhost is" : L"Earlier bbhosts are", gib_all);
    std::thread([] { MessageBoxW(nullptr, text, L"bbhost", MB_OK | MB_ICONWARNING); }).detach();
}
#endif

void write_pgo_profile() {
#if defined(BBHOST_PGO_GENERATE)
    host_log("pgo: profile %s", __llvm_profile_write_file() == 0 ? "written" : "not written");
#endif
}

// Runs the guest on its own thread; the caller pumps the window until the
// guest returns or the user closes the window.
void run_guest_start(GuestStart fn, void* argv, bool windowed) {
    static GuestLaunch gl;
    gl = GuestLaunch{fn, argv};
    static const std::uint64_t exit_flip = [] {
        const char* e = std::getenv("BBHOST_EXIT_FLIP");
        return e ? std::strtoull(e, nullptr, 10) : 0ull;
    }();
    // BBHOST_EXIT_SECONDS=N: as BBHOST_EXIT_FLIP, after N seconds of the run
    // (an uncapped benchmark's flips come at any rate).
    static const double exit_seconds = [] {
        const char* e = std::getenv("BBHOST_EXIT_SECONDS");
        return e ? std::strtod(e, nullptr) : 0.0;
    }();
    static const auto run_start = std::chrono::steady_clock::now();
    g_end_taken.store(true);
    static const std::uint64_t fault_flip = [] {
        const char* e = std::getenv("BBHOST_FAULT_AT_FLIP");
        return e ? std::strtoull(e, nullptr, 10) : 0ull;
    }();
    auto pump_until_done = [&](auto is_done) {
        while (!is_done()) {
            if (host_gpu_device_lost()) device_lost_exit(windowed);
            if (windowed) sampler_note_pump();  // the watchdog's "Not Responding" stacks (host/sampler.h)
            if (windowed && !host_window_pump()) {
                host_log("window closed");
                exit_wait_for_saves(true);
                exit_deadline(0, 15.0);
                exit_test_stall();
                exit_step("perf_meter_exit (the window closed)");
                perf_meter_exit();
                exit_step("saving the pipeline cache (the window closed)");
                host_gpu_save_pipeline_cache_at_exit();
                exit_step("hle_kernel_memory_report (the window closed)");
                hle_kernel_memory_report();
                exit_step("host_window_stop (the window closed)");
                host_window_stop();
                exit_step("write_pgo_profile (the window closed)");
                write_pgo_profile();
                host_end_process(0);
            }
            if (fault_flip && hle_video_flip_count() >= fault_flip) {
                // BBHOST_FAULT_AT_FLIP: a deliberate null write on this thread,
                // to see the crash report and the exit code (Windows: the
                // vectored handler, the filter, exit 139). BBHOST_FAULT_KIND=
                // abort, terminate (an exception nothing catches) or invalid (a
                // C runtime call given a null stream) instead: the ends that
                // bypass those handlers (Windows: win_crash's, exit 134).
                static const char* const kind = std::getenv("BBHOST_FAULT_KIND");
                host_log("fault: %s at flip %llu (BBHOST_FAULT_AT_FLIP)", kind ? kind : "writing to address 0",
                         static_cast<unsigned long long>(fault_flip));
                if (kind && !std::strcmp(kind, "abort")) std::abort();
                if (kind && !std::strcmp(kind, "terminate")) std::thread([] { throw std::runtime_error("BBHOST_FAULT_KIND=terminate"); }).join();
                if (kind && !std::strcmp(kind, "invalid")) std::fclose(static_cast<FILE*>(nullptr));
                *static_cast<volatile int*>(nullptr) = 1;
            }
            const bool asked = g_end_asked.load();
            if (asked || (exit_flip && hle_video_flip_count() >= exit_flip) ||
                (exit_seconds > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count() >= exit_seconds) ||
                hle_video_test_exit_requested()) {
                // The guest keeps running while this prints; the window is
                // not stopped (that waits for the GPU lock the command
                // processor may hold), the process just ends.
                if (asked) host_log("exit: asked to end, by a signal or a closed console");
                else host_log("exit: flip %llu reached (BBHOST_EXIT_FLIP)", static_cast<unsigned long long>(exit_flip));
#if !defined(_WIN32)
                ::alarm(0);  // (on_term's: this thread has it in hand)
#endif
                g_exit_pumps.store(windowed);
                exit_wait_for_saves(windowed);
                exit_deadline(0, 30.0);
                exit_test_stall();
                exit_reports();
                // The cache save takes the GPU lock, which the command
                // processor (still running) may hold for good: a helper
                // thread saves and the exit waits for it a bounded time.
                static std::atomic<bool> saved{false};
                std::thread([] {
                    host_gpu_save_pipeline_cache_at_exit();
                    saved.store(true);
                }).detach();
                for (int i = 0; i < 100 && !saved.load(); ++i) {
                    exit_step("waiting for the pipeline cache's save");
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
                if (!saved.load()) host_log("exit: the pipeline cache save did not finish in 5 s; leaving without it");
                exit_step("write_pgo_profile");
                write_pgo_profile();
                host_end_process(0);
            }
            // The window's input and events every 4 ms, on the high-resolution
            // timer: sleep_for is winpthreads' Sleep on Windows, a 15.6 ms
            // step whenever the timer resolution is not raised (before the
            // first host_sleep_us used to raise it, or a hidden window on
            // Windows 11 without the power-throttling opt-out).
            host_sleep_us(windowed ? 4000 : 50000);
        }
    };
#if defined(_WIN32)
    // The whole stack committed, not only reserved. Windows commits a thread's
    // stack a page at a time, through a guard page that code must touch in
    // order (compilers for Windows probe large frames); the eboot was built
    // for a system that maps stacks whole and does not probe. Its GX setup
    // (sub_25676c0) opens a 46 KB frame and writes the bottom of it first:
    // past the guard page, into reserved memory, a fault the system cannot
    // even deliver - the stack it would write the exception to is that same
    // memory - so the process ended with 0xc0000005 and no handler ran. Every
    // run on a Windows 11 laptop did, at the same point; wine maps its
    // stacks whole. (The guest's other threads are winpthreads', which
    // commit what they are given.)
    HANDLE th = CreateThread(nullptr, kGuestMainStack, guest_main_thread, &gl, 0, nullptr);
    if (!th) {
        host_log("guest main thread: CreateThread with a %zu MiB stack failed (error %lu); running on this thread",
                 kGuestMainStack >> 20, static_cast<unsigned long>(GetLastError()));
        fn(argv, nullptr);
        return;
    }
    pump_until_done([&] { return WaitForSingleObject(th, 0) == WAIT_OBJECT_0; });
    CloseHandle(th);
#else
    const std::size_t guard = 0x1000;
    const std::size_t total = kGuestMainStack + guard;
    void* map = mmap(nullptr, total, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (map == MAP_FAILED) {
        host_log("guest stack mmap 0x%zx failed", total);
        fn(argv, nullptr);
        return;
    }
    void* stack = static_cast<std::uint8_t*>(map) + guard;
    if (mprotect(stack, kGuestMainStack, PROT_READ | PROT_WRITE) != 0) {
        host_log("guest stack mprotect failed");
        munmap(map, total);
        fn(argv, nullptr);
        return;
    }
    hle_set_guest_stack(stack, kGuestMainStack);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstack(&attr, stack, kGuestMainStack);
    pthread_t th;
    if (pthread_create(&th, &attr, guest_main_thread, &gl) != 0) {
        pthread_attr_destroy(&attr);
        munmap(map, total);
        fn(argv, nullptr);
        return;
    }
    pthread_attr_destroy(&attr);
    std::atomic<bool> done{false};
    std::thread joiner([&] {
        pthread_join(th, nullptr);
        done = true;
    });
    pump_until_done([&] { return done.load(); });
    joiner.join();
    munmap(map, total);
#endif
}

// The processor, for reports from other machines: its name, and its family,
// model and stepping as CPUID gives them, and whether it mixes core types.
void log_cpu() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    char brand[49] = {};
    if (__get_cpuid(0x80000000u, &a, &b, &c, &d) && a >= 0x80000004u) {
        for (unsigned i = 0; i < 3; ++i) {
            __get_cpuid(0x80000002u + i, &a, &b, &c, &d);
            const unsigned regs[4] = {a, b, c, d};
            std::memcpy(brand + 16 * i, regs, sizeof(regs));
        }
    }
    const char* name = brand;
    while (*name == ' ') ++name;
    unsigned family = 0, model = 0, stepping = 0;
    if (__get_cpuid(1, &a, &b, &c, &d)) {
        stepping = a & 0xf;
        family = (a >> 8) & 0xf;
        model = (a >> 4) & 0xf;
        if (family == 0xf) family += (a >> 20) & 0xff;
        if (family == 0x6 || family >= 0xf) model |= ((a >> 16) & 0xf) << 4;
    }
    const bool hybrid = __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((d >> 15) & 1);
    host_log("cpu: %s (family 0x%x, model 0x%x, stepping %u%s), %u threads", *name ? name : "unknown", family, model, stepping,
             hybrid ? ", hybrid" : "", std::thread::hardware_concurrency());
}

// What the player has to read before bbhost ends, in a box on a thread of its
// own: the exit goes on after two minutes even if nobody closes it - three
// seconds in a `test`, where nobody is there to.
void tell_player(const char* title, const std::string& text, bool test) {
    static std::atomic<bool> closed{false};
    static std::string head, box;
    head = title;
    box = box_lines::cut(text);
    std::thread([] {
        host_window_error_box(head.c_str(), box.c_str());
        closed.store(true);
    }).detach();
    const int ticks = test ? 30 : 1200;
    g_exit_pumps.store(true);  // the game's window answers while the box is up
    for (int i = 0; i < ticks && !closed.load(); ++i) {
        exit_step("showing the player a message");
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}
}  // namespace

// The reports a run prints when it is ended from outside: SIGTERM from
// `timeout` on Linux, the console's close/Ctrl-C on Windows, and the flip
// BBHOST_EXIT_FLIP names on both (the run ends itself, with the reports, on
// a platform where the outside signal cannot reach it: `timeout` under wine).
// The GPU device was lost (gpu.cpp device_lost_locked): the game would go on
// - its logic and its sound need no GPU - behind a window nothing draws to
// again, which Windows paints white. The sound stops, the player is told why
// (and about the hooks that commonly cause it), and bbhost ends with exit
// code 3 once no save is being written.
void device_lost_exit(bool windowed) {
    host_log("exit: the GPU device is lost; bbhost ends (exit code 3)");
    host_audio_pause_all();
    // A shorter wait for the box under BBHOST_TEST_DEVICE_LOST, which harnesses
    // set with nobody there to close it.
    const bool test = std::getenv("BBHOST_TEST_DEVICE_LOST") != nullptr;
    if (windowed) {
        std::string text =
            "The graphics card stopped responding and the system reset it, so the game cannot draw anything more and "
            "bbhost has to close.\n\n";
        if (host_foreign_hooks_obs()) {
            text += "OBS's game capture is hooked into bbhost (graphics-hook64.dll), a common cause of this. Try again with "
                    "obs_capture = \"off\" under [video] in bbhost.toml (OBS's Window Capture still records bbhost), or set "
                    "DISABLE_VULKAN_OBS_CAPTURE=1 before starting it.\n\n";
        } else if (const std::string hooks = host_foreign_hooks(); !hooks.empty()) {
            text += "Hooked into bbhost: " + hooks + ". Overlays like these can cause this; try again without them.\n\n";
        }
        text += "Loading screens record where the GPU was, so if it happens again in one, the log says more. Please send the log "
                "(run-bbhost.bat writes it to the logs folder).";
        tell_player("bbhost: the graphics card stopped responding", text, test);
    }
    // A save being written finishes first.
    exit_wait_for_saves(windowed);
    exit_deadline(3, 20.0);
    exit_test_stall();
    exit_reports();
    // The pipelines built so far, for a quicker next start: the save takes the
    // GPU lock a stuck thread may hold, so a helper does it, waited for 5 s.
    static std::atomic<bool> saved{false};
    std::thread([] {
        host_gpu_save_pipeline_cache_at_exit();
        saved.store(true);
    }).detach();
    for (int i = 0; i < 100 && !saved.load(); ++i) {
        exit_step("waiting for the pipeline cache's save");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    host_end_process(3);
}

void exit_reports() {
    // Each report a step (exit_step): named for the watchdog, the window pumped
    // between them on its thread.
    exit_step("perf_meter_exit");
    perf_meter_exit();
    pace_trace::report();  // BBHOST_PACE_TRACE
    exit_step("hle_gx_scaleform_report");
    hle_gx_scaleform_report();
    exit_step("hle_gnm_cp_report");
    hle_gnm_cp_report();
    exit_step("gx_resources_report");
    gx_resources_report();
    exit_step("params_report");
    params_report();
    exit_step("hle_bp_report");
    hle_bp_report();
    exit_step("legacy_cpu_verify");
    legacy_cpu_verify("at exit");
    exit_step("hle_watch_report");
    hle_watch_report();
    exit_step("hle_kernel_memory_report");
    hle_kernel_memory_report();
    exit_step("frame_pool_report");
    frame_pool_report();
    light_angles_report();
    exit_step("key_prompts_report");
    key_prompts_report();
    exit_step("decomp_report");
    decomp_report();
    exit_step("script_hooks_report");
    script_hooks::report();
    exit_step("mouse_camera_report");
    mouse_camera_report();
    exit_step("fmod_ring_report");
    fmod_ring_report();
    facegen_jobs_report();
    nav_faces_report();
    exit_step("sf_text_layout_report");
    sf_text_layout_report();
    exit_step("the game's prints");
    bb::guest_console::flush_all();
    exit_step("the reports written");
}

#if !defined(_WIN32)
// SIGTERM lands on whichever thread the kernel picks, often a guest thread
// running guest code with the guest's FS - where libc's thread state (errno,
// the stack guard, its locks' owner) is not glibc's. So the first is only noted
// (no call of libc's here) and the window's thread ends the run. One that comes
// before there is a game to end, or that thread not taking it within ten seconds,
// ends it here, with the reports alone. They crashed in snprintf or write under
// the guest's FS, and the run dumped core on its way out (two in ~40 soaks, both
// with a guest thread inside a memcpy): back to the host's FS first, as the crash
// handler does; this frame reads no guard, since it starts under the guest's FS.
__attribute__((no_stack_protector)) void on_term(int sig) {
    if (sig != SIGALRM && g_end_taken.load()) {
        if (!g_end_asked.exchange(true)) {
            long r = SYS_alarm;
            asm volatile("syscall" : "+a"(r) : "D"(10L) : "rcx", "r11", "memory");
        } else if (sig == SIGINT) {
            _exit(130);  // (Ctrl-C again: at once)
        }
        return;
    }
    hle_fs_host();
    exit_reports();
    _exit(0);
}
#else
// On a thread of the system's own. A closed console ends the process as this returns, or some five seconds on.
BOOL WINAPI on_console_ctrl(DWORD) {
    if (g_end_taken.load() && !g_end_asked.exchange(true)) Sleep(10000);  // (the window's thread ends the process)
    exit_reports();
    host_end_process(0);
    return TRUE;
}
#endif

namespace {
#if defined(_WIN32)
// bbhost.exe is a GUI program: Windows opens no console for it. The log gets
// one only when it is written (host_log_decide) and stderr goes nowhere
// already - a file or a pipe it was started with (run-bbhost.bat, the test
// harnesses), or the terminal it was started from, take the log as they are:
// the terminal it was started from when it has one, else a window of its
// own, as the console program it was had. With Tooling and logging off there
// is no window, and a console made for an earlier decision (the setup window
// can change the setting) is let go.
bool g_log_console = false;  // the console is one this process attached or made
// The log's lines to that console (host_log_detail::g_console_write): a
// console shows the bytes it is given in its own code page, and the log is
// UTF-8, so they go as UTF-16. Pieces of at most 1024 bytes, cut where a
// character starts, on the stack: a crash's report comes through here too.
void console_write(const char* p, std::size_t n) {
    const HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stderr)));
    wchar_t w[1024];
    while (n) {
        std::size_t k = n < 1024 ? n : 1024;
        if (k < n) {
            while (k > 0 && (static_cast<unsigned char>(p[k]) & 0xC0) == 0x80) --k;  // not inside a character
            if (k == 0) k = 1024;  // no character starts in it: not UTF-8, cut anywhere
        }
        const int m = MultiByteToWideChar(CP_UTF8, 0, p, static_cast<int>(k), w, 1024);
        DWORD done = 0;
        if (m > 0) WriteConsoleW(h, w, static_cast<DWORD>(m), &done, nullptr);
        p += k;
        n -= k;
    }
}
// A file or a pipe a standard stream was started with is that stream's
// already; anything else - none, or a handle of a console this process is
// not attached to - is not.
bool std_handle_is_file_or_pipe(DWORD which) {
    const HANDLE h = GetStdHandle(which);
    const DWORD type = h && h != INVALID_HANDLE_VALUE ? GetFileType(h) : FILE_TYPE_UNKNOWN;
    return type == FILE_TYPE_DISK || type == FILE_TYPE_PIPE;
}
void log_console(bool on) {
    // stdout goes to the console only when it was started with nowhere of
    // its own. The setup window's "Compile shaders now" child prints its
    // progress to a pipe the window reads (host/shader_compile.h): reopening
    // stdout closed that pipe, and the window heard nothing more of the
    // compile. Decided once, before a console's handles can replace the
    // standard ones; a stdout kept is never reopened, so it stays right.
    static const bool stdout_own = std_handle_is_file_or_pipe(STD_OUTPUT_HANDLE);
    if (on) {
        if (g_log_console) return;
        if (std_handle_is_file_or_pipe(STD_ERROR_HANDLE)) return;
        if (!AttachConsole(ATTACH_PARENT_PROCESS) && !AllocConsole()) return;
        g_log_console = true;
        std::FILE* f = nullptr;
        freopen_s(&f, "CONOUT$", "w", stderr);
        if (!stdout_own) freopen_s(&f, "CONOUT$", "w", stdout);  // (on_console_ctrl, set at the start, takes this console's close too)
        host_log_detail::g_console_write.store(console_write, std::memory_order_release);
    } else if (g_log_console) {
        host_log_detail::g_console_write.store(nullptr, std::memory_order_release);
        std::fflush(nullptr);
        std::FILE* f = nullptr;
        freopen_s(&f, "NUL", "w", stderr);
        if (!stdout_own) freopen_s(&f, "NUL", "w", stdout);
        FreeConsole();
        g_log_console = false;
    }
}
#endif

// The log on or off for this run: Tooling and logging ([debug] tooling,
// BBHOST_TOOLING), or BBHOST_LOG=1 to keep it whatever that says (a test that
// measures with tooling off and still reads the log).
void decide_log(bool tooling) {
    const char* e = std::getenv("BBHOST_LOG");
    const bool on = tooling || (e && e[0] == '1');
#if defined(_WIN32)
    log_console(on);
#endif
    host_log_decide(on);
}

// A start that cannot go on (a wrong eboot, a hook not in place): its text in
// the log whatever the setting, and on Windows in a message box, as the
// processor check shows its own (core/legacy_cpu.cpp) - a player who started
// bbhost from its icon has no console to read it in. Not for a headless run
// (a harness), which a box would hold.
void start_failure(const std::string& text, bool headless) {
    decide_log(true);
    host_log_detail::write_raw(text.data(), text.size());  // as the log goes: UTF-16 to a console
    std::fflush(nullptr);
#if defined(_WIN32)
    if (headless) return;
    const int n = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    std::wstring w(static_cast<std::size_t>(n > 0 ? n : 0), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), w.data(), n);
    MessageBoxW(nullptr, w.c_str(), L"bbhost", MB_OK | MB_ICONERROR);
#endif
}

// A window that no picture will ever come to: no graphics card, or one that did
// not start (host/gpu_search.h). The game would run behind it, heard and not
// seen, so the player is told why and bbhost ends before the game has begun:
// exit code 5.
[[noreturn]] void no_picture_exit(const std::string& text) {
    decide_log(true);  // its text in the log whatever the setting, as start_failure's
    host_log("exit: no picture for the window; bbhost ends (exit code 5):\n%s", text.c_str());
    tell_player("bbhost cannot draw the game", text, std::getenv("BBHOST_TEST_NO_DEVICE") || std::getenv("BBHOST_TEST_DEVICE_FAIL"));
    host_end_process(5);
}
}  // namespace

#if !defined(_WIN32)

// --- debug soft-watchpoint (BBHOST_WATCH_FILL) ---------------------------
namespace {
std::atomic<std::uint64_t> g_wp_page{0}, g_wp_lo{0}, g_wp_hi{0};
std::atomic<bool> g_wp_armed{false};
std::atomic<int> g_wp_prot{PROT_READ};  // PROT_NONE when reads are watched too
std::atomic<int> g_wp_faults{0}, g_wp_n{0};
struct WpHit { std::uint64_t rip, addr, r13, r12, src_val, rsi, rdi; std::uint32_t src_ctx[8]; };
WpHit g_wp_ring[64];
std::uint64_t g_wp_stack[256];
std::atomic<int> g_wp_stack_n{0};
std::atomic<unsigned> g_wp_mxcsr{0xffffffff}, g_wp_cwd{0};
constexpr int kWpCap = 64;
constexpr int kWpFaultLimit = 100000;
}

namespace {
std::atomic<std::uint64_t> g_bp_va{0}, g_bp_rdx{0};
std::atomic<unsigned> g_bp_orig{0};
std::atomic<bool> g_bp_armed{false}, g_bp_rearm{false};
std::atomic<int> g_bp_hits{0};
constexpr int kBpCap = 8;
float g_bp_mat[kBpCap][8];
float g_bp_mat2[kBpCap][8];
std::uint64_t g_bp_rdx_raw[kBpCap];
std::uint64_t g_bp_ptr[kBpCap];
std::uint64_t g_bp_ret[kBpCap], g_bp_rdi[kBpCap], g_bp_rsi[kBpCap], g_bp_r8[kBpCap], g_bp_r9[kBpCap];
}

void hle_bp_arm(std::uint64_t va) {
    const std::uint64_t page = va & ~std::uint64_t(0xfff);
    if (mprotect(reinterpret_cast<void*>(static_cast<std::uintptr_t>(page)), 0x2000,
                 PROT_READ | PROT_WRITE | PROT_EXEC) != 0) {
        host_log("bp: mprotect failed for 0x%llx", static_cast<unsigned long long>(va));
        return;
    }
    auto* p = reinterpret_cast<volatile std::uint8_t*>(static_cast<std::uintptr_t>(va));
    g_bp_orig.store(*p);
    g_bp_va.store(va);
    *p = 0xcc;
    g_bp_armed.store(true);
    host_log("bp: int3 armed at 0x%llx (orig byte 0x%02x)", static_cast<unsigned long long>(va),
             g_bp_orig.load());
}

void hle_bp_report() {
    const int n = g_bp_hits.load();
    if (!g_bp_va.load() && n == 0) return;
    host_log("bp: %d hit(s) at 0x%llx", n, static_cast<unsigned long long>(g_bp_va.load()));
    for (int i = 0; i < n && i < kBpCap; ++i) {
        const float* m = g_bp_mat[i];
        // Matrix2x4 rows: [a b .. tx] [c d .. ty]; scale is the 2x2 part.
        host_log("  call[%d] ret=0x%llx arg1=0x%llx arg2=0x%llx arg5=0x%llx arg6=0x%llx", i,
                 static_cast<unsigned long long>(g_bp_ret[i]), static_cast<unsigned long long>(g_bp_rdi[i]),
                 static_cast<unsigned long long>(g_bp_rsi[i]), static_cast<unsigned long long>(g_bp_r8[i]),
                 static_cast<unsigned long long>(g_bp_r9[i]));
        host_log("  obj[%d] [R8+0x60] = [%g %g %g %g] [%g %g %g %g]", i,
                 g_bp_mat2[i][0], g_bp_mat2[i][1], g_bp_mat2[i][2], g_bp_mat2[i][3],
                 g_bp_mat2[i][4], g_bp_mat2[i][5], g_bp_mat2[i][6], g_bp_mat2[i][7]);
        host_log("  arg3[%d] @0x%llx = [%g %g %g %g] [%g %g %g %g]  |col0|=%g |col1|=%g", i,
                 static_cast<unsigned long long>(g_bp_ptr[i]), m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7],
                 std::sqrt(m[0] * m[0] + m[4] * m[4]), std::sqrt(m[1] * m[1] + m[5] * m[5]));
    }
}

void hle_watch_arm(std::uint64_t lo, std::uint64_t hi) {
    g_wp_lo.store(lo);
    g_wp_hi.store(hi);
    g_wp_n.store(0);
    g_wp_faults.store(0);
    const std::uint64_t page = lo & ~std::uint64_t(0xfff);
    g_wp_page.store(page);
    g_wp_armed.store(true);
    mprotect(reinterpret_cast<void*>(static_cast<std::uintptr_t>(page)), 0x1000, g_wp_prot.load());
    host_log("watch: armed [0x%llx,0x%llx) page 0x%llx%s", static_cast<unsigned long long>(lo),
             static_cast<unsigned long long>(hi), static_cast<unsigned long long>(page),
             g_wp_prot.load() == PROT_NONE ? " (reads too)" : "");
}

// The same watch over reads as well: the page is made inaccessible, so every
// access in [lo, hi) is recorded (as "watch write:" in the report).
void hle_watch_arm_reads(std::uint64_t lo, std::uint64_t hi) {
    g_wp_prot.store(PROT_NONE);
    hle_watch_arm(lo, hi);
}

void hle_watch_report() {
    const int n = g_wp_n.load();
    host_log("watch: %d in-range writes recorded, %d total faults on page 0x%llx; guest MXCSR=0x%04x cwd=0x%04x",
             n, g_wp_faults.load(), static_cast<unsigned long long>(g_wp_page.load()),
             g_wp_mxcsr.load(), g_wp_cwd.load());
    const int sn = g_wp_stack_n.load();
    if (sn) {
        host_log("watch: call-stack candidate return addresses (guest code 0x400000..0x5ad30f4):");
        for (int k = 0; k < sn; ++k) {
            const std::uint64_t v = g_wp_stack[k];
            if (v >= 0x400000 && v <= 0x5ad30f4)
                host_log("  stack[+0x%x] = 0x%llx", k * 8, static_cast<unsigned long long>(v));
        }
    }
    for (int i = 0; i < n && i < kWpCap; ++i) {
        host_log("  watch write: rip=0x%llx dst=0x%llx rsi=0x%llx rdi=0x%llx src(r13)=0x%llx srcbase=0x%llx ctx: %08x %08x %08x %08x %08x %08x %08x %08x",
                 static_cast<unsigned long long>(g_wp_ring[i].rip), static_cast<unsigned long long>(g_wp_ring[i].addr),
                 static_cast<unsigned long long>(g_wp_ring[i].rsi), static_cast<unsigned long long>(g_wp_ring[i].rdi),
                 static_cast<unsigned long long>(g_wp_ring[i].r13), static_cast<unsigned long long>(g_wp_ring[i].r13 & ~std::uint64_t(0x1f)),
                 g_wp_ring[i].src_ctx[0], g_wp_ring[i].src_ctx[1], g_wp_ring[i].src_ctx[2], g_wp_ring[i].src_ctx[3],
                 g_wp_ring[i].src_ctx[4], g_wp_ring[i].src_ctx[5], g_wp_ring[i].src_ctx[6], g_wp_ring[i].src_ctx[7]);
    }
}

// SIGTRAP: single-step landing after we allowed an out-of-range write; re-arm.
void on_trap(int sig, siginfo_t*, void* ctx) {
    if (access_watch_on_trap(ctx)) return;  // a watched page's single step (core/access_watch.h)
    if (legacy_cpu_on_sigtrap(ctx)) return;  // a branch into a rewritten site's int3s (core/legacy_cpu.h)
    auto* uc = static_cast<ucontext_t*>(ctx);
    const std::uint64_t bp = g_bp_va.load();
    if (bp) {
        const std::uint64_t rip = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RIP]);
        auto* bpp = reinterpret_cast<volatile std::uint8_t*>(static_cast<std::uintptr_t>(bp));
        if (g_bp_armed.load() && rip == bp + 1) {
            // int3 hit: capture arg3 (RDX) and the Matrix2x4 it points at.
            const std::uint64_t rdx = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RDX]);
            const int i = g_bp_hits.fetch_add(1);
            if (i < kBpCap) {
                g_bp_ptr[i] = rdx;
                const std::uint64_t rsp = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RSP]);
                g_bp_ret[i] = *reinterpret_cast<const volatile std::uint64_t*>(static_cast<std::uintptr_t>(rsp));
                g_bp_rdi[i] = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RDI]);
                g_bp_rsi[i] = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RSI]);
                g_bp_r8[i]  = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_R8]);
                g_bp_r9[i]  = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_R9]);
                g_bp_rdx_raw[i] = rdx;
                // Also snapshot [R8 + 0x60] as a Matrix2x4: for sub_4b7ab0 that is
                // the object field the packing matrix is copied from.
                const std::uint64_t r8 = g_bp_r8[i];
                for (int k = 0; k < 8; ++k) g_bp_mat2[i][k] = 0.0f;
                if (r8 > 0x10000) {
                    const auto* m2 = reinterpret_cast<const volatile float*>(static_cast<std::uintptr_t>(r8 + 0x60));
                    for (int k = 0; k < 8; ++k) g_bp_mat2[i][k] = m2[k];
                }
                if (rdx) {
                    const auto* m = reinterpret_cast<const volatile float*>(static_cast<std::uintptr_t>(rdx));
                    for (int k = 0; k < 8; ++k) g_bp_mat[i][k] = m[k];
                }
            }
            g_bp_rdx.store(rdx);
            *bpp = static_cast<std::uint8_t>(g_bp_orig.load());   // restore
            uc->uc_mcontext.gregs[REG_RIP] = static_cast<greg_t>(bp);  // re-run the real insn
            g_bp_armed.store(false);
            if (i + 1 < kBpCap) {
                g_bp_rearm.store(true);
                uc->uc_mcontext.gregs[REG_EFL] |= std::uint64_t(0x100);  // step, then re-arm
            }
            return;
        }
        if (g_bp_rearm.load()) {
            *bpp = 0xcc;
            g_bp_armed.store(true);
            g_bp_rearm.store(false);
            uc->uc_mcontext.gregs[REG_EFL] &= ~std::uint64_t(0x100);
            return;
        }
    }
    const std::uint64_t page = g_wp_page.load();
    if (g_wp_armed.load() && page) {
        mprotect(reinterpret_cast<void*>(static_cast<std::uintptr_t>(page)), 0x1000, g_wp_prot.load());
        uc->uc_mcontext.gregs[REG_EFL] &= ~std::uint64_t(0x100);
        return;
    }
    std::signal(sig, SIG_DFL);
    raise(sig);
}

// On a fault, print where and what the command processor wrote recently,
// then re-raise so the core dump still happens.
void on_segv(int sig, siginfo_t* info, void* ctx) {
    auto* uc = static_cast<ucontext_t*>(ctx);
    if (g_wp_armed.load()) {
        const std::uint64_t fa = reinterpret_cast<std::uint64_t>(info->si_addr);
        const std::uint64_t page = g_wp_page.load();
        if (page && (fa & ~std::uint64_t(0xfff)) == page) {
            // Let the write through, then decide whether to keep watching.
            mprotect(reinterpret_cast<void*>(static_cast<std::uintptr_t>(page)), 0x1000, PROT_READ | PROT_WRITE);
            g_wp_faults.fetch_add(1);
            if (fa >= g_wp_lo.load() && fa < g_wp_hi.load()) {
                const int i = g_wp_n.fetch_add(1);
                if (i < kWpCap) {
                    g_wp_ring[i].rip = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RIP]);
                    g_wp_ring[i].addr = fa;
                    // sub_4e5c00 keeps the source pointer in r13 and dest in r12.
                    const std::uint64_t r13 = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_R13]);
                    const std::uint64_t r12 = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_R12]);
                    g_wp_ring[i].r13 = r13;
                    g_wp_ring[i].r12 = r12;
                    // r13 was a source pointer only for the write this watch was
                    // built for (BBHOST_WATCH_FILL); nothing is dereferenced here -
                    // this runs with the guest's FS, so no libc either - and a
                    // memcpy's source and destination are kept as rsi and rdi.
                    g_wp_ring[i].src_val = 0;
                    g_wp_ring[i].rsi = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RSI]);
                    g_wp_ring[i].rdi = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RDI]);
                    if (g_wp_stack_n.load() == 0) {
                        // Step 6: capture the guest thread's SSE control word
                        // (MXCSR) - logged later in hle_watch_report (host_log is
                        // not async-signal-safe). Default 0x1f80; FTZ/DAZ or a
                        // non-nearest rounding mode would corrupt tessellation.
                        if (uc->uc_mcontext.fpregs) {
                            g_wp_mxcsr.store(uc->uc_mcontext.fpregs->mxcsr);
                            g_wp_cwd.store(uc->uc_mcontext.fpregs->cwd);
                        }
                        // Only what lies on rsp's own page: a shallow stack
                        // ends before 256 words, and this runs on it.
                        const std::uint64_t rsp = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RSP]);
                        const auto* sp = reinterpret_cast<const volatile std::uint64_t*>(static_cast<std::uintptr_t>(rsp));
                        const int words = static_cast<int>(std::min<std::uint64_t>(256, (((rsp + 0x1000) & ~0xfffull) - rsp) / 8));
                        for (int k = 0; k < words; ++k) g_wp_stack[k] = sp[k];
                        g_wp_stack_n.store(words);
                    }
                }
            }
            if (g_wp_n.load() >= kWpCap || g_wp_faults.load() >= kWpFaultLimit) {
                // Enough samples (or too many faults): stop, leave the page writable.
                g_wp_armed.store(false);
                g_wp_page.store(0);
            } else {
                // Keep watching: single-step past this write, re-arm on SIGTRAP.
                uc->uc_mcontext.gregs[REG_EFL] |= std::uint64_t(0x100);
            }
            return;
        }
    }
    hle_fs_host();  // the faulting thread may be running guest code with guest FS
    sampler_recover();  // a fault in the profiler's unwind drops its sample
    host_read_safe_recover();  // a fault in host_read_safe's copy fails the read
    host_log_force_on();  // a crash is reported with Tooling and logging off too
    const std::uint64_t pc = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RIP]);
    const std::uint64_t addr = reinterpret_cast<std::uint64_t>(info->si_addr);
    host_log("SIGSEGV pc=0x%llx addr=0x%llx (guest pc 0x%llx)", static_cast<unsigned long long>(pc),
             static_cast<unsigned long long>(addr), static_cast<unsigned long long>(legacy_cpu_guest_pc(pc)));
    legacy_cpu_crash_line(pc);
    if (const plugin_calls::In in = plugin_calls::t_in; in.plugin) host_log("  inside plugin %s's %s", in.plugin, in.what);
    host_log("  rax=%llx rdi=%llx rsi=%llx rdx=%llx rcx=%llx r8=%llx r13=%llx r15=%llx rsp=%llx rbp=%llx",
             static_cast<unsigned long long>(uc->uc_mcontext.gregs[REG_RAX]),
             static_cast<unsigned long long>(uc->uc_mcontext.gregs[REG_RDI]),
             static_cast<unsigned long long>(uc->uc_mcontext.gregs[REG_RSI]),
             static_cast<unsigned long long>(uc->uc_mcontext.gregs[REG_RDX]),
             static_cast<unsigned long long>(uc->uc_mcontext.gregs[REG_RCX]),
             static_cast<unsigned long long>(uc->uc_mcontext.gregs[REG_R8]),
             static_cast<unsigned long long>(uc->uc_mcontext.gregs[REG_R13]),
             static_cast<unsigned long long>(uc->uc_mcontext.gregs[REG_R15]),
             static_cast<unsigned long long>(uc->uc_mcontext.gregs[REG_RSP]),
             static_cast<unsigned long long>(uc->uc_mcontext.gregs[REG_RBP]));
    {
        // The GX heap's release pass (0x2aaa860) walks its nodes in r14. When the
        // node is guest memory, show it and every mapping of its physical page:
        // a node whose first word holds another address's value shares memory
        // with that address.
        const std::uint64_t r14 = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_R14]);
        host_log("  r12=%llx r14=%llx rbx=%llx", static_cast<unsigned long long>(uc->uc_mcontext.gregs[REG_R12]),
                 static_cast<unsigned long long>(r14), static_cast<unsigned long long>(uc->uc_mcontext.gregs[REG_RBX]));
        if (r14 && hle_kernel_va_mapped(r14, 48)) {
            const auto* p = reinterpret_cast<const std::uint64_t*>(static_cast<std::uintptr_t>(r14));
            host_log("  r14 %llx: %llx %llx %llx %llx %llx %llx", static_cast<unsigned long long>(r14),
                     static_cast<unsigned long long>(p[0]), static_cast<unsigned long long>(p[1]), static_cast<unsigned long long>(p[2]),
                     static_cast<unsigned long long>(p[3]), static_cast<unsigned long long>(p[4]), static_cast<unsigned long long>(p[5]));
            hle_kernel_mappings_of(r14);
            // Did the command processor write that value, or over this node?
            hle_gnm_find_writes(r14, 48, p[0]);
        }
    }
    std::uint64_t chain_returns[8] = {};  // the frame-pointer chain's first return addresses
    {
        const std::uint64_t rsp = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RSP]);
        if (hle_kernel_va_mapped(rsp, 64) || rsp > 0x700000000000ull) {
            const auto* sp = reinterpret_cast<const std::uint64_t*>(static_cast<std::uintptr_t>(rsp));
            host_log("  stack %llx: %llx %llx %llx %llx  %llx %llx %llx %llx",
                     static_cast<unsigned long long>(rsp),
                     static_cast<unsigned long long>(sp[0]), static_cast<unsigned long long>(sp[1]),
                     static_cast<unsigned long long>(sp[2]), static_cast<unsigned long long>(sp[3]),
                     static_cast<unsigned long long>(sp[4]), static_cast<unsigned long long>(sp[5]),
                     static_cast<unsigned long long>(sp[6]), static_cast<unsigned long long>(sp[7]));
        }
        // Guest code keeps frame pointers: the return addresses up the rbp chain,
        // for as long as each frame sits above the last within this stack.
        std::uint64_t rbp = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RBP]);
        char chain[512];
        int len = 0;
        int depth = 0;

        for (; rbp > rsp && rbp - rsp < (256u << 20) && (rbp & 7) == 0 &&
               (hle_kernel_va_mapped(rbp, 16) || rbp > 0x700000000000ull);
             ++depth) {
            const auto* f = reinterpret_cast<const std::uint64_t*>(static_cast<std::uintptr_t>(rbp));
            if (depth < 16 && len < static_cast<int>(sizeof(chain)) - 20)
                len += std::snprintf(chain + len, sizeof(chain) - static_cast<std::size_t>(len), " %llx",
                                     static_cast<unsigned long long>(f[1]));
            if (depth < 8) chain_returns[depth] = f[1];
            if (f[0] <= rbp) break;
            rbp = f[0];
        }
        if (len) host_log("  frames (%d, over %llu KiB of stack):%s", depth + 1,
                          static_cast<unsigned long long>((rbp - rsp) >> 10), chain);
    }
    {
        // Host code: the module and offset (for addr2line) of the pc, and of the
        // stack words that point into a loaded module (return addresses among them).
        struct Module {
            std::uint64_t a;
            const char* name;
            std::uint64_t base;
            bool found;
        };
        const auto where = [](std::uint64_t a, const char* what) {
            if (a < 0x100000000000ull) return false;
            Module m{a, nullptr, 0, false};
            dl_iterate_phdr(
                [](dl_phdr_info* info, std::size_t, void* data) {
                    auto* m = static_cast<Module*>(data);
                    for (int k = 0; k < info->dlpi_phnum; ++k) {
                        const ElfW(Phdr)& ph = info->dlpi_phdr[k];
                        const std::uint64_t lo = info->dlpi_addr + ph.p_vaddr;
                        if (ph.p_type == PT_LOAD && (ph.p_flags & PF_X) && m->a >= lo && m->a < lo + ph.p_memsz) {
                            *m = {m->a, info->dlpi_name, info->dlpi_addr, true};
                            return 1;
                        }
                    }
                    return 0;
                },
                &m);
            if (!m.found) return false;
            Dl_info info{};
            const bool named = dladdr(reinterpret_cast<void*>(static_cast<std::uintptr_t>(a)), &info) && info.dli_sname;
            host_log("  %s %llx: %s+0x%llx%s%s", what, static_cast<unsigned long long>(a), m.name && m.name[0] ? m.name : "bbhost",
                     static_cast<unsigned long long>(a - m.base), named ? " " : "", named ? info.dli_sname : "");
            return true;
        };
        where(pc, "pc");
        for (const std::uint64_t r : chain_returns) {
            if (r) where(r, "frame");
        }
        const std::uint64_t rsp = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RSP]);
        if (rsp > 0x700000000000ull) {
            const auto* sp = reinterpret_cast<const std::uint64_t*>(static_cast<std::uintptr_t>(rsp));
            for (int k = 0, shown = 0; k < 128 && shown < 16; ++k) shown += where(sp[k], "stack word") ? 1 : 0;
        }
    }
    {
        const std::uint64_t block = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RSI]);
        if (block >= 16 && hle_kernel_va_mapped(block - 16, 64)) {
            const auto* p = reinterpret_cast<const std::uint64_t*>(static_cast<std::uintptr_t>(block - 16));
            host_log("  rsi-16 %llx: %llx %llx %llx %llx  %llx %llx %llx %llx",
                     static_cast<unsigned long long>(block - 16),
                     static_cast<unsigned long long>(p[0]), static_cast<unsigned long long>(p[1]),
                     static_cast<unsigned long long>(p[2]), static_cast<unsigned long long>(p[3]),
                     static_cast<unsigned long long>(p[4]), static_cast<unsigned long long>(p[5]),
                     static_cast<unsigned long long>(p[6]), static_cast<unsigned long long>(p[7]));
        }
    }
    sf_heap_probe_crash_report();
    fmod_ring_crash_report();
    sf_text_layout_report();
    hle_fs_log_recent_opens();
    hle_gnm_dump_recent_writes(0, 48);
    signal(sig, SIG_DFL);
    raise(sig);
}

// The handler installed for SIGSEGV. A write to a page the texture cache
// write-protected (core/write_watch.h) is the common case and not an error:
// the page is made writable again and the write retried, without a lock, a
// log line or a thread-local - on a guest thread FS is the guest's, so this
// frame has no stack protector either.
__attribute__((no_stack_protector)) void on_segv_entry(int sig, siginfo_t* info, void* ctx) {
    auto* uc = static_cast<ucontext_t*>(ctx);
    const bool is_write = (uc->uc_mcontext.gregs[REG_ERR] & 2) != 0;  // the page fault's W bit
    // The writer, for the texture census: the pc, the top of the stack
    // (return addresses when the write is in a leaf like memcpy) and the
    // frame's return address. Plain reads of the guest's own stack, no libc.
    std::uint64_t frame[kWriteWatchFrame] = {};
    if (sig == SIGSEGV && is_write) {
        // A write from a legacy-CPU routine counts as the game instruction's.
        frame[0] = legacy_cpu_guest_pc(static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RIP]));
        const std::uint64_t rsp = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RSP]);
        const std::uint64_t rbp = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RBP]);
        const auto page_ok = [](std::uint64_t a) { return a > 0x10000 && (a & 0xfff) <= 0xff8; };
        for (int k = 0; k < 6; ++k) {
            const std::uint64_t at = rsp + 8ull * static_cast<std::uint64_t>(k);
            if (!page_ok(at) || (at >> 12) != (rsp >> 12)) break;  // the stack's own page only
            frame[1 + k] = *reinterpret_cast<const std::uint64_t*>(at);
        }
        if (page_ok(rbp + 8) && ((rbp + 8) >> 12) == (rsp >> 12)) frame[7] = *reinterpret_cast<const std::uint64_t*>(rbp + 8);
    }
    if (sig == SIGSEGV && write_watch_on_fault(reinterpret_cast<std::uint64_t>(info->si_addr), is_write, frame)) {
        return;
    }
    // BBHOST_COPYBACK_WATCH=1 (checks): a CPU access to memory a copy-back was made into early (core/access_watch.h).
    if (sig == SIGSEGV && access_watch_on_fault(reinterpret_cast<std::uint64_t>(info->si_addr), is_write, ctx)) {
        return;
    }
    on_segv(sig, info, ctx);
}

// SIGILL: a BMI1 or MOVBE instruction of the game's that was not rewritten,
// on a processor without them, is computed and stepped over
// (core/legacy_cpu.h); anything else is a crash, reported as SIGSEGV's are.
__attribute__((no_stack_protector)) void on_sigill(int sig, siginfo_t* info, void* ctx) {
    if (legacy_cpu_on_sigill(ctx)) return;
    on_segv(sig, info, ctx);
}
#endif

#if defined(_WIN32)
// The int3 breakpoint and the page watch on Windows, in their generic form
// (the Linux ones above grew captures for one investigation each): the
// breakpoint logs the guest pc and the argument registers on every hit, up
// to eight, and steps over; the watch is core/win_watch.cpp, which logs
// each write to the range with the writing instruction's address.
namespace {
std::atomic<std::uint64_t> g_bp_va{0};
std::atomic<unsigned> g_bp_orig{0};
std::atomic<int> g_bp_hits{0};
thread_local bool t_bp_stepping = false;

LONG CALLBACK bp_handler(EXCEPTION_POINTERS* ep) {
    const DWORD code = ep->ExceptionRecord->ExceptionCode;
    CONTEXT* c = ep->ContextRecord;
    const std::uint64_t bp = g_bp_va.load();
    if (code == EXCEPTION_BREAKPOINT && bp && c->Rip == bp) {
        const int n = g_bp_hits.fetch_add(1);
        if (n < 8) {
            const std::uint64_t slide = hle_image_slide();
            host_log("bp: hit %d at 0x%llx (guest 0x%llx): rdi=%llx rsi=%llx rdx=%llx rcx=%llx r8=%llx r9=%llx rsp=%llx", n,
                     static_cast<unsigned long long>(bp), static_cast<unsigned long long>(bp - slide + 0x400000),
                     static_cast<unsigned long long>(c->Rdi), static_cast<unsigned long long>(c->Rsi),
                     static_cast<unsigned long long>(c->Rdx), static_cast<unsigned long long>(c->Rcx),
                     static_cast<unsigned long long>(c->R8), static_cast<unsigned long long>(c->R9),
                     static_cast<unsigned long long>(c->Rsp));
        }
        // Run the original instruction: restore the byte, single-step, re-arm.
        *reinterpret_cast<volatile std::uint8_t*>(static_cast<std::uintptr_t>(bp)) = static_cast<std::uint8_t>(g_bp_orig.load());
        t_bp_stepping = true;
        c->EFlags |= 0x100;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (code == EXCEPTION_SINGLE_STEP && t_bp_stepping) {
        t_bp_stepping = false;
        c->EFlags &= ~static_cast<DWORD>(0x100);
        if (bp && g_bp_hits.load() < 8) *reinterpret_cast<volatile std::uint8_t*>(static_cast<std::uintptr_t>(bp)) = 0xcc;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    return EXCEPTION_CONTINUE_SEARCH;
}
}  // namespace

void hle_bp_arm(std::uint64_t va) {
    DWORD old = 0;
    if (!VirtualProtect(reinterpret_cast<void*>(static_cast<std::uintptr_t>(va & ~0xfffull)), 0x2000, PAGE_EXECUTE_READWRITE, &old)) {
        host_log("bp: cannot unprotect 0x%llx", static_cast<unsigned long long>(va));
        return;
    }
    static PVOID h = AddVectoredExceptionHandler(1, bp_handler);
    (void)h;
    auto* p = reinterpret_cast<volatile std::uint8_t*>(static_cast<std::uintptr_t>(va));
    g_bp_orig.store(*p);
    g_bp_va.store(va);
    *p = 0xcc;
    host_log("bp: int3 armed at 0x%llx (orig byte 0x%02x); the first 8 hits are logged", static_cast<unsigned long long>(va),
             g_bp_orig.load());
}
void hle_bp_report() {
    if (g_bp_va.load()) host_log("bp: %d hit(s) at 0x%llx", g_bp_hits.load(), static_cast<unsigned long long>(g_bp_va.load()));
}
void hle_watch_arm(std::uint64_t lo, std::uint64_t hi) { win_watch_arm(lo, hi, 64); }
void hle_watch_arm_reads(std::uint64_t lo, std::uint64_t hi) {
    host_log("watch: reads are not watched on Windows; writes to the range are");
    win_watch_arm(lo, hi, 64);
}
void hle_watch_report() {}
#endif

// --log: the log on, written to logs\bbhost-<date>-<time>.log beside the
// exe, as run-bbhost.bat writes it - for a launch that cannot set
// BBHOST_LOG=1 or redirect the output (a Steam shortcut's launch options).
// The newest ten logs are kept. Before anything is logged, so the file has
// every line; stderr and stdout go to the file at the Win32 level too, so
// the console the log would otherwise open is not made.
void log_to_file_if_asked(int argc, char** argv) {
    bool asked = false;
    for (int i = 1; i < argc; ++i) asked = asked || std::strcmp(argv[i], "--log") == 0;
    if (!asked) return;
#if defined(_WIN32)
    _putenv("BBHOST_LOG=1");
    wchar_t exe[MAX_PATH];
    const DWORD n = GetModuleFileNameW(nullptr, exe, MAX_PATH);
    if (!n || n >= MAX_PATH) return;
    std::filesystem::path dir = std::filesystem::path(exe).parent_path() / L"logs";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::vector<std::filesystem::path> old;
    for (auto it = std::filesystem::directory_iterator(dir, ec); !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
        const std::wstring name = it->path().filename().wstring();
        if (name.rfind(L"bbhost-", 0) == 0 && it->path().extension() == L".log") old.push_back(it->path());
    }
    std::sort(old.begin(), old.end());  // the date and time in the name: oldest first
    for (std::size_t k = 0; k + 9 < old.size(); ++k) std::filesystem::remove(old[k], ec);
    SYSTEMTIME t;
    GetLocalTime(&t);
    wchar_t name[64];
    std::swprintf(name, 64, L"bbhost-%04u%02u%02u-%02u%02u%02u.log", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
    // _wfreopen, not _wfreopen_s: the _s one opens the file unshared, and the
    // log could not be read while the game ran.
    if (!_wfreopen((dir / name).c_str(), L"w", stderr)) return;
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    std::FILE* o = _wfreopen((dir / name).c_str(), L"a", stdout);
    SetStdHandle(STD_ERROR_HANDLE, reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stderr))));
    if (o) SetStdHandle(STD_OUTPUT_HANDLE, reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stdout))));
#else
    setenv("BBHOST_LOG", "1", 1);  // the log on stderr, as without --log
#endif
}

int main(int argc, char** argv) {
    log_to_file_if_asked(argc, argv);
#if defined(_WIN32)
    hle_kernel_reserve_guest_windows();  // before anything else can take those addresses
    write_watch_install();               // the vectored handler for write-protected texture memory
    win_crash_install();                 // the crash report, behind it
    if (const char* t = std::getenv("BBHOST_TEST_CRASH"); t && std::strcmp(t, "stack") == 0) {
        // A stack overflow at the start, to see the crash report made with no stack left.
        struct Deep {
            static int down(int n) {
                volatile char pad[4096];
                pad[0] = static_cast<char>(n);
                return down(n + 1) + pad[0];
            }
        };
        return Deep::down(0);
    }
    legacy_cpu_install_handler();        // BMI1/MOVBE left unrewritten, and the int3s of rewritten ones, first in line
    SetConsoleCtrlHandler(on_console_ctrl, TRUE);
    host_log("bbhost %s (%s, Windows x86-64)", BBHOST_VERSION, BBHOST_GIT_REV);
    log_cpu();
    if (!legacy_cpu_check_floor()) return 4;  // below AVX, SSE4.2 and POPCNT: said, and nothing runs
    legacy_cpu_log();
    {
        // The machine's memory, for reports from other machines: the GPU
        // locks the guest's direct memory (6 GiB) in RAM when it imports it.
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            host_log("memory: %.1f GiB physical, %.1f GiB free; commit limit %.1f GiB, %.1f GiB of it free",
                     static_cast<double>(ms.ullTotalPhys) / kGiB, static_cast<double>(ms.ullAvailPhys) / kGiB,
                     static_cast<double>(ms.ullTotalPageFile) / kGiB, static_cast<double>(ms.ullAvailPageFile) / kGiB);
        }
    }
    warn_stuck_instances();
    // The manifest (res/bbhost.manifest) makes UTF-8 the code page every
    // narrow path is in; a Windows 10 before version 1903 leaves the old one.
    if (const UINT cp = GetACP(); cp != CP_UTF8) {
        host_log("paths: Windows runs bbhost in code page %u, not UTF-8 (that needs Windows 10 version 1903 or later): "
                 "a user or folder name outside ASCII can stop it", cp);
    }
    host_timing_init();  // 1 ms timer resolution and no power throttling from here on (core/host_clock.h)
    host_thread_placement_init();  // which cores the frame's threads get, before any of them starts
    {
        // The process's standing with Windows' schedulers, left as Windows
        // makes it unless asked.
        // BBHOST_PRIORITY_CLASS=above|high|normal: the priority class - shadPS4
        // sets above normal for itself at start, bbhost leaves normal.
        // BBHOST_POWER_THROTTLING=0: out of Windows' execution-speed throttling
        // (EcoQoS), which its power policy may put on a process it takes for
        // background work - a headless run has no window; =1 into it.
        const char* pc = std::getenv("BBHOST_PRIORITY_CLASS");
        if (pc && *pc) {
            const std::string v = pc;
            const DWORD cls = v == "above" ? ABOVE_NORMAL_PRIORITY_CLASS : v == "high" ? HIGH_PRIORITY_CLASS : v == "normal" ? NORMAL_PRIORITY_CLASS : 0;
            if (!cls) {
                host_log("process: BBHOST_PRIORITY_CLASS=%s is not above, high or normal; ignored", pc);
            } else if (SetPriorityClass(GetCurrentProcess(), cls)) {
                host_log("process: priority class %s (BBHOST_PRIORITY_CLASS)", pc);
            } else {
                host_log("process: priority class %s refused: error %lu", pc, GetLastError());
            }
        }
        const char* pt = std::getenv("BBHOST_POWER_THROTTLING");
        if (pt && (pt[0] == '0' || pt[0] == '1')) {
            PROCESS_POWER_THROTTLING_STATE st{};
            st.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
            st.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
            st.StateMask = pt[0] == '1' ? PROCESS_POWER_THROTTLING_EXECUTION_SPEED : 0;
            const bool ok = SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &st, sizeof(st));
            host_log("process: execution-speed throttling %s (BBHOST_POWER_THROTTLING=%c)%s", pt[0] == '1' ? "on" : "off", pt[0],
                     ok ? "" : ", refused");
        }
    }
#else
    hle_kernel_reserve_guest_windows();  // before anything else can take those addresses (Vulkan's drivers, NGX)
    host_log("bbhost %s (%s, Linux x86-64)", BBHOST_VERSION, BBHOST_GIT_REV);
    log_cpu();
    if (!legacy_cpu_check_floor()) return 4;  // below AVX, SSE4.2 and POPCNT: said, and nothing runs
    legacy_cpu_log();
    std::signal(SIGALRM, on_term);
    for (const int sig : {SIGTERM, SIGINT, SIGHUP}) {
        if (std::signal(sig, on_term) == SIG_IGN && sig != SIGTERM) std::signal(sig, SIG_IGN);  // (nohup, a shell's background job)
    }
    {
        struct sigaction sa{};
        sa.sa_sigaction = on_segv_entry;
        sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
        sigemptyset(&sa.sa_mask);
        sigaction(SIGSEGV, &sa, nullptr);
        sigaction(SIGBUS, &sa, nullptr);
        struct sigaction si{};
        si.sa_sigaction = on_sigill;
        si.sa_flags = SA_SIGINFO | SA_ONSTACK;
        sigemptyset(&si.sa_mask);
        sigaction(SIGILL, &si, nullptr);
        struct sigaction st{};
        st.sa_sigaction = on_trap;
        st.sa_flags = SA_SIGINFO | SA_ONSTACK;
        sigemptyset(&st.sa_mask);
        sigaction(SIGTRAP, &st, nullptr);
    }
#endif
    {
        // --stream-selftest[=N] / BBHOST_STREAM_SELFTEST=N: the command
        // stream's self-test (host/stream_selftest.cpp), headless, before
        // any configuration or anything of the game; the exit code says.
        int rounds = 0;
        if (const char* e = std::getenv("BBHOST_STREAM_SELFTEST"); e && *e && *e != '0') rounds = std::max(1, std::atoi(e));
        for (int i = 1; i < argc; ++i) {
            if (std::strncmp(argv[i], "--stream-selftest", 17) == 0 && (argv[i][17] == 0 || argv[i][17] == '=')) {
                rounds = argv[i][17] == '=' ? std::max(1, std::atoi(argv[i] + 18)) : 16;
            }
        }
        if (rounds) {
            // Its lines written: what differed, the cost table, the validation
            // layer's messages. The log's decision otherwise waits for the
            // configuration, which a self-test never reads, and the lines held
            // until then went with its exit.
            decide_log(true);
            const int rc = host_gpu_stream_selftest(rounds);
            std::fflush(nullptr);
            std::_Exit(rc);  // the recorder and submission threads run on: no static destructors under them
        }
    }
    // --options-selftest DIR (host/options.h): an older options file read and
    // written back as a run does, in DIR's own file, before any configuration;
    // the exit code says.
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--options-selftest") == 0) {
            decide_log(true);  // its lines written (the stream self-test's note)
            const int rc = host_options_selftest(argv[i + 1]);
            std::fflush(nullptr);
            std::_Exit(rc);
        }
    }
#if defined(BBHOST_HAVE_SDL3)
    // The setup window's "Compile shaders now" starts bbhost again with
    // --compile-shaders (host/shader_compile.h): no window, no game.
    const bool compile_session = shader_compile_take_flag(argc, argv);
    shader_compile_set_args(argc, argv);
    // --compile-selftest DIR (host/shader_compile.h): the window's side of
    // that button end to end, with the log on as the setup window has it by
    // default (on Windows, its console).
    if (const std::string dir = shader_compile_selftest_dir(argc, argv); !dir.empty()) {
        decide_log(true);
        const int rc = shader_compile_selftest(dir);
        std::fflush(nullptr);
        std::_Exit(rc);
    }
#else
    const bool compile_session = false;
#endif
    HostConfig cfg;
    std::string err;
    if (!config_load(argc, argv, &cfg, &err)) {
        decide_log(true);  // what is wrong is said whatever the setting
        host_log("%s", err.c_str());
        host_log("usage: %s [--config bbhost.toml] [--app0 DIR] [--data DIR] [--eboot FILE]"
                 " [--write-config PATH] [--headless] [--setup] [eboot]",
                 argv[0]);
        host_log("docs/running.md: where the configuration is looked for and what to put in it");
        return 2;
    }
    decide_log(cfg.tooling);  // the lines so far written or dropped, and the console, as the configuration says
#if defined(BBHOST_HAVE_SDL3)
    {
        // The setup window (host/launcher.h): when the game's paths are
        // missing or wrong, when asked for (--setup), or at every start
        // (startup.setup_window). Play saves and goes on with what it saved;
        // closing it ends the run.
        // Also for plugins the player turned on whose settings they have not
        // seen yet (or plugins.show_settings): it opens on the Plugins tab.
        const std::string help = config_setup_help(cfg);
        const bool plugins_tab = !cfg.headless && help.empty() && !cfg.setup_requested && plugin_ui_wants_attention();
        // The settings moved to their new folder (core/config_move.h): the
        // window opens to say so until it is dismissed - not for a harness,
        // which keeps it shut (BBHOST_SETUP_WINDOW=0), nor for the game the
        // window starts while it stays open (--no-setup).
        const char* setup_env = std::getenv("BBHOST_SETUP_WINDOW");
        const bool moved = !(setup_env && std::strcmp(setup_env, "0") == 0) && !config_moves_to_show().empty();
        if (!compile_session && !cfg.headless && !cfg.setup_skip &&
            (cfg.setup_requested || cfg.setup_always || !help.empty() || plugins_tab || moved)) {
            std::string reason = help.substr(0, help.find('\n'));
            if (reason.rfind("bbhost: ", 0) == 0) reason = reason.substr(8);
            if (launcher_run(cfg, reason, plugins_tab) == LauncherResult::Quit) return help.empty() ? 0 : 2;
            if (!config_load(argc, argv, &cfg, &err)) {
                decide_log(true);
                host_log("%s", err.c_str());
                return 2;
            }
        }
    }
#endif
    // Nothing about the machine this was built on is compiled in: both paths
    // come from bbhost.toml or the command line. Say plainly what to set when
    // they are missing, and write a template when there is no file at all.
    if (const std::string help = config_setup_help(cfg); !help.empty()) {
        decide_log(true);
        host_log_detail::write_raw(help.data(), help.size());  // as the log goes: UTF-16 to a console
        std::fflush(stderr);
        return 2;
    }
    g_host_tooling = cfg.tooling;  // log.h: before any of the game's threads
    decide_log(cfg.tooling);       // again: the setup window may have changed it
    if (!cfg.tooling) host_log("tooling off ([debug] tooling, BBHOST_TOOLING): no periodic reports or instrumentation; the log kept by BBHOST_LOG=1");
    // Updates (host/updater.h): an older build's update leftover removed, a
    // release build's check begun on a thread of its own (not in a headless
    // run, nor when the setup window has checked).
    if (!compile_session) updater::start();
    const char* eboot = cfg.eboot.c_str();
    // Text entry defaults to typing in the window (the PC equivalent of the
    // PS4 on-screen keyboard); player.ime = "auto" answers with player.name
    // instead, which is what headless runs get anyway (no window, no typing).
    hle_dialog_set_default_name(cfg.player_name.empty() ? cfg.online_id.c_str() : cfg.player_name.c_str(),
                                cfg.ime_mode != "auto");
    hle_np_set_online_id(cfg.online_id.c_str());
    hle_video_set_fps_cap(cfg.fps_cap);
    // The PC port's own options (F10 in the window). They are read before the
    // guest is patched because one of them - the company logos - is a patch,
    // and they seed from bbhost.toml, so a run with no options file behaves
    // exactly as it did.
    host_options_load();
    host_foreign_hooks_guard(host_opt_index("overlays") == 2);  // Overlays: None (host/foreign_hooks.h)
    config_set_skip_intro(host_settings().skip_logos);
    // The PC enhancements are read the same way, once: each installs (or its
    // patch applies) while the guest is prepared, so a change waits for the
    // next start.
    {
        const HostSettings h = host_settings();
        config_set_enhancements(h.change_appearance, h.rebirth, h.five_players, h.skill_issue, h.full_phantom_hp,
                                h.auto_replenish);
        const HostConfig& c = config();
        host_log("pc enhancements: mirror %s, rebirth %s, five players %s, skill issue %s, Full Phantom HP %s, "
                 "Auto-Replenish Items %s",
                 c.change_appearance ? "on" : "off", c.rebirth ? "on" : "off", c.five_players ? "on" : "off",
                 c.skill_issue ? "on" : "off", c.full_phantom_hp ? "on" : "off", c.auto_replenish ? "on" : "off");
        // The debug menu was a PC Settings switch before the Debug Menu plugin
        // took its place: a player who had it on gets the plugin turned on,
        // once, and the old switch goes off.
        if (h.debug_menu) {
            if (config_value("plugins.debug_menu").empty()) {
                config_set_values(config_user_file(), {{"plugins", "debug_menu", "true"}});
                config_value_set("plugins.debug_menu", "true");
                host_log("debug-menu: PC Settings had it on; the Debug Menu plugin is turned on in its place");
            }
            host_opt_set("debug_menu", false);
            host_options_save_now();
        }
    }
    if (const App0Version v = config_app0_version(cfg.app0); v.app_ver.empty()) {
        host_log("app0: no sce_sys/param.sfo could be read in %s - is it the whole game folder?", cfg.app0.c_str());
    } else {
        host_log("app0: the game folder is version %s (category %s)%s%s", v.app_ver.c_str(), v.category.c_str(),
                 v.update.empty() ? "" : ", with its update read from ", v.update.c_str());
        if (v.app_ver != "01.09")
            host_log("app0: WARNING - the 1.09 eboot needs the 1.09 update's files, and this game folder is version %s. "
                     "Copy the update's files over it (its sce_sys/param.sfo then says APP_VER 01.09); without them "
                     "the game stops when it reads a file only the update has.",
                     v.app_ver.c_str());
    }
    hle_fs_set_roots(cfg.app0.c_str(), cfg.data.empty() ? nullptr : cfg.data.c_str(),
                     cfg.tmp.empty() ? nullptr : cfg.tmp.c_str(), eboot,
                     cfg.mods.empty() ? nullptr : cfg.mods.c_str());
    {
        std::vector<bool> bare;
        const std::string root = mods_root(cfg.mods, hle_fs_map_path_base("/data"));
        const std::vector<std::string> dirs = mods_enabled_dirs(root, &bare);
        hle_fs_set_mod_layers(dirs, bare);
        texture_mods::start(root, dirs);  // the textures folders' replacement files, indexed on a thread of their own
    }
#if defined(BBHOST_HAVE_SDL3)
    if (compile_session) {
        const int rc = shader_compile_session();
        std::fflush(nullptr);
        std::_Exit(rc);  // the GPU's threads run on: no static destructors under them
    }
#endif
    register_hle();
    plugins_load();  // over bbhost's own functions, and before the eboot's imports are bound: a plugin may replace one

    ElfImage image{};
    if (!load_orbis_elf(eboot, &image, legacy_cpu_arena_size())) {
        return 1;
    }
    // Only the 1.09 build runs: every patch, hook and engine layout is an
    // address in it, and every frame is drawn through hooks in its code
    // (core/start_hooks.h) - another version draws nothing. A tester's eboot of
    // another version (2026-09-29) died before its first frame, on a path
    // pointer of 0xffffffff in the file layer.
    if (image.sha256 != kEboot109Sha256) {
        start_failure(config_eboot_help(cfg, image.sha256, kEboot109Sha256), cfg.headless);
        return 3;
    }
    // A processor without BMI1, LZCNT or MOVBE: the game's instructions that
    // use them rewritten now, after the relocations and before any patch,
    // hook, decomp entry or plugin touches the code (core/legacy_cpu.h).
    legacy_cpu_rewrite(&image);
    sampler_start(image.mem.slide, image.mem.slide + image.mem.size);  // BBHOST_SAMPLE
    perf_meter_start(image.mem.slide, image.mem.slide + image.mem.size, image.sha256 == kEboot109Sha256);  // which stage limits
    sampler_watchdog_start(image.mem.slide, image.mem.slide + image.mem.size);  // every thread's stack when the flips stop
#if defined(_WIN32)
    win_crash_note_image(image.mem.slide, image.mem.slide + image.mem.size);
#endif
    main_wait_guest_base(image.mem.slide);  // BBHOST_HLE_COUNT: wait sites as Binary Ninja addresses

    std::vector<std::int64_t> stack(static_cast<std::size_t>(argc) + 4, 0);
    // The guest sees no host flags: argc = 1, argv[0] = eboot path.
    stack[0] = 1;
    stack[1] = reinterpret_cast<std::int64_t>(eboot);
    stack[2] = 0;

    host_set_headless(cfg.headless);  // the display buffers' size asks the desktop only with a window to come
    hle_patch_guest(&image);
    // The hooks every frame is drawn through, all in place before the game runs (core/start_hooks.h).
    {
        start_hooks::Start st;
        st.eboot_109 = image.sha256 == kEboot109Sha256;
        st.required = decomp_required_names();
        st.placed = decomp_placed_names();
        hle_gx_trace_hooks(&st.trace_page, &st.hooks_wanted, &st.hooks_placed);
        if (const std::string text = start_hooks::message(st); !text.empty()) {
            start_failure(text + "\n", cfg.headless);
            return 4;
        }
    }
    plugins_image(&image);  // the plugins' patches and hooks, after the host's own
    // The developers' debug menu, when the Debug Menu plugin is on: after the
    // plugins' image phase, which writes its font (engine/debug_menu.h).
    debug_menu_install(&image);

    bool windowed = false;
    host_log("config: %s headless=%d %dx%d", cfg.config_layers.empty() ? "(none)" : cfg.config_layers.c_str(),
             cfg.headless ? 1 : 0, cfg.width, cfg.height);
    if (!cfg.headless) {
        windowed = host_window_start(cfg.width, cfg.height, "Bloodborne (bbhost)");
        if (!windowed) {
            host_log("running headless");
        } else if (const std::string why = host_window_failure(); !why.empty()) {
            no_picture_exit(why);
        } else {
            discord_presence_start();  // its thread; the setting turns it on (host_options_apply)
            host_options_apply();  // the display settings, now that there is one
        }
    }
    legacy_cpu_verify("before the guest starts");  // no patch or hook wrote into a rewritten site
    engine_game_runs();
    host_log("calling _start 0x%llx (CRT runs _init, stack=0x%zx)",
             static_cast<unsigned long long>(image.entry), kGuestMainStack);
    run_guest_start(reinterpret_cast<GuestStart>(image.entry), stack.data(), windowed);
    host_log("_start returned");
    discord_presence_stop();
    host_window_stop();
    engine_bind(nullptr);
    unload_elf(&image);
    return 0;
}
