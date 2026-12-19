#include "core/host_clock.h"
#include "core/thread_plan.h"
#include "log.h"

#include <algorithm>
#include <vector>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <utility>

#if defined(_WIN32)
#include <windows.h>
#include <timeapi.h>
#endif

namespace {

bool env_off(const char* name) {
    const char* e = std::getenv(name);
    return e && e[0] == '0';
}

#if defined(_WIN32)
// QueryPerformanceCounter ticks to nanoseconds and to other rates. The
// frequency is fixed at boot (10 MHz on Windows 10 and later, where QPC runs
// off the invariant TSC through the shared user page), so the scale is set
// up once: a whole multiplier when the rate divides a second evenly, else a
// 32.32 fixed-point one through a 128-bit product.
struct QpcScale {
    std::uint64_t freq = 1;
    std::uint64_t ns_whole = 0;  // ns per tick, when exact
    std::uint64_t ns_fixed = 0;  // (1e9 << 32) / freq otherwise
};
QpcScale make_qpc_scale() {
    QpcScale s;
    LARGE_INTEGER f;
    s.freq = QueryPerformanceFrequency(&f) && f.QuadPart > 0 ? static_cast<std::uint64_t>(f.QuadPart) : 10000000ull;
    if (1000000000ull % s.freq == 0) {
        s.ns_whole = 1000000000ull / s.freq;
    } else {
        s.ns_fixed = static_cast<std::uint64_t>((static_cast<unsigned __int128>(1000000000ull) << 32) / s.freq);
    }
    return s;
}
// A function's static, not a namespace one: the first reader sets it up
// whatever the order of static initialization (host_timing_init reads it
// first, at the start of main).
const QpcScale& qpc() {
    static const QpcScale s = make_qpc_scale();
    return s;
}

inline std::uint64_t qpc_now() {
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return static_cast<std::uint64_t>(c.QuadPart);
}

// Ticks to `hz`, exact for any whole number of seconds and the remainder in
// one 128-bit multiply-divide; no 64-bit overflow for centuries of uptime.
inline std::uint64_t qpc_scale_to(std::uint64_t ticks, std::uint64_t hz) {
    const std::uint64_t f = qpc().freq;
    const std::uint64_t sec = ticks / f, rem = ticks % f;
    return sec * hz + static_cast<std::uint64_t>(static_cast<unsigned __int128>(rem) * hz / f);
}
#endif

}  // namespace

std::uint64_t host_clock_monotonic_ns() {
#if defined(_WIN32)
    const QpcScale& s = qpc();
    const std::uint64_t t = qpc_now();
    if (s.ns_whole) return t * s.ns_whole;
    return static_cast<std::uint64_t>((static_cast<unsigned __int128>(t) * s.ns_fixed) >> 32);
#else
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<std::uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<std::uint64_t>(ts.tv_nsec);
#endif
}

std::int64_t host_clock_realtime_ns() {
#if defined(_WIN32)
    // 100 ns units since 1601; the precise form reads the same counter as
    // QPC plus the system's offset (no system call on Windows 8 and later).
    FILETIME ft;
    GetSystemTimePreciseAsFileTime(&ft);
    const std::uint64_t t = (static_cast<std::uint64_t>(ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
    constexpr std::uint64_t kUnixEpoch = 116444736000000000ull;
    return static_cast<std::int64_t>(t - kUnixEpoch) * 100;
#else
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    return static_cast<std::int64_t>(ts.tv_sec) * 1000000000ll + static_cast<std::int64_t>(ts.tv_nsec);
#endif
}

std::uint64_t host_clock_ticks_at(std::uint64_t hz) {
#if defined(_WIN32)
    const std::uint64_t f = qpc().freq;
    if (hz == f) return qpc_now();
    if (hz % f == 0) return qpc_now() * (hz / f);  // 1.6 GHz from 10 MHz: x160
    return qpc_scale_to(qpc_now(), hz);
#else
    const std::uint64_t ns = host_clock_monotonic_ns();
    return ns / 1000000000ull * hz + static_cast<std::uint64_t>(static_cast<unsigned __int128>(ns % 1000000000ull) * hz / 1000000000ull);
#endif
}

void host_timing_init() {
#if defined(_WIN32)
    // 1 ms timer resolution for the whole run. host_sleep_us's waitable
    // timers are high-resolution and do not need it; Sleep, the timed waits
    // (WaitOnAddress, winpthreads' condition variables) and the driver's own
    // waits do.
    const bool period = !env_off("BBHOST_TIMER_PERIOD");
    if (period) timeBeginPeriod(1);
    // Power throttling off for the process (HighQoS): EXECUTION_SPEED keeps
    // Windows from running its threads at efficiency clocks (EcoQoS) when it
    // judges the window unimportant, IGNORE_TIMER_RESOLUTION keeps the 1 ms
    // above honoured while the window is hidden or minimized (Windows 11
    // drops it otherwise). Looked up by name: SetProcessInformation is
    // Windows 8 and later, and older SDK headers lack the flags.
    bool qos = false;
    if (!env_off("BBHOST_WIN_QOS")) {
        struct PowerThrottling {
            ULONG version, control_mask, state_mask;
        };
        constexpr ULONG kExecutionSpeed = 0x1, kIgnoreTimerResolution = 0x4;
        constexpr int kProcessPowerThrottling = 4;  // PROCESS_INFORMATION_CLASS
        using SetInfo = BOOL(WINAPI*)(HANDLE, int, LPVOID, DWORD);
        HMODULE k = GetModuleHandleW(L"kernel32.dll");
        const auto set_info = k ? reinterpret_cast<SetInfo>(reinterpret_cast<void*>(GetProcAddress(k, "SetProcessInformation"))) : nullptr;
        if (set_info) {
            PowerThrottling s{1, kExecutionSpeed | kIgnoreTimerResolution, 0};
            qos = set_info(GetCurrentProcess(), kProcessPowerThrottling, &s, sizeof(s)) != 0;
            if (!qos) {
                // Before Windows 11 the timer-resolution flag is unknown and
                // the call fails: the execution-speed half alone.
                s.control_mask = kExecutionSpeed;
                qos = set_info(GetCurrentProcess(), kProcessPowerThrottling, &s, sizeof(s)) != 0;
            }
        }
    }
    // What the system timer runs at now (100 ns units), from ntdll.
    using QueryRes = LONG(NTAPI*)(PULONG, PULONG, PULONG);
    HMODULE nt = GetModuleHandleW(L"ntdll.dll");
    const auto query = nt ? reinterpret_cast<QueryRes>(reinterpret_cast<void*>(GetProcAddress(nt, "NtQueryTimerResolution"))) : nullptr;
    ULONG coarsest = 0, finest = 0, now = 0;
    const bool have_res = query && query(&coarsest, &finest, &now) == 0;
    host_log("timing: timer resolution %s (system now %.3f ms, finest %.3f ms); power throttling %s; QPC %llu Hz",
             period ? "1 ms asked at start" : "left to the system (BBHOST_TIMER_PERIOD=0)",
             have_res ? now / 10000.0 : 0.0, have_res ? finest / 10000.0 : 0.0,
             env_off("BBHOST_WIN_QOS") ? "left on (BBHOST_WIN_QOS=0)" : (qos ? "off for this process (HighQoS, resolution kept when hidden)" : "could not be switched off"),
             static_cast<unsigned long long>(qpc().freq));
#endif
}

namespace {

// The plan (core/thread_plan.h) for this machine, made once: the process's
// cores read from the system's CPU sets, those its affinity leaves out left
// out (a run held to four cores with `start /affinity` plans for four).
struct Placement {
    thread_plan::Plan plan;
    bool forced_off = false;
    bool run_dropped = false;               // host_thread_drop_run_workers took the run workers' cores back
    std::vector<thread_plan::Core> cores;   // what the plan was made from (Windows)
};

#if defined(_WIN32)
// The plan is read and changed under this lock (a thread's start, and
// host_thread_drop_run_workers once): both rare.
std::mutex g_place_mu;

// The GPU-feeding threads placed on their side's pool or as run workers: a
// plan made again without the run workers places them again.
struct Placed {
    HANDLE thread;
    HostThreadRole role;
    int index;
};
std::vector<Placed> g_placed;  // under g_place_mu
#endif

#if defined(_WIN32)
std::vector<thread_plan::Core> read_cores() {
    std::vector<thread_plan::Core> cores;
    ULONG len = 0;
    GetSystemCpuSetInformation(nullptr, 0, &len, GetCurrentProcess(), 0);
    if (!len) return cores;
    std::vector<unsigned char> buf(len);
    if (!GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buf.data()), len, &len, GetCurrentProcess(), 0)) return cores;
    DWORD_PTR process_mask = 0, system_mask = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask)) process_mask = ~DWORD_PTR{0};
    WORD own_group = 0;
    {
        PROCESSOR_NUMBER pn{};
        GetCurrentProcessorNumberEx(&pn);
        own_group = pn.Group;
    }
    std::vector<std::pair<unsigned, unsigned>> key;  // (group, core index) of cores[k]
    for (ULONG off = 0; off < len;) {
        const auto* e = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buf.data() + off);
        if (e->Size == 0) break;
        off += e->Size;
        if (e->Type != CpuSetInformation) continue;
        const auto& c = e->CpuSet;
        // One processor group (64 logical processors): the process's own. Others are left to the scheduler.
        if (c.Group != own_group) continue;
        // A logical processor the process's affinity leaves out still says what its core is: the first one, or one
        // the process has only part of (neither is given to a thread).
        const bool ours = c.LogicalProcessorIndex >= 8 * sizeof(DWORD_PTR) || (process_mask >> c.LogicalProcessorIndex & 1);
        const std::pair<unsigned, unsigned> k{c.Group, c.CoreIndex};
        auto it = std::find(key.begin(), key.end(), k);
        if (it == key.end()) {
            key.push_back(k);
            cores.push_back({});
            it = key.end() - 1;
            cores.back().cache = c.LastLevelCacheIndex;
            cores.back().speed = c.EfficiencyClass;
        }
        thread_plan::Core& core = cores[static_cast<std::size_t>(it - key.begin())];
        if (ours) core.cpus.push_back(c.Id);
        else core.partial = true;
        if (c.LogicalProcessorIndex == 0) core.first = true;
    }
    // A core with none of its logical processors ours is not there at all.
    std::erase_if(cores, [](const thread_plan::Core& c) { return c.cpus.empty(); });
    return cores;
}
#endif

std::string set_text(const thread_plan::Set& s) {
    if (s.empty()) return "-";
    std::string out;
    for (std::uint32_t id : s) {
        if (!out.empty()) out += ',';
        out += std::to_string(id & 0xff);  // a CPU set id is 0x100 + the logical processor's index
    }
    return out;
}

Placement& placement() {
    static Placement made = [] {
        Placement m;
        if (env_off("BBHOST_THREAD_PIN")) {
            m.forced_off = true;
            host_log("timing: every thread keeps the scheduler's placement (BBHOST_THREAD_PIN=0)");
            return m;
        }
#if defined(_WIN32)
        m.cores = read_cores();
        const std::vector<thread_plan::Core>& cores = m.cores;
        m.plan = thread_plan::make(cores);
        const thread_plan::Plan& p = m.plan;
        if (!p.on) {
            host_log("timing: %zu cores, %d of them the fastest: the threads keep the scheduler's placement (cores of their own from %d)",
                     cores.size(), p.fast_cores, thread_plan::kDedicatedMin);
            return m;
        }
        // Every thread not placed - the game's workers, the helpers, the
        // driver's own - off the cores given away.
        if (!SetProcessDefaultCpuSets(GetCurrentProcess(), reinterpret_cast<const ULONG*>(p.shared.data()), static_cast<ULONG>(p.shared.size()))) {
            host_log("timing: the process's default processors could not be set (error %lu): the threads keep the scheduler's placement",
                     static_cast<unsigned long>(GetLastError()));
            m.plan = thread_plan::Plan{};
            return m;
        }
        std::string run;
        for (const thread_plan::Set& r : p.run) run += (run.empty() ? "" : " | ") + set_text(r);
        host_log("timing: %zu cores (%d the fastest%s): cores of their own, by logical processor - the command processor %s, the recorder %s, "
                 "the run workers %s, the main loop %s, the game's render thread %s; the other GPU-feeding threads on %s, the game's "
                 "others on %s, the rest on %s (BBHOST_THREAD_PIN=0: the scheduler's placement)",
                 cores.size(), p.fast_cores, p.two_caches ? ", two last-level caches" : "", set_text(p.cp).c_str(), set_text(p.record).c_str(),
                 run.c_str(), set_text(p.main).c_str(), set_text(p.render).c_str(), set_text(p.feed_pool).c_str(), set_text(p.game_pool).c_str(),
                 set_text(p.shared).c_str());
#endif
        return m;
    }();
    return made;
}

}  // namespace

#if defined(_WIN32)
namespace {
bool feed_side(HostThreadRole role) {
    return role == HostThreadRole::CommandProcessor || role == HostThreadRole::Recorder || role == HostThreadRole::RunWorker ||
           role == HostThreadRole::GpuFeed;
}
// `role`'s processors in `p`: a core of its own, else its side's pool; null: the process's default. `pooled`: not a
// core of its own.
const thread_plan::Set* set_for(const thread_plan::Plan& p, HostThreadRole role, int index, bool& pooled) {
    const thread_plan::Set* set = nullptr;
    switch (role) {
        case HostThreadRole::CommandProcessor: set = &p.cp; break;
        case HostThreadRole::Recorder: set = &p.record; break;
        case HostThreadRole::RunWorker: set = &p.run[std::clamp(index, 0, thread_plan::kRunWorkers - 1)]; break;
        case HostThreadRole::GameMain: set = &p.main; break;
        case HostThreadRole::GameRender: set = &p.render; break;
        case HostThreadRole::GpuFeed: set = &p.feed_pool; break;
        case HostThreadRole::Game: set = &p.game_pool; break;
    }
    pooled = role == HostThreadRole::GpuFeed || role == HostThreadRole::Game;
    // No core of its own in this plan: its side's pool, or the process's default.
    if (set->empty()) {
        set = feed_side(role) ? &p.feed_pool : &p.game_pool;
        pooled = true;
    }
    return set->empty() ? nullptr : set;
}
}  // namespace
#endif

void host_thread_place(HostThreadRole role, const char* who, int index) {
#if defined(_WIN32)
    std::lock_guard<std::mutex> lock(g_place_mu);
    const thread_plan::Plan& p = placement().plan;
    if (!p.on) return;
    bool pooled = false;
    const thread_plan::Set* set = set_for(p, role, index, pooled);
    // A GPU feeder on its side's pool, or a run worker, is placed again if the run workers' cores come back
    // (host_thread_drop_run_workers).
    if (feed_side(role) && (pooled || role == HostThreadRole::RunWorker)) {
        HANDLE h = nullptr;
        if (DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &h,
                            THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION, FALSE, 0))
            g_placed.push_back({h, role, index});
    }
    if (!set) return;
    if (!SetThreadSelectedCpuSets(GetCurrentThread(), reinterpret_cast<const ULONG*>(set->data()), static_cast<ULONG>(set->size()))) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            host_log("timing: %s could not be given its processors (error %lu)", who, static_cast<unsigned long>(GetLastError()));
    }
#else
    (void)role;
    (void)who;
    (void)index;
#endif
}

void host_thread_drop_run_workers(const char* why) {
#if defined(_WIN32)
    std::lock_guard<std::mutex> lock(g_place_mu);
    Placement& m = placement();
    if (!m.plan.on || m.run_dropped) return;
    m.run_dropped = true;
    if (const char* e = std::getenv("BBHOST_RUN_CORES"); e && std::strcmp(e, "keep") == 0) {
        host_log("timing: the run workers keep their cores though no run is forked here (BBHOST_RUN_CORES=keep)");
        return;
    }
    std::string run;
    for (const thread_plan::Set& r : m.plan.run) {
        if (!r.empty()) run += (run.empty() ? "" : " | ") + set_text(r);
    }
    if (run.empty()) return;  // none given in this plan
    const thread_plan::Plan p = thread_plan::make(m.cores, false);
    // The same plan but for the run workers' cores (they are given last): anything else would move a thread with a
    // core of its own.
    if (!p.on || p.cp != m.plan.cp || p.record != m.plan.record || p.main != m.plan.main || p.render != m.plan.render) {
        host_log("timing: the run workers' cores (%s) stay theirs: the plan made without them differs", run.c_str());
        return;
    }
    if (!SetProcessDefaultCpuSets(GetCurrentProcess(), reinterpret_cast<const ULONG*>(p.shared.data()), static_cast<ULONG>(p.shared.size()))) {
        host_log("timing: the run workers' cores (%s) stay theirs: the process's default processors could not be set (error %lu)",
                 run.c_str(), static_cast<unsigned long>(GetLastError()));
        return;
    }
    m.plan = p;
    int moved = 0;
    for (const Placed& t : g_placed) {
        bool pooled = false;
        const thread_plan::Set* set = set_for(m.plan, t.role, t.index, pooled);
        // (an empty selection: the process's default, which now has the cores too; a thread that has ended fails here)
        if (SetThreadSelectedCpuSets(t.thread, set ? reinterpret_cast<const ULONG*>(set->data()) : nullptr, set ? static_cast<ULONG>(set->size()) : 0))
            ++moved;
    }
    host_log("timing: the run workers' cores (%s) go back to the other GPU-feeding threads, %s (%d placed again; they now run on %s, the "
             "rest on %s)",
             run.c_str(), why, moved, set_text(m.plan.feed_pool.empty() ? m.plan.shared : m.plan.feed_pool).c_str(), set_text(m.plan.shared).c_str());
#else
    (void)why;
#endif
}

void host_thread_placement_init() { (void)placement(); }

void host_thread_set_class(HostThreadClass c, const char* who) {
    static const bool on = !env_off("BBHOST_THREAD_PRIO");
#if defined(_WIN32)
    const char* const level = c == HostThreadClass::Pacing ? "highest" : "above-normal";
    if (!on) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) host_log("timing: the pacing threads run at normal priority (BBHOST_THREAD_PRIO=0)");
        return;
    }
    const int prio = c == HostThreadClass::Pacing ? THREAD_PRIORITY_HIGHEST : THREAD_PRIORITY_ABOVE_NORMAL;
    // Each of these threads starts once (a command processor per queue), so
    // one line each.
    if (SetThreadPriority(GetCurrentThread(), prio)) {
        host_log("timing: %s runs at %s priority (BBHOST_THREAD_PRIO=0: normal)", who, level);
    } else {
        host_log("timing: %s could not be set to %s priority (error %lu)", who, level, static_cast<unsigned long>(GetLastError()));
    }
#else
    (void)on;
    (void)c;
    (void)who;
#endif
}
