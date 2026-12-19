#include "host/perf_graphs.h"

#include "core/host_clock.h"
#include "host/gpu.h"
#include "host/overlay.h"
#include "host/settings.h"
#include "core/portable.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>
#if !defined(_WIN32)
#include <dirent.h>
#include <unistd.h>
#endif
#if defined(_WIN32)
#include <windows.h>
#endif

namespace {

// The newest samples of a graph, one writer (the flip's thread, or the main
// loop's) and readers on the pump's and the menu's threads: a stale or a torn
// neighbour only draws one bar a frame late.
constexpr int kRing = 256;
struct Ring {
    std::atomic<float> ms[kRing];
    std::atomic<std::uint32_t> head{0};
    void push(float v) {
        const std::uint32_t h = head.load(std::memory_order_relaxed);
        ms[h % kRing].store(v, std::memory_order_relaxed);
        head.store(h + 1, std::memory_order_release);
    }
};
Ring g_ring[kGraphCount];
// The whole CPU's use under the CPU graph's line (pushed with it: the same head).
Ring g_ring_all;

// The ranges the wheel steps through (ms at the top), the default 33.3.
constexpr float kRanges[] = {8.333f, 16.667f, 33.333f, 50.0f, 66.667f, 100.0f};
constexpr int kRangeCount = static_cast<int>(sizeof(kRanges) / sizeof(kRanges[0]));
constexpr int kDefaultRange = 2;

constexpr const char* kKeys[kGraphCount] = {"frame", "cpu", "gpu"};
constexpr const char* kTitles[kGraphCount] = {"Frame time", "CPU use", "GPU use"};

// Top right, under the FPS, memory and performance counters, one under the
// other: 260 x 130 on a 1920 x 1080 display.
PerfGraphPlace default_place(int g) {
    PerfGraphPlace p;
    p.w = 260.0f / 1920.0f;
    p.h = 130.0f / 1080.0f;
    p.x = 1.0f - 20.0f / 1920.0f - p.w;
    p.y = (184.0f + 140.0f * static_cast<float>(g)) / 1080.0f;
    return p;
}

struct Layout {
    std::mutex mu;
    PerfGraphPlace place[kGraphCount];
    int range[kGraphCount];
    bool own[kGraphCount] = {};  // moved, sized or its range changed: saved
    // The label's figures, refreshed four times a second so they can be read.
    char value[kGraphCount][48] = {};
    // The uses' own labels (take_reading): the busiest thread and the whole CPU, the GPU's ms a frame.
    char note[kGraphCount][48] = {};
    std::uint64_t value_at[kGraphCount] = {};
    Layout() {
        for (int g = 0; g < kGraphCount; ++g) {
            place[g] = default_place(g);
            range[g] = kDefaultRange;
        }
    }
};
Layout& layout() {
    static Layout& l = *new Layout;  // never destroyed: the pump may draw while the process exits
    return l;
}

float clamp01(float v) { return std::clamp(v, 0.0f, 1.0f); }

PerfGraphPlace tidy(PerfGraphPlace p) {
    p.w = std::clamp(p.w, 0.04f, 1.0f);
    p.h = std::clamp(p.h, 0.04f, 1.0f);
    p.x = std::clamp(p.x, 0.0f, 1.0f - p.w);
    p.y = std::clamp(p.y, 0.0f, 1.0f - p.h);
    return p;
}

// Agnosis's bands: the rate a frame of that time would hold.
std::uint32_t band(float ms) {
    if (ms < 3.333f) return 0xc85affffu;   // past 300 fps: purple
    if (ms < 5.0f) return 0xffffffffu;     // past 200: white
    if (ms <= 10.0f) return 0xaadcffffu;   // 100 and more: light blue
    if (ms <= 16.667f) return 0x50a0f0ffu; // 60 and more: blue
    if (ms <= 33.333f) return 0x6edc6effu; // 30 and more: green
    if (ms <= 66.667f) return 0xe6a046ffu; // 15 and more: orange
    return 0xe65050ffu;                    // below: red
}

// A use's colour: blue with room to spare, green busy, orange near full, red
// full (what the frame waits on).
std::uint32_t use_band(float pct) {
    if (pct < 60.0f) return 0x50a0f0ffu;
    if (pct < 85.0f) return 0x6edc6effu;
    if (pct < 95.0f) return 0xe6a046ffu;
    return 0xe65050ffu;
}
std::uint32_t with_alpha(std::uint32_t rgba, std::uint32_t a) { return (rgba & 0xffffff00u) | (a & 0xffu); }

const HostSettings& s() { return host_settings_ref(); }

}  // namespace

bool perf_graph_on(int g) {
    switch (g) {
    case kGraphFrame: return s().frame_time_graph;
    case kGraphCpu: return s().cpu_busy_graph;
    case kGraphGpu: return s().gpu_busy_graph;
    default: return false;
    }
}

namespace {

// The whole machine's CPU time so far, busy and in all (every core's), in
// the system's own units; false where it cannot be read.
bool system_cpu_times(std::uint64_t* busy, std::uint64_t* total) {
#if defined(_WIN32)
    FILETIME idle, kernel, user;
    if (!GetSystemTimes(&idle, &kernel, &user)) return false;
    const auto u64 = [](const FILETIME& f) { return (static_cast<std::uint64_t>(f.dwHighDateTime) << 32) | f.dwLowDateTime; };
    *total = u64(kernel) + u64(user);  // the kernel's time includes the idle time
    *busy = *total - u64(idle);
    return true;
#else
    std::FILE* f = std::fopen("/proc/stat", "r");
    if (!f) return false;
    unsigned long long v[8] = {};
    const int n = std::fscanf(f, "cpu %llu %llu %llu %llu %llu %llu %llu %llu", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7]);
    std::fclose(f);
    if (n < 4) return false;
    std::uint64_t all = 0;
    for (int k = 0; k < n; ++k) all += v[k];  // user nice system idle iowait irq softirq steal (guest is in user)
    *total = all;
    *busy = all - v[3] - (n > 4 ? v[4] : 0);  // less idle and iowait
    return true;
#endif
}

// The threads a frame waits on, by what they do; nullptr for the rest
// (shader compiles, the watchdogs, the network: busy or not, the frame does
// not wait for them). The names are host_thread_set_name's and the game's own
// (hle/pthread.cpp), as perf_meter.cpp's roles read them.
const char* frame_thread(const char* name) {
    const auto starts = [name](const char* p) { return std::strncmp(name, p, std::strlen(p)) == 0; };
    if (std::strcmp(name, "main") == 0) return "game main";
    if (starts("GXRenderThread")) return "game render";
    if (starts("GXWorker")) return "game worker";
    if (starts("bb-cp")) return "GPU commands";
    if (std::strcmp(name, "bb-record") == 0) return "recording";
    if (std::strcmp(name, "bb-submit") == 0) return "submits";
    if (std::strcmp(name, "bb-present") == 0) return "presenter";
    if (starts("bb-tmask") || starts("bb-lean")) return "GPU command workers";
    return nullptr;
}

// Those threads' CPU time so far, and the clock's rate: 100 ns units on
// Windows (the threads host_thread_set_name named), clock ticks on Linux.
struct FrameThread {
    std::uint32_t tid;
    std::uint64_t ticks;
    const char* label;
};
double frame_thread_times(std::vector<FrameThread>& out) {
    out.clear();
#if defined(_WIN32)
    for (const HostThreadTime& h : host_thread_times()) {
        if (const char* label = frame_thread(h.name)) out.push_back({h.tid, h.ticks, label});
    }
    return 1e7;
#else
    // /proc/self/task listed every 2 s, the frame threads' stat read each time.
    static std::vector<std::pair<std::uint32_t, const char*>> watched;
    static std::uint64_t listed_at = 0;
    const std::uint64_t now = host_clock_monotonic_ns();
    char path[64];
    if (watched.empty() || now - listed_at >= 2'000'000'000ull) {
        listed_at = now;
        watched.clear();
        if (DIR* d = opendir("/proc/self/task")) {
            while (dirent* e = readdir(d)) {
                const int tid = std::atoi(e->d_name);
                if (tid <= 0) continue;
                std::snprintf(path, sizeof(path), "/proc/self/task/%d/comm", tid);
                std::FILE* f = std::fopen(path, "r");
                if (!f) continue;
                char name[32] = {};
                if (std::fgets(name, sizeof(name), f)) name[std::strcspn(name, "\n")] = 0;
                std::fclose(f);
                if (const char* label = frame_thread(name)) watched.push_back({static_cast<std::uint32_t>(tid), label});
            }
            closedir(d);
        }
    }
    for (const auto& [tid, label] : watched) {
        std::snprintf(path, sizeof(path), "/proc/self/task/%u/stat", tid);
        std::FILE* f = std::fopen(path, "r");
        if (!f) continue;
        char buf[512];
        const std::size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        buf[n] = 0;
        const char* close = std::strrchr(buf, ')');  // the name may hold spaces
        unsigned long long utime = 0, stime = 0;
        if (!close || std::sscanf(close + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %llu %llu", &utime, &stime) != 2) continue;
        out.push_back({tid, utime + stime, label});
    }
    static const double hz = static_cast<double>(sysconf(_SC_CLK_TCK));
    return hz;
#endif
}

// Readings a tenth of a second apart, each compared with the oldest still
// inside the last half second: a frame's own share jumps (the system's
// 15.6 ms ticks, the GPU meter's late spans), Task Manager's moves once a
// second.
constexpr std::uint64_t kUseWindowNs = 500'000'000ull, kReadEveryNs = 100'000'000ull;
struct Reading {
    std::uint64_t at = 0;
    std::uint64_t cpu_busy = 0, cpu_total = 0;  // the whole CPU's (system_cpu_times)
    std::vector<FrameThread> threads;
    double thread_rate = 1.0;
    std::uint64_t gpu_busy = 0, frames = 0;     // the GPU meter's ns, the frames shown so far
    bool cpu = false, gpu = false;
};
struct Readings {
    static constexpr int kN = 16;
    Reading r[kN];
    int head = 0, count = 0;
    Reading& next() {
        Reading& x = r[head];
        head = (head + 1) % kN;
        if (count < kN) ++count;
        return x;
    }
    const Reading& newest() const { return r[(head + kN - 1) % kN]; }
    // The oldest inside the window, else the one before the newest; nullptr before two.
    const Reading* base(std::uint64_t now) const {
        if (count < 2) return nullptr;
        const Reading* b = &r[(head + kN - 2) % kN];
        for (int k = count; k >= 2; --k) {
            const Reading& x = r[(head + kN - k) % kN];
            if (now - x.at <= kUseWindowNs) {
                b = &x;
                break;
            }
        }
        return b;
    }
};
Readings g_readings;  // the presenter's thread alone
std::uint64_t g_frames_shown = 0;
// The figures the last reading gave, pushed a bar a frame until the next.
float g_cpu_thread_pct = -1.0f, g_cpu_all_pct = -1.0f, g_gpu_pct = -1.0f;

void take_reading(const HostSettings& h, std::uint64_t now) {
    Reading& x = g_readings.next();
    x.at = now;
    x.frames = g_frames_shown;
    x.cpu = h.cpu_busy_graph && system_cpu_times(&x.cpu_busy, &x.cpu_total);
    if (h.cpu_busy_graph) x.thread_rate = frame_thread_times(x.threads);
    else x.threads.clear();
    const GpuBusy b = h.gpu_busy_graph ? host_gpu_busy() : GpuBusy{};
    x.gpu = b.on;
    x.gpu_busy = b.busy_ns;
    const Reading* from = g_readings.base(now);
    g_cpu_thread_pct = g_cpu_all_pct = g_gpu_pct = -1.0f;
    char cpu_note[48] = {}, gpu_note[48] = {};
    if (!from || now <= from->at) return;
    const double secs = static_cast<double>(now - from->at) * 1e-9;
    if (x.cpu && from->cpu && x.cpu_total > from->cpu_total && x.cpu_busy >= from->cpu_busy)
        g_cpu_all_pct = static_cast<float>(std::clamp(
            100.0 * static_cast<double>(x.cpu_busy - from->cpu_busy) / static_cast<double>(x.cpu_total - from->cpu_total), 0.0, 100.0));
    // The busiest frame thread: its CPU time against the wall clock's.
    const char* busiest = nullptr;
    double most = -1.0;
    for (const FrameThread& t : x.threads) {
        for (const FrameThread& o : from->threads) {
            if (o.tid != t.tid || t.ticks < o.ticks) continue;
            const double pct = 100.0 * static_cast<double>(t.ticks - o.ticks) / x.thread_rate / secs;
            if (pct > most) {
                most = pct;
                busiest = t.label;
            }
            break;
        }
    }
    if (busiest) {
        g_cpu_thread_pct = static_cast<float>(std::clamp(most, 0.0, 100.0));
        if (g_cpu_all_pct >= 0.0f)
            std::snprintf(cpu_note, sizeof(cpu_note), "%s %.0f%%  all %.0f%%", busiest, static_cast<double>(g_cpu_thread_pct),
                          static_cast<double>(g_cpu_all_pct));
        else std::snprintf(cpu_note, sizeof(cpu_note), "%s %.0f%%", busiest, static_cast<double>(g_cpu_thread_pct));
    }
    // The GPU's use, and its time a frame: the busy meter's time (bbhost's
    // work, on the GPU's own clock: host/gpu_busy.cpp) against the wall
    // clock's, and over the frames shown.
    if (x.gpu && from->gpu && x.gpu_busy >= from->gpu_busy) {
        const double busy = static_cast<double>(x.gpu_busy - from->gpu_busy);
        g_gpu_pct = static_cast<float>(std::clamp(100.0 * busy / static_cast<double>(now - from->at), 0.0, 100.0));
        if (x.frames > from->frames)
            std::snprintf(gpu_note, sizeof(gpu_note), "%.0f%%  %.1f ms a frame", static_cast<double>(g_gpu_pct),
                          busy * 1e-6 / static_cast<double>(x.frames - from->frames));
        else std::snprintf(gpu_note, sizeof(gpu_note), "%.0f%%", static_cast<double>(g_gpu_pct));
    }
    Layout& l = layout();
    std::lock_guard<std::mutex> lk(l.mu);
    std::memcpy(l.note[kGraphCpu], cpu_note, sizeof(cpu_note));
    std::memcpy(l.note[kGraphGpu], gpu_note, sizeof(gpu_note));
}

}  // namespace

void perf_graphs_frame_presented(bool fresh) {
    if (!fresh) return;
    // Present to present of the game's frames, as they went to the screen;
    // the first after the graph is turned on only starts the clock.
    static bool frame_was = false;
    static std::uint64_t last = 0;
    if (!s().frame_time_graph) {
        frame_was = false;
        return;
    }
    const std::uint64_t now = host_clock_monotonic_ns();
    if (frame_was && now > last) g_ring[kGraphFrame].push(static_cast<float>(static_cast<double>(now - last) * 1e-6));
    frame_was = true;
    last = now;
}

void perf_graphs_present(bool fresh) {
    if (!fresh) return;
    ++g_frames_shown;
    const HostSettings& h = s();
    const std::uint64_t now = host_clock_monotonic_ns();
    // The uses: a reading a tenth of a second (none while both are off), its
    // figures a bar a frame.
    static bool uses_were = false;
    if (!h.cpu_busy_graph && !h.gpu_busy_graph) {
        uses_were = false;
        return;
    }
    if (!uses_were) g_readings.count = 0;  // a fresh start: no window across the time off
    uses_were = true;
    if (g_readings.count == 0 || now - g_readings.newest().at >= kReadEveryNs) take_reading(h, now);
    if (h.cpu_busy_graph && g_cpu_thread_pct >= 0.0f) {
        g_ring_all.push(g_cpu_all_pct);  // first: the column under the line, read with its head
        g_ring[kGraphCpu].push(g_cpu_thread_pct);
    }
    if (h.gpu_busy_graph && g_gpu_pct >= 0.0f) g_ring[kGraphGpu].push(g_gpu_pct);
}

PerfGraphPlace perf_graph_place(int g) {
    Layout& l = layout();
    std::lock_guard<std::mutex> lk(l.mu);
    return l.place[std::clamp(g, 0, kGraphCount - 1)];
}

void perf_graph_set_place(int g, PerfGraphPlace p) {
    if (g < 0 || g >= kGraphCount) return;
    Layout& l = layout();
    std::lock_guard<std::mutex> lk(l.mu);
    l.place[g] = tidy(p);
    l.own[g] = true;
}

void perf_graph_reset(int g) {
    if (g < 0 || g >= kGraphCount) return;
    Layout& l = layout();
    std::lock_guard<std::mutex> lk(l.mu);
    l.place[g] = default_place(g);
    l.range[g] = kDefaultRange;
    l.own[g] = false;
}

void perf_graph_zoom(int g, int steps) {
    if (g != kGraphFrame || !steps) return;  // the uses are 0 to 100% always
    Layout& l = layout();
    std::lock_guard<std::mutex> lk(l.mu);
    // The wheel up shows less (a closer look), down more.
    l.range[g] = std::clamp(l.range[g] - steps, 0, kRangeCount - 1);
    l.own[g] = true;
}

void perf_graph_draw(int g, PerfGraphSink& out, float x, float y, float w, float h, float px) {
    if (g < 0 || g >= kGraphCount) return;
    Layout& l = layout();
    const bool use = g != kGraphFrame;  // CPU and GPU: % of the whole, 0 to 100
    float top_ms;
    {
        std::lock_guard<std::mutex> lk(l.mu);
        top_ms = use ? 100.0f : kRanges[l.range[g]];
    }
    // The panel: Agnosis's black at 170 with a thin outline.
    out.rect(x, y, w, h, 0x000000aau);
    const std::uint32_t edge = 0x5a5a6edcu;
    out.rect(x, y, w, px, edge);
    out.rect(x, y + h - px, w, px, edge);
    out.rect(x, y, px, h, edge);
    out.rect(x + w - px, y, px, h, edge);

    const float pad = 6.0f * px, text_scale = 0.55f, line_h = 24.0f * text_scale * px;
    const float gx = x + pad, gw = w - 2.0f * pad;
    const float gy = y + 4.0f * px + line_h + 3.0f * px, gh = y + h - 4.0f * px - gy;
    if (gw < 8.0f * px || gh < 8.0f * px) return;

    // The samples shown: a bar every 4 pixels, as Agnosis's 60 in 240.
    const int n = std::clamp(static_cast<int>(gw / (4.0f * px)), 8, kRing - 8);
    const float bw = gw / static_cast<float>(n);
    const Ring& r = g_ring[g];
    const std::uint32_t head = r.head.load(std::memory_order_acquire);
    float v[kRing];
    int count = 0;
    for (int i = 0; i < n; ++i) {
        const std::int64_t at = static_cast<std::int64_t>(head) - n + i;
        v[i] = at >= 0 ? r.ms[static_cast<std::uint32_t>(at) % kRing].load(std::memory_order_relaxed) : -1.0f;
        count += v[i] >= 0.0f;
    }

    // The label: what it is, and the last 30 samples' average with the worst
    // shown, four times a second.
    const std::uint64_t now = host_clock_monotonic_ns();
    char value[48];
    {
        std::lock_guard<std::mutex> lk(l.mu);
        if (now - l.value_at[g] >= 250'000'000ull || !l.value[g][0]) {
            double sum = 0.0;
            int k = 0;
            float worst = 0.0f;
            for (int i = n - 1; i >= 0; --i) {
                if (v[i] < 0.0f) continue;
                worst = std::max(worst, v[i]);
                if (k < 30) {
                    sum += v[i];
                    ++k;
                }
            }
            if (use && l.note[g][0]) std::memcpy(l.value[g], l.note[g], sizeof(l.value[g]));
            else if (k && use) std::snprintf(l.value[g], sizeof(l.value[g]), "%.0f%%  max %.0f%%", sum / k, static_cast<double>(worst));
            else if (k) std::snprintf(l.value[g], sizeof(l.value[g]), "%.1f ms  max %.1f", sum / k, static_cast<double>(worst));
            else l.value[g][0] = '\0';
            l.value_at[g] = now;
        }
        std::memcpy(value, l.value[g], sizeof(value));
    }
    out.text(gx, y + 4.0f * px, text_scale, 0xdce6f0ffu, kTitles[g]);
    if (value[0]) out.text(x + w - pad - out.text_width(text_scale, value), y + 4.0f * px, text_scale, 0xdce6f0ffu, value);

    const float bottom = gy + gh;
    const auto y_of = [&](float ms) { return bottom - std::min(ms / top_ms, 1.0f) * gh; };
    // Faint lines at 120, 60, 30 and 15 fps, those inside the range.
    const struct {
        float ms;
        std::uint32_t rgba;
    } lines[] = {{8.333f, 0x82c8ff50u}, {16.667f, 0x50a0f050u}, {33.333f, 0x6edc6e50u}, {66.667f, 0xe6a04650u}};
    if (use) {
        for (const float pct : {25.0f, 50.0f, 75.0f}) out.rect(gx, std::round(y_of(pct)), gw, px, 0x8c96a050u);
    } else {
        for (const auto& ln : lines)
            if (ln.ms < top_ms) out.rect(gx, std::round(y_of(ln.ms)), gw, px, ln.rgba);
    }

    if (!count) {
        const char* why = g == kGraphGpu && !host_gpu_busy().on ? "The GPU meter starts at the next start" : "Waiting for frames";
        out.text(gx, gy + gh * 0.5f - line_h * 0.5f, text_scale, 0x9aa4b0ffu, why);
        return;
    }

    // A column under each sample, then a line through their tops (Agnosis's
    // ribbon: each point pushed out along its neighbours' normal).
    struct P {
        float x, y;
        std::uint32_t col;
        bool on;
    } c[kRing];
    // The CPU graph's columns are the whole CPU's use, grey; its line the
    // busiest frame thread's. The others' columns are their line's.
    float all[kRing];
    if (g == kGraphCpu) {
        for (int i = 0; i < n; ++i) {
            const std::int64_t at = static_cast<std::int64_t>(head) - n + i;
            all[i] = at >= 0 ? g_ring_all.ms[static_cast<std::uint32_t>(at) % kRing].load(std::memory_order_relaxed) : -1.0f;
        }
    }
    for (int i = 0; i < n; ++i) {
        c[i].on = v[i] >= 0.0f;
        if (!c[i].on) continue;
        c[i].col = use ? use_band(v[i]) : band(v[i]);
        c[i].x = gx + (static_cast<float>(i) + 0.5f) * bw;
        c[i].y = std::min(y_of(v[i]), bottom - px);
        if (g == kGraphCpu) {
            if (all[i] >= 0.0f) {
                const float ty = std::min(y_of(all[i]), bottom - px);
                out.rect(gx + static_cast<float>(i) * bw, ty, bw, bottom - ty, 0x8c96aa5au);
            }
        } else {
            out.rect(gx + static_cast<float>(i) * bw, c[i].y, bw, bottom - c[i].y, with_alpha(c[i].col, 76));
        }
    }
    const float half = 1.5f * px;
    float ax[kRing], ay[kRing], bx[kRing], by[kRing];
    for (int i = 0; i < n; ++i) {
        if (!c[i].on) continue;
        const P& p0 = c[i > 0 && c[i - 1].on ? i - 1 : i];
        const P& p1 = c[i + 1 < n && c[i + 1].on ? i + 1 : i];
        float dx = p1.x - p0.x, dy = p1.y - p0.y;
        float len = std::sqrt(dx * dx + dy * dy);
        if (len < 1e-4f) {
            dx = 1.0f;
            dy = 0.0f;
            len = 1.0f;
        }
        ax[i] = c[i].x - dy / len * half;
        ay[i] = c[i].y + dx / len * half;
        bx[i] = c[i].x + dy / len * half;
        by[i] = c[i].y - dx / len * half;
    }
    for (int i = 1; i < n; ++i) {
        if (!c[i].on || !c[i - 1].on) continue;
        out.tri(ax[i - 1], ay[i - 1], bx[i - 1], by[i - 1], ax[i], ay[i], c[i].col);
        out.tri(bx[i - 1], by[i - 1], bx[i], by[i], ax[i], ay[i], c[i].col);
    }
}

namespace {

struct OverlaySink final : PerfGraphSink {
    void rect(float x, float y, float w, float h, std::uint32_t rgba) override { host_overlay_rect(x, y, w, h, rgba); }
    void tri(float x0, float y0, float x1, float y1, float x2, float y2, std::uint32_t rgba) override {
        host_overlay_tri(x0, y0, x1, y1, x2, y2, rgba);
    }
    void text(float x, float y, float scale, std::uint32_t rgba, const char* t) override { host_overlay_text(x, y, scale, rgba, t); }
    float text_width(float scale, const char* t) override { return host_overlay_text_width(scale, t); }
};

}  // namespace

void perf_graphs_overlay(float dw, float dh) {
    OverlaySink sink;
    for (int g = 0; g < kGraphCount; ++g) {
        if (!perf_graph_on(g)) continue;
        const PerfGraphPlace p = perf_graph_place(g);
        perf_graph_draw(g, sink, std::round(p.x * dw), std::round(p.y * dh), std::round(p.w * dw), std::round(p.h * dh), 1.0f);
    }
}

namespace {
std::mutex g_view_mu;
PerfGraphView g_view;
}  // namespace

void perf_graphs_set_view(const PerfGraphView& v) {
    std::lock_guard<std::mutex> lk(g_view_mu);
    g_view = v;
}

PerfGraphView perf_graphs_view() {
    std::lock_guard<std::mutex> lk(g_view_mu);
    return g_view;
}

void perf_graphs_parse(const char* key, const char* val) {
    for (int g = 0; g < kGraphCount; ++g) {
        if (std::strcmp(key, kKeys[g]) != 0) continue;
        PerfGraphPlace p;
        int range = kDefaultRange;
        if (std::sscanf(val, "%f %f %f %f %d", &p.x, &p.y, &p.w, &p.h, &range) < 4) return;
        Layout& l = layout();
        std::lock_guard<std::mutex> lk(l.mu);
        l.place[g] = tidy(PerfGraphPlace{clamp01(p.x), clamp01(p.y), p.w, p.h});
        l.range[g] = std::clamp(range, 0, kRangeCount - 1);
        l.own[g] = true;
        return;
    }
}

void perf_graphs_save(std::FILE* f) {
    Layout& l = layout();
    std::lock_guard<std::mutex> lk(l.mu);
    bool any = false;
    for (int g = 0; g < kGraphCount; ++g) any = any || l.own[g];
    if (!any) return;
    // x y w h (fractions of the display) and the range's step.
    std::fprintf(f, "[graphs]\n");
    for (int g = 0; g < kGraphCount; ++g) {
        if (!l.own[g]) continue;
        const PerfGraphPlace& p = l.place[g];
        std::fprintf(f, "%s = \"%.4f %.4f %.4f %.4f %d\"\n", kKeys[g], static_cast<double>(p.x), static_cast<double>(p.y),
                     static_cast<double>(p.w), static_cast<double>(p.h), l.range[g]);
    }
}
