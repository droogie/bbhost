#include "host/pace_trace.h"

#include "core/host_clock.h"
#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace pace_trace {

std::atomic<bool> g_on{[] {
    const char* e = std::getenv("BBHOST_PACE_TRACE");
    return e && e[0] == '1';
}()};

namespace {

const char* const kName[kStages] = {"sim", "flip call", "recorded", "gpu done", "present", "presented"};

// One stage: its notes come from one thread at a time (the main loop, the
// render thread, the command processor, the flip's completer, the presenter),
// but not always the same one, so a lock - taken a few hundred times a second.
struct StageLog {
    std::mutex mu;
    std::uint64_t last_ns = 0;
    std::vector<float> ms;  // this window's intervals
};
StageLog g_stage[kStages];
std::atomic<std::uint64_t> g_window_start{0};
std::atomic<bool> g_marked{false};  // mark() says the lines: none by the clock
// Nothing presented yet (headless runs never present): the GPU's finished
// frames keep the 10 s windows instead.
std::atomic<bool> g_presented{false};
constexpr std::uint64_t kWindowNs = 10'000'000'000ull;
constexpr float kLongMs = 100.0f;  // a pause (a loading screen): not an interval

void line(const char* what) {
    char buf[1024];
    int at = 0;
    for (int s = 0; s < kStages; ++s) {
        std::vector<float> v;
        {
            std::lock_guard<std::mutex> lk(g_stage[s].mu);
            v.swap(g_stage[s].ms);
        }
        if (v.size() < 8) {
            at += std::snprintf(buf + at, sizeof(buf) - static_cast<std::size_t>(at), "%s%s -", s ? "; " : "", kName[s]);
            continue;
        }
        double change = 0.0;
        for (std::size_t i = 1; i < v.size(); ++i) change += std::fabs(static_cast<double>(v[i]) - static_cast<double>(v[i - 1]));
        change /= static_cast<double>(v.size() - 1);
        std::vector<float> sorted = v;
        std::sort(sorted.begin(), sorted.end());
        const auto pct = [&](double q) { return sorted[std::min(sorted.size() - 1, static_cast<std::size_t>(static_cast<double>(sorted.size()) * q))]; };
        at += std::snprintf(buf + at, sizeof(buf) - static_cast<std::size_t>(at), "%s%s %.2f/%.2f/%.2f ~%.2f (%zu)", s ? "; " : "", kName[s],
                            static_cast<double>(pct(0.5)), static_cast<double>(pct(0.9)), static_cast<double>(pct(0.99)), change, v.size());
        if (at > static_cast<int>(sizeof(buf)) - 160) break;
    }
    host_log("pace: %s, each stage's intervals in ms as median/p90/p99 ~frame-to-frame change (count): %s", what, buf);
}

}  // namespace

void note_slow(Stage s) {
    const std::uint64_t now = host_clock_monotonic_ns();
    {
        StageLog& st = g_stage[s];
        std::lock_guard<std::mutex> lk(st.mu);
        if (st.last_ns) {
            const float ms = static_cast<float>(static_cast<double>(now - st.last_ns) / 1e6);
            if (ms < kLongMs) st.ms.push_back(ms);
        }
        st.last_ns = now;
    }
    if (s == kPresented && !g_presented.load(std::memory_order_relaxed)) g_presented.store(true, std::memory_order_relaxed);
    const Stage clock = g_presented.load(std::memory_order_relaxed) ? kPresented : kGpuDone;
    if (s != clock || g_marked.load(std::memory_order_relaxed)) return;
    std::uint64_t start = g_window_start.load(std::memory_order_relaxed);
    if (!start) {
        g_window_start.store(now, std::memory_order_relaxed);
    } else if (now - start >= kWindowNs && g_window_start.compare_exchange_strong(start, now, std::memory_order_relaxed)) {
        line("the last 10 s");
    }
}

void report() {
    if (g_on.load(std::memory_order_relaxed)) line("at exit");
}

void mark(const char* what) {
    if (!g_on.load(std::memory_order_relaxed)) return;
    g_marked.store(true, std::memory_order_relaxed);
    if (what) {
        line(what);
    } else {
        for (StageLog& st : g_stage) {
            std::lock_guard<std::mutex> lk(st.mu);
            st.ms.clear();
        }
    }
}

}  // namespace pace_trace
