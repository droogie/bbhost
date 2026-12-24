// The example for plugin API 32's on_task: what one frame of the game's main
// loop is made of. Every so many frames it logs that frame's task groups in
// the order they ran, with the milliseconds of those that took 0.05 or more,
// and in which of them the host's other callbacks came: on_camera, on_view,
// the event flags that changed, the draws.
//
//   [frame_points]
//   every = 600      # frames from one listing to the next
//
// Built beside bbhost as build/frame_points.so (.dll), never into
// build/plugins/: copy it into a plugins folder and it loads at the next
// start.
#include "bbhost/engine/sprj/task.hpp"
#include "bbhost/sdk.hpp"

#include <atomic>
#include <chrono>
#include <map>
#include <string>
#include <vector>

extern "C" BB_PLUGIN_EXPORT const BbPluginInfo bb_plugin_info = {BB_PLUGIN_API_VERSION,
                                                                0,
                                                                "frame_points",
                                                                "Frame points",
                                                                "1.0.0",
                                                                "bbhost",
                                                                "Logs what a frame of the game's main loop is made of."};

namespace {

bb::Plugin g;

// A frame's marks in the order they were made: on the main thread but for the
// draws', which come from the threads that record them.
enum What { kFrame, kBefore, kAfter, kCamera, kView, kFlag, kDraw };
struct Mark {
    What what;
    int group;
    std::chrono::steady_clock::time_point at;
};
Mark marks[1 << 15];
std::atomic<int> used{0};
std::atomic<bool> listing{false};
float step = 0;

void mark(What what, int group = -1) {
    if (!listing.load(std::memory_order_relaxed)) return;
    const int i = used.fetch_add(1, std::memory_order_relaxed);
    if (i < static_cast<int>(std::size(marks))) marks[i] = {what, group, std::chrono::steady_clock::now()};
}

const char* name_of(int group) { return bb::SPRJ_TASK_GROUP_NAMES[group]; }

void write_listing(unsigned long long frame) {
    const int n = std::min(used.load(), static_cast<int>(std::size(marks)));
    // Between two groups no task runs: what comes there is before the next.
    static const char* const kNames[] = {"", "", "", "on_camera", "on_view", "event flags", "draws"};
    std::map<What, std::map<std::string, int>> others;
    std::string groups;
    int in = -1;
    std::chrono::steady_clock::time_point since;
    for (int i = 0; i < n; ++i) {
        const Mark& m = marks[i];
        if (m.what == kBefore) {
            in = m.group;
            since = m.at;
        } else if (m.what == kAfter) {
            const double ms = std::chrono::duration<double, std::milli>(m.at - since).count();
            char b[32] = "";
            if (ms >= 0.05) std::snprintf(b, sizeof b, " %.2f", ms);
            groups += (groups.empty() ? "" : ", ") + std::string(name_of(m.group)) + b;
            in = -1;
        } else if (m.what != kFrame) {
            ++others[m.what][in < 0 ? "between two groups" : name_of(in)];
        }
    }
    g.log("frame %llu, its step %.4f s: %s", frame, step, groups.substr(0, 900).c_str());
    if (groups.size() > 900) g.log("frame %llu, the rest: %s", frame, groups.substr(900, 900).c_str());
    if (groups.size() > 1800) g.log("frame %llu, the rest: %s", frame, groups.substr(1800, 900).c_str());
    for (const auto& [what, where] : others) {
        std::string s;
        for (const auto& [group, count] : where) s += (s.empty() ? "" : ", ") + group + " " + std::to_string(count);
        g.log("frame %llu, %s in: %s", frame, kNames[what], s.substr(0, 900).c_str());
    }
}

}  // namespace

extern "C" BB_PLUGIN_EXPORT int bb_plugin_image(const BbHostApi* api) {
    if (!g.attach(api, 32)) return 1;
    const auto every = static_cast<unsigned long long>(std::max(1.0, g.config_number("every", 600)));
    static unsigned long long frames = 0;
    // on_frame comes before the first group: a listing goes from one to the next.
    g.every_frame([every] {
        if (listing.exchange(false)) write_listing(frames);
        if (++frames % every) return;
        used = 0;
        listing = true;
        mark(kFrame);
    });
    for (int group = 0; group < static_cast<int>(bb::SPRJ_TASK_GROUP_COUNT); ++group) {
        const bool ok = g.on_task(bb_plugin_info.name, name_of(group), BB_TASK_BEFORE, [group](const BbTask& t) {
            step = t.step;
            mark(kBefore, group);
        }) && g.on_task(bb_plugin_info.name, name_of(group), BB_TASK_AFTER, [group](const BbTask&) { mark(kAfter, group); });
        if (!ok) return 1;  // the host has said why
    }
    g.on_camera([](BbCamera&) { mark(kCamera); });
    g.on_event_flag([](std::uint32_t, bool) { mark(kFlag); });
    api->on_view([](BbCamera*, void*) { mark(kView); }, nullptr);
    api->on_draw(bb_plugin_info.name, [](const BbDraw*, BbDrawEdit*, void*) { mark(kDraw); }, nullptr);
    g.log("a frame's task groups every %llu frames", every);
    return 0;
}
