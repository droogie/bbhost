// Plugin API 32's on_task callbacks (host/task_hooks.cpp, with the rules of
// host/plugin_calls.h) on their own, with
// a stand-in for the runner that remembers which points are asked for and
// reaches them as a frame does:
//   - a group by the game's name and by the short one; one there is not, no
//     name, another `when` refused;
//   - the game's own list in place: refused with 2, and nothing kept;
//   - called in their order, with the group, the side and the step; a point
//     asked for only while something is called there;
//   - the same one twice is one; another function, user, side or group is
//     another;
//   - a plugin off is not called, and called again once on; one that was off
//     before it registered too;
//   - one that throws: caught, not called again until it is registered
//     again, the others still called;
//   - from inside a callback: itself taken away, a later one taken away (not
//     called any more in this round), a new one (from the next round on);
//   - taken away by another thread while it runs: on_task returns when the
//     call has, over hundreds of rounds against a thread that never stops
//     reaching the point;
//   - a plugin unloaded: its callbacks go, the others stay;
//   - plugin_calls::t_in names the plugin inside its callback only.
#include "host/task_hooks.h"

#include "decomp/tasks/runner.h"
#include "host/plugin_calls.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
int g_failed = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failed;                                                 \
        }                                                               \
    } while (0)

// The runner's part.
bool g_ours = true;  // the list is ours, not the game's
std::atomic<TaskPointFn> g_fn{nullptr};
std::atomic<bool> g_points[kTaskGroups][2];
int points() {
    int n = 0;
    for (auto& g : g_points) n += g[0].load() + g[1].load();
    return n;
}
void frame(float step = 1.0f / 30) {
    for (int g = 0; g < kTaskGroups; ++g)
        for (int after = 0; after < 2; ++after)
            if (g_points[g][after].load()) g_fn.load()(g, after != 0, step);
}
}  // namespace

void task_loop_points(TaskPointFn fn) { g_fn = fn; }
bool task_loop_point(int group, bool after, bool on) {
    if (group < 0 || group >= kTaskGroups || !g_ours) return false;
    g_points[group][after] = on;
    return true;
}

namespace {

std::vector<std::string> g_said;
struct Seen {
    std::string group;
    std::uint32_t when = 9;
    float step = 0;
    std::string plugin;
} g_seen;
void say(const BbTask* t, void* user) {
    CHECK(t->size == sizeof(BbTask) && t->reserved == 0);
    g_seen = {t->group, t->when, t->step, plugin_calls::t_in.plugin ? plugin_calls::t_in.plugin : ""};
    g_said.emplace_back(static_cast<const char*>(user));
}
void twice(const BbTask* t, void* user) { say(t, user), say(t, user); }
char kA[] = "a", kB[] = "b", kC[] = "c", kD[] = "d";
using Said = std::vector<std::string>;
Said said() {
    Said s;
    s.swap(g_said);
    return s;
}
int add(const char* plugin, const char* group, std::uint32_t when, BbTaskFn fn, void* user) { return task_hooks::add(plugin, group, when, fn, user); }

void arguments() {
    CHECK(add("one", "NoSuchStep", BB_TASK_BEFORE, say, kA) == 1 && add("one", nullptr, BB_TASK_BEFORE, say, kA) == 1);
    CHECK(add(nullptr, "MoveMapStep", BB_TASK_BEFORE, say, kA) == 1 && add("", "MoveMapStep", BB_TASK_BEFORE, say, kA) == 1);
    CHECK(add("one", "MoveMapStep", 2, say, kA) == 1);
    CHECK(add("one", "MoveMapStep", BB_TASK_BEFORE, nullptr, kA) == 0);  // nothing to take away
    g_ours = false;
    CHECK(add("one", "MoveMapStep", BB_TASK_BEFORE, say, kA) == 2);
    g_ours = true;
    CHECK(points() == 0);
    frame();
    CHECK(said().empty());
}

void order() {
    CHECK(add("one", "TaskLineIdx_InGame_MoveMapStep", BB_TASK_AFTER, say, kA) == 0);
    CHECK(add("two", "MoveMapStep", BB_TASK_AFTER, say, kB) == 0);
    CHECK(add("one", "MoveMapStep", BB_TASK_BEFORE, say, kC) == 0);
    CHECK(add("one", "PadStep", BB_TASK_AFTER, say, kD) == 0);
    CHECK(add("one", "MoveMapStep", BB_TASK_AFTER, say, kA) == 0);  // again: still one
    CHECK(points() == 3);
    frame(0.0125f);
    CHECK((said() == Said{"d", "c", "a", "b"}));
    CHECK(g_seen.group == "TaskLineIdx_InGame_MoveMapStep" && g_seen.when == BB_TASK_AFTER && g_seen.step == 0.0125f && g_seen.plugin == "two");
    CHECK(plugin_calls::t_in.plugin == nullptr);
    CHECK(add("one", "MoveMapStep", BB_TASK_AFTER, nullptr, kA) == 0 && points() == 3);  // two's is still there
    CHECK(add("one", "PadStep", BB_TASK_AFTER, nullptr, kD) == 0 && points() == 2);
    frame();
    CHECK((said() == Said{"c", "b"}));
    CHECK(add("one", "MoveMapStep", BB_TASK_BEFORE, twice, kC) == 0);  // the same user, another function
    frame();
    CHECK((said() == Said{"c", "c", "c", "b"}));
    CHECK(add("one", "MoveMapStep", BB_TASK_BEFORE, nullptr, kC) == 0 && points() == 1);  // both of that user
    CHECK(add("one", "MoveMapStep", BB_TASK_BEFORE, say, kC) == 0);
}

void on_and_off() {  // one: c before the map; two: b after it
    task_hooks::plugin_on("two", false);
    CHECK(points() == 1);
    frame();
    CHECK((said() == Said{"c"}));
    CHECK(add("two", "Flip", BB_TASK_BEFORE, say, kD) == 0 && points() == 1);  // while it is off
    task_hooks::plugin_on("two", true);
    task_hooks::plugin_on("two", true);
    CHECK(points() == 3);
    frame();
    CHECK((said() == Said{"c", "b", "d"}));
    task_hooks::drop_plugin("two");
    CHECK(points() == 1);
    task_hooks::plugin_on("one", false);
    CHECK(points() == 0);
    task_hooks::drop_plugin("one");  // and that it was off is forgotten
    CHECK(add("one", "Flip", BB_TASK_BEFORE, say, kA) == 0 && points() == 1);
    task_hooks::drop_plugin("one");
    CHECK(points() == 0);
}

bool g_throw = true;
void throws(const BbTask*, void*) {
    g_said.emplace_back("throws");
    if (g_throw) throw std::runtime_error("a plugin's mistake");
}
void a_throw() {
    CHECK(add("one", "CameraStep", BB_TASK_AFTER, throws, nullptr) == 0 && add("two", "CameraStep", BB_TASK_AFTER, say, kB) == 0);
    CHECK(add("one", "SoundStep", BB_TASK_AFTER, throws, nullptr) == 0 && points() == 2);
    frame();
    CHECK((said() == Said{"throws", "b", "throws"}));
    CHECK(points() == 1 && plugin_calls::t_in.plugin == nullptr);  // nothing is left at the sound's
    frame();
    CHECK((said() == Said{"b"}));
    g_throw = false;
    CHECK(add("one", "CameraStep", BB_TASK_AFTER, throws, nullptr) == 0);
    frame();
    CHECK((said() == Said{"throws", "b"}));
    task_hooks::drop_plugin("one");
    task_hooks::drop_plugin("two");
    CHECK(points() == 0);
}

void changes(const BbTask* t, void* user) {
    say(t, user);
    CHECK(add("one", "DrawBegin", BB_TASK_BEFORE, nullptr, user) == 0);  // itself
    CHECK(add("two", "DrawBegin", BB_TASK_BEFORE, nullptr, kB) == 0);    // the next one
    CHECK(add("one", "DrawBegin", BB_TASK_BEFORE, say, kD) == 0);        // a new one
    CHECK(std::strcmp(plugin_calls::t_in.plugin, "one") == 0);
}
void from_inside() {
    CHECK(add("one", "DrawBegin", BB_TASK_BEFORE, changes, kA) == 0 && add("two", "DrawBegin", BB_TASK_BEFORE, say, kB) == 0);
    CHECK(add("two", "DrawBegin", BB_TASK_BEFORE, say, kC) == 0);
    frame();
    CHECK((said() == Said{"a", "c"}));
    frame();
    CHECK((said() == Said{"c", "d"}));
    task_hooks::drop_plugin("one");
    task_hooks::drop_plugin("two");
    CHECK(points() == 0);
}

// What the plugin frees once on_task(…, NULL, …) has returned.
struct Life {
    std::atomic<bool> alive{true};
    std::atomic<int> calls{0}, dead{0};
};
void lives(const BbTask*, void* user) {
    Life& l = *static_cast<Life*>(user);
    if (!l.alive.load()) ++l.dead;
    ++l.calls;
    // Long enough that the other thread, which waits for the count, acts in the middle of it.
    for (const auto t0 = std::chrono::steady_clock::now(); std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(30);) {
    }
    if (!l.alive.load()) ++l.dead;
}
void from_another_thread() {
    std::atomic<bool> stop{false};
    std::thread main_loop([&] {
        while (!stop.load()) frame();
    });
    int called = 0, dead = 0;
    static Life life[2000];
    for (Life& l : life) {
        CHECK(add("one", "Flip", BB_TASK_AFTER, lives, &l) == 0);
        for (int i = 0; i < 10000 && !l.calls.load(); ++i) std::this_thread::yield();
        CHECK(add("one", "Flip", BB_TASK_AFTER, nullptr, &l) == 0);
        l.alive = false;
        called += l.calls.load() > 0;
    }
    stop = true;
    main_loop.join();
    for (Life& l : life) dead += l.dead.load();
    CHECK(dead == 0 && called > 1000);
    CHECK(points() == 0);
    std::printf("task_hooks_test: %d of 2000 callbacks called before they were taken away, %d after\n", called, dead);
}

}  // namespace

int main() {
    arguments();
    order();
    on_and_off();
    a_throw();
    from_inside();
    from_another_thread();
    std::printf("task_hooks_test: %s\n", g_failed ? "FAILED" : "ok");
    return g_failed ? 1 : 0;
}
