#include "host/task_hooks.h"

#include "decomp/tasks/runner.h"
#include "log.h"

#include <algorithm>
#include <condition_variable>
#include <iterator>
#include <memory>
#include <mutex>
#include <vector>

namespace task_hooks {
namespace {

struct Entry {
    std::string name;
    int group = 0;
    bool after = false;
    BbTaskFn fn = nullptr;
    void* user = nullptr;
    bool gone = false;    // taken away: a call that has listed it does not call it
    bool thrown = false;  // it threw: not called until registered again
};
using Ref = std::shared_ptr<Entry>;

std::mutex g_mu;
std::vector<Ref> g_entries;      // under g_mu, in their order
std::vector<std::string> g_off;  // plugins that are off, under g_mu
Entry* g_running = nullptr;      // the one being called, under g_mu
std::condition_variable g_returned;
bool g_asked[kTaskGroups][2] = {};  // the points asked for, under g_mu
thread_local const char* t_in = nullptr;

bool called_locked(const Entry& e) { return !e.gone && !e.thrown && std::find(g_off.begin(), g_off.end(), e.name) == g_off.end(); }

bool ask_locked();

// The main thread, at a point asked for.
void run(int group, bool after, float step) {
    std::vector<Ref> now;
    std::unique_lock<std::mutex> lk(g_mu);
    for (const Ref& e : g_entries)
        if (e->group == group && e->after == after) now.push_back(e);
    const char* const outer = t_in;
    for (const Ref& e : now) {
        if (!called_locked(*e)) continue;
        Entry* const was = g_running;
        g_running = e.get();
        lk.unlock();
        BbTask task{};
        task.size = sizeof(task);
        task.when = after ? BB_TASK_AFTER : BB_TASK_BEFORE;
        task.group = bb::SPRJ_TASK_GROUP_NAMES[group];
        task.step = step;
        bool threw = false;
        t_in = e->name.c_str();
        try {
            e->fn(&task, e->user);
        } catch (...) {
            threw = true;
        }
        t_in = outer;
        lk.lock();
        g_running = was;
        g_returned.notify_all();
        if (threw && !e->thrown) {
            e->thrown = true;
            ask_locked();
            host_log("plugin: %s: its on_task callback at %s threw: taken away, the game goes on", e->name.c_str(), task.group);
        }
    }
}

// The runner's points as the entries want them. False: it has none.
bool ask_locked() {
    bool wanted[kTaskGroups][2] = {};
    for (const Ref& e : g_entries)
        if (called_locked(*e)) wanted[e->group][e->after] = true;
    for (int g = 0; g < kTaskGroups; ++g)
        for (int a = 0; a < 2; ++a) {
            if (wanted[g][a] == g_asked[g][a]) continue;
            if (!task_loop_point(g, a != 0, wanted[g][a])) return false;
            g_asked[g][a] = wanted[g][a];
        }
    return true;
}

// The entries `which` says go, and none of them is running after it.
template <class Which>
std::size_t remove_locked(std::unique_lock<std::mutex>& lk, Which which) {
    std::vector<Ref> gone;
    std::copy_if(g_entries.begin(), g_entries.end(), std::back_inserter(gone), which);
    if (gone.empty()) return 0;
    for (const Ref& e : gone) e->gone = true;
    g_entries.erase(std::remove_if(g_entries.begin(), g_entries.end(), which), g_entries.end());
    ask_locked();
    if (!t_in) g_returned.wait(lk, [&] { return std::none_of(gone.begin(), gone.end(), [](const Ref& e) { return e.get() == g_running; }); });
    return gone.size();
}

}  // namespace

int add(const char* name, const char* group, std::uint32_t when, BbTaskFn fn, void* user) {
    const int g = task_group_index(group);
    if (!name || !name[0] || g < 0 || when > BB_TASK_AFTER) {
        host_log("plugin: %s: on_task: %s", name && name[0] ? name : "(no name)",
                 g < 0 ? (std::string("no task group \"") + (group ? group : "") + "\"").c_str() : "a bad argument");
        return 1;
    }
    const bool after = when == BB_TASK_AFTER;
    const char* const side = after ? "after" : "before";
    std::unique_lock<std::mutex> lk(g_mu);
    const auto same = [&](const Ref& e) {
        return e->name == name && e->group == g && e->after == after && e->user == user && (!fn || e->fn == fn);
    };
    if (!fn) {
        if (remove_locked(lk, same)) host_log("plugin: %s: its on_task callback %s %s taken away", name, side, task_group_name(g));
        return 0;
    }
    if (const auto it = std::find_if(g_entries.begin(), g_entries.end(), same); it != g_entries.end()) {
        if ((*it)->thrown) host_log("plugin: %s: its on_task callback %s %s registered again after it threw", name, side, task_group_name(g));
        (*it)->thrown = false;
        ask_locked();
        return 0;
    }
    auto e = std::make_shared<Entry>();
    e->name = name;
    e->group = g;
    e->after = after;
    e->fn = fn;
    e->user = user;
    task_loop_points(&run);
    if (!task_loop_point(g, after, g_asked[g][after])) {
        host_log("plugin: %s: on_task refused: the main loop's task list is the game's own in this run", name);
        return 2;
    }
    g_entries.push_back(std::move(e));
    ask_locked();
    host_log("plugin: %s: an on_task callback %s %s", name, side, task_group_name(g));
    return 0;
}

void plugin_on(const std::string& name, bool on) {
    std::lock_guard<std::mutex> lk(g_mu);
    const auto it = std::find(g_off.begin(), g_off.end(), name);
    if (on && it != g_off.end()) g_off.erase(it);
    else if (!on && it == g_off.end()) g_off.push_back(name);
    ask_locked();
}

void drop_plugin(const std::string& name) {
    std::unique_lock<std::mutex> lk(g_mu);
    if (remove_locked(lk, [&](const Ref& e) { return e->name == name; })) host_log("plugin: %s: its on_task callbacks go with it", name.c_str());
    g_off.erase(std::remove(g_off.begin(), g_off.end(), name), g_off.end());
}

const char* in_call() { return t_in; }

}  // namespace task_hooks
