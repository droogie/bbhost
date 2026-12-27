#include "host/task_hooks.h"

#include "decomp/tasks/runner.h"
#include "host/plugin_calls.h"
#include "log.h"

#include <memory>
#include <vector>

namespace task_hooks {
namespace {

struct Entry : plugin_calls::Entry {
    int group = 0;
    bool after = false;
    BbTaskFn fn = nullptr;
};
using List = plugin_calls::List<Entry>;
List g_list;
bool g_asked[kTaskGroups][2] = {};  // the points asked for, under the list's lock

// The runner's points as the callbacks want them.
void ask_locked() {
    bool wanted[kTaskGroups][2] = {};
    for (const List::Ref& e : g_list.entries())
        if (g_list.called(*e)) wanted[e->group][e->after] = true;
    for (int g = 0; g < kTaskGroups; ++g)
        for (int a = 0; a < 2; ++a)
            if (wanted[g][a] != g_asked[g][a] && task_loop_point(g, a != 0, wanted[g][a])) g_asked[g][a] = wanted[g][a];
}

// The main thread, at a point asked for.
void run(int group, bool after, float step) {
    BbTask task{};
    task.size = sizeof(task);
    task.when = after ? BB_TASK_AFTER : BB_TASK_BEFORE;
    task.group = bb::SPRJ_TASK_GROUP_NAMES[group];
    task.step = step;
    List::Lock lk = g_list.lock();
    std::vector<List::Ref> now;
    for (const List::Ref& e : g_list.entries())
        if (e->group == group && e->after == after) now.push_back(e);
    for (const List::Ref& e : now) {
        if (!g_list.called(*e)) continue;
        if (g_list.make(lk, e, "on_task callback", [&](Entry& c) { c.fn(&task, c.user); })) continue;
        ask_locked();
        host_log("plugin: %s: its on_task callback %s %s threw: not called again, the game goes on", e->name.c_str(), after ? "after" : "before",
                 task_group_name(group));
    }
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
    const auto same = [&](const Entry& e) {
        return e.name == name && e.group == g && e.after == after && e.user == user && (!fn || e.fn == fn);
    };
    List::Lock lk = g_list.lock();
    if (!fn) {
        if (g_list.remove(lk, same, ask_locked)) host_log("plugin: %s: its on_task callback %s %s taken away", name, side, task_group_name(g));
        return 0;
    }
    if (const List::Ref e = g_list.find(same)) {
        if (e->thrown) host_log("plugin: %s: its on_task callback %s %s registered again after it threw", name, side, task_group_name(g));
        e->thrown = false;
        ask_locked();
        return 0;
    }
    task_loop_points(&run);
    if (!task_loop_point(g, after, g_asked[g][after])) {
        host_log("plugin: %s: on_task refused: the main loop's task list is the game's own in this run", name);
        return 2;
    }
    auto e = std::make_shared<Entry>();
    e->name = name;
    e->user = user;
    e->group = g;
    e->after = after;
    e->fn = fn;
    g_list.add(std::move(e));
    ask_locked();
    host_log("plugin: %s: an on_task callback %s %s", name, side, task_group_name(g));
    return 0;
}

void plugin_on(const std::string& name, bool on) {
    const List::Lock lk = g_list.lock();
    g_list.plugin_on(name, on);
    ask_locked();
}

void drop_plugin(const std::string& name) {
    List::Lock lk = g_list.lock();
    if (g_list.remove(lk, [&](const Entry& e) { return e.name == name; }, ask_locked)) host_log("plugin: %s: its on_task callbacks go with it", name.c_str());
    g_list.plugin_on(name, true);  // and that it was off is forgotten
}

}  // namespace task_hooks
