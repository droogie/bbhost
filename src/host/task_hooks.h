#pragma once

// Plugin API 32's on_task (include/bbhost_plugin.h): the callbacks plugins
// register before and after the groups of the main loop's task list, and the
// call that runs them at the runner's points (decomp/tasks/runner.h). A point
// is asked for only while a plugin that is on has a callback there: without
// one the list runs as if there were none.
//
// Every call is on the game's main thread, one after the other in the order
// they were registered. A removal (on_task with no fn, a plugin taken away)
// from another thread waits until a call of that callback has returned, so
// once it returns the callback is not running and is not called again. From
// inside a callback nothing waits: it may take itself or another away, and
// one it registers is called from the next time its point is reached.

#include "bbhost_plugin.h"

#include <cstdint>
#include <string>

namespace task_hooks {

// on_task's answer: 0; 1 for a bad argument; 2, logged, with the game's own
// version of the list in place, which has no points.
int add(const char* name, const char* group, std::uint32_t when, BbTaskFn fn, void* user);

// A plugin turned on or off (a live switch; a visitor is off): its callbacks
// called or not.
void plugin_on(const std::string& name, bool on);
// A plugin unloaded: its callbacks go.
void drop_plugin(const std::string& name);

// The plugin whose callback is running on this thread, or null (the crash report).
const char* in_call();

}  // namespace task_hooks
