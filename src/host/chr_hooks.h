#pragma once

// Plugin API 33's on_chr_update (include/bbhost_plugin.h): the callbacks with
// which plugins change how long a frame is for a character, and the call that
// runs them at the point the characters' frame has for it
// (decomp/chr/chr_frame.h). The point is asked for only while a plugin that is
// on has a callback: without one the frame runs as if there were none.
//
// Every call is on the game's main thread. The characters come in the order of
// the game's list, each to every callback in the order these were registered.
// What a callback may do and what a removal promises: host/plugin_calls.h. One
// that a callback registers is called from the next frame on.

#include "bbhost_plugin.h"

#include <string>

namespace chr_hooks {

// on_chr_update's answer, with a line in the log but for 0: 0; 1 for a bad
// argument or a plugin that does not say it changes the game (`gameplay`); 2
// with the game's own version of the characters' frame in place, which has no
// point.
int add(const char* name, bool gameplay, BbChrUpdateFn fn, void* user);

// A plugin turned on or off (a visitor is off): its callbacks called or not.
void plugin_on(const std::string& name, bool on);
// A plugin unloaded: its callbacks go.
void drop_plugin(const std::string& name);

}  // namespace chr_hooks
