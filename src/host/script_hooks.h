#pragma once

// Plugin API 32's lines of the scripts (include/bbhost_plugin.h):
// instructions and conditions of the event scripts, functions and commands of
// the talk scripts that the game does not have, each given a meaning by the
// plugin that has claimed its number. The interpreters ask for them
// (decomp/events/own_lines.h, decomp/talk/own_calls.h); what nobody has
// claimed does what it does in the game, nothing, and the log says so once.
//
// Every call is on the game's main thread. What a callback may do and what a
// removal promises: host/plugin_calls.h.

#include "bbhost_plugin.h"

#include <cstdint>
#include <string>

namespace script_hooks {

// The interpreters ask here from now on. Before the game runs.
void install();

// The calls' answers: 0; 1 for a number that is the game's, a plugin that
// does not say it changes the game (`gameplay`), or a bad argument; 2 with
// the game's own interpreter in place; 3 when another plugin has the number.
// All but 0 are logged.
int event_instruction(const char* name, bool gameplay, std::int32_t bank, std::int32_t id, BbEventInstructionFn fn, void* user);
int event_condition(const char* name, bool gameplay, std::int32_t bank, std::int32_t id, BbEventConditionFn fn, void* user);
int talk_function(const char* name, bool gameplay, std::int32_t id, BbTalkFn fn, void* user);
int talk_command(const char* name, bool gameplay, std::int32_t id, BbTalkFn fn, void* user);

// A plugin turned on or off (a visitor is off): its lines are called or not.
void plugin_on(const std::string& name, bool on);
// A plugin unloaded: its lines go.
void drop_plugin(const std::string& name);

// The exit report: how often each was called.
void report();

}  // namespace script_hooks
