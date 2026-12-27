// The talk scripts' functions and commands that are not the game's: past the
// game's last ones they are the host's (host/script_hooks.cpp: the plugins'),
// if it knows them. The game answers 0 to such a function (sub_243ad60) and
// does nothing at such a command (sub_243ffd0).
#pragma once

#include "bbhost_plugin.h"

#include <cstdint>

constexpr std::int32_t kOwnTalkFunctions = 63;  // the game's: 0 to 62
constexpr std::int32_t kOwnTalkCommands = 88;   // the game's: 0 to 87

// The host's side, called on the game's main thread with the host's own
// thread state. False: nobody's. Set once, before the game runs.
struct TalkCallHost {
    bool (*function)(BbTalkCall*) = nullptr;  // its answer in call->result
    bool (*command)(BbTalkCall*) = nullptr;
};
void talk_call_host(const TalkCallHost& host);
// Whether the talk scripts' evaluator and their commands' way ask it: not
// with the game's own versions in place.
bool talk_functions_asked();
bool talk_commands_asked();
