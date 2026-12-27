// The event scripts' lines that are not the game's: an instruction of a bank
// the game has no functions for is the host's (host/script_hooks.cpp: the
// plugins'), if it knows it, before it is left out as the game leaves it out
// (decomp/events/interpreter.cpp).
#pragma once

#include "bbhost_plugin.h"

#include <cstdint>

// The game's own banks end at 2013. An instruction of a bank from here on is
// asked for, any other unknown one never.
constexpr std::int32_t kOwnEventBanks = 3000;

struct EventLine {
    BbEventCall call;   // as a plugin sees it: a condition's with its calls and waited, an instruction's without
    const void* event;  // the running event: what is kept for a waiting one is kept under it
    bool again;         // an instruction's: the event has waited at this line since an earlier frame
};

enum EventLineKind : std::uint32_t {
    kEventLineNobodys,    // left out
    kEventLineDone,       // an instruction: done, call.then and call.skip say how the event goes on
    kEventLineCondition,  // a condition: the event gets one that asks for its answer
};

// The host's side, called on the game's main thread, with the host's own
// thread state. Set once, before the game runs.
struct EventLineHost {
    EventLineKind (*line)(EventLine*) = nullptr;
    bool (*condition)(EventLine*) = nullptr;     // whether it holds; call.calls one more where somebody answered
    void (*restarted)(const void*) = nullptr;    // an event that waited at its first line starts over there
};
void event_line_host(const EventLineHost& host);
// Whether the interpreter in place asks: the game's own does not, and would
// run a line that waits for ever.
bool event_lines_asked();
