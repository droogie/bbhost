// The hooks bbhost draws through, checked once before the game runs
// (main.cpp). Nothing walks the game's command buffers any more: the command
// processor runs only what the recording side notes as it is written
// (host/host_lists.h) - our packet writers on the decomp list, which every
// completion and wait the game asks the GPU for goes through, and the GX
// trace's token hooks, from which every draw and dispatch is drawn. With one
// of them the game's own, or not in place, nothing is drawn and the game
// waits for ever at its first wait. So they are required: a switch that turns
// the decomp off keeps them (decomp/decomp.cpp), and a start where one is
// missing - a writer place() refused, a method the trace could not hook, the
// trace's stub page not made - stops before the game runs, with one plain
// message.
//
// Pure: tests/start_hooks_test.cpp drives the decision with a mistake it
// could make.
#pragma once

#include <algorithm>
#include <string>
#include <vector>

#ifdef START_HOOKS_MUTANTS
extern int g_start_hooks_mutant;
#define START_HOOKS_MUTANT(n) (g_start_hooks_mutant == (n))
#else
#define START_HOOKS_MUTANT(n) false
#endif

namespace start_hooks {

struct Start {
    bool eboot_109 = false;                 // the eboot is the 1.09 build every hook is an address in
    std::vector<std::string> required;      // the packet writers bbhost draws from (DecompFunction::required)
    std::vector<std::string> placed;        // the decomp list's functions in place (ours)
    bool trace_page = false;                // the GX trace's stub page was made
    std::vector<std::string> hooks_wanted;  // the GX methods the trace needs a token hook on
    std::vector<std::string> hooks_placed;  // those it has one on (its stub, or ours on the decomp list)
};

inline std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (const std::string& x : v) s += (s.empty() ? "" : ", ") + x;
    return s;
}

// What is missing, "" when every required hook is in place.
inline std::string missing(const Start& s) {
    if (!s.eboot_109) return "every hook (the eboot is not the 1.09 build they are addresses in)";
    std::vector<std::string> writers, hooks;
    for (const std::string& r : s.required) {
        if (std::find(s.placed.begin(), s.placed.end(), r) == s.placed.end()) writers.push_back(r);
    }
    for (const std::string& h : s.hooks_wanted) {
        if (std::find(s.hooks_placed.begin(), s.hooks_placed.end(), h) == s.hooks_placed.end()) hooks.push_back(h);
    }
    if (START_HOOKS_MUTANT(1)) writers.clear();  // a writer the decomp refused taken as in place
    std::string out;
    if (!writers.empty()) out = (writers.size() == 1 ? "the packet writer " : "the packet writers ") + join(writers);
    const auto add = [&out](const std::string& part) { out += (out.empty() ? "" : "; ") + part; };
    if (!s.trace_page) {
        add("the GX trace's token hooks (the trace was not armed: its stub page could not be made, or the image was not patched)");
    } else if (!hooks.empty()) {
        add("the token hooks on " + join(hooks));
    }
    return out;
}

// The message for the player when bbhost cannot draw this start, "" when it can.
inline std::string message(const Start& s) {
    const std::string what = missing(s);
    if (what.empty()) return {};
    return "bbhost cannot draw the game: " + what +
           " could not be put in place in the game's code, and every frame is drawn through them.\n\n"
           "bbhost runs the unmodified eboot.bin of Bloodborne's 1.09 update (CUSA00900, APP_VER 01.09), decrypted to an ELF. "
           "Use that eboot, with no patch baked into it, and turn off any mod whose patch file changes the game's code; then "
           "start again. If it still stops here, turn on Tooling and logging (or set BBHOST_LOG=1): the log then says why each "
           "was refused.";
}

}  // namespace start_hooks
