// The start's check of the hooks every frame is drawn through
// (core/start_hooks.h), without the game: a start goes on only with the 1.09
// eboot, every required packet writer placed, the GX trace's stub page made
// and every token hook it wants in place; otherwise the one message names
// what is missing and the unmodified 1.09 eboot.
//
// The mistake it makes in its mutant, caught:
// 1. a required writer the decomp refused taken as in place (the start goes
//    on with the game's writer, and the game waits for ever).
#define START_HOOKS_MUTANTS
#include "core/start_hooks.h"

#include <cstdio>
#include <string>

int g_start_hooks_mutant = 0;

namespace {

int g_failed = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failed;
    if (!g_start_hooks_mutant) std::printf("FAIL: %s\n", what);
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

start_hooks::Start complete() {
    start_hooks::Start s;
    s.eboot_109 = true;
    s.required = {"gnm_write_end_of_pipe_event", "gnm_wait_reg_mem", "gnm_write_occlusion_query"};
    s.placed = {"sub_2c4e6b0", "gnm_write_end_of_pipe_event", "gnm_wait_reg_mem", "gnm_write_occlusion_query"};
    s.trace_page = true;
    s.hooks_wanted = {"draw", "draw indexed", "dispatch"};
    s.hooks_placed = {"draw", "draw indexed", "dispatch"};
    return s;
}

void cases() {
    {
        const std::string m = start_hooks::message(complete());
        check(m.empty(), "everything in place: the game starts");
    }
    {
        start_hooks::Start s = complete();
        s.eboot_109 = false;
        const std::string m = start_hooks::message(s);
        check(!m.empty() && has(m, "1.09"), "another eboot: no start, and the message names the 1.09 eboot");
    }
    {
        start_hooks::Start s = complete();
        s.placed.erase(s.placed.begin() + 2);  // gnm_wait_reg_mem refused
        const std::string m = start_hooks::message(s);
        check(!m.empty(), "a required writer not placed: no start");
        check(has(m, "the packet writer gnm_wait_reg_mem "), "... and the message names it, as one writer");
        check(!has(m, "gnm_write_end_of_pipe_event"), "... and not the ones in place");
        check(has(m, "APP_VER 01.09"), "... and says what a player can do");
    }
    {
        start_hooks::Start s = complete();
        s.placed = {"gnm_write_end_of_pipe_event"};  // two required writers refused
        const std::string m = start_hooks::message(s);
        check(has(m, "the packet writers gnm_wait_reg_mem, gnm_write_occlusion_query "), "two writers not placed: the message names both");
    }
    {
        start_hooks::Start s = complete();
        s.placed.erase(s.placed.begin());  // a function that is not required, not placed
        check(start_hooks::message(s).empty(), "a function that is not required, not placed: the game starts");
    }
    {
        start_hooks::Start s = complete();
        s.trace_page = false;
        s.hooks_placed.clear();
        const std::string m = start_hooks::message(s);
        check(!m.empty() && has(m, "stub page"), "the trace's stub page not made: no start, and the message says so");
    }
    {
        start_hooks::Start s = complete();
        s.hooks_placed = {"draw", "dispatch"};  // the indexed draw's prologue not the expected one
        const std::string m = start_hooks::message(s);
        check(!m.empty() && has(m, "draw indexed"), "a token hook not in place: no start, and the message names its method");
    }
}

}  // namespace

int main() {
    cases();
    int failed = g_failed;
    static const char* const kMistakes[1] = {
        "a required writer the decomp refused taken as in place",
    };
    for (int m = 1; m <= 1; ++m) {
        g_failed = 0;
        g_start_hooks_mutant = m;
        cases();
        g_start_hooks_mutant = 0;
        if (g_failed == 0) {
            std::printf("FAIL: mistake %d (%s) not caught\n", m, kMistakes[m - 1]);
            ++failed;
        } else {
            std::printf("mistake %d (%s) caught: %d checks failed\n", m, kMistakes[m - 1], g_failed);
        }
    }
    std::printf(failed ? "start_hooks_test: %d failed\n" : "start_hooks_test: ok\n", failed);
    return failed ? 1 : 0;
}
