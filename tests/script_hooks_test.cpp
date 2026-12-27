// Plugin API 32's lines of the scripts (host/script_hooks.cpp, with the rules
// of host/plugin_calls.h) on their own, asked as the interpreters ask
// (decomp/events/own_lines.h, decomp/talk/own_calls.h; the interpreters
// themselves with a plugin's lines: tests/decomp/event_own_lines_test.cpp,
// talk_evaluator_test.cpp, talk_commands_test.cpp):
//   - refused: the game's numbers, a negative one, no name, a plugin that
//     does not say it changes the game (1); the game's own interpreter in
//     place (2); another plugin's number (3), an instruction's and a
//     condition's being the same one;
//   - claimed again with another function or as the other kind: the new one;
//     given back, only by the plugin that has it;
//   - an instruction answered "again": its count and seconds go on for that
//     event at that line, and begin anew anywhere else, after the event has
//     been started over, and for the next event at its address;
//   - nobody's, a plugin's that is off, one that threw: not called, and said
//     once;
//   - one that throws: the event goes on, a condition does not hold, a talk
//     function is 0; called again once claimed again;
//   - from inside a callback: itself given back, another claimed;
//   - given back by another thread while it runs: the call has ended when
//     that returns;
//   - a plugin unloaded: its lines go, the others stay;
//   - the log names a line's script by its file and counts what was called.
#include "host/script_hooks.h"

#include "decomp/events/own_lines.h"
#include "decomp/talk/own_calls.h"
#include "host/plugin_calls.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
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

// The interpreters' part.
EventLineHost g_events;
TalkCallHost g_talks;
bool g_events_ours = true, g_functions_ours = true, g_commands_ours = true;
}  // namespace

void event_line_host(const EventLineHost& host) { g_events = host; }
bool event_lines_asked() { return g_events_ours; }
void talk_call_host(const TalkCallHost& host) { g_talks = host; }
bool talk_functions_asked() { return g_functions_ours; }
bool talk_commands_asked() { return g_commands_ours; }

namespace {

namespace sh = script_hooks;
int kEvents[4];  // four events, by their addresses
std::uint32_t g_map = 0x18010000;

BbEventCall line_of(std::int32_t bank, std::int32_t id, std::int32_t line, float step) {
    BbEventCall c{};
    c.size = sizeof c;
    c.bank = bank;
    c.id = id;
    c.map = g_map;
    c.event = 12410800;
    c.line = line;
    c.step = step;
    return c;
}
struct Asked {
    EventLineKind kind;
    BbEventCall call;
};
// The interpreter at an instruction: `again` as it is there after a wait.
Asked ask(int event, std::int32_t bank, std::int32_t id, std::int32_t line = 3, bool again = false, float step = 0.5f) {
    EventLine l{line_of(bank, id, line, step), &kEvents[event], again};
    const EventLineKind k = g_events.line(&l);
    return {k, l.call};
}
struct Held {
    bool holds;
    std::uint32_t calls;
};
Held holds(std::int32_t bank, std::int32_t id, std::uint32_t calls = 0) {
    EventLine l{line_of(bank, id, 5, 0.25f), &kEvents[0], false};
    l.call.calls = calls;
    const bool h = g_events.condition(&l);
    return {h, l.call.calls};
}
struct Talked {
    bool somebody;
    BbTalkValue result;
};
Talked talk(bool (*host)(BbTalkCall*), std::int32_t id, int entity = 2410800) {
    static const BbTalkValue args[2] = {{BB_TALK_INT, 4, 4.0f, 0, nullptr}, {BB_TALK_FLOAT, 1, 1.5f, 0, nullptr}};
    BbTalkCall c{};
    c.size = sizeof c;
    c.id = id;
    c.entity = entity;
    c.count = 2;
    c.args = args;
    c.result.type = BB_TALK_INT;
    const bool s = host(&c);
    return {s, c.result};
}

// Callbacks.
std::vector<std::string> g_said;
std::uint32_t g_then = BB_EVENT_NEXT, g_skip = 0;
BbEventCall g_last;
void said(const char* who) { g_said.push_back(std::string(who) + ":" + (plugin_calls::t_in.plugin ? plugin_calls::t_in.plugin : "?") + ":" + (plugin_calls::t_in.what ? plugin_calls::t_in.what : "?")); }
void line_a(BbEventCall* c, void* user) {
    said(user ? static_cast<const char*>(user) : "a");
    g_last = *c;
    c->then = g_then;
    c->skip = g_skip;
}
void line_b(BbEventCall* c, void*) { said("b"), g_last = *c; }
void line_throws(BbEventCall* c, void*) {
    said("throws");
    c->then = BB_EVENT_AGAIN;
    c->skip = 4;
    throw std::runtime_error("no");
}
int cond_yes(const BbEventCall* c, void*) {
    said("yes");
    g_last = *c;
    return 7;  // anything but 0
}
int cond_throws(const BbEventCall*, void*) {
    said("cond throws");
    throw 5;
}
void talk_answer(BbTalkCall* c, void* user) {
    said("talk");
    CHECK(c->count == 2 && c->args[0].i == 4 && c->args[1].f == 1.5f && c->entity == 2410800);
    c->result.type = BB_TALK_FLOAT;
    c->result.f = user ? 2.5f : 1.25f;
}
void talk_throws(BbTalkCall* c, void*) {
    said("talk throws");
    c->result = {BB_TALK_FLOAT, 9, 9.0f, 0, nullptr};
    throw std::string("no");
}
using Said = std::vector<std::string>;
Said heard() {
    Said s;
    s.swap(g_said);
    return s;
}

void refusals() {
    CHECK(sh::event_instruction("one", true, 2999, 1, line_a, nullptr) == 1);
    CHECK(sh::event_instruction("one", true, 2000, 1, line_a, nullptr) == 1 && sh::event_instruction("one", true, -1, 1, line_a, nullptr) == 1);
    CHECK(sh::event_instruction("one", true, 3000, -1, line_a, nullptr) == 1 && sh::event_condition("one", true, 2999, 0, cond_yes, nullptr) == 1);
    CHECK(sh::talk_function("one", true, 62, talk_answer, nullptr) == 1 && sh::talk_function("one", true, -1, talk_answer, nullptr) == 1);
    CHECK(sh::talk_command("one", true, 87, talk_answer, nullptr) == 1 && sh::talk_command("one", true, -5, talk_answer, nullptr) == 1);
    CHECK(sh::event_instruction(nullptr, true, 3000, 1, line_a, nullptr) == 1 && sh::event_instruction("", true, 3000, 1, line_a, nullptr) == 1);
    CHECK(sh::event_instruction("one", false, 3000, 1, line_a, nullptr) == 1 && sh::event_condition("one", false, 3000, 1, cond_yes, nullptr) == 1);
    CHECK(sh::talk_function("one", false, 63, talk_answer, nullptr) == 1 && sh::talk_command("one", false, 88, talk_answer, nullptr) == 1);
    CHECK(sh::event_instruction("one", false, 3000, 1, nullptr, nullptr) == 0);  // nothing to give back
    g_events_ours = false;
    CHECK(sh::event_instruction("one", true, 3000, 1, line_a, nullptr) == 2 && sh::event_condition("one", true, 3000, 1, cond_yes, nullptr) == 2);
    CHECK(sh::talk_function("one", true, 63, talk_answer, nullptr) == 0 && sh::talk_command("one", true, 88, talk_answer, nullptr) == 0);
    g_events_ours = true;
    g_functions_ours = false;
    CHECK(sh::talk_function("one", true, 64, talk_answer, nullptr) == 2 && sh::talk_command("one", true, 89, talk_answer, nullptr) == 0);
    g_functions_ours = true;
    g_commands_ours = false;
    CHECK(sh::talk_command("one", true, 90, talk_answer, nullptr) == 2 && sh::talk_function("one", true, 65, talk_answer, nullptr) == 0);
    g_commands_ours = true;
    CHECK(ask(0, 3000, 1).kind == kEventLineNobodys);
    CHECK(talk(g_talks.function, 63).somebody && !talk(g_talks.function, 64).somebody && talk(g_talks.function, 65).somebody);
    CHECK(talk(g_talks.command, 88).somebody && talk(g_talks.command, 89).somebody && !talk(g_talks.command, 90).somebody);
    sh::drop_plugin("one");
    CHECK(!talk(g_talks.function, 63).somebody && !talk(g_talks.command, 88).somebody);
    heard();
}

void whose() {
    CHECK(sh::event_instruction("one", true, 3000, 1, line_a, nullptr) == 0);
    CHECK(sh::event_instruction("two", true, 3000, 1, line_b, nullptr) == 3 && sh::event_condition("two", true, 3000, 1, cond_yes, nullptr) == 3);
    CHECK(sh::event_instruction("two", true, 3000, 2, line_b, nullptr) == 0 && sh::event_instruction("two", true, 3001, 1, line_b, nullptr) == 0);
    CHECK(sh::event_instruction("two", true, 3000, 1, nullptr, nullptr) == 0);  // it is not two's to give back
    CHECK(ask(0, 3000, 1).kind == kEventLineDone && ask(0, 3000, 2).kind == kEventLineDone && ask(0, 3001, 1).kind == kEventLineDone);
    CHECK((heard() == Said{"a:one:event instruction", "b:two:event instruction", "b:two:event instruction"}));
    CHECK(plugin_calls::t_in.plugin == nullptr);
    // The same number with another function, with another user, as a condition.
    char c[] = "c";
    CHECK(sh::event_instruction("one", true, 3000, 1, line_b, nullptr) == 0);
    ask(0, 3000, 1);
    CHECK((heard() == Said{"b:one:event instruction"}));
    CHECK(sh::event_instruction("one", true, 3000, 1, line_a, nullptr) == 0 && sh::event_instruction("one", true, 3000, 1, line_a, c) == 0);
    ask(0, 3000, 1);
    CHECK((heard() == Said{"c:one:event instruction"}));
    CHECK(!holds(3000, 1).holds);  // an instruction is no condition
    CHECK(sh::event_condition("one", true, 3000, 1, cond_yes, nullptr) == 0);
    CHECK(ask(0, 3000, 1).kind == kEventLineCondition);
    CHECK(heard().empty());  // that is asked by itself
    const Held h = holds(3000, 1, 6);
    CHECK(h.holds && h.calls == 7 && g_last.calls == 6 && g_last.step == 0.25f && g_last.line == 5);
    CHECK((heard() == Said{"yes:one:event condition"}));
    // A function's and a command's numbers are their own.
    CHECK(sh::talk_function("one", true, 100, talk_answer, nullptr) == 0 && sh::talk_command("two", true, 100, talk_answer, c) == 0);
    CHECK(sh::talk_function("two", true, 100, talk_answer, nullptr) == 3 && sh::talk_command("one", true, 100, talk_answer, nullptr) == 3);
    const Talked f = talk(g_talks.function, 100), o = talk(g_talks.command, 100);
    CHECK(f.somebody && f.result.type == BB_TALK_FLOAT && f.result.f == 1.25f && o.somebody && o.result.f == 2.5f);
    CHECK((heard() == Said{"talk:one:talk function", "talk:two:talk command"}));
    // Given back, by either name of the kind.
    CHECK(sh::event_instruction("one", true, 3000, 1, nullptr, nullptr) == 0 && ask(0, 3000, 1).kind == kEventLineNobodys && !holds(3000, 1).holds);
    CHECK(sh::event_instruction("two", true, 3000, 1, line_b, nullptr) == 0 && ask(0, 3000, 1).kind == kEventLineDone);
    // A plugin that goes takes its own along.
    heard();
    sh::drop_plugin("two");
    CHECK(ask(0, 3000, 1).kind == kEventLineNobodys && ask(0, 3000, 2).kind == kEventLineNobodys && !talk(g_talks.command, 100).somebody);
    CHECK(talk(g_talks.function, 100).somebody);
    sh::drop_plugin("one");
    CHECK(!talk(g_talks.function, 100).somebody);
    heard();
}

void waiting() {
    CHECK(sh::event_instruction("one", true, 3000, 1, line_a, nullptr) == 0 && sh::event_instruction("one", true, 3000, 2, line_a, nullptr) == 0);
    const auto at = [](std::uint32_t calls, float waited) { return g_last.calls == calls && g_last.waited == waited; };
    g_then = BB_EVENT_AGAIN;
    CHECK(ask(0, 3000, 1, 3).call.then == BB_EVENT_AGAIN && at(0, 0));
    ask(0, 3000, 1, 3, true, 0.25f);
    CHECK(at(1, 0.25f));
    // Another event at the same line, and this one at another: their own.
    ask(1, 3000, 1, 3);
    CHECK(at(0, 0));
    ask(1, 3000, 1, 3, true, 1.0f);
    CHECK(at(1, 1.0f));
    ask(0, 3000, 1, 3, true, 0.5f);
    CHECK(at(2, 0.75f));
    ask(0, 3000, 2, 4, true);
    CHECK(at(0, 0));
    ask(0, 3000, 2, 4, true);
    CHECK(at(1, 0.5f));
    // There a second time, not from a wait.
    ask(0, 3000, 2, 4, false);
    CHECK(at(0, 0));
    ask(0, 3000, 2, 4, true);
    CHECK(at(1, 0.5f));
    // Started over from outside.
    g_events.restarted(&kEvents[0]);
    ask(0, 3000, 2, 4, true);
    CHECK(at(0, 0));
    ask(1, 3000, 1, 3, true, 1.0f);
    CHECK(at(2, 2.0f));  // the other goes on
    // The answer that ends the wait has the whole of it; after it nothing is kept.
    g_then = BB_EVENT_NEXT, g_skip = 5;
    const Asked done = ask(1, 3000, 1, 3, true, 1.0f);
    CHECK(at(3, 3.0f) && done.call.then == BB_EVENT_NEXT && done.call.skip == 5);
    ask(1, 3000, 1, 3, true);
    CHECK(at(0, 0));
    g_skip = 0;
    // Off while it waits: nobody's, and the wait is over.
    g_then = BB_EVENT_AGAIN;
    ask(2, 3000, 1);
    sh::plugin_on("one", false);
    heard();
    CHECK(ask(2, 3000, 1, 3, true).kind == kEventLineNobodys && heard().empty());
    sh::plugin_on("one", true);
    CHECK(ask(2, 3000, 1, 3, true).kind == kEventLineDone && at(0, 0));
    g_then = BB_EVENT_NEXT;
    sh::drop_plugin("one");
    heard();
}

void throwing() {
    CHECK(sh::event_instruction("one", true, 3000, 1, line_throws, nullptr) == 0 && sh::event_condition("one", true, 3000, 2, cond_throws, nullptr) == 0);
    CHECK(sh::talk_function("one", true, 63, talk_throws, nullptr) == 0 && sh::talk_command("one", true, 88, talk_throws, nullptr) == 0);
    CHECK(sh::event_instruction("one", true, 3000, 3, line_a, nullptr) == 0);
    const Asked a = ask(0, 3000, 1);
    CHECK(a.kind == kEventLineDone && a.call.then == BB_EVENT_NEXT && a.call.skip == 0);  // it goes on
    CHECK(!holds(3000, 2).holds);
    const Talked f = talk(g_talks.function, 63), c = talk(g_talks.command, 88);
    CHECK(f.somebody && f.result.type == BB_TALK_INT && f.result.i == 0 && c.somebody);
    CHECK((heard() == Said{"throws:one:event instruction", "cond throws:one:event condition", "talk throws:one:talk function", "talk throws:one:talk command"}));
    CHECK(plugin_calls::t_in.plugin == nullptr);
    // Not again; the plugin's others are.
    CHECK(ask(0, 3000, 1).kind == kEventLineNobodys && !holds(3000, 2, 1).holds && holds(3000, 2, 1).calls == 1);
    CHECK(!talk(g_talks.function, 63).somebody && !talk(g_talks.command, 88).somebody);
    CHECK(heard().empty() && ask(0, 3000, 3).kind == kEventLineDone);
    // Claimed again.
    CHECK(sh::event_instruction("one", true, 3000, 1, line_throws, nullptr) == 0 && ask(0, 3000, 1).kind == kEventLineDone);
    CHECK((heard() == Said{"a:one:event instruction", "throws:one:event instruction"}));
    sh::drop_plugin("one");
}

void off() {
    CHECK(sh::event_instruction("one", true, 3000, 1, line_a, nullptr) == 0 && sh::event_condition("one", true, 3000, 2, cond_yes, nullptr) == 0);
    CHECK(sh::talk_function("one", true, 63, talk_answer, nullptr) == 0 && sh::event_instruction("two", true, 3000, 3, line_b, nullptr) == 0);
    sh::plugin_on("one", false);
    CHECK(ask(0, 3000, 1).kind == kEventLineNobodys && ask(0, 3000, 2).kind == kEventLineNobodys && !holds(3000, 2, 3).holds && holds(3000, 2, 3).calls == 3);
    CHECK(!talk(g_talks.function, 63).somebody && ask(0, 3000, 3).kind == kEventLineDone);
    CHECK(sh::event_instruction("two", true, 3000, 1, line_b, nullptr) == 3);  // still one's
    CHECK((heard() == Said{"b:two:event instruction"}));
    sh::plugin_on("one", true);
    CHECK(ask(0, 3000, 1).kind == kEventLineDone && ask(0, 3000, 2).kind == kEventLineCondition && holds(3000, 2).holds && talk(g_talks.function, 63).somebody);
    // One that is off as it claims, and one unloaded while it is off.
    sh::plugin_on("three", false);
    CHECK(sh::event_instruction("three", true, 3000, 4, line_a, nullptr) == 0 && ask(0, 3000, 4).kind == kEventLineNobodys);
    sh::drop_plugin("three");
    CHECK(sh::event_instruction("three", true, 3000, 4, line_a, nullptr) == 0 && ask(0, 3000, 4).kind == kEventLineDone);
    for (const char* p : {"one", "two", "three"}) sh::drop_plugin(p);
    heard();
}

// From inside a callback.
void line_leaves(BbEventCall* c, void*) {
    said("leaves");
    CHECK(sh::event_instruction("one", true, 3000, 1, nullptr, nullptr) == 0);
    CHECK(sh::event_instruction("one", true, 3000, 2, line_b, nullptr) == 0);
    CHECK(ask(3, 3000, 2).kind == kEventLineDone);  // asked for another event from in here
    CHECK(std::strcmp(plugin_calls::t_in.what, "event instruction") == 0 && std::strcmp(plugin_calls::t_in.plugin, "one") == 0);
    c->then = BB_EVENT_END;
}
void inside() {
    CHECK(sh::event_instruction("one", true, 3000, 1, line_leaves, nullptr) == 0);
    const Asked a = ask(0, 3000, 1);
    CHECK(a.kind == kEventLineDone && a.call.then == BB_EVENT_END);
    CHECK((heard() == Said{"leaves:one:event instruction", "b:one:event instruction"}));
    CHECK(ask(0, 3000, 1).kind == kEventLineNobodys && ask(0, 3000, 2).kind == kEventLineDone);
    sh::drop_plugin("one");
    heard();
}

// What the log says of them; the last test, for the log goes to a file from here on.
void counted() {
    const std::filesystem::path file = std::filesystem::temp_directory_path() / ("script_hooks_test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const bool to_file = std::freopen(file.string().c_str(), "w", stderr) != nullptr;
    CHECK(to_file);
    if (!to_file) return;
    CHECK(sh::event_instruction("one", true, 3000, 1, line_a, nullptr) == 0 && sh::event_condition("one", true, 3000, 2, cond_yes, nullptr) == 0);
    CHECK(sh::talk_function("one", true, 63, talk_answer, nullptr) == 0 && sh::talk_command("one", true, 90, talk_answer, nullptr) == 0);
    g_map = 0x18ffffff;
    ask(0, 3000, 1), ask(0, 3000, 1);
    g_map = 0xffffffff;
    ask(0, 3000, 2);  // the question whose it is: not a call
    holds(3000, 2), holds(3000, 2), holds(3000, 2);
    g_map = 0x1e00010c;
    ask(0, 3999, 9);
    talk(g_talks.function, 63);
    sh::report();
    std::fflush(stderr);
    std::ifstream in(file);
    const std::string log{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    for (const char* line : {"one: event instruction 3000[1] first met: m24, event 12410800, line 3\n",
                             "one: event condition 3000[2] first met: common, event 12410800, line 5\n",
                             "event instruction 3999[9] (m30_00_01_12, event 12410800, line 3) is no plugin's here: ",
                             "one: event instruction 3000[1] was called 2 times\n", "one: event condition 3000[2] was called 3 times\n",
                             "one: talk function 63 was called 1 times\n", "one: talk command 90 was called 0 times\n"})
        if (log.find(line) == std::string::npos) {
            std::printf("not in the log: %s\n", line);
            CHECK(!"every line in the log");
        }
    in.close();
    std::error_code e;
    std::filesystem::remove(file, e);
    sh::drop_plugin("one");
}

// Given back by another thread while the game's calls it.
std::atomic<int> g_running{0};
std::atomic<bool> g_alive{false};
std::atomic<long> g_calls{0}, g_after{0};
void line_slow(BbEventCall* c, void*) {
    ++g_running;
    if (!g_alive.load()) ++g_after;
    for (int i = 0; i < 200; ++i) std::atomic_signal_fence(std::memory_order_seq_cst);
    if (g_calls.load() % 64 == 0) std::this_thread::sleep_for(std::chrono::microseconds(100));
    if (!g_alive.load()) ++g_after;
    ++g_calls;
    c->then = BB_EVENT_AGAIN;
    --g_running;
}
int cond_slow(const BbEventCall*, void*) {
    ++g_running;
    if (!g_alive.load()) ++g_after;
    ++g_calls;
    --g_running;
    return 1;
}
void threads() {
    std::atomic<bool> stop{false};
    std::thread game([&] {
        bool again = false;
        while (!stop.load()) {
            again = ask(0, 3000, 1, 3, again).kind == kEventLineDone;
            holds(3000, 2);
        }
    });
    int left = 0;
    for (int round = 0; round < 400; ++round) {
        g_alive = true;
        CHECK(sh::event_instruction("one", true, 3000, 1, line_slow, nullptr) == 0 && sh::event_condition("one", true, 3000, 2, cond_slow, nullptr) == 0);
        const long from = g_calls.load();
        for (int i = 0; i < 100000 && g_calls.load() < from + 3; ++i) std::this_thread::yield();
        if (round % 2) {
            sh::drop_plugin("one");
        } else {
            sh::event_instruction("one", true, 3000, 1, nullptr, nullptr);
            sh::event_condition("one", true, 3000, 2, nullptr, nullptr);
        }
        left += g_running.load();
        g_alive = false;
    }
    stop = true;
    game.join();
    CHECK(left == 0 && g_after.load() == 0 && g_calls.load() > 1000);
    std::printf("threads: %ld calls over 400 rounds, %d running after they were given back, %ld made after it\n", g_calls.load(), left, g_after.load());
}

}  // namespace

int main() {
    sh::install();
    refusals();
    whose();
    waiting();
    throwing();
    off();
    inside();
    threads();
    counted();
    std::printf("script_hooks_test: %s\n", g_failed ? "FAILED" : "ok");
    return g_failed ? 1 : 0;
}
