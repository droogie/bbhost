#include "host/script_hooks.h"

#include "decomp/events/own_lines.h"
#include "decomp/talk/own_calls.h"
#include "host/plugin_calls.h"
#include "log.h"

#include <cstdio>
#include <memory>
#include <set>
#include <tuple>
#include <unordered_map>

namespace script_hooks {
namespace {

enum class Kind { Instruction, Condition, Function, Command };

struct Claim {
    Kind kind;
    std::int32_t bank = 0, id = 0;  // a talk line's bank is 0
    BbEventInstructionFn instruction = nullptr;
    BbEventConditionFn condition = nullptr;
    BbTalkFn talk = nullptr;

    bool given() const { return instruction || condition || talk; }
    bool event() const { return kind == Kind::Instruction || kind == Kind::Condition; }
    // Instructions and conditions share their numbers.
    bool here(const Claim& o) const { return bank == o.bank && id == o.id && (event() ? o.event() : kind == o.kind); }
    bool same(const Claim& o) const {
        return kind == o.kind && instruction == o.instruction && condition == o.condition && talk == o.talk;
    }
};

struct Entry : plugin_calls::Entry {
    Claim claim;
    std::uint64_t calls = 0;
};
using List = plugin_calls::List<Entry>;
List g_list;

// The events that wait at an instruction (BB_EVENT_AGAIN), under the list's
// lock. One that goes while it waits leaves its entry behind, for the next
// event at its address: that one's first line is never "again", so nothing
// is taken over, and there are no more entries than addresses.
struct Waiting {
    std::int32_t line = 0;
    std::uint32_t calls = 0;
    float waited = 0;
};
std::unordered_map<const void*, Waiting> g_waiting;

std::set<std::tuple<int, std::int32_t, std::int32_t>> g_said;  // the numbers nobody answers, logged

const char* what(Kind kind) {
    switch (kind) {
    case Kind::Instruction: return "event instruction";
    case Kind::Condition: return "event condition";
    case Kind::Function: return "talk function";
    default: return "talk command";
    }
}

std::string text(const Claim& c) {
    char b[64];
    if (c.event()) std::snprintf(b, sizeof b, "%s %d[%d]", what(c.kind), c.bank, c.id);
    else std::snprintf(b, sizeof b, "%s %d", what(c.kind), c.id);
    return b;
}

// A script by its file's name: "m24_01_00_00", an area's "m24", "common".
std::string script(std::uint32_t map) {
    if (map == 0xffffffff) return "common";
    std::string s = "m";
    for (int shift = 24; shift >= 0 && (map >> shift & 0xff) != 0xff; shift -= 8) {
        char b[8];
        std::snprintf(b, sizeof b, shift == 24 ? "%02u" : "_%02u", map >> shift & 0xff);
        s += b;
    }
    return s;
}
std::string place(const BbEventCall& c) {
    return script(c.map) + ", event " + std::to_string(c.event) + ", line " + std::to_string(c.line);
}
std::string place(const BbTalkCall& c) { return "the talk of " + std::to_string(c.entity); }

int claim(const char* name, bool gameplay, const Claim& c, void* user) {
    const std::string line = text(c);
    const char* const who = name && name[0] ? name : "(no name)";
    const char* bad = nullptr;
    if (!name || !name[0]) bad = "a plugin's name is missing";
    else if (c.event() && c.bank < kOwnEventBanks) bad = "a plugin's banks begin at 3000";
    else if (c.kind == Kind::Function && c.id < kOwnTalkFunctions) bad = "the game's own functions go up to 62";
    else if (c.kind == Kind::Command && c.id < kOwnTalkCommands) bad = "the game's own commands go up to 87";
    else if (c.id < 0) bad = "its number is negative";
    else if (c.given() && !gameplay) bad = "only a plugin that says it changes the game (BB_PLUGIN_GAMEPLAY) can give a script's line a meaning";
    if (bad) {
        host_log("plugin: %s: %s refused: %s", who, line.c_str(), bad);
        return 1;
    }
    List::Lock lk = g_list.lock();
    if (!c.given()) {
        if (g_list.remove(lk, [&](const Entry& e) { return e.claim.here(c) && e.name == name; }, [] {}))
            host_log("plugin: %s: %s given back", name, line.c_str());
        return 0;
    }
    if (!(c.event() ? event_lines_asked() : c.kind == Kind::Function ? talk_functions_asked() : talk_commands_asked())) {
        host_log("plugin: %s: %s refused: the scripts run with the game's own interpreter in this run", name, line.c_str());
        return 2;
    }
    const List::Ref old = g_list.find([&](const Entry& e) { return e.claim.here(c); });
    if (old && old->name != name) {
        host_log("plugin: %s: %s refused: it is %s's (%s)", name, line.c_str(), old->name.c_str(), text(old->claim).c_str());
        return 3;
    }
    if (old && old->claim.same(c) && old->user == user) {
        if (old->thrown) host_log("plugin: %s: %s claimed again after it threw", name, line.c_str());
        old->thrown = false;
        return 0;
    }
    auto e = std::make_shared<Entry>();
    e->name = name;
    e->user = user;
    e->claim = c;
    g_list.add(std::move(e));
    host_log("plugin: %s: %s is its own%s", name, line.c_str(), old ? ", with another function than before" : "");
    if (old) g_list.remove(lk, [&](const Entry& x) { return &x == old.get(); }, [] {});
    return 0;
}

// The line's owner, when it is called; else null, said once.
template <class Call>
List::Ref owner(const Claim& c, const Call& call) {
    const List::Ref e = g_list.find([&](const Entry& x) { return x.claim.here(c); });
    if (e && g_list.called(*e)) return e;
    if (g_said.size() < 256 && g_said.insert({static_cast<int>(c.event() ? Kind::Instruction : c.kind), c.bank, c.id}).second)
        host_log("scripts: %s (%s) %s: left out, as the game leaves out what it does not know", text(e ? e->claim : c).c_str(), place(call).c_str(),
                 !e ? "is no plugin's here" : e->thrown ? ("threw in " + e->name).c_str() : ("belongs to " + e->name + ", which is off").c_str());
    return nullptr;
}

// About to be called for `call`.
template <class Call>
void met(Entry& e, const Call& call) {
    if (e.calls++ == 0) host_log("plugin: %s: %s first met: %s", e.name.c_str(), text(e.claim).c_str(), place(call).c_str());
}

void threw(const Entry& e, const char* then) {
    host_log("plugin: %s: its %s threw: not called again, %s", e.name.c_str(), text(e.claim).c_str(), then);
}

// ---- What the interpreters ask ----------------------------------------------

EventLineKind line(EventLine* l) {
    BbEventCall& c = l->call;
    const std::int32_t at = c.line;
    List::Lock lk = g_list.lock();
    Waiting now{at, 0, 0};
    if (const auto it = g_waiting.find(l->event); it != g_waiting.end()) {
        if (l->again && it->second.line == at) now = {at, it->second.calls + 1, it->second.waited + c.step};
        g_waiting.erase(it);
    }
    const List::Ref e = owner(Claim{Kind::Instruction, c.bank, c.id}, c);
    if (!e) return kEventLineNobodys;
    if (e->claim.kind == Kind::Condition) return kEventLineCondition;
    met(*e, c);
    c.calls = now.calls;
    c.waited = now.waited;
    if (!g_list.make(lk, e, what(Kind::Instruction), [&](Entry& x) { x.claim.instruction(&c, x.user); })) {
        c.then = BB_EVENT_NEXT;
        c.skip = 0;
        threw(*e, "the event goes on");
    }
    if (c.then == BB_EVENT_AGAIN) g_waiting[l->event] = now;
    return kEventLineDone;
}

bool condition(EventLine* l) {
    List::Lock lk = g_list.lock();
    const List::Ref e = owner(Claim{Kind::Condition, l->call.bank, l->call.id}, l->call);
    if (!e || e->claim.kind != Kind::Condition) return false;
    met(*e, l->call);
    bool holds = false;
    if (!g_list.make(lk, e, what(Kind::Condition), [&](Entry& x) { holds = x.claim.condition(&l->call, x.user) != 0; }))
        threw(*e, "it does not hold from here on");
    ++l->call.calls;
    return holds;
}

void restarted(const void* event) {
    const List::Lock lk = g_list.lock();
    g_waiting.erase(event);
}

bool talk(Kind kind, BbTalkCall* c) {
    List::Lock lk = g_list.lock();
    const List::Ref e = owner(Claim{kind, 0, c->id}, *c);
    if (!e) return false;
    met(*e, *c);
    const BbTalkValue zero = c->result;
    if (!g_list.make(lk, e, what(kind), [&](Entry& x) { x.claim.talk(c, x.user); })) {
        c->result = zero;
        threw(*e, kind == Kind::Function ? "it is 0 from here on" : "the talk goes on");
    }
    return true;
}
bool function(BbTalkCall* c) { return talk(Kind::Function, c); }
bool command(BbTalkCall* c) { return talk(Kind::Command, c); }

}  // namespace

void install() {
    event_line_host({&line, &condition, &restarted});
    talk_call_host({&function, &command});
}

int event_instruction(const char* name, bool gameplay, std::int32_t bank, std::int32_t id, BbEventInstructionFn fn, void* user) {
    Claim c{Kind::Instruction, bank, id};
    c.instruction = fn;
    return claim(name, gameplay, c, user);
}
int event_condition(const char* name, bool gameplay, std::int32_t bank, std::int32_t id, BbEventConditionFn fn, void* user) {
    Claim c{Kind::Condition, bank, id};
    c.condition = fn;
    return claim(name, gameplay, c, user);
}
int talk_function(const char* name, bool gameplay, std::int32_t id, BbTalkFn fn, void* user) {
    Claim c{Kind::Function, 0, id};
    c.talk = fn;
    return claim(name, gameplay, c, user);
}
int talk_command(const char* name, bool gameplay, std::int32_t id, BbTalkFn fn, void* user) {
    Claim c{Kind::Command, 0, id};
    c.talk = fn;
    return claim(name, gameplay, c, user);
}

void plugin_on(const std::string& name, bool on) {
    const List::Lock lk = g_list.lock();
    g_list.plugin_on(name, on);
}

void drop_plugin(const std::string& name) {
    List::Lock lk = g_list.lock();
    if (g_list.remove(lk, [&](const Entry& e) { return e.name == name; }, [] {})) host_log("plugin: %s: its lines of the scripts go with it", name.c_str());
    g_list.plugin_on(name, true);  // and that it was off is forgotten
}

void report() {
    const List::Lock lk = g_list.try_lock();
    if (!lk.owns_lock()) return;  // SIGTERM (main.cpp) may have come to the thread that holds it
    for (const List::Ref& e : g_list.entries())
        host_log("plugin: %s: %s was called %llu times", e->name.c_str(), text(e->claim).c_str(), static_cast<unsigned long long>(e->calls));
}

}  // namespace script_hooks
