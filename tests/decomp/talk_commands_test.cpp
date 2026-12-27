// The way of the talk scripts' commands (decomp/talk/commands.cpp) with
// command objects of the game's own class: its vtable and methods from the
// loaded eboot (tests/decomp/eboot_kit.h).
//
//   - The game's sub_243ffd0 run with numbers it does not have: it writes
//     nothing and calls nothing. That is what a command nobody has claimed
//     does with ours in place.
//   - Ours with random commands: the game's numbers go on to the game's
//     function as they came, a plugin's go to the plugin with the talker's id
//     and the values, and the others to nobody.
//
// Skips without the 1.09 eboot.
#include "decomp/talk/commands.cpp"

#include "decomp/events/own_lines.h"
#include "eboot_kit.h"
#include "host/script_hooks.h"

#include <cstdio>
#include <cstring>
#include <iterator>

// What the game's build provides, and the other halves of
// host/script_hooks.cpp.
void* thunk_wrap(void* fn) { return fn; }
int decomp_placed(const char* name) { return std::strcmp(name, "sub_243ffd0") == 0; }
bool (*g_registry)(BbTalkCall*) = nullptr;
int g_asked = 0;
bool ask_registry(BbTalkCall* c) { return ++g_asked, g_registry(c); }
void talk_call_host(const TalkCallHost& host) {
    g_registry = host.command;
    talk_command_host(&ask_registry);
}
bool talk_functions_asked() { return false; }
void event_line_host(const EventLineHost&) {}
bool event_lines_asked() { return false; }

namespace {

using talk_script::String;
using talk_script::Value;
using talk_script::kFloat;
using talk_script::kInt;
using talk_script::kString;

const char* const kTest = "decomp_talk_commands";
int g_bad = 0;
void bad(const char* what, long long a, long long b) {
    if (++g_bad <= 12) std::printf("%s: %s (%lld, %lld)\n", kTest, what, a, b);
}

// The game's command object, as its methods read it.
struct Command {
    std::uint64_t vtable = 0x56c7250;
    Value id;
    Value v[30];
    std::uint64_t pad;
    std::int32_t count;  // of v
    std::int32_t pad2;
};
static_assert(offsetof(Command, v) == 0x18 && offsetof(Command, count) == 0x200, "the game's command object");

struct Target {
    std::uint64_t vtable = 0x575aae0;
    std::uint64_t a[2];
    std::int32_t entity;
    std::int32_t b[9];
};
static_assert(offsetof(Target, entity) == 0x18, "the commands' target");

struct Case {
    Target target;
    Command command;
    std::uint8_t machine[64];
    String strings[30];
    std::uint16_t far_text[30][24];  // the texts too long for their string
};

struct Got {
    int game = 0, plugin = 0;
    const void *target = nullptr, *command = nullptr, *machine = nullptr;
};
Got g_got;
const Case* g_case = nullptr;
constexpr std::int32_t kOwn = 8;  // the plugin's: kOwnTalkCommands and the seven after it

GUEST_ABI void game_command(void* target, void* command, void* machine) { ++g_got.game, g_got.target = target, g_got.command = command, g_got.machine = machine; }

void plugin_command(BbTalkCall* c, void* user) {
    ++g_got.plugin;
    const Case& k = *g_case;
    if (c->size != sizeof(BbTalkCall) || c->id != static_cast<std::int32_t>(k.command.id.payload) || user != &g_got) bad("a command's call is wrong", c->id, c->size);
    if (c->entity != k.target.entity || static_cast<std::int32_t>(c->count) != k.command.count) bad("a command's talker or count is wrong", c->entity, c->count);
    for (std::uint32_t i = 0; i < c->count; ++i) {
        const BbTalkValue& got = c->args[i];
        const Value& v = k.command.v[i];
        const auto low = static_cast<std::uint32_t>(v.payload);
        if (v.type == kString) {
            const auto* s = reinterpret_cast<const String*>(v.payload);
            std::uint64_t capacity;
            std::memcpy(&capacity, s->text + 0x20, 8);
            const void* chars = capacity < 8 ? static_cast<const void*>(s->text + 8) : k.far_text[i];
            if (got.type != BB_TALK_TEXT || got.text != chars) bad("a text is wrong", c->id, i);
        } else if (v.type == kFloat) {
            if (got.type != BB_TALK_FLOAT || std::memcmp(&got.f, &low, 4) != 0) bad("a fraction is wrong", c->id, i);
        } else if (got.type != BB_TALK_INT || got.i != (v.type == kInt ? static_cast<std::int32_t>(low) : 0)) {
            bad("a number is wrong", c->id, i);
        }
    }
    c->result.i = 7;  // a command has no answer: nobody looks
}

void fill(Case* c, eboot_kit::Rng& rng, std::int32_t id) {
    auto* bytes = reinterpret_cast<std::uint8_t*>(c);
    for (std::size_t i = 0; i < sizeof *c; ++i) bytes[i] = static_cast<std::uint8_t>(rng.u32());
    c->target.vtable = Target{}.vtable;
    c->command.vtable = 0x56c7250;
    c->command.id = {static_cast<std::uint32_t>(id), kInt, 0};
    c->command.count = rng.chance(0.1) ? 30 : rng.range(0, 8);
    for (int i = 0; i < 30; ++i) {
        Value& v = c->command.v[i];
        const int kind = rng.range(0, 9);
        v.type = kind < 4 ? kInt : kind < 7 ? kFloat : kind < 9 ? kString : static_cast<std::uint32_t>(rng.range(4, 9));
        if (v.type != kString) continue;
        String* const s = &c->strings[i];
        v.payload = reinterpret_cast<std::uint64_t>(s);
        const std::uint64_t capacity = rng.chance(0.5) ? 7 : 23;
        const std::uint16_t* const far = c->far_text[i];
        std::memcpy(s->text + 0x20, &capacity, 8);
        if (capacity > 7) std::memcpy(s->text + 8, &far, 8);
    }
}

}  // namespace

int main() {
    eboot_kit::load(kTest);
    decomp_talk_commands_add();
    script_hooks::install();
    if (std::memcmp(eboot_kit::at(0x243ffd0), talk_script::kCommandEntry, sizeof talk_script::kCommandEntry) != 0) {
        std::printf("%s: sub_243ffd0 is not where the decomp expects it\n", kTest);
        return 1;
    }
    eboot_kit::Rng rng(0x434d44);
    static Case c, before;

    // The game's at numbers past its own.
    using CommandFn = GUEST_ABI void (*)(void*, void*, void*);
    static const std::int32_t kPast[] = {88, 89, 100, 255, 256, 1000, 0x7fffffff, -1, -88, INT32_MIN};
    for (const std::int32_t id : kPast) {
        fill(&c, rng, id);
        std::memcpy(&before, &c, sizeof c);
        eboot_kit::fn<CommandFn>(0x243ffd0)(&c.target, &c.command, c.machine);
        if (std::memcmp(&before, &c, sizeof c) != 0) bad("the game's writes at a number it does not have", id, 0);
    }

    // Ours.
    talk_script::g_game_command = &game_command;
    for (std::int32_t i = 0; i < kOwn; ++i)
        if (script_hooks::talk_command("test_lines", true, kOwnTalkCommands + i, &plugin_command, &g_got) != 0) bad("a claim was refused", i, 0);
    int games = 0, plugins = 0, nobodys = 0;
    for (int round = 0; round < 60000; ++round) {
        const int kind = rng.range(0, 9);
        const std::int32_t id = kind < 4   ? rng.range(0, kOwnTalkCommands - 1)
                                : kind < 8 ? kOwnTalkCommands + rng.range(-1, kOwn)
                                           : kPast[rng.range(0, static_cast<int>(std::size(kPast)) - 1)];
        fill(&c, rng, id);
        // The game's method cuts a fraction off.
        if (kind == 0) {
            const float f = static_cast<float>(id) + 0.5f;
            c.command.id = {0, kFloat, 0};
            std::memcpy(&c.command.id.payload, &f, 4);
        }
        const bool off = rng.chance(0.05);
        if (off) script_hooks::plugin_on("test_lines", false);
        std::memcpy(&before, &c, sizeof c);
        g_got = {};
        g_asked = 0;
        g_case = &c;
        talk_script::talk_command(&c.target, &c.command, c.machine);
        if (off) script_hooks::plugin_on("test_lines", true);
        const bool to_game = id < kOwnTalkCommands;
        const bool to_plugin = id >= kOwnTalkCommands && id < kOwnTalkCommands + kOwn && !off;
        if (g_got.game != to_game || g_got.plugin != to_plugin || g_asked != !to_game) bad("a command went the wrong way", id, g_got.game * 10 + g_got.plugin);
        if (to_game && (g_got.target != &c.target || g_got.command != &c.command || g_got.machine != c.machine)) bad("the game's command came otherwise", id, 0);
        if (std::memcmp(&before, &c, sizeof c) != 0) bad("a command was written to", id, 0);
        ++(to_game ? games : to_plugin ? plugins : nobodys);
    }
    std::printf("%s: %d commands the game's, %d a plugin's, %d nobody's; %d differ\n", kTest, games, plugins, nobodys, g_bad);
    return g_bad ? 1 : 0;
}
