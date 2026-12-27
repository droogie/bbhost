// The talk scripts' commands (docs/decomp.md): sub_243ffd0, where a talk's
// state machine hands each command of a state - as it begins, goes on or
// ends - once its arguments are evaluated. The game has 88 of them (0 to 87),
// and these stay the game's: the call goes on to it. Past them it does
// nothing, and there the host is asked (decomp/talk/own_calls.h).
//
// The three arguments: the target (vtable 0x575aae0; the entity id of the one
// who talks at +0x18), the command (vtable 0x56c7250: its id at slot 3, its
// count of values with the id at slot 4, a value by its index at slot 5) and
// the machine, which the game's does not read.
#include "decomp/talk/evaluator.h"
#include "decomp/talk/own_calls.h"

#include "core/thunk.h"
#include "decomp/decomp.h"
#include "decomp/guest.h"

#include <cstdint>
#include <cstring>

using namespace decomp;

namespace talk_script {
namespace {

using CommandFn = GUEST_ABI void (*)(void* target, void* command, void* machine);
CommandFn g_game_command = nullptr;  // the trampoline into the game's

bool (*g_host_command)(BbTalkCall*) = nullptr;
using AskFn = GUEST_ABI std::uint32_t (*)(BbTalkCall*);
AskFn g_ask_command = nullptr;  // ask_command, through a thunk
GUEST_ABI std::uint32_t ask_command(BbTalkCall* call) { return g_host_command && g_host_command(call); }

constexpr std::size_t kTargetEntity = 0x18;
constexpr std::int32_t kMostArguments = 30;  // a command's room for values, without its id

template <class F>
F method(const void* object, std::size_t slot) {
    return reinterpret_cast<F>((*static_cast<void* const* const*>(object))[slot]);
}

DECOMP_LEAF void talk_command(void* target, void* command, void* machine) {
    using Number = GUEST_ABI std::int32_t (*)(const void*);
    using ValueAt = GUEST_ABI const Value* (*)(const void*, std::int32_t);
    const std::int32_t id = method<Number>(command, 3)(command);
    if (id < kOwnTalkCommands || !g_ask_command) {
        g_game_command(target, command, machine);
        return;
    }
    const std::int32_t values = method<Number>(command, 4)(command);
    BbTalkValue args[kMostArguments];
    BbTalkCall call{};
    call.size = sizeof call;
    call.id = id;
    std::memcpy(&call.entity, static_cast<const std::uint8_t*>(target) + kTargetEntity, 4);
    call.count = static_cast<std::uint32_t>(values < 1 ? 0 : values - 1 > kMostArguments ? kMostArguments : values - 1);
    call.args = args;
    call.result.type = BB_TALK_INT;
    for (std::uint32_t i = 0; i < call.count; ++i)
        args[i] = plugin_value(*method<ValueAt>(command, 5)(command, static_cast<std::int32_t>(i + 1)));
    g_ask_command(&call);
}

// push rbp; mov rbp, rsp; push r15, r14, r13, r12, rbx; sub rsp, 0x3c8.
constexpr std::uint8_t kCommandEntry[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                          0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0xc8, 0x03, 0x00, 0x00};

}  // namespace
}  // namespace talk_script

void talk_command_host(bool (*command)(BbTalkCall*)) { talk_script::g_host_command = command; }
bool talk_commands_asked() { return decomp_placed("sub_243ffd0") == 1; }

void decomp_talk_commands_add() {
    using namespace talk_script;
    g_ask_command = reinterpret_cast<AskFn>(thunk_wrap(reinterpret_cast<void*>(&ask_command)));
    DecompFunction f{"sub_243ffd0", "talk", 0x243ffd0, kCommandEntry, sizeof(kCommandEntry), reinterpret_cast<void*>(&talk_command),
                     DecompKind::Leaf};
    f.original = reinterpret_cast<void**>(&g_game_command);
    decomp_add(f);
}
