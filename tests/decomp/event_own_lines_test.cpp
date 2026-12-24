// The event scripts' lines that are a plugin's (decomp/events/own_lines.h,
// host/script_hooks.cpp) in the world of tests/decomp/event_world.h, where
// the game's interpreter and ours run the same scripts:
//
//   - twins: a random script as the game has it under the game's interpreter,
//     and the same script with some of its lines a plugin's under ours - a
//     skip, an end, a restart, nothing, a constant condition, a timer. Tick
//     by tick both events are at the same line with the same condition groups,
//     answers and latched bits, and did the same things in the same order:
//     bank functions called with the same time, broadcasts, restart records,
//     completion flags;
//   - lines nobody has claimed: under both interpreters, every byte alike;
//   - a plugin's lines answered at random - on, over a few lines, again, the
//     end, the start - while the event is ended and started over from outside
//     too, as the game's event system does it: each call at the line, with the
//     count and the seconds that a small model of the rules says, none missing
//     and none more.
//
// Skips without the 1.09 eboot.
#define EVENT_WORLD_TEST "decomp_event_own_lines"
#include "event_world.h"

#include "host/script_hooks.h"

#include <algorithm>
#include <string>

// The talk scripts' half of host/script_hooks.cpp is not here.
#include "decomp/talk/own_calls.h"
void talk_call_host(const TalkCallHost&) {}
bool talk_functions_asked() { return false; }
bool talk_commands_asked() { return false; }
// Both functions a plugin's line needs, ours.
bool g_placed = true;
int decomp_placed(const char*) { return g_placed ? 1 : 0; }

namespace {

const char* const kPlugin = "test_lines";
const std::uint64_t kUpdate = 0x16ecdc0;

void bad(const char* what, int a, int b) {
    if (++g_bad <= 12) std::printf("%s: %s (%d, %d)\n", kTest, what, a, b);
}
std::uint32_t bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

void update(Ev* ev, float dt) {
    const bb::FD4Time time{0, dt};
    reinterpret_cast<GUEST_ABI void (*)(Ev*, const bb::FD4Time*)>(kUpdate)(ev, &time);
}

// The game's event system ends an event or starts it over (sub_16efe90): the
// event's own function, then a step to where that leaves it.
void from_outside(Ev* ev, bool restart) {
    virt<EndFn>(ev, 0x30)(ev, restart ? 1u : 0u);
    std::uint8_t more = 1;
    reinterpret_cast<AdvanceFn>(kAdvance)(&ev->runtime_data, &more);
}

// ---- 1. Twins -----------------------------------------------------------------

// What a twin's plugin line does: the game's instruction it stands for.
enum Twin { kSkip, kEnd, kRestart, kNothing, kLabel, kUnknown, kConstant, kTimer };
struct TwinOp {
    std::int32_t bank, id;  // the game's
    Twin what;
    int logged;  // the bank function's place in the log, or -1: the dispatcher calls none
};
const TwinOp kTwins[] = {{1000, 3, kSkip, 6}, {1000, 4, kEnd, 6},     {1000, 2, kRestart, 6}, {3, 0, kNothing, 2},
                         {1014, 7, kLabel, -1}, {7, 0, kUnknown, -1}, {0, 1, kConstant, 0},   {1, 0, kTimer, 1}};
constexpr std::int32_t kTwinBank = 3000, kNobodys = 3900;

Ev* g_ev = nullptr;          // the event that runs
const std::vector<Line>* g_lines = nullptr;  // its script
std::vector<float> g_steps;  // every tick's time, this one's last

// A constant condition whose value a tick decides: the game's gets it written
// into its object between ticks, by the key kept beside it.
bool constant_now(std::uint32_t key) {
    std::uint32_t h = key * 2654435761u ^ static_cast<std::uint32_t>(g_steps.size()) * 40503u;
    h ^= h >> 15;
    return h % 5 < 2;
}
std::uint32_t key_of(const std::uint8_t* a) { return 0x1000000u | a[5] | a[6] << 8 | a[7] << 16; }

void log_like_the_game(int bank_index, std::int32_t id, float dt) {
    log(5, static_cast<std::uint64_t>(bank_index) << 32 | static_cast<std::uint32_t>(id),
        reinterpret_cast<std::uint64_t>(fx().dispatcher) ^ reinterpret_cast<std::uint64_t>(g_ev), bits(dt));
}

void twin_instruction(BbEventCall* c, void* user) {
    const TwinOp& op = *static_cast<const TwinOp*>(user);
    if (op.logged >= 0) log_like_the_game(op.logged, op.id, c->step);
    if (c->size != sizeof(BbEventCall) || c->calls || c->waited != 0 || c->args_size != 8 || c->then != BB_EVENT_NEXT || c->skip)
        bad("an instruction's call is not as described", c->bank, c->id);
    if (op.what == kSkip) c->skip = bb_event_u8(c, 0) % 3;
    if (op.what == kEnd) c->then = BB_EVENT_END;
    if (op.what == kRestart) c->then = BB_EVENT_RESTART;
}

int twin_condition(const BbEventCall* c, void* user) {
    const TwinOp& op = *static_cast<const TwinOp*>(user);
    if (c->calls == 0) log_like_the_game(op.logged, op.id, g_steps.back());
    // Made in one tick, asked again in every one since.
    float waited = 0;
    const std::size_t n = g_steps.size();
    if (c->calls >= n) bad("a condition asked more than once a tick", c->bank, static_cast<int>(c->calls));
    else for (std::size_t i = n - c->calls; i < n; ++i) waited += g_steps[i];
    if (bits(waited) != bits(c->waited) || bits(c->step) != bits(c->calls ? g_steps.back() : 0.0f))
        bad("a condition's time is wrong", c->bank, static_cast<int>(c->calls));
    if (c->line < 0 || c->line >= static_cast<std::int32_t>(g_lines->size()) || (*g_lines)[static_cast<std::size_t>(c->line)].bank != c->bank ||
        (*g_lines)[static_cast<std::size_t>(c->line)].id != c->id)
        bad("a condition's line is wrong", c->bank, c->line);
    if (op.what == kConstant) return constant_now(key_of(static_cast<const std::uint8_t*>(c->args)));
    // The game's timer counts down.
    float left = static_cast<float>(bb_event_u8(c, 1) % 4) * 0.0333333351f;
    for (std::size_t i = n - c->calls; i < n; ++i) left -= g_steps[i];
    return left <= 0;
}

// The game's constants between ticks (event_world.h makes them from the
// line's second byte; here from its key).
void set_constants(Ev* ev) {
    for (Group* g = ev->core.conditions.newest; g; g = g->older)
        for (Cond* c = g->conditions; c; c = c->next) {
            std::uint64_t vt;
            std::memcpy(&vt, c, 8);
            auto* b = reinterpret_cast<std::uint8_t*>(c);
            std::uint32_t key;
            std::memcpy(&key, b + 0x2c, 4);
            if (vt == kConstantVt && key) b[0x28] = constant_now(key);
        }
}

// Where an event stands and what it did, without the addresses: a plugin's
// condition is longer than the game's, so the two heaps differ.
std::vector<std::uint64_t> view(const Ev* ev) {
    std::vector<std::uint64_t> v;
    const std::int32_t count = static_cast<std::int32_t>(ev->event->instruction_count);
    const bool over = ev->core.flags & 1;
    v.push_back(static_cast<std::uint32_t>(std::min(ev->instruction_index, count)));  // past the end is the end
    v.push_back(over ? 0 : static_cast<std::uint32_t>(ev->instruction_delta));
    v.push_back(ev->core.flags);
    v.push_back(ev->continue_update);
    v.push_back(ev->suppress_callback_once);
    v.push_back(*ev->core.state);
    v.push_back(static_cast<std::uint32_t>(std::min(ev->core.conditions.current_instruction, count)));
    v.push_back(static_cast<std::uint32_t>(ev->core.conditions.remote_instruction));
    v.push_back(static_cast<std::uint32_t>(ev->core.network_source));
    v.push_back(0x47524f5550ull);
    for (const Group* g = ev->core.conditions.newest; g; g = g->older) {
        v.push_back(0x100000000ull | static_cast<std::uint32_t>(g->group_id));
        for (const Cond* c = g->conditions; c; c = c->next) {
            std::uint64_t rest[3];  // all but its functions and the next one: both answers, and what the group keeps there
            std::memcpy(rest, &c->result_flags, sizeof rest);
            v.insert(v.end(), rest, rest + 3);
        }
    }
    v.push_back(0x4c4f47ull);
    const Fixed& f = fx();
    for (std::size_t i = 0; i + 4 <= f.log_n; i += 4) {
        if (f.log[i] == 1 || f.log[i] == 2) continue;  // the heap's
        std::uint64_t b = f.log[i + 1], w = f.log[i + 2];
        // A broadcast tells the line the event is at: past the end is the end.
        if (f.log[i] == 3 && static_cast<std::int32_t>(w) > count) w = static_cast<std::uint32_t>(count);
        v.insert(v.end(), {f.log[i], b, w, f.log[i + 3]});
    }
    v.push_back(0x464c414753ull);
    std::uint64_t word;
    for (std::size_t i = 0; i < sizeof f.flags; i += 8) {
        std::memcpy(&word, f.flags + i, 8);
        v.push_back(word);
    }
    return v;
}

// One of the two worlds, put aside while the other runs.
struct World {
    std::vector<std::uint8_t> bytes;
    void keep() { bytes.assign(g_arena, g_arena + used()); }
    void enter() const {
        std::memcpy(g_arena, bytes.data(), bytes.size());
        std::memset(g_arena + bytes.size(), 0xcd, std::min<std::size_t>(64 * 1024, kArena - bytes.size()));
    }
};

void test_twins(eboot_kit::Rng& rng) {
    static const Op kGames[] = {{0, 1, 6},  {0, 0, 2},  {1, 0, 3},    {1000, 3, 3}, {1000, 4, 1}, {1000, 2, 1}, {2000, 3, 1},
                                {5, 0, 1},  {11, 0, 2}, {1014, 7, 1}, {7, 0, 1},    {2012, 1, 1}, {2001, 0, 1}, {3, 0, 2}};
    for (std::size_t i = 0; i < std::size(kTwins); ++i) {
        const TwinOp& t = kTwins[i];
        void* user = const_cast<TwinOp*>(&t);
        const auto bank = static_cast<std::int32_t>(kTwinBank + i), id = static_cast<std::int32_t>(100 + 7 * i);
        const int r = t.what == kUnknown                        ? 0
                      : t.what == kConstant || t.what == kTimer ? script_hooks::event_condition(kPlugin, true, bank, id, &twin_condition, user)
                                                                : script_hooks::event_instruction(kPlugin, true, bank, id, &twin_instruction, user);
        if (r != 0) bad("a claim was refused", bank, r);
    }
    g_scripted = true;
    g_constant_field = [](const std::uint8_t* a) {
        const std::uint32_t key = key_of(a);
        return static_cast<std::uint64_t>(key) << 32 | (constant_now(key) ? 1u : 0u);
    };
    int ticks = 0, own = 0, over = 0;
    for (int round = 0; round < 4000; ++round) {
        Script games = random_script(rng, kGames, std::size(kGames), 24);
        for (Line& l : games.lines)
            for (int k = 5; k < 8; ++k) l.a[k] = static_cast<std::uint8_t>(rng.u32());
        games.retired = false;
        Script ours = games;
        for (std::size_t i = 0; i < ours.lines.size(); ++i) {
            Line& l = ours.lines[i];
            const auto* t = std::find_if(std::begin(kTwins), std::end(kTwins), [&](const TwinOp& o) { return o.bank == l.bank && o.id == l.id; });
            // (A restart at the first line leads the game's on to the second.)
            if (t == std::end(kTwins) || !rng.chance(0.7) || (t->what == kRestart && i == 0)) continue;
            const auto k = static_cast<std::int32_t>(t - kTwins);
            l.bank = t->what == kUnknown ? kNobodys : kTwinBank + k;
            l.id = 100 + 7 * k;
            ++own;
        }
        g_steps.clear();
        g_lines = &ours.lines;
        World a, b;
        reset_arena();
        place_game();
        g_ev = build(games);
        a.keep();
        reset_arena();
        Ev* const ev = build(ours);
        b.keep();
        if (ev != g_ev) bad("the two worlds are laid out differently", round, 0);
        for (int tick = 0; tick < 50 && !(ev->core.flags & 1); ++tick) {
            g_steps.push_back(rng.chance(0.05) ? rng.uniform(-1, 1) : 0.0333333351f);
            const int act = rng.range(0, 39);  // between ticks: the event started over, a partner further on
            const std::int32_t partner = rng.range(-1, 6);
            std::vector<std::uint64_t> seen[2];
            for (int w = 0; w < 2; ++w) {
                World& world = w ? b : a;
                world.enter();
                if (w) place_ours();
                else place_game();
                fx().log_n = 0;  // each tick's own
                set_constants(ev);
                if (act == 0) from_outside(ev, true);
                if (act == 1 || act == 2) ev->core.conditions.remote_instruction = partner;
                update(ev, g_steps.back());
                seen[w] = view(ev);
                if (fx().log_n + 4 > std::size(fx().log)) bad("the log is full", round, tick);
                world.keep();
            }
            ++ticks;
            if (seen[0] != seen[1]) {
                std::size_t k = 0;
                while (k < seen[0].size() && k < seen[1].size() && seen[0][k] == seen[1][k]) ++k;
                if (++g_bad <= 12)
                    std::printf("%s: twins %d, tick %d: they part at %zu of %zu/%zu: the game's 0x%llx, ours 0x%llx\n", kTest, round, tick, k,
                                seen[0].size(), seen[1].size(), static_cast<unsigned long long>(k < seen[0].size() ? seen[0][k] : 0),
                                static_cast<unsigned long long>(k < seen[1].size() ? seen[1][k] : 0));
                break;
            }
        }
        over += ev->core.flags & 1;
    }
    g_constant_field = nullptr;
    std::printf("%s: twins: %d ticks of 4000 scripts, %d of their lines a plugin's, %d ended\n", kTest, ticks, own, over);
}

// ---- 2. Nobody's --------------------------------------------------------------

void test_nobodys(eboot_kit::Rng& rng) {
    static const Op kMixed[] = {{0, 1, 4},    {0, 0, 1},    {1, 0, 1},       {1000, 3, 2},    {1000, 2, 1},         {11, 0, 1},
                                {2999, 1, 1}, {3900, 0, 2}, {3100, -5, 2},   {123456, 7, 1}, {INT32_MAX, 3, 1}, {3001, 100, 1}};
    g_scripted = true;
    int ticks = 0;
    for (int round = 0; round < 1500; ++round) {
        reset_arena();
        place_game();
        Ev* const ev = build(random_script(rng, kMixed, std::size(kMixed), 24));
        for (int tick = 0; tick < 30 && !(ev->core.flags & 1 && tick > 0); ++tick) {
            const float dt = 0.0333333351f;
            snapshot();
            place_game();
            update(ev, dt);
            capture(g_theirs);
            restore();
            place_ours();
            update(ev, dt);
            capture(g_ours);
            if (!same("a line that is nobody's", round, tick)) break;
            ++ticks;
        }
    }
    std::printf("%s: nobody's: %d ticks of 1500 scripts, every byte as with the game's\n", kTest, ticks);
}

// ---- 3. Random answers against a model ------------------------------------------

constexpr std::int32_t kModelBank = 3500;
struct Model {
    const Script* script = nullptr;
    eboot_kit::Rng* rng = nullptr;
    int line = 0;
    std::uint32_t calls = 0;
    float waited = 0;
    bool waiting = false;  // at a plugin's line, from an earlier tick
    bool held = false;     // the same, or the first line started the event over: it is at that line already
    bool ended = false;
    bool tick_over = false;  // nothing more is due in this tick
    float dt = 0;
    int answered = 0, again = 0, inner = 0, longest = 0;

    int count() const { return static_cast<int>(script->lines.size()); }
    bool own() const { return script->lines[static_cast<std::size_t>(line)].bank == kModelBank; }
    void fresh() {
        calls = 0;
        waited = 0;
        waiting = held = false;
    }
    // On from here over the lines that are not the plugin's: a yield ends the
    // tick, after it the next line.
    void settle() {
        while (!ended && !tick_over) {
            if (line >= count()) {
                ended = true;
                return;
            }
            if (own()) return;
            ++line;
            if (line >= count()) ended = true;
            else tick_over = true;
        }
    }
    void go(int to) {
        line = to;
        fresh();
        settle();
    }
};
Model g_model;

void model_line(BbEventCall* c, void*) {
    Model& m = g_model;
    if (m.ended || m.tick_over || m.line >= m.count() || !m.own()) {
        bad("a call where none is due", c->line, m.line);
        return;
    }
    const Line& l = m.script->lines[static_cast<std::size_t>(m.line)];
    std::uint8_t args[8];
    std::memcpy(args, l.a, 8);
    if (m.script->own_arguments && static_cast<int>(m.script->replaced_line) == m.line) args[0] = m.script->arguments[m.script->replaced_from];
    const bool as_due = c->size == sizeof(BbEventCall) && c->line == m.line && c->id == l.id && c->bank == kModelBank && c->calls == m.calls &&
                        bits(c->waited) == bits(m.waited) && bits(c->step) == bits(m.dt) && c->event == m.script->who.event_id &&
                        c->slot == m.script->who.slot && c->map == m.script->who.map_id && c->args_size == l.size &&
                        (l.size ? std::memcmp(c->args, args, l.size) == 0 : !c->args) && c->then == BB_EVENT_NEXT && c->skip == 0;
    if (!as_due) {
        if (++g_bad <= 12)
            std::printf("%s: line %d (due %d), calls %u (%u), waited %g (%g), step %g (%g)\n", kTest, c->line, m.line, c->calls, m.calls,
                        static_cast<double>(c->waited), static_cast<double>(m.waited), static_cast<double>(c->step), static_cast<double>(m.dt));
        return;
    }
    ++m.answered;
    m.longest = std::max(m.longest, static_cast<int>(c->calls));
    eboot_kit::Rng& rng = *m.rng;
    const int pick = rng.range(0, 99);
    if (pick < 3) {
        // The call itself has the event started over or ended, through the
        // game's event system: what it answers after that is not looked at.
        const bool restart = pick < 2;
        const int from = m.line;
        from_outside(g_ev, restart);
        c->then = static_cast<std::uint32_t>(rng.range(0, 3));
        c->skip = static_cast<std::uint32_t>(rng.range(0, 2));
        ++m.inner;
        if (!restart) m.ended = true;
        // As when an instruction of the game's does it: the step to the first
        // line (or, at the first, to the second), and the loop's own after it.
        else m.go(from > 0 ? 1 : 2);
        return;
    }
    if (pick < 35) {
        m.go(m.line + 1);
    } else if (pick < 45) {
        static const std::uint32_t kSkips[] = {1, 1, 2, 3, 30, 0x7fffffffu, 0xffffffffu};
        c->skip = kSkips[rng.range(0, 6)];
        const std::uint32_t left = static_cast<std::uint32_t>(m.count() - m.line);
        m.go(c->skip >= left ? m.count() : m.line + 1 + static_cast<int>(c->skip));
    } else if (pick < 88) {
        c->then = BB_EVENT_AGAIN;
        c->skip = static_cast<std::uint32_t>(rng.range(0, 1));  // not looked at
        ++m.again;
        ++m.calls;
        m.waiting = m.held = true;
        m.tick_over = true;
    } else if (pick < 91) {
        c->then = BB_EVENT_END;
        m.ended = true;
    } else {
        c->then = BB_EVENT_RESTART;
        const bool first = m.line == 0;
        m.line = 0;
        m.fresh();
        m.held = first;
        m.tick_over = true;
    }
}

void test_model(eboot_kit::Rng& rng) {
    static const Op kLines[] = {{kModelBank, 1, 5}, {kModelBank, 2, 3}, {11, 0, 2}};
    for (const std::int32_t id : {1, 2})
        if (script_hooks::event_instruction(kPlugin, true, kModelBank, id, &model_line, nullptr) != 0) bad("a claim was refused", kModelBank, id);
    g_scripted = true;
    place_ours();
    int ticks = 0, restarts = 0, ends = 0;
    for (int round = 0; round < 6000; ++round) {
        reset_arena();
        const Script s = [&] {
            Script t = random_script(rng, kLines, std::size(kLines), 7);
            t.retired = false;
            for (Line& l : t.lines)
                if (rng.chance(0.3)) l.size = static_cast<std::uint32_t>(rng.range(1, 7));
            // One without arguments; not the one the event's own go into.
            const std::size_t none = static_cast<std::size_t>(rng.range(0, static_cast<int>(t.lines.size()) - 1));
            if (!t.own_arguments || none != t.replaced_line) t.lines[none].size = 0;
            return t;
        }();
        g_ev = build(s);
        g_model.script = &s;
        g_model.rng = &rng;
        g_model.line = 0;
        g_model.fresh();
        g_model.ended = false;
        for (int tick = 0; tick < 60 && !g_model.ended; ++tick) {
            Model& m = g_model;
            if (rng.chance(0.06)) {
                const bool restart = rng.chance(0.8);
                const bool at_first = m.line == 0;
                const bool held = m.held;
                from_outside(g_ev, restart);
                ++(restart ? restarts : ends);
                m.fresh();
                if (!restart) m.ended = true;
                // The game's from its first line leads on to the second; one
                // that is held there starts over there.
                else m.line = at_first && !held ? 1 : 0;
                if (m.line >= m.count()) m.ended = true;
                if (m.ended) {
                    // The system drops an event that has ended; one stepped past its last line ends in its next tick.
                    if (restart) update(g_ev, 0.01f);
                    break;
                }
            }
            m.dt = rng.chance(0.1) ? rng.uniform(0, 0.2f) : 0.0166666675f;
            m.tick_over = false;
            if (m.waiting) m.waited += m.dt;
            else m.settle();
            update(g_ev, m.dt);
            ++ticks;
            if (!m.ended && !m.tick_over) {
                bad("a call that was due did not come", round, tick);
                break;
            }
            if (((g_ev->core.flags & 1) != 0) != m.ended) {
                bad(m.ended ? "the event goes on past its end" : "the event ended early", round, tick);
                break;
            }
            if (g_bad > 12) return;
        }
    }
    std::printf("%s: model: %d ticks of 6000 scripts, %d calls, %d answered again (up to %d in a row), %d moved the event themselves; "
                "started over from outside %d times, ended %d\n",
                kTest, ticks, g_model.answered, g_model.again, g_model.longest, g_model.inner, restarts, ends);
    if (g_model.again < 10000 || g_model.inner < 100 || restarts < 1000 || g_model.longest < 8) bad("too little was tried", g_model.again, g_model.inner);
}

// ---- 4. A few by hand -------------------------------------------------------------

int g_asked = 0, g_done = 0;
bool g_answer = false;
BbEventCall g_last{};
int hand_condition(const BbEventCall* c, void*) {
    ++g_asked;
    g_last = *c;
    return g_answer;
}
void hand_instruction(BbEventCall* c, void*) {
    ++g_done;
    g_last = *c;
}

void test_by_hand() {
    constexpr std::int32_t kBank = 3600;
    place_ours();
    reset_arena();
    const auto condition = [&](int id, BbEventConditionFn fn) {
        if (script_hooks::event_condition(kPlugin, true, kBank, id, fn, nullptr) != 0) bad("a claim was refused", kBank, id);
    };
    condition(1, &hand_condition);
    condition(2, &hand_condition);
    if (script_hooks::event_instruction(kPlugin, true, kBank, 3, &hand_instruction, nullptr) != 0) bad("a claim was refused", kBank, 3);
    Script s;
    s.who = {120, 1, 0x18010000u};
    // A condition without arguments: the event waits at it. Then one in a
    // group of its own, which it does not wait for.
    s.lines = {{kBank, 1, {}, 0}, {kBank, 3, {}, 0}, {kBank, 2, {5}, 1}, {kBank, 3, {}, 0}, {11, 0, {}, 8}, {11, 0, {}, 8}};
    g_ev = build(s);
    Holder* const h = &g_ev->core.conditions;
    const auto expect = [&](const char* what, int asked, int done, std::uint32_t calls, float waited, float step) {
        if (g_asked != asked || g_done != done || g_last.calls != calls || bits(g_last.waited) != bits(waited) || bits(g_last.step) != bits(step))
            if (++g_bad <= 12)
                std::printf("%s: by hand, %s: asked %d, done %d, calls %u, waited %g, step %g\n", kTest, what, g_asked, g_done, g_last.calls,
                            static_cast<double>(g_last.waited), static_cast<double>(g_last.step));
    };
    update(g_ev, 0.5f);
    expect("made", 1, 0, 0, 0, 0);
    if (g_last.args || g_last.args_size || g_last.line != 0 || g_last.map != 0x18010000u || g_last.event != 120 || g_last.slot != 1)
        bad("by hand: the condition's line", g_last.line, g_last.event);
    update(g_ev, 0.25f);
    expect("asked again", 2, 0, 1, 0.25f, 0.25f);
    // The plugin off: nobody asks, it does not hold, the time goes on.
    g_answer = true;
    script_hooks::plugin_on(kPlugin, false);
    update(g_ev, 0.5f);
    expect("off", 2, 0, 1, 0.25f, 0.25f);
    script_hooks::plugin_on(kPlugin, true);
    // Its number given back: the same; and claimed again.
    condition(1, nullptr);
    update(g_ev, 1.0f);
    expect("given back", 2, 0, 1, 0.25f, 0.25f);
    condition(1, &hand_condition);
    g_answer = false;
    update(g_ev, 2.0f);
    expect("claimed again", 3, 0, 2, 3.75f, 2.0f);
    g_answer = true;
    // It holds: on over the instruction, the second condition - made, asked
    // once, and with its group's answer there - and the next, to the yield.
    update(g_ev, 0.125f);
    if (g_asked != 5 || g_done != 2 || g_last.line != 3 || g_ev->instruction_index != 5) bad("by hand: it does not go on", g_asked, g_done);
    if (reinterpret_cast<GUEST_ABI std::int32_t (*)(const Holder*, std::uint32_t)>(0x16ec5a0)(h, 5) != 1) bad("by hand: group 5 does not hold", 0, 0);
    g_answer = false;
    update(g_ev, 0.0625f);
    if (g_asked != 6 || g_last.line != 2 || g_last.args_size != 1 || g_last.calls != 1 || bits(g_last.waited) != bits(0.0625f))
        bad("by hand: the second condition", g_asked, g_last.line);
    std::printf("%s: by hand: %d conditions asked, %d instructions\n", kTest, g_asked, g_done);
}

}  // namespace

int main() {
    eboot_kit::load(kTest);
    event_world_setup();
    decomp_event_interpreter_add();
    script_hooks::install();
    // With the game's loop in place nothing can be claimed.
    g_placed = false;
    if (script_hooks::event_instruction(kPlugin, true, kModelBank, 1, &model_line, nullptr) != 2) bad("claimed under the game's interpreter", 0, 0);
    g_placed = true;

    eboot_kit::Rng rng(0x4f574e4c);
    test_nobodys(rng);  // before anything is claimed
    test_twins(rng);
    test_nobodys(rng);  // and beside what is
    test_model(rng);
    test_by_hand();
    std::printf("%s: %d differ\n", kTest, g_bad);
    return g_bad ? 1 : 0;
}
