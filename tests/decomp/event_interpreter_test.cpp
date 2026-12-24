// The event-script interpreter (decomp/events/interpreter.cpp) against the game's own
// code (tests/decomp/eboot_kit.h), in the world of tests/decomp/event_world.h:
// a step run twice from the same bytes, by the game's eight functions and by
// ours, and the results compared byte for byte:
//
//   - the dispatcher over every bank from -2 to 2100 (and the extremes), with
//     each bank function replaced by a recorder: the same function, the same
//     arguments (dt to the bit), the same result;
//   - the holder's queries, its latch pass and its update over random
//     condition groups (constants, timers, group-state conditions);
//   - the interpreter loop on random scripts of scripted instructions - add a
//     condition, skip, end, restart, yield, suppress the broadcast, clear the
//     latched bits, a label, an unknown bank, the inline 2012 - run tick by
//     tick with conditions flipping between ticks: every byte of the arena,
//     and every broadcast, restart record and free in order.
//
// The lines that are a plugin's: event_own_lines_test.cpp. Skips without the
// 1.09 eboot (BBHOST_EBOOT, or eboot-109-decrypted.bin in the checkout).
#define EVENT_WORLD_TEST "decomp_event_interpreter"
#include "event_world.h"

namespace {

// ---- 1. The dispatcher ----------------------------------------------------

void test_dispatch(eboot_kit::Rng& rng) {
    g_scripted = false;
    std::vector<std::int32_t> banks;
    for (std::int32_t b = -2; b <= 2100; ++b) banks.push_back(b);
    for (std::int32_t b : {INT32_MIN, -1000, -1, 2999, 9000, 65535, INT32_MAX}) banks.push_back(b);
    const std::int32_t ids[] = {-1, 0, 1, 2, 3, 101, INT32_MAX};
    int cases = 0;
    for (std::int32_t bank : banks) {
        for (std::int32_t id : ids) {
            for (int path = 0; path < (bank == 2012 ? 2 : 1); ++path) {
                reset_arena();
                Fixed& f = fx();
                auto* ev = reinterpret_cast<Ev*>(heap_alloc(nullptr, sizeof(Ev), 16));
                std::memset(ev, 0, sizeof(Ev));
                auto* in = reinterpret_cast<bb::SprjEmkInstructionRecord*>(heap_alloc(nullptr, 0x20, 8));
                std::memset(in, 0, 0x20);
                in->bank = bank;
                in->instruction_id = id;
                // The arguments: the event's copy, or the image's blob.
                auto* args = static_cast<std::uint8_t*>(heap_alloc(nullptr, 16, 16));
                const std::int32_t value = static_cast<std::int32_t>(rng.u32());
                std::memcpy(args, &value, 4);
                args[4] = static_cast<std::uint8_t>(rng.range(0, 3));
                auto* image = static_cast<std::uint8_t*>(heap_alloc(nullptr, 0x100, 16));
                std::memset(image, 0, 0x100);
                const std::int64_t blob = 0x40;
                std::memcpy(image + 0x78, &blob, 8);
                in->arguments_offset = (args - image) - blob;
                auto* rd = reinterpret_cast<bb::SprjEvdRuntimeData*>(heap_alloc(nullptr, 0x38, 8));
                std::memset(rd, 0, 0x38);
                rd->data = image;
                ev->instruction = in;
                ev->instruction_source = rd;
                ev->instruction_arguments = path ? nullptr : args;
                ev->instruction_delta = 1;  // as Advance leaves it
                const float dt = rng.chance(0.2) ? rng.value(-1, 1) : rng.uniform(0, 0.1f);
                (void)f;
                snapshot();
                place_game();
                const auto game = reinterpret_cast<DispatchFn>(0x1bb93a0);
                const std::uint8_t theirs = game(fx().dispatcher, ev, dt);
                capture(g_theirs);
                restore();
                place_ours();
                const std::uint8_t ours = game(fx().dispatcher, ev, dt);
                capture(g_ours);
                if (theirs != ours && ++g_bad <= 12)
                    std::printf("dispatch bank %d id %d: the game's %u, ours %u\n", bank, id, theirs, ours);
                same("dispatch", bank, id);
                ++cases;
            }
        }
    }
    std::printf("%s: dispatch: %d instructions, every bank from -2 to 2100 and the extremes\n", kTest, cases);
}

// ---- 2. The holder ----------------------------------------------------------

// Random groups of constants, timers and group-state conditions, through the
// game's AddCondition; then random results and overrides.
void random_conditions(eboot_kit::Rng& rng, Ev* ev) {
    const int n = rng.range(0, 14);
    for (int i = 0; i < n; ++i) {
        const std::int8_t g = static_cast<std::int8_t>(rng.chance(0.05) ? rng.range(-128, 127) : rng.range(-15, 15));
        const int kind = rng.range(0, 9);
        if (kind < 6) {
            const std::uint8_t v = rng.u32() & 1;
            add_condition(ev, g, kConstantVt, &v, 1);
        } else if (kind < 8) {
            float s = rng.uniform(-0.05f, 0.1f);
            std::uint8_t f[8] = {};
            std::memcpy(f, &s, 4);
            f[4] = rng.u32() & 1;
            add_condition(ev, g, kTimerVt, f, 8);
        } else {
            const std::uint8_t f[8] = {0, static_cast<std::uint8_t>(rng.u32() & 1), 0, 1,
                                       static_cast<std::uint8_t>(rng.range(-3, 3)), 0, 0, 0};
            add_condition(ev, g, kGroupStateVt, f, 8);
        }
    }
    for (Group* g = ev->core.conditions.newest; g; g = g->older)
        for (Cond* c = g->conditions; c; c = c->next) {
            if (rng.chance(0.3)) c->result_flags ^= 1;
            if (rng.chance(0.2)) c->override_flags = static_cast<std::uint8_t>(rng.range(0, 3));
        }
    *ev->core.state = rng.chance(0.5) ? 0 : rng.u32();
    ev->core.conditions.current_instruction = rng.range(-2, 4);
    ev->core.conditions.remote_instruction = rng.range(-2, 4);
}

void test_holder(eboot_kit::Rng& rng) {
    g_scripted = false;
    int cases = 0;
    for (int round = 0; round < 3000; ++round) {
        reset_arena();
        place_game();  // the conditions are built by the game's code either way
        Ev* ev = new_event(random_who(rng));
        random_conditions(rng, ev);
        Holder* h = &ev->core.conditions;
        // The queries.
        for (int id = -17; id <= 17; ++id) {
            for (const std::int32_t raw : {id, static_cast<std::int32_t>(rng.u32() << 8) | (id & 0xff)}) {
                place_game();
                const auto q = reinterpret_cast<GUEST_ABI std::int32_t (*)(const Holder*, std::uint32_t)>(0x16ec5a0);
                const std::int32_t theirs = q(h, static_cast<std::uint32_t>(raw));
                const std::int32_t ours = SprjEmkConditionHolder_QueryGroup(h, static_cast<std::uint32_t>(raw));
                if (theirs != ours && ++g_bad <= 12) std::printf("QueryGroup(%d): the game's %d, ours %d\n", id, theirs, ours);
                ++cases;
            }
        }
        {
            const auto q = reinterpret_cast<GUEST_ABI std::int32_t (*)(const Holder*)>(0x16ec660);
            if (q(h) != SprjEmkConditionHolder_QueryMain(h) && ++g_bad <= 12) std::printf("QueryMain differs\n");
            for (const Group* g = h->newest; g; g = g->older) {
                const auto gq = reinterpret_cast<GUEST_ABI std::uint64_t (*)(const Group*)>(0x16ebcf0);
                const bool theirs = (gq(g) & 0xff) != 0;
                if (theirs != SprjEmkConditionGroup_Query(g) && ++g_bad <= 12) std::printf("Group::Query(%d) differs\n", g->group_id);
                ++cases;
            }
        }
        // The latch pass and the update, each from the same bytes.
        const bb::FD4Time time{0, rng.chance(0.1) ? rng.value(-1, 1) : rng.uniform(0, 0.05f)};
        for (const std::uint64_t fn : {std::uint64_t{0x16ec4a0}, std::uint64_t{0x16ec380}}) {
            snapshot();
            const std::uint32_t before = *ev->core.state;
            place_game();
            reinterpret_cast<HolderUpdateFn>(fn)(h, &time, ev);
            // The in-game compare's prediction, from the word before and the
            // conditions after, must be what the game's left.
            if (predicted_latch(h, before) != *ev->core.state && ++g_bad <= 12)
                std::printf("the compare's prediction for 0x%llx misses (round %d)\n", static_cast<unsigned long long>(fn), round);
            capture(g_theirs);
            restore();
            place_ours();
            reinterpret_cast<HolderUpdateFn>(fn)(h, &time, ev);
            capture(g_ours);
            same(fn == 0x16ec4a0 ? "LatchGroupBits" : "Holder::Update", round, 0);
            restore();
            ++cases;
        }
    }
    std::printf("%s: holder: %d queries, latch passes and updates over 3000 random holders\n", kTest, cases);
}

// ---- 3. The loop ------------------------------------------------------------

void test_loop(eboot_kit::Rng& rng) {
    g_scripted = true;
    event_flag_watch(true);
    int ticks = 0, ended = 0;
    for (int round = 0; round < 1500; ++round) {
        reset_arena();
        place_game();
        Ev* ev = build(random_script(rng, kOps, std::size(kOps), 24));
        EventFlagChange drain[64];
        while (event_flag_take_changes(drain, 64, nullptr)) {
        }
        for (int tick = 0; tick < 40 && !(ev->core.flags & 1 && tick > 0); ++tick) {
            const bb::FD4Time time{0, rng.chance(0.05) ? rng.value(-1, 1) : 0.0333333351f};
            snapshot();
            const std::vector<std::uint8_t> flags_before(fx().flags, fx().flags + sizeof(fx().flags));
            place_game();
            reinterpret_cast<GUEST_ABI void (*)(Ev*, const bb::FD4Time*)>(0x16ecdc0)(ev, &time);
            capture(g_theirs);
            restore();
            place_ours();
            reinterpret_cast<GUEST_ABI void (*)(Ev*, const bb::FD4Time*)>(0x16ecdc0)(ev, &time);
            capture(g_ours);
            if (!same("Update", round, tick)) break;
            // Ours told the flag log of every completion flag it set.
            std::vector<std::uint32_t> told;
            std::size_t got;
            while ((got = event_flag_take_changes(drain, 64, nullptr)))
                for (std::size_t i = 0; i < got; ++i) told.push_back(drain[i].id);
            std::vector<std::uint32_t> flipped;
            for (std::uint32_t i = 0; i < sizeof(fx().flags) * 8; ++i) {
                const std::uint8_t m = static_cast<std::uint8_t>(0x80u >> (i & 7));
                if (!(flags_before[i >> 3] & m) && (fx().flags[i >> 3] & m)) flipped.push_back(i);
            }
            if (told != flipped && ++g_bad <= 12)
                std::printf("Update (%d, %d): %zu completion flags set, %zu told\n", round, tick, flipped.size(), told.size());
            ++ticks;
            // Between ticks: conditions flip, a partner moves on.
            for (Group* g = ev->core.conditions.newest; g; g = g->older)
                for (Cond* c = g->conditions; c; c = c->next) {
                    std::uint64_t vt;
                    std::memcpy(&vt, c, 8);
                    if (vt == kConstantVt && rng.chance(0.3)) reinterpret_cast<std::uint8_t*>(c)[0x28] ^= 1;
                }
            if (rng.chance(0.1)) ev->core.conditions.remote_instruction = rng.range(-1, 6);
        }
        ended += (ev->core.flags & 1) != 0;
    }
    event_flag_watch(false);
    std::printf("%s: loop: %d ticks of 1500 scripted events, %d of them ended\n", kTest, ticks, ended);
}

}  // namespace

int main() {
    eboot_kit::load(kTest);
    event_world_setup();

    eboot_kit::Rng rng(0x45564d44);
    test_dispatch(rng);
    rng.specials = true;
    test_holder(rng);
    rng.specials = false;
    test_loop(rng);
    std::printf("%s: %d differ\n", kTest, g_bad);
    return g_bad ? 1 : 0;
}
