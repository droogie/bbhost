// The offsets of the frames' 3D under an upscaler (host/frame_offsets.h).
//
//  - A frame's offset is found by its number, before and after it, across the
//    number's wrap; a frame none was set for finds none and leaves what it
//    was given alone.
//  - The frames after the upscaler's are set there, one asked for a frame
//    while nothing changes, all again when it does.
//  - The case it was made for, by a model of the two threads: draws recorded
//    up to kAhead - 1 frames ahead of the submitting thread have the offset
//    their frame's upscaler call is told, and none is left to be made in order
//    for want of one. With one offset for all, moved on at the call, they have not
//    (checked too: the model shows the defect).
//  - Beside a thread that sets them, a reader never gets one that was not
//    set for the frame it asked for.
#include "host/frame_offsets.h"

#include <cstdio>
#include <random>
#include <set>
#include <thread>
#include <vector>

using frame_offsets::Offset;
using frame_offsets::Table;

namespace {

int g_failures = 0;
#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            std::printf("%s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_failures;                                                \
        }                                                                \
    } while (0)

// Eight phases, none (0, 0), as an upscaler's are.
Offset phase(std::uint32_t frame, float scale = 1.0f) {
    const std::uint32_t k = frame % 8;
    return {scale * (static_cast<float>(k) - 3.75f) / 8.0f, scale * (static_cast<float>(k * 3 % 8) - 3.25f) / 8.0f};
}

void by_number() {
    Table t;
    Offset o{7.0f, 9.0f};
    CHECK(!t.get(0, o));
    CHECK(o == (Offset{7.0f, 9.0f}));
    for (const std::uint32_t base : {0u, 5u, 1000u, 0xfffffffeu}) {
        for (std::uint32_t k = 0; k < 4; ++k) t.set(base + k, phase(base + k));
        for (std::uint32_t k = 0; k < 4; ++k) {
            Offset got;
            CHECK(t.get(base + k, got));
            CHECK(got == phase(base + k));
        }
        // A frame eight later or earlier shares the place: not this one's.
        Offset kept{1.0f, 2.0f};
        CHECK(!t.get(base + 8, kept));
        CHECK(!t.get(base - 8, kept));
        CHECK(kept == (Offset{1.0f, 2.0f}));
    }
    // Set again: the newer.
    t.set(3, {0.5f, -0.5f});
    Offset got;
    CHECK(t.get(3, got) && got == (Offset{0.5f, -0.5f}));
}

void ahead() {
    Table t;
    int asked = 0;
    const auto make = [&](std::uint32_t f) {
        ++asked;
        return phase(f);
    };
    frame_offsets::set_ahead(t, 10, true, make);
    CHECK(asked == static_cast<int>(frame_offsets::kAhead));
    for (std::uint32_t f = 11; f < 200; ++f) {
        asked = 0;
        frame_offsets::set_ahead(t, f, false, make);
        CHECK(asked == 1);
        for (std::uint32_t k = 1; k <= frame_offsets::kAhead; ++k) {
            Offset o;
            CHECK(t.get(f + k, o) && o == phase(f + k));
        }
        Offset own;
        CHECK(t.get(f, own) && own == phase(f));  // the frame's own is still there: its draws and its call ask for it
    }
    // Other sizes: every one of them again.
    asked = 0;
    frame_offsets::set_ahead(t, 200, true, [&](std::uint32_t f) {
        ++asked;
        return phase(f, 0.5f);
    });
    CHECK(asked == static_cast<int>(frame_offsets::kAhead));
    Offset o;
    CHECK(t.get(201, o) && o == phase(201, 0.5f));
    // Frames without the upscaler (a menu): the next ones after the last set are not known, then set afresh.
    CHECK(!t.get(200 + frame_offsets::kAhead + 1, o));
    asked = 0;
    frame_offsets::set_ahead(t, 260, false, make);
    CHECK(asked == static_cast<int>(frame_offsets::kAhead));
}

// Two threads of a frame, in turns a random schedule gives: the pool records each frame's draws up to `lead` frames
// before the submitting thread reaches them; that thread's upscaler call at the end of a frame's 3D is told the frame's
// offset. Counts the draws whose offset the call was not told, and in `unknown` those the pool found none for once the
// upscaler had run.
int differing(bool by_frame, std::uint32_t lead, std::uint32_t seed, int& unknown) {
    constexpr int kFrames = 400, kDraws = 12;
    std::mt19937 rng(seed);
    Table t;
    Offset one = phase(0);          // the one offset for all, moved on at the call
    std::uint32_t moved = 0;
    std::vector<std::vector<Offset>> drawn(kFrames + 8);
    std::vector<std::vector<bool>> in_order(kFrames + 8);
    int wrong = 0;
    std::uint32_t pool_f = 0;
    int pool_d = 0;
    for (std::uint32_t f = 0; f < kFrames; ++f) {
        for (int d = 0; d < kDraws; ++d) {
            // The pool runs on, as far as the game has called: at most `lead` frames after this one, and never behind it.
            const std::uint32_t steps = rng() % 40;
            for (std::uint32_t s = 0; s < steps || pool_f * kDraws + static_cast<std::uint32_t>(pool_d) <= f * kDraws + static_cast<std::uint32_t>(d); ++s) {
                if (pool_f > f + lead || (pool_f == f + lead && pool_d > d)) break;
                if (pool_f >= drawn.size()) break;
                Offset o{};
                bool known = true;
                if (by_frame) known = t.get(pool_f, o);
                else o = one;
                drawn[pool_f].push_back(o);
                in_order[pool_f].push_back(!known);
                if (!known && f > 0) ++unknown;
                if (++pool_d == kDraws) {
                    pool_d = 0;
                    ++pool_f;
                }
            }
        }
        // The frame's place: its offset now, those of its draws that knew none made in order with it.
        Offset now = one;
        if (by_frame) t.get(f, now);
        for (std::size_t d = 0; d < drawn[f].size(); ++d) {
            const Offset o = in_order[f][d] ? now : drawn[f][d];
            // (A frame before the first call has no offset set: drawn in order with the call's.)
            if (!(o == now)) ++wrong;
        }
        if (by_frame) {
            frame_offsets::set_ahead(t, f, f == 0, [](std::uint32_t k) { return phase(k); });
            t.get(f + 1, one);
        } else {
            one = phase(++moved);
        }
    }
    return wrong;
}

void two_threads() {
    int before = 0, unknown = 0, unused = 0;
    for (std::uint32_t seed = 1; seed <= 20; ++seed) {
        for (std::uint32_t lead = 0; lead < frame_offsets::kAhead; ++lead) CHECK(differing(true, lead, seed, unknown) == 0);
        before += differing(false, 1, seed, unused);
    }
    CHECK(unknown == 0);
    CHECK(before > 0);  // the model has the case at all
}

void beside_a_writer() {
    Table t;
    std::atomic<bool> stop{false};
    std::atomic<std::uint32_t> at{0};
    std::vector<std::thread> readers;
    std::atomic<int> bad{0};
    std::atomic<std::uint64_t> found{0};
    for (int r = 0; r < 3; ++r) {
        readers.emplace_back([&] {
            while (!stop.load(std::memory_order_relaxed)) {
                const std::uint32_t f = at.load(std::memory_order_relaxed);
                for (std::uint32_t k = 0; k < 4; ++k) {
                    Offset o;
                    if (!t.get(f + k, o)) continue;
                    found.fetch_add(1, std::memory_order_relaxed);
                    if (!(o == Offset{static_cast<float>(f + k), -static_cast<float>(f + k)})) bad.fetch_add(1);
                }
            }
        });
    }
    // (On a busy machine the first 400,000 may be over before a reader has had its turn: until they have read some, then.)
    const auto last = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    for (std::uint32_t f = 0; f < 400000 || (found.load(std::memory_order_relaxed) < 1000 && std::chrono::steady_clock::now() < last); ++f) {
        t.set(f + 3, {static_cast<float>(f + 3), -static_cast<float>(f + 3)});
        at.store(f, std::memory_order_relaxed);
    }
    stop.store(true);
    for (std::thread& r : readers) r.join();
    CHECK(bad.load() == 0);
    CHECK(found.load() > 0);
}

}  // namespace

int main() {
    by_number();
    ahead();
    two_threads();
    beside_a_writer();
    if (g_failures) {
        std::printf("frame_offsets_test: %d failures\n", g_failures);
        return 1;
    }
    std::printf("frame_offsets_test: ok\n");
    return 0;
}
