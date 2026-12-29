// Whether a graphics card is to have the two savings that cost the processor time (host/card_limit.h): cards and processors of
// any speed acted out, under any cap. What the savings take from the card they give one thread to do, so with the rule a
// machine must make what it makes with them where that is more, and what it makes without them where that is.
#include "host/card_limit.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using card_limit::Judge;
using card_limit::kFrames;
using card_limit::kMostAsked;
using card_limit::kSoon;

namespace {
int g_failed = 0;
#define CHECK(ok, ...)                                              \
    do {                                                            \
        if (!(ok)) {                                                \
            ++g_failed;                                             \
            std::printf("card_limit_test.cpp:%d: ", __LINE__);      \
            std::printf(__VA_ARGS__);                               \
            std::printf("\n");                                      \
        }                                                           \
    } while (0)

constexpr std::uint64_t kSecond = 1'000'000'000;

// A window of frames, `held` of them held and `dry` of the others dry, in a second of which the thread worked `share`; what it
// leaves.
bool window(Judge& j, unsigned held, unsigned dry, double share = 0.5, std::uint64_t ns = kSecond) {
    for (unsigned i = 0; i < kFrames; ++i) {
        const bool full = j.frame(i < held, i >= held && i < held + dry);
        CHECK(full == (i + 1 == kFrames), "a window is %u frames (%u)", kFrames, i + 1);
    }
    return j.decide(static_cast<std::uint64_t>(share * static_cast<double>(ns)), ns);
}

void by_hand() {
    Judge j;
    CHECK(!j.limit(), "it begins without");
    CHECK(window(j, 0, 0), "a window without a pause of the card: with them");
    CHECK(window(j, 0, kFrames / 4), "a pause in a quarter of its frames: still");
    CHECK(window(j, 0, kFrames / 2), "in half of them: as it was");
    CHECK(!window(j, 0, 3 * kFrames / 4), "in three quarters: without");
    CHECK(!window(j, 0, kFrames / 2), "in half of them: as it was");
    CHECK(!window(j, 0, kFrames / 4) && window(j, 0, kFrames / 4), "in a quarter, twice in a row: with them again");

    // Held by the limiter: nothing changes, whatever the card does.
    for (const bool limit : {false, true}) {
        Judge k;
        if (limit) window(k, 0, 0);
        for (const unsigned dry : {0u, kFrames / 2}) CHECK(window(k, kFrames / 2, dry) == limit, "half its frames held: as it was (%d)", limit);
        CHECK(window(k, kFrames, 0) == limit, "all of them held: as it was (%d)", limit);
    }
    // The thread's time: taken up only with room for them, dropped once it has none and the card pauses now and then.
    Judge r;
    CHECK(!window(r, 0, 0, 0.81), "the card the limit, the thread nearly: not");
    r.rest();
    CHECK(window(r, 0, 0, 0.79), "with room");
    CHECK(window(r, 0, kFrames / 4, 1.0), "the thread full, the card seldom without work: kept");
    CHECK(window(r, 0, kFrames / 2, 0.90), "the card at times, the thread not full: kept");
    r.rest();
    CHECK(window(r, 0, kFrames / 2, 0.97, kSecond / 10), "both, but for a tenth of a second: kept");
    r.rest();
    CHECK(!window(r, 0, kFrames / 2, 0.97), "both: dropped");
    // Its share is over the last second or two, in the state that is; and nothing is taken up on less than a quarter of one.
    Judge s;
    CHECK(!window(s, 0, 0, 0.1, kSecond / 5) && window(s, 0, 0, 0.1, kSecond / 5), "a fifth of a second is too short to tell, two are not");
    Judge q;
    CHECK(!window(q, 0, 0, 1.0, kSecond) && !window(q, 0, 0, 0.65, kSecond), "the share is that of both windows");
    CHECK(window(q, 0, 0, 0.65, kSecond), "and what lies far back counts less and less");
    for (int i = 0; i < 20; ++i) CHECK(window(q, 0, kFrames / 2, 0.5), "twenty seconds of a thread half busy");
    int more = 0;
    while (more < 20 && q.limit()) window(q, 0, kFrames / 2, 1.0), ++more;
    CHECK(more >= 2 && more <= 6, "then a full one: noticed after %d seconds", more);
    Judge o;
    window(o, 0, 0, 0.0);
    CHECK(!window(o, 0, kFrames / 2, 0.97), "what the share was without them says nothing of it with them");

    // Back and forth: each change soon after the last takes twice as many windows in a row, to a most.
    Judge b;
    window(b, 0, 0);
    unsigned takes = 1;
    for (int turn = 0; turn < 9; ++turn) {
        const bool from = b.limit();
        const unsigned other = from ? kFrames : 0;
        for (unsigned i = 0; i + 1 < takes; ++i) CHECK(window(b, 0, other) == from, "change %d asks for %u windows, not %u", turn, takes, i + 1);
        window(b, 0, kFrames / 2);  // (one that says nothing, and the count starts again)
        for (unsigned i = 0; i + 1 < takes; ++i) CHECK(window(b, 0, other) == from, "in a row: change %d, %u of %u", turn, i + 1, takes);
        CHECK(window(b, 0, other) != from, "change %d after %u windows", turn, takes);
        takes = std::min(2 * takes, kMostAsked);
    }
    CHECK(takes == kMostAsked, "the most is reached");
    for (unsigned i = 0; i < kSoon; ++i) window(b, 0, kFrames / 2);  // (so long without a change)
    const bool stood = b.limit();
    for (unsigned i = 0; i < kMostAsked; ++i) window(b, 0, stood ? kFrames : 0);
    CHECK(b.limit() != stood, "a late change takes as many as were due");
    CHECK(window(b, 0, stood ? 0 : kFrames) == stood, "and the one behind it a single window again");
    for (int turn = 0; turn < 4; ++turn)
        for (unsigned i = 0; i < kMostAsked; ++i) window(b, 0, turn % 2 ? 0 : kFrames);
    b.rest();
    const bool here = b.limit();
    CHECK(window(b, 0, here ? kFrames : 0) != here, "another place: a single window");

    // Most of them not held: the others don't count.
    Judge k;
    CHECK(!window(k, 12, 6), "6 of the 20 not held: more than a quarter of them");
    CHECK(window(k, kFrames / 2 - 1, (kFrames / 2 + 1) / 4), "a quarter of those not held");
    CHECK(!window(k, kFrames / 2 - 1, kFrames / 2 + 1), "all of those not held");
    // A dry frame that was held is the limiter's.
    Judge h;
    for (unsigned i = 0; i < kFrames; ++i) h.frame(i < kFrames / 2 - 1, i < kFrames / 2 - 1);
    CHECK(h.decide(0, kSecond), "the card may rest in a frame the limiter held");

    // A loading screen's frames are forgotten, and what stood stays.
    Judge l;
    for (unsigned i = 0; i + 1 < kFrames; ++i) l.frame(false, false);
    l.rest();
    CHECK(!l.frame(false, false) && !l.limit(), "a window begins anew behind a loading screen");
    l.rest();
    window(l, 0, 0);
    l.rest();
    CHECK(l.limit(), "and what it found stays");
    // Frames generated in between.
    Judge g;
    for (unsigned i = 0; i + 1 < kFrames; ++i) g.frame(false, true);
    CHECK(g.generated() && g.limit(), "with frames generated the card has them at once");
    CHECK(!g.frame(false, true), "and a window begins anew behind them");
}

// A machine, a frame's times in microseconds: the game's own thread, the thread that walks its lists, and the card, each at the
// frame's pieces as the one before it hands them on. The game begins a frame once the one two before it is through the card.
struct Machine {
    double game = 3000, thread = 4000, card = 5000, cap = 0;  // (the cap's interval; 0: none)
    double card_saved = 0.04, thread_added = 0.18;            // what the savings do
    double rough = 0;                                         // a frame's times come out this much longer or shorter
    double tick = 0;                                          // the steps the thread's time is counted in
};
struct Seen {
    double rate = 0;     // frames a second over the second half
    double on = 0;       // the share of its frames with the savings
    unsigned turns = 0;  // how often they were taken up or dropped in it
};

enum class Savings { kNever, kAlways, kByRule };

Seen run(const Machine& m, Savings s, unsigned frames, bool start_on = false) {
    Judge judge;
    if (start_on) window(judge, 0, 0);
    std::srand(1);
    const auto about = [&m](double t) { return t * (1 + m.rough * (2.0 * std::rand() / RAND_MAX - 1)); };
    constexpr int kPieces = 6;
    double now = 0, due = 0, walked = 0, card_free = 0, busy = 0;  // the game's clock, the next frame's time under the cap, when the
                                                                 // thread and the card are through, the thread's time so far
    double at = 0, busy_at = 0;                                  // at the window's start
    std::vector<double> through(frames, 0);
    double half_at = 0;
    Seen seen;
    unsigned counted = 0;
    const auto shown = [&m](double t) { return m.tick > 0 ? m.tick * static_cast<double>(static_cast<long long>(t / m.tick)) : t; };
    for (unsigned f = 0; f < frames; ++f) {
        const bool on = s == Savings::kAlways || (s == Savings::kByRule && judge.limit());
        const double game = about(m.game), thread = about(m.thread) * (on ? 1 + m.thread_added : 1), card = about(m.card) * (on ? 1 - m.card_saved : 1);
        if (f >= 2) now = std::max(now, through[f - 2]);
        bool dry = false;
        for (int p = 0; p < kPieces; ++p) {
            now += game / kPieces;
            walked = std::max(walked, now) + thread / kPieces;
            if (walked >= card_free) dry = true;
            card_free = std::max(card_free, walked) + card / kPieces;
        }
        busy += thread;
        through[f] = card_free;
        double waited = 0;
        if (m.cap > 0) {
            due = now > due + m.cap / 4 ? now : due;  // (too late for its place: the grid starts again there)
            if (now < due) {
                waited = due - now;
                now = due;
            }
            due += m.cap;
        }
        const bool was = judge.limit();
        if (judge.frame(waited * 1000 >= static_cast<double>(card_limit::kHeldNs), dry)) {
            judge.decide(static_cast<std::uint64_t>(1000 * (shown(busy) - shown(busy_at))), static_cast<std::uint64_t>(1000 * (now - at)));
            at = now;
            busy_at = busy;
        }
        if (f == frames / 2) half_at = now;
        if (f > frames / 2) {
            seen.on += on;
            seen.turns += judge.limit() != was;
            ++counted;
        }
    }
    seen.rate = counted / (now - half_at) * 1e6;
    seen.on /= counted;
    return seen;
}

void acted_out() {
    // Without a cap: about the better of the two ways, whatever is the limit, and by how much.
    double worst = 0;
    for (double card = 3000; card <= 20000; card *= 1.25) {
        for (const double thread : {0.3, 0.6, 0.7, 0.9, 0.97, 1.03, 1.1, 1.5}) {  // its time to the card's
            for (const double game : {0.4, 0.8, 1.1}) {
                for (const double rough : {0.0, 0.05, 0.15}) {
                    for (const double tick : {0.0, 15625.0}) {
                        Machine m;
                        m.card = card;
                        m.thread = card * thread;
                        m.game = card * game;
                        m.rough = rough;
                        m.tick = tick;
                        const double never = run(m, Savings::kNever, 6000).rate, always = run(m, Savings::kAlways, 6000).rate;
                        const Seen s = run(m, Savings::kByRule, 6000);
                        const double less = 1 - s.rate / std::max(never, always);
                        worst = std::max(worst, less);
                        CHECK(less <= 0.01, "card %.0f, thread %.2f, game %.2f of it, rough %.2f, in steps of %.0f: %.2f a second, never %.2f, always %.2f (on in %.2f)", card,
                              thread, game, rough, tick, s.rate, never, always, s.on);
                        if (thread <= 0.7 && game <= 0.8) CHECK(s.on > 0.99, "the card the limit, the thread with room: on (%.2f)", s.on);
                        if (thread >= 0.9 || game > 1) CHECK(s.on < 0.05, "the thread the limit, or nearly, or the game: off (%.2f)", s.on);
                        CHECK(s.turns <= 3, "%u turns in 3,000 frames", s.turns);
                    }
                }
            }
        }
    }
    std::printf("the most lost to the better way: %.2f%%\n", 100 * worst);
    // Between those, where the savings turn the balance: it settles, and is as fast as the worse of the two ways at the least.
    for (const double thread : {0.74, 0.77, 0.8, 0.83, 0.86}) {
        for (const double rough : {0.0, 0.05, 0.15}) {
            Machine m;
            m.card = 5500;
            m.thread = m.card * thread;
            m.rough = rough;
            const double never = run(m, Savings::kNever, 40000).rate, always = run(m, Savings::kAlways, 40000).rate;
            const Seen s = run(m, Savings::kByRule, 40000);
            CHECK(s.rate >= std::min(never, always) * 0.999, "balanced (%.2f, rough %.2f): %.2f a second, never %.2f, always %.2f", thread, rough, s.rate, never,
                  always);
            CHECK(s.turns <= 20000 / kFrames / kMostAsked + 2, "balanced (%.2f, rough %.2f): %u turns in 20,000 frames", thread, rough, s.turns);
        }
    }
    // Under a cap that the machine holds only with them, or only without: it holds it, wherever it comes from.
    for (const double cap : {1e6 / 60, 1e6 / 120, 1e6 / 30}) {
        for (const bool from_on : {false, true}) {
            Machine m;
            m.cap = cap;
            m.game = cap * 0.4;
            m.card = cap * 1.015;
            m.thread = cap * 0.5;
            const Seen with = run(m, Savings::kByRule, 4000, from_on);
            CHECK(with.rate > 1e6 / cap * 0.999 && with.on == 1 && with.turns == 0, "a card just too slow for %.0f: %.2f, on in %.2f, %u turns", 1e6 / cap,
                  with.rate, with.on, with.turns);
            m.card = cap * 0.5;
            m.thread = cap * 0.95;
            const Seen without = run(m, Savings::kByRule, 4000, from_on);
            CHECK(without.rate > 1e6 / cap * 0.999 && without.on == 0 && without.turns == 0, "a thread just fast enough for %.0f: %.2f, on in %.2f, %u turns",
                  1e6 / cap, without.rate, without.on, without.turns);
            // With time to spare for both: nothing ever changes.
            m.thread = cap * 0.6;
            m.card = cap * 0.7;
            const Seen spare = run(m, Savings::kByRule, 4000, from_on);
            CHECK(spare.rate > 1e6 / cap * 0.999 && spare.on == (from_on ? 1 : 0) && spare.turns == 0, "time to spare at %.0f: %.2f, on in %.2f, %u turns",
                  1e6 / cap, spare.rate, spare.on, spare.turns);
        }
    }
}
}  // namespace

int main() {
    by_hand();
    acted_out();
    std::printf("card_limit_test: %s\n", g_failed ? "FAILED" : "ok");
    return g_failed ? 1 : 0;
}
