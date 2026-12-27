// Who waits for the display (host/display_watch.h) and the presenter's slots
// (host/present_slots.h): the rules one by one, then a presenting loop on a
// modelled card against modelled displays - one on time, one that hands an
// image back only once the card's queue has run dry (the standstill seen on
// NVIDIA under Windows), one that is away and hands nothing back, slow and
// uneven ones - and mixtures of them.
#include "host/display_watch.h"
#include "host/present_slots.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <deque>

namespace {
int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);      \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

using display_watch::kNoEnd;
using display_watch::Wait;
using display_watch::Watch;
constexpr std::uint64_t kMs = 1'000'000;

void slots() {
    using present_slots::count;
    CHECK(count(3, 0, false) == 3);  // as many as the swapchain has images
    CHECK(count(2, 0, false) == 2);
    CHECK(count(8, 0, false) == present_slots::kMost);
    CHECK(count(3, 0, true) == 1);   // the presenter's own queue, frame generation's swapchain
    CHECK(count(3, 4, true) == 1);
    CHECK(count(3, 1, false) == 1);  // BBHOST_PRESENT_COPIES=1: one at a time
    CHECK(count(3, 2, false) == 2);
    CHECK(count(3, 9, false) == 3);  // no more than there are images: the menus' vertex buffers go by them
    CHECK(count(1, 0, false) == 1);
    CHECK(count(1, 9, false) == 2);  // (the menus have two at the least)
    CHECK(count(0, 0, false) == 1);  // no swapchain yet
    CHECK(count(3, -5, false) == 3);
}

// How long this thread waits by itself.
void patience() {
    const auto of = [](const Watch& w, float hz, std::uint64_t now) { return display_watch::begin(w, hz, now).patience_ns; };
    Watch w;
    CHECK(of(w, 60.0f, 0) > 2 * 16'666'666ull && of(w, 60.0f, 0) < 50 * kMs);  // two refreshes and more
    CHECK(of(w, 240.0f, 0) == 25 * kMs);
    CHECK(of(w, 0.0f, 0) == of(w, 60.0f, 0));  // not known
    CHECK(of(w, 24.0f, 0) > 2 * 41'666'666ull);
    // From a late image on the card does it, for ten seconds; then this thread is tried again.
    std::uint64_t t = 5000 * kMs;
    display_watch::late(w, t);
    CHECK(w.late == 1 && w.card_until == t + display_watch::kCardLeast);
    CHECK(of(w, 60.0f, t) == 0 && of(w, 60.0f, t + 9999 * kMs) == 0);
    t = w.card_until;
    CHECK(of(w, 60.0f, t) > 2 * 16'666'666ull && of(w, 60.0f, t) < 50 * kMs);
    CHECK(of(w, 240.0f, t) == 25 * kMs);
    // Late again soon after: twice as long each time, to a limit. Later: from the start.
    for (const std::uint64_t s : {20ull, 40ull, 80ull, 80ull}) {
        t = w.card_until + 100 * kMs;
        display_watch::late(w, t);
        CHECK(w.card_until == t + s * 1000 * kMs);
    }
    t = w.card_until + 3000 * kMs;
    display_watch::late(w, t);
    CHECK(w.card_until == t + display_watch::kCardLeast);
    // Tests: always the card, but for a display that is away.
    Watch v;
    v.always = true;
    CHECK(of(v, 60.0f, 0) == 0);
    display_watch::gave_up(v, 0);
    CHECK(of(v, 60.0f, 0) == kNoEnd && of(v, 60.0f, display_watch::kRestLeast) == 0);
}

// The display's own pace, seen while the card waits for its images: what is late goes by it.
void pace() {
    const auto of = [](const Watch& w, float hz, std::uint64_t now) { return display_watch::begin(w, hz, now).patience_ns; };
    Watch w;
    std::uint64_t t = 5000 * kMs;
    display_watch::late(w, t);
    for (int i = 0; i < 8; ++i) display_watch::came_to_card(w, t += 28 * kMs, 9 * kMs);
    CHECK(of(w, 144.0f, w.card_until) == 25 * kMs);  // (seven times between two)
    display_watch::came_to_card(w, t += 28 * kMs, 9 * kMs);
    CHECK(of(w, 144.0f, w.card_until) == 47 * kMs);  // one and a half times 28, and 5
    CHECK(of(w, 40.0f, w.card_until) == 55 * kMs);   // what the refresh rate explains, where that is more
    CHECK(of(w, 144.0f, w.card_until - 1) == 0);
    // Seen anew the next time; until then the old one holds.
    display_watch::late(w, t = w.card_until + 60 * kMs);
    CHECK(of(w, 144.0f, w.card_until) == 47 * kMs);
    for (int i = 0; i < 9; ++i) display_watch::came_to_card(w, t += 12 * kMs, 2 * kMs);
    CHECK(of(w, 144.0f, w.card_until) == 25 * kMs);
    // Only between two images the card stood for: the ones that were back in time say nothing.
    display_watch::late(w, t = w.card_until + 60 * kMs);
    for (int i = 0; i < 40; ++i) display_watch::came_to_card(w, t += 60 * kMs, i % 2 ? 0 : 5 * kMs);
    CHECK(of(w, 144.0f, w.card_until) == 25 * kMs);
    // Nor do those that came back to the presenting thread in between, or a loading screen, which this rule is not told of.
    const std::uint64_t usual = of(Watch{}, 60.0f, 0);
    for (const bool load : {false, true}) {
        Watch v;
        std::uint64_t u = 1000 * kMs;
        display_watch::late(v, u);
        for (int i = 0; i < 40; ++i) {
            display_watch::came_to_card(v, u += (load && i % 5 == 0 ? 6000 : 17) * kMs, 3 * kMs);
            for (int k = 0; k < (load ? 0 : 10); ++k) display_watch::came(v, {}, u += 17 * kMs);
        }
        CHECK(of(v, 60.0f, v.card_until + 1) == usual);
        // Neighbours among them do count.
        for (int i = 0; i < 9; ++i) display_watch::came_to_card(v, u += 60 * kMs, 3 * kMs);
        CHECK(of(v, 60.0f, v.card_until + 1) > usual);
    }
    // However slow: never longer than the card would wait.
    for (int i = 0; i < 9; ++i) display_watch::came_to_card(w, t += 190 * kMs, 150 * kMs);
    CHECK(of(w, 144.0f, w.card_until) == display_watch::kAway);
    // Another display's is its own, and the last image of the one before no neighbour of its first.
    display_watch::another_display(w);
    CHECK(of(w, 144.0f, w.card_until) == 25 * kMs);
    for (int i = 0; i < 8; ++i) display_watch::came_to_card(w, t += 28 * kMs, 9 * kMs);
    CHECK(of(w, 144.0f, w.card_until) == 25 * kMs);
    display_watch::came_to_card(w, t += 28 * kMs, 9 * kMs);
    CHECK(of(w, 144.0f, w.card_until) == 47 * kMs);
}

// The card is behind, not the display: the time counts from the last copy's end.
void copies_first() {
    Watch w;
    std::uint64_t t = 1000 * kMs;
    Wait a = display_watch::begin(w, 144.0f, t);
    for (int i = 0; i < 1000; ++i, t += 10 * kMs) CHECK(display_watch::left(a, t, false) == kNoEnd);
    CHECK(display_watch::left(a, t, true) == 25 * kMs);
    CHECK(display_watch::left(a, t + 24 * kMs, true) == 1 * kMs);
    CHECK(display_watch::left(a, t + 25 * kMs, true) == 0);
    CHECK(display_watch::left(a, t + 90 * kMs, true) == 0);
    // At once where the card does the waiting, whatever the copies.
    display_watch::late(w, t);
    Wait c = display_watch::begin(w, 144.0f, t);
    CHECK(display_watch::left(c, t, false) == 0);
}

// An image that does not come back to the card either: rests of 0.5, 1 ... 32 s, over once the display is on time for a second.
void away() {
    Watch w;
    std::uint64_t t = 1000 * kMs;
    for (const std::uint64_t ms : {500ull, 1000ull, 2000ull, 4000ull, 8000ull, 16000ull, 32000ull, 32000ull}) {
        display_watch::late(w, t);
        t += display_watch::kAway;
        display_watch::gave_up(w, t);
        CHECK(w.rest_until == t + ms * kMs && w.card_until == 0);
        // A wait begun in the rest lasts as long as it, and from its end on as long as any other: the image may be one
        // that stands.
        const std::uint64_t over = w.rest_until;
        for (const std::uint64_t from : {t, over - 1}) {
            Wait a = display_watch::begin(w, 60.0f, from);
            CHECK(display_watch::left(a, from, false) == kNoEnd);  // (the card behind)
            CHECK(display_watch::left(a, from, true) == over - from);
            CHECK(display_watch::left(a, over - 1, true) == 1);
            const std::uint64_t still = display_watch::left(a, over, true);
            CHECK(still == a.usual_ns && still > 2 * 16'666'666ull && still < 50 * kMs);
            CHECK(display_watch::left(a, over + still - 1, true) == 1 && display_watch::left(a, over + still, true) == 0);
        }
        t = over;
        CHECK(display_watch::begin(w, 60.0f, t).patience_ns != kNoEnd);
    }
    CHECK(w.away == 8);
    // How long the card may stand: not at all in a rest. The copy behind the one given up on is no second time.
    CHECK(display_watch::card_most(w, t) == display_watch::kAway);
    display_watch::late(w, t);
    display_watch::gave_up(w, t);
    CHECK(display_watch::card_most(w, t) == 0 && display_watch::card_most(w, w.rest_until - 1) == 0);
    CHECK(display_watch::card_most(w, w.rest_until) == display_watch::kAway);
    const std::uint64_t until = w.rest_until;
    display_watch::gave_up(w, t + 1 * kMs);
    CHECK(w.away == 9 && w.rest_until == until);
    t = until;
    // Back on time: not for a moment only.
    display_watch::late(w, t);
    display_watch::gave_up(w, t);
    const auto on_time = [&w, &t](std::uint64_t took) {
        Wait a = display_watch::begin(w, 60.0f, t);
        (void)display_watch::left(a, t, true);
        t += took;
        display_watch::came(w, a, t);
    };
    for (int i = 0; i < 55; ++i) on_time(17 * kMs);
    CHECK(w.rest_until > t);
    on_time(500 * kMs);  // late once more
    for (int i = 0; i < 55; ++i) on_time(17 * kMs);
    CHECK(w.rest_until > t);
    for (int i = 0; i < 10; ++i) on_time(17 * kMs);
    CHECK(w.rest_until == 0 && w.rest == 0);
    // Well for long when one is given up on: that counts for nothing after it, the first on time ends no rest.
    CHECK(w.well_since && t - w.well_since >= display_watch::kWell);
    display_watch::gave_up(w, t);
    on_time(17 * kMs);
    CHECK(w.rest_until > t);
    for (int i = 0; i < 65; ++i) on_time(17 * kMs);
    CHECK(w.rest_until == 0 && w.rest == 0);
    // An image that came back to the card: the display is there.
    display_watch::gave_up(w, t);
    display_watch::came_to_card(w, t, 3 * kMs);
    CHECK(w.rest == 0 && w.on_card == 1 && w.stood_ns == 3 * kMs && w.longest_ns == 3 * kMs);
}

// A copy kept back until its image is there: for as long as the card may stand, counted from when it ran dry.
void kept_back() {
    using display_watch::Hold;
    const auto left = [](const Hold& h, std::uint64_t now, std::uint64_t most) { return display_watch::left(h, now, most); };
    const std::uint64_t t = 7000 * kMs, most = display_watch::kAway;
    Hold h;
    h.from = t;
    // The card still has work: looked at every millisecond, and no time counts yet.
    for (const std::uint64_t ms : {0ull, 1ull, 199ull, 200ull, 1000ull, 4999ull}) CHECK(left(h, t + ms * kMs, most) == 1 * kMs);
    CHECK(h.stood(t + 300 * kMs) == 0);
    CHECK(left(h, t + 5000 * kMs, most) == 0);  // never dry: a lost device
    // Dry from 60 ms on: 200 more.
    h.dry = t + 60 * kMs;
    CHECK(h.stood(t + 60 * kMs) == 0 && h.stood(t + 75 * kMs) == 15 * kMs);
    CHECK(left(h, t + 60 * kMs, most) == 5 * kMs && left(h, t + 250 * kMs, most) == 5 * kMs);  // (the program's end is looked for between)
    CHECK(left(h, t + 257 * kMs, most) == 3 * kMs && left(h, t + 260 * kMs - 1, most) == 1);
    CHECK(left(h, t + 260 * kMs, most) == 0 && left(h, t + 900 * kMs, most) == 0);
    // Not at all while the presenting thread does the waiting, dry or not: a copy handed in before the one given up on.
    CHECK(left(h, t + 61 * kMs, 0) == 0);
    h.dry = 0;
    CHECK(left(h, t, 0) == 0 && left(h, t + 61 * kMs, 0) == 0);
    // The program gives up on another's image while the card is still busy with what lay before: no more time for this one.
    // (Its thread asks no further then: window.cpp, copy_image_wait.)
    Watch w;
    display_watch::late(w, t);
    CHECK(left(h, t + 1 * kMs, display_watch::card_most(w, t + 1 * kMs)) == 1 * kMs);
    display_watch::gave_up(w, t + 2 * kMs);
    CHECK(left(h, t + 3 * kMs, display_watch::card_most(w, t + 3 * kMs)) == 0);
    // A card that ran dry late still stands no longer than five seconds after the copy's turn came.
    h.dry = t + 4950 * kMs;
    CHECK(left(h, t + 4999 * kMs, most) == 5 * kMs && left(h, t + 5000 * kMs, most) == 0);
}

// ---- The model ---------------------------------------------------------------
// The card runs its queue in order: the game's frames, `frame` ms each, and the pictures' copies, which take no time but
// may be kept back for their image, and everything behind them with them. The game keeps one frame queued behind the one
// that runs (a full card), or makes one every `cap` ms. The presenting thread has up to two copies under way. The display
// hands an image back `pace` ms after the one before, or while it stands only once the card has had nothing to run for
// `turn` ms.
enum class Mode { kWell, kStands, kAway };
struct Display {
    const char* what;
    float hz;
    double pace = 0, frame = 14, cap = 0, turn = 2;
    Mode (*mode)(double s) = [](double) { return Mode::kWell; };  // at `s` seconds
    bool rough = false;   // now and then an image up to 60 ms later
    bool lets_go = false;  // while it stands an image comes back by itself after 40 to 300 ms
};
struct Seen {
    unsigned made = 0, shown = 0;                  // frames, and pictures on the screen
    unsigned stood_made = 0, stood_shown = 0;      // the same while the display stood
    double longest = 0, idle = 0;                  // ms: between two pictures (the display there), the card held by an image
    double first = 0;                              // ms: from the display's return to the next picture
    std::uint64_t late = 0, away = 0;
};
Seen minute(const Display& d, bool by_card, double seconds = 60) {
    constexpr double kTick = 0.25;
    const auto ns = [](double ms) { return static_cast<std::uint64_t>(ms * 1e6); };
    struct Item {
        bool copy = false;
        double left = 0;       // a frame's time still to run
        bool on_card = false;  // the copy waits for its image
        bool back = true;      // the image is there
        double due = 0;        // when it comes by itself
        double reached = -1;   // when the card came to it
        display_watch::Hold hold;
    };
    std::deque<Item> queue;
    Watch w;
    Seen seen;
    std::uint64_t rng = 88172645463325252ull;
    const auto random = [&rng] {
        rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
        return rng >> 8;
    };
    double last_due = 0, last_shown = 0, returned = 0, dry = 0, next_frame = 0;
    unsigned copies = 0, made = 0, copied = 0;
    bool asked = false;      // the presenting thread waits for an image
    Item image;              // that one
    Wait wait;
    bool was_there = true;
    for (double now = 0; now < seconds * 1000; now += kTick) {
        const std::uint64_t at = ns(now + 1000);
        const Mode mode = d.mode(now / 1000);
        // The game.
        if (d.cap > 0) {
            if (now >= next_frame) queue.push_back({false, d.frame}), next_frame += d.cap, ++made;
        } else {
            unsigned frames = 0;
            for (const Item& i : queue) frames += !i.copy;
            for (; frames < 2; ++frames, ++made) queue.push_back({false, d.frame});
        }
        // The card.
        const bool blocked = !queue.empty() && queue.front().copy && queue.front().on_card && !queue.front().back;
        if (blocked) {
            Item& c = queue.front();
            if (c.reached < 0) c.reached = now, c.hold.from = c.hold.dry = at;
            seen.idle += kTick;
            if (!display_watch::left(c.hold, at, display_watch::card_most(w, at))) {
                c.back = true;
                display_watch::gave_up(w, at);
            }
        }
        dry = blocked || queue.empty() ? dry + kTick : 0;
        double t = kTick;
        while (t > 0 && !queue.empty()) {
            Item& i = queue.front();
            if (i.copy) {
                if (i.on_card && !i.back) break;
                if (i.on_card && i.reached < 0) display_watch::came_to_card(w, at, 0);
                queue.pop_front();
                --copies;
                ++seen.shown;
                seen.stood_shown += mode == Mode::kStands;
                if (was_there) seen.longest = std::max(seen.longest, now - last_shown);
                if (!was_there && mode != Mode::kAway) seen.first = std::max(seen.first, now - returned);
                was_there = mode != Mode::kAway;
                last_shown = now;
                continue;
            }
            const double run = std::min(t, i.left);
            i.left -= run;
            t -= run;
            if (i.left <= 0) {
                queue.pop_front();
                ++seen.made;
                seen.stood_made += mode == Mode::kStands;
            }
        }
        // The display: the oldest image it still has.
        Item* kept = nullptr;
        for (Item& i : queue)
            if (i.copy && i.on_card && !i.back && !kept) kept = &i;
        if (!kept && asked && !image.back) kept = &image;
        if (kept) {
            const bool gives = mode == Mode::kWell ? now >= kept->due
                               : mode == Mode::kStands ? dry >= d.turn || (d.lets_go && now >= kept->due + 40 + static_cast<double>(random() % 2'000'000) / 100)
                                                       : false;
            if (gives) {
                kept->back = true;
                dry = 0;
                if (kept != &image) display_watch::came_to_card(w, at, kept->hold.stood(at));
            }
        }
        if (mode == Mode::kAway) was_there = false, returned = now;
        // The presenting thread.
        if (!asked && copies < 2) {
            asked = true;
            image = Item{true};
            image.back = false;
            last_due = image.due = std::max(now, last_due + d.pace) + (d.rough && random() % 32 == 0 ? static_cast<double>(random() % 60) : 0);
            if (mode == Mode::kWell && now >= image.due) image.back = true;
            wait = display_watch::begin(w, d.hz, at);
        }
        if (asked && made > copied) {  // (a frame not shown yet)
            bool hand_in = image.back;
            if (image.back) {
                display_watch::came(w, wait, at);
            } else if (by_card && display_watch::left(wait, at, copies == 0) == 0) {
                if (wait.patience_ns) display_watch::late(w, at);
                image.on_card = hand_in = true;
            }
            if (hand_in) {
                queue.push_back(image);
                ++copies;
                copied = made;
                asked = false;
            }
        }
    }
    (was_there ? seen.longest : seen.first) = std::max(was_there ? seen.longest : seen.first, seconds * 1000 - (was_there ? last_shown : returned));
    seen.late = w.late;
    seen.away = w.away;
    std::printf("%-52s %s %4u frames, %4u shown (%4u of %4u standing), longest %5.0f ms; late %2llu, away %llu, the card held %5.0f ms\n", d.what,
                by_card ? "card " : "here ", seen.made, seen.shown, seen.stood_shown, seen.stood_made, seen.longest,
                static_cast<unsigned long long>(seen.late), static_cast<unsigned long long>(seen.away), seen.idle);
    return seen;
}

void displays() {
    // On time: this thread does the waiting, and nothing is held.
    for (const Display& d : {Display{"144 Hz, at once", 144}, Display{"60 Hz, V-Sync", 60, 16.667}, Display{"60 Hz, V-Sync, 10 ms a frame", 60, 16.667, 10},
                             Display{"60 Hz at half its rate", 60, 33.333}, Display{"240 Hz, V-Sync, 3 ms a frame", 240, 4.167, 3},
                             Display{"120 Hz shown at 60", 120, 16.667}, Display{"60 Hz, V-Sync, a frame every 16.7 ms", 60, 16.683, 9, 16.667}}) {
        const Seen s = minute(d, true), t = minute(d, false);
        CHECK(s.late == 0 && s.idle == 0);
        CHECK(s.shown == t.shown && s.made == t.made);
    }
    // Standing until the queue is dry. With this thread waiting the picture stands for as long; with the card nearly every frame is shown.
    const auto five = [](double s) { return s >= 2 && s < 7 ? Mode::kStands : Mode::kWell; };
    const auto now_and_then = [](double s) { return s >= 2 && s - 3 * static_cast<int>(s / 3) < 0.5 ? Mode::kStands : Mode::kWell; };
    const auto all = [](double s) { return s >= 2 ? Mode::kStands : Mode::kWell; };
    for (const float hz : {60.0f, 144.0f}) {
        for (const double turn : {2.0, 8.0}) {
            Display d{hz < 100 ? "60 Hz, stands for 5 s" : "144 Hz, stands for 5 s", hz, 0, 14, 0, turn, five};
            CHECK(minute(d, false).longest >= 5000);
            Seen s = minute(d, true);
            CHECK(s.longest <= 110 && s.stood_shown * 10 >= s.stood_made * 9 && s.away == 0);
            d.what = hz < 100 ? "60 Hz, 0.5 s every 3 s" : "144 Hz, 0.5 s every 3 s";
            d.mode = now_and_then;
            s = minute(d, true);
            CHECK(s.longest <= 110 && s.away == 0);
            d.what = hz < 100 ? "60 Hz, stands from 2 s on" : "144 Hz, stands from 2 s on";
            d.mode = all;
            s = minute(d, true);
            CHECK(s.longest <= 110 && s.stood_shown * 100 >= s.stood_made * 97 && s.away == 0);
            CHECK(s.late <= 4);  // after 10, 30 and 70 s
            d.what = "the same, 40 ms a frame";
            d.frame = 40;
            s = minute(d, true);
            CHECK(s.longest <= 200 && s.away == 0);
            d.what = "the same, 14 ms, ends by itself after 40-300 ms";
            d.frame = 14;
            d.lets_go = true;
            s = minute(d, true);
            CHECK(s.longest <= 110 && s.stood_shown * 100 >= s.stood_made * 95 && s.away == 0);
        }
    }
    // The card not full: it runs dry by itself, and the display is never late.
    {
        const Seen s = minute(Display{"60 Hz, stands, the card half full", 60, 0, 8, 16.667, 2, all}, true);
        CHECK(s.late == 0 && s.shown * 100 >= s.made * 99);
    }
    // Away: the game keeps nearly all of its time.
    {
        const auto gone = [](double s) { return s >= 2 && s < 58 ? Mode::kAway : Mode::kWell; };
        const Seen s = minute(Display{"away for 56 s", 60, 0, 14, 0, 2, gone}, true);
        CHECK(s.away >= 1 && s.away <= 7 && s.idle <= 1500);
        CHECK(s.made >= 4000);
    }
    // Away, then well for a while, then standing: the stop is still cut short.
    for (const double well : {2.0, 10.0}) {
        static double from;
        from = 72 + well;
        const auto after = [](double s) { return s >= 2 && s < 72 ? Mode::kAway : s >= from && s < from + 30 ? Mode::kStands : Mode::kWell; };
        const Seen s = minute(Display{"away for 70 s, then well, then stands for 30 s", 60, 0, 14, 0, 2, after}, true, 110);
        CHECK(s.longest <= 110 && s.stood_shown * 10 >= s.stood_made * 9);
        CHECK(s.first <= 40);
    }
    // Away for a moment only - long enough to be given up on - and standing from then on: no longer than the rest.
    {
        const auto then_stands = [](double s) { return s < 2 ? Mode::kWell : s < 2.5 ? Mode::kAway : s < 35 ? Mode::kStands : Mode::kWell; };
        for (const float hz : {60.0f, 144.0f}) {
            const Seen s = minute(Display{"away for 0.5 s, then stands for 33 s", hz, 0, 14, 0, 2, then_stands}, true);
            CHECK(s.longest <= 110 && s.away == 1 && s.stood_made - s.stood_shown <= 45);
            CHECK(s.first <= 600);  // (the rest's 500 ms, and the usual patience)
        }
    }
    // Stands, then goes away: once more given up on, then left alone.
    {
        const auto then_gone = [](double s) { return s < 2 ? Mode::kWell : s < 8 ? Mode::kStands : Mode::kAway; };
        const Seen s = minute(Display{"stands for 6 s, then away", 60, 0, 14, 0, 2, then_gone}, true);
        CHECK(s.away <= 7 && s.idle <= 2800);
    }
    // Slower than its mode says, and nothing wrong with it: the game is held to the display once, for ten seconds, until
    // its pace is known. One stop, and a display on time again: the same.
    const auto one_stop = [](double s) { return s >= 10 && s < 10.05 ? Mode::kAway : Mode::kWell; };
    for (const Display& d : {Display{"144 Hz shown at 36", 144, 27.778, 7}, Display{"144 Hz shown at 30", 144, 33.333, 7},
                             Display{"a window given 10 pictures a second", 60, 100}, Display{"60 Hz at half its rate, one stop", 60, 33.333, 9, 16.667, 2, one_stop},
                             Display{"144 Hz shown at 60, 9 ms a frame, one stop", 144, 16.667, 9, 0, 2, one_stop}}) {
        const Seen s = minute(d, true), t = minute(d, false);
        CHECK(s.late <= 1 && s.made * 100 >= t.made * 80);
    }
    // The same and uneven ones: no fewer pictures than with this thread waiting, whoever waits.
    for (Display d : {Display{"144 Hz shown at 30", 144, 33.333, 7}, Display{"a window given 10 pictures a second", 60, 100},
                      Display{"144 Hz, uneven", 144, 0, 7, 0, 2, [](double) { return Mode::kWell; }, true},
                      Display{"60 Hz, uneven", 60, 16.667, 14, 0, 2, [](double) { return Mode::kWell; }, true}}) {
        const Seen s = minute(d, true), t = minute(d, false);
        CHECK(s.shown * 100 >= t.shown * 97);
        CHECK(s.longest <= t.longest + 25);
        CHECK(s.away == 0);
    }
}
}  // namespace

int main() {
    slots();
    patience();
    pace();
    copies_first();
    away();
    kept_back();
    displays();
    if (g_fail) {
        std::printf("display_watch_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("display_watch_test: ok\n");
    return 0;
}
