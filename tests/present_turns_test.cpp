// The presenting thread's turns (host/present_turns.h) against a card, a game
// and a display acted out: with the card full no picture is lost and each is
// ready right behind its own frame, no present goes out before its copy has run,
// and a display slower than the game gets a new picture at every refresh.
//
// The game queues a frame in pieces and may be two flips ahead of the card
// (Gnm_WaitAndSubmitFlip). The card runs what is queued in order: the frames'
// pieces and, where they were handed in, the pictures' copies.

#include "host/present_turns.h"

#include <algorithm>
#include <cstdio>
#include <deque>
#include <functional>
#include <utility>
#include <vector>

namespace {

int g_bad = 0;
void expect(bool ok, const char* what) {
    if (ok) return;
    ++g_bad;
    std::printf("FAILED: %s\n", what);
}

using Next = std::function<present_turns::Turn(bool, unsigned, bool, unsigned)>;

// How a frame gets to the presenting thread and its copy to the card.
enum class Way {
    kOne,      // once the card has run it, one copy under way at a time (v0.2.41)
    kSeveral,  // the same with several under way
    kTurns,    // as its flip is queued, by present_turns
};

struct Case {
    long frame_us;    // a frame's time on the card
    long swing_us;    // every other frame takes this much more, the rest as much less
    long cpu_us;      // its time on the thread that queues it
    long pace_us;     // no frame begun and no picture put up sooner after the last (0: neither)
    long refresh_us;  // V-Sync: a picture goes up at the display's refresh (0: at once)
    unsigned images, least;
};

struct Outcome {
    long made = 0, shown = 0;
    long lost = 0;            // frames passed over for a newer one before they were copied
    double ready_ms = 0.0;    // from the frame's last piece run to its copy run, the mean
    double ready_most = 0.0;  // the longest
    long early = 0;           // presents asked for before their copy had run (kTurns)
    long over = 0;            // copies begun without V-Sync and with no image to be had
    long missed = 0;          // refreshes without a new picture
};

Outcome act(const Case& c, Way way, const Next& next, unsigned most) {
    constexpr long kStep = 10, kRun = 3'000'000, kPieces = 11, kCopyCpu = 120, kShowCpu = 60, kCopyGpu = 500, kWake = 80;
    struct Item {
        long left;
        long frame;  // the frame it is of
        bool last;   // its last piece: the flip completes
        bool copy;
    };
    struct Picture {
        long frame;
        bool ran;
    };
    std::deque<Item> card;
    std::deque<Picture> pictures;  // copied, not presented: held (kTurns), or on their way with the present asked for
    std::deque<long> queued;       // V-Sync: presented, waiting for a refresh
    std::vector<long> done(1, 0);  // when each frame was done on the card
    Outcome o;
    long frame = 1, piece = 0, cpu = 0, frame_from = 0, completed = 0;  // the game
    long waiting = 0, came = 0;                                         // the newest frame handed over (0: none), and when
    long busy = 0;                                                      // the presenting thread, until
    long ran_at = 0;                                                    // when a copy last ran
    long paced = 0, slot = 0;                                           // the picture at its present (0: none), and when that goes out
    unsigned on_display = 1;                                            // images the display has
    long next_refresh = c.refresh_us, newest = 0, copies = 0;
    double sum = 0.0;

    const auto hand_over = [&](long f, long now) {
        o.lost += waiting != 0;
        waiting = f;
        came = now;
    };
    const auto show = [&](long f) {
        if (c.refresh_us) {
            queued.push_back(f);
            ++on_display;
            return;
        }
        o.shown += f > newest;  // the image before it is the presenter's again
        newest = std::max(newest, f);
    };
    for (long now = 0; now < kRun; now += kStep) {
        // The card.
        if (!card.empty() && (card.front().left -= kStep) <= 0) {
            const Item it = card.front();
            card.pop_front();
            if (it.copy) {
                const double late = static_cast<double>(now - done[static_cast<std::size_t>(it.frame)]) / 1e3;
                sum += late;
                ++copies;
                o.ready_most = std::max(o.ready_most, late);
                ran_at = now;
                for (Picture& p : pictures) p.ran = p.ran || p.frame == it.frame;
                if (way != Way::kTurns) {
                    pictures.pop_front();
                    show(it.frame);
                }
            } else if (it.last) {
                done[static_cast<std::size_t>(it.frame)] = now;
                ++completed;
                if (way != Way::kTurns) hand_over(it.frame, now);
            }
        }
        // The game: a frame's pieces while no more than two flips wait for the card.
        if (now >= cpu && (piece || (frame - completed <= 2 && now >= frame_from))) {
            if (!piece) frame_from = now + c.pace_us;
            cpu = now + c.cpu_us / kPieces;
            ++piece;
            card.push_back({(c.frame_us + (frame % 2 ? c.swing_us : -c.swing_us)) / kPieces, frame, piece == kPieces, false});
            if (piece == kPieces) {
                done.push_back(0);
                ++o.made;
                if (way == Way::kTurns) hand_over(frame, now);
                ++frame;
                piece = 0;
            }
        }
        // The display.
        if (c.refresh_us && now >= next_refresh) {
            next_refresh += c.refresh_us;
            if (!queued.empty()) {
                o.shown += queued.front() > newest;
                newest = queued.front();
                queued.pop_front();
                --on_display;  // the one before goes back
            } else if (now > 200'000) {
                ++o.missed;
            }
        }
        // The presenting thread.
        if (now < busy) continue;
        const bool flipped = waiting && now - came >= kWake;
        const unsigned mine = static_cast<unsigned>(pictures.size()) + (paced ? 1u : 0u);
        const bool image = on_display + mine < c.images;
        const auto copy = [&] {
            pictures.push_back({waiting, false});
            card.push_back({kCopyGpu, waiting, false, true});
            waiting = 0;
            busy = now + kCopyCpu;
        };
        if (way != Way::kTurns) {
            const unsigned under_way = way == Way::kOne ? 1 : 3;
            if (flipped && mine < under_way && image) copy();
            continue;
        }
        if (paced && now >= slot) {
            show(paced);
            paced = 0;
            busy = now + kShowCpu;
            continue;
        }
        const bool ran = !paced && !pictures.empty() && pictures.front().ran && now - ran_at >= kWake;
        present_turns::Turn turn = next(flipped, mine, ran, most);
        if (turn == present_turns::Turn::kCopy && !image) {
            // window.cpp ImageWait: the held pictures go on while an image is waited for.
            o.over += !c.refresh_us;
            turn = ran ? present_turns::Turn::kShow : present_turns::Turn::kWait;
        }
        if (turn == present_turns::Turn::kCopy) {
            copy();
        } else if (turn == present_turns::Turn::kShow && !paced && !pictures.empty()) {
            o.early += !pictures.front().ran;
            paced = pictures.front().frame;
            pictures.pop_front();
            // The pacer (window.cpp PresentPacer): a slot after the last one's, unless that is long past.
            slot = c.pace_us && slot + c.pace_us > now ? slot + c.pace_us : now;
        }
    }
    o.ready_ms = copies ? sum / static_cast<double>(copies) : 0.0;
    return o;
}

double percent(const Outcome& o) { return o.made ? 100.0 * static_cast<double>(o.shown) / static_cast<double>(o.made) : 0.0; }

void say(const char* what, const Outcome& o) {
    std::printf("  %-36s made %4ld, shown %4ld (%5.1f%%), lost %3ld, ready %5.2f ms after its frame (the longest %5.2f), early %ld, over %ld, missed %ld\n",
                what, o.made, o.shown, percent(o), o.lost, o.ready_ms, o.ready_most, o.early, o.over, o.missed);
}

struct Judged {
    const char* name;
    Case c;
};
// The RTX 3070 Ti Laptop at 4K (76 frames a second) and in a light room at 1080p (220), its frames uneven and at a
// steady pace a little under what it manages (engine/steady_pace.h), a 120 cap it holds; three images, the surface's
// least two. The Steam Deck's four with a least of three.
constexpr Judged kFree[] = {
    {"4K, the card full", {13'000, 0, 3'300, 0, 0, 3, 2}},
    {"a light room, the card full", {4'500, 0, 3'000, 0, 0, 3, 2}},
    {"the same, its frames uneven", {4'500, 1'200, 3'000, 0, 0, 3, 2}},
    {"the same at a steady pace", {4'500, 1'200, 3'000, 5'150, 0, 3, 2}},
    {"a 120 cap it holds", {5'500, 1'500, 3'000, 8'333, 0, 3, 2}},
    {"four images with a least of three", {15'000, 2'000, 6'000, 15'800, 0, 4, 3}},
};
// V-Sync at 60 Hz, more made than it shows.
constexpr Judged kVsync[] = {
    {"V-Sync at 60 Hz, 76 made", {13'000, 0, 3'300, 0, 16'667, 3, 2}},
    {"V-Sync at 60 Hz, 220 made", {4'500, 0, 3'000, 0, 16'667, 3, 2}},
};

bool rules(const Next& next) {
    using T = present_turns::Turn;
    bool ok = next(false, 0, false, 2) == T::kWait;         // nothing to do
    ok = ok && next(true, 0, false, 2) == T::kCopy;         // a flip is copied
    ok = ok && next(true, 1, true, 2) == T::kCopy;          // before a held picture's present
    ok = ok && next(true, 2, false, 2) == T::kWait;         // no copy past the most held
    ok = ok && next(true, 2, true, 2) == T::kShow;          // with the most held the present comes first
    ok = ok && next(false, 1, true, 2) == T::kShow;         // a copy that has run is presented
    ok = ok && next(false, 1, false, 2) == T::kWait;        // one that has not is waited for
    return ok;
}

// What the turns must do on the acted-out card; `loud`: the figures said.
bool holds(const Next& next, bool loud) {
    bool ok = true;
    for (const Judged& j : kFree) {
        const Outcome o = act(j.c, Way::kTurns, next, present_turns::most_held(j.c.images, j.c.least));
        if (loud) say(j.name, o);
        ok = ok && !o.lost && o.made - o.shown <= 4 && o.ready_ms < 1.5 && !o.early && !o.over;
    }
    for (const Judged& j : kVsync) {
        const Outcome o = act(j.c, Way::kTurns, next, present_turns::most_held(j.c.images, j.c.least));
        if (loud) say(j.name, o);
        ok = ok && !o.missed && !o.early;
    }
    return ok;
}

}  // namespace

int main() {
    expect(rules(present_turns::next), "the rules one by one");
    using present_turns::most_held;
    expect(most_held(3, 2) == 2 && most_held(4, 3) == 2 && most_held(4, 2) == 3, "as many held as the display lets go of");
    expect(most_held(2, 2) == 1 && most_held(1, 2) == 1, "one at the least");

    std::printf("the way of v0.2.41 (one copy, once the card has run the frame):\n");
    for (int k = 0; k < 2; ++k) {
        const Outcome o = act(kFree[k].c, Way::kOne, present_turns::next, 1);
        say(kFree[k].name, o);
        expect(o.lost > o.made / 10, "the acted-out card loses pictures the old way");
    }
    std::printf("several copies, once the card has run the frame:\n");
    const Outcome several = act(kFree[0].c, Way::kSeveral, present_turns::next, 1);
    say(kFree[0].name, several);
    expect(!several.lost && several.ready_ms > 8.0, "several under way lose none, each about a frame late");
    std::printf("by turns:\n");
    expect(holds(present_turns::next, true), "by turns none is lost, none late, none early");

    // Planted mistakes: each must be seen, by the rules or on the card.
    using T = present_turns::Turn;
    const std::vector<std::pair<const char*, Next>> mistakes = {
        {"a present that does not wait for its copy",
         [](bool flipped, unsigned held, bool, unsigned most) { return flipped && held < most ? T::kCopy : held ? T::kShow : T::kWait; }},
        {"one picture at a time", [](bool flipped, unsigned held, bool ran, unsigned) { return present_turns::next(flipped, held, ran, 1); }},
        {"no copy while one is held",
         [](bool flipped, unsigned held, bool ran, unsigned most) { return held ? (ran ? T::kShow : T::kWait) : present_turns::next(flipped, held, ran, most); }},
        {"held pictures not presented while a flip waits",
         [](bool flipped, unsigned held, bool ran, unsigned most) { return flipped && held >= most ? T::kWait : present_turns::next(flipped, held, ran, most); }},
        {"more held than the display lets go of",
         [](bool flipped, unsigned held, bool ran, unsigned) { return present_turns::next(flipped, held, ran, 9); }},
        {"the present before the copy",
         [](bool flipped, unsigned held, bool ran, unsigned most) { return held && ran ? T::kShow : present_turns::next(flipped, held, ran, most); }},
    };
    int seen = 0;
    for (const auto& [name, next] : mistakes) {
        const bool by_rules = !rules(next), on_card = !holds(next, false);
        seen += by_rules || on_card;
        std::printf("planted: %-48s %s%s%s\n", name, by_rules ? "seen by the rules" : "", by_rules && on_card ? " and " : "", on_card ? "on the card" : "");
    }
    std::printf("%d of %zu planted mistakes seen\n", seen, mistakes.size());
    expect(seen == static_cast<int>(mistakes.size()), "every planted mistake is seen");
    if (g_bad) {
        std::printf("present_turns: %d FAILED\n", g_bad);
        return 1;
    }
    std::printf("present_turns: ok\n");
    return 0;
}
