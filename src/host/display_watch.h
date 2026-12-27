#pragma once

// Who waits for the display: this program or the graphics card (host/window.cpp).
//
// A picture's copy may write into its swapchain image once the display has let
// go of it. In most games the graphics card waits for that: the copy lies in
// the game's queue, and nothing behind it runs until the image is back. That
// ties the game to the display, some frames late, so here the presenting thread
// does the waiting (since 2026-10-08): the game goes on, and the display gets
// the newest frame.
//
// With the card full that has a cost. The driver puts pictures on the screen
// with work of its own on the same card, and a queue that never runs dry can
// leave it without a turn: on NVIDIA cards under Windows the picture stood
// still while the game ran on at its full rate, its sound with it - 0.43 and
// 0.58 s in one recording, 60 to 290 ms at a time in the logs of an RTX 2060,
// 28.8 s in one of an RTX 5080, which ended as the game paused for 186 ms. All
// that time this thread sat in the wait for its image, every copy long run.
// While the card waits, its queue is dry and the display has its turn.
//
// So this thread waits as long as the display's refresh rate can explain. For
// an image later than that the card waits: the copy is handed in at once, and
// the submission thread keeps it back until the image is there, with all that
// the game hands over behind it, so that the card runs dry. So it goes for every
// image that is not back yet, for a while, before this thread is tried again.
// And where that does not bring an image back either - a covered window, a
// screen switched off - the copy goes in all the same (into an image the display
// still has: at worst it shows the new picture a moment early), the game goes
// on, and this thread waits again.
//
// It is this program that keeps the copy back, not the card's queue. NVIDIA's
// driver may wait for that queue inside a present, in the kernel and with the
// device's lock held, and a signal from here needs the same lock: a copy that
// waited in the queue for a semaphore this program signals stopped a game for
// good (2026-12-24).
//
// A display may also be slower than its refresh rate says and nothing be wrong
// with it: V-Sync at half the rate, a window given 36 pictures a second on a
// 144 Hz screen. While the card waits it is seen how far apart the images come
// back, and an image is late only against that from then on: the game does not
// stay tied to such a display.
//
// Rules only, no clock, thread or Vulkan of its own: tests/display_watch_test.cpp.

#include <algorithm>
#include <cstdint>

namespace display_watch {

// The longest the card waits for one image: with its queue dry the display needs a few milliseconds.
inline constexpr std::uint64_t kAway = 200'000'000;
// After that this thread does the waiting for this long, twice as long each time ...
inline constexpr std::uint64_t kRestLeast = 500'000'000, kRestMost = 32'000'000'000;
// ... and no longer than until the display has been on time for this long.
inline constexpr std::uint64_t kWell = 1'000'000'000;
// From a late image on the card does the waiting for this long, twice as long where the next is late soon after.
inline constexpr std::uint64_t kCardLeast = 10'000'000'000, kCardMost = 80'000'000'000;
inline constexpr std::uint64_t kSoon = 2'000'000'000;
// How many images coming back to a waiting card, one after the other, tell the display's pace.
inline constexpr std::uint64_t kPace = 8;
inline constexpr std::uint64_t kNoEnd = ~0ull;

// Over the whole run.
struct Watch {
    bool always = false;                         // tests: the card waits for every image that is not back at once
    std::uint64_t card_until = 0, card_for = 0;  // the card waits until then; for how long that was
    std::uint64_t rest_until = 0, rest = 0;      // this thread waits until then, however long it takes; for how long that was
    std::uint64_t well_since = 0;                // every image on time since then (0: the last was not)
    // The display's own pace, seen while the card waited: the last image that came back to it, the times between two
    // such and how many, and what they made (0: not seen).
    std::uint64_t back_at = 0, apart_ns = 0, apart = 0, pace_ns = 0;
    // For the log: images late here, those that came back to the card, how long it stood for them, and those given up on.
    std::uint64_t late = 0, on_card = 0, stood_ns = 0, longest_ns = 0, away = 0;
};

// One wait for an image on this thread.
struct Wait {
    std::uint64_t usual_ns = 0;        // what the display's refresh rate, or its own pace, explains, from the last copy's end
    std::uint64_t patience_ns = 0;     // how long this one may take (0: the card waits at once; kNoEnd: until rest_until)
    std::uint64_t rest_until = 0;      // from then on as long as usual
    std::uint64_t copies_done_at = 0;  // when every copy handed in was first seen done
};

// `hz` 0: not known, taken for 60. With V-Sync an image is back at the display's next refresh, one later with a
// compositor between; 5 ms on top, 25 at the least. A display seen to be slower than that: one and a half times its
// pace, and the 5 ms.
inline Wait begin(const Watch& w, float hz, std::uint64_t now) {
    const auto period = static_cast<std::uint64_t>(1e9 / static_cast<double>(std::clamp(hz > 0.0f ? hz : 60.0f, 20.0f, 1000.0f)));
    Wait a;
    a.usual_ns = std::max<std::uint64_t>(period * 2 + 5'000'000, 25'000'000);
    if (w.pace_ns) a.usual_ns = std::max(a.usual_ns, std::min(w.pace_ns * 3 / 2 + 5'000'000, kAway));
    if (now < w.rest_until) {
        a.patience_ns = kNoEnd;
        a.rest_until = w.rest_until;
    } else {
        a.patience_ns = w.always || now < w.card_until ? 0 : a.usual_ns;
    }
    return a;
}

// The image is not back at `now`: how long this thread still waits for it before it asks again (kNoEnd: until a copy has
// run), 0 where the card is to do that. `copies_done`: every copy handed in has run - before, the card is behind and not
// the display.
inline std::uint64_t left(Wait& a, std::uint64_t now, bool copies_done) {
    if (!a.patience_ns) return 0;
    if (!a.copies_done_at) {
        if (!copies_done) return kNoEnd;
        a.copies_done_at = now;
    }
    if (a.patience_ns == kNoEnd) {
        if (now < a.rest_until) return a.rest_until - now;
        // The rest is over and the image still missing: it may be one that stands, and no wait may outlast a rest.
        a.patience_ns = a.usual_ns;
        a.copies_done_at = now;
    }
    const std::uint64_t due = a.copies_done_at + a.patience_ns;
    return now < due ? due - now : 0;
}

// This thread's patience ran out.
inline void late(Watch& w, std::uint64_t now) {
    ++w.late;
    w.card_for = w.card_until && now - w.card_until < kSoon ? std::min(w.card_for * 2, kCardMost) : kCardLeast;
    w.card_until = now + w.card_for;
    w.well_since = 0;
    w.back_at = w.apart_ns = w.apart = 0;  // (its pace is seen anew)
}

// An image came back to this thread. A display on time for a while is not away, whatever it was before.
inline void came(Watch& w, const Wait& a, std::uint64_t now) {
    w.back_at = 0;  // (the next that comes back to the card is not the neighbour of the last that did)
    if (a.copies_done_at && now - a.copies_done_at > a.usual_ns) {
        w.well_since = 0;
    } else if (!w.well_since) {
        w.well_since = now;
    } else if (now - w.well_since >= kWell) {
        w.rest = w.rest_until = 0;
    }
}

// How long the card may stand for an image at `now`: not at all while this thread does the waiting (a copy handed in
// before the one that was given up on).
inline std::uint64_t card_most(const Watch& w, std::uint64_t now) { return now < w.rest_until ? 0 : kAway; }

// The submission thread at a copy whose image the display still has.
struct Hold {
    std::uint64_t from = 0;  // when it came to the copy
    std::uint64_t dry = 0;   // when all that was handed in before had run (0: not yet): the card has stood idle since then
    std::uint64_t stood(std::uint64_t now) const { return dry ? now - dry : 0; }
};
// However long the card takes to run dry (a lost device, or worse): nothing waits longer than this for a picture.
inline constexpr std::uint64_t kHoldMost = 5'000'000'000;
// The image is not back at `now`, and the card may stand for it for `most`: how long until the next look, 0 where the copy
// goes in all the same.
inline std::uint64_t left(const Hold& h, std::uint64_t now, std::uint64_t most) {
    if (h.stood(now) >= most || now - h.from >= kHoldMost) return 0;
    return h.dry ? std::min<std::uint64_t>(most - h.stood(now), 5'000'000) : 1'000'000;
}

// An image came back to the card at `now`, `stood` after the card had run dry at its copy (0: before that).
inline void came_to_card(Watch& w, std::uint64_t now, std::uint64_t stood) {
    // Two the card had to wait for, one right behind the other, lie as far apart as the display lets them. Further apart
    // than the card ever waits, something else lay between: a loading screen, another window in front.
    if (stood && w.back_at && now - w.back_at < kAway) {
        w.apart_ns += now - w.back_at;
        if (++w.apart >= kPace) w.pace_ns = w.apart_ns / w.apart;
    }
    w.back_at = stood ? now : 0;
    ++w.on_card;
    w.stood_ns += stood;
    w.longest_ns = std::max(w.longest_ns, stood);
    w.rest = 0;
}

// One did not, within kAway: the card's wait is no help.
inline void gave_up(Watch& w, std::uint64_t now) {
    if (now < w.rest_until) return;  // (the one behind it)
    ++w.away;
    w.rest = w.rest ? std::min(w.rest * 2, kRestMost) : kRestLeast;
    w.rest_until = now + w.rest;
    w.card_until = w.card_for = w.well_since = w.back_at = 0;
}

// Another swapchain - another size, mode or monitor: its pace is its own.
inline void another_display(Watch& w) { w.back_at = w.apart_ns = w.apart = w.pace_ns = 0; }

}  // namespace display_watch
