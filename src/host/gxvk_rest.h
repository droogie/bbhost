// The draw pool's duty (host/gxvk_lists.h resting): whether it works - commits
// the GX-native draws ahead of the command processor - or rests, the command
// processor drawing them in order with the constant buffers' homes as without
// the pool. The decision alone, a function of half-second windows of the main
// loop's frame, so tests/gxvk_rest_test.cpp drives it without the game.
//
// The pool works only where it shortens the frame. Its two threads beside the
// game's own can make the game's code slower (on two Xeon Gold 6230 the main
// loop's work a frame was 0.4-0.5 ms longer at Central Yharnam and in the
// sewers under it, which ran 3.8% and 5.6% slower with the pool than without
// it, uncapped), so where the command processor drawing in order holds no
// frame back the pool's work is a cost:
//  - At a frame cap holding the frame (two windows in a row with the limiter
//    waiting 15% of the window or more) it rests. It works again when the
//    command processor, drawing everything, is busy 85% with the frame meeting
//    its cap narrowly (the limiter waiting under 15%; the medians of the last
//    three windows at the cap, a window just off it in between not starting
//    the count again - with more the cap holds the frame with room: until
//    2026-11-10 any one window 85% busy woke the pool, and at Central Yharnam
//    at a 90 cap on two Xeon Gold 6230 with Windows' default acted out, the
//    command processor 71-75% busy at rest, one such window kept it working
//    through a measure window the cap held either way, 1.2 cores), or busy 92%
//    (the medians of the same three windows) however long the limiter waits: a
//    command processor that saturated drops frames resting - at Old Yharnam at
//    the same 90 cap, 92-97% busy at rest with the limiter waiting 15-21%,
//    resting left 4-15 frames of a 30 s window over 16.7 ms against 2 working,
//    and the 99th percentile frame 1.7 ms longer (15.4 against 13.7 ms), for
//    0.8 of a core and 4 W saved,
//    or the limiter waits under 8% and the main loop is held back by the command
//    processor's backlog 20% of the time or more (a frame that misses its cap
//    for the main loop's own work or the GPU's gains nothing from the pool); a
//    frame under 85% of its cap is held by no cap, however the limiter waits:
//    with uneven frames the fast ones still meet it while the frame rate sits
//    well under it. Such a window counts toward no rest at the cap, and resting
//    at a cap the pool works again once the median of the same three windows'
//    frame rates is under 85% of the cap - unless the GPU is busy 90% over the
//    last three windows (their mean: a Steam Deck's GPU moves between 88 and
//    97% from one window to the next), where the pool's work buys no frame and
//    on an APU its CPU time is the GPU's power. At Cainhurst's roof at a 120
//    cap on two Xeon Gold 6230
//    the place's event takes the frame to 80-97 fps for a few seconds with the
//    limiter still waiting 15-24% and the command processor 88-94% busy; with
//    the limiter's wait alone deciding, the pool rested through it for 7-9 s
//    in four runs of six once the drains were gone from the command processor
//    (v0.2.33's woke it after 2 s), and the window ran 6.6% slower. Six windows
//    with no cap at all - or the limiter waiting under 8% - end the rest the
//    same way, the median of their frame rates under 85% of the cap, to the
//    place's experiments (below: uncapped play after the title's menus met the
//    960 cap - v0.2.30 rested through the first places on that rest, as they
//    held the game back by little). A
//    rest that ended within 30 s makes the next one wait longer: 5 s, doubling
//    to 160 s; a longer one sets the wait back to 5 s, and so does one a
//    loading screen came into (a tour of the five census places at 60, a
//    lamp's travel between each two, woke the pool at each arrival 27 s into
//    its rest, and the doubled waits kept it working 40 s into the third
//    place) - and so does a wake for a frame far from its cap with the command
//    processor under 85% busy (the place's own hitch; with it busier the rest
//    itself holds the frame down, and the wait doubles).
//  - Near its cap (two windows in a row with the limiter waiting 8% of the
//    window or more, but not 15% twice) the frame meets the cap, narrowly: the
//    pool's work buys a frame there only if the frame would miss the cap
//    without it. A trial rest asks - the switch's three windows, then three
//    counted (two when they agree, which fixes the medians of three): where the
//    counted ones would keep a rest at the cap (their medians: the limiter still
//    waiting 8% or more, the command processor's share not ending it) the rest
//    goes on as a cap's; else the pool works
//    again, and the next trial waits as after a short rest at a cap (the same
//    backoff). Until 2026-11-10 a working pool never rested there ("no
//    experiment"), and since every loading screen starts a place working, a
//    place whose frame takes 85-92% of its cap's interval - a cap a machine
//    nearly makes - kept the pool working for good.
//  - With no cap holding the frame (uncapped, or a frame slower than its cap)
//    the frame rate decides, measured both ways at the place: an experiment
//    switches to the other state and back, and compares the frame rate there
//    with the windows on either side of it (a b a: a place growing heavier or
//    lighter meanwhile cancels out). The pool rests where resting costs nothing
//    - the frame under 0.5% slower resting than working - and works anywhere
//    else. The game held back by the command processor while resting only
//    rules the pool out: the pool shortens the frame by keeping the command
//    processor's backlog from holding the game back, so where resting holds it
//    back under 10% of the time (the median of the experiment's resting
//    windows) the pool rests unless the frame resting is 8% slower. There its
//    work is a cost or nothing - on two Xeon Gold 6230 the main loop's own
//    work 0.35 ms a frame longer beside its threads at Central Yharnam (held
//    back 0.3-0.7% resting), and the census found the homes alone 1.1% ahead
//    of the pool at the Nightmare of Mensis (12%) - and the frame rate alone,
//    4 s each way, can be 2-3% off: two probes at Central Yharnam found the
//    frame 0.7-1.9% faster working, and resting ran 2.4% faster than working
//    through the window. Where the share is high it says little on its own: under
//    Windows on an RTX 3070 Ti Laptop GPU it is 73-87% at Central Yharnam,
//    Cainhurst's courtyard and the sewer pit with the pool or without it, and
//    the pool there gains 2-4%; v0.2.30's rule, a probe of 2.5 s against the
//    windows before it that woke the pool only with the game held back 20% and
//    the frame 3% slower, forwent those gains, and a rest that crossed a
//    loading screen into a place that holds the game back by little
//    (Byrgenwerth's lake) was never asked again.
//    Experiments come 10 s after the pool began to work at a place (a loading
//    screen's end), then twice as far each time (to 4 minutes): from working a
//    probe (rest, then work again), from a rest an experiment decided an ask
//    (work, then rest again). Each phase is eight windows after the switch's
//    three: a switch takes 1-2 s to settle either way (resting 5 s at a time,
//    then working 5 s, the sewer pit's first seconds of a rest ran 2-3% slower
//    than its last - the command processor's caches cold for the lookups the
//    pool made - and Old Yharnam's and Cainhurst's courtyard's first second
//    ran faster, before the command processor's backlog filled); a probe's
//    rest 8% slower than the pool's windows before it after
//    three windows, or an ask's work 8% faster, decides at once (Old Yharnam's
//    probes ran 7-23% slower), and the next experiment comes four times as far
//    instead of twice. Two windows in a row 20% slower decide it even sooner,
//    the switch's own among them: on an RTX 4070 at 2560x1440 the places ran 28
//    to 47% slower resting, three seconds of 95 frames a second in the middle of
//    166. Of 384 probes on record none that found the rest to cost less than 8%
//    had a second under 0.86 of the frame rate before it, with 45 frames a second
//    or more. And the place behind the next loading screen is first asked after
//    40 s then, not 10. A rest an experiment decided asks again at once
//    when the game is held back 20% or more of the time (the median of six
//    windows) with the frame 5% slower than the experiment found it resting
//    (the place grew heavier); an ask that comes due while the rest holds the
//    game back under 10% is not made (the next comes twice as far).
//  - A GPU-bound frame (the GPU busy 90% of two windows in a row) rests it: the
//    pool cannot shorten it, and on an APU its CPU time is the GPU's power. The
//    rest ends once the GPU has room - busy under 80% over the last six windows
//    (the median) - and the place's experiments decide from there; at a cap the
//    command processor's share ends it only with the GPU under 80% in its
//    window: on a Steam Deck at Old Yharnam, 88-97% from one window to the
//    next, the pool rested and woke four times in 20 s uncapped and five at 60
//    with a line at 90%. With no cap holding the frame (the limiter waiting
//    under 8% as it began), the rest is judged by the frame when the GPU has
//    room: resting 8% slower than the GPU-bound windows that began it, the
//    frame was the GPU's only because the pool worked - resting, the command
//    processor in order holds it back - and that is an experiment's clear
//    answer: the next experiment four times as far, and no GPU-bound rest
//    before it (a loading screen starts the place over). On an RTX 4070 with
//    two Xeon Gold 6230, uncapped, the Hunter's Dream ran 204-208 fps working
//    (the GPU 91-95% busy) and ~170 resting (the command processor 100%, the
//    game held back 70%), Cainhurst's courtyard 166-170 and 106-113: the rest
//    began after two windows, ended after six, and began again two windows
//    later, ten times in every 20 s, and the places ran 180-184 and 121-124
//    fps against 216 and 167 with the pool never resting. A rest that ran as
//    fast (an APU's, the frame the GPU's either way) is the GPU's as before.
//    That judgement waited for the GPU's room, and where resting costs 10-18%
//    the GPU's share resting lands on the 80% line itself: at Old Yharnam at
//    2560x1600 on the RTX 4070 (127.7-130.0 fps working, the GPU 98% busy;
//    105.6-111.4 resting, the command processor 95-100%, the GPU 83-88%) the
//    rest was judged only when the arrival's first six windows happened to dip
//    under it - 12 runs of 22 - and lasted to the next loading screen in the
//    other ten; the Hunter's Dream at 1080p (184 resting, the GPU 81-82%,
//    against 208-217 working) in two of six. So since 2026-12-19 (rule 1,
//    BBHOST_GXVK_REST_RULE) a GPU-bound rest with no cap holding the frame is a
//    trial judged by the frame alone, as an experiment is: it begins after
//    three GPU-bound windows in a row past the place's first (a switch's three
//    are not the place's, nor a loading screen's next 10 s: working there runs
//    1-3% under its later rate where resting does not - kGpuFirstNs), their
//    median frame rate its reference; resting 8% slower than that after the
//    switch's windows and three counted is a clear answer at once (the pool
//    works, the next experiment and trial four times as far); else, after eight
//    counted, the pool works again as long, and the rest goes on as the GPU's
//    where it ran within 2% of the work on either side of it (the frame the
//    GPU's either way: the laptop's places, 96-98% busy resting, 0.2-1.0%
//    slower; Central Yharnam at 2560x1600 on an RTX 4070, both the GPU's and the
//    command processor's, 0.1-0.9% slower in the trials at 10 s) - else the pool
//    works, the next trial no sooner than the next experiment. A rest so kept ends as any GPU
//    rest, and also once its frame falls 5% under what its trial found with the
//    game held back 20% (a heavier place), or - the GPU under 90% resting - when
//    the next experiment comes due (an answer 2% from the line can be the
//    windows' noise): the pool works, and a trial asks anew. At a cap nothing
//    changes, and a probe's clear answer holds trials off as a trial's does.
//    The GPU's share is the busy meter's (host/gpu_busy.cpp). With the meter off
//    no window is GPU-bound: no GPU-bound rest and no trial begin, and the cap's
//    rule and the experiments decide alone, the same under rule 0 and rule 1 (at
//    Old Yharnam the probe's clear answer keeps the pool working). The trial's
//    measure and verdict are frame rates; only its start, and a kept rest's end
//    and asks, read the meter. In v0.2.38 and v0.2.39 the meter ran only with
//    tooling (off by default there), the performance overlay or the GPU busy
//    graph, so a player's pool decided one way and the same player's with the
//    overlay on - or our gates, tooling on - another; since v0.2.40 it runs
//    whenever a duty decides by it (meter_why below: the pool's, the run
//    commit's, or the recorder's rest, host/recorder_rest.h), whatever Tooling
//    says, and BBHOST_GPU_BUSY=0 still turns it off (the duty then as just said).
//  - Evenness (rule 1, kLate): a rest the frame rate allows goes on only where
//    its frames come as evenly as working's - each window carries the game's
//    flips in it (FlipWindow: their count, their longest 16 intervals and how
//    many of those came late, longer than kLate times the window's mean
//    interval), a phase sums them (Tops). More of the rest's frames late than
//    working's share of them brings by chance (kEvenChance), and kEvenShare of
//    its frames more: uneven, the pool works. A probe, an ask and a GPU trial
//    (BBHOST_GXVK_REST_GPU=1) compare their resting phase with their working
//    one; a rest at a cap is judged kSkip + kPhase windows in and again kPhase
//    later (its frames so far), against the last kPhase working windows at the
//    cap (with frames measured, a rest at a cap begins only once they are all
//    there) - uneven, the next rest there waits the cap's backoff, doubled. A
//    rest at a cap carried across a loading screen works at the next place's
//    first window with flips: that place's frames judge its next rest there.
//    Windows without flips (frames 0), BBHOST_GXVK_REST_EVEN=0 (State::even <
//    0) and rule 0: the frame rate alone.
//  - GPU-bound rests (rule 1, State::gpu_rests, BBHOST_GXVK_REST_GPU=1): off by
//    default - where the GPU is the limit and no cap holds the frame the pool
//    works: no trial, no probe while GPU-bound, and a rest the GPU takes over
//    ends (kEvGpuNoRest), one a cap began included once the limiter no longer
//    waits. The trial's 4-s phases could not tell its rests' frames from
//    working's on a laptop (the work after its rest as uneven as the rest).
//  - The steady pace (engine/steady_pace.h) holds a frame a cap does not: a
//    pace a little under what the frames manage, its wait its own (the caller
//    passes none). Since v0.2.40 (rule 1) its rate is no cap either: a frame it
//    holds is uncapped here (Window::paced). As a cap, a rest begun at a real
//    one - a menu that met it - went on through the world: the pace followed
//    the resting frames down, the frame never far under its rate and the game
//    seldom held back 20% under it (on an RTX 3070 Ti Laptop GPU with V-Sync
//    off, two runs of three rested every second in the world).
//  - A loading screen: its windows are not the place's and count for nothing;
//    an experiment under way is dropped. The next place is one no experiment
//    has judged, so a rest an experiment decided or the GPU began ends with it
//    and the experiments start again 10 s after it; a rest at a cap goes on (at
//    60 the cap's rule decides at the next place too).
#pragma once

#include <cstdint>

namespace gxvk_rest {

constexpr double kRestSlack = 0.15;  // the limiter's wait, as a share of a window, that counts toward a rest at a cap
constexpr double kWakeSlack = 0.08;  // under it the cap no longer holds the frame
constexpr double kWakeCp = 0.85;     // the command processor busy this share of a window ends a rest at a cap
constexpr double kSaturated = 0.92;  // ... and this share over three windows' medians, however long the limiter waits
constexpr double kWorkHeld = 0.20;   // the main loop held back by the command processor this share (the median of six windows)
constexpr double kFar = 0.85;        // a frame under this share of its cap: no cap holds it, however the limiter waits
constexpr double kCost = 0.005;      // resting no more than this much slower than working costs nothing: the pool rests
constexpr double kClear = 0.08;      // an experiment's other state this much slower (a probe) or faster (an ask): decided at once
constexpr double kPlain = 0.20;      // a probe's (or a GPU trial's) rest this much slower in two windows in a row, the switch's too: at once
constexpr double kHeavier = 0.05;    // a rest an experiment decided, held back 20%: this much slower than it found it asks again
constexpr double kQuiet = 0.10;      // resting holds the game back under this share (the median of an experiment's resting windows): the pool cannot shorten the frame
constexpr double kGpuBound = 0.90;   // the GPU busy this share of a window: the frame is the GPU's
constexpr double kGpuFree = 0.80;    // a rest the GPU began ends with the GPU busy under this (the median of six windows)
constexpr double kGpuSame = 0.02;    // a GPU trial (rule 1): resting this much slower than working or less - the frame is the GPU's
constexpr int kQuietWindows = 2;     // windows in a row with the cap holding the frame, or GPU-bound
constexpr int kGpuRef = 3;           // a GPU trial (rule 1): GPU-bound working windows in a row past the place's first that begin it
constexpr int kCapWindows = 3;       // resting at a cap: the command processor's busy share and the wait are the median of this many windows
constexpr int kTrialWindows = 3;     // a trial rest near the cap: its counted windows, after the switch's kSkip
constexpr int kHeldWindows = 6;      // resting: the held-back share is the median of this many windows
constexpr int kSkip = 3;             // an experiment's phase (and a state after any switch): its first windows are the switch's
constexpr int kPhase = 8;            // ... then this many are counted: the phase's frame rate is their median
constexpr int kEarly = 3;            // an experiment's middle phase decides at once after this many counted windows (kClear)
constexpr std::uint64_t kBackoffFirstNs = 5'000'000'000ull, kBackoffMostNs = 160'000'000'000ull, kShortRestNs = 30'000'000'000ull;
constexpr std::uint64_t kProbeFirstNs = 10'000'000'000ull, kProbeMostNs = 240'000'000'000ull;
// A GPU trial (rule 1): none in a place's first this long after a loading screen - as the first probe - its frame not yet
// the place's: the pool working at Central Yharnam at 2560x1600 (an RTX 4070) ran 135.9, 140.4, 142.1, 142.9 fps in the
// 5 s bins after its arrival's trial, resting a flat 138.5 - a trial in those seconds compares the arrival, not the place.
constexpr std::uint64_t kGpuFirstNs = kProbeFirstNs;
// Frame-time evenness: a rest the frame rate allows goes on only where its frames come as evenly as working's. Resting,
// the command processor draws every draw in order, and its long draws land on the frame as the pool's do not: at a 120
// cap at Central Yharnam on an RTX 4070 resting ran the same 119.9 fps as working with 1.4-1.5% of its frames longer than
// 10.4 ms against 0.0-0.1% (the 99th percentile 11.5 ms against 9.2). A frame here is the interval between two of the
// game's flips (FlipWindow): the main loop's own interval is the limiter's at a cap (8.3 ms there, resting or not).
// A phase's late frames are counted - longer than kLate times their window's mean interval - not its 99th percentile:
// with about 1% of a frame's flips long anyway, a 4-s phase's 99th percentile jumps between the bulk and the long ones -
// on an RTX 3070 Ti Laptop GPU at a 60 cap two 4-s phases of one working run differed by up to 37% (6.4 ms), and 6% /
// 0.4 ms longer would have woken 44% of such rests, and 33% of real ones there whose frames came as evenly as working's
// (uncapped 23%). Uneven: the chance that as many of the two phases' late frames or more fall in the rest's share of
// their frames, each frame late or not alike, under kEvenChance - and the rest's late share kEvenShare over working's.
// Replayed on both machines' recorded flips that wakes none of the laptop's rests at its 60 cap (real ones, or phases
// of one working run), and every one of the RTX 4070's uneven ones at Central Yharnam at the first check; uncapped, 7%
// of the RTX 4070's phases of one working run at 2560x1600 read uneven (the laptop's none). BBHOST_GXVK_REST_EVEN=0:
// not judged (the frame rate alone); =L[,C[,S]]: kLate L, kEvenChance C, kEvenShare S.
constexpr int kTopFrames = 16;       // a window's longest frames kept (Window::top_ms): its late ones counted among them
constexpr double kLate = 1.3;
constexpr double kEvenChance = 0.05;
constexpr double kEvenShare = 0.005;

// Why the rest under way began (the lines and the counts say it). kWhyProbe: an experiment's rest (a probe's, or an
// ask's second); kWhyJudged: a rest an experiment decided.
enum Why : int { kWhyNone, kWhyCap, kWhyGpu, kWhyProbe, kWhyJudged, kWhyNear, kWhys };

// Frames over some windows: how many, how many came late (Window::late), and the longest kTopFrames of them (ms, longest
// first; 0 past `frames`).
struct Tops {
    int frames = 0;
    int late = 0;
    float ms[kTopFrames] = {};
    // A window's frames (its Window::top_ms, frame count and late ones) - the merge keeps the longest kTopFrames of both.
    void add(const float* top, int n, int late_n) {
        if (n <= 0) return;
        late += late_n;
        float merged[kTopFrames];
        int i = 0, j = 0;
        const int in = frames < kTopFrames ? frames : kTopFrames, jn = n < kTopFrames ? n : kTopFrames;
        for (int k = 0; k < kTopFrames; ++k) {
            if (i < in && (j >= jn || ms[i] >= top[j])) merged[k] = ms[i++];
            else if (j < jn) merged[k] = top[j++];
            else merged[k] = 0.0f;
        }
        for (int k = 0; k < kTopFrames; ++k) ms[k] = merged[k];
        frames += n;
    }
    // The 99th-percentile frame time (ms): the ceil(frames / 100)-th longest - -1 with no frames, or more than are kept.
    double p99() const {
        if (frames <= 0) return -1;
        const int k = (frames + 99) / 100;
        return k <= kTopFrames ? ms[k - 1] : -1;
    }
};

// The experiment under way, by its phase: a probe (from working: rest, then work again), an ask (from a rest an
// experiment decided: work, then rest again), or a GPU trial (rule 1: a GPU-bound rest with no cap holding the frame -
// rest, then work again unless the rest decided at once).
enum Phase : int { kNoPhase, kProbeRest, kProbeWork, kAskWork, kAskRest, kGpuRest, kGpuWork };

// What the last step did, for the lines.
enum Event : int {
    kEvNone,
    kEvCapRest,   // a rest at a cap began
    kEvGpuRest,   // a GPU-bound rest began
    kEvProbe,     // a probe began: the pool rests
    kEvProbeBack, // the probe's rest measured: the pool works again to compare
    kEvAsk,       // an ask began: the pool works (held: the game held back and the frame slower - a heavier place)
    kEvAskBack,   // the ask's work measured: the pool rests again to compare
    kEvRests,     // an experiment decided: the pool rests
    kEvWorks,     // an experiment decided: the pool works
    kEvCapWake,   // a rest at a cap (or GPU-bound) ended
    kEvLoadWake,  // a rest an experiment decided or the GPU began ended with a loading screen
    kEvQuiet,     // a decided rest's ask came due with the rest holding the game back under kQuiet: not made
    kEvNearTrial, // near the cap: a trial rest began
    kEvNearRests, // the trial: the cap holds the frame without the pool - a cap's rest goes on
    kEvNearWorks, // the trial: without the pool the frame does not keep its cap - the pool works again
    kEvGpuCost,   // a GPU-bound rest ended 8% slower than the frame that began it: the pool works, judged clearly (no cap)
    kEvGpuBack,   // a GPU trial's rest measured within 8% of the frame that began it: the pool works again to compare
    kEvGpuKept,   // a GPU trial decided: resting within 2% of working - the rest goes on as the GPU's
    kEvGpuWorks,  // a GPU trial decided: resting 2% or more slower than working - the pool works
    kEvGpuHeavier, // a rest a GPU trial kept: the frame 5% slower than it found it, the game held back 20% - the pool works
    kEvGpuAsk,     // a rest a GPU trial kept, the GPU under 90%: the next experiment's time - the pool works, a trial anew
    kEvCapUneven,  // a rest at a cap: its frames less even than working's at the cap before it (kLate) - the pool works
    kEvCapEven,    // ... its frames as even: the rest goes on (for the lines)
    kEvCapCarried, // a rest at a cap carried across a loading screen: the pool works at the next place, its evenness judged there
    kEvGpuNoRest,  // rule 1 without GPU-bound rests (the default): a rest with no cap holding the frame met a GPU-bound frame - the pool works
};

struct State {
    bool resting = false;
    Why why = kWhyNone;
    Phase phase = kNoPhase;
    Event event = kEvNone;
    bool held_ask = false;            // the ask under way began with the game held back (kHeavier)
    int quiet = 0;                    // windows in a row with the cap holding the frame (working)
    int near = 0;                     // ... and with the frame at its cap or nearly (the limiter waiting kWakeSlack or more)
    int gpu_bound = 0;                // windows in a row GPU-bound
    int settle = kSkip;               // the state's own windows (outside an experiment) start after this many more
    double own[kPhase] = {};          // ... and its last kPhase windows' frame rates: an experiment's first phase
    int own_n = 0;
    int skip = 0;                     // an experiment's phase: the switch's windows still to come
    double cur[kPhase] = {};          // ... and its counted windows' frame rates
    double cur_held[kPhase] = {};     // ... and held-back shares
    int cur_n = 0;
    int plain = 0;                    // ... and the windows in a row so far under `before` that no more are needed (kPlain)
    bool clear = false;               // the last experiment's answer was that the pool works, clearly: the next place's first comes later
    double before = 0, middle = 0, after = 0;  // the experiment's phases' frame rates (the medians; 0: not measured)
    double rest_held = -1;            // the game held back while it rested in the experiment (the median; -1: not measured)
    double rest_ref = 0;              // a rest an experiment decided: the frame rate it found resting
    double held[kHeldWindows] = {};   // resting: the last windows' held-back shares ...
    double rest_fps[kHeldWindows] = {};  // ... frame rates
    double rest_gpu[kHeldWindows] = {};  // ... and the GPU's busy shares
    int held_n = 0;
    double cap_cp[kCapWindows] = {}, cap_slack[kCapWindows] = {};  // resting at a cap: the last windows' busy shares, waits
    double cap_fps[kCapWindows] = {};                              // ... and frame rates
    int cap_n = 0;
    double gpu_last[kCapWindows] = {};  // the GPU's busy shares of the last windows of the place, whatever the state
    int gpu_last_n = 0;
    double trial_cp[kTrialWindows] = {}, trial_slack[kTrialWindows] = {};  // a trial near the cap: its counted windows'
    int trial_n = 0;
    std::uint64_t rest_at = 0;        // when the rest under way began
    std::uint64_t allowed_at = 0;     // no rest at a cap begins before (the backoff)
    std::uint64_t backoff_ns = kBackoffFirstNs;
    bool travelled = false;           // a loading screen since the rest under way began: the backoff starts over at its end
    std::uint64_t next_at = 0;        // the next experiment (0: not set yet - the interval from the next window of the place)
    std::uint64_t interval_ns = kProbeFirstNs;
    // Whether the frame rate's experiments decide (the pool's duty). Without them (the run commit's, list_resolve.h)
    // only a cap holding the frame or a GPU-bound frame rests it, and it works anywhere else, as it did before a duty.
    bool experiments = true;
    // A GPU-bound rest judged by the frame (no cap holding it): the GPU-bound windows' frame rates working, the last
    // kQuietWindows (rule 1: kGpuRef, past the place's or a switch's first windows); the frame rate working the rest
    // under way began from (0: none to judge it by - one begun at a cap, or a rest that became the GPU's; rule 1: a rest
    // its trial kept, the work on either side of it); and no GPU-bound rest begins before gpu_allowed_at where no cap
    // holds the frame (one that cost the frame puts it at the next experiment's time). For the lines: the last costly
    // rest's frame rates.
    double gpu_work[kGpuRef > kQuietWindows ? kGpuRef : kQuietWindows] = {};
    int gpu_work_n = 0;
    double gpu_ref = 0;
    std::uint64_t gpu_allowed_at = 0;
    double gpu_cost_rest = 0, gpu_cost_work = 0;
    // The rule (BBHOST_GXVK_REST_RULE): 0 v0.2.38's - a GPU-bound rest with no cap holding the frame judged only once the
    // GPU has room; 1 the GPU trial (the default). Set before the first window.
    int rule = 1;
    int gpu_settle = kSkip;  // rule 1: working windows still to come before GPU-bound ones count toward a trial (after a switch;
                             // after a loading screen kGpuFirstNs keeps the place's first seconds out)
    double gpu_found = 0;    // rule 1: a rest its trial kept - the frame rate the trial found resting (0: none)
    // Frame-time evenness (kLate): an experiment's counted windows' frames (the phase under way), its resting phase's
    // and its working phase's; the last verdict's late frames, frames and 99th percentiles (ms, -1: not measured), the
    // chance it found and whether it found the rest uneven (for the lines). At a cap: the last kPhase working windows'
    // frames at it (a rest's reference), and a rest's own past the switch's windows - judged after kPhase of them and
    // again after 2 kPhase. even < 0: evenness not judged (else kEvenChance; even_share kEvenShare).
    Tops cur_tops, rest_tops, work_tops;
    double rest_p99 = -1, work_p99 = -1;
    int rest_late = 0, rest_frames = 0, work_late = 0, work_frames = 0;
    double chance = 1;
    bool uneven = false;
    float cap_work_top[kPhase][kTopFrames] = {};
    int cap_work_frames[kPhase] = {}, cap_work_late[kPhase] = {};
    int cap_work_n = 0;
    Tops cap_ref, cap_rest_tops;
    int cap_even_skip = 0, cap_even_n = 0;
    bool cap_even_on = false;  // a rest at a cap whose evenness is still to be judged
    bool cap_carried = false;  // a rest at a cap went on across a loading screen: judged anew at the next place
    double even = kEvenChance, even_share = kEvenShare;
    // Rule 1: GPU-bound rests with no cap holding the frame - the GPU trial, a probe begun while GPU-bound, an
    // experiment's rest the GPU took over. Off by default (BBHOST_GXVK_REST_GPU=1: on): where the GPU is the limit the
    // pool works, its frames the most even - on an RTX 3070 Ti Laptop GPU uncapped at 1080p the trials kept rests that held
    // the frame rate with the 99th percentile 0.8-2.4 ms longer than the pool working (11.6 / 10.7 / 11.5 ms at Old
    // Yharnam, Central Yharnam, the Nightmare of Mensis), and their 4-s phases could not tell (the work after a rest as
    // uneven as the rest). At a cap the cap's rule as ever.
    bool gpu_rests = false;
};

// A window: the limiter's wait, the command processor's busy time, the main
// loop's wait for the command processor's backlog and the GPU's busy time as
// shares of it (gpu < 0: not known), its frames a second (0: not known), the cap
// the limiter held the frame to (0: none - a loading screen, or no limiter), and
// whether a loading screen was up.
struct Window {
    double slack = 0, cp = 0, held = 0, gpu = -1, fps = 0;
    float cap_fps = 0;
    bool loading = false;
    // The steady pace held the frame (engine/steady_pace.h: a cap the frames did not reach, replaced by a pace a little
    // under what they manage) - `cap_fps` is then the pace's own rate. Rule 1: no cap holds such a frame (below).
    bool paced = false;
    // Its frames - the intervals between the game's flips in it (FlipWindow) - the longest kTopFrames of them (ms,
    // longest first; 0 past `frames`) and how many of those came late (longer than kLate times the window's mean
    // interval): the phases' evenness (Tops). frames 0: not measured - the frame rate alone decides.
    int frames = 0;
    int late = 0;
    float top_ms[kTopFrames] = {};
};

// The game's flips over a window (gxvk_lists_pool.cpp flip_seen, from every flip the game submits - hle/gnm.cpp, the
// intervals the frame statistics' and a harness's percentiles are taken of): the intervals since the last flip, their
// count, sum and the longest kTopFrames, taken into the window as it closes (the late ones among those counted - longer
// than `late` times the window's mean interval; the last flip kept: the next window's first interval runs from it). A
// window no flip came in has frames 0: its evenness not known.
struct FlipWindow {
    std::uint64_t last_ns = 0;
    int frames = 0;
    double sum_ms = 0;
    float top_ms[kTopFrames] = {};
    void flip(std::uint64_t now_ns) {
        if (last_ns && now_ns > last_ns) {
            const float ms = static_cast<float>(static_cast<double>(now_ns - last_ns) / 1e6);
            sum_ms += ms;
            if (frames < kTopFrames || ms > top_ms[kTopFrames - 1]) {
                int k = frames < kTopFrames ? frames : kTopFrames - 1;
                for (; k > 0 && top_ms[k - 1] < ms; --k) top_ms[k] = top_ms[k - 1];
                top_ms[k] = ms;
            }
            ++frames;
        }
        last_ns = now_ns;
    }
    void take(Window& w, double late = kLate) {
        const double limit = frames > 0 ? late * sum_ms / frames : 0;
        w.frames = frames;
        w.late = 0;
        for (int k = 0; k < kTopFrames; ++k) {
            w.top_ms[k] = top_ms[k];
            if (top_ms[k] > limit) ++w.late;  // (0 past its frames: none)
            top_ms[k] = 0.0f;
        }
        frames = 0;
        sum_ms = 0;
    }
};

enum Step { kStay, kRest, kWake };

// Why the GPU busy meter runs (host/gpu_busy.cpp busy_init_locked), from what asks for it: BBHOST_GPU_BUSY (`env`: -1
// unset, 0 off whatever else asks, 1 on), tooling, a duty that decides by the GPU's load (`duty`: the pool's, or the run
// commit's, deciding by this rule - not off, not resting always, not cycling: host/gxvk_lists.h duty_reads_gpu_load), and
// the performance overlay or the GPU busy graph on at the start. kMeterOff and kMeterEnvOff: not running.
enum MeterWhy : int { kMeterOff, kMeterEnvOff, kMeterEnv, kMeterTooling, kMeterDuty, kMeterOverlay };
constexpr MeterWhy meter_why(int env, bool tooling, bool duty, bool overlay_or_graph) {
    return env == 0           ? kMeterEnvOff
           : env == 1         ? kMeterEnv
           : tooling          ? kMeterTooling
           : duty             ? kMeterDuty
           : overlay_or_graph ? kMeterOverlay
                              : kMeterOff;
}
constexpr bool meter_runs(MeterWhy why) { return why != kMeterOff && why != kMeterEnvOff; }

namespace detail {
constexpr int kMostValues = kHeldWindows > kPhase ? kHeldWindows : kPhase;
// The median of n values (n at most kMostValues): one window's hitch moves it no more than the windows around it.
inline double median(const double* v, int n) {
    double a[kMostValues];
    for (int k = 0; k < n; ++k) a[k] = v[k];
    for (int i = 1; i < n; ++i)  // (an insertion sort: six values)
        for (int j = i; j > 0 && a[j - 1] > a[j]; --j) {
            const double t = a[j];
            a[j] = a[j - 1];
            a[j - 1] = t;
        }
    if (!n) return 0;
    return n % 2 ? a[n / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
}
// The mean of n values (0: none) - a busy share over windows of one length.
inline double mean(const double* v, int n) {
    double sum = 0;
    for (int k = 0; k < n; ++k) sum += v[k];
    return n ? sum / n : 0;
}
// The last `most` values, oldest first.
inline void keep(double* ring, int& n, int most, double v) {
    if (n == most) {
        for (int k = 1; k < most; ++k) ring[k - 1] = ring[k];
        ring[most - 1] = v;
    } else {
        ring[n++] = v;
    }
}
// After a switch: the state's own windows start again past the switch's (rule 1: a GPU trial's reference too).
inline void own_again(State& s) {
    s.own_n = 0;
    s.settle = kSkip;
    s.held_n = 0;
    s.quiet = 0;
    s.near = 0;
    s.cap_n = 0;
    if (s.rule) {
        s.gpu_settle = kSkip;
        s.gpu_work_n = 0;
    }
}
// A frame well under its cap - under kFar of it: no cap holds it, however the limiter waits (with uneven frames the
// fast ones still meet the limiter). A frame rate not known (0), or no cap, is not.
inline bool far_from_cap(double fps, double cap_fps) { return cap_fps > 0 && fps > 0 && fps < kFar * cap_fps; }
// At a cap: whether the command processor's busy share wakes a rest, over windows' medians - kWakeCp or more with
// the frame meeting its cap narrowly (the limiter waiting under kRestSlack), or kSaturated or more however it waits.
inline bool cap_wakes(double cp, double slack) { return (cp >= kWakeCp && slack < kRestSlack) || cp >= kSaturated; }
// Whether a rest at the cap holds over windows' medians: the frame at its cap (the limiter waiting kWakeSlack or more)
// and the command processor's share not waking it.
inline bool cap_holds(double cp, double slack) { return slack >= kWakeSlack && !cap_wakes(cp, slack); }
inline void phase(State& s, Phase p) {
    s.phase = p;
    s.skip = kSkip;
    s.cur_n = 0;
    s.plain = 0;
    s.cur_tops = Tops{};
}
inline void no_experiment(State& s) {
    s.phase = kNoPhase;
    s.skip = 0;
    s.cur_n = 0;
    s.held_ask = false;
}
inline Step rest(State& s, Why why, std::uint64_t now) {
    s.resting = true;
    s.why = why;
    s.rest_at = now;
    s.travelled = false;
    s.cap_carried = false;
    s.gpu_ref = 0;
    s.gpu_found = 0;
    own_again(s);
    return kRest;
}
inline Step work(State& s) {
    s.resting = false;
    s.why = kWhyNone;
    own_again(s);
    return kWake;
}
// An experiment decided: the next one twice as far as the last - four times after a clear answer (decided at once:
// at Old Yharnam, where a probe's rest costs the frame 15-20%, the next probe 20 s after one fell inside the harness's
// 20-s window).
inline void judged(State& s, std::uint64_t now, bool clear = false) {
    s.clear = clear;
    for (int k = clear ? 2 : 1; k > 0; --k) s.interval_ns = s.interval_ns * 2 < kProbeMostNs ? s.interval_ns * 2 : kProbeMostNs;
    s.next_at = now + s.interval_ns;
    no_experiment(s);
}
// A rest at a cap ended (the cap no longer holds the frame, or the command processor is about to): the backoff - a
// short one makes the next wait longer, but not across a loading screen (the frame missing its cap in the next place's
// first seconds is no flapping) - and the place's experiments from the next window.
// A frame that fell well under its cap with the command processor under kWakeCp busy over the cap windows (`hitch`) is
// the place's own hitch, no flapping of the cap's rule: the next rest at the cap may come kBackoffFirstNs on, and the
// backoff starts over - at Cathedral Ward at a 120 cap an arrival's second of 50-100 fps (the command processor 63-64%
// busy over the cap windows) woke the rest, and a backoff the tour's earlier wakes had doubled to 40 s kept the pool
// working through the 20-s window that followed at the cap (the process 26 points over v0.2.33's, which rested there).
// With the command processor busier the rest itself holds the frame down, and the backoff doubles as after any short
// rest: at Cainhurst's roof each rest at the cap brought the dip back within 2 s, and a backoff starting over at each
// such wake rested and dipped again every 6.5 s.
inline Step cap_wake(State& s, std::uint64_t now, bool hitch = false) {
    if (s.why == kWhyCap) {
        const std::uint64_t rested = now - s.rest_at;
        s.backoff_ns = rested < kShortRestNs && !s.travelled && !hitch ? (s.backoff_ns * 2 < kBackoffMostNs ? s.backoff_ns * 2 : kBackoffMostNs)
                                                                       : kBackoffFirstNs;
        s.allowed_at = now + s.backoff_ns;
    }
    s.next_at = now + s.interval_ns;
    s.event = kEvCapWake;
    no_experiment(s);
    return work(s);
}
// Resting with no cap holding the frame: the last windows' held-back shares, frame rates and GPU.
inline void keep_rest(State& s, const Window& w) {
    if (s.held_n == kHeldWindows) {
        for (int k = 1; k < kHeldWindows; ++k) {
            s.held[k - 1] = s.held[k];
            s.rest_fps[k - 1] = s.rest_fps[k];
            s.rest_gpu[k - 1] = s.rest_gpu[k];
        }
        s.held_n = kHeldWindows - 1;
    }
    s.held[s.held_n] = w.held;
    s.rest_fps[s.held_n] = w.fps;
    s.rest_gpu[s.held_n++] = w.gpu;
}
// The state's own window (outside an experiment): its frame rate kept past the switch's windows.
inline void own_window(State& s, const Window& w) {
    if (s.settle) {
        --s.settle;
        return;
    }
    if (w.fps > 0) keep(s.own, s.own_n, kPhase, w.fps);
}
// A phase's window: true once its kPhase windows are counted.
inline bool count(State& s, const Window& w) {
    if (s.skip) {
        --s.skip;
        return false;
    }
    if (s.cur_n < kPhase) {
        s.cur_held[s.cur_n] = w.held;
        s.cur[s.cur_n++] = w.fps;
        s.cur_tops.add(w.top_ms, w.frames, w.late);
    }
    return s.cur_n == kPhase;
}
// A resting phase's window, counted or not: whether the rest costs so much that the phase is over (kPlain), or clearly enough
// by its first counted windows (kClear). `s.middle` is then the frame rate it ran.
inline bool rest_costs(State& s, const Window& w) {
    s.plain = w.fps > 0 && w.fps <= s.before * (1.0 - kPlain) ? s.plain + 1 : 0;
    const double counted = median(s.cur, s.cur_n);
    if (s.plain < 2 && !(s.cur_n == kEarly && counted <= s.before * (1.0 - kClear))) return false;
    s.middle = s.cur_n ? counted : w.fps;
    return true;
}
// The chance that `k` or more of `all` late frames fall in a phase holding `share` of two phases' frames, each frame
// late or not alike (the binomial tail).
inline double late_chance(int all, int k, double share) {
    if (k <= 0) return 1.0;
    if (k > all || share <= 0) return 0.0;
    if (share >= 1) return 1.0;
    double term = 1.0, below = 0.0;  // term: the chance of exactly j of them in it, from j = 0
    for (int j = 0; j < all; ++j) term *= 1.0 - share;
    for (int j = 0; j < k; ++j) {
        below += term;
        term *= static_cast<double>(all - j) / (j + 1) * share / (1.0 - share);
    }
    return below >= 1.0 ? 0.0 : 1.0 - below;
}
// Whether a rest's frames come as evenly as working's: uneven with more of its frames late than working's share of
// them brings by chance - the chance of as many or more in the rest's share of the two phases' frames under s.even
// (kEvenChance) - and its own late share s.even_share (kEvenShare) over working's. Not known on either side (no frames
// measured), or rule 0 (v0.2.38's, by the frame rate alone): even. The verdict's counts are kept for the lines.
inline bool even(State& s, const Tops& rest, const Tops& work) {
    s.rest_p99 = rest.p99();
    s.work_p99 = work.p99();
    s.rest_late = rest.late;
    s.rest_frames = rest.frames;
    s.work_late = work.late;
    s.work_frames = work.frames;
    s.chance = 1;
    s.uneven = false;
    if (s.rule && s.even >= 0 && rest.frames > 0 && work.frames > 0 &&
        static_cast<double>(rest.late) / rest.frames > static_cast<double>(work.late) / work.frames + s.even_share) {
        s.chance = late_chance(rest.late + work.late, rest.late, static_cast<double>(rest.frames) / (rest.frames + work.frames));
        s.uneven = s.chance < s.even;
    }
    return !s.uneven;
}
// Working at a cap: the window's frames among the last kPhase such windows' (a rest at the cap's reference).
inline void keep_cap_work(State& s, const Window& w) {
    if (w.frames <= 0) return;
    if (s.cap_work_n == kPhase) {
        for (int k = 1; k < kPhase; ++k) {
            for (int j = 0; j < kTopFrames; ++j) s.cap_work_top[k - 1][j] = s.cap_work_top[k][j];
            s.cap_work_frames[k - 1] = s.cap_work_frames[k];
            s.cap_work_late[k - 1] = s.cap_work_late[k];
        }
        s.cap_work_n = kPhase - 1;
    }
    for (int j = 0; j < kTopFrames; ++j) s.cap_work_top[s.cap_work_n][j] = w.top_ms[j];
    s.cap_work_late[s.cap_work_n] = w.late;
    s.cap_work_frames[s.cap_work_n++] = w.frames;
}
// Whether a rest at a cap may begin: with evenness judged (rule 1, its frames measured) only once kPhase working windows
// at the cap are its reference - 2 s more working at a cap's start (half of them, replayed on the RTX 4070's flips at
// Central Yharnam, caught 38% of its uneven rests at the first check, against all).
inline bool cap_ref_ready(const State& s, const Window& w) {
    return !(s.rule && s.even >= 0 && w.frames > 0) || s.cap_work_n >= kPhase;
}
// A rest at a cap began: its reference is the kPhase working windows at the cap before it (fewer: its evenness is not
// judged); its own windows are counted past the switch's.
inline void cap_even_start(State& s) {
    s.cap_ref = Tops{};
    for (int k = 0; k < s.cap_work_n; ++k) s.cap_ref.add(s.cap_work_top[k], s.cap_work_frames[k], s.cap_work_late[k]);
    s.cap_rest_tops = Tops{};
    s.cap_even_skip = kSkip;
    s.cap_even_n = 0;
    s.cap_even_on = s.rule && s.even >= 0 && s.cap_work_n >= kPhase;
    s.cap_work_n = 0;
}
// Whether resting at `rest` fps against working at `work` costs nothing (an unknown frame rate: not shown to) - or
// resting held the game back under kQuiet (`held`, -1: not known) and the frame is less than kClear slower: the pool
// cannot shorten a frame the command processor's backlog does not hold.
inline bool rest_free(double rest, double work, double held = -1) {
    if (rest <= 0 || work <= 0) return false;
    if (rest >= work * (1.0 - kCost)) return true;
    return held >= 0 && held < kQuiet && rest > work * (1.0 - kClear);
}
// A GPU-bound rest that cost the frame (`rested` fps against `working`): an experiment's clear answer - the pool works,
// the next experiment four times as far, and no GPU-bound rest before it where no cap holds the frame.
inline Step gpu_cost(State& s, std::uint64_t now, double rested, double working) {
    judged(s, now, true);
    s.gpu_allowed_at = s.next_at;
    s.gpu_cost_rest = rested;
    s.gpu_cost_work = working;
    s.event = kEvGpuCost;
    return work(s);
}
}  // namespace detail

// One window's verdict at `now` (ns): the state moved on, and whether a rest began or ended (s.event says why).
inline Step step(State& s, const Window& in, std::uint64_t now) {
    using namespace detail;
    s.event = kEvNone;
    // Rule 1: a frame the steady pace holds is held by no cap (the comment's steady-pace paragraph): uncapped, the
    // place's experiments and trials judge it.
    Window w = in;
    if (s.rule && w.paced) w.cap_fps = 0;  // (a wait counts for nothing without a cap)
    if (w.loading) {
        // Not the place's: nothing counts, an experiment under way is dropped, and the next place is one no experiment
        // has judged - a rest an experiment decided (or began) or the GPU began ends here; one at a cap goes on.
        s.quiet = s.gpu_bound = 0;
        s.near = 0;
        s.held_n = 0;
        s.cap_n = 0;
        s.gpu_last_n = 0;
        s.own_n = 0;
        s.settle = kSkip;
        s.rest_ref = 0;
        s.interval_ns = s.clear ? 4 * kProbeFirstNs : kProbeFirstNs;
        s.next_at = 0;
        s.gpu_allowed_at = s.rule ? now + kGpuFirstNs : 0;  // (rule 1: no trial in the next place's first seconds)
        s.gpu_work_n = 0;
        s.gpu_found = 0;
        s.cap_work_n = 0;  // (the next place's windows at a cap are its own reference; a rest at a cap going on is not judged there)
        s.cap_even_on = false;
        no_experiment(s);
        if (!s.resting) return kStay;
        s.travelled = true;
        if (s.why == kWhyNear) s.why = kWhyCap;  // (a trial under way: its windows were not the place's - it goes on as a cap's)
        if (s.why == kWhyCap) {
            s.cap_carried = s.rule && s.even >= 0;
            return kStay;
        }
        s.event = kEvLoadWake;
        return work(s);
    }
    // The limiter waits (the frame at its cap, or nearly - or uneven frames under it, the fast ones meeting it); the cap
    // holds the frame only with the frame at kFar of it or more: a window well under its cap counts toward no rest at it.
    const bool far = far_from_cap(w.fps, w.cap_fps);
    const bool limited = w.cap_fps > 0 && w.slack >= kWakeSlack;
    const bool capped = w.cap_fps > 0 && w.slack >= kRestSlack && !far;  // the cap holds the frame
    const bool at_cap = limited && !far;                                 // ... or nearly
    s.gpu_bound = w.gpu >= kGpuBound ? s.gpu_bound + 1 : 0;
    keep(s.gpu_last, s.gpu_last_n, kCapWindows, w.gpu);
    const bool gpu_bound = s.gpu_bound >= kQuietWindows;
    if (!s.resting) {
        s.quiet = capped ? s.quiet + 1 : 0;
        s.near = at_cap ? s.near + 1 : 0;
        if (at_cap) keep_cap_work(s, w);  // (a rest at the cap's reference: working at it, the windows just before)
        else s.cap_work_n = 0;
        if (!s.rule) {
            if (s.gpu_bound) keep(s.gpu_work, s.gpu_work_n, kQuietWindows, w.fps);
            else s.gpu_work_n = 0;
        } else if (s.gpu_settle) {
            --s.gpu_settle;  // (a run's or a switch's first windows: the switch's settling; a loading screen's next 10 s wait anyway)
            s.gpu_work_n = 0;
        } else if (w.gpu >= kGpuBound) {
            keep(s.gpu_work, s.gpu_work_n, kGpuRef, w.fps);
        } else {
            s.gpu_work_n = 0;
        }
        if (s.quiet >= kQuietWindows && cap_ref_ready(s, w) && now >= s.allowed_at) {
            no_experiment(s);
            s.event = kEvCapRest;
            const Step r = rest(s, kWhyCap, now);
            cap_even_start(s);
            return r;
        }
        if (s.phase == kGpuWork && !at_cap) {
            // A GPU trial's last phase: the pool's frame rate after the rest. The rest is the GPU's where it ran within
            // kGpuSame of the work on either side of it (a b a, as a probe's) - it goes on as a GPU-bound rest; else the
            // pool shortens the frame: it works, and no GPU-bound rest comes before the next experiment.
            if (!count(s, w)) return kStay;
            s.after = median(s.cur, s.cur_n);
            const double work_fps = (s.before + s.after) / 2;
            const double rested = s.middle;
            // ... and only where its frames came as evenly as the work's after it (kLate).
            const bool frames_even = even(s, s.rest_tops, s.cur_tops);
            judged(s, now);
            if (rested >= work_fps * (1.0 - kGpuSame) && frames_even) {
                s.event = kEvGpuKept;
                const Step r = rest(s, kWhyGpu, now);
                s.gpu_ref = work_fps;
                s.gpu_found = rested;
                return r;
            }
            s.gpu_allowed_at = s.next_at;
            s.gpu_cost_rest = rested;
            s.gpu_cost_work = work_fps;
            s.event = kEvGpuWorks;
            return kStay;
        }
        // GPU-bound: a rest - where no cap holds the frame, not before the time a costly one set (the place's experiments
        // run meanwhile); at a cap as ever. Rule 1 with no cap holding it: a trial, from kGpuRef GPU-bound windows past the
        // place's first, their median its reference.
        if (!s.rule && gpu_bound && (limited || now >= s.gpu_allowed_at)) {
            no_experiment(s);
            s.event = kEvGpuRest;
            const Step r = rest(s, kWhyGpu, now);
            if (!limited) s.gpu_ref = median(s.gpu_work, s.gpu_work_n);
            else cap_even_start(s);
            return r;
        }
        if (s.rule && gpu_bound && limited && cap_ref_ready(s, w) && now >= s.allowed_at) {  // (an uneven rest at the cap's backoff too)
            no_experiment(s);
            s.event = kEvGpuRest;
            const Step r = rest(s, kWhyGpu, now);
            cap_even_start(s);
            return r;
        }
        if (s.rule && s.gpu_rests && !limited && s.gpu_work_n >= kGpuRef && now >= s.gpu_allowed_at) {
            const double before = median(s.gpu_work, s.gpu_work_n);
            no_experiment(s);
            s.event = kEvGpuRest;
            const Step r = rest(s, kWhyGpu, now);
            s.gpu_ref = before;
            phase(s, kGpuRest);
            s.before = before;
            s.middle = s.after = 0;
            return r;
        }
        if (at_cap) {  // the cap's rule decides there: no experiment, and its windows are not the place's uncapped ones
            no_experiment(s);
            s.next_at = 0;
            s.own_n = 0;
            s.settle = kSkip;
            // Near the cap: a trial whether the cap holds the frame without the pool.
            if (s.near >= kQuietWindows && cap_ref_ready(s, w) && now >= s.allowed_at) {
                s.event = kEvNearTrial;
                const Step r = rest(s, kWhyNear, now);
                s.skip = kSkip;
                s.trial_n = 0;
                cap_even_start(s);
                return r;
            }
            return kStay;
        }
        if (s.phase == kProbeWork) {  // a probe's last phase: the pool's frame rate after its rest
            if (!count(s, w)) return kStay;
            s.after = median(s.cur, s.cur_n);
            const double work_fps = s.before > 0 ? (s.before + s.after) / 2 : s.after;
            if (rest_free(s.middle, work_fps, s.rest_held) && even(s, s.rest_tops, s.cur_tops)) {
                s.rest_ref = s.middle;
                judged(s, now);
                s.event = kEvRests;
                return rest(s, kWhyJudged, now);
            }
            judged(s, now);
            s.event = kEvWorks;
            return kStay;
        }
        if (s.phase == kAskWork) {  // an ask's middle phase: the pool's frame rate
            if (!count(s, w)) {
                if (s.cur_n == kEarly && s.before > 0 && median(s.cur, s.cur_n) >= s.before * (1.0 + kClear)) {
                    s.middle = median(s.cur, s.cur_n);
                    s.after = 0;
                    judged(s, now, true);
                    if (s.rule) s.gpu_allowed_at = s.next_at;  // (rule 1: nor a GPU trial to ask it again before then)
                    s.event = kEvWorks;  // the pool shortens the frame clearly: it works on
                }
                return kStay;
            }
            s.middle = median(s.cur, s.cur_n);
            s.work_tops = s.cur_tops;
            phase(s, kAskRest);
            s.event = kEvAskBack;
            return rest(s, kWhyProbe, now);
        }
        if (!s.experiments) return kStay;
        own_window(s, w);
        if (!s.next_at) s.next_at = now + s.interval_ns;
        if (now < s.next_at || s.own_n < kPhase) return kStay;
        if (s.rule && !s.gpu_rests && gpu_bound) return kStay;  // (no probe while the frame is the GPU's: the pool works there)
        // A probe: the pool's last windows, then a rest.
        s.before = median(s.own, s.own_n);
        s.middle = s.after = 0;
        s.rest_held = -1;
        phase(s, kProbeRest);
        s.event = kEvProbe;
        return rest(s, kWhyProbe, now);
    }
    // A rest at a cap (or near it, or GPU-bound at it): past the switch's windows, its frames over kPhase windows against
    // the working windows at the cap before it, and again over 2 kPhase - less even (kLate), the pool works, the cap's
    // backoff doubled as after any short rest there (at Central Yharnam at a 120 cap on an RTX 4070 resting ran 119.9 fps
    // as working did, 1.4-1.5% of its frames late against 0.0-0.1%). A window off the cap is not counted.
    // A rest at a cap the last place began, carried across the loading screen (the title's menus at the cap, then the
    // world at it): judged there against that place's frames if at all - the title's few seconds at the cap ended
    // before its check in each of an RTX 4070's runs at a 120 cap, and in one the rest went on through the whole visit
    // to Central Yharnam at a 99th percentile of 11.5 ms, against 9.2 working (in the others the command processor,
    // 89-94% busy, woke it by chance). So at the next place's first window with flips the pool works (the cap's backoff
    // from its start), and the next rest at the cap there is judged against this place's own working windows.
    if (s.cap_carried && w.frames > 0) {
        s.cap_carried = false;
        if (s.why == kWhyCap) {
            const Step r = cap_wake(s, now);
            s.event = kEvCapCarried;
            return r;
        }
    }
    if (s.cap_even_on && limited) {
        if (s.cap_even_skip) {
            --s.cap_even_skip;
        } else {
            s.cap_rest_tops.add(w.top_ms, w.frames, w.late);
            if (++s.cap_even_n == kPhase || s.cap_even_n == 2 * kPhase) {
                if (!even(s, s.cap_rest_tops, s.cap_ref)) {
                    s.cap_even_on = false;
                    s.why = kWhyCap;  // (a trial near the cap's, or a GPU-bound rest's: the cap's backoff all the same)
                    const Step r = cap_wake(s, now);
                    s.event = kEvCapUneven;
                    return r;
                }
                if (s.cap_even_n == 2 * kPhase) {
                    s.cap_even_on = false;
                    s.event = kEvCapEven;
                }
            }
        }
    }
    if (s.why == kWhyNear) {
        // A trial near the cap: past the switch's windows, the counted ones would keep a rest at the cap (their medians)
        // - the cap holds the frame without the pool: the rest goes on as a cap's. Else the pool's work was what met the
        // cap: it works again, and the next trial (or rest at the cap) waits the backoff, doubled as after any short rest
        // at a cap.
        if (s.skip) {
            --s.skip;
            return kStay;
        }
        s.trial_cp[s.trial_n] = w.cp;
        s.trial_slack[s.trial_n++] = w.cap_fps > 0 ? w.slack : 0.0;
        // Two counted windows that agree fix the medians of three: both off the cap, both busy at a narrow
        // cap, or both with room - the third would not change the verdict. Half a second less per trial.
        int decided = 0;  // 1 holds, -1 fails
        if (s.trial_n == 2) {
            const double c0 = s.trial_cp[0], c1 = s.trial_cp[1], w0 = s.trial_slack[0], w1 = s.trial_slack[1];
            if (w0 < kWakeSlack && w1 < kWakeSlack) decided = -1;
            else if (cap_wakes(c0, w0) && cap_wakes(c1, w1)) decided = -1;
            else if (w0 >= kRestSlack && w1 >= kRestSlack && c0 < kSaturated && c1 < kSaturated) decided = 1;
        }
        if (!decided && s.trial_n < kTrialWindows) return kStay;
        s.why = kWhyCap;
        if (decided > 0 || (!decided && cap_holds(median(s.trial_cp, s.trial_n), median(s.trial_slack, s.trial_n)))) {
            s.event = kEvNearRests;
            return kStay;
        }
        const Step r = cap_wake(s, now);
        s.event = kEvNearWorks;
        return r;
    }
    if (s.phase == kGpuRest) {
        // A GPU trial's rest: past the switch's windows, its frame against the GPU-bound frame that began it, whatever
        // the GPU's share now (resting at Old Yharnam at 2560x1600 it stays 83-88%). kClear slower after kEarly counted
        // windows, or after kPhase, decides at once that the pool's work is what kept the frame the GPU's; else the pool
        // works again to compare (a b a). A cap holding the frame now (the limiter waiting kWakeSlack or more): the cap's
        // rule from here, as for any rest the GPU began at a cap.
        if (limited) {
            no_experiment(s);
            s.gpu_ref = 0;
        } else {
            if (!count(s, w)) return rest_costs(s, w) ? gpu_cost(s, now, s.middle, s.before) : kStay;
            s.middle = median(s.cur, s.cur_n);
            s.after = 0;
            if (s.middle <= s.before * (1.0 - kClear)) return gpu_cost(s, now, s.middle, s.before);
            s.rest_tops = s.cur_tops;
            phase(s, kGpuWork);
            s.event = kEvGpuBack;
            return work(s);
        }
    }
    if (gpu_bound) {
        if (s.rule && !s.gpu_rests && !limited) {
            // Rule 1 without GPU-bound rests: the frame is the GPU's and no cap holds it (the limiter waits under
            // kWakeSlack) - the pool works, whatever began the rest. A rest at a cap ends here too, with the cap's backoff:
            // the cap's own wake for a frame far under it (below) is not reached while the frame is GPU-bound, and a rest
            // the title's menus began at an uncapped game's 960 cap went on through GPU-bound places for good (on an RTX
            // 3070 Ti Laptop GPU in 3 runs of 11, the frame rate the pool working's but its 1% low 75-77 fps against
            // 86-87 at Old Yharnam). With the limiter still waiting the cap's rule keeps it (its GPU guard below).
            if (s.why == kWhyCap || s.why == kWhyNear) {
                s.why = kWhyCap;
                const Step r = cap_wake(s, now);
                s.event = kEvGpuNoRest;
                return r;
            }
            no_experiment(s);
            s.next_at = now + s.interval_ns;
            s.event = kEvGpuNoRest;
            return work(s);
        }
        if (s.phase != kNoPhase || s.why == kWhyJudged || s.why == kWhyProbe) {  // the frame is the GPU's now, whatever an experiment says
            no_experiment(s);
            s.why = kWhyGpu;
        }
        return kStay;
    }
    if (at_cap || (limited && s.why == kWhyCap)) {
        // At the cap: the command processor, drawing everything, near a core's whole time is about to hold the frame.
        // (Uncapped its busy share says nothing: it keeps up with a fast main loop at 90% without holding it back.) Not
        // in a rest the GPU began while the GPU is still busy 80%: on a Steam Deck at 60 at Old Yharnam the command
        // processor, busy 90-95% there, woke it five times in 20 s, the GPU between 88 and 97%. A rest an experiment
        // began or decided that meets the cap is the cap's from here on. A rest at a cap counts the windows the limiter
        // waits in well under the cap too: their frame rates end it.
        if (s.phase != kNoPhase || s.why == kWhyJudged || s.why == kWhyProbe) {
            no_experiment(s);
            s.why = kWhyCap;
        }
        s.held_n = 0;
        if (s.cap_n == kCapWindows) {
            for (int k = 1; k < kCapWindows; ++k) {
                s.cap_cp[k - 1] = s.cap_cp[k];
                s.cap_slack[k - 1] = s.cap_slack[k];
                s.cap_fps[k - 1] = s.cap_fps[k];
            }
            s.cap_n = kCapWindows - 1;
        }
        s.cap_cp[s.cap_n] = w.cp;
        s.cap_slack[s.cap_n] = w.slack;
        s.cap_fps[s.cap_n++] = w.fps;
        if (s.why == kWhyGpu && w.gpu >= kGpuFree) return kStay;
        if (s.cap_n < kCapWindows) return kStay;
        // The frame well under its cap over the cap windows (the median of their frame rates under kFar of it): no cap
        // holds it, whatever the limiter waits - unless the GPU is the limit (busy kGpuBound over the last windows, their
        // mean: a Steam Deck's GPU moves between 88 and 97% from one window to the next), where the pool's work buys no
        // frame and on an APU its CPU time is the GPU's power.
        const bool far_rest = far_from_cap(median(s.cap_fps, s.cap_n), w.cap_fps) && mean(s.gpu_last, s.gpu_last_n) < kGpuBound;
        if (cap_wakes(median(s.cap_cp, s.cap_n), median(s.cap_slack, s.cap_n))) return cap_wake(s, now);
        return far_rest ? cap_wake(s, now, median(s.cap_cp, s.cap_n) < kWakeCp) : kStay;
    }
    if (w.cap_fps <= 0) s.cap_n = 0;  // (no cap: its count starts again; a window just off it leaves the count as it is - a frame
                                      // hovering at the line is one at the cap, and its windows at the cap still make three)
    if (s.phase == kProbeRest) {  // a probe's middle phase: the frame resting
        if (!count(s, w)) {
            if (rest_costs(s, w)) {
                judged(s, now, true);
                // Rule 1: nor a GPU trial to ask it again before the next experiment - the Hunter's Dream's probe ran 18%
                // slower resting at the arrival, and a GPU-bound rest 4 s later rested 3 s more of the window.
                if (s.rule) s.gpu_allowed_at = s.next_at;
                s.event = kEvWorks;  // the pool shortens the frame clearly
                return work(s);
            }
            return kStay;
        }
        s.middle = median(s.cur, s.cur_n);
        s.rest_held = median(s.cur_held, s.cur_n);
        s.rest_tops = s.cur_tops;
        phase(s, kProbeWork);
        s.event = kEvProbeBack;
        return work(s);
    }
    if (s.phase == kAskRest) {  // an ask's last phase: the frame resting again
        if (!count(s, w)) return kStay;
        s.after = median(s.cur, s.cur_n);
        const double rest_fps = s.before > 0 ? (s.before + s.after) / 2 : s.after;
        const double after_held = median(s.cur_held, s.cur_n);
        if (s.rest_held < after_held) s.rest_held = after_held;  // (the higher of the two resting sides)
        if (rest_free(rest_fps, s.middle, s.rest_held) && even(s, s.cur_tops, s.work_tops)) {
            s.rest_ref = rest_fps;
            s.why = kWhyJudged;
            judged(s, now);
            s.event = kEvRests;
            own_again(s);
            return kStay;
        }
        judged(s, now);
        s.event = kEvWorks;
        return work(s);
    }
    keep_rest(s, w);
    if (s.why == kWhyJudged) {
        own_window(s, w);
        if (s.own_n < kPhase) return kStay;
        // An ask when its time has come, or at once when the place grew heavier: the game held back 20% or more with the
        // frame 5% slower than the experiment found it resting.
        const bool heavier = s.held_n == kHeldWindows && median(s.held, s.held_n) >= kWorkHeld && s.rest_ref > 0 &&
                             median(s.rest_fps, s.held_n) <= s.rest_ref * (1.0 - kHeavier);
        const bool due = s.next_at && now >= s.next_at;
        if (!due && !heavier) return kStay;
        // An ask that came due while the rest holds the game back under kQuiet is not made: no work of the pool's could
        // shorten this frame (the next comes twice as far).
        const double held_now = s.held_n == kHeldWindows ? median(s.held, s.held_n) : 1.0;
        if (!heavier && held_now < kQuiet) {
            s.interval_ns = s.interval_ns * 2 < kProbeMostNs ? s.interval_ns * 2 : kProbeMostNs;
            s.next_at = now + s.interval_ns;
            s.event = kEvQuiet;
            return kStay;
        }
        s.before = median(s.own, s.own_n);
        s.middle = s.after = 0;
        s.rest_held = s.held_n ? median(s.held, s.held_n) : -1;
        phase(s, kAskWork);
        s.held_ask = heavier && !due;
        s.event = kEvAsk;
        return work(s);
    }
    if (s.held_n < kHeldWindows) return kStay;
    // A GPU-bound rest ends once the GPU has room - under 80% over the last six windows (on a Steam Deck at Old Yharnam,
    // busy 88-97% from one window to the next, the pool rested and woke four times in 20 s at 90%): the place's
    // experiments decide from there.
    if (s.why == kWhyGpu) {
        // A rest a GPU trial kept (rule 1) at a place grown heavier for the command processor: the game held back
        // kWorkHeld or more with the frame kHeavier slower than the trial found it resting - the pool works, and asks anew
        // (a trial again once the frame is the GPU's) however busy the GPU still is.
        if (s.gpu_found > 0 && median(s.held, s.held_n) >= kWorkHeld && median(s.rest_fps, s.held_n) <= s.gpu_found * (1.0 - kHeavier)) {
            s.gpu_cost_rest = median(s.rest_fps, s.held_n);  // (for the line)
            s.gpu_cost_work = s.gpu_found;
            s.next_at = now + s.interval_ns;
            no_experiment(s);
            s.event = kEvGpuHeavier;
            return work(s);
        }
        // ... and with the GPU under kGpuBound (this branch: not GPU-bound) one asked anew when the next experiment comes
        // due, as a rest an experiment decided is: a trial's answer 2% from the line can be the windows' noise (a place
        // whose rest costs 5% kept it in one trial of about fifty, each window 2% off either way), and a kept rest lasts
        // the visit. Resting GPU-bound (the laptop's places, 96-98% busy) it is never asked: the GPU is the limit.
        if (s.gpu_found > 0 && s.next_at && now >= s.next_at) {
            s.next_at = now + s.interval_ns;
            no_experiment(s);
            s.event = kEvGpuAsk;
            return work(s);
        }
        if (median(s.rest_gpu, s.held_n) >= kGpuFree) return kStay;
        // Judged by the frame (a rest begun with no cap holding the frame): resting kClear slower than the GPU-bound
        // windows that began it, the pool's work was what kept the frame the GPU's - an experiment's clear answer: the
        // pool works, the next experiment four times as far, and no GPU-bound rest before it. Else as ever.
        const double ref = s.gpu_ref, rested = median(s.rest_fps, s.held_n);
        if (ref > 0 && rested > 0 && rested < ref * (1.0 - kClear)) return gpu_cost(s, now, rested, ref);
        return cap_wake(s, now);
    }
    // A rest at a cap the frame no longer comes near - under 85% of it over the last six windows (the median): the cap
    // holds nothing there, and the place's experiments decide from there (uncapped play after the title's menus had met
    // the 960 cap: v0.2.30 rested through the first places on that rest, as their game was not held back 20%).
    if (w.cap_fps <= 0 || median(s.rest_fps, s.held_n) < kFar * w.cap_fps) return cap_wake(s, now);
    // One the frame misses by less: the held-back share over the last windows wakes it (a frame that misses its cap
    // for the main loop's own work or the GPU's gains nothing from the pool).
    return median(s.held, s.held_n) >= kWorkHeld ? cap_wake(s, now) : kStay;
}

}  // namespace gxvk_rest
