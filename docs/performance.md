# What limits the frame rate: the bottleneck meter

bbhost runs a frame through a chain of stages, and the frame rate is the
slowest stage's. The bottleneck meter names that stage once a second, with the
numbers behind it, so a log says whether a machine is held by its GPU or its
CPU, and on the CPU by which thread.

## The stages

| Name in the log | What it is |
|---|---|
| `main` | The game's main loop on its main thread: the game's own code, ours on that thread, and its waits on the game's job threads (physics, characters). |
| `gx` | The GX workers, the threads that record the frame's draws while the main loop waits for them in the GX job barrier. |
| `render` | The game's render thread (`GXRenderThread`), which turns the frame's draw lists into command buffers. |
| `cp` | The command processor (`bb-cp0`), which walks those command buffers and makes the draws. |
| `record` | The recorder (`bb-record`), which replays the draws into Vulkan. |
| `gpu` | The GPU. |
| `present` | The presenter (`bb-present`), which puts the frame on the screen: its copy right behind the frame on the GPU, and above 60 fps its present once that has run (`src/host/present_turns.h`). |

Three verdicts are not stages:

- `capped`: the frame cap (or V-Sync's refresh rate) holds the rate, and the
  main loop sleeps in the limiter. The next stage tells the headroom.
- `stall`: long frames: a loading screen, or frames of more than twice the
  usual length taking a fifth of the second (file reads, pipeline builds,
  memory imports, named when one of them holds the time).
- `none`: no stage is near full.

The `gx` verdict matters most on a fast GPU. The GX job barrier waits for the
workers in a loop that never sleeps, so to a CPU counter, or Task Manager, the
GX workers' slowness looks like a busy main thread. The meter samples where the
main thread is (every 2 ms of its CPU time with Linux's perf events, 25 times
a second on Windows) and counts the time in that loop as the GX workers'.

## Reading it

With **Tooling and logging** on (the default), every log carries a line about
once a minute, and one each time the player's map changes:

    perf summary: 41 s at m23_00: 108.0 fps (1% low 60.8); limit cp 95%, next main 56% (the game waits for the command processor);
    seconds by limit: cp 38 s, stall 3 s; loads main 56% gx 21% render 42% cp 95% record 24% gpu 46% present -;
    main loop a frame 9.26 ms: own 5.17 gx 1.96 waits 2.20 file 0.00 limiter 0.00 ms; held back by the command processor 49.7%;
    long frames 151 ms; the meter 0.10% of a core; the main loop's tasks a frame, ms: ...

(Old Yharnam on an RTX 4070 at 1080p, uncapped: the command processor holds
it, and the game waited for it half the time.)

- `limit` is the window's verdict, with how busy that stage was, and `next`
  is the stage that would limit after it.
- `seconds by limit` counts each second's own verdict: a place where two
  stages are close splits its seconds between them.
- `loads` is each stage's busy share of the time: a thread's time on a core
  (`main` is the main thread's own work, `gx` its time in the barrier), the
  recorder's time replaying, the GPU's busy time. `-` is a stage the meter
  could not see (no presenter without a window).
- `main loop a frame` splits the main loop's frame: its own work, the GX
  barrier, its waits on other threads and file reads, and the limiter's sleep.
- `held back by the command processor` is the share of the time the game
  waited for the command processor to catch up: above 5% the command
  processor, or a stage after it, is the limit.
- `the main loop's tasks a frame, ms` names the four parts of the main loop
  that took the most of it, by the game's own names for them: the loop is a
  list of 76 task groups that every frame runs in the same order
  ([the list](plugins.md#the-points-of-a-frame-v32), with what the groups
  that matter do). Three entries are not groups: `plugins' callbacks` (what
  plugins asked to be called for, `on_frame` and `on_task`), `between two
  frames` (from the end of one walk over the list to the next) and `the list
  itself`. Together with the groups they are the whole frame without the
  frame cap's wait. A part's own waits are in its time and named beside it.

At exit, `perf run:` gives the whole session's seconds by verdict, and
`decomp: the main loop by task group` its parts.

A long frame's `stall:` line ends with the main loop's longest frame of that
moment and the four parts that made it: `the main loop's longest frame
134.2 ms: MoveMapStep 120.3, ...`.

On screen, F9's **Performance meter** (off by default) shows the last
second's verdict under the FPS counter, in two lines:

    Limit: GPU 99% | next: command processor 42%
    main 8.1 ms  GX 0.0  waits 27.8 | CP 42%  GPU 99%

(a Radeon 680M at 1080p). The first line is the verdict and what would limit
next; the second is the main loop's frame (its own work, the GX barrier, its
waits) and the command processor's and the GPU's loads. With **Tooling and
logging** off it starts the meter, and the GPU's load shows when the
Performance meter was already on as the game started, or where the draw pool's
duty or the recorder's rest started the GPU busy meter with the game (by
default everywhere; `GPU -` with `BBHOST_GPU_BUSY=0`).

Three graphs sit beside them, each a setting of its own on the Game page
(F9 or the setup window), all off by default. They look like Agnosis's F10 graph:
a bar a frame, the last 30 frames' average and the worst shown above. Frame
time is on a 0-33 ms scale, coloured by the rate that time would hold (red
below 15 fps, orange to 30, green to 60, blue to 100, light blue, then white
past 200 and purple past 300), with faint lines at 8.3 and 16.7 ms. The use
graphs are 0 to 100%, blue below 60%, green to 85%, orange to 95%, red
above, with faint lines at 25, 50 and 75%:

- **Frame time graph**: the time between the game's frames as the screen
  gets them, taken as each new frame's present goes out, after the present
  pacer has held it to its slot (frame generation's frames left out; until
  2026-12-19 it was taken where the presenter picks the frame up, before that
  hold, and showed at a cap a wobble the screen never got). An even line is even pacing; a spike is a
  stutter.
- **CPU use graph**: its line is the busiest of the threads a frame waits
  on, 0 to 100% of one core over the last half second: the game's main
  thread, its render thread and workers, and bbhost's GPU command,
  recording, submit and presenter threads (shader compiles, the watchdogs
  and the network left out: the frame does not wait for them). Near 100%
  that thread is what holds the frame rate, however low the whole CPU reads
  on many cores. The grey columns under it are the whole CPU's use, every
  core and every program, as Task Manager shows it. The label names the
  thread: `game main 64%  all 18%`.
- **GPU use graph**: how busy bbhost keeps the GPU, 0 to 100% over the last
  half second, read off the GPU's own clock (the FPS counter's GPU %; Task
  Manager cannot show it on some drivers), and in the label its time a frame
  shown: `86%  6.0 ms a frame`. Near 100% the GPU is what holds the frame
  rate. It starts with the game, so a graph turned on while the game runs
  fills at the next start, unless the FPS counter's GPU % or the Performance
  meter already started the meter.

The FPS counter shows the game's frame time beside its rate, from the same
average: the game's own frames, never frame generation's
(`141 FPS  7.1 ms  GPU 86%`).

The two use graphs were milliseconds a frame at first (the main loop's work,
the GPU's time): 6 ms a frame at 141 fps read as an idle GPU on a 33 ms
scale while the GPU was 86% busy, and the main loop left out bbhost's own
threads (Kyo, 2026-12-18). The threads are read ten times a second (on
Linux, their /proc files; the list of them every 2 s).

With F9 open they become windows behind the menu. Drag one to move it, or
drag its corner to size it. The mouse wheel over the frame time graph steps
its range (8.3 to 100 ms at the top), and a double-click puts it back where it was.
A wider graph shows more frames (one every 4 pixels). Their places are
saved in bbhost-options.toml's `[graphs]` section once moved. While the
menu is closed the overlay draws them, so no ImGui frame runs for them.
They are drawn at each present, after its frame is taken, so they move a bar
a frame in step with the picture. The first version drew them with the rest
of the overlay every 4 ms, out of step with the frames: a present showed
them moved by no bar, one or two, and the line shook while the game ran
smoothly (Kyo, 2026-12-18).

`BBHOST_FRAME_STATS=1` adds a `perf:` line every second, with the second's
verdict and the same fields (the test harnesses turn it on).
`BBHOST_PERF_METER=0` turns the meter off; `=1` turns it on with Tooling off.
`BBHOST_PERF_SUMMARY_S` sets the summary's period (60 s).

`tools/perf_verdict.py` reads a log, a tester's or a harness's, and prints the
verdicts by place - a harness's measure windows, or the maps the log names -
and over the run:

    tools/perf_verdict.py logs/bbhost-2026-10-26.log
    tools/perf_verdict.py build/area-check/perf/run.log --json

It also reads logs from before the meter, through their `frames:` lines
(`BBHOST_FRAME_STATS=1`), as far as those lines go: without the GX barrier
and without the waits for the command processor, so `gx` never shows and `cp`
needs the command processor at 92% of a core.

## What to do with a verdict

- `gpu`: lower the resolution, Model detail or the effects in the options;
  on a card short of video memory (the Memory counter near its size), Texture
  quality Medium.
  `BBHOST_GPU_PROFILE=3` times the frame's passes on the GPU (it records
  without the recorder thread, so judge its pass times, not its frame rate).
- `main`, `gx`, `render`, `cp`, `record`: the CPU. A faster CPU, or one
  with more cores free (close what else runs), helps; the frame cap or V-Sync
  smooths what the CPU cannot hold.
- `capped`: the machine has room above the cap: a higher frame rate holds.
- `stall`: the first visit to a place builds its shaders and reads its files;
  a second visit is smoother. **Compile shaders now** in the setup window builds
  them ahead.

## The meter's cost

The meter is one thread that wakes ten times a second on Linux and a hundred
on Windows, and reads counters the stages keep anyway: 0.1-0.25% of a core.
On Linux the kernel takes the main thread's samples, with nothing delivered
to the thread (a busy loop under the same sampling ran within the
measurement's noise, 0.5%). On Windows each sample stops the main thread for
about 40 microseconds: 25 samples a second (about 1 ms a second), 100 with
`BBHOST_FRAME_STATS=1`; `BBHOST_PERF_METER_HZ` sets the rate.

The GX barrier's share needs the 1.09 eboot (the loop's addresses), and on
Linux `kernel.perf_event_paranoid` at 2 or lower (the default on most
distributions; `sysctl kernel.perf_event_paranoid`). Without it the log says
so once, and `main` then includes the barrier.

## Even frames: the steady pace

Off by default since v0.2.39 (`BBHOST_STEADY_PACE=1` turns it on): on a
recording-bound desktop with V-Sync off or a variable refresh rate, where it
applies, it cost 15-22% of the frame rate. With the command processor holding
the frame, the pace stepped down each time the limiter's wait halved and
settled well under what the frames made - on an RTX 4070 with two Xeon Gold
6230 at 1080p, V-Sync off and a 960 cap, 134.5, 128.0 and 122.4 fps at Old
Yharnam, Central Yharnam and the Nightmare of Mensis against 174.8, 151.9 and
150.0 without it (2026-12-19); the recorder not resting under the pace
(`BBHOST_STEADY_RECORDER_REST=0`) did not change that.

A frame rate is only as smooth as its frames are evenly spaced. Where the
machine does not reach the frame cap (a cap of 960 at 110 fps, say), nothing
used to pace the game but the command processor's backlog: the game ran ahead
until the backlog held it, in bursts, and the game's own steps came 8, 10 and
22 ms apart at a 9 ms average. So above 60 fps, with no frames generated,
the steady pace holds the frame limiter a little under what the pipeline does
and follows it as the scene changes (`src/engine/steady_pace.h` has the rule
and its measurements): the limiter paces the game on an even grid and the
presenter shows the frames on it. The log says each pace it takes, as
`frame rate: the steady pace ... fps`.

On a Radeon 8060S (Ryzen AI Max+ 395) at Central Yharnam, 1080p, the pace on
and off by turns in one run:

| | frames a second | present intervals, median / p90 / p99 | frame to frame |
|---|---|---|---|
| held | 113 | 9.1 / 9.2-9.7 / 10.7-12.1 ms | 0.1-0.3 ms |
| not held | 117 | 8.5 / 9.2-9.9 / 14.1-14.9 ms | 0.7 ms |

It costs 1-4% of the average rate there, and nothing with the process kept
to four cores (93.7 against 93.8 fps, the 99th percentile 12.0 ms for 15.7).

While a pace is held the recorder thread rests as it does at a cap you reach:
it sleeps between batches of draws instead of spinning for the next one,
which took its core from about 90% busy (three quarters of that the spin) to
about 20%, for 1-5% of the frames (`BBHOST_STEADY_RECORDER_REST=0`: it spins).

A frame much longer than the ones around it - a hitch - no longer makes cloth
jump: the cloth takes that frame in as many substeps as bring each back to
the usual frame's length (`BBHOST_CLOTH_SUBSTEPS=0`: one step, as before).
And a ragdoll held on its animation is driven by the frame's real length at
every frame rate, not by the frame cap's - with a cap the PC does not reach
(960 set, 110 made) its drive acted nine times a frame
(`BBHOST_RAGDOLL_STEP=0`: the cap's).

- `BBHOST_STEADY_PACE=1`: on (off by default since v0.2.39: the cap alone).
- `BBHOST_STEADY_HEADROOM=<percent>`: how far under the frames' own rate a
  pace starts (2).
- `BBHOST_STEADY_LAG=<percent>`: how far the pipeline's lag may rise, as a
  share of a frame, before the pace slows (35).
- `BBHOST_STEADY_TRACE=1`: a `steady:` line for every 32 frames of a held pace.
- `BBHOST_STEADY_AB=<seconds>` with `BBHOST_PACE_TRACE=1` (and
  `BBHOST_STEADY_PACE=1`): the pace on and off
  by turns, each turn's intervals a `pace:` line of their own - the way to
  compare the two, since two runs differ by more than the pace does.
  `BBHOST_AB_WHAT=recorder_rest` makes the turns the recorder's rest instead,
  with its spin and replay shares after each.
- `BBHOST_PACE_TRACE=1`: every ten seconds a `pace:` line with the intervals
  at each stage a frame passes (the game's step, its flip, recorded, done on
  the GPU, presented): the first stage whose frame-to-frame change jumps is
  where the unevenness is made.

## Which cores the threads run on

Left to Windows, the two or three threads busy all of a frame - the command
processor, the recorder, the game's main loop - move from core to core and
share cores with other threads of bbhost: a logical processor at 100% for a
second, then another. On a CPU with eight fast cores or more bbhost gives
each of them a core of its own and keeps its other threads off those cores
(`src/core/thread_plan.h`): from twelve cores also the game's render thread
and the run-commit workers, and with two last-level caches (a Ryzen 9, a
Ryzen AI Max) the GPU-feeding threads on one and the game's on the other.
Under eight cores nothing is placed. The log's `timing: ... cores of their
own` line says what went where.

It works within an affinity set on the process (Process Lasso, Task
Manager): a core the process may use only part of is not given to a thread,
and neither is the first core. `BBHOST_THREAD_PIN=0`: the scheduler's
placement.

Measured 2026-12-17 on a Ryzen AI Max+ 395 (16 cores, two last-level
caches; headless 1080p, a 180 cap not reached, the steady pace on, two
alternating pairs of 113 in-world seconds): 127 and 124 fps placed against
109 and 109 left to Windows. The game's long frames (the log's `hitch: the
game's frame took` lines, with tooling) are not the placement's: 49 and 32
of them placed, 27 and 21 without, those of 20 ms or more 21 and 12 against
19 and 10, most of them the main loop's own time on a core. Placed, more
frames of 10-20 ms have the main loop ready but off its core (208 and 89 ms
in all against 95 and 36) - probably other programs' threads on its two
logical processors, which the placement cannot keep off; not looked into.

The run-commit workers' cores go back where no run is ever forked: with
GX's upload heap bound in place (Upload heap in place at On; the default in
v0.2.38 only) the run commit is refused for the configuration, as it is with
a bindless set (Bindless descriptors at On), the mirrors read in place or
`BBHOST_RUN_COMMIT=0`, and bb-run0..2 never start - yet from twelve cores
they held three cores of their own, every other GPU-feeding thread kept off
them. Once the device is made (`host_gpu_run_commit_never`), the plan is
made again without them (the same cores for everyone else: the workers'
are given last), the process's default processors and the pool's threads
placed again; the log says `timing: the run workers' cores (...) go back`.
On the Ryzen AI Max+ 395 the feed side's pool grows from 5 logical
processors to 11. `BBHOST_RUN_CORES=keep`: the old plan, for an A/B.

Measured 2026-12-17 (same machine and harness as above, two alternating
pairs): given back 111.3 and 116.5 fps, kept 108.7 and 100.6; the game's
long frames 37 and 48 a minute against 36 and 67, the main loop off a core
in them 172 and 301 ms against 313 and 485.

Tried the same day and left out: the game's main loop and GXRenderThread at
above-normal priority, as the GPU feeders run. Two alternating pairs gave
114.8 / 118.1 fps raised against 120.5 / 114.1 at normal, the long frames
split the same way: no gain to keep.

## Tracy: where each thread's time goes

A profiling build: `cmake -S . -B build-test -DBBHOST_TRACY=<Tracy v0.15.0's
source tree>` (never a release: without the option every zone macro and
Tracy call is compiled out, and a configure with both `BBHOST_RELEASE=ON` and
`BBHOST_TRACY` set stops with an error). The Tracy client is built in, on demand -
nothing is kept until a viewer or `tracy-capture` connects - and the zones of
`core/profile.h` are on: each busy thread's loop with its waits and spins
apart from its work (`cp: job`, `cp: wait for a job`, `cp: WAIT_REG_MEM`,
`record: spin`, `record: sleep`, `record: replay`, `run: part`, `run: spin
and sleep`), every draw and dispatch, every timed driver call (named as the
log names them: `vkQueueSubmit`, `vkWaitSemaphores`...), the renderer lock
when it has to wait, every futex sleep (`wait: futex`), the frame limiter's
wait, and a frame mark at each flip. Thread names are bbhost's.

Capture with Tracy's own tools of the same version (Windows: the release's
`tracy-capture.exe`, `tracy-csvexport.exe`, `tracy-profiler.exe`):

    tracy-capture -o run.tracy -f -s 20 -a 127.0.0.1    (20 s, the game running)
    tracy-csvexport run.tracy                           (each zone's total, count, mean)
    tracy-csvexport -e run.tracy                        (self time: a zone less the zones inside it)
    tracy-csvexport -u -f "record: spin" run.tracy      (each event, with its thread)

A zone's total over the capture's length is its share of a core.
`tools/thread_cpu_win.py <pid|exe> [secs]` gives each thread's CPU over the
same window (any build, no admin).

What it said at Central Yharnam, uncapped (1080p, Radeon 8060S, 16 cores,
119 fps, 403% of a core in all):

- `bb-cp0`: 99.7% of a core in jobs, never waiting for one; 77.5% of a core
  inside draws (about 1,770 a flip at 3.7 us each), 21.5% the packets
  around them. The command processor is the limit uncapped.
- `bb-record`: 100% CPU, of which 86% is `record: spin` - waiting for
  `bb-cp0`'s next draw (210,000 spins a second, 4 us each) - and 12.6% the
  replay itself. The thread meter's 100% is a spin, not work.
- The parallel run commit (`BBHOST_RUN_COMMIT_ARENA=1` with the upload heap
  in place, the default): half the draws move to `bb-run0..2` (`run: part`
  56% of a core), `bb-cp0`'s draws fall to 48% of a core, but its own time
  outside them rises from 21.5% to 50.6% (the fork, the join, the parts'
  order) and it stays 98% busy: 118 fps against 119, 501% of a core
  against 403%. That is why it stays off under the upload heap.
- lapothecary's port at the same place (thread meter only): 124 fps, 457% of
  a core in all - no thread above 50% but its present thread (89%); its
  command processor 38%, draw recorder 38%, resolver 30%, Vulkan recorder
  25%. The total is not far from bbhost's: the difference is that bbhost
  puts the draws on one thread and lets the recorder spin beside it.

Again on 2026-12-18, after bindless descriptors, packed records and the
recorder's wait (same place, uncapped): 125 fps with the GPU busy 98% of the
time - the frame is the GPU's now, not `bb-cp0`'s (85% busy; the recorder
rests). `bb-cp0`'s `vkWaitForFences` (one before each command buffer it
begins) is that wait for the GPU. The capture itself costs: 82 fps while
`tracy-capture` reads, on an integrated GPU whose power the CPU shares.
`BBHOST_GPU_PROFILE=3` (with `BBHOST_TOOLING=1`, or nothing is reported):
7.5 ms of GPU a frame, the game's G-buffer passes about 3.3 ms of it, TAA
the largest of bbhost's own at 0.86 ms - 0.33 ms of that the particle mask's
ring (`BBHOST_PARTICLE_MASK=0`: 0.53), sixteen reads a pixel over about half
the picture. Read once a group into shared memory, the same values: 0.76 ms;
the colour tile then held as halves with the scene's alpha (the scene is
RGBA16F or B10G11R11, so the same values in two-thirds of the shared
memory's reads): 0.68. The PGO build, uncapped: 129.0 fps against 126.1,
frame times 7.72/7.90/8.12 ms (median/p90/p99) against 7.90/8.07/8.23;
capped at 60 the same pacing. Tried and slower: the 3x3's YCoCg in shared
memory (0.89), 16x16 groups (0.69), the motion maps read ahead (0.69).
The rest of bbhost's own: the camera's motion 0.06, the two target copies
0.08, the page-table (`~fallback`) variants of three full-screen glow passes
0.26 in all.

