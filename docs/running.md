# Running bbhost

## What you need

bbhost contains no game data. You bring:

1. **The game files**: a dump of Bloodborne with the 1.09 update's files copied
   over it - the folder that contains `dvdroot_ps4`. Its
   `sce_sys/param.sfo` says `APP_VER 01.09`. The update can also stay in a
   folder of its own beside the game's, named after it with `-UPDATE` (or
   `-patch`) appended - `CUSA00900` and `CUSA00900-UPDATE`, the way shadPS4
   keeps a game library. bbhost then reads every file the update has from
   there and the rest from the game folder, as the console applies an update;
   the log names the folder (`FS update=`).
2. **The 1.09 eboot**, decrypted to an ELF. Its SHA-256 must be
   `941f887a562aae054fac35af8cc8f27cf075f3d4cc2e029fb5ae2a663aaa5ae7`. Every
   patch, hook and engine layout in bbhost is an address in that build, so any
   other eboot stops at start with its hash and the version its dump reports.
   A dump without the update carries the 1.00 eboot, which will not do. When
   `paths.eboot` is not set, the game's own `eboot.bin` is used if it is
   decrypted already (a dump made for shadPS4), the update folder's first.

Both must come from a copy of the game you own.

And a PC with:

- x86-64 Windows 10/11 or Linux
- a processor with AVX, SSE4.2 and POPCNT: an Intel Core of the 2nd generation
  (Sandy Bridge) or newer, or an AMD FX or newer. The game's code also uses
  BMI1, LZCNT and MOVBE, which Intel's 2nd and 3rd generation Core and AMD FX
  before Excavator lack; there bbhost rewrites each of those instructions at
  load into code of its own that gives the same result (the log's `cpu:` and
  `legacy cpu:` lines say so; `BBHOST_LEGACY_CPU=1` forces that on a newer
  processor, `=0` off). Without AVX bbhost says what is missing and stops.
- a GPU with a Vulkan 1.3 driver (recent NVIDIA, AMD or Intel; the Steam Deck works)
- 16 GB of RAM and 8 GB of video memory are recommended. Less can do: 6 GB
  NVIDIA cards play at 1080p, an RTX 4070 held to a 4 GB card's video memory
  kept 60 fps at 1080p even in the Nightmare of Mensis, and an integrated
  Radeon 680M runs about 60 fps at 960x540 and 27 at 1080p (at a Central
  Yharnam lamp)

## First run

Started without a configuration, bbhost opens its setup window: pick the game
folder and the eboot (both are checked as you go), choose the online server
and account if you want to play online, and press Play. The window writes the
per-user `bbhost.toml` and starts the game. `bbhost --setup` opens it again.
Over Play, on every page, **Discord** opens the community's Discord invite and
**Website** opens thehuntersdream.com, each in your browser.

The game turns its shaders into HLSL and compiles them on your PC in the
background, so you can play straight away; the first session uses the
translator's own shaders while that runs, and may stutter a little more than
later ones the first time it meets each place. To compile before playing -
after installing or updating bbhost or your graphics driver - open the setup
window's Shaders tab and press **Compile shaders now**: every shader of the
game's, the pipelines your earlier sessions drew and those on the list a
release ships (`pipeline-list.bin`, below), then the first session
needs no compiling in the background. (The few pipelines a place needs the
first time you ever visit it are still built then.) The tab shows whether the
shader caches are up to date for this bbhost and this driver, and the
compile's progress, time left and any failures; it can be cancelled, and what
was compiled is kept. When the caches are missing or out of date - a new
install, a bbhost update that changed the shader translator, a new graphics
driver - the tab, and a line on the main tab, recommend it with the time it
is likely to take; it is never forced. The same tab has the Shaders setting
(HLSL, or Lifted for the translator's own shaders only; also F9 under
PC Settings, and HLSL Shaders in the game's System > PC Graphics).
`bbhost --compile-shaders` does the same from a terminal.

Without a display (a headless run) bbhost writes a template config instead and
tells you which paths to fill in.

## Configuration

`bbhost.example.toml` lists every setting with its default. The configuration
is read in layers, each overriding only the keys it sets:

1. the per-user `bbhost.toml`: `%APPDATA%\bbhost` on Windows,
   `$XDG_DATA_HOME/bbhost` or `~/.local/share/bbhost` on Linux, beside the
   data folder (`BBHOST_CONFIG_DIR` replaces the folder);
2. `bbhost.toml` next to the executable, or in the working directory;
3. `--config <file>`;
4. the command line: `--app0 <dir>`, `--data <dir>`, `--eboot <file>`, or the
   eboot as the last argument.

A `bbhost.toml` next to the executable (or in the working directory) wins:
it is read after the per-user one, and the setup window, the patch menu and
the plugins save to it instead - a copy of bbhost kept with settings of its
own. Without one, they save to the per-user file. (`--config` and
`BBHOST_CONFIG_DIR` keep saving to the per-user one.)

The first log line names every file it read. Paths may use either slash; a
relative path is taken from the folder of the file it is in.

The in-game settings (F9, or the PC Settings, PC Graphics and Key Bindings
entries the game's own System menu gains) are saved beside the per-user config
in `bbhost-options.toml` - or in one next to the executable, when there is
one there.

Older versions kept the Linux settings in `$XDG_CONFIG_HOME/bbhost` or
`~/.config/bbhost`. At each start bbhost moves what it keeps there -
`bbhost.toml`, the `bbhost-options*.toml` files, `plugins` and `patches` - to
the new folder, and the setup window says what moved until you dismiss it.
Nothing is overwritten: a file the new folder already has stays in use, and
the old one goes beside it as `<name>.from-config-<date>`. Anything else in
the old folder is yours and stays there, so a path in `bbhost.toml` that
points into it keeps working (a relative one is written out in full). A
linked or read-only old folder is copied rather than emptied, and a start
that cannot move it uses the old folder as it is.

## Saves

Saves are in `<data>/saves/SPRJ0005`, where `<data>` defaults to
`%LOCALAPPDATA%\bbhost\data` or `~/.local/share/bbhost/data`. The game writes
a save into a copy beside it, `.SPRJ0005.stage`, and bbhost then moves the
copy's files into `SPRJ0005` one by one, under a list in `.SPRJ0005.commit`
(on Linux, where the file system can swap two folders in one step, it swaps
them instead). If bbhost ends in the middle, its next start finishes the save
or drops it, so `SPRJ0005` always holds a whole save, the new one or the one
before; leave the copy and the list alone. On Windows the `SPRJ0005` folder
itself never moves, so a File Explorer window open in it stays open. Each time
the game writes a save (at most every five minutes) a copy goes to
`<data>/save-backups/`, and the newest eight are kept. To restore one, quit and
copy its files over `<data>/saves/SPRJ0005`.

The shader caches in `<data>/bbhost` (`translation-cache.bin` and
`translation-cache-bindless.bin`, one for each of Bindless descriptors' two
modes - a start reads only its own mode's, its index at the start and each
entry as it is needed, and adds what is new at each save, up to 1 GiB a
file - and `vulkan-pipeline-cache.bin`)
belong to the shader translator that made them,
which `shader-cache-build.txt` names by the stamps of what the translator and
its HLSL printer make (`src/gcn/stamp.h`). An update that leaves what they
make alone keeps them, so it starts as fast as the build before it. One
that changed what the translator makes leaves out its translations and lifts
and keeps DXC's modules, which are keyed on the lifts' own words; one that
changed the printer throws away its modules and the pipeline cache with them
(`gpu: shader caches made by translator ..., this is translator ...:
cleared`). What is gone is built again while
the title and the loading screens are up, from the two lists beside them,
which are kept: `stage-manifest.bin`, the shaders the game's draws needed that
it never creates itself, and `pipeline-manifest.bin`, every graphics pipeline
a draw created. At each start bbhost builds every pipeline on that list again
in the background, its shaders, its pipeline libraries and its optimized
link, so what an earlier run has drawn is not compiled again when it comes
into view. The lists hold what the game drew, not what bbhost made of it, so
they outlast translator updates and driver changes: what they build is made
again from them. A list `pipeline-list.bin` beside `bbhost` (or the one
`BBHOST_PIPELINE_LIST` names) adds its pipelines to a player's own, so a first
start has them too; such a list names the game's shaders, the player's own
bundles supply them. `BBHOST_KEEP_SHADER_CACHE=1` keeps the caches anyway,
`BBHOST_PIPELINE_MANIFEST=0` leaves the pipeline list out. The files are safe
to delete: the next start builds them again. A translation cache's temporary
(`translation-cache.bin.tmp<number>`) is what a write cut short left behind -
the game ended from outside, a Steam stop for one, while it wrote the file -
and the next start removes it.

## Controls

A controller works as on the console, its vibration included: the game's own
option turns that off, and it rests while the keyboard and mouse are used.

Without a controller the keyboard and mouse
take over and the button prompts follow: the mouse turns the camera and works
in the menus, and every action can be rebound (F9 or the game's Key Bindings
menu) - to a key, any of five mouse buttons, or the wheel turned up or down
(each notch a press). In the world the wheel zooms the camera, each notch a
step of Camera distance (up closer, down further out), and the middle button
puts it back at the game's own distance: Camera Zoom In, Out and Reset on the
Key Bindings menu's Other page, which a player can rebind (Transform, on the
middle button too until then, keeps C). Hold Left Alt with the movement keys to walk, and two
opposite keys held together cancel, both as in Dark Souls III. The game's
menus take keys of their own, as Dark Souls III keeps a menu's apart from
play's: the arrows or the movement keys move, Return or Interact confirms,
Backspace or Dodge goes back, Page Up and Page Down turn the page or the tab
(L1 and R1), Home and End are a menu's two shortcuts (L2 and R2: the storage
box's Show Storage and Show Inventory) and F and R its display and status
switches (Square and Triangle) - the Key Bindings menu's Menu Pages and
Options page. The attacks,
the firearm, Transform, the Blood Vial and the quick item work in play only,
so their keys do nothing in a menu, and a menu's key may also be one of
theirs. F9 opens bbhost's menu over the game - its settings, trophies,
plugins and patches, the setup window's pages in its look - where it was last,
moved through with the mouse, the arrow keys or a controller (the d-pad and A,
L1 and R1 for the pages, B, Escape or F9 to close). F10 turns the FPS counter
on and off. (Until 2026-12-18 F9 opened the menu at its Patches page and F10
opened it where it was last.)
In the menu's Patches page most patches turn on or off at once; the rest (render
targets sized as the game starts, code bbhost itself rewrites) at the next
start, and the page says which.

The menus answer at once. In the game a menu that closes on a choice - backing
out of the inventory or the pause menu, an item's command menu, Continue on
the title - holds the choice back until its fade-out has played (a tenth of a
second, a fifth in some) and drops any press made meanwhile; bbhost passes the
choice on as the press lands, and the menu behind takes input while it fades
back in. The message, Yes/No and quantity boxes take OK as soon as they are up
(the game ignores it for their first half second). The loading screen keeps
its fade-out. `BBHOST_MENU_FADE_WAIT=1` keeps the game's waits.

The mouse turns the camera the way Dark Souls III's PC version does: by an
angle for each count the mouse reports, with no acceleration, no dead zone
and no top speed, at any frame rate. Mouse sensitivity sets the angle, from
0.005 degrees a count at 0 to 0.4 at 100, each step about 4.5% further than
the one below; the default, 50, is 0.045, which suits most mice at 800 to
1600 DPI. (Dark Souls III's own scale ran from 0.1 to 0.4, too fast for most
mice at its slowest; a setting saved before v0.2.28 keeps the angle it had,
unless it was the old default.) The right stick turns it as on the
console, and while the stick is moving the mouse waits. With a target locked
on, a quick flick of the mouse switches targets. Mouse Sensitivity and
inverting either axis are on the game's System > PC Controls page, and
with the other input settings in F9 and the setup window; the game's own
Camera Sensitivity, under Controls, is the stick's.

With the mouse, the camera also stays where you put it: it does not turn by
itself as the character moves - following the character round, or turning
away from walls. Lock On with no target (Q) still swings it round behind the
character. That follows the device you used last: pick up a controller and
the game's own camera is back; touch the keyboard or mouse and it holds
again. That is Camera Auto-Rotate's default, "KB&M only", on the PC
Camera page (F9: PC Settings, Camera auto-rotate); On gives the mouse the game's
own camera too, and Off holds the camera's own turns with a controller as
well. Camera Chase, beside it, sets how fast the camera catches up with the
character: Default is the game's own - the same at every frame rate - Fast
twice as fast, Faster four times. It is the community's "Disable Camera
Auto Rotation via Movement" patch made part of the camera - less its hold on
the lock-on button's recentre; that patch, applied as before, still works as
it always did, with any device.

The character's name, a chalice glyph and the network password are typed in
a box over the game, which stands in for the console's on-screen keyboard:
Enter accepts, Escape cancels, Backspace deletes and Ctrl+V pastes. A
controller's Cross (A) accepts and Circle (B) cancels. The boxes take what the
console's keyboard offers - letters, digits and punctuation from plain ASCII -
and a glyph takes its own 32 characters, lowercased as they are typed. The
name box starts from `[player] name`, which the first key typed replaces;
`[player] ime = "auto"` answers it with that name instead.

## Logs

bbhost logs to standard error. The packages' `run-bbhost.bat` (Windows) and
`run-bbhost.sh --log` (Linux) write the session's log to `logs/`. A bug report
is most useful with that log attached. `run-bbhost.sh` without `--log` leaves a
file there only when there was something to report, a crash for one.

The game's own prints go to the console too. A line it prints over and over
(YEBIS's depth-of-field error in parts of Cainhurst comes every frame) is
written once, then as a count every ten seconds while it keeps coming and at
exit: "the game printed this N more times". `BBHOST_GUEST_PRINTS=all` writes
every line as it comes.

The setup window's Settings page has **Tooling and logging** (`[debug] tooling`;
`BBHOST_TOOLING=0` or `1` for one run), off by default since v0.2.38 - they
cost frame rate - and on for a run started with `run-bbhost.bat`: the log itself, the
periodic reports in it, the stall detector, the GPU busy meter beside the FPS
counter (it runs anyway where the draw pool's duty or the recorder's rest
decides by the GPU's load - by default everywhere:
[docs/rendering.md](rendering.md)), the bottleneck meter's `perf summary:`
lines, which say what limits the frame rate
([docs/performance.md](performance.md)), and the history of
recent draws. Off gives the game the time they take, and nothing is logged -
not bbhost's lines, not the game's own prints - and on Windows no log window
opens: bbhost.exe is a GUI program, whose log takes the file or pipe it was
started with (`run-bbhost.bat`'s), the terminal it was started from, or else a
console window of its own, all only while the log is on. A crash's report, and
a lost device's, are still written to wherever the log would go. `BBHOST_LOG=1`
keeps the log with tooling off (a test measuring with tooling off that still
reads the log), and so does `--log`. Turn it on, or start with `run-bbhost.bat`
or `run-bbhost.sh --log`, when reporting a problem.

## Troubleshooting

**The eboot is refused.** It is not the 1.09 build. Use the update's
`eboot.bin`, decrypted; the message says what the dump's `param.sfo` reports.

**The game stops at start in `FileTransferTask.cpp(865)`, or the log says
`patch: old-hunters skipped`.** The game folder holds files older than the
1.09 update's: the update was never copied over it, or only its new files were
(Windows' "Skip these files" when it asks about the ones already there). The
log's `change appearance: off - not the 1.09 m21_00_00_00 layout` says the
same. Copy the update's files over the game folder again, replacing the ones
there, or keep the update in a `-UPDATE` folder beside it (above). Until The
Old Hunters' own files are there, bbhost leaves the game as the edition
without it: its title screen would otherwise be a flat green picture.

**The graphics card stops responding.** When the GPU hangs and the system
resets it, nothing can be drawn again in that session; bbhost stops the sound,
says so in a box and exits. Loading screens run with the GPU's progress
markers, so the log of a hang in one names the draw that hung and how far past
it the GPU had got - send that log. `set BBHOST_GPU_CHECKPOINTS=markers` in
run-bbhost.bat (`BBHOST_GPU_CHECKPOINTS=markers` before the command on Linux)
marks the whole game, at some cost to the frame rate (`amd`, its first name,
does the same). Overlays that hook Vulkan are a common cause: OBS's game capture is
kept out automatically on AMD cards (`[video] obs_capture` changes that), and
OBS's Window Capture records bbhost without any hook. If it happens in loading
screens on an NVIDIA card under Windows, `set BBHOST_RINGS_IN_VRAM=0` keeps the
buffers the CPU writes every frame (the constants and parameters every draw
reads) in system memory instead of video memory: an RTX 3070 Ti Laptop GPU lost
the device in loading screens 5 times in 1,484 with them in video memory in
November and in none of 1,870 with them in system memory, which costs it about
3% of the frame rate where the GPU sets the pace. Releases since run with them
in video memory, as every release up to v0.2.39 did.

**bbhost says that the driver lists no graphics card, or could not start it.**
A graphics driver needs a little of the card's memory before it can show the
card to a game. While another program holds all of it - an AI model, a video
editor, a second game - NVIDIA's driver under Linux lists no card at all.
bbhost asks again for ten seconds; then it says what is wrong and ends, with
exit code 5. Close what uses the card and start again. The box also says when
no Vulkan driver is installed, and names a card that is too old for Vulkan 1.3.
With only a software renderer listed (llvmpipe) bbhost ends too: the game would
draw a frame or two a second. `BBHOST_GPU_DEVICE=llvmpipe` runs on it all the
same.

**A crash just after arriving somewhere, with `fmod ring:` in the log.** FMOD,
the game's sound library, lists every sound it has loaded, and it frees the one
subsound object a stream of many sounds (a voice bank) shares even when that
object refused to be released because an event still plays it - leaving it in
the list. The next sound loaded beside it then writes into memory the game has
used again since. bbhost takes such a sound out of the list first and keeps
it, marked so that nothing plays it again; the log's `fmod ring:` lines say
when it did, and the one at exit how many it kept (a few hundred bytes each
that are never freed). `BBHOST_FMOD_GUARD=0` is the game's own behaviour;
`BBHOST_FMOD_CHECK=1` also logs FMOD's sounds as they come and go and checks
the list as sounds are loaded.

**A loading screen that never ends, and `loading: ... packed files (.dcx)
broken` in the log.** A file of a mod, or of a damaged copy of the game, does
not unpack. The game waits for such a file for ever. Start without the mod, or
check the copy.

**A crash on a loading screen, one that never ends, or `sf lock:` / `sf text:`
in the log.**
Scaleform, the game's menu library, expects one thread at a time in a menu.
The game updates its in-game HUD - the bars, the boss list, the map name - on
a worker thread that does not take the HUD's lock, while another worker runs
the HUD's own animation and hands its changes to the renderer. A text changed
during that hand-over reaches the renderer without its layout, and the
renderer's first use of it crashes the game; two threads in one menu at once
can also break its lists, which ends in a crash or in a thread that follows a
broken list for ever, behind a loading screen that stays. bbhost has the HUD's
update take the HUD's lock, as the game's own menu jobs do; the `sf lock:`
line at exit says how often it waited and for how long, and
`BBHOST_SF_MOVIE_LOCK=0` is the game's own behaviour. The game's main thread
uses the menus as well, once a frame, after a wait for the menus' jobs; that
wait could end with some of the jobs still running, and bbhost's doesn't
(`decomp: the job groups' waits` at exit counts them; see
[decomp.md](decomp.md), and `BBHOST_JOB_GROUP_WAIT=0` for the game's own).
Behind it, a text that still arrives without a layout skips the
part of its update that needs one until the layout arrives (`sf text:`;
`BBHOST_SF_TEXT_GUARD=0` turns that off). `BBHOST_SF_TEXT_CHECK=1` also
counts the menus' changes by whether the thread making them held the menu's
lock, and names the game code behind the others.

**Wrong picture.** Wrong colours, a green or black screen, missing parts:
press F12 in the game while it shows. bbhost writes that frame, every render
target the last draws wrote and the draw list into a folder of its own beside
the logs, `logs/f12-<date>-<time>/` (`build/` when there is no `logs/`
folder, `BBHOST_CAPTURE_DIR` to choose), and the log names the folder. Zip it
and send it with the log; `tools/f12_check.py <folder> <log>` checks it for
the rendering bugs found so far. The images are PPM, which costs nothing to
write; `BBHOST_F12_PNG=1` writes PNG instead, which any image viewer opens, a
fifth of the size on disk, written over a few seconds in the background.
`BBHOST_F12_TEXTURES=1` adds every texture the frame sampled, and the game
pauses while it writes them. `BBHOST_F12_NAN=1` paints every texel of a
float target with a NaN channel magenta, so a black blob that is a NaN shows
where it is; the log counts each float target's NaN and infinite texels
either way.

**Black or broken image in the world, or slow on a card with little video
memory.** bbhost follows the driver's video memory budget as the game runs:
it keeps the last 512 MiB for render targets (less on a card with under
6 GB free: a twelfth of what is free at the start, at least 256 MiB), puts
textures in system memory when the card is down to that, and moves them back
once there is room. Every
five seconds the log says `video memory: headroom ...`; look there, and for
`video memory is full`, before anything else. Other programs holding video
memory (browsers, OBS, a second game) shrink the budget. On a GPU with under
7.5 GB free bbhost also holds less memory ahead and (but on NVIDIA's driver)
gives its upload staging back in play, as on an integrated GPU. Its copies of
the game's buffers have a budget (below). `BBHOST_VRAM_RESERVE_MB=0` goes back
to placing everything until an allocation fails, `BBHOST_SMALL_VRAM=0`
turns the small mode off and `BBHOST_STAGING_RETURN=0` keeps the staging.

**How bbhost holds memory on your GPU.** The log's `gpu: memory:` line, near
the start, says which of these the GPU is and what decided each part:

| The GPU | The game's vertex and index buffers | The game's memory | Upload staging | A window unused for a minute |
|---|---|---|---|---|
| A graphics card with 7.5 GB or more of video memory free | copies in video memory | imported a 16 MB window at a time | kept | let go (kept on NVIDIA's driver under Windows) |
| One with less free | copies in video memory, within a budget | imported a 16 MB window at a time | given back in play (kept on NVIDIA's driver, whose free of each chunk stalls a frame) | let go (kept on NVIDIA's driver under Windows) |
| An integrated GPU with 8 GB of video memory or more | copies in video memory | a window at a time under Windows, whole under Linux | given back under Windows | let go |
| A smaller integrated GPU (a Steam Deck too) | read where they are | a window at a time under Windows, whole under Linux | given back under Windows | let go (under Linux at loads) |

`BBHOST_GXVK_BUFFERS`, `BBHOST_GXVK_IN_PLACE`, `BBHOST_GXVK_BUFFERS_BUDGET_MB`,
`BBHOST_IMPORT_WINDOWS` (or `import_windows` under `[gpu]`),
`BBHOST_STAGING_RETURN` (or `staging_return`) and `BBHOST_IMPORT_RETIRE`
each change one part, on any GPU. `BBHOST_TIGHT_MEMORY=1` has any GPU treated
as one with little memory in all (`=0` none): an integrated one as the smaller
kind, and a graphics card then reads the game's buffers where they are, across
the bus, with the game's memory imported whole - as every card with under 12 GB
in all its memory heaps did up to v0.2.41, a 4 GB card in a PC with 16 GB of
memory among them. The Steam Deck kit's toml turns window
imports on. A window import none of whose windows the GPU has used for a
minute is let go (its memory unpinned once the work that used it has run)
and imported again if it is wanted again. On NVIDIA's driver under Windows
they are all kept: its import of a window wanted again took 23-57 ms, and
the frame that wanted it waited. `BBHOST_IMPORT_STRADDLE=0` gives a range
across a window's border one import of every window it touches, in place of
theirs, as up to v0.2.41, instead of a small one of its own beside them.
`BBHOST_IMPORT_RETIRE=0` keeps them all, `=1` lets them go on any GPU that
imports by window, `=2` only counts in the log what `=1` would have let go;
`BBHOST_IMPORT_RETIRE_S=<s>` sets the minute. `BBHOST_IMPORT_RETIRE_AT=loads`
lets them go at a load instead (by the same minute, once the loading screen
has been up two seconds), and in play only while the heap they lie in holds
more than 85% of the driver's budget for it, one 16 MiB window at most every
four seconds - the default on a smaller integrated GPU under Linux (the Steam
Deck kit), where a free in play was followed within a second or two by most of
the submissions in play that took 100 ms or more; `anytime`, the default
elsewhere, lets them go in play as they come.

The tables bbhost writes for each draw (the ones its descriptors point at) go
round a ring of 16 MiB, 780 frames or more of the world. Where the game's
memory goes to the GPU as dma-bufs (AMD's GPUs under Linux, a Steam Deck too),
the ring is a memory file's, imported the same way: its pages are pinned once.
Up to v0.2.41 it was 128 MiB of anonymous memory behind a host pointer on
every GPU, and AMD's Linux driver goes over each page of such a buffer at every
submission - half of the submitting thread's time on a Steam Deck - and waits
for the GPU's work when the system moves one of them. `BBHOST_GX_RING_MB=<n>`
sets the size (1 to 128; 112 by default with `BBHOST_RUN_COMMIT` on, where each
thread takes 64 KiB at a time), and `BBHOST_GX_RING_FILE=0` goes back to
anonymous memory. The exit report's `ring at` line counts the laps and the
waits (none expected).

Since v0.2.40 a smaller integrated GPU under Linux (a Steam Deck) also gives
the game's constant buffers homes of their own in system memory by default,
bound by handle instead of looked up on the command processor at each draw:
112 MiB with the ring their copy-backs are captured in ([rendering.md](rendering.md));
since v0.2.42 one under Windows does too, and so does an integrated GPU with
8 GB of video memory or more, in its video memory.
`BBHOST_GXVK_HOMES_APU=0` turns them off, `=1` on; the log's `gxvk homes:` line
says which. (`BBHOST_GXVK_HOMES=0` and `BBHOST_GXVK_BUFFERS=0` together draw a
smaller integrated GPU's frame as before these changes, `BBHOST_GXVK_HOMES=0`
alone one with room.)

Every 1,800 flips (`BBHOST_VRAM_REPORT_FLIPS=<n>` changes it) the log also
says where the video memory goes: `gpu: video memory (MiB)`
gives what the driver counts against its budget, what bbhost's own
allocations hold and the driver's own share; `video memory held` lists what
the game needs now (render targets, textures in use, buffers by owner) and
`video memory caches` what bbhost keeps because the card has room (the
vertex data's mirrors, textures not used for a while, free room in the image
heap), which it gives back when memory runs short. At exit the log gives each
owner's highest. Render targets never go in the textures' blocks, so that a
block of textures can empty and be given back; a texture still takes free
room between the targets before a new block is made
(`BBHOST_HEAP_CLASSES=strict` keeps the two apart; `BBHOST_HEAP_CLASSES=0`
and `BBHOST_HEAP_DRAIN=0` turn the split and the draining off). On a GPU
without sparse binding (AMD, integrated GPUs) the vertex data's mirrors are
made 64 MiB at a time as the game's meshes need them (4 MiB on an
integrated GPU, 1 MiB on one under Windows; `BBHOST_SHADOW_WINDOW_MB` sets
it), rather than a whole gigabyte each (`BBHOST_SHADOW_WINDOWS=0` goes back
to whole ones). On an
integrated GPU, where those mirrors would be the same memory again, the
meshes in the game's own vertex and index buffers are read where they are,
with no copy (`BBHOST_SHADOW_IN_PLACE=0` copies them as before; `=1` reads
them in place on any GPU), and vertex data left in host memory is not copied
for each draw either (`BBHOST_VERTEX_STAGE=1` copies it as on a discrete GPU).
With window imports (the default on a graphics card, and on an integrated GPU
under Windows; `BBHOST_IMPORT_WINDOWS` or `import_windows` under `[gpu]` decide
it; see
[rendering.md](rendering.md)) an integrated GPU's meshes are read in place
too, from their windows, which a thread of their own imports as the game
makes its buffers
(`BBHOST_SHADOW_IN_PLACE_WINDOWS=0` copies them into the mirrors instead, as
window imports did before; `BBHOST_IMPORT_PREFETCH_MESHES=0` imports their
windows at their first draw).
An integrated GPU keeps no reserve, so nothing trims what bbhost keeps in
play there: the textures made ahead of their first bind (most are never
bound), textures not used for a while, free room in the image heap and the
upload staging held from a load on. Three switches give them back, on any GPU;
all three are on by default on an integrated GPU under Windows (a 2048 MiB
budget there), the first also on a graphics card with small video memory
(above) but for NVIDIA's, and off elsewhere:
- `BBHOST_STAGING_RETURN=1` (or `staging_return = true` under `[gpu]`): the
  upload staging goes back down to its floor in play (256 MiB, 128 on an
  integrated GPU under Windows; `BBHOST_STAGING_FLOOR_MB=<n>` sets it), 64 MiB
  every two seconds from 30 s after the latest load (a death or a lamp starts
  the count again).
  The log gives each free's time and flip, and the exit line `given back in
  play` their total.
- `BBHOST_CACHE_BUDGET_MB=<n>` (or `cache_budget_mb = <n>` under `[gpu]`): a
  budget for the video memory bbhost holds. Over it, textures are made at their
  first bind instead of ahead, those not bound for 20 s go, the textures'
  blocks drain sooner and empty blocks go back at once. The exit line `made by
  a bind` counts the textures a bind then had to make itself.
- `BBHOST_HEAP_LEAN=1` (or `heap_lean = true` under `[gpu]`): the image heap
  keeps no spare block in play and drains the textures' blocks sooner.

Where the image heap is lean, it is also compacted once the world has settled
(`BBHOST_HEAP_COMPACT=0` turns that off, `=1` turns it on anywhere): the
emptiest of its 256 MiB blocks is emptied into the others' free room and given
back. Render targets, surfaces the GPU wrote and textures bound in the last 20 s
are copied, the rest let go to be made again if the game asks; only when the
copies fit and still leave room for the largest render target the game makes,
one block at a time, 32 MiB a second, stopped by a load. It takes the place of
the textures' drain; the targets' drain still gives a nearly empty targets'
block back within seconds of an arrival, and the compaction takes what it
leaves. The exit line `made in play` counts the image heap blocks that had to
be made while the game played.

On a graphics card, and on an integrated GPU with 8 GB of
video memory or more, the game's own immutable vertex and index buffers are
bound from copies of their own, made in video memory as they are first
drawn, so the command processor does not look each draw's bytes up; one
that finds no room keeps the mirrors until a later draw finds room for it
(`BBHOST_GXVK_ROOM_RETRY=0` leaves it on the mirrors for good, as before;
`BBHOST_GXVK_BUFFERS=0` goes back to
the mirrors for all of them). On
a smaller integrated GPU (a Steam Deck) and with `BBHOST_TIGHT_MEMORY=1` each
buffer's place in the game's memory is looked up once and kept, with no copy
(`BBHOST_GXVK_IN_PLACE=0` makes copies there, `=1` keeps the place on any
GPU). With small video memory the copies have a
budget - an eighth of the video memory free at the start,
from 256 to 512 MiB (`BBHOST_GXVK_BUFFERS_BUDGET_MB=<n>` sets it on any
card): at the budget a new copy takes the room of copies not drawn for two
seconds, the least recently drawn first, else that draw reads the mirrors;
the copies leave the mirrors' cushion above the reserve alone, and when
video memory falls under it the idle ones go first and an emptied block
goes back to the driver. Without them the mirrors carried the meshes, and
on a 4 GB card a mirror refused room made its draws read their vertices
across the bus. While the copies or the mirrors are refused room on a
graphics card, the image heap gives its idle room back at once: after a
load its blocks hold much free room that the copies cannot use, so the
targets' drain empties the next nearly empty block two seconds after the
last (30 s otherwise), passes over a block holding something it cannot move,
and an emptied block goes back to the driver at once instead of after 10 s
(`BBHOST_HEAP_DRAIN_FOR_COPIES=0` keeps the old pace). Held to a 4 GB card's
budget at 2560x1600, an RTX 4070 drew Old Yharnam at 70 fps uncapped with
the scene's geometry read across the bus for the whole visit; with this it
was back to 102 within seconds of each arrival.

In some arrivals the targets' blocks also hold the surfaces the GPU wrote
while the area loaded, and there the drain used to stop short: the
arrival's render targets made a new block beside the one being emptied, or
took the other blocks' holes so the block's last few targets found none,
or a block was passed over for the GPU-written surfaces in it. So while the
copies are refused room the drain finishes the block it began: what the
other blocks' holes cannot take of a block's last 64 MiB gets video memory
of its own (the block goes back for its 256 MiB), the surfaces the GPU
wrote move with the block however many there are, and a pause the drain
began before the copies were refused is cut short; and the image heap puts
an image in the block being emptied rather than make a new block beside
it, and begins no drain in the first 3 s after a load, while the area makes
its render targets (`BBHOST_HEAP_DRAIN_FINISH=0` keeps the drain as above).
Held to a 4 GB card's budget at 2560x1600, the RTX 4070 was back to full
speed within 2-18 s of every Old Yharnam arrival and 1-6 s at Central
Yharnam; without it one Old Yharnam arrival in three stayed at 70-88 fps
uncapped (the GPU 10-14 ms a flip against 7) for the whole visit.

**Task Manager shows more GPU memory than shadPS4.** Task Manager's GPU
columns for a process count two things: *dedicated GPU memory* is the card's
video memory, *shared GPU memory* is system memory the GPU can reach. bbhost
lets the GPU read the game's own memory where it lies, as the PS4's single
memory does: the game's GPU-visible memory (about 4 GB in the world) is
imported into Vulkan, and Windows counts every imported page as shared GPU
memory, although it is the game's memory, which the process holds either way,
not a second copy. Upload staging (memory the CPU fills for the GPU to copy
from, up to about 0.8 GB) counts there too. shadPS4 copies what the GPU uses
into buffers and images of its own instead, so its shared column stays small.
Measured at the same place (Central Yharnam, 1080p) on one laptop: with its
RTX 3070 Ti Laptop GPU, shadPS4 0.19 showed 2.7 GB dedicated and 0.1 GB
shared, bbhost 3.0 GB dedicated and 4.8 GB shared. On an integrated GPU
Windows counts all of it as shared: on the same laptop's Radeon 680M, with the
whole import a card of its own takes, shadPS4 showed 2.9 GB and bbhost 7.8 GB.
To compare the two, read the dedicated column on a card of its own, or turn
on the Memory counter (F9), which shows bbhost's own count under the FPS
counter: the video memory in use, how much of it is cache that bbhost gives
back when memory runs short, and the shared memory. With window imports
(`import_windows = true` under `[gpu]`, the default on a graphics card and on
an integrated GPU under Windows) only the memory the GPU uses is imported: on that laptop the
shared column fell by about 2.7 GB on the RTX and 2.1 GB on the 680M, at the
cost of waits when a place is first drawn (the log's `imports waited for`).
With them and the rest of an integrated GPU's defaults under Windows (the
memory given back in play and the image heap compacted, above), the 680M at
the first Central Yharnam lamp at 1080p showed 4,594 MiB of shared GPU memory
against shadPS4 0.19's 2,835 MiB; 2,364 MiB of bbhost's are the game's memory
imported for the GPU, which Windows also counts in the process's private
bytes.

**AMD on Linux, no picture.** AMD's kernel driver only imports anonymous
memory, so bbhost passes the game's memory to the GPU through `/dev/udmabuf`.
If that device is not accessible to your user, the log says so; this udev rule
fixes it:

```
# /etc/udev/rules.d/70-udmabuf.rules
KERNEL=="udmabuf", TAG+="uaccess"
```

**The picture freezes or stutters while the sound and the game go on.** The
graphics card is full - a large effect close to the camera is enough on an
older one. The game makes its frames, but the copy that puts each on the
screen, or the display's own work on the card, waits behind them. Up to
v0.2.41 an NVIDIA card with that much to do, or a Radeon of the RX 500 series
under Windows, showed only part of the frames the game had made, three
quarters and less. Since v0.2.42 each frame's copy goes right behind it,
several at a time, and every frame is shown (`BBHOST_PRESENT_COPIES=1`: one at
a time, as before; `BBHOST_PRESENT_LATER=0`: above 60 fps too a picture goes to
the display with its copy, not once the copy has run). And where the display
is late in handing an image back for the next picture, the graphics card waits
for it before it goes on with the game, as it does in most games, which gives
the display its turn on the card: 0.2 seconds for one picture at the most, and
only in play with the game's window in front, not in a loading screen (NVIDIA
under Windows; `BBHOST_PRESENT_CARD_WAIT=0`: never). The log then says
`present: the display has not handed a picture's image back`. Every 300 frames
its `present:` lines count the frames made and never shown (`dropped so far`),
and the `gpu busy:` line says how long after its frame a picture was ready. If
it happens all the same, choose a Frame rate the card can hold or a lower
Resolution with an upscaler, try [Stay borderless](#display-and-frame-rate),
and send the log.

**The picture stops for seconds in fullscreen on Windows.** The game goes on
behind it, but the display stops handing the window its images back; the log's
`slow call: vkWaitForFences ... (the acquired image)` lines say for how long.
The graphics driver can take Borderless, a window that covers the screen, as
exclusive fullscreen and switch into and out of it on its own: try
[Stay borderless](#display-and-frame-rate), which keeps the window a window. A
`window: keyboard focus` line logged while the picture is stopped says how
long the presenter had been waiting by then (`the presenter 2.71 s into
vkWaitForFences, the acquired image`), so the log shows whether switching away
from the game and back ended the stop or came after it.

<a id="amd-on-windows-slower-in-a-window"></a>
**AMD on Windows, in a window.** While the desktop is composited - the game in
a window, its window not in front, Stay borderless on - AMD's driver completes
none of the game's occlusion queries, and the game, getting no answers, would
stop culling hidden geometry. bbhost counts the game's culling tests another
way on that driver (a pipeline-statistics query around each test box, drawn
with a counting stage; the log's `occlusion: real sample counts` line says
`counted by its fragments`), so the game goes on culling there. Measured
headless with a browser in front on a Radeon 8060S - the driver in that state,
with no window of the game's: 90% of the objects it tested were hidden and
left undrawn, where occlusion queries alone answered none
(`BBHOST_OCCLUSION_FRAGMENTS=0` is that way; the log's
`occlusion:` line, every 300 flips, then says `read visible for a query not
available`). A window can still be the slower way to play: the desktop
composites its picture and shares the GPU with it. Borderless with Stay
borderless off, or Fullscreen, gives the game the display to itself (Window
mode in F9 or the setup window; Fullscreen in PC Settings).

**Steam Deck.** Start bbhost from Steam (as a non-Steam game), in Game Mode or
Desktop Mode; otherwise Steam's desktop controls send keys alongside the pad
and every press acts twice. `tools/steamdeck/STEAMDECK.md` has the setup.
The kit's `bbhost-steamdeck.toml` imports the game's memory a window at a time
(`import_windows = true`), which keeps the Deck's host heap at 2.7 GB where the
whole import takes 4.5 GB; to update, copy every file of the new kit over the
old one's, that file included.

## Display and frame rate

The picture keeps its aspect ratio. The settings offer 16:9 sizes from
640x360 to 3840x2160, 16:10 and 4:3 ones and ultrawide resolutions (21:9,
32:9), and the resolution can be changed while playing. On a screen that is
not 16:9 the menus keep their 16:9 place in the middle, and their backgrounds
reach the screen's edges. The game's movies keep their shape, black beside
them.

HUD layout (PC Settings in F9 and the setup window, HUD Layout in the game's
System > PC Settings) says where the HUD sits on such a screen. Centered, the
default, keeps it in the 16:9 middle. Anchored takes it to the screen's edges:
on a wider screen health, stamina, items, bullets and vials go to the left side
and echoes, insight and the area's name to the right; on a 16:10, 4:3 or taller
one what is at the top goes to the top, and boss bars, prompts, picked-up items
and dialogue to the bottom. Names and bars over enemies and players stay where
they are in the world. It changes at once, and at 16:9 both are the same.

bbhost paces the game to the refresh rate of the display its window is on;
`[video] vblank_hz` overrides a display that reports the wrong rate.

Window mode is one of three (the Game page of F9 or of the setup window;
Fullscreen in the game's PC Settings fills the screen):
- Windowed is a window you can move and resize.
- Borderless covers the screen at the desktop's resolution and never changes
  the display's mode, so switching away is instant. On Windows the graphics
  driver may still take it as exclusive fullscreen, switching into and out of
  it on its own.
- Fullscreen takes the display over at the mode nearest the Resolution, which
  can change the screen's resolution.

Stay borderless (the row under Window mode in F9 and the setup window while
Borderless is chosen, Stay Borderless in PC Settings; off by default) keeps
Borderless a window that the driver never makes exclusive fullscreen, frame
generation's swapchain too, and applies at once: try it if the picture freezes
for a few seconds while the game keeps running. Linux and the Steam Deck have
no such setting: there is no exclusive fullscreen to disallow.

A window, or Borderless with Stay borderless on, shares the GPU with the
desktop's compositor: Borderless with Stay borderless off, or Fullscreen, is
the faster way to play
([AMD on Windows, in a window](#amd-on-windows-slower-in-a-window)).

`[video] window_mode` in bbhost.toml is the default: `"Windowed"`,
`"Borderless"` or `"Fullscreen"`. The log's `present: mode` line says which
way each swapchain was made: `exclusive fullscreen disallowed (Stay
borderless)`, or `the driver decides on exclusive fullscreen`.

The frame rate is the game's own speed, and a change applies at once, while
the game runs: 30 is the game as it shipped; 60, 90, 120, 150, 180, 240, 360,
480 and 960 run its logic at that rate; Display-Limited is the display's
refresh rate when the game starts or when it is chosen, to the nearest whole
frame a second (59.94 Hz runs 60), run as that rate - its target, its steps, its code
immediates and frame counts, 1/180 s each on a 180 Hz display, V-Sync on or
off - and 60 when no display says a rate (headless). What counts frames cannot
follow the frame's time, so a rate that moved with it (the Uncapped of earlier
builds) ran those too fast or too slow. With frame generation on (Windows), the
game's own frames are held to half the refresh rate at most and the frames
between them are generated: Display-Limited then runs the game at half the
refresh rate and shows the refresh rate (90 + 90 at 180 Hz), and a listed or
Custom rate above half comes down to it as frame generation turns on.
Custom limit, the tick box beside Frame rate (the setup window's Display card
and F9's alike), runs the game at a number the player types instead, 30 to
960 (45 runs it at 45, converted as the listed rates are); with frame
generation on (Windows), twice as many frames are shown (45 shows 90). The
file keeps it as `frame_cap_custom` and `frame_cap_custom_fps`; a rate picked
from a list (the game's own System menu) unticks it.
Above 30 the game's step is the frame's measured time (at most 1/30 s), and the
places that stepped a fixed 1/30 s a frame - physics, enemy AI, ragdolls,
grass, the camera's easing, momentum, fades - follow it, so the game runs at
the same speed at every rate (`engine/frame_rate.cpp`, from Kyo's FPS++ lists
and yogesh1239's high-FPS fixes). The play time adds each frame's milliseconds
with the fractions kept (the game drops them: its clock ran 4% slow at 60 and
120). The effects - fire and the flicker of its light, blood, magic, every
effect the game's effect manager runs - step in whole 1/60 s above 30 by
default (every frame at 60, every other at 120), so their flicker runs twice
as fast as the game's own at 30; the Effect timing setting, below, has that
and others (the light of the map's lamps and candles blinks as at 30 at every
one of them). The wind
that sways grass and trees moves every frame at 30's pace: the game steps it a
fixed 1/60 s each 1/30 s frame, so above 30 it takes half each frame's step,
and its bend keeps the game's weight of 1/60 (`engine/wind_pace.h`;
`BBHOST_WIND_PACE=0` steps it by the frame's time with a weight of 1/30, twice
30's pace and bend). The wind on cloth - the hunter's coat, rags, hair - is
a random gust the game draws anew whenever the wind's clock moves, thirty a
second at 30 and sixty above it, each half as long and above 60 of uneven
length (one frame or two at 115 fps); above 30 each gust is held for 1/30 s
of game time, the thirty a second the cloth was made with
(`engine/cloth_wind.h`; `BBHOST_CLOTH_WIND=0` leaves the game's sixty,
`BBHOST_CLOTH_WIND_TRACE=1` logs the seeds a second). The frames between whole steps still
run the effects' update, so effects follow what they ride on and are drawn
every frame, but - wherever there are fewer whole steps than frames - with
what the game counts in updates held for the next whole step: a node's
state, its emissions and the definitions its
conditions pick, the controllers, a light's flicker phase, a wobbling
motion's turns and its lag toward what it follows, the random kicks some
effects give their particles
(`decomp/sfx/step_gate.cpp`; `BBHOST_SFX_GATE=0` lets them count, as when
Ebrietas's attacks left sparks that never ended - 1/30 s steps at 60, 1/60 s
steps at 120). The wind's warm-up after a load (the grass and trees settling)
counts whole steps too (`BBHOST_SFX_WIND_WARMUP_HOLD=0` counts frames as
before). How the effects keep time is the Effect timing setting (the Game
page of F9 or of the setup window; it applies
when the game starts):
- 30 fps runs them all on whole 1/30 s steps, the cadence the game has at
  30: above 30 fps they move less smoothly than the rest of the picture.
- 60 fps, the default, steps them in whole 1/60 s at every rate above 30
  (every frame at 60, every other at 120, every third at 180), so what they
  count - the flicker, a wobble's turns, some particles' random kicks, a
  node's states - runs twice as fast as the game's own.
- Frame rate-dependent steps them once a frame (1/120 s at 120, 1/144 s at
  144), with no frames between: what they count runs twice as fast at 60,
  four times at 120.

Smooth, a fourth choice until 2026-11-04, kept 30's whole steps for what the
effects count and moved what they move by each frame's own time - but only in
the effects whose every part had been converted for it, so most effects still
looked like 30 at 60 fps. It is still read from bbhost.toml or
`BBHOST_SFX_STEP` (`smooth`, shown as Custom); a saved Smooth choice reads as
not chosen, the default.

`[video] effect_steps` in bbhost.toml is the setting's default, with the same
choices as `30`, `auto` and `fps`, and three more: `smooth`, a number of steps
a second (`"120"` or `120`, 1 to 960 - below 30 to test them in coarse
steps, `5` a 1/5 s step five times a second; `60` is auto above 30), and
`frame`, which steps them by the frame's time. It decides until a choice is
made in F9 or the setup window: bbhost-options.toml holds Effect timing only
once it has been chosen, so the file's value stays in force, and a later
default reaches whoever never chose. The row shows what will run: a value
none of its three is, from bbhost.toml or `BBHOST_SFX_STEP`, as a fourth entry
(Custom: 5 (bbhost.toml)). With smooth and 30 the wind's grass and
trees step in whole 1/30 s too (every other value leaves the wind on the
frame's time). A value the frame rate code cannot read runs the default.
`BBHOST_SFX_STEP` overrides the setting and the file with the same values,
and `BBHOST_SFX_SMOOTH=0|1` turns the smooth steps off or on for a test run.
The log's `frame rate: effect timing ...` line names the timing that runs
and what decided it. An
effect's emissions - the particles and children its nodes make - follow a
clock of their own (`[video] effect_emission`, `BBHOST_SFX_EMISSION`): with
`60`, the default, they come as the game's effects make them at 60 updates a
second, every 1/60 s of the node's time at every frame rate, 30 included -
with the smooth steps each on the frame its time falls in (a node's children
on its whole steps' frames), otherwise on the whole step's frame; the rest of
what the effects count keeps their whole steps. Most of the game's emitters (8,421 of its 15,330 CPU particle
records) ask for an emission every 1/60 s, and an update makes at most one,
so at 30 updates a second the game makes half of them - the PS4's look,
which `effect_emission = 30` keeps (`decomp/sfx/node_emit.cpp`). The torches,
braziers and candles' own light (each GX light's blink) begins its cycles on
whole 1/30 s of game time, holding the light's high on the frames between, so
the lights blink as fast as at 30 at every Effect timing
(`decomp/gx/blink.cpp`; `BBHOST_BLINK_HOLD=0` begins them on any frame, 5-7%
faster above 30). Above 60
the game paces itself and its frames are shown as they come, so 90
on a 60 Hz display shows 60 of them a second; a rate the machine cannot hold
runs slower than real time in the few places that count frames.
The follow camera runs the game's own values at every frame rate, converted
to each frame's length, so above 30 it moves as it does at 30.
`BBHOST_CAMERA_TUNING=fps++` runs Kyo's 60 FPS++ camera retune instead.
A move - a step, a roll, an attack - takes a character as far as it does at
30: the game weighs a move's motion as it fades in by the fade at each frame's
end, so the shorter the frames, the less of it they gave (a step back 1.6%
short at 60, 2.5% at 120); the motion is weighed by 30 fps frames instead, the
pose as before (`decomp/chr/move_blend.cpp`; `BBHOST_MOVE_BLEND_STEP=0` for the
game's own).
An area's lights keep the angles its file gives them: the game makes them of
the lights' directions again every frame, so a light near the vertical crept
on to it, the faster the more frames, and one straight up or down lost its
direction and went out on processors that round its length below 1, Intel's
among them (`engine/light_angles.h`; `BBHOST_LIGHT_ANGLES=0` for the game's
own).

What the frame rate would otherwise set once, for the rate chosen at start,
follows each frame's real length instead at every converted rate - so a rate
the machine cannot hold (a 960 cap at 115 frames a second had these wrong by
eight times), a variable refresh rate or a dip keeps them at the game's pace:
- the replay ghosts (bloodstains and other players' ghosts) take their
  samples and move by game time, 3 samples a game second as recorded
  (`BBHOST_REPLAY_STEP=0` for the rate's frames);
- the local player's character sync sends 6 packets a second as at 30, which
  other players see (`BBHOST_CHR_SYNC_STEP=0`);
- the player's last safe place, where a saved game continues, is as far back
  as at 30, 0.13 to 0.17 s: the game keeps it five frames back
  (`BBHOST_SAFE_PLACE_STEP=0`);
- a ragdoll's bodies follow its animation by each frame's step
  (`BBHOST_RAGDOLL_STEP=0` for the rate's step);
- YEBIS's eye adaptation and afterimage follow each frame's length
  (`BBHOST_YEBIS_STEP=0`);
- the sound thread runs a pass for each frame's sound requests, woken as the
  frame's work ends, the game's own sleep the longest it waits
  (`BBHOST_SOUND_WAKE=0` for the rate's period);
- the user-service event poll keeps the game's 33 ms (`BBHOST_USER_POLL=0`).

Frame timing (F9's Frame rate section and the setup window, below Frame
rate; it changes at once) decides what a frame that misses the frame rate
does to the game's time. Delta time, the default, moves the game by the
frame's own length, so it keeps real time and a slow frame skips ahead.
Fixed timestep moves it one frame of the frame rate whatever the frame took
(`engine/frame_rate.cpp` each_frame, as the test switch
`BBHOST_TEST_STEP_FPS` does), so on a PC that cannot hold its rate the game
plays in slow motion during a heavy moment instead of skipping. With
Display-Limited (no rate of its own) it runs as Delta time, and with other
players in your world (a cooperator or an invader: their characters here, or
the session's other members) the game keeps real time, so every game in a
session runs at the same speed (`engine/frame_timing.h`). At a Frame rate of
60 or below the game's frames also keep to the display's refresh rate (its
flips land on the display's refreshes, `hle/video.cpp`): above it - 60 on a
50 Hz panel - Fixed timestep plays at refresh/rate speed for good (0.83 there;
a 59.94 Hz panel's 0.999 does not show), so keep Frame rate at or under the
refresh. Above 60 the game paces itself and the presenter drops what the
display cannot show, so V-Sync changes nothing there. It does not make a frame
cheaper: the GPU draws the same picture.

Effects shading (below Effect timing; it changes at once): Half shades the
effects' billboards - smoke, dust, glow and fire, the blended patches of one
control point that the game expands into quads by tessellation, the same draws
TAA's particle mask finds - once for each 2x2 block of pixels, through
`VK_KHR_fragment_shading_rate`'s pipeline rate set per draw with the pipeline
libraries' other per-draw state (`src/host/render.cpp`). Depth, blending and
edges stay per pixel. At the Abhorrent Beast one such pixel shader shaded 1 to
10 screens of pixels a frame, most of the GPU time its attacks add
(2026-12-19). A GPU without the extension's pipeline rate, or a start without
pipeline libraries, runs Full (the log's `gpu: variable-rate shading` line
says which); a pixel shader that writes depth or stencil, or uses the sample
mask, keeps a full rate unless the driver allows coarse shading with it. `BBHOST_VRS=0` turns the extension off.

Distant characters (F9's Detail section, below Model detail; it changes at
once) decides how often the characters past the nearest ten move. The game
moves the ten nearest every frame and the others every second frame, by a step
twice as long, if they are on the screen or among the nearest twenty; what is
farther and behind the camera moves every fifth. So where more than ten are
about - seven more in the Nightmare of Mensis from its north path - the farther
ones move at half the frame rate beside near ones that move smoothly. Every
frame, the default, moves them all as the game moves the near ones
(`engine/chr_rate.h`: a number among the game's own settings for its
characters, put out of reach); what is behind the camera keeps its fifth. On a
Steam Deck those seven cost the main loop half a millisecond a frame and an
uncapped frame rate about 1%; three more in Central Yharnam cost nothing to
measure. While another player is in your world the game's own way stays: the
order a session's characters are sent in goes by the same number.
`BBHOST_DISTANT_CHARACTERS=0` or `=1` stands in for the setting for a run; the
log's `characters:` line says which way it is.

The native frame clock (Native frame clock under F9's Frame rate, or the same
switch on the setup window's Game page; on by default, and it applies when the
game starts) decides two things beside that list:
- a loading screen's frames, which run as fast as the PC makes them, count as
  the frames they are; with it off, the values that follow the frame's seconds
  take at least one frame of the frame rate there;
- what the list counts by game time is in place at the game's own 30 as well,
  where it changes nothing, so a game started at 30 follows a higher frame
  rate in full as soon as you choose it; with it off, the ghosts, the
  character sync, the ragdolls and the moves follow each frame from the next
  start only.

`[video] frame_clock = false` in bbhost.toml makes Off the default (what F9 or
the setup window saves wins over it, as with `fps_cap`), and
`BBHOST_FRAME_CLOCK=1` or `=0` overrides both for a run; the log's `frame rate:
the frame clock is on (...)` line, or `is off (...)`, names what decided.
`BBHOST_SOUND_CENSUS=1` (a test
switch, at any rate) counts the sound thread's passes against the frames in
the 300-flip report: how many frames began between one pass and the next.

`BBHOST_GAME_FPS=30|60|...|960|0` overrides the setting for a run (any rate
from 30 to 960, 0 is Display-Limited; the saved setting, applied as a window
opens, leaves it), `BBHOST_UNCAPPED_FPS=N` sets Display-Limited's rate (30-960) whatever
the display says, `BBHOST_TEST_REFRESH_HZ=<hz>` (a test switch, 20-1000) makes every refresh rate asked read
that rate - the desktop's and the window's display's - so Display-Limited, frame generation's half-refresh
limit and the flip clock run as on such a monitor (an RDP session's display says 32 Hz), and `BBHOST_FRAME_RATE_LOG=1` logs once a second the frame time the
game steps by and values written from it. `BBHOST_TEST_FPS_SWING` (a test
switch, at the converted rates) moves the target while the game runs:
`square:LO:HI:S` alternates LO and HI fps every S seconds, `random:LO:HI:S` picks
a new rate in that range every S seconds, `jitter:LO:HI` every frame, and
`sine:LO:HI:S` sweeps it - one process at two rates, or at one that never holds
still, as a variable-refresh display or a busy scene makes it.
`BBHOST_FIXED_TICK=<address>:<bytes>[,...]` (a test switch, same rates) runs
a game function as a 30 Hz tick - once every other frame at 60, and so on, with
the remainder carried - for logic that counts frames (`engine/frame_tick.h`). `BBHOST_SFX_SIM_FPS=N`
(a test switch, 30-1000, with any effect timing but frame) lays out the effects'
whole steps as at N fps whatever the frame's time - the carry grows 1/N a
frame - so a renderer far below N (lavapipe) runs the cadence N has, 1/30, 0,
1/30, 0 ... at 60 with whole 1/30 s steps; the rest of the game keeps the
frame's time (1/30 s a frame below 30 fps), so the effects run N/30 times
slower than it. `BBHOST_SIM_FRAME_TIME=1` (a test switch, same rates) does
the same for the whole game: each frame counts as its target's length (1/60 at
60, the swing's when `BBHOST_TEST_FPS_SWING` moves it), so every clock the game
steps by - the task step, physics, the effects' schedule, the wind - advances
as at that rate however long the frame took, and a slow renderer runs the
game in slow motion at the rate's steps. The start of the log says which rate
runs and how many values and code sites were converted (`frame rate:` lines),
and names any site whose bytes were not the expected ones (that rate is then
refused: a rate other than 60 falls back to 60).
A frame goes to the screen as soon as the game has finished it; only its flip,
which the game paces itself on, waits for the next tick of that clock. The game
keeps two flips queued, and showing each frame at the tick that completed it
held every frame two refreshes behind (`BBHOST_PRESENT_ON_ARRIVAL=0` brings that
back, to compare). Every 300 flips the log's `pacing:` line says how late the
clock's ticks woke and how long flips took from queued to shown and to
completed.
After a load the game can come back with its frames ready just after the tick
its wait for a flip would have met: the wait then never blocks, and its frames
follow its own timing instead of the display's, unevenly against the refresh
(at 30 it then hands over its whole frame just before each flip, which the
command processor records 8-12 ms later). The flip keeper puts it back on the
tick: once the game has asked for its flip late three frames in a row at its
pace, one flip completes a tick or a few later, at most once in 300 ticks.
`BBHOST_FLIP_KEEPER=2` (the default) runs it at every cap that is the display's
rate or a half or a third of it (60 or 30 on a 60 Hz display, 30 on a 90 Hz one,
40 on a 40 Hz one), `=1` only at 60 on a 60 Hz display, and `=0` turns it off.
On the tick a finished frame waits for its flip; with a fast GPU, frames off the
tick reached the screen up to ~18 ms sooner, at uneven frame times.
`BBHOST_FLIP_TIMELINE=1` logs each flip's timeline: when the game called it
against the clock, how much of its frame came just before, and when the command
processor had it. `=2` adds each frame's latency: when its submissions came, when
the game's main loop began it and last read the pad, and when the GPU had run it.
A flip completes - and what the frame used goes back to the game - only once
the GPU has rendered that frame: on the console a flip is the GPU reaching it,
and the game writes the next frames' data over what a completed frame read. A
loading screen's flips, and those above 60, do not wait for the
clock, so they complete as soon as their frame has rendered; the log says how
many of a loading screen's flips waited (`video: the loading screen's ...
flips`). `BBHOST_FLIP_AFTER_GPU=0` completes a flip once the frame is recorded,
as before: the game could then run several frames ahead of the GPU after a
loading screen and overwrite what it had not read yet, which could hold the
GPU for minutes.

## Loading screens

What keeps them short, all of it on unless you turn it off:

- The screen ends when the area is ready. After a death or a lamp's travel the
  game would keep it up for 12 seconds at least (`[loading] quick_reentry`).
- Its frames run as fast as the PC makes them, whatever the frame rate you play
  at: the game's loaders take their steps by the frame (`BBHOST_FAST_LOADING=0`:
  at your frame rate).
- The game's packed files are unpacked by bbhost's own code, in about half the
  time the game's zlib takes ([decomp](decomp.md#packed-files-srcdecompfiles);
  `BBHOST_DECOMP_OFF=sub_2a19910`: the game's).
- All three of the game's unpacking threads work on it. The game lets two work,
  another pair on a loading screen than in play (`BBHOST_LOADING_UNPACKERS=2`:
  two; `[streaming] all_post_processors` is the same for play, and off).
- It goes through all of a map's parts in one frame. The game looks at 20 of
  them a frame, which in play spreads the work of a street coming up; on a
  loading screen that is only waiting, 150 frames a round in Cathedral Ward
  (`BBHOST_LOADING_PARTS=20`: 20 there too).
- A new area's files are asked for three frames after the last of an old one is
  gone. The game waits 0.1 s there, which is three frames at its own 30 a second
  and 15 to 30 of a loading screen's (`BBHOST_LOADING_WAIT=100`: 100 ms).
- On Windows the game's files are opened by threads of their own, up to sixteen
  at a time, and read once ahead of the game. The system's virus scanner looks
  through a file as it is opened, and it does so anew after each update of its
  signatures, several times a day; the game opens its files one after another
  and would wait for each. On a laptop the first visit to a place after such an
  update took two to three times as long as the second, and takes a tenth
  longer now (`BBHOST_OPEN_AHEAD=0`: each file opened by the game's own call).
  On Linux, which has no such scanner, that is how it is done, and the system is
  asked to read each file ahead (`BBHOST_OPEN_AHEAD=1`: the threads there too).

A load whose shaders are not built yet waits for them, up to 10 seconds
([rendering](rendering.md)): the world's first frames would stutter otherwise.

The log has a line for each load:

```
loading: 1.36 s (flips 6058-6327, 194 of them not shown); 655 files opened in 0.02 s (behind it, 0.06 ms each), 585 MiB read in 0.16; 2414 packed files, 575 MiB to 1191 in 2.13 s of their threads
```

The files' times are what the game's threads spent in its calls, and "behind it"
is what an open took the threads that make it: some 5 ms each, and the virus
scanner is looking through the files. The last number is the time the unpacking
threads were at work, added up. Close to three times the load's length means
they were busy all the time; much less, that they waited: for the drive the game
lies on, most often on an area's first visit, or for the game's main thread to
take in what they had made.

## Upscaling

PC Settings > Upscaling (F9, the setup window's PC Settings page, or System > PC
Upscaling in the game) runs one of these in place of the game's own
anti-aliasing. Whatever the choice, Off included, a Resolution below the
window's draws only the 3D at it: the game, its post effects, the HUD and the
menus stay at the window's size (with Off the game's own copy of the 3D into
its post chain stretches it up). With Off that costs some GPU time on a large
window - the post effects and the HUD are drawn at its size: about 6% uncapped
on a 2560x1600 laptop screen at a 1920x1080 Resolution.
`set BBHOST_RENDER_SCALE=0` in run-bbhost.bat (`BBHOST_RENDER_SCALE=0` before
the command on Linux) goes back to the way before v0.2.35: with Off, the whole
picture drawn at the Resolution and stretched to the window.

| Choice | Where it runs |
|---|---|
| TAA | bbhost's own temporal anti-aliasing: any GPU, Windows and Linux, the 3D at the Resolution - one below the window keeps the game and its HUD at the window's size, as DLSS and FSR do |
| DLSS | NVIDIA RTX cards, on Windows and on Linux: DLAA, Quality, Balanced or Performance (the 3D at the full Resolution, two thirds, about 59% or half each way) and its model (DLSS preset K, J, L or M) |
| FSR 3 | AMD FidelityFX FSR 3.1.6, any GPU, on Windows and Linux (the Steam Deck included): Native AA, Quality, Balanced or Performance |
| FSR 4 | AMD's newest, on Windows and Linux (the Steam Deck included), where an AMD GPU and its driver run it (FSR 3 elsewhere) |

On Linux FSR 4 is AMD's own code from its Windows DLLs, `amd_fidelityfx_loader_vk.dll`
and `amd_fidelityfx_upscaler_vk.dll` beside bbhost, run inside bbhost by a small
loader (`src/host/pe_loader.h`) without Wine: AMD publishes FSR 4 for Vulkan in no
other form. They are loaded on an AMD GPU only. AMD's code picks the network for
the GPU by its family - a small one for the Steam Deck and RDNA 3.5, larger ones for RDNA 2, 3
and 4 - and offers none for the rest, where choosing FSR 4 runs FSR 3; so it does
if FSR 4 fails while playing. The log's `upscaler: FSR 4` line says which it is.
`linux_fsr4 = false` under `[upscaler]` in bbhost.toml, or `BBHOST_LINUX_FSR4=0`,
keeps the DLLs from being loaded at all.

Frame generation (AMD FidelityFX) runs on Windows only. Turning it on or
off, or changing V-Sync while it is on, makes AMD's swapchain again: the
picture stops for about a fifth of a second. Changes made in quick
succession are applied once they have stood 0.4 s, and a swapchain just made
presents 10 frames before it can be ended (2 s at most). Ended a frame or
two after its making, it twice never came back (the game frozen), and a
swapchain that failed to be made after a quick change crashed the game; one
that fails now is made again at the next frame (Kyo, 2026-12-18; windowed
runs toggling V-Sync and frame generation every second, 260 changes, came
through clean). The generated frame is made on a queue of the GPU's
compute-only family, beside the next real frame's work: on the graphics
family's queue it waited behind that frame, and whenever the frame was heavy
the picture before it stayed up a whole real frame and the next ones were
squeezed into single refreshes. At 60 + 60 on a 180 Hz VRR display
(Radeon 8060S, windowed, PresentMon, two runs each): pictures more than 2 ms
off their 8.3 ms 12-19% before, 3.3-3.5% after (120 without frame generation:
2.7%), the 99th percentile 17.7-17.8 ms before, 9.9-10.1 after, the GPU busy
79% before, 65% after. `BBHOST_FG_COMPUTE_QUEUE=0` puts it back on the
graphics family.

AMD takes the HUD out of the two frames it works from with a picture bbhost
hands it, the frame without its HUD. That picture is taken at the HUD's first
draw, in the frame's order, however many threads record the frame; every 600
frames the log says how many were (`framegen: the last 600 frames' HUD-less
pictures`), and a frame without one can show as a dark flash.
`BBHOST_FG_HUD_ORDER=0` judges each draw as it is recorded, as before. Three
images at the window's size take turns holding it, so that a picture AMD still
reads is not written over: `BBHOST_FG_HUDLESS_IMAGES=1` to `4` sets how many
(each takes 33 MB of video memory at 3840x2160, 66 MB in HDR). The 3D's depth
and motion, which AMD works from, are each frame's own too: they are kept for
three frames and handed to AMD as the frame is presented (33 MB more video
memory at a Resolution of 1920x1080, 133 MB at 3840x2160). They used to be
handed over as the frame was drawn. With the next frame already begun, a
generated frame could then be made with that one's depth and motion, and AMD's
runtime could free what the graphics card was still using, which can end in a
lost graphics card just as generation comes on. And the first generated frame
after generation comes back on - after a load, a menu, a switch back to the
window - starts from nothing rather than from the picture before
(`BBHOST_FG_RESET=0`: as before).

Sharpness sharpens what TAA, FSR or DLSS gives, and leaves the particles -
snow, ash, sparks - as they are: a small bright dot came out about twice as
bright at 50%, on other pixels every frame, so the effects flickered
(`BBHOST_SHARPEN_PARTICLES=1` sharpens them too). After a loading screen, or a
menu with no 3D behind it, TAA, FSR and DLSS start again at the new place's
first frame (`BBHOST_UPSCALE_GAP_RESET=0`: from the last frame before it).

While one of them runs, the game's own Anti-aliasing pass is off: it came after
their picture and only softened it again.

Character motion (PC Settings, or System > PC Upscaling in the game) is how the
upscalers and frame generation follow the hunter, enemies and other moving
characters; the camera's own motion always comes from the depth. It matters
only while TAA, FSR, DLSS or frame generation runs, and F9 and the setup
window show it then:

| Choice | What it does |
|---|---|
| Precise (the default) | Draws each character a second time into the motion, with its own position this frame and the last: clean edges and no trail behind a running character, for about 1% of the frame rate at 4K, on any GPU |
| Off | Takes the game's motion blur map alone (half the render resolution, or HD motion blur's size): a little faster, with softer edges and a faint trail behind running characters |

Turn it off if your GPU or driver has trouble with Precise, or for the last
bit of speed on a weak GPU. On the Steam Deck with FSR 3 Quality, Off saves
0.2-0.4 ms of the GPU's frame, more with more characters on screen: 1-2.5% of
the frame rate where the GPU sets it, and no change in the frame rate or the
power drawn at 30 fps. An options file from an earlier version that says
`char_motion = "Velocity map"` (Off's name until v0.2.32) reads as Off.

A plugin can take the anti-aliasing over (plugin API 27, see
[plugins.md](plugins.md)): while it is on, TAA, FSR and DLSS stay off, the
Upscaling row names it, and your choice applies again once the plugin is off.

On Windows the package carries the upscalers' files beside `bbhost.exe`:
Numity1504's Upscaler Bridge (`upscaler_bridge.dll`), which bbhost calls them
through, NVIDIA's `nvngx_dlss.dll` and AMD's FidelityFX DLLs.

On Linux, FSR 3 runs through `libbbhost_fidelityfx_vk.so` beside the binary,
bbhost's own build of AMD's FidelityFX SDK v2.4.0 source (MIT) - its API, its
Vulkan backend and FSR 3 - the same SDK release as the Windows package's
DLLs, so both run FSR 3.1.6. The Linux package and the Steam Deck kit carry
it; bbhost loads it from its own folder at start, and the log's `upscaler:`
lines say whether it runs (`FSR available: 3.1.6`) or why not. It needs a
Vulkan 1.1 GPU with subgroup quad operations in compute shaders, which every
current driver has.

AMD's library chooses the memory of the pictures it works on by itself: the
last type in the driver's list that lies on the GPU and that the processor does
not see. Mesa's driver for AMD's GPUs, the Steam Deck's, ends that list with
the types the GPU does not cache, and in those FSR ran slower than it needs
to. Since v0.3.2 bbhost leaves these types out of what the library is told
(`host/ffx_memory.h`). On a Steam Deck, at 1280x800, FSR 3 takes 3.5 ms of the
GPU's frame at Native AA where it took 6.6, 2.9 at Quality where it took 4.0
and 2.5 at Performance where it took 3.1. The log says
`upscaler: AMD's library is kept out of the memory this GPU does not cache`,
and `BBHOST_FFX_UNCACHED=1` leaves the choice to the library again.

On Linux, DLSS needs an NVIDIA RTX card with NVIDIA's own driver, a recent
one (the driver brings NVIDIA's NGX, which runs DLSS; Nouveau and NVK cannot).
The Linux package carries `libbbhost_ngx_bridge.so`, bbhost's NGX bridge (the
Upscaler Bridge's API over NVIDIA's NGX, MIT), and NVIDIA's DLSS runtime,
`libnvidia-ngx-dlss.so.310.9.16`, beside the binary; bbhost loads the bridge
from its own folder at start. On any other GPU the Upscaling list offers no
DLSS, and the log's `upscaler:` lines say why. The Steam Deck kit carries
neither file (the Deck's GPU is AMD's).

`BBHOST_UPSCALE=dlss|taa|fsr|fsr3` picks the method for a run over the
setting, and `BBHOST_UPSCALER=0` loads no bridge or FidelityFX library at all. On Linux,
`BBHOST_NGX_LOG=1` (2: verbose) has NVIDIA's NGX log into bbhost's log, and
into its own files in `ngx/` in the settings folder.

## Online

bbhost implements the PlayStation Network calls the game makes against a
private server, so co-op, invasions, messages and bloodstains work between
bbhost players. The setup window picks the server and links an account; see
[online.md](online.md).

## The debug menu

The developers' debug menu is still in the game, switched off. The **Debug
Menu** plugin restores it (the community's "Restore Debug Menu" patch by
Whitehawkx and auser1337): turn it on in the setup window's Plugins tab and
start the game again. The `` ` `` key then opens and closes the menu (Key
Bindings can move it). While it is open the character stands still; the arrows
move, Enter opens an entry and Backspace goes back. Its text is in English; the
plugin's **Menu text** setting brings back the developers' Japanese.

The English is `plugins/debug_menu/strings_en.tsv`: each string's address in the
1.09 eboot, a hash of the game's text there, and the English - no game text.
`tools/debug_menu_strings.py list` shows the Japanese beside it from your own
eboot, `missing` what has no English yet, and `check` tests every row (the
hash, the printf conversions, the font). Corrections are welcome as pull
requests. A few strings keep the developers' text because the game looks them
up by name - the names the character scripts call the game's functions by, for
one - and `check` refuses a row for any of them.

The menu draws with a debug font the game does not ship. The plugin makes one
from the public-domain X11 fonts k14 and 7x14, so nothing has to be
downloaded. A `DbgFont14h.ccm` and `.tpf` of your own in the mods folder
(`<mods>/dvdroot_ps4/adhoc/font/`; [modding.md](modding.md)) are used instead -
`tools/build_debug_assets.sh` puts the community "Debug Menu Restoration"
package's original font there.

**Playing online:** the menu can hand out items and change the rules, so
sessions with the plugin on keep their messages, bloodstains and statistics
apart from other players'. Using it to cheat against other players - in their
worlds, in invasions or on the leaderboards - gets an account banned. Trying it
out online with friends is fine.
