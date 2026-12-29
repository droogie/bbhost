# Rendering

## The problem

Bloodborne's renderer was written for the PS4's GPU, an AMD GCN part. The game
draws through FromSoftware's graphics layer, GX, which sits on Sony's Gnm
library: GX turns the engine's draws into PM4 command buffers - the packet
format the GPU's command processor reads - and the game ships its shaders as
GCN machine code. A PC has neither a GCN command processor nor a way to run
GCN shaders directly.

An emulator would answer this at the lowest level: decode every packet,
keep the GPU's registers, and reconstruct each draw from them. bbhost started
there and is moving up a level, to where the engine's intent is still visible.
Dark Souls III on PC, built on the same engine, puts Direct3D 11 under the
same GX layer; bbhost does the equivalent with Vulkan.

## How a frame is drawn today

**GX hooks.** bbhost hooks GX's draw, dispatch, resource-creation and state
methods. When the game draws, bbhost records the draw's inputs from the
engine's own objects - its shaders, vertex layout, state descriptions,
textures and constant buffers - and leaves a small token in the command
buffer. When the command processor reaches the token, the draw is built from
those inputs. No packet is decoded and no register file is consulted for a
draw. The draw's resource records travel packed - each stage's header and
only the slots it sets, a few hundred bytes - and the command processor
unpacks them into a set of its own and reads them ahead in one run, without
first reading each stage's header (`BBHOST_GX_PACKED_RECORDS=0`: the whole
sparse set, as at 30 and 60 before 2026-12-18). Packing costs the GX threads
some CPU and saves the command processor more: uncapped on a Radeon 8060S at
Central Yharnam 123 fps against 114, and at a 60 cap the command processor
45% of a core against 52%, all threads 150% against 160%.

**Compute dispatches** are tokens too. A dispatch through GX's compute
commit - the GPU particles, the tone-map and depth-of-field look-up tables -
takes its compute stage from the engine's objects at the call, as a draw does:
the compute shader, its views, UAVs, samplers and constant buffers, from which
the command processor builds the shader's user data, tables included - and,
for the particles, each UAV's hidden counter: its word and the initial count
the game set, as D3D11's `pUAVInitialCounts`. YEBIS's
passes are built from YEBIS's own state, as its draws are, and need no constant
engine; GX's own resource passes take the user data
their writers set. The command processor keeps no register file and runs no
dispatch or draw packet: a dispatch the hooks did not take is counted by
reason on the exit report (none at the 12 places), and a packet a range still
carries is counted as not run.

**The command processor.** bbhost no longer walks the game's command
buffers: it runs the packets it acts on in them, handed over as their host
lists hold them (below), mostly to take the tokens in their order. What else it does is the
completions the game waits on - the labels GX's block pools, its command arena,
Map and its queries' results, YEBIS's flush counter and Scaleform's fences are
written with, which it records on the GPU's timeline - and a few waits outside
GX (YEBIS's own drains, the flip's). No constant engine runs: the game's
constant-engine buffers only write constant RAM that no dump reads, and are
dropped. GX's pipeline drains are barrier tokens with no label and no wait,
and nothing is done at one: the renderer orders the GPU's work itself, what a
token writes to memory with it. A packet of any other kind - a draw or a
dispatch, data written inline, moved or filled by the command processor,
predication - is counted as not run and logged; a run through every map (375
million draws) had none.
Occlusion queries are tokens from GX's Begin and End, measured by the
renderer's own queries. The packets nothing on the host reads - the cache
flushes, the context registers, the shader prefetches, the compute stage's
registers (a dispatch token carries them, and a fallback writes them before
its packet), the counter steps between the constant and draw engines - are
not written at all (`BBHOST_CP_DEAD_PACKETS`). The constant engine's wait is:
the game writes a NOP over it when a draw leaves the engine unused, so a
writer whose packet its caller rewinds over or edits cannot write nothing. Clears and copies come as tokens from GX's own
calls: a clear names its view, and is made as the next pass's load op, or as a
transfer clear when something reads the image first. A resource that has no
image yet - nothing has drawn into it or read it - keeps its clears, and its
first use makes the image by them; what is cleared and never used, as most of
YEBIS's targets are, gets none, and its clears go with it. YEBIS's clears of its
targets come the same way, the target's words and the colour in the token
itself; the game fills those targets with a compute shader
(it still runs where a token finds no room), whose stores went to a texture over the
target's memory: a dispatch a frame, and a target already drawn kept its old
picture. No clear is made by an address any more: one whose view the host cannot
make an image of is left out, and the log and the exit report say so. (None was
in a run through the whole game.)

**Host command lists.** What the command processor acts on in those buffers -
the tokens, labels and waits, which our versions of Gnm's packet writers write -
is recorded as it is written, a list per chunk of command buffer, so that a
submitted range reaches the command processor as its list's packets instead
of all its bytes.

**Programs.** A range handed over as its list's packets runs as a program,
each packet once and in order through the command processor's handlers, with
no header read - as a GX list's spans do ([stage 4b.5](list-resolve.md)); an
indirect buffer's callee is taken from its own list where the call is met; a
range with no list that holds only NOPs of no token (Scaleform's once-a-frame
marker, alone in its buffer) is handed over as nothing; and a constant-engine
buffer that does nothing outside the constant engine (the game's: NOPs and a
constant-RAM write no dump reads) is dropped. What has no program - a range
with no list and more than NOPs in it, a list that filled up, a packet past
its range's end, memory not mapped; a callee the same; a constant-engine
buffer that does more; a constant-RAM dump in the draw engine's stream - is
counted by kind and why, the first of each kind is logged with its first
dwords, and none of it runs: nothing else is left to run it. The exit
report's `cp programs` line counts what ran and what did not; on every device
in the v0.2.40 gate's runs the second was none (32 million ranges on an RTX
4070, 15 million on a laptop's RTX 3070 Ti and Radeon 680M, 12 million on a
Steam Deck).

**Labels.** A submission carries its labels, and a thread of the host's,
`bb-labels`, writes them into guest memory in the order the command processor
made them once the timeline semaphore says the submission has run: the order is
the queue's, and a label's memory needs no import. A submission counts as
completed for the rest of bbhost only once its labels are in memory, and the
command arena's acquire, waiting for a chunk, looks again as each label lands.
The game's occlusion counts land the same way, ahead of the labels: the GPU
leaves each query's running total in a buffer of bbhost's, and the host writes
it into the game's query block, a begin clearing the block as it lands. So no
query needs its block imported or a copy on the GPU to clear it, which ended the
render pass at every begin, and the culling tests are drawn in one pass. The
thread waits in the driver, or polls on Windows (`BBHOST_LABEL_WAIT`), where
NVIDIA's driver holds its lock through that wait. Before v0.3.0 the GPU could
write the labels itself, as fills at the end of their submission's command
buffer (on Windows by default until v0.2.41); it was as fast on a Radeon 8060S,
a Radeon 680M and a GeForce RTX 3070 Ti Laptop GPU. On the 8060S a 100-s run
wrote 2.5 million labels from 146,000 submissions, each 5.4-5.6 ms after its
submit (p99 7.4 ms). A label meant for a command buffer the game has begun
writing again since the label's submission - YEBIS cycles two command buffers
and reuses one without waiting for the GPU, so a GPU running behind lands the
old round's fences on the new round's packets - is counted and not written: what
it was written for is gone (`BBHOST_LABEL_REUSED_DROP=0` writes it anyway). A
fill the GPU came to late could not be left out: a few to 150 of them went into
the new round's packets in five of eight players' runs on Windows, just after an
area's or a setting's new textures were made. The chunk rounds this needs come
from the host command lists, and the exit report counts what was found (and the
CP what it lost: a wait no value could pass, a token without its magic).

**Host completions** (`BBHOST_GX_HOST_COMPLETIONS`, on by default; `=0`
writes the game's labels as before). GX's upload heap hands a block out again
only once the work that used it has run: its four release writers push the
block's record on a list and had the GPU write a label of 4 into the record
behind that work -
2.5 million of a 12-place tour's 4.4 million labels. Nothing on the GPU reads
it, and on the CPU only the heap's reclaim walk, which is ours and which all
three of the game's callers reach. With `=1` the release writes a token in the
label's place; the command processor queues the record with the submission the
work before the token is recorded into, and the reclaim, before each walk,
stores the 4 of every record whose submission has run - reading the timeline's
value, never waiting on it. No label is recorded, landed or filled into the
game's memory by the GPU for them. `=2` writes both, and the command
processor checks release by release that the token's submission is the label's
(a label lands one submission later when another thread submits the recording
between the token and the label). In every mode each token's submission is
also checked against the one the command processor recorded its last work
before the token into - its draws, its splices of the pool's work, its copies
and the deferred writes that land at that submission's end: a token due before
that would store a completion ahead of the work it stands behind. The exit
report counts both; the second must stay 0.
GX's command arena frees its chunks the same way (`BBHOST_GX_ARENA_COMPLETIONS`,
on by default too):
a retirement marks the chunk's last qword 2 and had the GPU write 0 onto it
behind the work before; with `=1` it writes a token, and the arena's acquire -
ours - stores the 0 of every chunk whose submission has run before it scans,
once that submission's labels are in memory, so no label into a chunk lands
after the chunk is handed out again.
Every host completion is guarded: it is stored only into a word that still
holds 2 - a block's record released and waiting for its 4, a chunk's marker
retired and waiting for its 0. One that finds anything else (a record the
heap has freed and handed out again, a chunk in use again) leaves the word
alone; the exit report counts them beside the strict check's (they must stay
0), and the first few are logged with the record's last events (the block pool's check below).

**The block pool's check** (on by default; `BBHOST_GX_POOL_CHECK=0` turns it
off). The heap's reclaim walk follows each of its four release lists until it
ends, and the heap's free list - circular, round a sentinel - shares the link
the release lists use: a record that is on a release list and in the free
list at once turns the list into a path round the free list, and the walk
never returns (the game's frame loop stops on a loading screen). Before every
walk the reclaim takes the heap's lock and follows the four lists itself; a
list that runs into a cycle is logged once in full - its records, whether it
runs into the free list, each record's last events from a ring of the last
65,536 releases, release tokens and stores - and set aside: its blocks are
lost to the heap, the game goes on. The exit report counts the lists, the
records on them by state and the check's time.
One way a record comes to read free while it is held: the draw tables'
sub-allocator keeps the bytes it has handed out of a block in the block's
state word, so a request for 0 bytes that takes a fresh block would leave it
reading 0 - free, to the walk's merges - while the tables hold it. A hook
after that store sets such a state back to the hand-out's, and the exit
report's `gx pool held` line counts them: whether the game ever makes such a
request (`BBHOST_GX_POOL_HELD=0` leaves the state as the game writes it).

**Timeline waits by site.** Two of the host's waits for a submission - stage
0's catch-up step (the block reclaim's and the discard rename's, a submission
at a time) and a flip's for its frame - may begin before the thread that
submits has handed that submission to the driver. NVIDIA's Windows driver was
seen to hold its lock through a wait for a value still to be submitted, and
the submit for that very value waits behind it until the wait runs out. So
where label waits poll (on Windows), every wait for the timeline waits on the
host's side until the submission is with the driver, and in the driver for the
GPU alone: also while `bb-submit` keeps a picture's copy back for its image,
with all that lies behind it. The exit report counts each site's waits (`gpu:
timeline waits by site`): how many, how many began before their value was with
the driver, ran out, their time and the longest; and how many of all waits
went to the driver before their submission had. On an RTX 4070 under Linux
(five places, 4.8 min) stage 0's step waited 6,356 times, 496 of them for a
value not yet with the driver, 4.8 s in all, 28 ms at most; on an RTX 3070 Ti
Laptop GPU under Windows, in three long runs, 54,350, 51,195 and 52,313 times,
15, 8 and 16 of them for a value not yet with the driver, none running out,
the longest 17.8, 21.8 and 18.8 ms.

**Recording.** The command processor leaves the Vulkan calls to a thread of
its own, `bb-record`. Each draw goes into a packet, and most of its other
commands - barriers, fills, copies and the like - into the same ordered
stream as typed records (`src/host/recorder.cpp`, `src/host/stream_ops.h`).
`bb-record` replays the stream into command buffers, begins and ends each one
and hands it to the thread that submits, while the command processor goes on
to the next draw. With `BBHOST_STREAM_SUBMIT=0` the command processor begins,
ends and submits the command buffers itself, to compare. The submitting
thread, `bb-submit`, gives the queue the game's submissions as they come; when
it falls behind - where the kernel's half of a submission is costly, as on a
Steam Deck, whose driver makes every import of the game's memory resident
again at each one - the submissions queued behind each other go to the queue
as one (`BBHOST_SUBMIT_MERGE=1` keeps them apart, to compare).
Between two blocks `bb-record` spins (`BBHOST_RECORDER_SPIN`: 20,000 pauses
with 16 hardware threads or more, 4,000 under) before it sleeps, which pays
where the command processor limits the frame: a wake of a sleeping recorder is
a system call on the command processor. Where something else holds the frame
with room to spare, the recorder rests instead: a frame cap (two half-second
windows with the limiter waiting 15% of the time, as the draw pool's rest at a
cap) with the GPU busy under 85%, or the GPU under the cap (busy 90% of two
windows) with the command processor's thread busy under 85%. Resting, it
sleeps after 100 pauses, and the command processor wakes it at a submission or
every 64 blocks, so it replays its blocks in batches; every wait of the
command processor's on it wakes it at once (`src/host/recorder_rest.h`). At a
true 60 that took the process 18-27 points of CPU under Windows on an RTX 3070
Ti Laptop GPU (the recorder from 39-48% of a core to 13-16%), 25-34 on its
Radeon 680M (GPU-bound) and 21-29 on an RTX 4070 under Linux, the frame rate
and the slowest frames the same. Without that room the rest's delays land on
the frame: its waits added to a command processor near its limit (Old Yharnam
uncapped on that laptop, the thread busy 91-95%: 2-4% slower; a Steam Deck's
60 fps profile at the Nightmare of Mensis, 94-95%: 0.8%), and a submission it
delays at a cap with the GPU near full (the same profile at Central Yharnam,
the GPU 88-91% busy: the 99th percentile frame from 17 to 20 ms in one run of
two). The command processor's share is its thread's own CPU time, read once a
window - not its jobs' time, which takes in its waits for the GPU (98-101% of
the window on the 680M at 32-37 fps, the thread busy 29-44%). A cap's rest
ends with the limiter waiting under 8% of a window or the GPU busy 92%, the
GPU's with the GPU under 80% busy (the median of six windows), the command
processor busy 92% or a cap holding the frame, both at a loading screen.
`BBHOST_RECORDER_REST=0`: it never rests; `=always`: it always does.

What is still recorded in place - by the command processor itself, on the
command buffer - first waits for `bb-record` to replay everything published
before it (a drain). Two kinds made nearly all of them: a GX image-copy
token's barrier, copy and barrier (13 copies a flip at Old Yharnam and Central
Yharnam), and draws left without their packet when an op had to follow what
the packet held - a batch of home copies too long for one packet - each then
recording its ~10 commands in place (2-4 draws a flip). The copy token's
commands go into the stream as its ops (`BBHOST_STREAM_COPY_TOKEN=0`: in
place), and a draw whose packet an op must follow goes on in a fresh packet
(`BBHOST_STREAM_SPLIT=0`: in place); the same commands in the same order.
Under Windows on an RTX 3070 Ti Laptop GPU uncapped that took the recordings
in place from 79-82 a flip to 1 at Old Yharnam (25-28 to 1 at the Nightmare of
Mensis, 69-72 to 1 at Central Yharnam) and the command processor's waits for
the recorder from 1.4% of its time to 0.2%: Old Yharnam ran 127.7 fps against
126.6, the Nightmare of Mensis 125.0 against 123.0. On a Steam Deck's 60 fps
profile Old Yharnam's frames over 16.7 ms went from 45 to 2 in a window, and
the Nightmare of Mensis ran 56.0 fps against 55.6.

**Shaders.** GCN shaders are converted to SPIR-V when the game creates them,
and GX creates every shader of the game's bundles at the start (1,663 vertex
and 1,346 pixel programs; all but the debug bundle's), so their stages and
pipeline libraries are compiled behind the title. What a draw still has to
make itself is a variant creation does not know of - most of them the
pixel shader of a pair that clips by a varying - and the eboot's own
programs (YEBIS's, Scaleform's: the eboot carries some 5,400, a tour draws
about 80). Every pipeline a draw creates is recorded in
`pipeline-manifest.bin` with what built it, and the next start builds them
all again on the precompile workers, its optimized link included, so what
an earlier run has drawn is not compiled again when it comes into view
(`tools/pipeline_list.py` makes a list of them that names the programs
instead of holding them). A record without its draw's three state
descriptions - one made where the state came from register words, as
YEBIS's, Scaleform's and the wrapper's draws did before v0.2.41 - is
dropped at the start, the log counting them.

**Loading screens wait for their shaders.** While a loading screen is up,
the shaders that load queued - the pipeline libraries, pixel shaders and
twins its new objects asked for - are that load's own work, and the
loading screen stays until they are built: the game's own load state is
held, its minimum-time countdown kept from running out, so the world's
first frames do not build what the load could have. Only a load that
queued work waits (a warm load does not), 10 s at most
(`BBHOST_LOAD_HOLD_S`); `BBHOST_LOAD_HOLD=0` turns it off.
On a discrete GPU the first load of a cold start also waits for the
pipelines the start builds ahead, those earlier runs and the shipped list
recorded (`BBHOST_LOAD_HOLD_BOOT=0` turns that off, `=1` turns it on
elsewhere; integrated GPUs keep it off: on a Steam Deck at 15 W its 10 s more
of loading screen took only about 0.3 s of hitches off the first two areas).
They are what the world's first frames draw and what the workers build
first, so most often they are done as the first load ends, and nothing
waits. A cold start: the translation cache empty, the recorded pipelines
building at over 20 ms each on average (the driver compiles them; from its
cache they take 2 to 5), or the pixel shader libraries building at over twice
this device's own warm pace (`precompile-start.txt` beside the pipeline
cache). On an RTX 4070 a first start without any cache showed the world
after 13.8 to 14.7 s so, against 24.5 to 25.5 s waiting for every shader GX
creates as well (`=all`), and lost about as little to stalls in its first two
places: 405 to 477 ms, the longest 80 to 93, against 385 to 427 and 55 to 57
(three runs each, two of them with the workers of a 16-thread machine). A
start after a driver update, the driver's own cache gone, showed it after
13.2 and 15.1 s.
With fewer than 256 recorded pipelines - a first start without the list - the
created shaders stand for them: there a 10 s wait took the first frames'
hitches from 2.2 s to 0.9 s and the Forbidden Woods' from 0.9 s to 0.8 s
(cold starts, three rounds each, the first place the same length in every
run; a longer cap added under 0.1 s, as the start's queue drains by 11.5 s).
Warm starts load as before (4.82 s against 4.86 s). A load into another
player's world never waits, nor one while the online state is in doubt (a
join on its way, a room being left or hosted with others in it): a host's
game sends a visitor back if it is long on the way. The
precompile workers run below normal priority (`BBHOST_PRECOMPILE_NICE=0`:
normal), and on a discrete GPU fewer of them run for 10 s after a wait, or
from the world's first frame of a cold start that did not wait
(`BBHOST_LOAD_HOLD_QUIET_S`), which took the first frames' hitches down by
a further 36% (below normal priority or not, the same). On a discrete GPU
the start also builds the pixel shaders' clip twins
(`BBHOST_PREDICT_PS_CLIP`, off on integrated GPUs, where they did not help
a Steam Deck): a vertex shader with clip distances makes its pixel shader
discard by them, a variant only the pair decides, so it was built where
the pair was first drawn - four libraries of ~120 ms each as Moonside Lake
came into view. With them and the hull prebuild, Moonside's first visit
lost 580 ms to hitches against 1,668 ms (cold, three rounds).

**Tessellated meshes' pipelines ahead of their draws** (on by default
on every device; `BBHOST_HULL_PREBUILD=0` turns it off, and so does
`BBHOST_TESS_DYNAMIC_STRIDE=0`, which gives native hull pipelines their
meshes' strides fixed again). GX creates every hull, domain and LS
program at the start, but a native hull pipeline also needs its mesh's
input layout, which comes with the place's load. When the layout arrives,
the bundles' names give the LS its hull, domain and pixel shaders (an
instanced, skinned or clip variant takes the plain entry's hull and domain
shaders), the fixed state comes from a plain pipeline of the same pixel
shader, and the pipeline is built on a worker as that load's own work; its
first draw takes it by its content key. The mesh's vertex stride is only
known at the draw, so the pipeline takes it as dynamic state.
`BBHOST_HULL_PREBUILD_CHECK=1` has each first draw that would take one
build its own instead and compare the two create infos part by part (the
stages by their SPIR-V): on an RTX 4070, an RTX 3070 Ti Laptop under
Windows and a Steam Deck they were the same in every part. On the RTX 4070
Moonside Lake's first visit lost 241 ms less to hitches with it (cold,
three rounds).

There are two compilers:

- the *translator* (`src/gcn/translate.cpp`) reproduces the GCN program's
  execution faithfully - one invocation per lane, with the execution mask as
  data - and handles every shader the game uses;
- the *lifter* (`src/gcn/lift.cpp`) decompiles a shader into typed,
  structured SPIR-V, the form a person could read and edit. It is used for
  every pixel and compute shader, and every vertex shader on vertex input, it
  accepts - with the vertex formats read from the shader's parameters, or as
  specialisation constants, the way the translator reads them; the rest keep
  the translation. `tools/lift_verify.py` compares the two compilers' output
  byte for byte.

All 13,394 vertex, pixel and compute shaders in the game's bundles translate
to valid SPIR-V (`gcn2spv --check`). Domain, hull and local shaders run on the
host GPU's own tessellation stages, and the GPU particles' export and
geometry shaders on its vertex and geometry stages. The lifter takes those
too: the particles' local, hull and domain
shaders, whose one control point travels as stage attributes, and the game's
own hull draws (the Forbidden Woods' meshes, every hull in the bundles), whose
local, hull and domain shaders become one native pipeline - the LDS they pass
patches through turned into stage inputs and outputs, the game's patch list
drawn as it is, with no compute pass in front. `BBHOST_LIFT_TESS=0` keeps the
particles' tessellation stages translated (a game hull draw is always native).
A game hull draw whose native pipeline is refused is not drawn, and counted;
on the whole-game tours none was refused (a hull prebuild still compiling at
a start is waited for, 3 s at most).

An instanced model's vertex shader hands its instance's number to the pixel
shader as a float, in a parameter's w, and the pixel shader takes it back as an
integer to read the instance's constants, its light among them: 775 of the
1,243 distinct pixel programs in the bundles. A triangle's corners hold one
number, and GCN interpolates that exactly. A GPU that interpolates over w does
not: 2 can arrive as 1.9999999, and the conversion, which truncates, then reads
the instance before - crates, pots and coffins flickering between their light
and a neighbour's as the camera moves, on NVIDIA's GPUs (of 75.8 million
pixels of small triangles that each carried one number, an RTX 4070 returned
it inexact in 59%, and truncated it was another in 47%; with the bias in
none). Both compilers add 1/16 before those conversions (`gcn/wave.h` `interp_indices`: an unsigned
conversion of an interpolated input as it came, in the block that interpolated
it), which leaves a number that arrives exact as it was
(`BBHOST_INTERP_INDEX=0`: no bias). `BBHOST_TEST_INTERP_ERROR=2` has every
interpolated input arrive two units of 2^-24 short, to see the error, and the
bias, on a GPU that has none.

The GPU particles - the effects' standard particles, their sparks and the
wandering visions - draw a point a particle through an export shader, a
geometry shader and the copy shader the geometry shader's container carries.
On the PS4 the export shader writes each point's attributes to a ring in
memory, the geometry shader reads them there and writes its vertices to a
second ring, and the copy shader exports those to the rasterizer. Neither ring
exists on the host. The lifter lifts the export shader as a vertex stage, its
ring stores its outputs, and the geometry shader as a geometry stage on a
point: its ring loads are the point's inputs, its stores and emits the
vertices, and a vertex's outputs what the copy shader exports of its dwords. A
geometry shader that stores at an offset its compiler counts per lane (the
standard particles') keeps that ring as an array in the invocation.

Which stages then draw them is the GPU's (`host/particle_path.h`). An AMD GPU
from RDNA on draws with the two as they are, a vertex and a geometry stage:
each runs once a particle. In Vicar Amelia's room, with 38,000 particles, that
takes 1.2 ms of a Steam Deck's GPU a frame where the other way takes 8 to 11:
61 fps against 38 to 43 at 1280x800. A Radeon 680M under Windows spends 2.1 ms
where the other way takes 13.8: 78 fps against 40 at 960x540. Every other GPU
draws them the way a PC engine does, as one vertex stage, which was as fast on
NVIDIA or faster and which AMD's own driver draws right on GCN too.
`BBHOST_GX_PARTICLES=gs` or `=vs` takes one or the other on any GPU.

For the one vertex stage the two lifts are spliced (`gcn/gs_vertex.h`). Each
output vertex runs its particle's export shader, keeps the ring dwords in the
invocation for the geometry shader's loads, and keeps the one emitted vertex
it stands for - a particle's vertices
are the most the geometry shader can emit on one path, eight for a standard
particle, forty for a spark's trail of ten quads. The draw is indexed over a
static list of each particle's triangles in the order its strips make them,
so the provoking vertex of every triangle is the strip's: one strip a
particle where the geometry shader cuts only after its last emit (the
standard particles), else strips of four (the sparks); a vertex past its
particle's emits is its last emit, which leaves every triangle it is in
without area. A standard particle's first four emits are its trail's, made
only when a dword of its geometry shader's constant buffer is above 0
(`host/gs_emit_gate.h` finds that gate in the program): a draw with the dword at
0 or less, as the draw records it, draws each particle's first four vertices
alone - all a particle can emit then - and runs the vertex stage half as often
(`BBHOST_GX_PARTICLE_GATE=0`: all eight).

The stage reads the simulation's indirect arguments itself and leaves out
every particle at or past their count. The draw takes the live count: after
the dispatches - the simulation's run outside any render pass - the next draw
runs one more pass, once for the run of them, that writes every emitter's
indexed-draw arguments from the game's, its live count times a particle's
indices, and the draw reads those (`BBHOST_GX_PARTICLE_ARGS=each`: a pass
after each dispatch). That pass is made at the device's start, before the
pipeline workers run: made at the first particle draw, it waited there for a
lock NVIDIA's driver holds through a pipeline build, 0.1 to 0.8 s of a first
start's first frame of the world. The chosen upscaler's passes - TAA's, the
motion's, the characters' capture, the embers', the sharpening and its
particle mask - are made there for the same reason (0.43 s of the first two
frames with TAA), or as the method changes for one chosen later. An emitter's
first draws, before such a pass has written its arguments, run its room, the
most records a buffer its export shader reads by index holds;
`BBHOST_GX_PARTICLE_ARGS=0` always runs the room. The pipeline is built on the
pipeline workers, so a system draws from the frame its pipeline is ready, and
is recorded with its two extra programs in the stage manifest (format 5) for
the next start. A draw the path refuses - its pipeline still being built, or
a geometry shader the lift or the splice does not take - is not drawn: as its
export and pixel shaders it would draw nothing and only store the export
shader's ring through a buffer its draw's tables name. The exit report counts
the refusals by reason. With `BBHOST_GPU_PROFILE=1` these draws' pipelines
carry `~particles` in their names, and a `gpu profile particles` line lists
each of them with the arguments' pass (`particle-args`).

On GCN under AMD's own driver (a device whose only subgroup size is 64), these
pipelines are built with the driver's optimizer off
(`VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT`). On an RX 580, AMD's 26.5.2
driver's optimizer drew the particles as streaks across the screen and a
glow as a wash over it, where 22.20.27.09 drew them right; unoptimized they
draw right, at the same GPU time in the world. `BBHOST_GFX_UNOPTIMIZED=0`
turns that off, `=particles` turns it on on any device, and `=1` builds every
whole graphics pipeline unoptimized (a diagnostic, and slower).

On GCN under AMD's own driver (the proprietary one or AMDVLK: a GPU whose only
subgroup size is 64, such as an RX 580) the geometry stage drew the Hunter's
Dream's particles as long streaks across the screen, so early versions left
the particles out there; the vertex stage draws them on every device. The
draw's own indirect arguments are what a geometry-stage draw reads, so neither
the arguments' pass nor the emit gate's four vertices is needed for it.

A compute shader is lifted against its dispatch's translation and binds
exactly what that binds - the parameter block with the page table, the images
and samplers, the particles' counter words - so a dispatch is set up the same
way whichever runs. Its memory reads and writes go through the same
page-table walk. GCN's loops that run until every lane's execution bit
clears become structured per-invocation loops, a block GCN branches over
where no lane needs it becomes a selection an invocation skips where its own
bit is clear, and the GPU particles' wave-wide counter idiom (`ds_append`/`ds_consume` in GDS, each lane's rank
from `v_mbcnt`) becomes one atomic add per subgroup, as GCN steps the counter
once a wave and as the translation does: an elected invocation adds the count
of the invocations stepping together and each takes the base plus (append)
or minus (consume) its rank among them, on the counter word the dispatch
hands over by its device address, with no page-table walk
(`BBHOST_GDS_SUBGROUP=0` keeps an atomic an invocation). A barrier is accepted only where every invocation
of the workgroup provably reaches it, and LDS, which no game compute shader
uses, is refused. `BBHOST_LIFT_COMPUTE=0` keeps every compute shader
translated. A compute shader reads its constant buffers, tables and typed
loads, and reads and writes the elements of its particle buffers (typed
loads and stores at an index or offset, format loads, atomic adds; GCN's
bounds checks kept), through storage buffers its dispatch pushes, where
every one of them binds, rather than through the page-table walk
(`BBHOST_CS_BUFFERS=0`: the walk; `BBHOST_CS_BOUND_ELEMENTS=0`: the elements
walk): a translated one as that variant of its translation, a lifted one as
the lift of that translation, which reads what the translation binds from the
same buffers and walks what it walks (`BBHOST_LIFT_CS_BUFFERS=0`: a lifted
shader walks). `tools/lift_verify.py --stage cs --lean` replays dispatch
captures in that form, both the translation and its lift against the walking
translation, with their buffers bound from the captured pages. The walking
variant - for a dispatch one of whose buffers does not bind, or a capture -
is built at the first dispatch that needs it where the program has the other
one (`BBHOST_CS_WALKING_EAGER=1`: with the program, as to v0.2.40): none needs
it at defaults, and a cold start built two pipelines a program. A game hull
draw's native pipeline is built in order at the draw that first meets it, a
wait there once. The LS pass it replaced (a compute pass in front of the draw,
gone since v0.2.42) cost more than that wait: on an RTX 4070 with every cache
cold, its own compute pipelines were compiled in the first frame after the
Forbidden Woods' and Moonside Lake's loading screens, the worst of which took
1.45-1.85 s against 0.7-0.95 s in order; with the driver's cache from v0.2.40,
97-173 ms against 89-143 ms.

**Textures and memory.** On a graphics card the GPU works from copies in its
own memory: textures detiled as they are made, the game's vertex, index and
constant buffers, the buffers shaders write. What it still reads where the
game has it - a shader that walks the page table, a buffer made empty and
filled later, a label written in order - needs that memory imported into
Vulkan. bbhost imports only what is used, a 16 MB window at a time when
something first needs it or when the engine makes a resource there that will
(on a thread of its own): 64-80 MB at the end of the 12-place tour on an RTX
4070, against 5,288 MB imported whole (`BBHOST_IMPORT_WINDOWS=0`). A binding
names one buffer, so one import must hold all of its range: a range across a
window's border gets an import of its own beside the windows' - 4, 8 or 16 MB
around the border, whichever holds it, or its own span - which stays for
whatever lies across that border next (host/import_straddle.h). The thread
that imports the engine's resources makes those too. Up to v0.2.41 such a
range got one import of every window it touched, which replaced theirs, so
their memory was pinned and mapped again each time (`BBHOST_IMPORT_STRADDLE=0`
still does): at a Steam Deck's first arrival at Central Yharnam 38 of them
came to 2 GB, and the submission behind them took 433 ms of a 512 ms frame,
while the driver gave the new addresses their page tables. A dispatch imports
what its shader reads and stores (an import a
draw waits for is counted in the log's `frames:` and `stall:` lines, `imports
waited for N in M ms`, and the exit report gives the driver's time by the
thread that waited). The page table's entries of a window that named the
import a newer one replaces keep naming it until every submission made before
the newer one has run: a shader walking the table reads whatever address an
entry holds as it runs, and AMD's Linux driver maps a new buffer's addresses
for the submissions made after it, not for the ones already queued
(host/import_table.h; `BBHOST_IMPORT_TABLE_DEFER=0` switches them at once, as
before). An import none of whose windows anything has used for a minute - an
area's meshes and copy-backs once the game has gone elsewhere, a buffer the
import thread imported that the draws never read in place - is let go: its
windows' entries point at the sink at once (no work in flight reads them, and
the sink is memory every submission sees), it is freed once the work recorded
with it has run, and a later use imports it again (host/import_retire.h,
`BBHOST_IMPORT_RETIRE`; on by default wherever windows are imported, but on
NVIDIA's driver under Windows, whose import of a window wanted again took
23-57 ms on the command processor, at the draw that wanted it). A retired
import - let go, or replaced by a merge - is freed on a thread of its own, in
the background and 50 ms apart, or sooner while more than twenty wait
(`BBHOST_IMPORT_FREE_THREAD=0` frees it on the command processor,
`BBHOST_IMPORT_FREE_GAP_MS` sets the gap): the driver's free took up to 14 ms
there, but until it is done the import counts against what the driver can map.
Window imports are on by default on a graphics card and on an
integrated GPU under Windows, where whole spans kept about 1.5 GB more of the
game's memory resident for the GPU. The memory is imported whole on an
integrated GPU under Linux, where window imports have not been measured as a
default yet (AMD's imports go through udmabuf there).
`gpu.import_windows`, true or false, decides it either way. The log's `gpu:
memory:` line gives the decision with the others made for the device
(host/memory_policy.h). The Steam Deck kit turns it on: there the
memory shared with the GPU stays under the driver's budget and the start is
about 3 s sooner, at the same frame rate (its device-local twins, below, stay
off: on an APU they are the same memory plus copies). One of the moves that
took the GPU's uses off the game's memory
keeps the GX buffers shaders write - the GPU particles' records, the append
counters GX puts past them, the arguments a count is copied into - in device
memory, as a copy (a twin) made at each buffer's first GPU use that every GPU
use reads and writes from then on. Nothing copies their guest bytes on the
CPU after that, and anything that would read them from guest memory (a
page-table walk, a texture over one) has the twin written back first. It is
on for a discrete GPU (`BBHOST_PARTICLE_TWINS`: `0` keeps them in guest
memory, `1` makes them on any GPU). In guest memory the particle update read
and wrote its 176-byte records across the bus at about 0.2 µs a particle:
7.4 ms of an RTX 4070 a frame in Vicar Amelia's room (73 fps uncapped at
1080p), against 0.14 ms as twins (161 fps). An integrated GPU's device memory
is the host's own, so there they stay in guest memory, as they do under a
capture. A buffer's twin holds what GX allocated for it, so the counter word
past its records too, and serves a binding of a whole 16 bytes over a
dispatch's 12 argument bytes; a buffer only counts are copied into gets one
from the command buffer after its first count on. `BBHOST_COUNTER_TWINS=0` is
v0.2.40's version: a buffer becomes a twin once a dispatch that counts in GDS
binds it, and the counters and arguments stay in guest memory. The particles'
draws read nothing else there: their first stage's ring to the geometry
shader, which GX binds at 4 MB, is written by nothing once that stage is
lifted (its stores are its outputs), so it is neither looked up nor imported.
`BBHOST_GX_TWINS=2` adds the buffers GX writes with GPU copies: a dynamic
buffer's renamed bytes written back to its own address, a constant buffer's
update (a world has about 3,800 of them, 4 MB, kept in shared device-memory
blocks). Every buffer binding asks the twins first; one that meets
no twin and no armed buffer - nearly all of a frame's - is answered from a
sorted list of their ranges' union instead of two map walks
(`BBHOST_TWIN_FAST_MISS`: `0` walks the maps for every lookup, `check` does
both and counts any answer that differs in the exit report). With window imports a copy's source the CPU wrote is
copied through upload staging, as copy versions' bytes are, rather than read
through an import. The exit report lists what still reads or writes guest
memory in place, by the path that asked.
Textures are detiled on the CPU as they are made: the texture prep threads put
each one's tiled texels in order straight into upload staging - for most
textures a fixed reorder of 8- or 16-byte compressed blocks inside 8x8 tiles
(`host/detile.h`) - and the image is copied from there. A texture made at its
resource's creation has that copy recorded once its detile is done, so
nothing waits for it, and no texture needs scratch in video memory or an
import of its memory to be read through (the GPU's untile, a compute pass
over the tiled bytes, went in v0.2.42). A copy into a texture's whole memory from
memory the CPU wrote - every frame of a movie, copied into its luma and chroma
textures just before it is drawn - is made by the command processor itself,
in stream order, as the dynamic buffers' copy-backs are, so the texture's
upload reads it at once; so is one from a texture no shader, copy or fill has
written, whose memory is its content (a loading screen copies a texture the
game has yet to draw, every frame). One into the memory of a target the game
draws stays a GPU copy: draws read the target's image, and no upload waits
for it. Where another copy into a texture's own bytes has yet
to run on the GPU - a target copied into a texture made without data, at a
load - the upload waits for that copy's submission (submitted first if it is
the one being recorded) and detiles on the CPU, and such a texture is not made
ahead; the exit report counts those waits at loading screens and in play,
with the longest of each, and the log names the first few. A write on the
texture's pages alone - a neighbour's - is not waited for. A texture made without data is not uploaded from the memory under it,
which holds nothing of its own - often an older target's pixels: its image is
cleared to zero, or takes a target drawn there at its size and format. Cleared
by GX before its first use it is a target, as above; where that use is a
shader's store or an upload, which go to the texture's own image, the clears run
on that. A texture known by its GX resource is not hashed: only GX's calls
change it (`BBHOST_TEX_IDENTITY_HASH=1` hashes it, with the check one refresh in
64 makes that its memory has not changed otherwise).
The textures the game loads keep the name of their entry in the texture pack
and the pack's, which F12's texture list shows; `BBHOST_TEX_DUMP=<folder>`
writes each as a DDS file there as it is detiled, by those names.
A texture's image, a render target's and a
copy's belong to the GX resource they were made for, by that resource's
generation: GX's own calls change them - the resource's creation, upload and
copy tokens, the shaders that write it - and they are retired when the
resource is destroyed, so memory the game gives to a new resource with texels
of its own never hands it the old image. A target, or an image only shaders
wrote, goes instead to a texture the game makes over the same memory without
data, as the console's memory carries it over: the game re-creates its targets
at an area load and may only clear and copy from them. YEBIS's and
Scaleform's own textures are known the same way, from those libraries' own
creation and release calls, and their writes from their own Map, update and
unmap calls. The device-local copies of vertex and index data are told what
changed by GX's calls as well: the renamed copy a Map hands out is copied
again until GX writes it back or frees it, and a creation with data marks the
memory it fills. Only memory no call tells of - the engine's own rings outside
GX, YEBIS's buffers - is still noticed by write-protecting its pages.
A draw names its targets' resource generations, so the image at a target's
base is the drawing resource's from its first draw. The frame's last two, the
gamma pass and the present, have no view to name one by and take what the
registry has at their targets' memory at the call; the display's own buffers,
which the present draws into, are no resource of the game's and the only
targets found by their address. Copies and texture binds
take a target there only if it is their resource's - drawn since the
resource was made, or the resource made over it without data and bound as the
image is, a depth image's as depth, a colour image's not. A whole
texture copied from one a shader or a copy wrote is copied image to image,
so the copy carries what the GPU wrote (`BBHOST_COPY_BY_RESOURCE=1` copies
the memory under it instead, which the GPU's writes never reach; `=0` goes by
addresses).
Render targets are Vulkan images sized from the engine's own views, and can be
re-created at any resolution while the game runs, the way the PC engine's GX
device resizes. At such a change - a Resolution or an Upscaling quality chosen
while the game runs - the old size's targets go with the change, before the
next frame makes the new size's in their room, unless the resource the game
makes next at the same address takes them; kept for the ten seconds an area
load's are, both sizes' targets were in video memory at once after every
change, and the new size's took a new block of the image heap.
Images are kept in `VK_IMAGE_LAYOUT_GENERAL`, which a driver with
`VK_KHR_unified_image_layouts` handles as well as any other layout. AMD's own
drivers without it keep no compression for a depth target in `GENERAL`: a clear
writes every texel, and depth tests read and write it uncompressed. There depth
targets have layouts of their own, as a PC engine keeps them: drawn in the
attachment layout, sampled in the read-only one, cleared in the transfer
layout, and in `GENERAL` around copies and readbacks. A use that wants another
layout records the transition just before it, outside any pass, and a clear of
all of a target discards what it held. Colour targets and textures stay in
`GENERAL`. On a Radeon 680M at a lamp in Central Yharnam the game ran 14% faster
at 960x540 (60 to 69 fps) and 15% faster at 1920x1080 (27 to 31 fps): the
shadow map's pass took 0.3 ms instead of 1.6 (its clear had written all
4096x4096 texels), and the G-buffer's 5.8 ms instead of 6.5 at 960x540, 10.1
instead of 12.4 at 1920x1080. Other drivers keep every image in `GENERAL` until
they are measured; `BBHOST_DEPTH_LAYOUTS=1` uses the layouts on any device,
`=0` on none. A depth target a draw samples while drawing into it would go back
to `GENERAL` for good; no place has had one.
**Clears nobody draws.** AMD's chips keep a colour target compressed, and a
driver can clear all of one through that alone, with none of its pixels written.
RADV does it in the attachment layout only on every chip before RDNA 3, so with
the targets in `GENERAL` it drew each clear: the G-buffer's seven targets, the
scene, the interface, some 12 million pixels a frame at 1280x800. There the
clears a pass would take as its load operations, and the ones made by
themselves, are made by a pass of their own with nothing in it: its targets go
into the attachment layout, are cleared as it begins, and go back, which costs
nothing, as their compressed data stays as it is. One such pass makes every
clear that a target of its size is owed. A target under 2 MiB is still drawn
over: that takes less time than the wait for a pass. On a Steam Deck at 1280x800
the clears of a frame take 0.12 to 0.15 ms together, and four places gained 1.4,
2.2, 3.2 and 4.0% more frames. `BBHOST_CLEAR_PASS=1` clears that way on any
device, `=0` on none.
**Copies left unmade.** The game copies whole colour targets into others of
their shape several times a frame: the scene for the passes that bend it, the
steps of the post-processing chain. Such a copy is a transfer between passes,
which ends the open one and has the GPU wait on both sides of it, and few are
needed as copies: their readers come while the source still holds the same
picture, or the source is cleared before anyone draws into it. So a whole copy
between two targets alike is noted, not made (`host/copy_elide.h`). What
samples the destination binds the source; the copy is made only once the
source is about to be drawn into or something needs the destination's own
image; and where the source is overwritten whole first, the two targets
exchange their images. The views the draws name by their GX ids change sides
with them, and the draw pool, whose draws are recorded up to a frame ahead of
their place, takes the view that place will have: two targets that exchange
images once a frame take turns (`host/id_view_table.h`). bbhost's own passes -
the upscaler, the reflections, frame generation - use a target's image and no
binding of it, so they have what is owed to it made first.
Such copies are left unmade by default (`BBHOST_COPY_ELIDE=0` makes each where
the game asks for it): on a Radeon 680M at 1920x1080 that is 4-5% more frames, on
an RTX 4070 2-3% at 2560x1600, and at 1920x1080, where the processor is the
limit, about as many with 1-2% less GPU time.
**Maps nobody reads.** For motion blur the game draws the meshes that move a
second time each frame, about thirty draws, into a velocity map over a
half-size copy of the depth. Upscaling, frame generation and a plugin that asks
for motion read the map as well. A view leaves out the map, and the half- and
quarter-size depths where nothing else reads them, while motion blur is off - by
its setting or by a plugin's look - and none of the others runs
(`engine/unread_maps.h`; `BBHOST_UNREAD_MAPS=0` draws them in every view).
Performance mode has always left the map out that way.
Every view also copies the whole picture once it is lit, for the effects that
distort the air, and once more ahead of the water where some is in view: both
bend what lies behind them. Most views hold neither. A view's draws are all
recorded before the first of them is played, so when the copy's turn comes it
is known whether a draw of the view takes it, and one that none takes is not
made (`engine/scene_copy.h`, under the same switch).
**The sun shadow's blur, at the shadows' edges.** The game draws the sun's
shadow over the screen into an image of its own and softens it with two
full-screen passes. Most of the screen is wholly lit or wholly in shadow, and
there the passes put back what they read. So a compute pass sorts the image into
tiles of 8x8 pixels, and the game's own pixel shader draws both passes over the
tiles near a shadow's edge alone, to the same result (`host/post_tiles.h` has
the rule and why it holds; `BBHOST_POST_TILES=0` draws both whole). Shade the
game is fading
out, from 15 m to 25 or 30 m away in the areas looked at, is a gradient and is
drawn as an edge is, so a view with much of it saves less. Some areas (both
Nightmares, the Hunter's Nightmare, Cainhurst, the chalice dungeons) blur once
instead of twice, from the first image into the second: there the first is
copied into the second and the one pass drawn over the copy by tiles. The passes
are drawn whole, as the game asks for them, while a plugin hooks draws and
wherever a pass is not what the rule was proved for; the exit report counts
those by reason. In an F12 capture the image between two passes shows older
contents in the tiles that were left out: nothing but the second pass reads it.
**The glow, where something glows.** The game takes what shines in the scene
into an image of the screen's size, black everywhere else, halves it, blurs it
four times and adds the result to the picture. Nearly all of that image is black
in most places, and there those five passes put black over black and add
nothing. So a compute pass finds the regions - the screen is taken as 8x8 of
them - that the light of any texel can reach, and each blur, and the addition,
is drawn in those alone: the game's own pixel shader over the game's own
full-screen quad, cut to the regions by scissors, to the same result
(`host/glow_regions.h` has the rule and why it holds; `BBHOST_GLOW_REGIONS=0`
draws each whole). Black is what the image holds where nothing shines: the alpha
there is 0, as the game clears what shines in the scene, or 1 where a patch file
has put that in a format without an alpha. The halving is known by its shader's
code and not by a name: the game has that one, a plain copy, under thirteen
names, and a pipeline goes by the name of whichever drew first
(`host/copy_pass.h`). How far light reaches is taken from the glow before, so
the first one through a set of images is drawn whole, as all are while a plugin
hooks draws and wherever a pass is not what the rule was proved for. The
addition also sets the picture's alpha to 1. The game's own anti-aliasing has
done that already; behind TAA, FSR or DLSS the regions left out are given their
alpha by a second draw that writes nothing else. The exit report counts the
passes drawn whole by reason.
**Two draws of the depth of field in one.** The picture the depth of field
blurs is the scene's colours with how far out of focus each pixel is beside
them, in the alpha. The game makes it in two draws over the whole screen: one
copies the scene, the next writes the alpha over it and leaves the colours. Here
the second draw writes both: its own pixel shader with the scene's colour, read
as the first draw reads it, put beside the alpha it works out
(`host/merge_draws.h` has what a shader has to be for that). Where the 3D is
drawn smaller than the screen and no upscaler brings it up, as at the Steam
Deck's 60 fps setting, the first draw does so, through a linear filter, and the
second then samples the scene as that one would. Each works a pixel's
coordinates out across triangles of its own, so they may differ in their last
digits; the filter takes them to 1/256 of a texel, and the two are made one only
at sizes where no pixel lies so near the middle between two such steps that this
could matter (three quarters and half of the screen's do:
`full_write::filter_steady`). At that setting this takes 0.9 to 1.3% off a
frame's work on the Deck's graphics chip, in four places. Later the blurred
picture is mixed with the scene and an alpha written over the mix, in two draws
again. There the first does both: it is one of dozens of shaders, and the
second's comes down to a number times the pixel's depth and another, so that
line is put into the first's, and the second draw's descriptor set is bound
beside the first's for it. The target holds 16-bit floats, and where the device
makes them itself a driver may round a multiply-add and the conversion behind it
in one step or in two, depending on what is converted beside it; so the alpha is
cut to the digits it keeps before it is handed over, and comes out the same in
one draw as in two. In both pairs the first draw is recorded as always except
for the draw call itself, which is kept back until the next command: the second
draw takes its place, anything else puts it in ahead of itself. So a pair is
drawn as the game asks for it whenever something comes between the two (the
GPU's progress markers do: with `BBHOST_GPU_CHECKPOINTS=markers`, and in a
loading screen on an NVIDIA card under Windows, no pair is made one), while a
plugin hooks draws, and wherever a draw is not what the rule was proved for; the
exit report counts those by reason. `BBHOST_MERGE_DRAWS=0` draws all as the game
asks for them, `=copy` or `=mix` makes one of the two pairs alone, to measure
what each is worth, and `=compare` draws them both ways and compares the
pictures.
**The motion blur, where something moves.** The motion blur is two draws over
the whole screen by one shader. In the first a pixel that moves becomes the mean
of itself and of texels on both sides of it, along its motion; the second does
the same again with steps three or five times as long. Which pixels move, and
how far, stands in a map of half the screen's size, and one whose motion stays
under a limit comes out of both draws as it went in. That is nearly the whole
screen while the player stands still, three quarters of it or more at 13 of 16
moments taken from two walks, and nothing while the camera turns. So a compute
pass looks at the map and marks the tiles, 16 pixels wide up to 1920x1080, in
which something may move, and around them the tiles the second draw reads from
there. The two draws stay the game's own, its triangle and its shaders, but are
tested against a small depth image the marks were drawn into: the first draw
fills the marked tiles alone, the second only those with something that moves -
over the picture itself, whose image changes places with the target's before it,
so that every other pixel is there already (`host/motion_tiles.h` has the rule
and why it holds, down to how a sampler rounds). On a Steam Deck at 1280x800 the
two take 0.12 to 0.13 ms instead of 0.49 to 0.56 while the player stands still,
and there are 1.8 to 4.0% more frames then, in four places; on an RTX 4070 they
take 0.04 to 0.05 ms instead of 0.16 to 0.22 at 2560x1440, and 0.06 instead of
0.42 to 0.52 at 3840x2160. The picture is the same bit for bit: 42,651 passes
were compared with the same ones drawn whole, in twelve places, the camera
turning, and none differed, and neither did any of more than 24,000 on an RTX
4070 at 1920x1080, 2560x1440 and 3840x2160. Above some 3,900 pixels across or
down it would not be: a filter takes a coordinate to 1/256 of a texel, and half
of such a step is no more there than what the interpolation rounds the
coordinate by, so that a still pixel drawn whole takes a 256th of the one beside
it here and there (at 5120x2160 all of 339 passes differed, in about a tenth of
their pixels). Both draws stay whole at such a size. Where almost everything
moves they are drawn whole as well, and one frame in eight is looked at to see
whether that is over: 0.01 to 0.02 ms a frame there. They are also drawn whole
until eight pairs in a row have gone through the same three images, on a device
whose filter does not go in steps of 1/256 of a texel (a software one), while a
plugin hooks draws, and wherever a draw is not what the rule was proved for; the
exit report counts those by reason, and any other draw that would use one of the
images the pair leaves unlike the game's. (A dump of every target shows one of
them, the picture between the two draws, with an older frame's texels in the
tiles that were left out.) `BBHOST_MOTION_TILES=0` draws both whole always,
`=compare` draws them both ways and compares.
**The colour grading's table.** The last pass over the scene looks every pixel's
colour up in a table of 16x16x16 colours and mixes the eight around it. The game
keeps that table in 32-bit floats, sixteen bytes a colour, the format GPUs take
longest to filter; but what it holds is an area's small picture of 8-bit
colours, which a compute program copies in once a frame. So the same program is
run once more, into a table of 16-bit fractions, which hold those colours
exactly, and the pass reads that one (`host/grading_table.h`). On a Steam Deck
at 1280x800 the pass takes 0.11 to 0.13 ms instead of 0.17 to 0.22; on an RTX
4070 0.03 to 0.06 instead of 0.13 to 0.18 at 2560x1440, and 0.09 to 0.12 instead
of 0.29 to 0.32 at 3840x2160. A GPU rounds inside its filter, so a pixel may
come out one step of 255 beside where it was: on the Deck 10 of the 13.6 billion
compared in twelve places did, on the RTX 4070 one in 217 of 32 billion, and
none by more on either. Two areas' tables blended, as the light of one goes over
into the next's, and a table of another format stay as the game makes them.
`BBHOST_GRADING_TABLE=0` reads the game's always.
**The last pass, where the picture is.** The game's last pass draws the finished
picture, through the brightness's table, into the display buffer that is shown
next. The display buffers are made once, for the largest size a change of
Resolution in play may reach, and the picture lies in their top left corner: at
1920x1080 the pass went over 5120x2160, eleven million pixels for two, and on a
Steam Deck over 1920x1080 for 1280x800. It is held to the picture now and to 16
pixels around it, which a presenter that scales the picture may read
(`host/screen_pass.h`). On a Steam Deck it takes 0.13 to 0.16 ms instead of 0.23
to 0.26 in four places, for the same picture. `BBHOST_SCREEN_PASS=0` draws it
over the whole buffer, as before.
**The last pass, left undrawn.** All that pass does is to look each pixel's
colour up in the table of the game's Brightness setting, and with the setting as
the game comes the table leaves every value as it is: the pass is a copy of the
picture. So it is not drawn then. The picture's image and the display buffer's
change places instead, and the next frame begins by clearing the one it draws
into (`host/screen_copy.h`). The table is judged each time the game makes one,
the way the GPU reads it: all 256 steps of each channel must come out as they
went in. With another brightness the pass is drawn as before, and so it is while
anything wants the picture without the interface - frame generation, an
upscaler, a plugin that hides the interface - or draws it with a program of its
own; the exit report says how often and why. Left out it saves 0.14 ms of the
16.5 a frame takes a Steam Deck, and 0.08 of 8.4 on an RTX 4070 at 2560x1440.
`BBHOST_SCREEN_COPY=0` draws it always, `=compare` draws it always and compares
the two images.
**Scenery outside the view.** The game leaves out the objects its camera cannot
see and draws every other one whole: of a street that is one mesh, the part
behind the player and beside the screen goes through the vertex shader too. On
an integrated GPU (a Steam Deck, a laptop's Radeon) the draws into the G-buffer
leave such parts out, and on a graphics card while it is the limit (below);
`BBHOST_MESH_RUNS=1` has any GPU do it and `=0` none. A mesh's index list is cut
once into runs of 128 triangles, each with the box its vertices lie in
(`host/mesh_runs.h`), and a draw is given the runs whose box is not wholly past
one side of the screen, in one call where the device has `VK_EXT_multi_draw` and
in one for each run where it has not (AMD's driver for Windows). Where a vertex
ends up is read out of the vertex shader: its translation is followed back from
the position it puts out to the constants and the vertex that position is made
of (`host/vertex_affine.h`). A shader that does anything but multiply the vertex
by matrices - it bends a mesh over bones, or waves it in the wind, or writes to
memory - has its meshes drawn whole. The matrices are worked out of the
constants the draw itself is given, so it holds for a plugin's camera as for the
game's. Of an object the game draws in several copies at once, each copy is
looked at by itself: the shader finds a copy's matrix by the copy's number, and
so does this. A triangle wholly past one side of the screen covers no pixel, so
the picture stays the same and the GPU is spared vertices it would have thrown
away. A draw recorded ahead of its place notes which constant buffers its choice
rests on, and is drawn whole after all if one of them has been written since.
Draws with an edited shader or a plugin's look are never cut. The exit report
says how much was left out, and why the other draws were drawn whole.
Of the triangles of the meshes asked about, 22 to 47% were left out where a
Steam Deck stood in five places of the game. Uncapped, two runs with and two
without in turn, it made 1.8% more frames in Central Yharnam, 2.0% in Old
Yharnam, 4.7% in the Nightmare of Mensis, 5.1% in the Forbidden Woods and 3.7%
in the Cathedral Ward at 1280x800, and 1.6 to 2.4% more in the first three at
960x600 with Model detail Low, the 60 fps profile's settings. The Deck is held
by its 15 W there, so part of the work saved is saved as power: its GPU ran at a
lower clock with it on. Objects drawn in several copies at once were still drawn
whole then; cutting them too brought another 0.06 to 0.08 ms a frame in four
places. A Radeon 680M under Windows made 3.1, 3.5, 2.4 and 5.1% more frames at
1280x800 in four places. In runs through twelve places with the camera turning,
`BBHOST_MESH_RUNS=2` found none of the cut draws to have lost anything that
would have been seen: 2.7 million on the Deck, 1.3 million on the Radeon and 4.4
million on the RTX 3070 Ti.

**The walls first.** The game sends what its camera sees in an order of its own,
and much of what is drawn is covered again by something nearer: in Old Yharnam
the main geometry pass shades every pixel three times over. A pixel that is
hidden from the start costs next to nothing, because the GPU tests its depth
before it shades it. So on AMD's integrated GPUs (a Steam Deck, a laptop's
Radeon) the depth of the walls and floors is drawn ahead of the pass, without
shading anything, and on AMD's and NVIDIA's graphics cards while they are the
limit (below); `BBHOST_DEPTH_FIRST=1` has any GPU do it and `=0` none. What
counts as a wall is told on the CPU, from the runs of 128 triangles the meshes
are cut into (above) and the matrices of the draw: a run whose triangles fill at
least six pixels each. Nothing is asked of the GPU for it, and nothing is taken
over from the frame before.
The pass itself is drawn as it was, in the game's order and with the walls in
their places, and leaves the same picture to the last bit. For that a wall may
go first only as long as each draw up to its own lets its fragments through by
being nearer, or whatever their depth is, and one that writes its depth writes
over all that was drawn before it: `host/depth_first.h` has the reason why
this is enough, and the test beside it draws both orders pixel by pixel. The
first draw that is not so, such as a decal laid over a wall, ends it for the
pass. The wall's own depth has to come out the same both times, so it is drawn
with the very vertex shader of its draw, and only where the pixel shader has no
say in what is covered (leaves and fences, which are cut out of their triangles,
never go first).
A wall is known when its draw is recorded, and by then the pass has begun. So the
recording is cut there: the pass begins in one command buffer, the walls', and
goes on in the next (Vulkan's suspended and resumed render passes), with nothing
flushed and nothing waited for between the two. The thread that records the
draws puts their walls into the first as it comes to them.
In frames, without a cap: on a Steam Deck 3 to 11% more at 960x600 (the 60 fps
profile's settings, four places) and 1 to 3% at 1280x800, on an RTX 3070 Ti
about 2% at 3840x2160, on a Radeon 680M under Windows about 1% at 1280x800. It
costs the recording of some 60 more draws a frame. Compared with the pass as it
comes over twelve places, 0 differing: 17,503 passes on a Steam Deck, 10,504 on
a Radeon 680M and 32,958 on an RTX 3070 Ti, these two under Windows, and 41,710
on an RTX 4070 under Linux.

**While the card is the limit.** Both cost the processor something: it looks at
every mesh, and it records the walls' draws. Where the GPU holds the frame rate,
that is time the processor has to spare. Where the processor holds it, it is
lost: with an RTX 4070 at 2560x1440 Old Yharnam ran 157 frames a second with the
two and 175 without. An integrated GPU was the limit wherever it was measured,
and has them on all the time. A graphics card has them on only while it is what
the frame rate waits for and the thread that walks the game's command lists has
room. Three signs tell (`host/card_limit.h`): whether the card ran out of work,
which shows in a submission that finds everything before it done; whether the
frame limiter held the game; and how much of the last second or two that thread
worked. The two go on after 32 frames in which the card ran dry in a quarter or
fewer and the thread worked 80% of the time at the most. They go off after 32 in
which the card ran dry in three quarters or more, or in more than a quarter with
the thread at work 96% of the time. A change back within some half a minute
takes twice as many such windows in a row, and the next twice as many again.
Frames the limiter held are not counted, and where they are half of the 32 or
more nothing changes, so a machine that just holds its cap stays as it is. While
frames are generated between the game's, the card counts as the limit. The log
says when it changes, the first eight times, and the exit report how long it was
so. It may change in the middle of a pass, whose other draws then go on the
other way. With a change every third frame (`BBHOST_TEST_CARD_LIMIT=3`) 9,142
passes were compared on a Steam Deck, 3,677 of them with a change in the middle:
0 differing.

**Triangles the driver leaves out.** Mesa's driver for AMD cards goes on from
there: from the RX 5000 series on, and on the Steam Deck, it has the vertex
stage itself drop the triangles that face away, lie off the screen or fall
between the pixels - but only in a stage that writes nothing to memory. bbhost's
vertex stages did: each carried the store the upscalers' character motion needs
(**Character motion** in [running.md](running.md)), which puts a moving mesh's
corners where the next frame finds them, though of a frame's thousands of draws
only the hunter's and the enemies' use it, some 30 to 70, and none without an
upscaler. So the driver is now given every vertex stage without that store
(`host/vertex_capture.h`), and the captured draws have pipelines of their own
that keep it. A worker makes one when such a draw first comes, and until it
joins, some frames later, that mesh's motion is the velocity map's. Of the
G-buffer's triangles the Deck's driver then drops 70 to 74%, and uncapped at
1280x800 it made 2.1% more frames in Central Yharnam, 1.4% in Old Yharnam, 1.2%
in Vicar Amelia's room and 1.3% in the Nightmare of Mensis, and with FSR 3 at
Quality 2.4, 0.3, 1.0 and 2.5%. The exit report counts the stages of either
kind and the captured draws. `BBHOST_CAPTURE_PIPELINES=0` leaves the store in
every stage, as before.

**Lights, where they reach.** The game lights the screen in 16 tiles, up to
twelve local lights in one draw, and its shader works each light out in full for
every pixel of the tile: how far off the light is, how it falls on the surface,
how it shines there. At the end all of it is multiplied by a factor that is 0
past the light's range or outside its cone, and most of it is: of what the
lights cost, 18 to 35% was for pixels they reach in the three places measured. A
pass over the lifted program (`gcn/range_guards.h`) finds such factors by the
arithmetic - a maximum with 0, a clamp, and what is made of them - works out
what is 0 wherever one is, and puts a branch round what nothing else needs: one
for each light, and one round all of a draw's lights for the pixels that none of
them reaches. It names no shader. It does this for the programs of the light
accumulation alone, though, the ones the game's shader bundles call
`GXLightAcc_...`, since a branch pays only where whole neighbourhoods of pixels
go the same way. The sun has no range and stays as it is. Before it, another
pass (`gcn/masked_writes.h`) drops the old value from register writes under a
mask where nobody reads it outside the mask. A light's own branch leaves every
bit of the picture as it was; behind the one round several, AMD's driver rounds
a last multiplication and its conversion to 16 bits in two steps instead of one,
as the game's own code does, which moved six pixels of 48 captured draws by the
last digit.
On a Steam Deck, uncapped at 1280x800, the light pass went from 3.68 to 2.72 ms
a frame in Old Yharnam, from 2.59 to 1.83 in the Cathedral Ward, from 2.46 to
2.05 in Central Yharnam and from 2.15 to 1.87 in the Nightmare of Mensis (one
profiled run of each), and the game made 3.0, 4.5, 0.9 and 0.8% more frames
there, two runs with against two without. `BBHOST_RANGE_GUARDS=0` leaves the
programs as they are, `=2` makes each light's own branch and none round several
(0.06 to 0.12 ms slower in the first three places); the exit report says how
many programs got branches. An edited light shader is the player's own and gets
none.

A colour target a draw writes no channel of - its write mask, the game's cut to
what the pixel shader exports, is empty - gets no blend state either. The game
leaves blending on for targets a shader does not export: the G-buffer's puddle
decals export six of the seven targets bound and blend into the seventh too,
and the effects' soft sprites export one of two. The shader's output for such a
target is undefined and Vulkan writes nothing through an empty mask, so the
state is dead where a driver honours the mask; a driver may blend the undefined
output in anyway, and with the state zeroed there is nothing to blend
(`BBHOST_MASKED_BLEND=0` keeps the game's blend state).
Lavapipe, once a pipeline without colour attachments has been bound in a
command buffer, draws every colour attachment of the later draws in it with
attachment 0's blend state: a target the shader does not export is written
wherever attachment 0 blends, and the puddle decals left NaN in the G-buffer's
seventh target - black holes in the floor. On lavapipe alone, a draw that
follows a depth-only pipeline in the command buffer being recorded, and whose
attachments' blend states differ where that would change what it draws, starts
a command buffer of its own, what was recorded before it submitted without
waiting (`BBHOST_LVP_BLEND_SPLIT=0` records it like any other); other drivers
draw it correctly. A draw of a run committed in parts (`BBHOST_RUN_COMMIT`)
that would split, or mark the command buffer, stops, and the command processor
commits it and the rest of the run in order.
**One state path.** Every draw's blend, depth-stencil and rasterizer state
is a description in GX's terms - Direct3D 11's - interned under an id the
draw carries (`engine/gx_state.h`). GX's own draws take theirs from the state
objects the engine binds, which keep a copy of the description they were
built from. The draws GX did not build - YEBIS's post-processing,
Scaleform's menus and HUD, the gamma pass and the present - have only the
register words their builders and the Gnm wrapper's setters wrote; at the
draw's call, on the thread that records it, those words become the same
descriptions, read exactly as the command processor read the registers
before (a test holds the two readings to each other for every value of every
field), so it makes every pipeline's state one way. Where the words say what
Direct3D 11 cannot - the constant-alpha blend factors, both faces culled,
GL's clip space - the description has a value of the host's for it. A
draw's colour targets are written through its blend description's write
masks: those GX encoded CB_TARGET_MASK from, or a plugin's restyled copy of
them, so a plugin's depth-only style writes no colour. A draw without the
three descriptions - an object the registry never saw whose words it could
not take either, its tables full - is not drawn; the exit report counts the
draws by where their descriptions came from, and those.
Where z is not clipped - CLIP_DISABLE, ZCLIP_NEAR_DISABLE or
ZCLIP_FAR_DISABLE in PA_CL_CLIP_CNTL, a description's depth clip off - the
depth block clamps depth to the viewport's range, which is Vulkan's depth
clamp. GX's rasterizer builder sets both z bits from D3D11's
DepthClipEnable, so this is exact for its states; Vulkan has no switch per
plane, and a register with one alone clamps the other plane's geometry onto
it instead of clipping it. DX_RASTERIZATION_KILL is rasterizer discard, a
dynamic state only the pipelines of such draws take (`BBHOST_CLIP_CONTROL=0`
keeps depth clamp from CLIP_DISABLE alone and rasterizes every draw).

**Native passes.** Several parts of the frame no longer run the game's GPU
path at all:

- YEBIS, the post-processing library (bloom, glare, depth of field, tone
  mapping): every stage's resources and constants are built by bbhost.
  Its depth of field blends each blurred level in by the circle of
  confusion in pixels, which grows with the picture, against an offset that
  does not. A blur drawn with several levels keeps its look by itself, as a
  growing circle moves on to the next, larger level (the cutscenes, a
  plugin's lens), but the areas' own faint far blur has one level, so it
  faded out below 1080 lines and grew above them. On a side drawn with one
  level the offset now scales with the picture's height over 1080, which
  keeps the 1080-line look at every Resolution; with an upscaler the height
  is the picture's, the one YEBIS works at. Depth of field and motion blur
  turned off in the settings are off at YEBIS's own switches, so none of
  their passes are drawn.
  A YEBIS draw is drawn from YEBIS's own objects, as GX's draws are: its
  shaders' resource tables in GX's form, the views it bound by their ids,
  its targets by their resources' generations, and the constant and vertex
  buffers it bound as the bytes its Map calls wrote, which YEBIS keeps until
  the draw has run - nothing of it is looked up by address. Its vertex and
  index bytes are copied once, by their contents, into a buffer of their own
  (YEBIS's full-screen geometry is the same few hundred bytes at every
  draw), not at each draw - from the second frame they are seen in, so bytes
  rewritten every frame keep the per-draw copy and never fill that buffer. A
  draw it cannot express that way is not drawn: counted by reason in the
  exit report's `yebis: by identity` line (none in any run), the first of
  each reason logged. The frame's colour and depth that the game hands
  YEBIS are named by their GX resources too, so the passes that read the
  scene bind GX's own views of it.
  YEBIS wraps the frame's colour and depth anew each frame, and the engine
  makes a view over each and lets both go when the passes are done. YEBIS
  destroys an object as its last reference goes only if the GPU is at most one
  of its flushes behind; one let go sooner it leaves, and never looks at again.
  Here the GPU runs further behind, and nine wrappers in ten stayed (Central
  Yharnam, uncapped: 9,899 of 11,091 in a minute), about 1 KB and a mutex each,
  until the 64 MiB the mutexes come from ran out after some two hours and the
  game stopped (#280). bbhost keeps a list of the wrappers and destroys the
  ones left once their last flush has run (`engine/gx_resources.cpp`,
  `BBHOST_YEBIS_LATE_RELEASE=0`: left, as before): at most 8 are alive at once.
  The 300-flip report's `sync objects` line gives the arena's use, and
  `BBHOST_SYNC_CENSUS=1` the guest code whose objects grew most.
- Scaleform, the menu renderer: its draws are taken from its hardware
  abstraction layer. Each Scaleform draw is built at its call as GX's
  records - its shaders' resource tables in GX's form, the textures (by
  their views' ids), samplers and uniform block its layout names, its
  targets by their resources' generations - and the uniform block, copied
  at the call beside the draw's token, is placed where the draw reads it
  when the draw is drawn. Its vertex records are copied as the draw records,
  the bytes it reads: Scaleform writes a mesh into its mesh cache on the CPU
  before the draw's call and uses that memory again only after the draw's
  fence, so the bytes at the call are the draw's, with no mirror of the mesh
  cache and no write watch over it. The bytes go into the buffer YEBIS's go
  into, once by their contents. On an RTX 4070 at 1080p, uncapped, the menus
  ran level with the mirror path of v0.2.41 and before (221.6 against 222.3
  fps, each side's runs inside the other's range) with the command
  processor's two threads 4 to 5 points of a core less busy; copying the
  bytes at each draw instead cost those threads 4 to 5.5 points more, for
  frame rates within 1% either way. A draw the records
  cannot express is drawn from the inputs built
  at its call, as the utility draws through the Gnm wrapper (the gamma pass,
  the present draw) are, counted by reason on the `gx-scaleform: by
  identity` line. `BBHOST_SF_CENSUS=1` counts what Scaleform's draws carry
  (the `gx-scaleform census` lines). The wrapper's own draws' full-screen
  geometry - the vertex records of the table the wrapper wrote, and its
  indices - is written once and never again, and is copied as the draw
  records too, not read in place.
  Every menu's stage is 1920x1080 and is shown whole and centred, so on a
  screen that is not 16:9 the layers made as large as the stage - the dark
  behind the Start menu, a menu's wall, the gradients under dialogue and an
  area's name, the black behind a loading screen and the title - ended where
  it does, at both sides of a wider screen or above and below on a taller
  one. The copy of the draw's transform is changed for those
  (`hle/menu_layers.h`): a layer as large as the stage is stretched to the
  screen, a band as wide as the stage goes to its sides and, from the stage's
  bottom or top edge, to the screen's. Which they are is read from the
  transform (Scaleform keeps a shape's vertices in a fixed box around its
  bounds), so nothing goes by a menu's or a texture's name; text, icons and
  windows stay as they are, in the middle. The title's picture and the loading
  logo, the two that show something, come as three tiles and are not
  stretched: black at the sides, or enlarged to a taller screen's height. A
  movie (a render target's picture as large as the stage) keeps its shape too.
  At 16:9 nothing is changed. The exit report's `menus:` line counts the draws;
  `BBHOST_MENU_LAYERS=0`: as the game draws them.
  Where only a menu is drawn, no 3D scene, the presenter shows the stage alone
  with black beside it, as what the buffer holds there is nobody's (#207) -
  unless one of those layers, a solid one, has covered the screen to its edges,
  as the title's, the loading screen's and the character creator's do
  (`host/stage_bars.h`). The log says when that changes (`present: flip N: the
  whole picture`, or `neither a scene nor a menu reaches the edges`).
  The in-game HUD is one such stage, `menu/fe.gfx`. The setting HUD layout at
  Anchored moves its clips by the room beside the stage
  (`engine/hud_layout.h`): x and y set through the movie's own object interface,
  under its lock, when a HUD is made or the setting or the size changes, and
  not a frame's work otherwise. The area name's gradient, which moves with the
  name, is brought back over the stage and stretched as before.
- Depth snapshots, the on-screen overlay and FSR 1 upscaling are bbhost's
  own. The depth snapshot's compute pass goes into the recorder's stream
  (`BBHOST_STREAM_DEPTH_COPY=0` records it in place, draining the recorder).
  The scene's own depth copy is one: after the G-buffer the game copies its
  depth into DepthRenderTarget (and its first G-buffer target, the normals,
  into GBuffer0), which SSAO, the sun's screen-space shadows, motion blur's
  and screen space reflections' smaller depths, the decals, the forward
  passes and depth of field read. The world's view makes them with
  CopyResource; the renderer's two other modes make them with three calls of
  their own (`0x26a10c0`, `0x26a2829`, `0x26a283f`).

## Native or emulated

| Operation | Today |
|---|---|
| Draws | native: built from the engine's objects at a token |
| Tessellated draws | native: host tessellation stages; the game's hull draws one lifted pipeline each |
| Geometry-shader draws (the GPU particles) | native: one vertex stage, or on an AMD GPU from RDNA on the host's geometry stage, the game's two rings as stage inputs and outputs |
| Post-processing (YEBIS) | native resource building; the game's shaders |
| Menus (Scaleform) | native draw building from the HAL |
| GX's copies | made by the host from the call, without the shader GX makes them with; a copy into a texture's whole memory from memory the CPU wrote or from a texture the GPU never wrote is made by the command processor in stream order, and one into the memory of a target the game draws stays on the GPU (draws read the target's image, so no upload waits for it) |
| Other compute dispatches | native: built at a token from the engine's objects (GX's compute stage, the particles' counters with it; YEBIS's state) or the user data its writers set (GX's own passes); the game's shaders |
| Clears and target copies | native: tokens from GX's calls, in the view's terms; a whole copy is left unmade while its source keeps the picture |
| Occlusion queries | native: tokens from GX's calls, measured by the renderer's own queries |
| Pipeline drains | native: barrier tokens from GX's calls |
| Labels and fences the game waits on | emulated: recorded by the command processor, written by the host once their submission has run |
| Shaders | decompiled (lifted) to SPIR-V; a few refused programs translated (see below) |
| The rings the CPU writes every draw (params, constant-buffer copies, rewritten vertex data, the middleware's geometry) | on a graphics card in video memory the CPU writes, each while its heap's budget has room (`BBHOST_RINGS_IN_VRAM=0`: host memory); `BBHOST_RINGS_STAGED=1` stages them instead - in video memory the CPU does not map, the ranges a submission's recording wrote copied across from host memory before its draws on a transfer queue of their own, its work waiting for them on a timeline (a card without a transfer-only queue family or timeline semaphores keeps them where they were; `=graphics` stages them with their copies on the graphics queue, a barrier after them, which cost an RTX 4070 2.4-4.3% of its frame rate at 2560x1600 where the GPU sets the pace); an integrated GPU's in its own memory |
| Vertex and index data GX rewrites (its upload heap's renamed copies and ring, dynamic buffers) | copied once, as each draw records, into the vertex stream (below); a dynamic vertex or index buffer's copy-back made by the command processor in stream order |
| Resource identity | GX's, YEBIS's and Scaleform's textures by their objects and generations; vertex and index copies told by GX's Map calls; memory no call tells of (YEBIS's buffers, the engine's own rings) by address, with write tracking |

## Shader lifting

Every shader the game creates goes through the lifter. One it refuses is translated instead, so nothing is lost. The program counts below cover every shader the game ships. The draw shares were measured at the twelve places `tools/area_check.py` visits; elsewhere they are expected, not measured.

| Shader stage | Programs lifted | Draws lifted (12 places) | Left |
|---|---|---|---|
| Pixel | 3,206 of 3,209 | 100% | FXAA3HQ, which needs a whole-wave proof; two debug shaders whose result depends on how the PS4 packs pixels into waves (no exact PC form). None is drawn at the 12 places. |
| Vertex | all 10,116 | 100% | - |
| Tessellation: local, hull, domain | all; the 141 mesh hull sets as native pipelines | 100% | - |
| Geometry, with its export shader | the effects' 4 particle geometry shaders of their 7; none of the models' 1,694 | 100% once its pipeline is built (its draws until then are not drawn) | The models' geometry shaders (cube-map depth, a face a layer) and the effects' two array shaders write a layer, which the lift does not take; the effects' point sprite reads its vertices through a fetch shader. None is drawn at the 12 places. |
| Compute | all 38 in the bundles, and the 6 of the executable's own (GX's and YEBIS's) that the 12 places dispatch | 100% of dispatches | The executable carries 24 more, lifted when first dispatched; none is dispatched at the 12 places. |

A draw whose setup the lifter hasn't seen still falls back to the translator. The exit report counts those by reason, and `BBHOST_LIFT_TESS` and the other switches turn the lifted paths off for comparison.

A lifted vertex or pixel shader reads each constant buffer it reads only at constant offsets (up to 64 KiB; at most 3 such buffers in a vertex stage and 9 in a pixel stage) as a uniform buffer, bound from its first byte; its other buffers, and every translated, geometry and tessellation stage, read storage buffers. The shader reads a uniform buffer with no check, and GCN's buffer loads return 0 at or past the buffer's range. So a buffer the game leaves unbound is bound as a buffer of zeros, and one shorter than what the shader reads (16 bytes of 20, in two of the game's world materials and nowhere else in it) as a copy with zeros after its bytes. A draw whose uniform buffer starts off the device's uniform-offset alignment (64 bytes on NVIDIA; memory a GPU write is still to land on is bound where it lies, which happens when the game's constant buffers have no device-local homes, `BBHOST_GXVK_HOMES=0`), or is shorter and lies where no copy can be taken, draws with the same lifts reading every constant buffer as a storage buffer, made at the first such draw, in which a dword at or past the range reads 0; `BBHOST_CB_STORAGE_LEAN=0` draws it with the pipeline's translation instead, which reads whatever lies past the range. A pipeline whose other stage takes storage buffers alone (a translated one, or a shader of ours in the program's place) is built once more that way too, rather than refused; the log names it, and the game's own draws need none (`BBHOST_TEST_STORAGE_RETRY=1`, a test, builds every pipeline so). Where the GPU is the limit this gives 4-7% more frames a second on an RTX 4070 at 2560x1600 and 6-8% on an RTX 3070 Ti Laptop GPU at 1080p; where the command processor is the limit it is level. `BBHOST_CB_UNIFORM=0` binds them all as storage buffers.

| Step | State |
|---|---|
| Pixel and vertex shaders lifted | done |
| Tessellation lifted, mesh hulls native | done |
| Compute shaders lifted | done |
| HLSL: the lifted SPIR-V printed as HLSL and compiled with DXC to SPIR-V for Vulkan on the player's machine | on by default, compiled behind the game (below) |
| Shaders as editable source, generated on the player's machine from their own game files (never shipped) | a first slice: edited HLSL replaces a stage's module (below) |
| D3D12 (Shader Model 6) from the same HLSL, if ever wanted; D3D11 is not planned, since it lacks the quad operations 703 programs use | later, optional |

## HLSL

Every lift is printed as HLSL (`src/gcn/hlsl.cpp`) and compiled by DXC to
SPIR-V for Vulkan on the player's machine, and the stage takes DXC's module
where it declares the lift's interface and keeps its operations; anything
else keeps the lift's SPIR-V, counted by reason in the exit report. This is
the default, and nothing waits on DXC:

- **A start uses what is ready.** A stage takes DXC's module when the
  translation cache has it, and the lift's otherwise. The first start after
  an install or an update is the lift's throughout.
- **DXC compiles behind the game.** The modules a start did not have are
  compiled by `bb-hlsl` threads (two; one on a machine with fewer than eight
  hardware threads; `BBHOST_HLSL_THREADS`) at the lowest priority, after the
  start's own shader compiles, and kept in the translation cache. On an
  integrated GPU, which shares the CPU's chip and power budget (the Steam
  Deck), they compile only before the first in-game frame and on loading
  screens: beside the world they cost the Deck ~2 fps and a long frame almost
  every second (`BBHOST_HLSL_IN_WORLD=1` lets them run in the world on any
  GPU, `=0` holds them there on any). Their order
  follows the pipeline manifest: what this start's draws took, then what the
  manifests replay (what earlier starts drew, the most recent first), then
  what GX created but nothing drew yet, then predictions and the opt-in
  sweep. A stage a draw takes moves to the front.
- **The switch is at the next start.** A pipeline is never rebuilt live to
  swap a module: the frames are the same either way, and a rebuild would be
  a driver compile in the middle of play. The next start takes DXC's
  modules, and its precompile builds their pipelines from the manifests
  before the world is drawn.
- **The off switch.** The Shaders setting (F9, under PC Settings; HLSL or
  Lifted; the game's System > PC Graphics > HLSL Shaders, On or Off;
  `video.shaders` in `bbhost.toml`) applies at the next start.
  `BBHOST_HLSL=0` is the lift alone, `=1` compiles each module at its first
  use (the start waits for DXC: for checks), `=2` is the default; the
  variable wins over the setting.
- **Compiling up front.** The setup window's Shaders tab shows whether the
  caches were made by this bbhost's translator and for this GPU and driver,
  what the last compile did, and has **Compile shaders now**: bbhost starts
  itself again with `--compile-shaders`, a run with no game and no window
  that starts the GPU and compiles every shader in the game's bundles (the
  debug menu's aside) and every stage and pipeline the manifests name - the
  player's earlier sessions' and the list a release ships beside bbhost
  (`pipeline-list.bin`, [running.md](running.md)) - translations, lifts, DXC's
  modules and the driver's pipelines - into the same caches, on the game's own
  precompile workers. Progress (N of M, the time left; the manifests' and the
  list's pipelines counted in it and on a line of their own), failures by
  reason and the HLSL counts show as it runs, and it ends when every job has;
  Cancel keeps what is done; the window stays live and Play waits for it.
  It runs once, in the descriptor mode the game plays in: a set per draw, or
  bindless with the Bindless descriptors setting at On or `BBHOST_BINDLESS=1`
  (`src/host/bindless.cpp`, `src/host/draw_path.h`), whose
  translations and pipelines differ. Bindless was the default and the compile
  ran twice, once per mode, until bindless was turned off by default
  (2026-12-19); one translation cache could not hold both modes (about 230 and
  245 MiB of its 256 for three places), so a start in the other mode
  recompiled about 3,200 DXC modules behind the game. Each mode now keeps a
  file of its own (`translation-cache.bin` for a set per draw,
  `translation-cache-bindless.bin`: `src/host/shader_cache_files.h`), and a
  start loads only its own mode's. A file holds up to 1 GiB in parts, each
  its index ahead of its entries. A start reads the indexes alone (~100 bytes
  an entry) and each entry as it takes it; a write adds a part of the entries
  made since the last, and every 32 parts, at the cap or after an entry that
  did not read back it writes the file again as one part - the entries the
  start took first, in the order it took them (so the next start reads it
  front to back), then the others, past the cap the oldest of those left out.
  Until v0.2.40 the file was read whole and held while the game ran (255 MiB,
  the Steam Deck's 16 GB included), written whole at every save (a minute
  apart while new places brought DXC modules: 246 MiB for half a MiB new),
  and its 256 MiB cap was 96% full after the twelve places of the tour, so a
  longer session left out what the next one needed and compiled it again.
  When the caches are missing, or were made by another bbhost's translator or
  for another GPU or driver, the window recommends it - on the Shaders tab and
  in a line on the main tab, each with its button and the time it is likely
  to take (the last compile's, else a guess: about 2-3 minutes on a Steam
  Deck); it never starts by itself. The run logs to
  `<data>/bbhost/shader-compile.log` and records its result in
  `<data>/bbhost/shader-compile.txt` before its last lines, with the id of
  the run the window started; a window that did not get those lines takes
  the result from that record, never from an earlier run's. On the RTX 4070
  it takes ~60 s (3,281 shaders, 3,682 DXC modules, 16 workers), on a
  laptop's RTX 3070 Ti (Ryzen 7 6800H, Windows) ~90 s and on the Steam Deck
  ~150 s. What it does not do is
  a first session's first sight: the variants a draw makes (clip-discard pixel
  shaders, vertex layouts, the eboot's own programs, the tessellation LS
  pipelines) come from the pipeline manifest, which only earlier sessions
  fill; a first tour after it built as many pipelines on arrival as a cold
  start (25 vs 27-31). Its gain on a new install is a first session already on
  DXC's modules with no compiling behind it (CPU ~385% against ~470%).
  Skipping it costs nothing: the background path does the same over the first
  sessions.
- **Edited shaders.** `BBHOST_HLSL_DUMP=1` writes each module's HLSL to
  `<data>/bbhost/hlsl-dump/` (or `BBHOST_HLSL_DUMP=<dir>`), and an edited copy
  in `<data>/bbhost/shaders/` - or a plugin's source (plugin API 27,
  [plugins.md](plugins.md)) - replaces that stage's module when it compiles,
  declares the lift's interface and validates ([modding.md](modding.md#shaders)).
  The source is generated from the player's own game files and stays on
  their machine; none is committed or shipped. Edited shaders apply while the
  game runs: a program's sources are named by one salt, the hash of their
  identities, which goes into the keys of its draws, dispatches and lifted
  stages, so a change builds that program's pipelines again and a return to
  an earlier source finds them; a new source is compiled for the variants
  met before it takes effect, and none of it is kept in the manifests or the
  caches' files. A plugin's shaders read numbers of its own from a small
  buffer by device address, uploaded in command order at a frame's start.

- **What the HLSL is.** The lifter's SPIR-V stays the shader's IR of record:
  typed values in structured control flow. The printer reads it back and
  writes one statement an operation, values named by their SPIR-V ids,
  resources and stage variables by the engine's names, and constant-buffer
  loads annotated with the member they read
  (`// cbSceneParam.VC_MatrixViewProj[0].x`). Constant buffers are
  `ByteAddressBuffer`s read a dword at a time, as the lift reads them.
- **Exact by construction.** Every operation is spelled the way DXC lowers
  back to the lift's instruction: floats are `precise` (NoContraction); where
  HLSL's spelling is another instruction - `sign`, `ldexp`, `mad` (which DXC
  makes a fused multiply-add a driver must not split), `fmin`/`fmax`, the
  half packing, bitfield extracts, carries, borrows and wide multiplies - the
  operation is inline SPIR-V (spelled out instead, the wide multiplies made
  modules the NVIDIA driver's compiler refused); the
  helper-lane query is the built-in, which keeps `discard` an `OpKill`; quad
  operations are `QuadReadLaneAt`/`QuadReadAcross*`; an invariant position
  (`BBHOST_VS_INVARIANT=1`) keeps its decoration. Each compiled module is
  checked against its lift: the same descriptor bindings, stage interface
  and specialization constants, and no float, image, quad or discard
  operation the lift does not have.
- **Tessellation and compute.** The LS is a vertex shader with an array
  output, the domain shader takes its control points as an `OutputPatch`,
  and the game's hull - one body each control point runs, a barrier, then the
  patch's factors - becomes HLSL's control-point and patch-constant
  functions from that one body. Compute lifts print too (raw addresses as
  `vk::RawBufferLoad`/`Store`, their counters as `InterlockedAdd` on a
  `vk::BufferPointer`).
- **Offline checks.** `gcn2hlsl` lifts every program in the bundles as the
  renderer does, prints, compiles and validates it: 13,318 of 13,318 vertex
  and pixel lifts, 450 of 450 tessellation stages, and the compute lifts;
  with `--runtime-offsets`, as on a device with maintenance8, 89 pixel
  shaders sample with a run-time offset, and those compile too.
  `hlsl_equiv` runs each lift and its DXC module on the same random inputs on
  lavapipe and compares the outputs bit for bit: 13,308 of the 13,318 vertex
  and pixel lifts identical, 10 differing only in the bits of NaNs (which
  Vulkan leaves to the implementation), none otherwise; the 89 with run-time
  offsets identical; all 450 tessellation stages identical (a domain shader
  behind a generated hull, a hull with its outputs stored from inside it,
  since random constants give factors that cull every patch).
  `tools/hlsl_verify.py` replays captured draws and dispatches with DXC's
  stage against the lift's: identical on lavapipe and on an RTX 4070, and
  `hlsl_equiv --compile` asks a device's compiler to build every compute
  module.
- **In game.** At the title screen, every lift through DXC, the frames equal
  the direct path's except the animated menu highlight, which differs between
  any two runs. The default, on twelve places of a save that reaches the Old
  Hunters areas (an RTX 4070 at 60 fps; two rounds against the lift alone):
  - *A first start* (no caches) draws with the lift's modules throughout,
    and its first-sight hitches are the lift's. Meanwhile two `bb-hlsl`
    threads compile ~3,360 modules: ~435 s of their time, all done ~250 s
    after the first was queued (~60 s of that waiting for the start's own
    compiles). The process's CPU is ~470% against ~385% while they run, and
    its memory up to ~0.6 GiB higher; when the queue empties ~0.4 GiB of
    DXC's heap goes back to the system (glibc's `malloc_trim`).
  - *The next start* takes DXC's module for every stage met before (~3,380;
    a few new ones keep the lift and compile behind). The pipeline manifest
    builds their pipelines at the start, though the driver has never seen
    those modules, and no pipeline is built during play.
  - *From then on* every stage is DXC's: every frame within the runs' own
    noise at all twelve places (24 of 24), the frame rate the same, nothing
    compiled. Against the same build with `BBHOST_HLSL=0` the GPU is busy
    2-5% less at five places (DXC's optimized code) and more at none.
  Compute dispatches take DXC's modules too.
  - *A Windows laptop* (RTX 3070 Ti Laptop GPU): after Compile shaders now,
    every start at 60 fps with no stall after the first in-game frame, the GPU
    busy ~4.5% less than with the lift (409-415 against 429-430 ms/s), the
    frames within the runs' own noise; its driver builds every lift and every
    DXC module of the game (`gcn2hlsl --sweep`: none refused).
  - *The Steam Deck*: after Compile shaders now, 60 fps as with the lift, and
    GPU-bound (uncapped) 66.6-67.1 fps against the lift's 66.5-66.9. A first
    session's compiles beside the world cost it ~2 fps and a long frame almost
    every second, hence the hold on an integrated GPU (above): with it a first
    session's world holds 60.0 fps (p95 16.8 ms, as the lift's own first
    start does), and an install that skips Compile shaders now takes DXC's
    modules a few hundred at a time, compiled over the title, the menus and
    the loading screens of its next starts.
- **Halves on a device that rounds them itself.** GCN's
  `v_cvt_pkrtz_f16_f32` rounds toward zero. On a device that converts that
  way inside a module and keeps f16 denormals (RADV, so the Steam Deck) the
  lift uses the device's conversion, two operations a pair instead of ~6
  integer operations a component. `BBHOST_HALF_NATIVE=0` keeps the integer
  form, which a driver cannot fold (RADV's compiler drops some f32-to-f16-to-f32
  round trips the native form leaves to it); on the Deck it cost ~1.8% of the
  frame rate GPU-bound (65.3-66.0 against 66.6-67.1 fps uncapped), so the
  device's own rounding stays the default. The module asks for that rounding
  for 16-bit floats alone, so a device must also let f16's rounding mode
  differ from f32's (`roundingModeIndependence` not `NONE`): Intel's drivers
  report `NONE` (the Arc's under Windows, and Mesa's ANV), and with the native
  form an Arc B580 drew the lights' accumulation wrong (blue blocks, then a
  blown-out frame); there the integer form is the default, and the log's `f16
  rounding toward zero by the device` line names the device's independence.
- **A driver that refuses DXC's module.** A pipeline the driver will not
  build from DXC's modules is built again from the lifts' own: a graphics
  pipeline whole or from its libraries, the native hulls' included, and a
  compute pipeline from the lift's module and then from the translation. No
  draw or dispatch is lost to the switch. A stage refused once takes its
  lift's module at once in the pipelines after. The exit report's HLSL line
  counts the refusals by what was being built; `BBHOST_TEST_HLSL_REFUSE=1`
  makes every such pipeline a refusal, to run the path on a driver that
  refuses none (the RTX 4070 here builds every module since the carries and
  wide multiplies were spelled out).
- **DXC.** bbhost loads libdxcompiler (`dxcompiler.dll` on Windows) at run
  time - the one `BBHOST_HLSL_DXC` names, else the one beside the executable,
  which every package carries (DXC's v1.9.2602 release, pinned and checked by
  `tools/fetch_dxc.sh`), else the system's - and needs nothing else of it (not
  `dxil.dll`). A library that does not compile to SPIR-V is passed over;
  without one the switch keeps every lift, counted as "DXC not found". A
  module costs DXC ~65 ms median (-O3, eight at a time on this machine), once:
  the result is kept in the translation cache. A sample's run-time offset,
  which Vulkan allows with maintenance8, is one thing DXC's own validator
  refuses with no option to allow it: such a module is compiled without that
  validator and validated by bbhost with SPIRV-Tools, with the offset allowed
  (the Windows build has SPIRV-Tools for it too; a build without keeps the
  lift).
- **Drivers.** `gcn2hlsl --sweep --app0 <game folder>` lifts every program as
  bbhost does on the machine's GPU, compiles it through HLSL, and has that
  GPU's driver build both the lift's module and DXC's into the pipelines the
  renderer makes of the stage (its graphics pipeline libraries, then a fast
  and an optimized link; a game hull's three stages as one native hull
  pipeline), printing what it built and refused by stage and every DXC module
  refused where the lift was built - the stages the in-game fallback would
  give back the lift. The pipeline state the modules do not say (target and
  vertex formats, the neighbouring stages) is made from their interfaces.
  On lavapipe with the validation layer and on an RTX 4070 every one of the
  13,858 lifts and its DXC module was built (171 hull sets among them).
  `tools/package_hlsl_sweep.sh` makes a kit that runs it on another machine.

## What comes next

- The completions the game waits on (GX's block pools and command arena, Map,
  query results) from the host's own submission timeline rather than labels,
  after which the PM4 command processor only orders work.
- Guest memory off the GPU, the way the PC engine's resources are API objects
  filled by copies: a default buffer filled after its creation copied at each
  fill; the imports then go, the windows with them.
- Edited shaders with textures or samplers of their own (a descriptor set
  kept for them in every pipeline layout), and an edited shader for some draws
  of a program and not others.

### Window imports and the textures' sources (a design note)

The game's GPU-visible memory is imported a 16 MB window at a time on a
graphics card (above), not whole. When windows were first tried there, 1.0-1.3
GB stayed imported and every arrival in an area had a longer first frame: what
the GPU had copied from the whole import became copies on the CPU, into upload
staging, and many of them ran on the command processor or had it wait. Each is
gone from there now, or gone altogether:

- The buffer shadow's mirror pages (8,552 pages, 534 MB at Nightmare of
  Mensis' arrival, 130-160 ms of its first frame) are copied by threads of
  their own (`bb-pagecopy`, `BBHOST_SHADOW_COPY_THREADS`). The game's vertex
  and index buffers are bound by handle now, and the whole 12-place tour takes
  697 pages.
- Those buffers' own copies in video memory (140-400 MB in an area's first
  frames, 48-130 ms there) are filled by the same threads, while the command
  processor records on.
- Copy tokens' sources, about 2 GB a run then, are captured where GX writes
  them: one is left in the tour.
- Texture uploads read the texels detiled on the prep pool as each texture is
  made, not its tiled bytes, and a texture made ahead of its first bind is
  uploaded at the first submission after its texels are ready, with no wait
  (`BBHOST_GXVK_AHEAD_DEFER=0`: at its creation). The command processor waited
  18 times in the tour, for 0 ms in all, against 350-450 times and 150-180 ms.
- The records and counters of the GPU's particles, and the arguments a count
  is copied into, have video memory of their own (`BBHOST_PARTICLE_TWINS`,
  `BBHOST_COUNTER_TWINS`), and the vertex data GX rewrites is copied as each
  draw records: nothing imports a window for them.

Over the tour an RTX 4070 then imports 22 windows, 59 ms of the driver's time
in all, against 1.4 s at the start for the whole; 14 idle ones were let go and
7 of those wanted again. What still reads the game's memory where it lies, by
the census (`BBHOST_IMPORT_CENSUS=1`): default buffers made empty and filled
later, bound as vertex or index data, a few hundred constant-buffer and
structured-buffer reads, the labels written in the GPU's order, and the copies
whose source a GPU write is still to land on.

### Resolving draws where their command lists are finished (a design note)

The command processor limits the uncapped frame rate at the heaviest scenes -
at Nightmare of Mensis about 11 ms of its CPU a flip for 1,270 draws, against
8.4-8.75 ms for 913 at Central Yharnam - and the next large step for it would
be to stop visiting draws: each GX command list's draws resolved, and recorded
into Vulkan secondary command buffers, on the thread or pool that finished it
(GX's FinishCommandList and ExecuteCommandList(s) are source,
`src/decomp/gx/command_list.cpp`), the command processor checking each list
against what ran before it and stitching the lists in order. It is not being
built yet; the reasoning, as measured on the development machine:

- **Recording is already off the command processor.** `bb-record` replays its
  packets, ~2.3 ms of work a flip at Mensis. Secondary command buffers as such
  would spread work that is not on the critical path; what costs the command
  processor is resolving each draw.
- **Moving pieces of it to the GX call does not help.** Two experiments did:
  a draw's CPU-written constant buffers copied at the call, and each stage's
  key bindings (its T#s' words, image types and views, its samplers' modes)
  resolved there. Both were correct and neither shortened the command
  processor, while the GX threads paid 0.5-1.5 ms a flip for them. Its cost is
  reading each draw's data - 116-135 last-level cache misses a draw, a quarter
  of them its lookahead's prefetches of what the GX threads wrote - and a piece
  moved to the call is replaced by reading what the call wrote. Only a command
  processor that no longer visits each draw gains.
- **What could leave it.** Of its time at Mensis ~19% does not depend on the
  order of execution (pipeline keys, vertex formats, user data, the token
  lookahead, building packets), ~16% needs only a check per list (the buffer
  shadow's placements, texture views), ~22% must stay in order (copy tokens
  and copy-backs, the packet walk with its labels and waits, render targets
  and passes, the GPU-write tracking and copy versions, tessellation,
  submission), and the draw path's own code, ~42%, goes with whichever of these
  it serves. Keeping the serial work (~1.4 ms) and adding a check, the barriers
  and an execute per list, 7-9 ms a flip could leave it, realistically 4-6.
- **What has to stay serial.** Labels and waits (a list splits at each wait,
  and the draws after it are resolved only once the command processor has
  passed it), the submission and flip order, copies and dispatches between
  lists, the buffer shadow's imports, GPU-write tables and copy versions (each
  list's read ranges checked against the GPU writes and imports since it was
  resolved), and render targets - their surfaces, layouts, clears and
  barriers, which go only between secondary command buffers, so a list splits
  at every target change, barrier, clear, copy or wait.
- **Why it waits.** The main loop's own frame is ~10.1 ms at both places, so
  at Mensis the command processor needs only ~1 ms less to stop limiting it
  (+10-12% there), and every millisecond after that shows nothing until the
  main loop is faster; Central Yharnam is limited by the main loop already. A
  paced frame rate gains nothing, the CPU time moves to other threads rather
  than shrinking, and a four-core machine has no spare thread for it. It is
  the step after the main loop is under ~8-9 ms.
- **Its risks.** State that changes between a list's finish and its
  execution - the command processor runs about a frame behind: streaming,
  area entry, render-to-texture within a frame, resolution changes - which
  needs a mode that resolves both ways and counts disagreements;
  dynamic-rendering inheritance per secondary; descriptor and command pools
  per thread, alive until their submission retires; the pipeline cache and
  its compiles from many threads; resolving on the GX workers would lengthen
  the barrier the main loop waits in for their jobs; the drivers' cost for
  hundreds of secondaries a frame; and the tools that assume the command
  processor resolves each draw (F12 captures, `tools/glitch_hunt.sh`,
  `BBHOST_GX_COST`, `drawreplay`). Its first step would be a compact command
  per draw, built at the GX call in place of the token's sparse records.
- **Measured where the command processor limits.** At Kyo's save in Central
  Yharnam on a Radeon 8060S (165 fps, the command processor 96% busy, the
  main loop's own work 4.4 ms) 42% of `bb-cp0` is per-list work, 31% per-list
  work with a check, 20% in order; ~1,390 draws a flip fall into ~67 runs of
  one GX context each, and the command processor reaches most draws two flips
  after their GX call. The split, the runs (`BBHOST_LIST_RESOLVE=runs`) and
  the order to build it in are [list-resolve.md](list-resolve.md).

**Draws committed ahead and spliced.** The segments below are built on
this: a pool of host threads (`bb-list0`, `bb-list1`) takes each GX-native
draw a GX thread has
stored and commits it ahead of the command processor through the draw path
itself, in a list mode - a run part's draw (as the run commit's parts make
them) with its own packet, its params blocks kept as contents, its constant
buffers' copies in an arena of its own, the targets the command processor last
looked up for the same target names, and the caches - the GX buffers kept as
twins too - read through their readers' paths under a lock their writers take
exclusive (`src/host/cache_rw.h`). The table of the GPU writes still to land,
asked at every binding, is one any thread reads without a lock
(`src/host/page_serials.h`).
A target let go leaves its map under that lock too, and its object stays
readable for longer than a commit may use what was published of it. Memory the
game keeps a table in is read by the command processor alone, which knows the
writes still on their way to it: a draw that needs one is left to it.
Whatever only the command processor's place in the walk answers - the pass,
the barriers owed for what the draw samples, owed clears, a texture's refresh in
the recording it lands in, occlusion queries, a cached set
still being the cache's, a home with a copy pending (one bound by its handle,
or one a range is read inside by address, which must still be the home the
command processor's own lookup would find there) - is noted, not read. At
the draw's token the command processor checks those notes against the run it
has open (the run's first draw drawn as before: its targets looked up, its
pass begun), makes the refreshes as it would, copies the params into the
recording's slots and appends the packet; any draw not committed, or whose
checks fail, is drawn as before, counted by why. A draw that reads an answer of
the walk's order (copy versions, GPU writes, the buffer shadow's mirrors,
twins) is not committed, so the constant buffers' homes
(`BBHOST_GXVK_HOMES=1`) are what give it most of its draws.
`BBHOST_GXVK_LISTS=segments-compare` (below) draws every draw as before and
compares each draw the splice would have taken with the commit, field by
field; the pool's threads keep cores of their own (`BBHOST_GXVK_LIST_CPUS=off`:
anywhere). On lavapipe at Central Yharnam with the homes on, the splice alone,
before the segments, committed 64% of the draws and the command processor
spliced 55%; its compare found 0 of 52,269 draws different, and the frames were
within the noise of the homes alone.

**A draw belongs to its own frame, not to the one the command processor is in
while the pool commits it.** The pool is often a frame ahead, so whatever a
frame says to its draws or takes from them is not asked at the commit: it goes
into the commit's notes (`ListNotes::Place`) and the splice does it - the
upscaler's notes of the camera and of the velocity map's scales, the
characters' capture's viewport, whether bbhost's own reflections are due before
the draw. The upscaler's sub-pixel offset is one of them. Each frame has its
own, by the frame's number (`src/host/frame_offsets.h`): the command processor
sets those of the next six frames where the upscaler runs, a commit takes the
one of the frame its draw was called in, and the splice asks whether that is
the one a draw made there would take - after a change of the upscaler or of
the render size it may not be, and the draw is made in order ("another frame's
offset" among the reasons). The number is the game's own (`src/hle/gx_frames.h`):
GX counts the frames it begins and those its render thread has played, and the
flip carries the next one's to the command processor. The flips so far would
not do: the play of a frame, with its flip, goes on while the next is recorded,
so a frame's draws would carry the number before theirs whenever the play
waits - whenever the command processor or the GPU is what holds the game back -
and all of them would be made in order. The report's line "frames:" counts the
draws whose number is not their place's. Up to v0.2.40
there was one offset, moved on where the upscaler ran. Above a frame cap the
pool committed a good part of a frame before that, so those draws had the
offset of the frame before and the rest of the frame its own, and the upscaler
was told one of the two: with TAA, DLSS or FSR 3 the static world's edges were
softer than they had to be. `BBHOST_UPSCALE_JITTER=0` against the default, and
`BBHOST_GXVK_LISTS=segments-compare` (its "dynamic state"), show it.

**And it is made by the rules at its place.** Beside its records and the
caches a draw is made by what every draw of a frame shares: the 3D scene and
its depth as learned (whose draws are the camera's), the mip bias those take
under an upscaler, whether the upscaler ran and the scene was drawn in the
last eight flips, the settings and a few switches (`src/host/frame_rules.h`).
The command processor learns and changes them draw by draw. A commit notes the
rules it was made by - it is given up when they are others as it ends than
before it began ("rules changed" among the pool's reasons) - and the splice
asks for the same ("other rules"), else the draw is made in order. They are
equal from one frame to the next, so nothing is given up where nothing
changes. v0.2.41 asked only for the offset: where an upscaler was switched on
or the resolution changed, one or two frames had draws of both kinds, with the
mip bias and the characters' motion or without. With 43 settings changed in
play and `BBHOST_GXVK_LISTS=segments-compare` that was 13,201 of 12.5 million
draws on an RTX 4070 and 5,675 of 5.7 million on a Steam Deck.

One thing is learned mesh by mesh: that the game moves it (its first draw in
the velocity pass), from when on its G-buffer draws store their corners for
the upscaler. A commit made before that notes the mesh it asked for in vain
and how many were known; where more are known at its place the splice asks
again, and a mesh that has become one of them is drawn in order
(`src/host/moving_meshes.h`). Without it a character that had just come into
view was without its own motion for a frame more. And the comparison leaves
out a segment's draws whose settings changed after the segment was looked at:
spliced, they are in the recording by then ("not compared" in its line).

**Segments (`BBHOST_GXVK_LISTS=segments`).** A list a GX context finishes
comes to the pool as the draws its context recorded, in order, and a pool
thread cuts it into segments: draws one after another in the list's command
buffer - nothing between their tokens the command processor does in order -
into the same targets and pass, each committed. A segment's first draw is left
as the splice has it (it opens the command processor's run and pass); for the
draws after it the pool writes their params blocks into its own region of the
params buffer and merges what each noted for its splice. At the first of those
draws the command processor checks that the stream holds the segment's tokens
as recorded, checks the segment once as the splice checks a draw, and appends
one op; the tokens of its other draws are given back as the walk meets them,
without being read. The recorder replays the segment's packets into the
command buffer from that op, chained - on an RTX 4070 as well as the pool
recording them into a secondary command buffer that the recorder executed,
within noise, with a little less GPU time and a quarter of the pool's work a
draw, and with no pass ended and begun again around them. A segment
whose checks fail goes back to its draws' own splices, counted by why. The
pool's constant-buffer copies take the last 16 MiB of the command processor's
ring, which keeps the rest while the pool runs, so on a card with a small
window of video memory the CPU writes both stay in video memory (in host
memory the GPU read them across the bus: +11% GPU time on an RTX 4070).
Their tables - the vertex and resource tables a draw's user data points at -
take 16 MiB of their own behind GX's tables ring in the same way. All three -
copies, params blocks and tables - lie in segments (1 MiB; 1,024 params
blocks) a pool thread owns from the moment it takes one until it takes the
next, each taken again only once no commit made in it can still be spliced and
the recordings its commits went into have run (`src/host/list_segments.h`,
`src/host/gx_tables_ring.h`); the splice first marks the segments a commit
used with the recording it goes into, then asks whether one was taken again;
and the command processor's part of the tables' ring waits, at a lap, for the
recording that last placed in a segment to have run. (Until 2026-11-13 a pool
thread kept a chunk of the shared ring until it was full - across a rest at a
frame cap too - and could write over tables the ring had handed out since.
Until v0.2.42 a thread that stood still for more than a few flips in the
middle of a copy could lose its segment to another, and the splice asked
before it marked.)
Unset, the switch follows the constant buffers' homes: segments where the
homes bind by handle - since v0.3.0 on every device - off elsewhere with
the reason in the log;
the pool needs 6 hardware threads or more.
`BBHOST_GXVK_LISTS=segments-compare` draws everything in order and compares
each draw of a segment that would have been spliced with its commit. On an RTX
4070 with the homes on, uncapped, the command processor's time a flip fell
27-31% at Old Yharnam, the Nightmare of Mensis and Cainhurst's courtyard, at
0.35-0.5 us a spliced draw, and the frame rate rose 5-11% at Old Yharnam,
where the command processor had been the limit.

**On by default with a card with room (`BBHOST_GXVK_HOMES` unset).** The
constant buffers' homes - and with them the segments and the copy-back
captures they take - are on by default with a graphics card with room, or one
with small video memory that has 5,000 MiB or more free at the start, and
since v0.2.40 with less free too, the homes then in host memory
(`BBHOST_GXVK_HOMES_SMALL`, below), and since v0.3.0 with tight
memory, in host memory as well - at any frame rate since v0.2.40; before it, under Linux, only where the frame rate could
gain from them, above 60 (a fixed rate above 60, or Display-Limited on a
display above 60 Hz), which `BBHOST_GXVK_HOMES_RATE=0` keeps. Since v0.2.40
the homes are also on by default on a smaller integrated GPU under Linux (a
Steam Deck; `BBHOST_GXVK_HOMES_APU`, below), and since v0.2.42 under Windows
too, the segments with them (the pool on a smaller integrated GPU, below), as
on an integrated GPU with 8 GiB of video memory or more under both. The pool
takes its threads from the CPUs the process may run on (its CPU affinity, so a
`taskset` counts): two from 16 hardware threads, one from 6 (from 8 until
v0.2.42), none under 6, where the homes go on alone. With fewer threads the old path's command
processor competes with the game's own, and the homes win more: with the game confined to 8, 6 and 4 hardware threads of an RTX 4070's
Xeon (uncapped, alternating runs) they ran Old Yharnam 51%, 9.0% and 1.4%
faster than the old path, Central Yharnam 5.1%, 5.5% and 2.8%, the sewer pit
6.7%, 4.2% and 5.1%, the slowest frames no slower. Under
Windows on an RTX 3070 Ti Laptop GPU with the game on 8 hardware threads
(`start /affinity FF`) the default ran Old Yharnam 42% faster than the run
commit and the other four places 3.2-6.3%, the process 19-51 points of CPU
lower but at Old Yharnam. With six (`/affinity 555`, six cores) one pool thread
beside the homes, uncapped, against the homes alone: at 1080p, where the GPU
was the limit, Old Yharnam, Central Yharnam and the Nightmare of Mensis within
1.3% and the 99th percentile 9.7, 8.4 and 11.0 -> 8.0, 7.0 and 7.9 ms; at
640x360, where the processor was, +15.9%, -5.5% and +6.1% and 9.5, 7.3 and 10.3
-> 6.8, 6.9 and 7.8 ms. (At Central Yharnam the pool's duty found resting 3-6%
faster and its frames less even, and kept working.) With four the pool thread
ran 2.6-7.2% slower at 1080p with the same slowest frames, so none is started. On Linux at 60 and below the frame
waits for its limit anyway: the pool rests at the cap, and the homes cost
nothing measured there (`BBHOST_GXVK_HOMES_RATE`, below). On Windows, where the run commit is on by default, the
homes take its place at any frame rate: the run commit gives way to them and
the pool rests while a cap holds the frame (its duty rule, below). At a true
60 on an RTX 3070 Ti Laptop GPU (1080p, alternating runs) they took 15-33
points of CPU less than the run commit at Old Yharnam, the Nightmare of
Mensis, Cainhurst's courtyard, Central Yharnam and the sewers under it, the
frame rate (59.7-59.8) and the slowest frames the same. On a card with
small video memory the homes take the pool's budget (128 MiB, as on a card
with room) and the game's memory is still imported a window at a time; under
5,000 MiB free they lie in host memory since v0.2.40 (in video memory, on a
4 GB card the pool pushed images into host memory) and stay off with
`BBHOST_GXVK_HOMES_SMALL=0`, unless `BBHOST_GXVK_HOMES_BUDGET_MB` gives a
budget (video memory within it). A 6 GB card has
more: acted out at 5,000 MiB free (`BBHOST_TEST_VRAM_MB=5000`, the
device-local types held to it too) the homes ran Old Yharnam 36.5% faster
than the run commit under Windows on an RTX 3070 Ti Laptop GPU (the other four
places 2.6-4.7%, the GPU's time no longer) and 24% faster than the old path
on an RTX 4070 under Linux (the Nightmare of Mensis 6.3%, Central Yharnam
level, the GPU's time 2.6% longer), no image pushed to host memory.

**The setups the rule left on the old path: one switch each
(`BBHOST_GXVK_HOMES_RATE`, `_APU`, `_SMALL`).** Linux at 60 fps and below
(until v0.2.40), a card under 5,000 MiB free (until v0.2.40), a card taken as
one with tight memory (until v0.3.0; none since v0.2.42 but by
`BBHOST_TIGHT_MEMORY=1`, below) and an integrated GPU (a smaller one until v0.2.40
under Linux and v0.2.42 under Windows, one with room until v0.2.42) kept the path before the homes by
default: each of their constant buffers was resolved through copy versions,
twins and pending GPU writes on the command processor (and under Windows the
run commit is on there). Each has a switch: 0 the rule before, 1 its homes on by default
there, 2 (or `compare`) its homes made there in compare mode - today's path
bound, each binding checked against the home's mirror. Unset, the rate's is 1
since v0.2.40, `_SMALL`'s 1 since v0.2.40 under 5,000 MiB free and since
v0.3.0 with tight memory, and `_APU`'s 1 on an integrated GPU (a smaller one, such as a Steam
Deck, since v0.2.40 under Linux and v0.2.42 under Windows; one with room since
v0.2.42). Measured with alternating runs on an RTX 4070 (Linux) and the
laptop's RTX 3070 Ti and Radeon 680M (Windows):
- `BBHOST_GXVK_HOMES_RATE=1` (the default since v0.2.40), Linux at 60 fps
  and below, the pool resting at the cap: at a true 60 at Old Yharnam, the Nightmare of Mensis, Cainhurst's
  courtyard, Central Yharnam, the sewer pit and the Hunter's Dream the frame
  rate and the slowest frames stayed the same and the process's CPU within its
  run-to-run noise, and at 30 fps the same at three of them. The one cost
  found is the copy-back captures on the GX threads, 0.09-0.15 ms a flip.
- `BBHOST_GXVK_HOMES_APU=1`, an integrated GPU at any rate, its homes
  device-local where it has 8 GiB of video memory or more and in host memory
  on a smaller one: the Radeon 680M (the run commit giving way, GPU-bound at
  40-44 fps) ran 0.3-0.6% faster, the slowest frames the same or better. On a
  Steam Deck the homes in host memory first cost the command processor
  0.5-0.9 ms a flip at its 60 fps profile and 1.3-3.2 ms at 30 - the old path
  reads GX's buffers in place there - and at the APU's 15 W limit that power
  was the GPU's. With their copy-backs settled by the CPU (below) and the
  captures' ring at 8 segments, the homes took 0.1-0.4 ms of GPU time a frame
  off at both profiles (Old Yharnam, the Nightmare of Mensis, Central Yharnam;
  the runs at 30 in both orders), the frame rate, the slowest frames and the
  APU's power the same, the command processor's time the same but at Central
  Yharnam at 60 (+0.15-0.25 ms), for 112 MiB of host memory: on by default on
  a smaller integrated GPU under Linux since v0.2.40, and under Windows since
  v0.2.42, with the pool (below). On an integrated GPU with 8 GiB of video
  memory or more they are on by default since v0.2.42, with the pool, whose
  draws bind GX's buffers' copies in video memory there: the 680M as it is
  (10.8 GiB), against the run commit, ran the same at 960x540 uncapped, where
  its GPU is the limit (Old Yharnam 75.1 and 74.9 fps, Central Yharnam 70.1 and
  69.6, the Nightmare of Mensis 59.1 and 59.6), its slowest frames (the 99th
  percentile) down from 17.4, 17.5 and 20.2 ms to 14.7, 15.4 and 18.1. At
  640x360, its GPU still the limit, it ran 88.2, 80.7 and 67.6 fps instead of
  88.5, 81.2 and 69.3, the slowest frames 12.5, 13.4 and 16.1 ms instead of
  15.0, 14.9 and 17.8, and the command processor's thread was busy 41, 37 and
  30% of the time instead of 70, 59 and 56. (In v0.2.35 a Radeon 8060S had run
  Central Yharnam uncapped 2-6% slower with them.) `BBHOST_GXVK_HOMES_APU=0`
  turns them off, `=1` on.
- `BBHOST_GXVK_HOMES_SMALL=1`, a discrete card under 5,000 MiB free or with
  tight memory, its homes in host memory - unset, the same since v0.2.40 under
  5,000 MiB free and since v0.3.0 with tight memory (`=0` the switch back for
  both). (Up to v0.2.41 a card with under 12 GiB in all its heaps - a 4 GB one
  in a PC with 16 GB of memory - was taken as one with tight memory; since then
  only `BBHOST_TIGHT_MEMORY=1` takes a card so.) With tight memory GX's buffers
  are bound by handle beside them, where the game keeps them, as on a Steam
  Deck: the pool commits no other draws (it took 92% of them), and nothing more
  is held. The laptop's RTX 3070 Ti acted out as such a card
  (`BBHOST_TIGHT_MEMORY=1 BBHOST_TEST_VRAM_MB=3245`, 1080p, uncapped) ran Old
  Yharnam at 43.0 fps against 42.1 on the path before, the run commit's,
  Central Yharnam at 32.0 against 31.4, Vicar Amelia's room at 85.9 against
  82.1 and the Nightmare of Mensis at 22.3 against 22.3: either way its GPU, the
  limit, read every mesh across the bus. With a 4 GB card
  acted out (`BBHOST_TEST_VRAM_MB=2950`,
  1080p) the RTX 4070 under Linux ran Old Yharnam, Central Yharnam and the
  Nightmare of Mensis 1.9-2.7% faster than the old path uncapped and the same
  at 60 (59.9, the slowest frames the same), and the laptop's RTX 3070 Ti
  under Windows Old Yharnam and Central Yharnam 1.6% faster than the run
  commit uncapped and the same at 60 (59.8, 4-6 points of CPU less); the
  Nightmare of Mensis, past the acted-out card's memory, ran bimodal on both
  paths there. Until v0.2.40 it stayed off by default: the laptop had lost
  6-15% at a true 60 at Old Yharnam and Central Yharnam, the GPU's time up by
  half or more (below), and as much with the homes device-local
  (`BBHOST_GXVK_HOMES_MEMORY=device`) - a loss v0.2.40's path no longer
  shows - and 15% at 60 at the Nightmare of Mensis, the pool resting there
  while the command processor held the frame back, gone with the pool's duty
  rule of v0.2.40 (`BBHOST_GXVK_LISTS_REST`, below).

**The pool on a smaller integrated GPU (since v0.2.42).** A Steam Deck's
draws read GX's vertex and index buffers where the game has them, so the pool,
which commits no draw whose vertex records no GX buffer's handle binds, had
nothing to commit there. Now a handle names the game's own memory there
(`BBHOST_GXVK_IN_PLACE`, under "Buffers (the first stage)" below) and the pool
runs by default, with one thread: it commits 84% of the draws, and two thirds
of all draws are spliced. In alternating runs at Old Yharnam, Central Yharnam,
Vicar Amelia and the Nightmare of Mensis, against the draws' own look-up of
that memory, uncapped: at 1280x800 the slowest frames went from 29.2, 26.0,
17.8 and 32.3 ms (the 99th percentile) to 22.7, 21.5, 17.5 and 24.8, the frame
rate up 2.0, 0.8, 0.5 and 0.2%; at the 60 fps profile (960x600 shown at
1280x800) from 24.0, 20.2, 13.8 and 27.4 ms to 18.9, 18.0, 14.5 and 21.0, the
frame rate +4.8, +0.3, -1.2 and +0.9%. At a cap of 60 there the two are level
(59.8 to 59.9 fps at three places either way), and at the Nightmare of Mensis,
which does not hold 60, it runs 55.7 fps instead of 54.5. At the kit's own 30
fps the two are level (30.05 fps at all four places, the GPU's time and the
slowest frames the same). A first start's longest frame on arriving somewhere
and the memory in use stayed as they were. (Handles that named copies of the
buffers gained nothing over this, took up to 576 MiB and 192 MiB more for their
uploads' staging, and made the first frame after a load 285 ms long at the
Nightmare of Mensis where it is 164.) `BBHOST_GXVK_BUFFERS=0` goes back to the
draws' own look-up, and the pool stays off with it (under Windows
`BBHOST_GXVK_HOMES=0` beside it brings the run commit back, the whole path of
before). Under Windows the pool takes the run commit's place: a Radeon 680M
acted out as a smaller integrated GPU
(`BBHOST_TIGHT_MEMORY=1`, with that class's memory rules), at 960x540 uncapped
in alternating runs, went from 72.3, 68.4 and 57.4 fps to 74.5, 70.0 and 58.4
at Old Yharnam, Central Yharnam and the Nightmare of Mensis (+3.0, +2.4 and
+1.7%, the GPU's time down 2-3%), its slowest frames (the 99th percentile)
from 17.6, 17.7 and 20.7 ms to 14.7, 15.2 and 18.4; the pool commits 92% of
its draws.

**Homes in host memory (`BBHOST_GXVK_HOMES_MEMORY`, `BBHOST_GXVK_HOMES_FLUSH`).**
Where the pool would take the video memory the images need, the homes' blocks
lie in host memory instead: a host-visible, host-coherent memory type outside
the device-local heaps, write-combined where the device has one, which the GPU
reads across its link (on an integrated GPU, the same DRAM). A home's first
bytes are written there by the CPU at its first use - no staging copy, no
transfer - and its copy-backs are put in place as the copy versions' are: in
a transfer batch open when they come, else in the copy versions' own batch at
the next transfer batch, dispatch or submission, the draws meanwhile binding
the copy's source, the capture. Put in place at every pass's start, as
device-local homes are, they added transfer batches that read and write host
memory - the batches an RTX 2060's device losses fell in: with a 4 GB card
acted out on the RTX 4070 (`BBHOST_TEST_VRAM_MB=2950`), 54 a flip at Old
Yharnam against the old path's 38, 40 at the Hunter's Dream against 26 -
though the pool's segments then spliced and Old Yharnam ran 69% faster.
Deferred, the batches are the old path's within one or two a flip, and the
transfers' count and bytes the same or fewer. What reading constants across
the link costs depends on the machine: on the RTX 4070 under Linux the GPU's
time did not move, on the laptop's RTX 3070 Ti under Windows it more than
doubled at Central Yharnam. `BBHOST_GXVK_HOMES_MEMORY=device|host` picks the
memory wherever homes are made; `BBHOST_GXVK_HOMES_FLUSH=pass|defer|auto|cpu`
when their copy-backs go in place (auto: deferred while the pool commits
nothing; unset: settled, below, on an integrated GPU, deferred on a discrete
one). The homes' memory, their budget's lines and the flush are one
decision with the device (host/gxvk_homes.h `MemoryPolicy`) that every kind of
home takes its blocks and room from.

**Settled homes (`BBHOST_GXVK_HOMES_FLUSH=cpu`, unset on an integrated GPU).**
Where the homes lie in host memory and the GPU reads the same memory the CPU
writes - an integrated GPU - a GPU copy of a copy-back into its home moves
bytes the CPU could have put there, in a transfer batch with its barrier. With
`cpu`, the default there, and the pool's
segments off (as on a Steam Deck until v0.2.42), a copy-back captured whole takes no GPU
copy: the home's slot points at the capture, and every binding of the home -
by handle or by address - binds the capture, until the command processor
copies it into the home (a memcpy of about a kilobyte) at the retire of the
last submission that read the home's old bytes, before the GX threads may
write that capture's ring piece again (host/gxvk_homes_settle.h). The captures'
ring and the homes then lie in host-cached memory, where the copy versions'
and the imports' constant buffers lie with the homes off. A copy the captures
miss, a binding past a capture's bytes and a copy back to guest memory put the
capture in place on the GPU as before. With a setup's switch at 2 (compare),
each binding today's path makes of a home is checked against what the settled
home would bind, its capture or its own bytes, besides its mirror.

**Copy-backs that wait until their home is read (`BBHOST_GXVK_HOMES_WAIT`).**
Most of the copy-backs into a home are never read from it: over six places on
an RTX 4070 at 1080p, uncapped, 96% were overwritten by the home's next
copy-back before anything read the home, and only 14 a frame were ever read
there. Put in place at each pass's start (or before the next dispatch,
transfer or submission), they took 16.17 transfer batches a frame, each
between two passes with a barrier on both sides, and while one was pending the
pool's draws and segments that bind its home were drawn in order. Since
v0.2.41 a copy-back waits instead, as the home's newest bytes, until the
thread that submits meets a read of the home - a binding by handle or by
address, a draw or segment of the pool that noted the home, spliced, or a copy
of the home back to the game's memory - and then goes into that submission's
uploads, the command buffer that runs before its own work: behind the barrier
there that waits for every earlier submission's reads, ahead of the one before
every later read. Nothing earlier in the submission read the home (a copy-back
into a home its submission has already read, or copied into in order, goes in
order as before, and puts a waiting one ahead of itself), so every reader sees
it, and no home has a copy pending, so the pool takes its draws. A newer
copy-back before any read takes a waiting one's place, and one whose home ends
unread is never made. Its capture's ring piece is held while it waits; it goes
in anyway once the GX thread that wrote the piece is two pieces or fewer from
writing it again, or after four flips, so a GX thread seldom finds a piece
still held (56 of 16.4 million copy-backs over the six places, which then went
as before). On the RTX 4070 over the same six places the homes' transfer
batches between passes went from 16.17 a frame to none, all the transfer
batches from 24.63 a frame to 9.95, the copies into homes from 171 a frame to
15 (made in an uploads' command buffer at 1.4 submissions a frame), the buffer
transfers' bytes from 457 to 120 KiB a frame; the pool committed 79.9% of the
draws (78.7% before), and its spliced draws were 4% more a frame, in fewer,
longer segments; the GPU's time a frame fell 2.5-3.3%.
`BBHOST_GXVK_HOMES_WAIT=check` models on the CPU the copies as they are
recorded and, at every read of a home, compares the bytes the GPU will hold there with those
the order of the game's commands gives it - over the six places on lavapipe,
312,968 reads, none different. Where the CPU settles the homes (above: an
integrated GPU with the pool's segments off, as on a Steam Deck until v0.2.42) it does
nothing. Timed on the RTX 4070 (warm caches, two alternating runs each way),
the GPU's time a frame was 2.5-3.3% lower at Central Yharnam, Cathedral Ward
and the Forbidden Woods at 1080p uncapped and at Cathedral Ward at 3840x2160,
where the GPU is the limit and the frame rate rose 2.5%; at 1080p it rose 1.8%
at Central Yharnam and 0.4% at Cathedral Ward, and at the Forbidden Woods it
was 2.7% lower, all of it from one of its two runs.

The pool's splices give way to the run commit (`BBHOST_RUN_COMMIT`). Turned
on by its setting, it keeps the homes off by default. On by Windows' default
alone, it gives way instead where the rest of the rule holds: there the draws
are committed in order but for the pool's splices, as on Linux. Under Windows
on an RTX 3070 Ti Laptop GPU with 16 hardware threads (1080p, uncapped,
alternating runs, frames within noise, no draw failures), the homes and the
segments without the run commit against the run commit:

| the card | Old Yharnam | Nightmare of Mensis | Cainhurst's courtyard | Central Yharnam |
|---|---|---|---|---|
| as shipped (8 GB, 7,249 MiB free: small video memory, the 128 MiB budget, window imports) | +27% | +3.0% | +3.6% | +4.0% |
| taken as a card with room (`BBHOST_SMALL_VRAM=0`: whole imports) | +29% | +2.5% | +2.2% | +3.4% |

As shipped, the shared GPU memory stayed at 2.1 GB (whole imports, on the
second row, pinned 4.95 GB). Where the homes are off - with
`BBHOST_GXVK_HOMES_APU=0` an integrated GPU, with `BBHOST_GXVK_HOMES_SMALL=0`
a card under 5,000 MiB free or with tight memory - the run commit
stays on by Windows' default, and works by the pool's duty rule (below). The homes are made as
their buffers are, so the choice is made once, with the device at start: a
frame rate changed in play (it changes at once, 30 included) leaves the
choice as it was until the next start. Off, one line says why (`gxvk homes: off by
default here (...)`); on, the homes' line says what decided it, and on
Windows the run commit's line (`list-resolve: run commit ...`) says whether
it gave way. `BBHOST_GXVK_HOMES=1` turns the homes on anywhere they can be
made, and Windows' run commit gives way to them there as it does to the
default - kept beside them at 60 fps, the pool committed 86% of the draws for
nothing on the RTX 3070 Ti Laptop GPU, 106-152 points of CPU over the run
commit alone, where the homes without it took 9-34 points less than the run
commit at a true 60; `=0` keeps the path before them with the run commit as it was;
`BBHOST_RUN_COMMIT` set decides the run commit either way, and
`BBHOST_GXVK_LISTS` the segments alone.

**The pool's duty (`BBHOST_GXVK_LISTS_REST`).** The pool works only where it
shortens the frame; resting, it is given no draw and the command processor
draws them all in order with the homes, as with `BBHOST_GXVK_LISTS=0`. A draw
stored while the pool rests is the command processor's alone: it asks the pool
nothing about it (`BBHOST_GXVK_LISTS_SKIP_UNFED=0`: it looks each one up as it
does while the pool works) - at a 90 cap on the RTX 4070 below that takes the
99th percentile frame 0.7-0.85 ms shorter where the pool rests. It rests
while a frame cap holds the frame (two half-second windows in a row with the
limiter waiting 15% of the time; it works again once the command processor,
drawing everything, is busy 85% with the frame meeting its cap narrowly - the
limiter waiting under 15%, the medians of three windows at the cap - or 92%
however long the limiter waits, or the frame misses the cap with the game held
back by the command processor's backlog 20% of the time; until 2026-11-10 any
one window 85% busy woke it, and at Central Yharnam at a 90 cap on the RTX 4070
below, with Windows' default acted out and the command processor 71-75% busy at
rest, one such window kept the pool working, 1.2 cores, for a frame the cap held
either way - it rests there now; a saturated command processor drops frames
resting, so the pool works on there: at Old Yharnam at the same cap, 92-97%
busy at rest, resting left 4-15 frames of a 30 s window over 16.7 ms against 2
working and the 99th percentile frame 1.7 ms longer (15.4 against 13.7 ms), for
0.8 of a core and 4 W; near a cap (the limiter
waiting 8-15%), where it used to work on for good, it tries a rest - the
switch's 1.5 s, then 1-1.5 s counted - and keeps it where the cap holds the
frame without it, else it works again and the next trial waits the cap's
backoff), while the frame is the GPU's (busy 90% of two windows, until it is
under 80% over six), and wherever resting costs the frame nothing. With no cap
holding the frame, a rest the GPU began is judged by the frame when it ends:
resting 8% slower than the GPU-bound windows that began it, the pool's work was
what kept the frame the GPU's, and that is an experiment's clear answer - the
pool works, and no GPU-bound rest and no probe come for 40 s, then 160, then 240
(a loading screen starts the place over; at a cap nothing changes). On the RTX
4070 below, uncapped, the Hunter's Dream ran 204-208 fps working with the GPU
91-95% busy and ~170 resting (the command processor the wall, the game held
back 70%), and Cainhurst's courtyard 166-170 and 106-113: the GPU's rest began
after two windows, ended after six and began again two later, ten times in
every 20 s, and the places ran 180-184 and 121-124 fps against 216 and 167 with
the pool never resting. A rest that runs as fast - an APU's frame, the GPU's
either way - is the GPU's as before. That judgement waited for the GPU's room,
and where resting costs 10-18% the GPU's share resting lands on the 80% line
itself: at Old Yharnam at 2560x1600 on the RTX 4070 below (127.7-130.0 fps
working with the GPU 98% busy; 105.6-111.4 resting with the GPU 83-88%) the
rest was judged only where the arrival's first seconds happened to dip under it
- 12 runs of 22 - and in the other ten it lasted to the next loading screen;
the Hunter's Dream at 1080p (184 resting, the GPU 81-82%, against 208-217
working) in two runs of six. So such a rest is now a trial judged by the frame
alone (`BBHOST_GXVK_REST_RULE=1`, the default): it begins after three
GPU-bound windows in a row, their frame rate its reference - not in a switch's
first three, and no sooner than 10 s after a loading screen, as the first
probe: the pool working at Central Yharnam at 2560x1600 ran up to 5% under its
later rate in those seconds while resting did not, so a trial there compared
the arrival, not the place. 8% slower resting after the switch's 1.5 s and
1.5 s counted, or 20% slower in two windows in a row before that, is a clear
answer at once - the pool works, and no trial and no probe come for 40 s, then
160, then 240; else, after 4 s counted, the pool works again as long, and the
rest goes on as the GPU's where it ran within 2% of the work on either side of
it (the laptop below, 96-98% busy resting and 0.2-1.0% slower; Central Yharnam
at 2560x1600 on an RTX 4070, 0.1-0.9% slower), else the pool works and the next
trial waits for the next experiment. A rest so kept ends as any GPU-bound rest,
and also where its frame falls 5% under what its trial found with the game held
back 20% (a heavier place) or, the GPU under 90% resting, when the next
experiment comes due - an answer 2% from the line can be the windows' noise -
and a trial asks anew; resting GPU-bound it is never asked. At a cap nothing
changes, and a probe that found resting 8% slower holds trials off as a trial's
own clear answer does. The GPU's share is the busy meter's. In v0.2.38 and
v0.2.39 it ran only with tooling (off by default there), the performance overlay
or the GPU busy graph, so a player's pool decided by the cap's rule and the
experiments alone and the same player's with the overlay on - or our tests,
tooling on - by the GPU-bound rest too; since v0.2.40 the meter runs whenever a
duty decides by it, whatever Tooling says (the log's `gpu: busy meter on` line
says why): the pool's, the run commit's, or the recorder's rest - its GPU-bound
rest and its rest at a cap, which begins only with the GPU busy under 85% of the
frame (`host/recorder_rest.h`), so on every setup that records on the recorder's
thread (the default). `BBHOST_GPU_BUSY=0` still turns it off: no window is then
GPU-bound, no GPU-bound rest or trial begins, and the cap's rule and the
experiments decide alone, under either rule (the trial's measure and verdict are
frame rates; its start and a kept rest's end read the meter). The steady pace's
held rate (V-Sync off or Variable, a cap the frames do not reach:
[docs/performance.md](performance.md)) is no cap under rule 1 either: a frame it
holds is judged as uncapped. Taken for a cap, a rest begun in a menu that met
the real one went on through the world - the pace followed the resting frames
down, so the frame was never far under its rate - and on an RTX 3070 Ti Laptop
GPU with V-Sync off two runs of three rested the pool for every second in the
world. Where the GPU is the limit and no cap holds the frame the pool works: no
GPU trial, no probe while the frame is the GPU's, and a rest the GPU takes over
ends - one at a cap too, once the limiter no longer waits: a rest the title's
menus began at an uncapped game's 960 cap went on through GPU-bound places for
good in v0.2.40 (`BBHOST_GXVK_REST_GPU=1`: the trial decides, as above).
Resting, the command processor draws every draw in order, and its long draws
land on the frame where the pool's do not: on an RTX 3070 Ti Laptop GPU uncapped
at 1080p the trial's GPU-bound rests held the frame rate (within 1%) with the
99th-percentile frame at 13.2 / 11.6 / 13.9 ms against 11.6 / 10.7 / 11.5 with
the pool always working (Old Yharnam, Central Yharnam, the Nightmare of Mensis),
and its 4-s phases could not tell - the work after a trial's rest came as
unevenly as the rest (their 99th percentiles within 3% at Old Yharnam, where the
runs' differed 14%). Elsewhere a rest an experiment's frame rate allows goes on
only where its frames come as evenly as working's: a probe and an ask compare
their resting phase with their working one, and a rest at a cap is judged 5.5 s
into it and again 4 s later against the 4 s of working windows at the cap before
it (with the frames measured, a rest at a cap waits for them). A frame is the
interval between two of the game's flips - those the frame statistics take their
percentiles of: the main loop's own interval is the limiter's at a cap (at
Central Yharnam at a 120 cap on an RTX 4070 it read 8.3 ms resting while the
flips' 99th percentile was 11.5 against 9.2 working at the same 119.9 fps). The
phases' late frames are counted - longer than 1.3 times their half-second
window's mean interval: there 1.4-1.5% of the resting frames against 0.0-0.1%
working. Where more of the rest's frames are late than working's share of them
would bring by chance one time in twenty, and at least half a percent of its
frames more, the pool works, and at a cap the next rest there waits the cap's
backoff, doubled. Not the 99th percentile: with about 1% of the frames long
anyway, a 4-s phase's 99th percentile jumps between the bulk and the long ones -
on an RTX 3070 Ti Laptop GPU at a 60 cap two 4-s phases of one working run
differed by up to 37%, and a rule of 6% longer would have woken 44% of such
rests at that cap and a third of its real ones, whose frames came as evenly as
working's; the count, replayed on both machines' recorded flips, wakes none of
either and every one of the RTX 4070's uneven rests at Central Yharnam. A rest
at a cap carried across a loading screen (from the title's menus) works at the
next place's first window with flips, and that place's frames judge its next
rest there. Rule 0 judges no evenness and rests GPU-bound as v0.2.38 did.
`BBHOST_GXVK_REST_EVEN=0`: the frame rate alone; `=L,C,S`: a frame late at L
times its window's mean, the chance C and the share S. The duty's windows in the
log (`BBHOST_GXVK_LISTS_REST_LOG=1`) carry their flips' 99th percentile and late
ones, and the verdicts both phases'. `BBHOST_GXVK_REST_RULE=0` keeps v0.2.38's
rule; `=2` runs the trial with v0.2.38's rule stepped beside it on the same
windows, the places where the two would part logged and counted in the duty's
report. Whether resting costs the frame nothing is measured at each place, both
ways: 10 s after the pool began to work there, an experiment rests it for 5.5 s
and lets it work for 5.5 s more, and compares the frame rate resting with the
windows on either side of it; under 0.5% slower resting, the pool rests, and an
ask now and then (work, then rest again, compared the same way) looks again,
twice as far apart each time (to 4 minutes). An 8% difference decides in 3 s, a
rest 20% slower in two half-second windows in a row (the switch's own among
them) in 1 s, and either puts the next experiment four times as far away - the
next place's first too, 40 s after its loading screen: on an RTX 4070 at
2560x1440 the places run 28-47% slower resting, which was three seconds at 95
frames a second in the middle of 166, 10 s after every arrival. Of 384 such
experiments on record at that machine and the laptop below, none that found
resting to cost under 8% had a second window under 86% of the frame rate before
it. Where resting holds the game back by the command processor's backlog under
10% of the time, the pool has nothing to shorten: it rests unless resting is 8%
slower, and no ask is made while that lasts (the frame rate alone, a few seconds
each way, can be 2-3% off at such a place). Each switch takes 1-2 s to settle
either way, and the first 1.5 s of each phase are not counted. On an RTX 4070
with two Xeon Gold 6230 (1080p, uncapped) the pool is worth 9-13% at Old Yharnam
and 7-11% at Cainhurst's courtyard, and costs 1-3.5% in the sewers under Central
Yharnam, where its two threads beside the game's slow the game's own code; under
Windows on an RTX 3070 Ti Laptop GPU (16 hardware threads) it is worth 24-32% at
Old Yharnam, 2-4% at the Nightmare of Mensis and Cainhurst's courtyard, about 4%
in the sewer pit, and 0-4% at Central Yharnam from one sitting to the next. Each
place after a loading screen starts working, and a rest at a cap ends once the
frame is under 85% of the cap for 3 s (the title's menus meet an uncapped game's
960 cap). `BBHOST_GXVK_LISTS_REST=0`: the pool never rests; `=always`: it always
does (what resting costs against the pool off); `=cycle:N` rests and works N
frames each in turn (a check); `BBHOST_GXVK_LISTS_REST_LOG=1`: every window of
the rule in the log.

**The upload heap's vertex records (`BBHOST_GXVK_LISTS_VERTEX`, on since
v0.2.41 where vertex data is copied as recorded, below).** The pool refuses every tessellated draw -
10% of Old Yharnam's draws, 7-9% at Cainhurst's courtyard and the sewer pit -
and the command processor draws them in order: committed too, the particles on
the host's tessellator, with the hull factors and the programs the command
processor made, gained nothing on an RTX 4070 (uncapped, four places: within
1.2% either way, no gain in any), so that switch is gone. 52% of the plain draws' vertex
records the pool left to the command processor ('mirrors') lie in
GX's upload heap: renamed copies and ring allocations the game wrote before
the GX call, handed out again only behind an end-of-pipe label after the
draw's work. `BBHOST_GXVK_LISTS_VERTEX=1` has the pool copy them as it
commits, into its list arena in the constant-buffer copies' ring (32 MiB of
the ring's 64 then, the ring made with vertex and index usage), only where
that ring is in video memory (staged, or the CPU writing it there) or on an
integrated GPU (in a discrete card's host memory the GPU would read the copies
across the bus). A
draw's records share its copies - a copy reaches back to the 256-byte line
below its record and on a stride past it, where the heap holds that much - so
a stream's elements read one copy laid out as guest memory, with the binding,
the attribute offsets and the packing the draw in order has: the commits take
the pipelines the draws in order build. Any other writer of the heap - a GPU
write, a copy version, a twin, its unmap - trips stage 1d.1's guard, and a
commit copied before a trip falls at its splice. `=2` draws every commit or
segment that holds such a copy in order too and compares it, and checks each record's bytes in the copy against the guest bytes its
draw in order reads; the splice compare leaves out where copies lie (which
attributes share a binding at which offset, which elements arrive packed, a
copy's or an import's buffer and offset), counts the draws that differ only
there apart and logs the first few. On an RTX 4070 (segments-compare, the
pool never resting, Old Yharnam, Laurence's staircase and Central Yharnam)
2,263,704 commits compared with 0 differences, 0 of 2,100,988 records' bytes
different, 731,000 copies for 4.61 million records; on lavapipe 202,807 and
0. With it and the tessellated commits on, 'kind' was left to the
geometry-shader draws (0.1-1.2% of the draws) and 'mirrors' to the dynamic
buffers' own memory (33-50 draws a flip), and the pool committed 76-93% of the
draws at the census places (the Hunter's Dream 64 -> 84%, Laurence's
staircase 53 -> 83%). The draws they free still
wait: with the pool's duty rule (uncapped, alternating runs, the copies still
made an element at a time) the frame rate stayed within -0.8% and +1.0% of the defaults and the command processor's time
a flip within -0.07 and +0.22 ms - the freed draws arrive late at Central
Yharnam, the sewer pit and the Nightmare of Mensis, and a tessellated run's
first draw opens its run in order at Old Yharnam. At 60 the pool rests and
they cost nothing: 1-5 points of CPU over the path before the homes, as the
homes alone.

**Vertex and index data copied as recorded.** The
vertex records and index ranges GX rewrites are of two kinds: those in its
upload heap - a dynamic buffer's renamed copy from a Map discard, the ring of
the user-primitive draws - which the game writes on the CPU before the GX call
that records the draw, and which GX hands out again only behind an
end-of-pipe label after the draw's work; and a dynamic buffer's own memory,
into which GX's map resolves copy a renamed copy back, in command order.
Before, a discrete card read both where they lay (host memory, across the
bus), or the buffer shadow mirrored their 64 KiB pages into video memory
behind a write watch, staged them per draw, and made a copy version for each
copy-back. Now the bytes a draw reads of such a record or range (up to its last
vertex) are copied once, as it records, into the vertex stream - the ring the
rewritten vertex data already used, which `BBHOST_RINGS_STAGED=1` places in
video memory the CPU does not map, its spans copied across once a submission -
by the command processor for a draw in order and by the draw pool for a
committed one from the upload heap (into its arena: `BBHOST_GXVK_LISTS_VERTEX`
is on with it); a record's elements share its copy, and the recording's later
draws of the same range bind it again (the heap's bytes stay until the GPU is
done with them; a dynamic buffer's until the next copy-back the command
processor makes or a Map of its own memory). Each copy lies at an offset whose
low byte is the record's own - the alignment the vertex plan packs elements by -
and a binding takes elements from one record's copy only, so a draw's vertex
plan, and its pipeline, is the same wherever the ring put the copies, and the
same for the draw pool's copies as for the command processor's. That holds for
every copy of vertex data a ring or an arena keeps, whichever way made it -
snapshots, staging copies, the middleware's copies, a copy where an import
failed: only an element that lies where guest memory's layout puts it (a GX
buffer by handle, the upload heap in place, a mirror, an import) shares a
binding with another record's (`tests/vertex_plan_test.cpp` places two records'
copies at hundreds of places in one ring and checks the plan is guest memory's
at each). A copy version's and a YEBIS window's copies keep their own
placement, and a vertex record bound from either is counted - an error in a
compare run; none has been in any run. A dynamic buffer's own
memory depends on the copy-backs before the draw in stream order, which only
the command processor has, so a committed draw reading one is drawn in order.
A copy-back into a dynamic buffer bound only as vertex or index data is made by
the command processor as it walks the copy's token - the bytes GX captured at
the resolve, else the renamed copy's, into the buffer's memory - with no copy
version, staging copy or GPU copy, and no render pass ended for it (the
user-primitive ring's 256 KiB copy-backs were GPU copies that ended the pass).
Every draw after it copies those bytes as it records; every draw before it took
the bytes before. A copy-back is left to the GPU as before when a draw that
could not be copied (over 1 MiB, the ring full of the recording's copies, a
vertex shader fetching its records itself) reads the buffer in place and has
not run yet, when a GPU write over it is still to land, when an earlier
copy-back's copy version over it is still to be put in place, when a texture,
target or twin is over it - a texture only while its GX resource is the live
one there: a destroyed one's surface not retired yet over memory GX reused for
the buffer is no reason (it sent a buffer's first copy-back after a load to the
GPU, and each one after it waited on the one before) - or when the buffer is
also bound another way; a draw's copy of a range under such a copy
version is left to the old path too, which binds the version. The write comes before the GPU's would have; the CPU
reaches a dynamic buffer's own memory only through a Map that waits for the
GPU, and `BBHOST_COPYBACK_WATCH=1` checks that: each such range is closed to
the CPU until its copy's submission has run, and every access to it and every
Map of it in that time is counted. With it on the copy-back captures' ring lies
in host-cached memory, since the command processor makes those copy-backs from
it: on an RTX 3070 Ti Laptop GPU its reads of the ring in video memory across a
resizable BAR held the command processor at 99% in the Forbidden Woods. It is
on, on every device; a compare of each copy against the old path's bytes at
the draw (`BBHOST_VERTEX_RECORDED=compare` up to v0.2.41) found none differing
on the RTX (2.69 million). Measured uncapped, three rounds of each, against the old path: on the RTX
3070 Ti Laptop GPU (resizable BAR) at 1920x1080 the Forbidden Woods at 131.8 fps
against 130.0, Old Yharnam at 117.9 against 118.2 and Central Yharnam at 125.9
against 125.8, the command processor's time a draw 10-14% lower at all three
and the draw pool committing 91.5% of the draws against 82.4%; on an RTX 4070
(no resizable BAR) Old Yharnam, Central Yharnam and the Nightmare of Mensis
level with the old path or above it at 2560x1600 and 1920x1080 (Mensis 1.2%
higher at 2560x1600) but for Central Yharnam at 1920x1080, 1.9% lower where
the main loop sets the pace (Old Yharnam's frames held by the command
processor there 3.8% against 7.4%); on a Steam Deck the same three places at
48.8, 50.4 and 43.7 fps against 48.2, 49.9 and 43.3, the command processor's
share of the CPU 0.4-0.8 points higher.

**The run commit's duty (`BBHOST_RUN_COMMIT_REST`).** Where Windows' default
keeps the run commit - with `BBHOST_GXVK_HOMES_SMALL=0` a card under 5,000 MiB
free or with tight memory, with `BBHOST_GXVK_HOMES_APU=0` an integrated
GPU - the same rule decides when it forks a run's parts, without the
frame-rate experiments: it rests while a cap holds the frame and while the
frame is the GPU's, and works anywhere else, as it did. Resting, no run is
forked: the command processor draws every draw in order and the run commit's
workers sleep (a run forked before the rest began is taken as it was). At a
true 60 under Windows on an RTX 3070 Ti Laptop GPU held to a 4 GB card's 2,950
MiB that took Central Yharnam from 235% of CPU to 207% and ran the GPU-bound
Nightmare of Mensis at 38.8 fps against 35.5; on the laptop's Radeon 680M,
GPU-bound at 30-34 fps, it took 21-31 points; with Windows' small-card default
acted out on an RTX 4070 under Linux, 80-105 points at five places, the frame
the same. An experiment (the other state for a few seconds) cannot see what
its rests cost later: on that 4 GB card a working run commit came back slower
after them. Its lines say `list-resolve:` where the pool's say `gxvk-lists:`.
`BBHOST_RUN_COMMIT_REST=0`: it never rests (as before); `=always`: it always
does; `BBHOST_RUN_COMMIT` set keeps its own answer.

### GX's objects as Vulkan objects (a design note)

GX - the engine's Direct3D 11-shaped layer - keeps its buffers and textures in
guest memory, and the command processor finds each draw's bytes there by
address: copy versions, the buffer shadow's mirrors and snapshots, the
import, the texture cache. The direction is to make GX's objects Vulkan
objects when GX creates them, so that a draw carries their handles and the
command processor resolves nothing, in stages: buffers, then textures and
views, then GX's state as pipeline pieces, then command lists recorded into
Vulkan command buffers in parallel and completions on timeline semaphores,
after which guest memory is no longer what the GPU reads for GX's objects.

**Buffers (the first stage).** A census
(`BBHOST_GXVK_CENSUS=1`) measured what it rests on at Central Yharnam, Old
Yharnam, Nightmare of Mensis and Cainhurst: GX makes 53-60 thousand buffers
in such a session, 92% of them constant buffers without data; its immutable
vertex and index buffers - about 1,040-1,340 of them, 1.2-1.6 GB - are never
written again through GX (no Map of them, no UpdateSubresource of a buffer
other than a constant buffer), and hold 75-85% of the vertex records the
draws bind at the three places where the command processor limits the frame
rate (85-94% of those in GX's own buffers) and 74-79% of their index ranges
(99%). A GX holder has spare bytes that no
GX code writes: the dword at +0x14, the upper half of the reference count
(every locked operation on the count is 32-bit), in buffers and textures
alike, which canaries confirmed at every binding and death (1 of 2.2 million
checks failed). The dword at +0x44 is not spare in a constant buffer's
holder: GX counts in its upper half.

Such a buffer - immutable, or default with initial data; no CPU access; a
vertex or index bind and nothing the GPU writes - gets an entry in a host
table when GX's CreateBuffer (on the decomp list) makes it, and the entry's
handle in the holder's +0x14. The GX call
copies the handle into the draw's record beside the holder; the command
processor binds the entry's device-local copy - placed in a pool and filled
from the buffer's memory in the uploads of the first recording that binds it
- instead of resolving the record's address, and plans the vertex input at
the guest addresses, so its bindings and pipeline are today's. A Map, an
UpdateSubresource or a GPU copy into the buffer retires the entry and its
bindings take today's path again. Every GPU copy GX records asks a watch of
the kept default buffers' ranges first, by the 64 KiB granules they cover
(one-byte counters in a 16 KiB table), so a copy far from all of them reads
a counter or two, and one next to them searches the ranges, sorted, in
halves; a buffer that ended (its holder released,
its memory unmapped or given to a new resource) is still bound from its copy
by the draws recorded before its end. Video memory is used down to the
reserve kept for render targets and device buffers; short of room a buffer
keeps today's path - never a copy in host memory on a discrete GPU, where
one placed during a dip stayed for the session and every draw of it read
across the bus (on an integrated GPU, whose host memory is the same RAM,
host-visible memory is taken) - until a draw half a second or more after the
refusal finds room for its copy (`BBHOST_GXVK_ROOM_RETRY=0`: for the rest of
the session, as before, when a 4 GB card read 109 such buffers' 9.9 M vertex
records from guest memory over a 3.5-minute tour). `BBHOST_GXVK_BUFFERS=2` keeps today's path
and checks the handles
beside it - the vertex input, the bytes as today's path finds them, the
buffer's bytes against their hash when copied, the device copy read back -
and the exit report counts the bindings by handle, the fallbacks by reason
and any disagreement.

GX's buffers are bound by handle by default on a discrete GPU, on an
integrated GPU with 8 GiB of video memory or more and, since v0.2.42, on a
smaller one, for the pool's sake (above; `BBHOST_GXVK_BUFFERS=0` keeps today's
path). With small video memory (under 7.5 GiB free at the
start) their copies have a budget - an eighth of what is free, 256-512 MiB
(`BBHOST_GXVK_BUFFERS_BUDGET_MB`) - where the least recently bound goes
first and the pool gives room back before the buffer shadow's mirrors are
refused: without the copies the mirrors carried the meshes, and at a 4 GB
card's budget they were refused room and the draws read their vertices
across the bus.

A graphics card's class goes by its video memory alone. Up to v0.2.41 one with
under 12 GiB in all its heaps together was taken as one with tight memory, as a
Steam Deck is - under Windows every 4 GB card in a PC with 16 GB of memory, half
of which the GPU may share (a player's Radeon RX 570: 12,016 MiB in all). Such a
card kept today's path with neither copies nor the buffer shadow:
every draw read its vertices and indices across the bus, in every frame, while
more than 1 GiB of the card's memory stayed unused. An RTX 4070 held to that
card's 3,245 MiB free (`BBHOST_TEST_VRAM_MB`; 1080p, no frame cap) took 39.9,
44.6, 17.1 and 73.5 ms of GPU time a frame so at Old Yharnam, Central Yharnam,
Vicar Amelia's room and the Nightmare of Mensis, and takes 8.8, 10.1, 7.7 and
8.7 as the card with small video memory it is, with 2.9 GB of it in use instead
of 2.1. `BBHOST_TIGHT_MEMORY=1` still takes a card as one with tight memory: it
reads GX's buffers where they are, with no buffer shadow, by handle since v0.3.0
(`BBHOST_GXVK_BUFFERS=0`: today's path). In
a PC with 12 GB of memory or less a card with under 12 GiB in all its heaps
keeps two of that class's limits, which spare the PC's memory rather than the
card's: 256 MiB of upload staging made ready during loads instead of 768, and
the render-target heap grown for live changes up to 1080p's pixels only.

On a smaller integrated GPU and with tight memory a handle names no copy but
the game's own memory
(`BBHOST_GXVK_IN_PLACE`, 1 there and 0 elsewhere unless given): at its first
binding a buffer's memory is looked up once, for exactly its bytes, and the
entry keeps the import that holds it and the offset - what today's path binds
there, looked up again for every draw. An import that goes (idle for a minute,
or taken over by a larger one) sends its entries back first, each placed again
at its next binding, and the last binding of its entries counts as its use, so
one in use is never idle. A draw the pool committed names the import before it
is in any recording, so with this on an import that went is freed only once no
such draw can still be spliced and the recording open then has run
(host/import_linger.h; `BBHOST_TEST_IMPORT_CHURN=<n>` lets one import in n go
ten times a second, in use or not, and frees each at the first moment it may
be, which a run checks this with). A buffer no
import holds whole keeps today's path and is looked at again half a second
later. `BBHOST_GXVK_BUFFERS=2` checks that
today's path finds the bytes at the same place in direct memory; the exit
report counts the entries placed, sent back and refused.

The log's `gpu: memory:` line says which
(host/memory_policy.h). On an RTX 4070, uncapped, the frame rate goes from
83.6 to 94.6 at Old Yharnam and from 82.2 to 95.0 at the Nightmare of Mensis
by handle, the command processor taking 1.4-1.6 ms a flip less; at 60 it
takes up to 1 ms a flip less, with the GPU's time and the frame pacing
unchanged.

GX's texture views bind from their entries by default
(`BBHOST_GXVK_IMAGES=0` keeps today's lookup and refresh). The entry a view
gets at its first binding is one line: its image view, the pipeline key's
dimensions for its bindings (decoded once from its T#, which never changes),
the T#'s base and, bindless, its slot. A GX texture's image that nothing has
written since its upload binds without its surface's refresh while nothing
could have changed it: every place that changes such a surface moves one
epoch, and each entry then refreshes once (and every 200 ms regardless, for
the content hashes' schedule and the eviction's clock). No image, view or
layout changes. `BBHOST_GXVK_IMAGES=2` binds today's way and counts where an
entry would have differed - a refresh it would have skipped that found
work, an image of another generation, dimensions, bases, slots. On an RTX
4070, uncapped, the command processor takes 0.42-0.56 ms a flip less at Old
Yharnam, the Nightmare of Mensis and the Cainhurst courtyard (Old Yharnam
92.8 to 98.3 fps), with the GPU's time, the frames and the frame pacing
unchanged.

**The upload heap (the stage's second part, off by default).** GX's device gives its block pool one region - GX's upload heap,
160 MiB, made by the pool's init, which is on the decomp list - and every
renamed constant buffer, Map rename and ring allocation comes from it. The
pool hands out from both ends of it: the deferred contexts from the heap's
start, the immediate context from its top (its Map discards, among them a
256 KiB copy a frame for the ring its user-primitive draws fill), with one
free list between them, so after a large load the two ends meet. GX
hands a range out again only after an end-of-pipe label behind the work that
used it has landed, and a label lands only once the host's submission has
completed, so a renamed copy holds what its draws read until the GPU has
done with them: in the census, 70% of constant-buffer bindings and 10% of
vertex records lie in the heap. The Upload heap in place setting at On, or
`BBHOST_GXVK_ARENA=1` over it (off by default: it was the default in
v0.2.38's previews), binds those where they
are, in the heap's import - a vertex record as far as its draw reads -
without the snapshot copy or the lookups. Every run it is used
proves the rule again: each hand-out is a record, each binding stamps the
record it lies in with its submission, and a hand-out over a record's memory
needs that submission completed; and one binding in 64 has its bytes hashed
when it is bound and again when its submission has completed. A violation
sends every binding of the heap back to today's path for the rest of the run,
and the exit report says so. Both ends' hand-outs are records: while only the
start's were, memory the top end took back after the load into Old Yharnam
read as a stale record's, and the proof stopped in two of four runs.
A submission counts as completed for the proof from just before its labels
land, not after: GX hands a range out again the moment it reads the label,
which can come before bbhost has counted the labels in memory, and counted
after, such a reuse read as early in one of four runs at Old Yharnam.
`BBHOST_GXVK_ARENA=compare` keeps today's path
and checks every binding of the heap as in place would bind it.
It is off by default because on a discrete GPU it costs more than it saves:
the GPU reads the heap from host memory over PCIe (1.0-1.45 ms of GPU time a
frame on an RTX 3070 Ti Laptop), and in place it refuses the draw pool, so the
recording thread records every draw itself. With bindless descriptors also on
(`BBHOST_BINDLESS=1`, likewise off by default), the preview builds ran 14-44%
slower than v0.2.37 at 1080p on an RTX 3070 Ti Laptop and an RTX 4070;
with both off, within 2% (2026-12-19). On an integrated GPU the two did
save recording time. Both are PC Settings, Bindless descriptors and Upload
heap in place (Off by default, or On; each applied at the next start, its
environment switch over it: `src/host/draw_path.h`), whose help says where On
helps - an integrated GPU where the CPU is the limit, a Radeon 8060S uncapped -
and that on a graphics card On stops the parallel draw commit.
Moving the heap into video memory the CPU writes was tried and dropped
(`BBHOST_GXVK_ARENA=2`, removed): GX's device is made before bbhost's, so its
pool was given a host mapping of bbhost's, whose bytes were copied into video
memory at the GPU's start and the video memory mapped over it
(`VK_EXT_map_memory_placed`, on Linux), in pieces of 32 MiB - NVIDIA's driver
places that memory at most 124 MiB at a time. Every move worked, and on an
RTX 4070 the frame rate fell by about two thirds - uncapped, Old Yharnam
from 90.8 to 31.7 fps, the Nightmare of Mensis from 90.9 to 34.4 and Central
Yharnam from 105.2 to 31.6, and 31-34 fps at 60 - because the CPU reads the
heap too - bbhost's copies of GX's renamed buffers and the game's main
thread - and the CPU reads video memory at about 30 MB/s. The heap stays in
host memory, where `=1` binds it.

**The heap's constant buffers, snapshotted with no lookups (always, since
v0.2.42).** On a discrete GPU, binding
the heap in place has the shaders read those constant buffers from host
memory across the bus, where today's copies sit in video memory, so the GPU
took 0.2-0.3 ms a flip more uncapped at Old Yharnam and the Nightmare of
Mensis; and on the Steam Deck, where nothing crosses a bus, binding in place
measured no faster than the snapshots once a snapshotted constant buffer took
no import lookup. What is left to take away is the lookups a snapshot still
asks before its copy: whether a copy-back is still in a copy version over the
range, whether a device-local twin holds it, whether a GPU write is still to
land on it, and whether it is mapped. For the heap the answers are known - it
is a copy-back's source and never its destination, no GX buffer's own memory
lies in it, the GPU writes nothing there, and it is mapped for the session -
so a binding there takes the snapshot with those answers: the same copy of
the same bytes into the same ring, shared within a recording as before. It is
the shape Dark Souls III's PC renderer has on the same engine: its material
constant buffers are updated with `UpdateSubresource` just before they are
bound, so Direct3D 11 copies the bytes at the call into the driver's own copy
in video memory. The answers are watched where they could change, not at each
binding: a GPU write noted over the heap, a copy version made into it, a twin
made over it, its memory unmapped. The first such event is said in the log,
and from it on every binding of the heap asks the lookups again; in the
command processor's order it comes before any binding that could see it.
The exit report counts the bindings that took the answers, the ones that did
not by reason (stored to, empty or over 1 MiB, past the heap's end, a draw
with CPU-written windows, snapshots off, a check that needs the lookups, no
ring yet, after a trip), and each guard. On an RTX 4070, uncapped, the
command processor takes 0.46-0.49 ms a flip less at Old Yharnam, the
Nightmare of Mensis and Central Yharnam, and Old Yharnam goes from 90.6 to
95.1 fps; at 60 it takes
up to 0.55 ms a flip less, with the GPU's time, the frames and the frame
pacing unchanged.

**Copy-backs from the heap with no CPU copy** - each copy version the
source range in GX's upload heap itself, held by the arena's release proof
until its submission had completed - were measured on an RTX 4070 and
parked: the copy tokens took 0.14-0.15 ms a flip less, but the command
processor's time a flip did not move. Since v0.2.42 the switch
(`BBHOST_GXVK_HEAP_COPY`) is gone: a copy-back's version is a CPU copy into
staging, or the copy-back's capture with the homes below.

**Constant buffers in device-local homes made at their creation, bound by
handle (`BBHOST_GXVK_HOMES`, on by default with a card with room or 5,000
MiB free, and in host memory with less since v0.2.40, the run commit giving
way on Windows: "On by default with a card with room" above).** A
constant buffer's own memory is written only by GX's GPU copies: every
UpdateSubresource of one, and every Map of a dynamic one, writes a renamed
copy, and the map resolves copy the renames back. With `BBHOST_GXVK_HOMES=1`
each constant buffer of default or dynamic usage gets a home when GX creates
it - a range of a device-local pool, fixed for the buffer's life - and the
home's handle in its holder. GX's draw records carry the handle beside the
constant buffer's record when the record names the buffer's own memory, and
the command processor binds the home by it: no copy version, no twin, no
pending GPU write and no snapshot asked about. The copy-backs' bytes are
copied when GX resolves them, on the GX thread that resolves, into a ring
the GPU reads (a segment per GX thread, a resolve's copy-backs in one piece,
a piece written again only once its tokens are walked and the submissions
that read it have run), and land in the home as GPU copies in stream order,
put in place together before the next pass starts (or before a dispatch, a
transfer that touches them, or the submission's end); a draw in the same pass
after the copy-back binds its capture. A home is filled from its buffer's
memory at its first use, unless that use is a copy-back over all of it.
What reads a home without a handle - a dispatch, a copy, a device address -
finds it by address; a CPU copy of its stale guest bytes is refused; a
page-table walk that reads it gets it copied back to its memory first, and
it stays the home. The command processor's index of the homes by address
changes in place, so the draw pool's threads read a copy published for them
instead - the homes touching each 4 KiB page as an immutable list swapped by
pointer, freed once no reader can hold it, a run of changes seen whole or not
at all - and change nothing. A home ends with its buffer, and a buffer made past the
pool's budget (128 MiB, `BBHOST_GXVK_HOMES_BUDGET_MB`) takes today's path for
its life. On an integrated GPU by default too (a smaller one since v0.2.40
under Linux and v0.2.42 under Windows, one with room since v0.2.42; off with
`BBHOST_GXVK_HOMES_APU=0`); with small video memory under 5,000
MiB free at the start, unless a budget is given, in host memory since v0.2.40
(in video memory, on a 4 GB card the pool's ~80 MiB pushed images into host
memory), off with `BBHOST_GXVK_HOMES_SMALL=0`; from 5,000 MiB free (a 6 GB card) the
pool's budget is the same 128 MiB. `BBHOST_GXVK_HOMES=compare` keeps today's path bound, keeps
the homes beside it with a CPU mirror of each, and checks each binding of a
home against its mirror (and each capture against the bytes today's copy
takes at the token). With
`BBHOST_GXVK_COPYBACK_CHECK=1` each dynamic constant buffer's
UpdateSubresource notes a hash of the bytes the rename gets, and each capture
is compared with it and its source's block classed: the update's own block, a
block handed out since on the same thread, or one handed out again to
another thread before the capture read it.

## Tools

| Tool | What it does |
|---|---|
| `gcn2spv` | translates and validates every shader in the game's bundles |
| `gcn2hlsl` | lifts every shader in the bundles, prints it as HLSL, compiles it with DXC and checks the module against the lift (`--tess` for the tessellation stages; `--spv` for one module); `--sweep` has a GPU's driver build every lift and DXC module as the renderer would |
| `hlsl_equiv` | each lift and its DXC module on the same random inputs (on lavapipe), outputs compared bit for bit: pixel, vertex, LS, hull and domain shaders; `--compile` has a device's compiler build each compute module |
| `tools/hlsl_verify.py` | captured draws and dispatches replayed with DXC's stage against the lift's |
| `gcndis` | disassembles GCN programs |
| F12 in game | dumps the frame, every render target and the draw list into a folder of its own (`tools/f12_check.py` reads it; `BBHOST_F12_PNG=1` for PNG) |
| `BBHOST_CAPTURE_DRAW` + `drawreplay` | captures one draw with its inputs and replays it outside the game; `BBHOST_CAPTURE_DISPATCH` does the same for a compute dispatch. A game-hull draw is captured on its native hull pipeline, as it was drawn - its LS's and hull's constant buffers' bytes as the draw bound them too - and replays so. A capture whose shaders read constant buffers as uniform buffers replays them so; `--ps`/`--vs` may give a module that reads them as storage buffers, and `--zero-past-range` gives those 0 where a uniform buffer reads 0 (past its V#'s range). `BBHOST_CAPTURE_PAST_RANGE=1` captures only a draw whose constant reads pass a V#'s range; `BBHOST_CAPTURE_ONCE=1` takes each matching pipeline once, a tessellated draw's once for each pair of vertex and hull shaders it is drawn with |
| `BBHOST_CAPTURE_PIPELINES=0` | the characters' store in every vertex stage, as up to v0.3.0 (**Triangles the driver leaves out**, above); `BBHOST_CHAR_CAPTURE=0`: in none, and no motion of the characters' own |
| `BBHOST_CLEAR_PASS=0`, `=1` | the colour targets' clears as load operations of the passes that draw into them, and by transfer, on every device; or by passes of their own on every device (**Clears nobody draws**, above: the default with RADV on chips before RDNA 3). `BBHOST_CLEAR_PASS_LEAST=<bytes>`: from what size of a target on (2 MiB) |
| `BBHOST_CB_UNIFORM=compare` | with the constant buffers read only at constant offsets as uniform buffers (the default; `=0` storage buffers), checks every 16th such draw: each uniform binding the storage binding's bytes from their first, and in the copies' ring the game's bytes, with zeros after a buffer shorter than what its stage reads |
| `BBHOST_UBO_ALIGN=<bytes>` | takes the uniform-offset step as that many bytes (a power of two up to 256, larger than the device's), so the draws whose uniform buffers start off NVIDIA's 64-byte step start off it on any GPU and draw as they draw there |
| `BBHOST_CB_CENSUS=1` | with `BBHOST_TOOLING=1`, counts every constant-buffer binding by stage, by what reads it, by size, by where it is bound from and by its first byte's alignment, and the stages by their buffer count |
| `BBHOST_PIPELINE_BLOB=<name>[,...]` | builds each named pipeline's optimized relink, or a named compute shader's optimized build, once more into an empty pipeline cache and writes that cache's data - the driver's own code of it - to `build/pipeline-blob/` |
| `tools/area_check.py` | twelve places in the game measured the same way every time - frame times, GPU time, draws by how their pixel shader ran, compiles, frames and lift checks - and two builds compared against their own noise ([area-check.md](area-check.md)) |
| `BBHOST_VK_VALIDATE=1` | runs with the Vulkan validation layer |
| `BBHOST_LOAD_HOLD=0`, `BBHOST_LOAD_HOLD_S`, `BBHOST_LOAD_HOLD_BOOT`, `BBHOST_LOAD_HOLD_QUIET_S`, `BBHOST_LOAD_HOLD_TEST_S` | the loading screens' wait for their shaders: off; its cap (10 s); a cold start's recorded pipelines counted as its first load's (on on discrete GPUs, off on integrated ones, where the Steam Deck showed no gain; `0`/`1`; `all`: every shader GX creates too); fewer precompile workers that long after a wait (10 s on discrete GPUs); every load held that many seconds, whatever its shaders - see **Loading screens wait for their shaders** above |
| `BBHOST_PRECOMPILE_WORLD=<n>` | n precompile workers in the world (the start and the loading screens keep theirs); with 0 what is queued waits for the next loading screen, and a draw that needs a shader still queued translates it itself |
| `BBHOST_TRANSLATION_CACHE_MIB=<n>` | what each translation cache file may hold, 64 to 16384 (1024 by default); past it the entries a run did not use go first |
| `BBHOST_PREDICT_PS_CLIP` | the pixel shaders' clip twins built at the start (on on discrete GPUs, off on integrated ones, where the Steam Deck showed no gain; `0`/`1`) |
| `BBHOST_HULL_PREBUILD=0`, `BBHOST_TESS_DYNAMIC_STRIDE=0`, `BBHOST_HULL_PREBUILD_CHECK=1`, `BBHOST_HULL_PREBUILD_ONLY` | tessellated meshes' pipelines built ahead of their draws: off (on by default); native hull pipelines with their meshes' strides fixed (dynamic by default), which turns the prebuild off too; the check against the in-order build; the sets to keep it to - see **Tessellated meshes' pipelines ahead of their draws** above. `BBHOST_TESS_NATIVE_LINKED=1` links a native hull pipeline from libraries where the driver has them (built whole by default); `BBHOST_LOG_TESS_CREATIONS=1` logs each tessellation stage GX creates, with its flip and its bundle entry |
| `BBHOST_GX_HOLD_WRITTEN=0` | a buffer's or texture's memory goes back to the game's heap as soon as the game lets it go, even with a GPU write into it still to run (held until that write has run by default: a late one landed in whatever the game put there next) |
| `BBHOST_TEST_UPLOAD_WAIT=<n>` | every n-th texture upload a bind makes waits as if a GPU write were still to land on its bytes in the recording being made: submitted in the middle of its draw, waited for, then detiled - the path a pending write takes, run where none asks for it (counted apart in the exit report) |
| `BBHOST_TEST_NO_PUSH_DESCRIPTORS=1` | the graphics driver taken for one without push descriptors (`VK_KHR_push_descriptor`; AMD's older ones under Windows): each draw's constant buffers in its descriptor sets, and the drawing pool not started, as it commits no such draw |
| `BBHOST_TEX_MODS_DELAY_S=<s>` | the first walk of the texture replacement folders waits that long, as on a slow disk: for a check of the textures made before it |
| `BBHOST_TEX_MODS_PAUSE_MS=<ms>`, `BBHOST_TEX_MODS_RETRY_MS=<ms>` | the texture replacement folders' watcher: its pause between walks fixed at that (50 times the last walk's time otherwise, 2 to 30 s); how long after a failed read a file is read again (30 s, twice as long after each failure more, up to 32 minutes) - the unit test's |
| `BBHOST_VA_TRACE=1` | logs every guest-memory import made, put in place, retired and freed, every window whose page-table entries move, every device buffer made through `create_dev_buffer` with its owner and every staging or scratch chunk freed (`va:` lines, the wall clock in seconds and microseconds, to match `journalctl -k -o short-unix`); a device fault report then looks its addresses up in them. `=2` adds the driver's own binds and unbinds where it reports them (VK_EXT_device_address_binding_report) |
| `BBHOST_VA_KEEP` | without the trace, the same events of ours (imports and buffers let go and freed) kept in a ring of 65,536, not logged, where the device reports its faults and is not NVIDIA's; a device fault's report then lists what last lived at its address and how long ago it went. `=2` keeps the driver's unbinds too (images and buffers freed, by type and handle; the newest names the kind of read that faulted), at 4% of the frame rate uncapped on a Radeon 8060S, so only when asked; `=0` keeps nothing. Added after a page fault after long play (2026-12-18) that the report could only place outside every import |
| `BBHOST_GPU_PROFILE=1` | per-pass GPU timings |
| `BBHOST_GPU_CHECKPOINTS=markers` | the GPU's progress markers (VK_AMD_buffer_marker, which NVIDIA's drivers have too) everywhere (`amd`, the value's first name, does the same), not only while a loading screen is up, as they are by default: two words before each draw and dispatch, and the front end's word before the ops between them where it stops or the pass changes - barriers, pass ends and begins - with every op noted. A lost device then names the draw or dispatch the GPU had started, the op its front end had reached, the ops between the two, how far it had come with the presenter's copies, and whether a barrier among them says the draw had finished (barriers hold the front end on NVIDIA's and AMD's GPUs; the specification does not promise it); the ops after the reached one up to the next that would have written a word of its own, which the GPU was in or had not started; and for every buffer those ops name, the memory it is in - an import of the game's memory (host memory, with its guest address), a home, a twin, GX's buffer copies, a ring, upload staging (the memory types the imports and the rings take are logged as they are made); a loss after a loading screen's markers ended says so, and that they were off there. The default's window opens at the first submission recorded once a loading screen is up and closes at the first one 200 ms after it has gone, and nothing of them is written or done in between - in the world they cost frames. `=0` keeps them off in loading screens too; `=after-loss` also marks everything for the three starts after a loss; `=amd-dry` and `=loading-dry` record them, everywhere or in loading screens, on a device without the extension (lavapipe) |
| `BBHOST_GPU_MARKER_OPS=all` | with the markers on, the front end's word before every op between draws: where the front end was held between two barriers shows too, at a cost on NVIDIA's GPUs, where a word between two copies holds them apart |
| `BBHOST_MARKER_TRACE=<prefix or *>[:n]` | with the markers on, the ops noted after the first n (4) draws of the pipelines whose name starts with the prefix, and every 300 flips what a lost device would say from the words as they stand |
| `BBHOST_TEST_LOSS_REPORT=<flip>` | with the markers on (`BBHOST_GPU_CHECKPOINTS=markers-dry` on lavapipe), once, at the first 300-flip report when that many flips have been shown: the report a lost device would make from the ops recorded and words made to fit them - the GPU stopped at the newest transfer barrier out of a batch of copies and fills after a draw, then at a submission's start - with nothing lost or hung |
| `BBHOST_TRANSFER_CENSUS=1` | counts every buffer copy, fill and update and every buffer-image copy by whether it reads or writes host memory (a buffer outside the device-local heaps, or the game's own memory imported), with their bytes and the transfer batches holding any: a line every 120 flips, the same by call site every 1,200 flips, the whole run's at the exit (`gpu: transfer census ...`) |
| `BBHOST_RINGS_STAGED=compare` | the rings the CPU writes staged as with `=1` (on a graphics card with a transfer queue; `=graphics-compare` staged with their copies on the graphics queue, on any card), and one copied span in 64 (its first 256 KiB) read back after its copy, by the submission that made it, and hashed against the bytes its staging held at the submission once that submission has run; the differing ones logged, the counts in the `gpu: staged rings:` line (the 300-flip report and the exit) |
| `BBHOST_VERTEX_SHARE_CHECK=1` | each copy as recorded that a later draw of the same recording binds again checked against the memory it was copied from, at that draw: the counts at the end of the `vertex data as recorded` line, the first differing ones logged |
| `BBHOST_COPYBACK_WATCH=1` | (Linux) each copy-back the command processor makes into a dynamic buffer closed to the CPU - every 4 KiB page of it in every view, inaccessible - until the copy's submission has run: a CPU access to it is counted (in the range or beside it, read or write, by which thread, the first few named) and let through one instruction at a time; a Map handing the buffer's memory out in that time is counted; a buffer the CPU reached keeps its later copy-backs on the old path; the counts in the `access watch` line |
| `BBHOST_KNOWN_WATCH=1` | (Linux) the same watch over each vertex record of a middleware draw copied as known memory (YEBIS's, Scaleform's), from the copy until the draw's submission has run: an access in the range is the library touching bytes it keeps for the draw; the counts in the `access watch` line |
| `BBHOST_COPY_ELIDE=compare` | the copies left unmade are made as well, and at each one's end its source is compared with its destination on the GPU: a difference is a write that reached the source unnoticed (counted and logged; `=0` makes every copy where the game asks for it) |
| `BBHOST_UNREAD_MAPS=0`, `=compare` | the velocity map, the half- and quarter-size depths and the copy of the lit picture made in every view, those nothing reads them in too (by default they are left out of those: **Maps nobody reads**, above). `compare` cannot draw both ways, since what differs is a map nothing reads: it makes them all and counts the draws that read one where the default would have left it out, and 0 belongs in the exit report's `unread maps` and `the scene's copy` lines (`BBHOST_UNREAD_MAPS_MUTANT=1` with it takes every copy for unread: where there is water or distorted air the count is then above 0). One rule rests on the game's code alone: the effects that draw over the half-size depth (type 10001 of the effect files, eleven of the game's effects) keep the depths while one lives, and no test run has met one |
| `BBHOST_POST_TILES=0`, `=compare` | the sun shadow's blur drawn over the whole screen (by default over the tiles near a shadow's edge alone: **The sun shadow's blur, at the shadows' edges**, above). `compare` draws by tiles, and each pass whole as well, into images of its own, and compares the two results on the GPU: 0 differing, and 0 other draws at the second image, belong in the exit report's line, which has the share of the screen's tiles drawn too (with `BBHOST_TOOLING=1` as well). `BBHOST_POST_TILES_MUTANT=1` has the sort look at each tile alone and not around it, which `compare` must catch |
| `BBHOST_GLOW_REGIONS=0`, `=compare` | the glow's blurs and its addition to the picture drawn over the whole screen (by default in the regions something glows in, or near, alone: **The glow, where something glows**, above). `compare` draws by regions, and each such pass whole as well, over a copy of what its target held, and compares the two on the GPU: 0 differing belongs in the exit report's line, which has the share of the screen drawn too (with `BBHOST_TOOLING=1` as well). `BBHOST_GLOW_REGIONS_MUTANT=1` takes light to reach no further than its own texel, which `compare` must catch |
| `BBHOST_MERGE_DRAWS=0`, `=compare` | the depth of field's two pairs of draws over the whole screen drawn apart, as the game asks for them (by default each pair is made one draw: **Two draws of the depth of field in one**, above). `compare` makes each one, draws both as well, into another image, and compares the two on the GPU: 0 differing belongs in the exit report's line (with `BBHOST_TOOLING=1` as well). `copy` or `mix` makes one of the two pairs alone. `BBHOST_MERGE_DRAWS_MUTANT=1` reads the added texel one to the right, which `compare` must catch |
| `BBHOST_MOTION_TILES=0`, `=compare` | the motion blur's two draws over the whole screen (by default over the tiles something moves in, and those the second draw reads there, alone: **The motion blur, where something moves**, above). `compare` draws by tiles, and each pass whole as well, into images of its own, and compares the two on the GPU: 0 differing belongs in the exit report's line, which has the share of the screen drawn too (with `BBHOST_TOOLING=1` as well). `BBHOST_MOTION_TILES_MUTANT=1` leaves the tiles out that the second draw only reads from, which `compare` must catch; `=2` takes every second draw for one that is not as expected, so that the first is completed each time, and 0 may differ then. `BBHOST_TEST_FILTER_STEPS=1` takes the device's filter for one that goes in steps of 1/256 of a texel: only to run this, and the depth of field's first pair at a smaller 3D resolution, on a software device under the validation layer |
| `BBHOST_GRADING_TABLE=0`, `=compare` | the colour grading's table read as the game makes it, in 32-bit floats (by default a copy of it in 16-bit fractions: **The colour grading's table**, above). `compare` draws the pass both ways and compares the two on the GPU: some pixels one step of 255 apart (a few in a billion on a Steam Deck, one in some two hundred on an NVIDIA card), and 0 by more, belong in the exit report's line (with `BBHOST_TOOLING=1` as well) |
| `BBHOST_MESH_RUNS=0`, `=1`, `=2` | the world's meshes drawn whole, or without what of them is off the screen (**Scenery outside the view**, above: the default on an integrated GPU, and on a graphics card while it is the limit). With `2` each draw is followed by what it left out, in an occlusion query of its own and in front of everything drawn so far: 0 draws with samples on the screen belong in the exit report's line, which names the pipelines of others. `BBHOST_MESH_RUNS_MUTANT=1` takes the screen for a fifth narrower and lower than it is and `=3` for a hundredth, which `2` must catch; `=2` does not ask at a draw's place whether the constants it was cut by are still the same |
| `BBHOST_DEPTH_FIRST=0`, `=1`, `=compare` | the main geometry pass drawn as the game has it, or with the depth of its walls ahead of it (**The walls first**, above: the default on AMD's integrated GPUs, and on AMD's and NVIDIA's graphics cards while they are the limit). `compare` draws the pass a second time as the game has it, into images of its own, and compares all of the two bit by bit on the GPU, colours, depth and stencil: 0 differing belongs in the exit report's line, which has how many draws had walls, and which draws ended it. Not with `BBHOST_GPU_PROFILE=1` or `=2`, which record every draw at once |
| `BBHOST_TEST_CARD_LIMIT=0`, `=1`, `=<n>` | what the two above go by on a graphics card (**While the card is the limit**), told for a test: never the limit, always, or changing every n-th frame. With the last their checks go by it too, so passes in the middle of which it changes are compared as well |
| `BBHOST_RANGE_GUARDS=0`, `=2` | the local lights' programs worked out in full for every pixel, or with each light's own branch and none round several (**Lights, where they reach**, above). A change of it makes the 84 programs' modules anew, once |
| `BBHOST_MULTI_DRAW=0` | the runs a cut mesh is drawn as in a draw call each, as on a device without `VK_EXT_multi_draw` |
| `BBHOST_SCREEN_PASS=0` | the game's last pass over the whole display buffer instead of the picture and 16 pixels around it (**The last pass, where the picture is**, above) |
| `BBHOST_SCREEN_COPY=0`, `=compare` | that pass drawn also where it only copies the picture (by default the two images change places: **The last pass, left undrawn**, above). `compare` draws it there over the whole buffer and compares the display buffer with the picture on the GPU: 0 differing belongs in the exit report's line, which has the share of the frames it is left out of and, by reason, those it was drawn in |
| `BBHOST_TEX_FORGET=compare` | with copies left unmade: at each exchange of two targets' images the tables of views are walked whole, each entry of either target looked up in the lists the exchange goes by, and each view given the other image's is resolved again at its next binding; both counts of differences belong at 0 |
| `BBHOST_FP_CONTRACT=1` (`ps`, `cs`) | the game's pixel and compute shaders (or one of them) reach the driver without their `NoContraction` decorations, so it may fuse a multiply and the add after it (`src/host/fp_contract.h`): what the lifts' exact arithmetic costs a GPU whose only fast multiply-add is a fused one. A pixel shader that writes its depth and the stages that make positions keep theirs |
| `BBHOST_CB_RANGE_CHECK=1` | a lifted shader checks each dword it reads from a uniform buffer against the buffer's range (0 at or past it), and a buffer shorter than what the shader reads is bound as a uniform buffer too. By default there is no check and such a buffer is copied with zeros after its bytes; one that cannot be copied is left a storage buffer, and its pipeline named once in the log. The exit report counts both. Translations and lifts made with it are kept apart in the cache |
| `BBHOST_RINGS_STAGED_TIME=1` | the staged rings' copies timed on the GPU where they run in a command buffer of their own on the graphics queue (`BBHOST_RINGS_STAGED=graphics`: a timestamp before and one after them); the average, the longest and the time a flip in the `gpu: staged rings:` line |
| `BBHOST_UPSCALE_CHECK=4` + `tools/upscale_check.py` | the upscalers' reprojection check, with an upscaler on and `BBHOST_UPSCALE_JITTER=0`: in place of the upscaler's picture, green where the motion explains how the scene changed since the last frame, red where it does not, blue where a surface came from off the screen; every 30 frames the log has red's share of what changed, over the picture and in sixteen bands of its width, and the tool sums it over the windows where the picture moved |
| `bbhost --stream-selftest[=N]` | checks the command stream headless against a CPU model, N rounds (16 by default), and exits with 0 when it matched; run it with `BBHOST_VK_VALIDATE=1` too |

## Light shafts and skin lighting

Two effects of the game's own, each a setting under Graphics > EFFECTS and
on as the game has them. From v0.2.27 to v0.3.1 bbhost drew neither: the
Performance patch built into it ([modding.md](modding.md#patch-manifests))
wrote over the places that turn them on. It had taken out the swell of the sea
in one chalice dungeon too (`GXOceanWave`), which is drawn as the game has it
again, with no setting.

| Setting | What the game draws | Where |
|---|---|---|
| Light shafts | YEBIS's shafts of a bright light, drawn small and laid over the picture; what stands in front of the light cuts them, by the scene's depth in the picture's alpha | the Research Hall with the Astral Clocktower, and the cutscenes whose area file asks for them |
| Skin lighting | the light on skin in a target of its own, blurred across and down (`GXSssBlurX`, `GXSssBlurY`) but not over an edge of the depth, and added to the picture: light seems to spread under the skin | wherever there is a face or a hand |

The light shafts' switch is a field of the block of post-process parameters,
which the game fills in for each view and bbhost clears with the setting off.
Skin lighting's is a switch of the scene renderer, a byte, as are screen space
reflections' and the dynamic lights' shadows'. `engine/renderer_switches.h`
has them and the rules: off, a switch is cleared before every view; on again,
each renderer gets it back once, as the game's set-up gives it, and the debug
menu's rows over the same bytes work as before. The targets are made either
way, so a change shows in the next frame. `BBHOST_LIGHT_SHAFTS` and
`BBHOST_SKIN_LIGHTING`, `0` or `1`, go over the settings for one run. On a
Steam Deck the two blurs of skin lighting cost 0.07 ms a frame.

## The water interaction

The game can simulate waves on its water: a grid of the water's height that
goes along with the camera, stepped 30 times a second
(`GXWaterInteractionHeightMap`), and a map of its slopes
(`GXWaterInteractionNormalMap`), both read by the water around the camera. The
steps of Rom and of the spiders around it push it: of the game's 10,540 effect
files, three hold the particle that does. The rings around a character's feet
are an effect of another kind.

No wave ever shows, in the original game either. A push goes to the water
surfaces whose box it touches, and each surface is registered while its model
is being made, with a box the model works out only later: an empty one. The
function that would put the right box in its place is in the program, and
nothing calls it. So the height is 0 everywhere, and the water's shaders weigh
the slopes by ten times the height: not at all.

bbhost holds the simulation off (`engine/renderer_switches.h`). The water then
reads a 2x2 grid in its place, the game's own, which holds the same 0, so the
picture is the same to the bit; the three height maps and the map of slopes,
64 MiB, are not made, and their passes not drawn, which were 0.58 ms a frame in
the Forbidden Woods and 0.33 ms at Rom's lake on a Steam Deck. With
`BBHOST_WATER_INTERACTION=1` it runs as the game has it (its steps held to 30 a
second at any frame rate: `decomp/gx/water_gate.cpp`), and the exit report
counts them.

## Colour precision

The game keeps the lit scene in RGBA16F, 16 bits a channel, until the tone
map: the target every light and every blended surface is added to, the copy of
it that glass, water and distorted air read, and the two of the reflections.
**Colour precision** (Graphics > DETAIL) can make them R11G11B10F, which holds
the same range in 4 bytes a pixel for 8 (`scene-colour`,
`engine/patch_manifest.cpp`: one byte of the game's code):

| Setting | The lit scene |
|---|---|
| Auto (the default) | `Reduced` on an integrated GPU, `Full` on a graphics card |
| Full | RGBA16F, as the game makes it |
| Reduced | R11G11B10F: steps of 1.6% of a value, 3.1% in blue, so a slow gradient in fog or a dark sky can show them |

An integrated GPU reads and writes the computer's own memory, and there
`Reduced` tells at any size: 1.8% more frames on a Steam Deck over five places
(0.16 ms a frame), 3% on a Radeon 680M under Windows at 1280x800. A graphics
card has something of it at 3840x2160: 1.6% on an RTX 3070 Ti, 3% on an RTX
4070. From v0.2.27 to v0.3.1 everybody had it. A change makes the scene's
targets again while the game runs; a plugin's 8-bit colour
(`scene_colour_bits`) goes over it, and `BBHOST_COLOUR_PRECISION=auto`, `full`
or `reduced` over the setting for one run. The pipeline list a release carries
has the pipelines for both formats, and a start builds those of its own
([full-tour.md](full-tour.md)).

## Screen space reflections

The game shipped with its reflection pass switched off. **Screen space
reflections** (F9, PC Settings) was, for a day, bbhost's own pass (`src/host/ssr_pass.cpp`):
after the light composite has written the scene it builds a pyramid of the
nearest view distance from the G-buffer's depth and a pyramid of this frame's
lit scene, traces one ray a texel at half the scene's size - in strides that
grow where nothing is near, and only for surfaces glossy, near and turned
enough to mirror something on screen - smooths the result over each texel's
own surface (wider the rougher it is), and adds it to the scene at full size
as the difference the game's ambient pass would have made with this
reflection in place of the cube map's. A wet street then mirrors the railings
and the figures on it and loses the sky's glow where a building stands in the
way; the sky itself, and anything off screen, stays the cube map's.

What is mirrored is the LAST frame's finished scene, carried into this
frame's view: the light composite comes before the game's effects
(blood, sparks, fire, the lamps' glow) and its transparent draws, so this
frame's scene at that point has none of them. When YEBIS's copy - the post
chain's first pass, the upscaler's picture back in it - takes the scene,
bbhost keeps a half-size copy of it with that frame's camera; the next frame
reprojects each texel's view position into it (`ssr_reproject.comp`) and
traces over that, falling back to this frame's scene where the last one
saw nothing (an edge of the screen, a cut). `BBHOST_SSR_LATE=0` traces this
frame's scene as before (no effects in it). The log's 300-flip line counts
the frames reflected from the last frame's scene.

It costs about 0.4 ms a frame at 1600x900 on a Radeon 8060S. The game's own
pass, which the patch of that name switched back on, marched every pixel
against plain depth and read the LAST frame's picture: 1 ms at a quarter of
the size, 3.9-4.2 ms at half.

Since 2026-12-18 the setting is the game's own pass again, at a quarter of
the render size: bbhost's did not reflect properly in play (Kyo). It stays in
the code, off; `BBHOST_SSR_OWN=1` runs it in place of the game's.

Reflection quality is back with it: Quarter (the default) or Half, the
game's own size. Both sizes come from the render size as the targets are
made, so they follow any Resolution, including a change while the game runs.
A Full size (the render size: the game's two `shr` by 1 left out of both
target blocks) was added and taken out again on 2026-12-18: four times
Half's pixels, too dear on the GPU (Kyo).

The pass blurs its picture down a chain of targets, one a level (480x270 to
1x1 at 1080p's Quarter), and the ambient pass and every model drawn forward
read them as one texture of nine or ten levels, by the surface's roughness.
The levels are images of their own here, so they are copied into the levels of
one (`host/textures.cpp` `rt_mip_chain_view`) - when one of them was drawn
since the last copy, once or twice a frame. It was at every bind: the render
pass ended, the GPU drained on both sides of the copies and the pass begun
again for each forward draw. Striking bushes in the Hunter's Dream, whose
leaves are such draws, took an RTX 5070 Ti from 8.5 to 21 ms a frame that way,
some 330 passes more (#290). On a Radeon 8060S at 1080p, 32 flips one way and
32 the other in one run, the swings cost 6.46 ms of GPU time a frame before
and 5.70 after, and the passes stay at 125 a frame, from 176
(`BBHOST_RT_MIP_CHAIN_REUSE=0`: at every bind; `=2` alternates). A level the
binding draw itself draws into is copied and not kept - its write is numbered
before the draw is recorded, so the copy holds what was there before it - and
a level whose own copy from another target was left unmade
(`BBHOST_COPY_ELIDE`) gets that copy first. The exit report counts both.

Half's horizontal streaks (Kyo, 2026-12-18) come from the upscaler's jitter,
not from the ray march. These are headless runs at 1080p with Half on, six
frames 2 s apart in the same run. The measure is the high frequency between
rows of the reflection's difference from SSR off, on the street left of
the hunter:

- TAA: the streaks come and go between frames (0.23 to 0.66).
- No upscaler: every frame is clean (0.26).
- TAA without its jitter (`BBHOST_UPSCALE_JITTER=0`): every frame is clean (0.23).
- The jitter's sign reversed (`=neg`): every frame streaks (0.59 to 0.73).

The jitter moves the viewport of the camera's draws into the scene's depth,
which the game's pass reads without knowing it. On a street seen at a grazing
angle, the offset in some directions sends the march into the surface it
starts from. The direction matters, since reversing the jitter makes every
frame streak. Quarter streaks too, but softer.

Partly fixed (2026-12-18): the pass's matrices get the frame's jitter
(host/render.cpp ssr_unjitter_locked: its inverse projection and its
reprojection to the previous frame, constant buffer 1's dwords 0-15 and
48-63, and the projection's x and y offsets at 18 and 22), so its rays start
from the depth where the jittered draws put it. `BBHOST_SSR_UNJITTER=0` turns
it off, `=neg` reverses it. Counted as short bright dashes on the street, a
mean over six frames of one run each, 1080p, TAA:

| | fix on | fix off | jitter off | fix reversed |
|---|---|---|---|---|
| Half | 2.5 | 9.2 | 0.3 | 7.5 |
| Full (since taken out) | 3.0 | 5.5 | 0.0 | - |

So the sign is right and most dashes go, but not all: something else the pass
reads still carries the jitter. Not found yet.

Checked along the way: the ray march's step scale (the SSR parameter block's
+0x2c, 1.0, written by the graphics manager's constructor at 0x12a8cf7 and
read every frame) does not change the look. Step 0.0, the shadPS4 list's, is
dearer (86 fps against 62 when written live) and still streaks. Neither does
+0x20 (0.0002 against 0.002). Comparing frames from different runs is no use
here: two SSR-off runs differ on the street as much as SSR does. Compare
within one run instead: `ssrparam <hex offset> <float>` and `opt` test
requests, with dumps between. `BBHOST_SSR_STEP=list|game|<number>` sets the
step from the start.

Tests: `BBHOST_SSR_SPLIT=1` reflects the right half of the screen only;
`BBHOST_SSR_VIEW=1` adds the reflection alone, `2` the gloss (green) and the
trace's confidence (red), `3` the normals, `4` the view distance in bands,
`5` the traced colour; `BBHOST_SSR_RESOLVE=0` leaves the smoothing out;
`BBHOST_SSR_STRENGTH=<percent>`. `BBHOST_DRAW_CENSUS=1` (not the
reflections': a count of every draw by its programs, vertex count and
targets, a line every 600 flips; `=2`: what repeats - a shadow map's draws
against the same draws of the flip before, with the dwords of their vertex
stage's constant buffers that differ, and each pass's meshes drawn more than
once in a flip; a report every 300 flips; `=3`: whether a draw's state -
programs, state objects, targets, descriptor layouts, views, samplers - is
the draw before's, and whether its pipeline key, pipeline and images then are
too, a line every 600 flips: [repeat-draws.md](repeat-draws.md)).

## The sun's far shadows

The sun's shadows come from four cascades, drawn into one 2x2 atlas each
frame; cascades 2 and 3 cover the far shadows, some 8 m to 30 m away, and
their casters are about a fifth of the frame's draws in Central Yharnam.
Above 60 fps bbhost draws those two at 60 a second instead of every frame:
one of them a frame, never older than 25 ms, and at once when the camera has
turned about 2 degrees or moved half a metre since that cascade was drawn, or
the light, the splits or the atlas change. Cascades 0 and 1 (the hunter, the
enemies near) are drawn every frame. Each drawn cascade clears its own
quadrant of the atlas (a rectangle clear token) rather than cascade 0
clearing all four, so a cascade left out keeps last time's shadows and the
matrices they were drawn with (`engine/shadow_cadence.h`). When all four are
drawn, the renderer makes their clears one of the whole atlas again
(`host/clear_parts.h`): a graphics chip can clear a whole depth image by its
tile data alone, while a part is drawn, every texel of it.
`BBHOST_GX_CLEAR_PARTS=0` clears each quadrant by itself.

Performance mode draws them at 30 a second. `BBHOST_CSM_RATE=<Hz>` sets the
rate (`0`: every frame, as the game); `BBHOST_CSM_TRACE=1` logs every 600
frames how often each was drawn and why; `BBHOST_CSM_SKIP=<mask>` (a
measurement) never draws the main view's cascades in the mask.

Measured headless in Central Yharnam on a Radeon 8060S, alternating runs
(2026-12-19): at 640x360, where the command processor limits, 118 and 116 fps
without it against 125 and 124 with it (+6%, the lowest second 105-110
against 113-119); at 1080p, where the GPU limits, no change (108 against
104-108). Each far cascade was drawn about every other frame at 100-115 fps.
At 60 fps or below every cascade is drawn every frame.
