# A draw that repeats the draw before's state: built, measured, dropped

A fast path in `draw_impl` (`src/host/render.cpp`) was built and measured on
2026-12-18 and is not in the code: a draw whose GX records repeated the draw
before's took the answers that draw left - its key stages and its images'
prefetch - instead of working them out again. It was right everywhere it was
checked and saved nothing: the draws that repeat are the ones whose answers
were cheap already. This page keeps how often draws repeat
(`BBHOST_DRAW_CENSUS=3`, still in the code), what was built, how it was
checked and why it did not pay, so that it is not built again unless what it
rests on changes.

## Measured (2026-12-18)

Central Yharnam, the test save standing at the lamp, Radeon 8060S, headless
1080p at a 60 cap, bindless descriptors and packed records on (the defaults
since then), four reports of 600 flips:

- **1,768-1,854 draws a flip**, 110 of them without GX records (the draws
  that come through packets; left out of everything below).
- **472-548 a flip (26-30%) have the draw before's state**, by a fingerprint
  over the vertex and pixel programs' and the input layout's ids,
  `program_fp`, the vertex table's slot, the primitive, the edited shaders'
  salt, the hull, domain and geometry shader objects; the blend,
  depth-stencil and rasterizer state ids; the colour and depth targets as the
  target lookup answered them and their write masks; each stage's `desc_fp`,
  descriptor count, resource masks and slot bits; each view's id (its T#'s
  bytes where it has none); each sampler's 32-byte record.
- **For every one of them the pipeline key, the pipeline and the views and
  samplers were the draw before's**: no fingerprint matched while what it
  stands for differed, in ~1.2 million matched draws.
- **203-207 more a flip (11%) have the state of one of the recording's last
  eight draws** (a pass alternating two or three materials): together ~40% of
  the draws with records.
- **A draw's first difference from the draw before**: its programs 738-739 a
  flip, its views alone 384-388, its state objects 56-64, its targets 5, its
  descriptor layouts and samplers 0.

What the reused sections cost (`BBHOST_GX_COST=1`, the same day, uncapped,
ns per draw over all draws): programs and vertex input 420 (of which the
program and fetch-shader lookups and the parsed fetch are reusable, the
vertex buffers' placement is not), pipeline key 299, pipeline lookup 81,
images' prefetch 205. A draw is ~4.0 us in all.

The shadow maps were looked at first and are not a case for reuse across
frames: no shadow draw has the bytes of its draw in the flip before, standing
still (`=2`: the cascades' matrices differ at every flip, the cascades fitted
to the view). Across draws within a flip they are: 105 of 282 shadow draws a
flip follow a draw of the same mesh.

## What was built

`draw_impl` kept, on the command processor's thread, what its thread-local
answers had been made from (`BBHOST_DRAW_REPEAT`, on by default in the build
measured):

1. **Key stages.** At the key, a draw whose translations (`paths_for`'s) were
   the draw before's and whose records were byte for byte its records - each
   stage's `desc_fp` and descriptor count, the texture, sampler and
   default-sampler slot bits, each set texture slot's 32-byte record and view
   id, each sampler slot's 32-byte record, compared with `memcmp` - left
   `key_stages` and the list of shapes the key hashes as the draw before left
   them, without calling `resolve_key_stage`. The pipeline key itself
   (`pipeline_key` reads the draw's state), the per-flip salts and the lookup
   were still made at every draw.
2. **Images.** A draw that took the key stages and looked up the same
   pipeline left `stage_images` as the draw before left them, without calling
   `prefetch_stage_images`, its samplers put back as the prefetch made them
   (the mip bias, anisotropy, the look and the stretch adjust them in place).

Either was taken only when:

- the draw was in order on the command processor (no run part, no stage
  4b.1b list draw), GX-native with records, not tessellated, no geometry
  shader;
- every image and sampler binding of both stages came from the records (none
  read through user data, which can point at memory that changed);
- the same recording and run, and nobody else had taken the renderer's lock
  since the draw before (`mu_taken`, as `run_targets` asks);
- the same view epoch (any view or image let go), binding-plan generation,
  target generation and HTILE generation;
- for the images: no GX writes waiting to be drained (they make a surface
  refresh again within its recording), no copy elision decided at the draw,
  and none of its images the destination of a copy left unmade
  (`BBHOST_COPY_ELIDE` binds the copy's source until it is made); the
  upscaler's swap of the scene's picture forgot them.

`=compare` resolved every draw as before and checked the remembered answers
wherever they would have been taken: the key stages, the shapes, each image's
words, view, dimensions, slot and base, the samplers.

### Checked

0 differing, in each of:

- Central Yharnam standing and walking (~3.5 million draws checked);
- lamp travels to the Hunter's Dream, Cathedral Ward and the Forbidden Woods;
- four travels to the Central Yharnam lamp, the area reloaded each time (its
  textures let go and made again: the view epoch refused every answer from
  before);
- three reloads and Cathedral Ward again with the copy rule narrowed.

Standing in Central Yharnam ~29% of draws took the key stages and ~28% the
images too. The first build refused the images while any copy was left
unmade anywhere: after a lamp travel a copy stays pending through part of
every frame, and 59 of the 72 draws a frame that took their key stages took
no images. Refused only where one of the draw's own images was the copy's
destination, 50 of 72 took them, and in Cathedral Ward ~95 of 113 against
none.

### Why it was dropped

Alternating runs at Central Yharnam on the Radeon 8060S, headless 1080p,
on against `BBHOST_DRAW_REPEAT=0`:

- Uncapped, three pairs: 121.1 / 125.3 / 116.8 fps on, 127.3 / 117.8 / 122.2
  off - the runs' drift (~5 fps), and no difference under it.
- At a 60 cap, two pairs: the command processor 49.1% and 41.2% of a core on,
  50.8% and 44.5% off - with a 7-point move between pairs of the same
  setting, within that too.
- `BBHOST_GX_COST=1` at a 60 cap, the sections themselves, ns a draw over all
  draws, three reports each: the pipeline key 243-258 on, 226-235 off; the
  lookup 88-89 against 81-83; the prefetch 222-236 against 221-227.

The key got dearer: the ~70% of draws that took nothing still asked, and kept
their records for the next draw. The prefetch got no cheaper: a draw that
repeats the draw before finds its views and samplers in memos the draw before
has just warmed, so what it skipped was the cheap case of a section whose
average is made by the draws that change. A reuse of the pipeline key and
lookup too (the design's) would meet the same: `gfx_lookup`'s memo and the
binding plans answer a repeated draw in a few compares already. What would
pay is less work for the draws that change, not a path around the ones that
do not.

## The design: what it was estimated to save

On a matched draw, ~550-750 ns of ~4,000: the program and fetch lookups
(~100-150 of the 420), the key (~250 of 299: the per-flip parts below still
run), the lookup (81), the prefetch (205). Over ~40% of draws, ~250 ns a draw
on average, ~6% of the command processor's time - where it limits the frame
rate (uncapped, a Steam Deck at 60) about 6% more frames, and at a cap ~3
points of a core less. Estimates from section averages, not measured on the
matched draws alone; the first build's A/B decides.

The fingerprint must not eat that: hashed on the command processor it is
~150-250 bytes a draw, ~40-60 ns on every draw. It is to be made on the GX
threads instead, where packing a draw's records already reads every field it
covers (`gx_trace.cpp` snapshot_records/pack), and carried in the slot as
`desc_fp` is: the command processor compares one word, plus the targets (its
own answer, from the run batching).

A second tier, not in the first build: the ~387 draws a flip whose views
alone differ keep their programs, state and targets, so their program and
fetch lookups and - where the views' dimensions and sampler modes are the
same - their key and pipeline could be reused too, with only the prefetch
done again. `=3` would need to count how often the key then matches.

## The design

In `draw_impl`, in order only at first (no run part, no stage 4b.1b list
draw: `part` and `t_run_draw->list` keep today's path), for a GX-native draw
with records, not tessellated, not a geometry-shader draw, not a copy-elide
draw (`t_elide_bound_n`), not one of Native+'s passes:

1. **Programs**: `vs_cp`, `ps_cp`, `fetch`, `fetch_hash` and the parsed fetch
   from the remembered draw. `plan_vertex_input`'s per-draw half (each
   element's buffer and offset from `vtx_rec`, the mirrors, the handles),
   `place_vertex_table`, `t_vertex_span` and `pack_vertex_input` run as
   today.
2. **Key**: `vs_paths`, `ps_paths`, `key_stages` and `key` taken. What the
   section does besides the key, which is per flip or per camera, runs as
   today: `pixel_cut_live_write`, `look_camera_draw`, `upscale_view_terms`,
   `texture_key_dims_note`, `look_prewarm_seen`, and the salts that are
   flip-dependent (the pixel cut's and the snap cells' are hashed into the key:
   the remembered key is taken only within the flip it was made in).
3. **Lookup**: `pl` taken. The asynchronous builds' and relinks' drains at
   the draw's start (`apply_lean_builds_locked`, `apply_relinks_locked`) bump
   a pipeline generation; a draw taken after a bump does the lookup.
4. **Prefetch**: `stage_images` taken. `texture_view_by_id`'s refresh of a
   surface runs once per recording, so the draw before, of the same
   recording, has done it; a view's retirement (`defer_destroy_view`) and a
   surface made again or refreshed bump an images generation.
5. **Checks onwards** as today: the sampler adjustments (mip bias, anisotropy,
   look, stretch) are applied to the taken samplers again, since they mutate
   `stage_images` in place; the remembered copy is the one before them.

**When the remembered draw is taken** (all, as `run_targets` asks):

- the same recording (`g.record_serial`);
- nobody else took the renderer's lock since (`mu_taken == acquires + 1`);
- no target made or resized (`g_rt_gen`), no HTILE fill (`g_pending_htile_gen`);
- the pipeline and images generations above unchanged;
- the same flip;
- the fingerprint equal (the GX thread's, and the targets' answer);
- the draw before's path was today's whole path or itself a taken one (a draw
  that returned early, failed or stopped leaves nothing to take).

A ring of eight remembered draws, by fingerprint, as the stage-set cache's
eight ways (`stage_set_matches`), takes the 11% the draw before misses.

## The design: proving it

- `BBHOST_DRAW_REPEAT=compare`: the whole path as today on every draw, and on
  a draw that would have taken one, the remembered `key`, `pl`, `vs_cp`,
  `ps_cp`, `fetch_hash`, `key_stages` and `stage_images` against the ones
  just made, counted by which differed and the first few logged - as
  `BBHOST_RUN_BATCH=compare` does for the targets.
- Compare runs before it becomes a default: the test save standing and
  walking (Central Yharnam), a load into another area, the Hunter's Dream, a
  boss arena, the menus and the HUD, Native+ HDR on. 0 differing, or each
  difference an input the fingerprint or a generation is then made to cover.
- An A/B in alternating runs, uncapped and at a 60 cap (the command
  processor's CPU), as the packed records were measured.
- `BBHOST_DRAW_REPEAT=0` turns it off.

## The design: risks

- **A side effect skipped with its section.** The sections reused here make
  calls whose effect is not their result (the steps above name them). Each
  stays on the fast path; the compare mode cannot see a skipped side effect,
  only a differing result, so the list is checked by reading, and the compare
  runs look at the picture too (`dump` requests, the reflections, the
  upscaler's motion, the cutaway).
- **A generation not bumped.** A view retired and its handle reused for
  another image would look the same to the fingerprint (view ids are the
  engine's, not Vulkan's): the images generation must cover every way a
  binding's view or sampler can change within a recording.
- **Fingerprint cost on the GX threads.** ~50 ns a draw on threads at ~7.5% of
  a core each; to be measured with the A/B.
