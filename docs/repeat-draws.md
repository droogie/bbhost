# A draw that repeats the draw before's state: the design, measured

Nothing here is built yet but the census that measured it
(`BBHOST_DRAW_CENSUS=3`). This page is the plan for a fast path in
`draw_impl` (`src/host/render.cpp`): a draw whose programs, state objects,
targets, descriptor layouts, views and samplers are those of a draw just
before it takes what those decided - the pipeline key, the pipeline, the
views and samplers - instead of working them out again. What a draw's own
data decides (its vertex and index buffers, constant buffers, user data, the
counts) is worked out as today.

It is the next step after the run batching (`BBHOST_RUN_BATCH`,
[list-resolve.md](list-resolve.md)), which already has a run's draws share
their targets' lookups, and it is built the same way: a reuse taken only when
nothing that could change the answer has happened since, the same inputs by
comparison, and a compare mode that works every answer out as before and
counts where the reused one would have differed.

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

## What it would save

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

## The fast path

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

## Proving it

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

## Risks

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
