# Contributing

## Ground rules

- **No game files.** No eboot, no game dump, no assets extracted from the
  game, no saves. Everyone brings their own 1.09 dump and decrypted eboot.
- **Your own code.** Other projects (shadPS4 in particular) are useful as a
  reference for facts - enum values, error codes, register layouts, how a
  working run behaves - but bbhost is its own implementation; don't paste
  their code.
- **No secrets.** Tokens, passwords, keys and `bbhost-options.toml` (it holds
  an account token) stay out of commits.

## Setup

1. Build it ([docs/building.md](docs/building.md)).
2. Write a config with your paths: `./build/bbhost --write-config bbhost.toml`
   (ignored by git), then set `app0` and `eboot`.
3. `export BBHOST_APP0=/path/to/CUSA00900` so the tests that read game files
   run instead of skipping.

## Workflow

- `master` always builds. Work on a branch named for the change
  (`render/...`, `perf/...`, `fix/...`) and open a pull request.
- Rebase on `origin/master` before opening it; keep history linear, one
  commit per logical change.
- CI builds Linux and Windows and runs the tests; it must pass. CI has no GPU
  and no game files, so evidence that a change works in game is yours to
  bring.
- A commit message says what changed and why: a short subject
  (`render: the woods' trees are instanced draws`), then the cause and how it
  was checked.

## Releasing

Before tagging, run ctest on the commit with `BBHOST_APP0` set: CI skips
the tests that read the game's files, and `translator_stamp_test` is one of
them - a translator change released under an unmoved stamp hands players
the old shaders from their caches.

A release is an annotated tag on `master` whose message holds the release
notes:

1. Write the notes for players in a Markdown file: what changed for them
   first, then the details. No title line; the release is named
   `bbhost v0.2.17`.
2. `tools/tag_release.sh v0.2.17 notes.md [commit]` tags the commit (default
   `HEAD`) with the notes, then `git push <remote> v0.2.17`. The script keeps
   the notes verbatim: a plain `git tag -F` would drop every line starting with
   `#`, Markdown headings included.

The `release` workflow builds and signs the packages, publishes the GitHub
release with those notes, and the bot posts them to the Discord's #releases
channel. A tag without notes still releases, with GitHub's generated notes,
but is not announced; write the notes on the release and run *announce
release* from the Actions page.

To have a release ready before anybody sees it, or to publish several at once,
tag with `tools/tag_release.sh --staged`: the workflow then leaves the release
as a draft, with every file in place, and announces nothing.
`tools/publish_releases.py v0.2.42 v0.3.0 v0.3.1` looks the drafts over, and
with `--yes` publishes them in that order. Only the last one becomes the latest
release, which bbhost's update notice and its download of the official plugins
go by, and only that one is announced.

## Where code goes

- **System library calls** (HLE) go in the matching `src/hle/*.cpp`; a new
  library family gets its own file and an `hle_register_*()` call in
  `src/hle/runtime.cpp`. Return real handles and outputs: a `return 0` stub is
  a bug. An unavoidable fake is logged once with `HLE fake:`.
- Every function the game calls into is `GUEST_ABI` and reached through the
  FS-switching thunk. Anything that must see the guest's own frame
  (`setjmp`, callbacks into the game) needs `hle_call_guest` or an unthunked
  stub.
- **Patches** to the game's code check the eboot's SHA-256 (patch manifests do
  this for you). Prefer a hook or a host-side fix over a byte patch.
- **Game functions rewritten as source** go in `src/decomp/<area>.cpp`, are
  listed in `src/decomp/decomp.h`, and come with a compare mode that checks
  them against the game's own version ([docs/decomp.md](docs/decomp.md)).
- **Engine knowledge** (layouts, addresses) that plugins can use belongs in
  `include/bbhost/engine/`.
- Windows builds use Clang only (`__attribute__((sysv_abi))`).

## Rendering changes

Bring evidence from a run:

- F12 in game dumps the frame, every render target the last draws wrote and
  the draw list into a folder of its own, `build/f12-<date>-<time>/` (the log
  names it); `tools/f12_check.py <folder> <log>` flags lost clears, size
  mismatches and stale uploads.
- Before and after screenshots of the same place, from a copy of a save
  (`tools/menu_drive.sh` drives the game headless to a screenshot).
- No regressions elsewhere: the smoke target, a run with
  `BBHOST_VK_VALIDATE=1` and no new validation messages, and a second area.
- Where it makes sense, an environment switch that turns the change off, for
  A/B comparisons.
- A change to what the translator, the lifts or the HLSL printer make (any
  byte of a translation, a lift or its HLSL) moves its stamp in
  `src/gcn/stamp.h`: players' shader caches are kept by those stamps, not by
  the sources' text. `translator_stamp_test` (with `BBHOST_APP0`) fails when
  what they make moved under the same stamp; after moving one, record the new
  hashes with `BBHOST_STAMP_RECORD=1 ./translator_stamp_test`. Anything else -
  comments, refactors, deletions, the cache's own file - keeps every cache.
  The check runs the vertex, pixel and compute stages; the tessellation,
  geometry and export stages' translations and lifts, whose inputs come from
  a draw, are kept by their sources as well, comments and spacing left out
  (`cmake/gcn_source_hash.cmake`): any change to the code makes those again.

## Performance changes

- Pin A/B runs to one NUMA node (`numactl --cpunodebind=0 --membind=0`);
  unpinned runs vary by 10-20%.
- Compare the same place, alternating configurations, at least two rounds
  each, on an otherwise idle machine. Run the same configuration twice first
  to know the noise.
- Prefer GPU profile totals (`BBHOST_GPU_PROFILE=1`) and per-phase timings to
  frame counts: the game paces itself.
- Put the numbers, the GPU and the method in the pull request.
