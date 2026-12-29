# Modding

bbhost never modifies the game files. Every change is layered on top at run
time, from a few places:

| What | Where | Needs code? |
|---|---|---|
| Replacement files (menus, text, textures, layouts) | the mods folder | no |
| Param values (weapons, enemies, item lots, shops) | `<mods>/params/*.toml` | no |
| Byte patches to the game's code | `patches/*.toml` | no |
| Shaders, as HLSL source | `<data>/bbhost/shaders/*.hlsl` | no (HLSL) |
| Anything else | a plugin ([plugins.md](plugins.md)) | yes |

## The mods folder

`paths.mods` in `bbhost.toml` (default `<data>/mods`) is checked before the
game dump for every file the game opens. A file at
`<mods>/dvdroot_ps4/<path>` replaces the game's `dvdroot_ps4/<path>`. The log
lists the files served from it (`FS overlay: ...`).

### Mod packages

Each folder in the mods folder named for a mod is a package, switched on or
off as a whole in the launcher's Mods tab:

```
<mods>/Better Snow/dvdroot_ps4/...   the game's files it replaces, as in the game folder
<mods>/Better Snow/mod.toml          optional: name, version, author, description, enabled = false
```

A mod made for JSGME (Generic Mod Enabler) works as it comes: its game
folders (`map`, `chr`, `parts`, `menu`, ...) straight inside the mod's folder,
without `dvdroot_ps4` around them. The game dump is never changed, so there is
no install or uninstall step and nothing to back up.

Mods load in the order the Mods tab lists them; its arrows move one up or
down. Where two mods replace the same file, the one loaded later (lower in
the list) wins. The order is saved in `bbhost.toml`:

```toml
[mods]
"Better Snow" = true          # the switch; a folder name that is not a bare key is quoted
[mod_order]
"Better Snow" = 1             # 1 loads first
"00 FPS MOD LITE" = 2
```

A mod with no place in `[mod_order]` loads after those that have one, by
mod.toml's `priority` (lower first), then by name. Files put straight in the
mods folder (`<mods>/dvdroot_ps4/...`) win over every mod. The Mods tab's
"Make the example mod" (and opening a mods folder that is not there yet)
writes `<mods>/Example-Mod`, an empty mod switched off, with a README on the
layout.

Files are matched by their path as the game requests it, so a replacement
keeps the original's name and container format (`.dcx` stays compressed).

## Texture packs

A single texture can be replaced by a plain DDS file, without repacking the
game's archives. Put it in a `textures` folder in the mods folder, or in a
mod's folder, named after the texture it replaces:

```
<mods>/textures/<pack>/<texture>.dds          wins over every mod
<mods>/My Pack/textures/<pack>/<texture>.dds  a mod, switched on and ordered in the Mods tab
<mods>/My Pack/textures/<texture>.dds         that texture in every pack that has one of that name
```

Names are not case-sensitive. To find a texture's name and pack, let the game
write out the textures it loads: start it once with the setting
`BBHOST_TEX_DUMP=<folder>` (an environment variable). Every texture the game
loads from its packs is written to `<folder>/<pack>/<texture>.dds` as the game
has it, so the folder you get is already laid out as a `textures` folder: edit
a file, put it in your pack's `textures` folder at the same path, and it
replaces that texture. F12's texture list shows the same names.

What a replacement may be:

- **Formats:** BC1 (DXT1), BC2 (DXT3), BC3 (DXT5), BC4, BC5, BC6H, BC7, and
  uncompressed 8-bit RGBA or BGRA with an alpha channel. Files saved with the
  DX10 header (as most tools write BC7) and the older DXT and ATI headers are
  both read. Other formats (RGB without alpha, 16-bit or float formats) and
  volume textures are left out, named in the log.
- **Size:** any size up to 16384 on a side, larger or smaller than the game's,
  with any number of mipmap levels it has room for. Give it its whole mipmap
  chain: a texture without its smaller levels shimmers in the distance.
- **Kind:** a 2D texture for a 2D texture, a cube for a cube, an array for an
  array.
- **Colour:** whether the texture is sRGB or linear follows the game's
  texture, whatever the file says (each time the game uses it, if it uses it
  both ways), and so do the channels: a normal map keeps its X and Y where the
  game's had them (red and green for the game's BC5 normal maps), whether you
  save it as BC5 or BC7. The game's own channel order is kept too: if the
  dump of an uncompressed texture shows red and blue exchanged, that is how
  the game reads it, and a replacement keeps that order - edit the dumped
  file rather than start from a picture made elsewhere.

Textures the game draws into, copies over or updates (render targets, the
screen's own textures) are never replaced; the log names any file that was
not used and why. Files are checked when the game starts (a broken or
cut-off file is left out and named in the log, `texture mods:`, which also
names the first textures replaced). A file that cannot be read when its
texture is made (held by an editor or a virus scanner, on a drive gone for a
moment) leaves the game's texture in its place and is read again half a
minute later. While the game runs, the `textures` folders are looked at
every few seconds (less often for very large packs): a file you change, add
or remove shows in the game a moment later, so you can edit a texture and
look at it without restarting.

Bigger textures take more video memory. The log's video memory lines say how
much the replacements in use take over the textures they replace; on a 6 or
8 GB graphics card, a pack of 4K textures for the whole game can run out of
room, which shows as stutter while textures are moved out and back. Texture
Quality applies to a replacement the same way as to the game's own texture:
it leaves out the same number of the largest mipmap levels, so a 4096 file
with one level left out is made at 2048 (and a file without its smaller
levels is never reduced).

## Params

The game's numbers live in 62 param tables: weapons, armour, enemies, attacks,
magic, item lots, shops, special effects, the lock-on camera and more. bbhost
reads the field definitions the game ships (`dvdroot_ps4/paramdef`), so fields
are named the way FromSoftware named them.

Put one TOML file per table in `<mods>/params/<TableName>.toml`:

```toml
# <mods>/params/EquipParamWeapon.toml - the Saw Cleaver is row 1000000
row.1000000.correctStrength = 250
row.1000000.weight = 0.5

# <mods>/params/LockCamParam.toml - every row
row.all.camDistTarget = 5.5
row.all.chrLockRangeMaxRadius = 30

# An array element is row.<id>.<name>[<i>]. Where no name fits, use a raw
# type and byte offset: f32 i32 u32 i16 u16 i8 u8.
row.1000000.f32_0x10 = 1.5
```

Table names are the ones the log prints (`params: slot N <TableName>: <TYPE>,
R rows`). To see a row before changing it:

```sh
BBHOST_PARAM_DUMP="EquipParamWeapon:1000000,LockCamParam:0" ./bbhost
```

This prints every field with its value, type and the game's own description.
Overrides apply whenever a table loads, including when the game reloads one.
A table whose rows do not match its definition is refused with a log line
instead of being written wrongly.

`tools/bbparam.py` reads and searches the param tables of a dump from the
command line (set `BBHOST_APP0` to the game folder).

## Lighting and post-processing

Per-area lighting, fog, tone mapping and post effects are data in
`param/drawparam/*.gparam.dcx`. `tools/gparam.py --list <file>` shows a
file's parameters; `tools/gparam.py --set "Name=value" <dump> <mods>` writes
edited copies of every file into the mods folder.

## Shaders

bbhost turns each of the game's shaders into HLSL on your machine and
compiles it with DXC ([rendering.md](rendering.md#hlsl)). You can edit
that HLSL and have the game use your version.

1. Write out the HLSL. Start the game once with `BBHOST_HLSL_DUMP=1`. Each
   shader the game uses is saved to `<data>/bbhost/hlsl-dump/`, named after
   the shader and its stage. For example,
   `GXGuiShader_Tex.ppo@6d921b0b.ps.hlsl` is the pixel shader of
   `GXGuiShader_Tex.ppo`: its name in the game's shader bundles, then GX's
   name for it.
   - The game's own built-in shaders (the menus' Scaleform, YEBIS) have only
     GX's name, as in `38d65b32.ps.hlsl`.
   - The stages are `ps`, `vs`, `hs`, `ds`, `gs` and `cs`.
   - Beside each file is the lift it came from (`.lift.spv`), and the folder
     has `bbhost.hlsli`, the helpers a plugin's shader includes (below).
   - The first line names the shader again; the second gives this build's lift
     hash.

   So `ls <data>/bbhost/hlsl-dump/GXFlver_Sword*` finds the weapon shaders. A
   file is written the first time the game compiles or loads that shader, so
   play through the places you want first.

   One shader can be compiled more than one way: a variant with a clip plane,
   another input layout or another depth test. The first variant met gets the
   plain name. Each other one gets its lift hash after a `~`, as in
   `GXGuiShader_Tex.ppo@6d921b0b.ps~7de085b59d21219a.hlsl`.
2. Copy the files you want to change into `<data>/bbhost/shaders/`. Keep
   each file's name, and edit the copy.
3. Start the game. The log lists the edited files it found (`render: HLSL
   overrides: N - <shader> (your folder), ...`). The first time a shader is
   used, its edited file is compiled, and the log says whether it was taken
   (`render: HLSL override <file> compiled and taken for <shader>`). The exit
   report has a line for each edited shader the run had: taken, refused and
   why, or not met - or, for a file removed while the game ran, the flip it
   went at and how many stages it was built into while it was there.

For each shader, the game looks for an edited file in this order:

1. `<name>.<stage>~<hash>.hlsl`: that one variant;
2. `<name>.<stage>.hlsl`: every variant of the shader in that stage whose
   inputs and outputs match the file. A variant that doesn't match keeps
   its own shader, and the log says so;
3. `<hash>.<stage>.hlsl`: a file named only by this build's lift hash. This
   is the fallback, for a shader whose name is not known.

An edited shader is refused, and the game uses its own version of that
shader, when:

- DXC cannot compile it (the log shows DXC's error);
- it declares other inputs, outputs, resources or bindings than the
  original;
- its SPIR-V does not validate.

Nothing else is checked. An edited shader may compute anything with what it
reads.

Things to know:

- **Names survive updates; hashes don't.** A file named after the shader
  (`<name>.<stage>.hlsl`) keeps matching after a bbhost update and on another
  machine: both parts come from the game's own files. A lift hash
  identifies the shader as translated for your GPU and this bbhost version:
  the device's features (half-precision rounding, run-time sample offsets)
  and the translator are part of it. So `~<hash>` variant files and
  `<hash>` fallback files stop matching after an update; write out a fresh
  set then. A file that no shader matches does nothing.
- **A dump is printed for the GPU that wrote it.** The device's features
  change the HLSL, not only the hash: half-precision values are `float16_t2`
  on a Steam Deck and are packed with `PackHalf2x16` on NVIDIA cards and
  lavapipe. So a file edited from one GPU's dump can be refused on another
  (DXC: `unknown type name 'float16_t2'`). A mod meant for every player should
  patch, from a plugin, the text `shader_source` gives on the player's own
  machine ([plugins.md](plugins.md), "Shaders") rather than ship whole files;
  one that ships files needs one for each GPU family it has tested.
- **An update can change the shader's interface.** If the update changes the
  inputs or outputs the game's own version declares, your file is refused,
  the log says why, and the game uses its own until you edit it again.
- **When changes take effect.** Edits are read at the start. With
  `BBHOST_SHADER_WATCH=1` the folder is read again every half second while
  the game runs (`=<milliseconds>` for another period): a new, edited or
  removed file applies at its shader's next draw, once it has compiled for
  the variants of the shader met so far, and only that shader's pipelines are
  built again (removing a file brings back what was built before it).
- **Plugins can replace shaders too** ([plugins.md](plugins.md), "Shaders"),
  by the same names. Your own file of a name comes first: the plugin's is not
  used, and the log says so. In your own files, the helpers of `bbhost.hlsli`
  that read a plugin's numbers read 0.
- **Turning them all off.** `video.shader_overrides = false` in
  `bbhost.toml`, or `BBHOST_SHADER_OVERRIDES=0`, leaves every shader the
  game's own: your edited files and every plugin's. The log's start says how
  many that leaves unused.
- **The off switch turns this off too.** Edited shaders apply only while the
  HLSL path is on. With Shaders set to Lifted (HLSL Shaders off in the game's
  PC Graphics), or `BBHOST_HLSL=0`, they are ignored.
- **Don't share the files.** They are generated from the game's own shaders,
  so they stay on your machine and are never published.

## Draw and frame hooks

The frame's part of these hooks came with plugin API 27, and the draw's with
API 31 (the current version); see
[plugins.md](plugins.md#rendering-effects-v27) and
[plugins.md](plugins.md#the-games-draws-v31):

- `frame_info` describes each 3D frame: its render and output sizes, the
  upscaler, its quality and its jitter, and this frame's and the last frame's
  camera as matrices.
- `on_render` records compute work of a plugin's own into the frame at two
  points: before the upscale, with the lit scene, its depth, the motion and
  the glow; and on the final picture after the upscale, before the
  post-processing and the HUD.
- `aa_claim` says whether a plugin leaves the anti-aliasing to bbhost or takes
  it over, and the menus name the plugin that does.
- `on_draw` hands a plugin each of the game's draws as the game records it,
  before bbhost takes it, on the thread that records it: the render queue's
  pass it comes from, its shaders (named as the shader dump and the HLSL
  overrides name them), the textures it binds (by their names in the game's
  files), its targets, and its blend, depth-stencil and rasterizer states as
  the engine's descriptions. The plugin can let it go as it is, drop it, draw
  it as lines, give it other state, another source for one of its shaders in
  that draw alone (a shader variant: `<shader>#<n>`), or another texture in
  one of its slots.

The rest is still planned and not in the plugin API: the hooks per pass and
per post-processing parameter below, the frame's end at the present, and on
the draw's side dispatches, draws of a plugin's own next to the game's, and
changes to a draw's geometry. GX's draw methods and command lists, now
source ([decomp.md](decomp.md#gx-srcdecompgx)), make them possible. GX is
the engine's Direct3D 11 layer - the game names the interfaces it is built
on, `ID3D11DeviceContext`, `ID3D11CommandList` and the state objects - so
the hooks speak its terms.

- **Per pass.** Called as a recording thread finishes a command list and as
  the frame executes the lists, in order. Each list carries the targets it
  began and ended with, so in order they are the frame's passes: what wrote
  which target, and what read it later. A plugin can name the passes,
  capture a pass's targets, run a pass of its own between two of the game's
  (an effect after the scene and before the menus), or leave one out.
- **Per frame, at the present.** Called where a frame ends, in the swap
  chain's present: how many frames the game may run ahead of the display
  (two display buffers, so at most two flips in flight) and what it waits for
  before it hands a frame over are decided there. A plugin can run a pass of
  its own over the final image with the post-processing and the HUD on it,
  capture it, or pace frames another way. (`on_render`'s second point is
  earlier: the picture before the post-processing.)
- **Per post-processing parameter.** Called as the game hands each frame's
  post-processing parameters to YEBIS, the post-process library, before the
  chain runs: PPFX's 69 setters ([decomp.md](decomp.md#yebis-srcdecompyebis)),
  for the scene's projections and luminance scale, auto exposure, tone
  mapping, chromatic aberration, the colour matrix (colour grading), the
  glare (bloom), light shafts, depth of field and auto focus, motion blur,
  the feedback (afterimage) and post-process antialiasing. The callback sees
  each value as the game set it for that frame and can change it before
  YEBIS takes it: turn an effect off, scale the bloom, move the focus,
  change the grading.

These hooks would cost nothing while no plugin registers one. A registered
one would run for every draw on the engine's render threads, so it must be
fast, thread-safe and never wait. YEBIS's post-processing passes are covered
as the D3D11 calls its own context takes (the targets each pass binds, its
draws, its flushes) and where they reach Gnm, the whole chain as the two
calls the engine runs it with (`ppfxBindFramebuffer`, `ppfxApplyEffects`),
and its parameters as the setters the game hands them through; the Scaleform
menus are not, until that code is source too.

## Text

Message banks (`msg/<lang>/*.msgbnd.dcx`, FMG files) are read through the mods
folder as well. `src/engine/menu_assets.cpp` shows how bbhost adds its own
entries to the game's banks at start, in every language.

## Patch manifests

A byte patch is a TOML file. bbhost reads every `*.toml` in these folders, a
later file replacing an earlier one with the same name:

1. `<exe dir>/patches` (the release package)
2. `<exe dir>/../patches` (a build tree: `build/bbhost` reads the repository's `patches/`)
3. `patches` in the per-user folder (`%APPDATA%\bbhost\patches`,
   `~/.local/share/bbhost/patches`): your own, which no release carries and
   every copy of bbhost reads
4. `<mods>/patches` (a mod's own)

```toml
[patch]
name = "skip-intro"
title = "Skip Intro + warning message"  # optional: the name the menus show (else `name`, dashes as spaces)
eboot = "941f887a562aae054fac35af8cc8f27cf075f3d4cc2e029fb5ae2a663aaa5ae7"
description = "the three company logos at startup are skipped"
option = "startup.skip_intro"      # optional: a setting that switches it
enabled = true                      # optional, default true; false: off until turned on
gameplay = false                    # optional: true for a patch that changes the game (online rules)
order = 10                          # optional: its place in the list it came from (later wins)
# group = "hunter-size"             # optional: variants of one patch, one on at a time
# live = false                      # optional: takes effect only as the game starts

[site.logo-fromsoft]
address = "0x04d99138"              # Binary Ninja address (image at 0x400000)
expect = "4c 00 6f 00"              # the bytes that must be there
bytes = "00 00 00 00"               # the bytes written, same length
kind = "code"                       # optional: "code" (default) or "data"
yields = ["other-patch"]            # optional: left alone while one of these is on
```

- `eboot` is the SHA-256 of the decrypted eboot the addresses belong to. A
  file for another build is skipped.
- Every site's `expect` is checked before anything is written; one mismatch
  refuses the whole file. A site that already holds `bytes` counts as done.
- Manifests apply in `order`, then by name, and a site is checked against the
  eboot's own bytes under anything an earlier manifest wrote: where two write
  the same bytes, the later one's stand, as shadPS4 applies a patch list. The
  ports carry their place in the shadPS4 patch list (`Bloodborne.xml`, ten
  apart), and the menus list them in that order; bbhost's own come after it.
- Where a manifest changed a value bbhost's own frame-rate conversion also
  writes (a constant, a redirected load's), the conversion leaves it as the
  manifest wrote it and converts the rest.
- `gameplay = true` marks a patch that changes the game rather than how it
  looks or loads (how far the player runs, the rally window, a debug move).
  While one is on, the session's online rules (`X-BBHost-Ruleset`, as for
  gameplay plugins) carry `patch.<name>`, so the server keeps that player's
  bloodstains, messages and statistics apart from vanilla players'. A mod's
  patch that changes the game must say so; the log names the rules at start
  (`plugin: this session's online rules`).
- `kind = "code"` restores the page to read-only and executable afterwards;
  `"data"` leaves it writable.
- `BBHOST_PATCHES=0` skips all manifests. The log has one line per file:
  written, skipped or refused.

The setup window's Patches tab lists every manifest with a switch, and so
does the Patches page of the menu in the game (F9). A patch that follows an
`option` is switched by that setting; any other is turned off with
`<name> = false` under `[patches]` in `bbhost.toml`, and one whose `[patch]`
says `enabled = false` is off until `<name> = true` there - both write it.
Turning on one patch of a `group` turns the others off; a `bbhost.toml` with
two of a group on applies the later one in `order`. Defaults puts every
switch back to its file's `enabled`.

In the game the switch also takes effect at once: the patch's bytes are
written, or the eboot's own put back, while the game runs - new code first
and the jumps to it last, code added where the eboot had zeros left in when it
goes, a site within one aligned 8-byte word written in one store. Each site is
checked first; where bbhost or another patch has changed the bytes since the
start, or bbhost's frame-rate conversion left a value to the patch, the switch
is saved and applies at the next start, and the page says so. `live = false`
marks a patch that only takes effect as the game starts (render targets sized
as they are made, code bbhost itself rewrites while it runs): the page saves
its switch for the next start and leaves the code alone.

Two patches may write the same bytes differently (the resolution patches'
fixed sizes and the HD Motion Blur ones, say). A site that names the other
patch in `yields` steps aside while that one is on: it is neither checked nor
written, and the log line says how many sites were left to which patch.

Shipped patches, in their order. Left out are the list's patches bbhost
does itself - its resolutions and FPS++ (the Resolution and Frame rate
settings), the light grids, Restore Change Appearance (PC Enhancements), the
Model LODs and Disable AA, SSAO, DoF, Bloom, Motion Blur and Chromatic
Aberration (PC Graphics), the HD Motion Blur sizes (HD motion blur and its
resolution, PC Graphics), Increased camera distance (Camera distance),
Increased Graphics Heap Sizes (bbhost grows that heap for the render size),
Faster loading screens (bbhost runs loading screens unpaced), Skip Intro
(Skip company logos, built into bbhost) and Unlock Game Region (System >
Language lists all 21 text languages on every disc, built into bbhost
without changing the region, so online play keeps working), the Intel
Black Tonemap Fix (it kept a light that points straight up or down from going
out on Intel processors; bbhost makes such a light's direction right on every
processor, `src/engine/light_angles.h`), The Old Hunters (built in and always on: the game is the edition that
includes it) and Modern Movement's hold D-pad Down for the first quick item
(built in, on; the NR ports' Controls carry their own copy, which it steps
aside for)
- and the ones a release does not
carry: the debug patches (camera, dash, menu, Enemy Control), the rally and
weapon-size changes, and the emulator workarounds and extras (FMOD Crash Fix,
the Intel SFX workaround, Disable HTTP Requests, Disable Facegen, Enable TAA,
Bookmark and Capture outputs, the low-res motion blur buffers). A player who
wants one keeps its file in their own patches folder.

The **Performance patch** (Kyo's Performance Patch v3, Velomap and Decals On)
was built in and always on from v0.2.27 to v0.3.1. Since v0.3.2 it is not:
what it saved without changing the picture bbhost does itself, and the rest is
as the game has it. Its parts, read and measured one at a time:

| Its part | Now |
|---|---|
| One light grid for the whole picture; the sound thread's sleep cut short | bbhost's own for long (`BBHOST_LIGHT_GRID`, `src/engine/sound_wake.h`) |
| The lit scene in a smaller format | **Colour precision**, by itself on the graphics chips it helps ([rendering.md](rendering.md#colour-precision)) |
| Light shafts, and the light that spreads under skin, left out | settings, on as in the game ([rendering.md](rendering.md#light-shafts-and-skin-lighting)) |
| The water interaction left out | held off by bbhost: nothing ever shows of it ([rendering.md](rendering.md#the-water-interaction)) |
| The glow, the baked light and the lights' albedo in smaller formats, the glow's without the weight its blur goes by | the game's; bbhost draws the glow only where there is one |
| Motion blur's velocity map at 640x360 and its depths at that and at 320x180 | the game's half and quarter of the render size; **HD motion blur** for more |
| The lights' depth bounds test off, cut-out surfaces not sorted, the renderer's own quality setting raised | the game's |
| The physics solver at 2 iterations, not 4; characters away from the player's part of the map updated every 30th frame from 20 m on, not 40; feet placed and heads turned also on characters that are not updated every frame; script events marked as not for the net sent all the same | the game's |
| Characters and map parts the player comes near loaded after 5 seconds, not 0.2 | the game's. This is what had made the loading screens shorter, by 0.2 to 0.65 s on a Steam Deck: what stands around the player was loaded after them |
| Task stealing between the threads that record the scene | bbhost's own, on (`BBHOST_TASK_STEALING=0`: off): about 2% more frames in two of four places on a laptop whose processor was the limit, none in the others |
| More of those threads, shorter waits, other pool and task sizes | the game's: no difference without them in the same four places, nor in the loading screens |
| Assertions silenced, statistics and profiling marks taken out | the game's |

Its files (`performance-v3-*.toml`) in the `patches` folder of a package from
before that are passed over.

| File | Patch |
|---|---|
| `disable-misc-renders.toml` | **Disable Misc. Renders**: Disable Misc. Renders - Kyo's patch: four of the scene's extra targets are not made, nor their passes drawn (off by default; at the next start) |
| `fxaa2-gs-dlaa-gs.toml` | **Better AA**: FXAA2_GS + DLAA_GS - Kyo's patch: both anti-aliasing filters (off by default) |
| `ds1-physics.toml` | **DS1-like physics**: Corpses and objects can be flung around, as in Dark Souls. (off by default; one of object physics) |
| `lower-object-physics.toml` | **Lower object/corpse physics**: Corpses resist being moved by the player or anything else. (off by default; one of object physics) |
| `easier-run-range.toml` | **Easier run range**: The stick runs from less of its travel: about two-thirds of the way out instead of 90%. (on by default) |
| `l3-run-jump.toml` | **L3 run-jump**: While running (holding Circle), L3 jumps too: the run-jump a second press of Circle makes. Circle still jumps. (off by default) |
| `auto-refill-from-storage.toml` | **Auto-Refill From Storage on Any Area Refresh/Reload**: Eligible consumables refill from your storage whenever an area is refreshed or reloaded, taking from storage as the game does, without dying or going back to the Hunter's Dream. The game's own auto-refill; no free items. (off by default) |
| `smaller-hunter.toml` | **Smaller Hunter**: A smaller hunter (smol). (off by default; one of hunter size) |
| `smallest-hunter.toml` | **Smallest Hunter**: The smallest hunter (teeny). (off by default; one of hunter size) |
| `zero-gravity.toml` | **Zero-Gravity Physics**: Havok's gravity at zero: objects and corpses float. (off by default; one of gravity) |
| `anti-gravity.toml` | **Anti-Gravity Physics**: Havok's gravity reversed: objects and corpses fall upward. (off by default; one of gravity) |
| `quick-reentry.toml` | **Quick re-entry**: A load after a death or lamp travel ends when the area is ready, not after a 12-second minimum (follows `[loading] quick_reentry`, on by default) |
| `ingame-post-processors.toml` | **All post-processors in play**: All three resource post-processors run in play, not two (follows `[streaming] all_post_processors`, off by default) |
| `deflate-level.toml` | **Deflate level 1**: The game's run-time deflate compresses at level 1, not 9 (a main-thread hitch every ~50 s) (off by default) |
| `glow-blur.toml` | **Glow: force on + Blur**: Glow: force on + Blur 12.5/12.5/30 (all time slots) (Kyo) (off by default) |

Patches whose bytes depend on settings, and anything that needs a hook rather
than fixed bytes, are written in code or as plugins.

## Event scripts and talk scripts

The maps' event scripts (`event/*.emevd.dcx`) and the NPC talk scripts
(`script/talk/*.talkesdbnd.dcx`) can be rewritten at start from the player's
own dump and served through the overlay, so nothing is redistributed. Two of
bbhost's PC enhancements work this way and serve as examples:

- `src/engine/maiden_events.cpp` rewrites the invasion events so the late
  areas take two invaders (the five-player sessions).
- `src/engine/rebirth.cpp` adds "Rebirth in the Nightmare" to the Altar of
  Despair's talk script and drives the level-up screen from it.

A changed script goes into the mods folder like any other file:
`dvdroot_ps4/event/m24_01_00_00.emevd.dcx`, or
`dvdroot_ps4/script/talk/m21_00_00_00.talkesdbnd.dcx`, in the game's own
format. [DarkScript 3](https://github.com/aintunez/DarkScript3) edits
Bloodborne's event scripts, and
[Soulstruct](https://github.com/grimrukh/soulstruct) turns event and talk
scripts into Python and back.

A script is not held to what the game's instructions can do. A plugin can add
instructions and conditions to the event scripts and functions and commands to
the talk scripts, and the script uses them by their numbers: `3000[0]`, with
the arguments the plugin reads
([plugins](plugins.md#lines-of-the-scripts-v32)). DarkScript 3 takes the
instructions it knows from a file, `bb-common.emedf.json`, so each new one
needs an entry there. Without the plugin such a line does nothing, and the log
names it. A script that uses them and its plugin belong together: ship both in
one mod.

## Tools

The `tools/` folder has small, independent scripts for the game's formats:
`bbparam.py` (params), `gparam.py` (draw params), `msb.py` (map layouts),
`luabnd.py` (AI script bundles), `shaderbnd.py` (shader bundles) and
`gfx_dump.py` (Scaleform menus). Each documents its options at the top of
the file. Scripts that read the game need `BBHOST_APP0` set to the folder
that contains `dvdroot_ps4`.
