# Native+ HDR

Native+ HDR keeps the light of the game's scene all the way to the screen and
tone maps it to the display's peak, with an in-game page laid out like a
RenoDX mod. It is the Lantern Engine Native+ HDR mod (LRF17's fork of Lantern
Engine) brought to bbhost: the same tone mappers, the same settings under the
same names, the same shaders. Two tone mappers:

- **Vanilla+** (default), by **souperman9**, from his RenoDX Bloodborne mod:
  the game's own image, with brighter highlights up to the display's peak.
- **PsychoV**: RenoDX's PsychoV-30 with the game's bloom kept: deeper blacks,
  softer highlights with the most detail near the peak. Its Vanilla+ Blend
  (Vanilla+ Highlights, Vanilla+ Shadows, Hue Correction) takes it towards
  Vanilla+'s brightness, blacks and hues.

Native+ HDR is written by LRF17, largely with an AI coding assistant (Claude).
It reuses RenoDX's MIT-licensed code (PsychoV-30, its grading, hue correction,
roll-off and gamut bridge: `src/host/shaders/nativeplus/LICENSE-RenoDX.txt`)
and souperman9's Vanilla+; it is not a RenoDX mod and is not affiliated with
or endorsed by RenoDX or its authors.

## Use

1. HDR on in Windows for the display (Settings > Display > Use HDR); the
   Windows **HDR Calibration** app, run once, gives the display's real peak.
2. **HDR output** on, in the setup window's **HDR** page before pressing Play
   (its status line says whether Windows HDR is on for the window's display),
   or in F9's **HDR** page, then restart the game. F9's status line says
   **Native+: active** once a frame of the game is shown in HDR. Without an HDR
   display (Windows HDR off) the game runs in SDR as before.
3. The game's own **Brightness** option at **5**: it still changes the whole
   image, shadows first.

Every setting on the page but HDR output and Signal applies at once; they are
saved in `nativeplus.ini`, beside the options file (`bbhost-options.toml`),
when the menu closes (the setup window: at Save or Play). The setup window's
page is the same but for Compare, which looks at the running game. Its keys are Lantern Native+'s (`lantern.ini`), so a
Lantern player's HDR lines, presets included, can be pasted into it.

| Setting | Values (default) | What it does |
|---|---|---|
| HDR output | Off, On (Off) | `hdr`. Native+ HDR at the next start. |
| Signal | HDR10, scRGB (HDR10) | `hdr_output` 1 or 2: the swapchain's encoding, at the next start. |
| Preset | Off, #1 to #3 (#1) | Off is the game's own SDR look, shown in HDR, without HDR highlights. Each numbered preset keeps its own settings (`hdr_preset`, `hdr_preset1..3`). |
| Settings Mode | Simple, Intermediate, Advanced (Simple) | How many settings the page shows, as in RenoDX's mods; a hidden setting keeps its value. |
| Tone Mapper | Vanilla+, PsychoV (Vanilla+) | `hdr_tonemapper` 5 or 4. |
| Peak Brightness | 200 to 4000 nits (the display's) | `hdr_peak` / `hdr_peak_auto`: the display's peak as Windows reports it, until the slider sets one; Reset goes back to the display's. Nothing is brighter; above the display's real peak nothing more shows. |
| Game Brightness | 80 to 500 nits (203) | `hdr_paper_white`: where the game's white lands, the whole picture's brightness. |
| HUD Brightness | 20 to 500 nits (203) | `hdr_ui_nits`: the game's HUD and menus' white, whatever Game Brightness. It dims the HUD's own light evenly; the scene behind see-through panels keeps its brightness. |
| Highlight Boost *(Vanilla+)* | 1.00 to 3.00 (1.00) | `hdr_highlight_boost`: how fast the lights climb towards the peak. 1.00 is the scene's own light; darks and mid tones do not change. |
| Exposure, Highlights, Shadows *(Intermediate)*; Contrast, Saturation | 1.00, 50, 50, 50, 50 | Vanilla+: RenoDX's user grading. PsychoV: PsychoV-30's own parameters. Neutral at these values. |
| Vanilla+ Highlights *(PsychoV, Vanilla+ Blend, Intermediate)* | 0 to 100 % (0) | PsychoV's highlights from its own curve (0) to Vanilla+'s brightness (100). |
| Vanilla+ Shadows *(PsychoV, Vanilla+ Blend, Intermediate)* | 0 to 100 % (0) | PsychoV's shadows from its own curve (0) to the game's (100: Vanilla+'s blacks). `hdr_vplus_shadows`. |
| Keep Deeper Blacks *(PsychoV, Vanilla+ Blend, Intermediate)* | Off, On (Off) | With Vanilla+ Shadows above 0, it only darkens. `hdr_vplus_shadows_deeper`. |
| Hue Correction *(PsychoV, Vanilla+ Blend, Intermediate)* | 0 to 100 % (0) | How far the colors take Vanilla+'s hues (RenoDX's hue correction). |
| Color Grade Strength *(Advanced)* | 0 to 100 % (100) | The game's own color table: 100 is the game's look, 0 the image before it. |
| Black Floor *(Advanced)* | 0 to 2 nits (0) | Takes the game's darkest greys down to true black (OLED). |
| Bloom | 0 to 100 (50) | 50 is the game's, 0 removes it. |
| Reset all | button | The selected preset's settings back to their defaults (each slider has its own Reset too). |
| Compare *(Advanced)* | HDR, SDR | The game's own SDR picture; **F8** with the menus closed. Not saved. |

With Native+ on, the PC Settings page's Bloom and Saturation are left as the game
sets them (the HDR page's are used), as Lantern Native+ leaves the game's PC
colour settings.

## How it works

- **16-bit chain.** The game draws its final image in 8 bits, clipped at
  white. Native+ keeps the game's own final composite (one of 1380 variants of
  its program, `src/host/nativeplus_variants.h`) and draws, right after each
  of its draws, a second one with the same inputs that adds the tone mapped
  scene's HDR part to it (`shaders/nativeplus/np_composite.frag`). That
  target and every one after it - its copies, the glow's addition, the color
  table, the target the picture is copied into for the HUD (with live
  resolution changes, the largest display's size) and the display buffers -
  are made RGBA16F (`RtImage::guest` keeps the game's 8-bit format: what
  their memory and T#s mean). A target joins at the draw or copy after the one
  that shows it is part of the chain; copies between a chain target and an
  8-bit image are blitted.
- **The game's own interface.** The HDR draw and Native+'s versions of the
  color table (`np_color_grading.frag`), the display copy
  (`np_display_copy.frag`) and the glow's source copy (`np_glow_source.frag`)
  are compiled once, offline, and given the lifted game shader's descriptor
  bindings, input locations and constant-buffer slot when its pipeline is
  built (`host/nativeplus.cpp`), so they draw with the game's pipeline layout
  and the descriptors its draw bound: nothing is added to the game's own
  pipelines. The live settings come from a buffer of the host's, read through
  its device address. The composite variants' images and inputs were checked
  against bbhost's lifts of all 1380 programs (`gcn2hlsl`). The lift exports
  colors in the order the game computes them, so Lantern's channel swaps
  (shadPS4's recompiler applies the target's component swap in the shader)
  are not needed here.
- **Mid grey.** Both tone mappers start from where the game's own curve
  (constants 832..834 of the composite's constant buffer, read each frame)
  gives mid grey, and its slope there.
- **Color table.** Applied exactly as the game does up to white. Above white,
  and for colors outside BT.709 (RenoDX's gamut bridge), the color is brought
  inside the table's range, graded, then taken back out.
- **HUD.** A copy of the chain target is taken just before the game's first
  Scaleform draw of the frame. Beside the game's copy of the finished frame
  into a display buffer, one pass (`np_hud_share.frag`) compares the frame
  with it and writes the HUD's share of each pixel's light into an R8 image
  that belongs to that display buffer: 0 where nothing changed, the text's
  coverage for white text, 0 for a black see-through panel (the scene behind
  it keeps its light, highlights included). A frame with no HUD, or with no
  scene (a loading screen, the title), has 0 everywhere: the game's own
  picture at Game Brightness. The presenter shows that share of the pixel at
  HUD Brightness and the rest as it is, so a soft edge has no dark rim, and
  with HUD Brightness at Game Brightness the frame is shown exactly as the
  chain holds it.
- **A frame's HUD data is its own.** The share is written in the same place of
  the command stream as the picture, into an image of the same display buffer,
  so the two a present reads are one frame's - however far the game has
  recorded ahead of the frame shown. (To v0.2.39 the copy was kept a frame in a
  ring of four and looked up by display buffer at the present. The game has two
  display buffers, so that was the copy of the frame two later as soon as the
  game had recorded it: above 60 fps, where a frame is shown once the GPU has
  run it and the game goes on at that moment, on nearly every present. The HUD
  was then told against another frame, and the lights' HDR part went missing
  wherever the two differed - a highlight trailing or jumping off its lamp as
  the camera moved, most with an upscaler's high frame rates.)
- **Presenting.** With an HDR10 or scRGB swapchain (Windows HDR on), the
  presenter draws the F9 menu into a layer of their own, then one pass
  (`np_output.frag`, the Native+ part of Lantern's `hdr_output.frag`) shows
  the chain's frame, the HUD at HUD Brightness, the layer at Game Brightness,
  and encodes PQ (BT.2020) or scRGB. The overlay (pointer, FPS counter,
  performance overlay) is drawn over the picture in that same pass, encoded
  for it at Game Brightness (`shaders/overlay_hdr.frag`), as the SDR pass draws
  it. HDR10 metadata (`VK_EXT_hdr_metadata`) gives the peak (the maximum
  luminance and MaxCLL) and Game Brightness (MaxFALL), with each new
  swapchain, and again half a second after the Peak or Game Brightness slider
  last moved: the picture follows a slider at once, but new metadata on every
  frame of a drag made a television run its own tone mapping each time.

## With Frame generation

Frame generation (AMD's, `host/framegen.h`) runs with Native+ HDR. AMD's
swapchain is made HDR10 or scRGB as the presenter's own would be, and takes its
HDR metadata through AMD's replacement of `vkSetHdrMetadataEXT`: the handle
the presenter holds is AMD's own object, and the driver's function, called with
it, crashed the game (v0.2.39 and before, as soon as both were on). The picture
AMD takes the HUD out of the frame with is drawn by the presenting pass too -
the frame's copy from before its HUD, tone mapped and encoded as the frame -
so what is generated is the scene, and the HUD, the menus and the overlay stay
as they are. `BBHOST_FG_HDR=0` presents every HDR frame as it is, none
generated. An HDR10 surface that offers only `A2R10G10B10` (no format of
AMD's) keeps the presenter's own swapchain: no frame generation there.

## With BBsuite

BBsuite (Bloodborne NextGen Suite, a `vulkan-1.dll` beside `bbhost.exe`) runs
with Native+ HDR: its effects and its upscaler work on the scene, before the
tone mapping, and the HDR goes through. Tested with BBsuite 1.0.7.3:

- Set `GameFolder=` in `BBsuite.ini` to the game's folder: otherwise BBsuite
  waits for the game to open its first map file and stays off until then.
- bbhost at the resolution wanted (3840x2160 for 4K) and BBsuite's Internal
  resolution at "the game's own resolution". An Internal resolution above
  bbhost's shows the picture in a corner of the window with Native+ on.
- DLAA (Native) is fine. DLSS Balanced lost the GPU in Yahar'gul with or
  without Native+ (BBsuite's own).

## Switches and log

- `BBHOST_HDR=0|1`: HDR output off or on for one run, whatever the file says.
- `BBHOST_NATIVEPLUS=1` (checks): the chain and its passes whatever the
  swapchain, or without one (`BBHOST_HEADLESS`): F12 captures then hold the
  chain's RGBA16F targets.
- `BBHOST_HDR_DEBUG=1`: the HUD's share of each pixel in red.
- `BBHOST_HDR_SHARE_VIEW=1` (checks): the display buffer holds the HUD's share
  in red in place of the picture, for a capture without an HDR display.
- `BBHOST_NATIVEPLUS_INI=<file>`: another settings file.
- `Native+:` lines: whether it runs and why not, each game shader replaced or
  left as the game's (and why), each target made RGBA16F, the display's peak,
  each HDR metadata sent (one once a slider rests), and every ten seconds the
  presents counted by the HUD share they drew with: the frame's own display
  copy's, a newer frame's in the same display buffer (the game had recorded
  it since the flip; picture and share are still one frame's), or none.

## Known issues

- A picture rendered smaller than the window is magnified linearly in HDR: FSR
  1 is the SDR presenter's.
- Native+ HDR's replacements of the composite and the chain's passes are
  built for the stage's own bindings: a set per draw, bbhost's default.
  Bindless descriptors at On (PC Settings) or `BBHOST_BINDLESS=1` turns
  bindless descriptors on all the same, and then keeps those passes as the
  game's (logged). HDR turned on in
  the menu takes effect at the next start.
- The HUD over very bright areas (the sun, a lamp) is brighter than HUD
  Brightness: over highlights the HUD and the scene blend. RenoDX's mods show
  the same.
- Highlight Boost is Vanilla+'s; PsychoV has its own Highlights and Vanilla+
  Highlights.
- Frame generation's HUD-less picture is still looked up by display buffer
  when a frame is presented (`host/framegen.h`), as the HUD's copy was.

## Credits

- **Native+ HDR** by LRF17.
- **Vanilla+** by **souperman9** (RenoDX Bloodborne mod).
- The HUD's share of a pixel's light (the compare, and a frame's HDR data
  kept with its own picture), Highlight Boost and the metadata's rest follow
  **BBsuite**'s HDR (Bloodborne NextGen Suite), from its authors' notes.
- **RenoDX** by Carlos Lopez (ShortFuse) and contributors, MIT: PsychoV-30,
  the user color grading, the hue correction, `CInfinityRollOff`, the gamut
  and LUT bridge, ported to GLSL
  ([clshortfuse/renodx](https://github.com/clshortfuse/renodx)).
