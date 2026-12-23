#!/usr/bin/env python3
"""The area check: one build visits the same places in the game, stands still
in each and measures the same things there; two builds' visits are compared.

    tools/area_check.py run --bbhost BUILD/bbhost --config TEST.toml --seed SAVE --out DIR
    tools/area_check.py ab --a BUILD_A/bbhost --b BUILD_B/bbhost --config TEST.toml --seed SAVE --out DIR
    tools/area_check.py compare --a RUN [RUN...] --b RUN [RUN...] --out DIR
    tools/area_check.py report RUN          the report again from a run's logs
    tools/area_check.py areas --app0 DIR    the places, checked against the game's data

A run plays a copy of SAVE (the saves of a data folder: a character in the
world, whose Continue loads it) headless, pinned to one NUMA node, with the
map-validation probe (tools/mapval_plugin.c, BBHOST_TEST_WARP=1) as its only
driver. For each place in turn the probe travels to a lamp the way the
Hunter's Dream headstones do, moves the player to the place's view, switches
off the ordinary enemies within 40 m, puts the camera behind the player and
then holds still:

  settle      --settle seconds (15): streaming and the first compiles - and at
              least --settle-flips frames (60) after the loading screen went:
              on a slow renderer (lavapipe) its fade-out outlasts the seconds
  window      --measure seconds (20): what the place costs
  frames      the displayed frame twice, 2 s apart, for a visual A/B

The places (`areas`) are visited in the order given. An arena's view stands
just outside the boss's fog wall, facing in, as plugins/boss_rush starts its
rounds; two arenas are behind doors, which the travel there opens with the
boss rush's flags (they stay open for the rest of the run). Two places are
views with a standpoint of their own, two of the heaviest scenes the game
draws: Mergo's Loft from the rocks above Mensis's north path, and the
staircase up to the Nightmare Grand Cathedral. The Old Hunters' places need
its patch on (bbhost's default; the run's config says so when they are
listed).

That is the perf pass. The capture pass visits the same places and, after the
settle, lets BBHOST_CAPTURE_DRAW=*ps take the first draw of up to --captures
pixel shaders (6) not captured before; tools/lift_verify.py then replays each
with its lift and with its translation and compares the outputs byte for byte.
Captures stall the GPU, which is why they get a session of their own.

Per place the report gives, for the window: fps and the exact frame-time
percentiles (BBHOST_FRAME_DETAIL=1: every flip interval), the GPU busy meter
(ms of GPU work a second; not BBHOST_GPU_PROFILE, which records in place), the
main loop's work, the draws by how their pixel shader ran (lifted, translated,
the page-table fallback's translation, none) and the draw failures by reason;
for the arrival (the travel and the settle): the loads, pipeline compiles over
30 ms, flip stalls over 40 ms, main-loop frames over 33 ms, and the pixel
shaders met for the first time there, lifted or not and why; the frames,
scored over the picture (the top-left of the dumped display buffer at the
render size) with band edges flagged; memory as the place was left; and the
lift results. report.json holds all of it, summary.txt the same to read.

A place counts only where the player was (presence): every mark in the
place's map, a view's within VIEW_REACH of its standpoint, and from the
arrival on no death, no new placing in a map, no loading screen in the window
and no move past STAY_ACROSS / STAY_UP. A place that fails says why in its
status and stays out of an A/B's numbers.

`ab` runs A and B alternately for --rounds rounds (2: the second round of
each build is the noise floor) - perf passes every round, the capture pass in
the first - and compares: a difference counts only where it is larger than the
same build's own spread, and a frame only where it differs from the other
build's more than from its own repeat (lantern flicker, fog and cloth move
5-30% of the pixels between identical runs).

--dry-run does everything but start the game: it checks the configuration,
copies the seed (and checks the copy), checks the places' lamps and views
against the game's data, builds the probe and writes the plan, the tours, the
configs and the command lines. Nothing touches the GPU.

The run's own config: the game paths from --config (or --app0/--eboot), its
data the seed's copy, offline (NP signed out; online host 127.0.0.1) with its
own P2P port, its own config folder (BBHOST_CONFIG_DIR) and settings file, the
sample plugin and visitor plugins off. Each run starts from the same save.
Exit status: 0 when every place was measured and no lift differed, 1 when
something did not, 2 for bad arguments.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import selectors
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import world_baseline  # noqa: E402  (launch_argv, file_inventory, digest)

SCHEMA = "bbhost-area-check"
EBOOT_109_SHA256 = "941f887a562aae054fac35af8cc8f27cf075f3d4cc2e029fb5ae2a663aaa5ae7"
# The ordinary enemies' team (NpcParam teamType 23) within this many metres of
# the view are switched off at arrival and again before the window.
QUIET_RADIUS = 40.0
# How far behind a boss's fog wall the view stands: the boss rush plugin's
# stand-off, which it checked in each arena (plugins/boss_rush).
FOG_STANDOFF = 1.0
# A standpoint of a place's own is checked against the layout: something it
# puts on the ground (an object, a character, a player start) within this many
# metres. A lookout over a vista can be 40 m from the nearest; a standpoint in
# the block's own frame instead of the MSB's is hundreds of metres out.
STAND_REACH = 50.0
# The way through the title: the menus' confirm button, asked of the host
# (BBHOST_TEST_REQUESTS "menutap confirm") every TITLE_TAP_EVERY_S seconds from
# TITLE_TAP_FIRST_S until the world's first frame. The host presses it only
# while one of the game's menus has the input, so a request that arrives as the
# world loads presses nothing; and it reaches the title whenever the title
# comes - a new build's first start compiles its shader caches before it.
TITLE_TAP_FIRST_S = 5.0
TITLE_TAP_EVERY_S = 2.0
# Each press is held TITLE_TAP_SEARCH_MS until the game has read one
# (BBHOST_TRACE_PAD's `pad: buttons` lines), 200 ms after. A pad the game
# finds disconnected - a headless one before bbhost plugged it in from the
# start (hle/system.cpp test_pad_plugged) - it reads only once a second, and
# a 200 ms press landed in one of those reads only when the two clocks lined
# up: 1-3 minutes on a Steam Deck's cold start. A hold longer than the second
# meets the next read; the half second released before the next press keeps
# each press its own.
TITLE_TAP_SEARCH_MS = 1500
# Where the player must stay for a place's numbers to count: within STAY_ACROSS
# metres (and STAY_UP up or down) of where it stood at the arrival, through the
# window, and within VIEW_REACH of a view's standpoint. A player held still
# moves ~0.02 m (482 visits of earlier runs); a fall, a slide or a respawn
# elsewhere moved 16-900 m.
STAY_ACROSS = 3.0
STAY_UP = 5.0
VIEW_REACH = 3.0


# --- the places ---------------------------------------------------------------

class Area:
    """A place: a lamp (ReturnPointParam row) the travel takes, and where to
    stand after it - where the travel puts the player, just outside a boss's
    fog wall facing the arena (`fog`: the wall's MSB position and rotation, as
    plugins/boss_rush keeps them), or a standpoint of its own (`stand`: an MSB
    position on the ground and the facing in degrees, for a view no wall
    gives). `flags`: event flags turned on before the travel's load reads
    them - the doors in front of two arenas, as the boss rush opens them.
    `flags_off`: event flags turned off the same way - a cutscene's "seen"
    flag, so the place shows it from any save."""

    def __init__(self, ident, name, block, return_point, fog=None, dlc=False, flags=(), stand=None, chalice=None, looks=(),
                 enemies=False, flags_off=(), water=None):
        self.id, self.name, self.block, self.return_point, self.fog, self.dlc = ident, name, block, return_point, fog, dlc
        self.flags = tuple(flags)
        self.flags_off = tuple(flags_off)
        self.stand = tuple(stand) if stand else None
        # A chalice dungeon the place enters through an altar slot (CHALICE_SLOT's fields), the lamp travel to 2902950.
        self.chalice = dict(chalice) if chalice else None
        # More views after the place's own dumps, without a travel: (name, x, y, z, facing in degrees[, how]) in the
        # MSB's frame, each warped to and dumped as <place>-<name>. `how`: {"dumps": n} dumps a timeline of n frames,
        # <place>-<name>-1..n, "gap" seconds apart (a thing that fades in and out); {"f12": True} takes an F12 there
        # after them when the run asks for one (--f12-looks); {"pitch": radians} holds the camera's pitch for the view
        # (positive looks down: the water at the player's feet).
        self.looks = tuple(tuple(l[:5]) + (dict(l[5]) if len(l) > 5 else {},) for l in looks)
        # The place's enemies are part of what it shows: none switched off (no quiet), the player hidden from them and
        # kept alive (the probe's "god hide") while there, and both undone ("god off") before the next place.
        self.enemies = bool(enemies)
        # The frames that show water and where (the water check, WATER_REGIONS): {frame name: region name}, the frame
        # names as the report keeps them - "a", "b" for the place's own dumps, a look's name for its.
        self.water = dict(water or {})

    def block_hex(self):
        a, b, c, d = (int(x) for x in self.block[1:].split("_"))
        return "%08x" % (a << 24 | b << 16 | c << 8 | d)

    def view(self):
        """(x, y, z, yaw in radians) in the MSB's frame, or None. A thing at yaw
        t faces (-sin t, -cos t): the wall faces into its arena, so the view
        stands behind it, facing as it does. A standpoint is the view as it is."""
        if self.stand:
            x, y, z, deg = self.stand
            return (x, y, z, math.radians(deg))
        if not self.fog:
            return None
        x, y, z, deg = self.fog
        t = math.radians(deg)
        return (x + math.sin(t) * FOG_STANDOFF, y + 0.05, z + math.cos(t) * FOG_STANDOFF, t)

    def as_dict(self):
        v = self.view()
        return {"id": self.id, "name": self.name, "block": self.block, "return_point": self.return_point, "dlc": self.dlc,
                "fog": list(self.fog) if self.fog else None, "stand": list(self.stand) if self.stand else None,
                "view": [round(c, 4) for c in v] if v else None, "flags": list(self.flags),
                "flags_off": list(self.flags_off),
                "chalice": dict(self.chalice) if self.chalice else None,
                "looks": [list(l[:5]) + ([l[5]] if l[5] else []) for l in self.looks],
                "enemies": self.enemies, "water": dict(self.water)}


AREAS = (
    Area("hunters-dream", "Hunter's Dream", "m21_00_00_00", 2102950),
    Area("central-yharnam", "Central Yharnam", "m24_01_00_00", 2412951),
    Area("cathedral-ward", "Cathedral Ward", "m24_00_00_00", 2402950),
    Area("old-yharnam", "Old Yharnam", "m23_00_00_00", 2302950),
    Area("forbidden-woods", "Forbidden Woods (tessellated meshes)", "m27_00_00_00", 2702950),
    # Moonside Lake's own lamp (ReturnPointParam 3202952, headstone slot 40, lit once Rom is dead): its travel stands the
    # player in the lake's shallow water - m32_00's respawn point 白痴の蜘蛛 at -509.0, -271.2, 371.0, facing 70 degrees,
    # across the lake - with the water in the lower half of every view. Looks: the water at the player's feet (the camera
    # held looking down) and the shore behind. On a save that has not killed Rom she and her children are in the lake:
    # the player hidden and kept alive (enemies). Every frame here is held to the water check (WATER_REGIONS): 11-10,
    # the owner and players saw the lake drawn as nothing - fog where the water should be - and the gate's view (the
    # balcony's doorway, now byrgenwerth-balcony) never showed the water. A travel works without the lamp lit.
    Area("moonside-lake", "Byrgenwerth: Moonside Lake's lamp, standing in the lake's water", "m32_00_00_00", 3202952,
         enemies=True,
         looks=(("feet", -508.984, -271.24, 371.03, 70.0, {"pitch": 0.9, "f12": True}),
                ("shore", -508.984, -271.24, 371.03, -110.0)),
         water={"a": "band", "b": "band", "feet": "sides", "shore": "band"}),
    # A lookout: the top of the rock slope off the north path (navmesh piece
    # h000003), facing Mergo's Loft's west front and the brain's lit window.
    # The brain's gaze (the evil eye, m26_00's 2600100/2600101) frenzies the
    # player here; the probe keeps the HP full.
    Area("nightmare-of-mensis", "Nightmare of Mensis: Mergo's Loft from the north path's rocks", "m26_00_00_00", 2602950,
         stand=(15.0, 1020.2, 95.0, -85.0)),
    Area("fishing-hamlet", "Fishing Hamlet: the coast, the Orphan of Kos", "m36_00_00_00", 3602950,
         fog=(-700.2, 1580.5, -906.2, 0.0), dlc=True),
    Area("astral-clocktower", "Astral Clocktower: Lady Maria's arena", "m35_00_00_00", 3502950,
         fog=(-452.0, 1595.51, -824.41, 90.0), dlc=True),
    # The balcony's door (m35_00's 13501200 and 13504220) open.
    Area("lumenwood-garden", "Research Hall: Lumenwood Garden, the Living Failures", "m35_00_00_00", 3502950,
         fog=(-378.54, 1592.9, -824.55, 90.0), dlc=True, flags=(13501200, 13504220)),
    Area("hunters-nightmare", "Hunter's Nightmare: Ludwig's arena", "m34_00_00_00", 3402950,
         fog=(-407.93, 1503.8, -716.45, 0.0), dlc=True),
    # The great staircase up to the Nightmare Grand Cathedral (Laurence's
    # arena), on its upper flight 24 m below the fog wall, facing up. The
    # executioner on the landing below (m34_00's event 13405103) wakes when
    # the player enters region 3402300 - from 26 m below the wall down - or
    # comes within 7 m of it.
    Area("laurence-staircase", "Hunter's Nightmare: the staircase up to the Nightmare Grand Cathedral", "m34_00_00_00", 3402950,
         stand=(-462.9, 1530.7, -313.47, -150.0), dlc=True),
    # The GPU particles' places, after the twelve so their travels stay as they were. Vicar Amelia's room from the fog
    # wall at the top of the stairs, facing in: the heaviest particle simulation measured. The Cleric Beast's arena:
    # the same particles with a steadier window.
    Area("vicar-amelia", "Grand Cathedral: Vicar Amelia's room", "m24_00_00_00", 2402950,
         fog=(51.51, 35.71, 311.57, -150.0)),
    Area("cleric-beast", "Central Yharnam bridge: the Cleric Beast's arena", "m24_01_00_00", 2412951,
         fog=(-154.14, -27.02, 35.16, -135.0)),
    # Cainhurst's roof lamp (Logarius' Seat, headstone slot 26) as on a first visit: the castle's arrival cutscene,
    # not play. It holds the player at the lamp past the place's window - no HUD, no hunter, a panning camera - and
    # when it ends the player falls through the roof, whose collisions stay off until Martyr Logarius is defeated
    # (m25's event 12500810, flag 12501800). Kept as a bench for frame pacing through a cutscene's cuts. The travel
    # turns the cutscene's flag 12500000 off before its load, so the cutscene plays from any save: one the courtyard
    # left with it on put the player on the roof without it, to fall at once.
    Area("cainhurst-roof", "Forsaken Cainhurst Castle: Logarius' Seat - the arrival cutscene, not play", "m25_00_00_00", 2502951,
         flags_off=(12500000,)),
    # Cainhurst in play: the courtyard's lamp (headstone slot 25) with flag 12500000 set before the travel's load,
    # which skips the arrival cutscene - the player stands at the lamp, HUD up, through the settle and the window, and
    # the layout's snow and fog effects are created as in play. It sets that flag, so it goes after cainhurst-roof
    # in a tour that has both.
    Area("cainhurst-courtyard", "Forsaken Cainhurst Castle: the courtyard's lamp", "m25_00_00_00", 2502950, flags=(12500000,)),
)

# Places a run names by id but "all" leaves out. A Root chalice dungeon from a player's glyph enters through an altar
# slot the probe fills before the lamp travel (CHALICE_SLOT); its layout is its map id's own pre-built map, its enemies
# come from the config and the rituals' features. aynbgu4m (the owner's, 10-19): layer 1's main room has water on the
# floor and a ghostly enemy, and some floor renders wrong. The FormData the glyph names: map 0x1D140001 (m29_20_00_01),
# config 6200 (Central Pthumerian Labyrinth, depth 2), features 36, 50, 60, 77, 11; the 64-bit id and the params block
# are not in it.
EXTRA_AREAS = (
    Area("chalice-aynbgu4m", "Central Pthumerian Labyrinth, glyph aynbgu4m: layer 1", "m29_00_00_00", 2902950,
         chalice={"slot": 6, "map_id": 0x1D140001, "id64": 2423, "config": 6200, "features": (36, 50, 60, 77, 11),
                  "params": (0x00300002, 0x1)},
         # m29_20_00_01's layer 1, from its MSB and a lavapipe look round 18 spots (10-19): the
         # square room the most enemies stand in (x 100-122, z 45-66, floor y ~31), from its middle facing north - its
         # floor's puddles (the pieces' WaterInteraction material) drawn black on lavapipe, a pale Labyrinth Watcher;
         # then the room's south side, the long hall (x ~78), whose floor has the same puddles, and the Evil Labyrinth
         # Spirit (c3120_0000 at 53.5, 38.3, -39.8 on the raised floor west of the hall, facing north), the ghostly
         # enemy that fades in and out: from 6.8 m north of it on its floor, facing it, a timeline of frames and an F12.
         stand=(110.5, 33.0, 52.0, 180.0), enemies=True,
         looks=(("room-south", 110.5, 33.0, 52.0, 0.0), ("hall", 78.0, 33.5, -42.0, 180.0),
                ("spirit", 53.5, 39.0, -33.0, 0.0, {"dumps": 5, "gap": 2.5, "f12": True}))),
    # The gate's moonside-lake until 11-10: Byrgenwerth's first lamp (3202950), then the balcony's doorway to the lake
    # (Rom's "fog wall" as the boss rush keeps it), its door (m32_00's 13200040 and its opening's 13200120) open - the
    # moon through the doorway, none of the lake's water. Kept for runs compared with earlier ones.
    Area("byrgenwerth-balcony", "Byrgenwerth: the balcony's doorway to Moonside Lake (the gate's moonside-lake before 11-10)",
         "m32_00_00_00", 3202950, fog=(-452.874, -175.03, 392.65, 70.0), flags=(13200040, 13200120)),
    # The owner's report (10-19): rendering wrong in Rom's arena while standing in the water. The arena is Moonside
    # Lake's shallow water below Byrgenwerth's balcony (m32_00_00_00's MSB: the floor at y -271.2, Rom - c5100_0000
    # "白痴の蜘蛛" - at -534.4, 361.8, the lamp the fight leaves at -510.9, 370.4); the travel is byrgenwerth-balcony's
    # (Byrgenwerth's lamp, its doors open), then the warp down into the water 8 m from that lamp, facing Rom; Rom and
    # her children stay in (enemies: the player hidden and kept alive). Views: the same way as a timeline, the cliff
    # and Byrgenwerth behind, and the water at the player's feet (the camera held looking down) as a timeline with an
    # F12 when the run asks for one.
    Area("rom-water", "Byrgenwerth: Moonside Lake, Rom's arena - in the lake's water", "m32_00_00_00", 3202950,
         flags=(13200040, 13200120), stand=(-508.0, -270.5, 378.0, 58.5), enemies=True,
         looks=(("arena", -508.0, -270.5, 378.0, 58.5, {"dumps": 5, "gap": 2.5}),
                ("cliff", -508.0, -270.5, 378.0, -105.0),
                ("feet", -508.0, -270.5, 378.0, 58.5, {"pitch": 0.9, "dumps": 5, "gap": 2.5, "f12": True})),
         water=dict([("a", "band"), ("b", "band")] + [("arena-%d" % k, "band") for k in range(1, 6)] +
                    [("feet-%d" % k, "sides") for k in range(1, 6)])),
    # The sewers under Central Yharnam (m24_01_00_00's MSB names their pieces 下水トンネル, the pillared tunnel, and
    # 下水道壁, the sewer's wooden walls; they are in that block alone): four standpoints from Central Yharnam's lamp, each
    # a warp onto a floor the MSB stands its rats on, facing along the passage. The rats' pit is the heaviest of the four
    # to draw (~1,030 draws a flip, against 810-870 and 585) and the one the frame-rate checks take; in the tunnel the
    # player drifts 4-5 m beside the giant pig's body, so a measurement there wanders.
    Area("sewer-tunnel", "Central Yharnam sewers: the pillared tunnel, facing south-west", "m24_01_00_00", 2412951,
         stand=(-96.0, -77.6, -5.3, 45.0)),
    Area("sewer-rats", "Central Yharnam sewers: the passage past the tunnel's end, facing the pit", "m24_01_00_00", 2412951,
         stand=(-131.0, -77.6, -46.0, 59.3)),
    Area("sewer-pit", "Central Yharnam sewers: the rats' pit, facing back up the passage", "m24_01_00_00", 2412951,
         stand=(-182.0, -74.5, -76.0, -120.7)),
    Area("sewer-west", "Central Yharnam sewers: the upper west passage, facing east", "m24_01_00_00", 2412951,
         stand=(-230.0, -59.8, -35.0, -64.5)),
)
AREA_BY_ID = {a.id: a for a in AREAS + EXTRA_AREAS}

# An altar slot n is event flags from 94000000 + n * 100000, read as 32-bit numbers with the first flag the top bit
# (sub_17cfd80): +0x000 the map id, +0x020 / +0x040 a 64-bit id (low, high; sub_1eb2a40), +0x080 the dungeon's config
# id (sub_231f720 looks it up), +0x0A0 nine ritual (material, feature) pairs 0x40 apart (sub_1eb3070), +0x3E0 a
# 48-byte params block as twelve words (the stage change, sub_1d28680, copies it).
CHALICE_SLOT = {"base": 94000000, "stride": 100000, "id64": 0x20, "config": 0x80, "rituals": 0xA0, "params": 0x3E0}


def chalice_lines(a):
    """The probe's steps that fill a chalice place's altar slot, then its travel (the probe's chalice step: the slot in
    use, its map id, the lamp travel to 2902950)."""
    c, k = a.chalice, CHALICE_SLOT
    base = k["base"] + c["slot"] * k["stride"]
    lines = ["bits %d 32 %08x" % (base + k["id64"], c.get("id64", 0) & 0xffffffff),
             "bits %d 32 %08x" % (base + k["id64"] + 0x20, (c.get("id64", 0) >> 32) & 0xffffffff),
             "bits %d 32 %08x" % (base + k["config"], c["config"])]
    features = list(c.get("features", ()))
    for i in range(9):
        material, feature = (0, features[i]) if i < len(features) else (0xffffffff, 0xffffffff)
        lines.append("bits %d 32 %08x" % (base + k["rituals"] + i * 0x40, material))
        lines.append("bits %d 32 %08x" % (base + k["rituals"] + i * 0x40 + 0x20, feature))
    params = list(c.get("params", ()))
    for i in range(12):
        lines.append("bits %d 32 %08x" % (base + k["params"] + i * 0x20, params[i] if i < len(params) else 0))
    lines.append("chalice %08x %d %s" % (c["map_id"], c["slot"], a.id))
    return lines


def pick_areas(spec):
    """'all', or a comma list of ids (or unambiguous prefixes), in the given order."""
    if not spec or spec == "all":
        return list(AREAS)
    out = []
    for word in (w.strip() for w in spec.split(",")):
        if not word:
            continue
        known = AREAS + EXTRA_AREAS
        hits = [a for a in known if a.id == word] or [a for a in known if a.id.startswith(word)]
        if len(hits) != 1:
            raise ValueError("area %r: %s" % (word, "ambiguous" if hits else "unknown") + " (have %s)" % ", ".join(a.id for a in known))
        if hits[0] in out:
            raise ValueError("area %s is listed twice" % hits[0].id)
        out.append(hits[0])
    return out


# --- the plan -------------------------------------------------------------------

DEFAULTS = {"settle": 15.0, "settle_flips": 60, "measure": 20.0, "dumps": 2, "dump_gap": 2.0, "quiet": QUIET_RADIUS,
            "start": 8.0, "fps": 60, "captures": 6, "capture_settle": 10.0, "capture_window": 30.0}


def tour(areas, opts, kind):
    """The probe's tour (tools/mapval_plugin.c steps) for one pass: 'perf' or 'capture'.

    Each place starts with its travel - the step a failed travel skips to the
    next of - so the log splits into places at the travel lines."""
    lines = ["# area_check %s pass: %d places" % (kind, len(areas))]
    godded = False
    for a in areas:
        lines.append("# %s: %s" % (a.id, a.name))
        if a.chalice:
            lines.extend(chalice_lines(a))
        else:
            lines.append(" ".join(["travel %d %s %s" % (a.return_point, a.block_hex(), a.id)] + ["%d" % f for f in a.flags]
                                  + ["%d=0" % f for f in a.flags_off]))
        if godded and not a.enemies:
            lines.append("god off")  # again after the travel: a failed travel skips the last place's own
        godded = a.enemies
        quiet = opts["quiet"] > 0 and not a.enemies
        if a.enemies:
            lines.append("god hide")
        v = a.view()
        if v:
            lines.append("warp %s:view %.3f %.3f %.3f %.4f 1.0" % (a.id, *v))
        if quiet:
            lines.append("quiet %.0f" % opts["quiet"])
        lines.append("camera")
        lines.append("mark %s:arrived" % a.id)
        if kind == "perf":
            lines.append("hold %.1f" % opts["settle"])
            if opts.get("settle_flips"):
                lines.append("flips %d" % opts["settle_flips"])
            if quiet:
                lines.append("quiet %.0f" % opts["quiet"])
            lines.append("mark %s:measure" % a.id)
            lines.append("hold %.1f" % opts["measure"])
            lines.append("mark %s:measured" % a.id)
            for k in range(opts["dumps"]):
                if k:
                    lines.append("hold %.1f" % opts["dump_gap"])
                lines.append("dump %s-%s" % (a.id, chr(ord("a") + k)))
            lines.append("hold 1.0")
            for name, x, y, z, deg, how in a.looks:
                lines.append("warp %s:%s %.3f %.3f %.3f %.4f 1.0" % (a.id, name, x, y, z, math.radians(deg)))
                lines.append("camera")
                if "pitch" in how:
                    lines.append("pitch %.4f" % float(how["pitch"]))
                lines.append("hold %.1f" % opts["dump_gap"])
                n = int(how.get("dumps", 1))
                if n <= 1:
                    lines.append("dump %s-%s" % (a.id, name))
                for k in range(n if n > 1 else 0):
                    if k:
                        lines.append("hold %.1f" % float(how.get("gap", opts["dump_gap"])))
                    lines.append("dump %s-%s-%d" % (a.id, name, k + 1))
                lines.append("hold 1.0")
                if how.get("f12") and opts.get("f12_looks"):
                    lines.append("f12 %s-%s" % (a.id, name))
                    lines.append("hold 3.0")
                if "pitch" in how:
                    lines.append("pitch off")
        else:
            lines.append("hold %.1f" % opts["capture_settle"])
            if opts.get("settle_flips"):
                lines.append("flips %d" % opts["settle_flips"])
            lines.append("capture %d %s" % (opts["captures"], a.id))
            lines.append("mark %s:capture" % a.id)
            lines.append("hold %.1f" % opts["capture_window"])
            lines.append("capture 0")
        if a.enemies:
            lines.append("god off")
        lines.append("mark %s:end" % a.id)
    lines.append("wait 2")
    return "\n".join(lines) + "\n"


def toml_str(s):
    """A quoted value as bbhost's config reader takes it: everything between
    the quotes as it is, no escapes - so no quote, backslash or line break."""
    s = str(s)
    if any(c in s for c in '"\\\n'):
        raise ValueError("a path the run's config cannot hold (a quote, backslash or line break): %r" % s)
    return '"%s"' % s


# The sections the run's config writes itself: a plugin's settings (--plugin-set) never go in one.
RUN_TOML_SECTIONS = ("paths", "online", "video", "startup", "plugins", "patches")


def plugin_setting(text):
    """--plugin-set's NAME.KEY=VALUE as (name, key, value as the config holds it): true, false and numbers bare,
    anything else a quoted string."""
    m = re.fullmatch(r"([a-z0-9_]+)\.([a-z0-9_]+)=(.*)", text, re.S)
    if not m or m.group(1) in RUN_TOML_SECTIONS:
        raise ValueError("--plugin-set takes PLUGIN.KEY=VALUE (letters, digits, _; not a section of the run's own): %r" % text)
    value = m.group(3)
    bare = value in ("true", "false") or re.fullmatch(r"-?[0-9]+(\.[0-9]+)?", value)
    return m.group(1), m.group(2), value if bare else toml_str(value)


def run_toml(app0, eboot, data, p2p_port, width, height, old_hunters=False, plugins=(), plugin_settings=()):
    lines = [
        "# tools/area_check.py: this run's own configuration - offline, on a copy of the seed.",
        "[paths]", "app0 = %s" % toml_str(app0), "data = %s" % toml_str(data), "eboot = %s" % toml_str(eboot), "",
        "[online]", 'host = "127.0.0.1"', "p2p_port = %d" % p2p_port, "",
        "# The window and what the game renders at (the Resolution setting).",
        "[video]", "width = %d" % width, "height = %d" % height, "resolution = %s" % toml_str("%dx%d" % (width, height)), "",
        "[startup]", "skip_intro = true", "",
        "# The developer sample and visitor plugins stay out of the measurement.",
        "[plugins]", "hello = false", "join_modded_worlds = false"]
    if plugins:
        lines.append("# The run's own (--plugin).")
        lines += ["%s = true" % name for name in plugins]
    lines.append("")
    if old_hunters:
        lines += ["# The Old Hunters' places are on the list.", "[patches]", "old-hunters = true", ""]
    sections = {}
    for name, key, value in plugin_settings:
        sections.setdefault(name, []).append("%s = %s" % (key, value))
    for name, keys in sections.items():
        lines += ["# The run's own (--plugin-set).", "[%s]" % name] + keys + [""]
    return "\n".join(lines)


def pass_settings(pass_dir, areas, opts, kind):
    """The game's BBHOST_* settings for one pass."""
    s = {
        "BBHOST_HEADLESS": "1", "BBHOST_NP_SIGNED_OUT": "1", "BBHOST_SETUP_WINDOW": "0", "BBHOST_SKIP_INTRO": "1",
        "BBHOST_CONFIG_DIR": str(pass_dir / "cfg"), "BBHOST_OPTIONS_PATH": str(pass_dir / "cfg" / "bbhost-options.toml"),
        "BBHOST_PIPELINE_CACHE": "1" if opts["pipeline_cache"] else "0",
        "BBHOST_GAME_FPS": str(opts["fps"]), "BBHOST_FRAME_STATS": "1", "BBHOST_FRAME_DETAIL": "1", "BBHOST_STALL_MS": "40",
        "BBHOST_TRACE_PAD": "1",
        "BBHOST_TEST_WARP": "1", "BBHOST_TEST_REQUESTS": str(pass_dir / "requests"),
        "BBHOST_MAPVAL_TOUR": str(pass_dir / "tour.txt"), "BBHOST_MAPVAL_START": "%g" % opts["start"],
        "BBHOST_MAPVAL_DUMPS": str(pass_dir / "frames"), "BBHOST_MAPVAL_CAPTURES": str(pass_dir / "captures"),
    }
    if kind == "capture":
        # The set cache makes the params block a dynamic (or pushed) uniform
        # buffer, which changes the translated shader and is not in a
        # capture's manifest: gcnlift would rebuild the other variant and
        # every lift check read "not comparable". The perf pass keeps it.
        s.update({"BBHOST_CAPTURE_DRAW": "*ps", "BBHOST_CAPTURE_ARMED": "1",
                  "BBHOST_CAPTURE_COUNT": str(max(1, opts["captures"]) * len(areas)),
                  "BBHOST_CAPTURE_DIR": str(pass_dir / "captures"), "BBHOST_SET_CACHE": "0"})
    if opts.get("display"):
        # Windowed: the game's window on that display (game_env passes DISPLAY on to it).
        del s["BBHOST_HEADLESS"]
        s["DISPLAY"] = opts["display"]
    for item in opts.get("env", []):
        name, sep, value = item.partition("=")
        if not sep or not name.startswith("BBHOST_") or name in s:
            raise ValueError("--env takes BBHOST_NAME=VALUE and must not override the run's own settings: %s" % item)
        s[name] = value
    if "BBHOST_MAPVAL_TRAVEL_S" not in s and os.environ.get("AREA_TRAVEL_S"):
        s["BBHOST_MAPVAL_TRAVEL_S"] = os.environ["AREA_TRAVEL_S"]
    return s


def travel_seconds(opts):
    """How long the probe lets a travel take: BBHOST_MAPVAL_TRAVEL_S given with
    --env, else AREA_TRAVEL_S from the environment (passed on to the probe),
    else the probe's own 150. A slow renderer (lavapipe, two games on the box)
    needs more."""
    for item in opts.get("env", []):
        name, _, value = item.partition("=")
        if name == "BBHOST_MAPVAL_TRAVEL_S" and value:
            return float(value)
    return float(os.environ.get("AREA_TRAVEL_S") or 150)


def look_seconds(look, opts):
    """An extra view's holds: the warp's settle, its timeline, and an F12 (writing its images stalls the game ~1 min)."""
    how = look[5]
    n = max(1, int(how.get("dumps", 1)))
    return opts["dump_gap"] + 3 + (n - 1) * float(how.get("gap", opts["dump_gap"])) + (
        63 if how.get("f12") and opts.get("f12_looks") else 0)


def pass_budget(areas, opts, kind):
    """Seconds the pass may take: the start, then per place the probe's own
    limits (a travel gives up after travel_seconds, a warp after ten 3 s tries)
    and the holds."""
    per = travel_seconds(opts) + 35 + 10
    # the frames past the loading screen (flips): ~2.5 s a frame on a slow renderer, nothing much at 60
    per += opts.get("settle_flips", 0) * (3.0 if travel_seconds(opts) > 150 else 0.1)
    per += (opts["settle"] + opts["measure"] + opts["dumps"] * (opts["dump_gap"] + 2) + 3 if kind == "perf"
            else opts["capture_settle"] + opts["capture_window"] + 60)
    looks = sum(look_seconds(l, opts) + 30 for a in areas for l in a.looks) if kind == "perf" else 0
    return 300 + opts["start"] + per * len(areas) + looks + 60


def parse_cpulist(text):
    """The CPUs a Linux cpulist names ("0-19,40-59")."""
    cpus = set()
    for part in text.strip().split(","):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def numa_nodes():
    """{node: its CPUs} from /sys/devices/system/node; empty where the system says nothing."""
    nodes = {}
    for d in Path("/sys/devices/system/node").glob("node[0-9]*"):
        try:
            nodes[int(d.name[4:])] = parse_cpulist((d / "cpulist").read_text())
        except (OSError, ValueError):
            pass
    return nodes


def auto_numa_node(allowed=None, nodes=None):
    """--numa-node auto: the node the game is pinned to. Node 0 where this process may run on every CPU; the node it was
    confined to by an outer numactl or taskset, where its CPUs are that node's (a lavapipe slot's node 1); none - the game
    keeps the affinity it is given - where they are only part of a node, or span several (a smaller machine acted out).
    Pinning to node 0 regardless moved a slot's game off the node it was given."""
    if allowed is None:
        allowed = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else set()
    if nodes is None:
        nodes = numa_nodes()
    every = set().union(*nodes.values()) if nodes else set()
    if not nodes or not allowed or allowed >= every:
        return 0
    for node, cpus in sorted(nodes.items()):
        if allowed == cpus:
            return node
    return None


def estimate(areas, opts, kind):
    """Seconds a pass usually takes (a travel ~25 s)."""
    per = 25 + (3 if any(a.view() for a in areas) else 0)
    per += (opts["settle"] + opts["measure"] + opts["dumps"] * opts["dump_gap"] + 1 if kind == "perf"
            else opts["capture_settle"] + opts["capture_window"])
    looks = sum(look_seconds(l, opts) for a in areas for l in a.looks) if kind == "perf" else 0
    return 60 + opts["start"] + per * len(areas) + looks


# --- the log --------------------------------------------------------------------

FRAMES = re.compile(r"\] frames: ([\d.]+) s: (\d+) flips \(([\d.]+)/s\), displayed ([\d.]+)/s, interval avg ([\d.]+) "
                    r"p95 ([\d.]+) max ([\d.]+) ms, (\d+) over 16\.7, (\d+) over 33\.3; cpu (\d+)%")
WORK = re.compile(r"main loop work avg ([\d.]+) p95 ([\d.]+) max ([\d.]+) ms")
GPU_BUSY = re.compile(r"gpu busy ([\d.]+) ms/s")
DETAIL = re.compile(r"\] frame detail: draws (\d+): pixel shader lifted (\d+), translated (\d+), fallback (\d+), none (\d+); "
                    r"draw failures (\d+)(?: \((.*)\))?")
INTERVALS = re.compile(r"\] frame intervals ms:((?: [\d.]+)+)\s*$")
DISPATCH_DETAIL = re.compile(r"\] frame detail: dispatches (\d+): lifted (\d+), translated (\d+)")
# The probe's lines, as bbhost logs a plugin's ("plugin: <line>", host/plugins.cpp).
PROBE = r"\] (?:plugin: )?mapval "
TRAVEL = re.compile(PROBE + r"step \d+ travel (\S+) ([\d.]+) return point (\d+) block ([0-9a-f]+) -> (\w+)")
TRAVEL_DONE = re.compile(PROBE + r"travel-done (\S+) ([\d.]+) ([0-9a-f]+) \S+ \S+ \S+ after ([\d.]+) s(?:, ([\d.]+) s of it loading)?")
TRAVEL_FAILED = re.compile(PROBE + r"travel-failed (\S+) ([\d.]+) in ([0-9a-f]+) after ([\d.]+) s")
MARK = re.compile(PROBE + r"mark (\S+?):(\w+) ([\d.]+) ([0-9a-f]+) (\S+) (\S+) (\S+) yaw (\S+)(?: hp (-?\d+) loading (\d))?")
# Once a second, where the player is (block, x y z, yaw, HP); and as they
# happen, a death, the player placed in a map (a load, a respawn, a lamp) and
# the loading screen coming and going, each with the probe's clock.
POS = re.compile(PROBE + r"pos ([\d.]+) ([0-9a-f]+) (\S+) (\S+) (\S+) (\S+) (-?\d+)")
DEATH = re.compile(PROBE + r"death ([\d.]+) ([0-9a-f]+) (\S+) (\S+) (\S+)")
PLACED = re.compile(PROBE + r"placed ([\d.]+) ([0-9a-f]+)")
PROBE_LOADING = re.compile(PROBE + r"loading-(begins|ends) ([\d.]+)")
AT = re.compile(PROBE + r"at (\S+?):view ([\d.]+) ([0-9a-f]+) (\S+) (\S+) (\S+)")
REWARP = re.compile(PROBE + r"rewarp ")
RETRAVEL = re.compile(PROBE + r"retravel ")
QUIET = re.compile(PROBE + r"quiet [\d.]+ (\d+) enemies within")
CAMERA = re.compile(PROBE + r"camera [\d.]+ (\w+)")
DUMP_DONE = re.compile(r"\] test: frame dump at flip (\d+) to (\S+?)( failed)?\s*$")
CAPTURE_WROTE = re.compile(r"\] capture: wrote (\S+)/manifest\.json \((\S+), flip (\d+)")
CAPTURE_REJECTED = re.compile(r"\] capture: (\S+) draw \d+ \(flip \d+\) not captured: (.*?)\s*$")
LOADING = re.compile(r"\] loading: ([\d.]+) s \(flips")
# The way through the title: the host's answers to the menutap requests, and
# (BBHOST_TRACE_PAD=1) each change in the buttons the game read.
TAP_PRESSED = re.compile(r"\] test: menutap (\S+) \(0x[0-9a-f]+\) for (\d+) ms at flip (\d+)")
TAP_REFUSED = re.compile(r"\] test: menutap (\S+) at flip (\d+): no menu has the input")
PAD_READ = re.compile(r"\] pad: buttons 0x([0-9a-f]+) -> 0x([0-9a-f]+) at flip (\d+)")
LOAD_BEGINS = re.compile(r"\] loading: begins, flip (\d+)")
# The 5-second report's memory lines (host/gpu.cpp, host/render.cpp).
MEMORY = re.compile(r"\] +gpu: memory by heap: (.*?)\s*$")
HEAP_ENTRY = re.compile(r"heap (\d+)( \(device\))? (\d+)/(\d+) MiB")
IMAGE_HEAP = re.compile(r"\] +image heap: (\d+) blocks, (\d+) MiB in use")
MEMORY_TOTAL = re.compile(r"\] +gpu: memory by site \(MiB[^)]*\): total (\d+)")
SLOW_PIPELINE = re.compile(r"\] render: slow pipeline (?!library )\S+.*vkCreateGraphicsPipelines (\d+) ms")
SLOW_LIBRARY = re.compile(r"\] render: slow pipeline library .*?: (\d+) ms")
STALL = re.compile(r"\] stall: flip #\d+ came (\d+) ms after")
STALL_PIPELINE = re.compile(r"pipeline ms: translate (\d+), modules (\d+), create (\d+)")
LONG_FRAME = re.compile(r"\] main loop: a ([\d.]+) ms frame")
PS_LIFTED = re.compile(r"\] render: PS (\w+) lifted \(")
PS_NOT_LIFTED = re.compile(r"\] render: PS (\w+) not lifted, translated shader kept: (.*?)\s*$")
PIPELINE_FAILED = re.compile(r"\] render: pipeline (\S+) failed to build")
WORLD = re.compile(r"\] world: the first in-game frame, flip (\d+), ([\d.]+) s after start")
TOUR_START = re.compile(PROBE + r"tour-start ")
PROBE_LINE = re.compile(PROBE)
TOUR_DONE = re.compile(PROBE + r"tour-done ")
VERSION = re.compile(r"\] bbhost (v\S+) \(")
# The size the game renders the picture at, which the frames are scored over: "display buffers AxB, rendering WxH" until
# 11-08, "back buffer AxB (scan-out buffers AxB), rendering WxH; the scene renders ..." since (d9b90b81) - unmatched, the
# frames were scored over the whole display buffer. With an upscaler below the window the picture is the output's size
# ("... upscaled to the output size (render scale)"), not the size a run asks for.
RENDERING = re.compile(r"\] resolution: (?:display buffers \d+x\d+|back buffer \d+x\d+ \(scan-out buffers \d+x\d+\)), rendering (\d+)x(\d+)(.*)")
FATAL = re.compile(r"SIGSEGV pc=|dumped core|Segmentation fault|the device is lost|VK_ERROR_DEVICE_LOST|\] DL_PANIC ")
PROBLEM = re.compile(r"HLE stub #|descriptor set allocation failed|wait timed out|capture: .*abandoned")


def reason_key(why):
    """A lift rejection without the instruction offset it names."""
    return re.sub(r"^(?:0x[0-9a-fA-F]+|\d+): ", "", why.strip())[:120]


def parse_reasons(text):
    """'pixel shader 2, vertex shader 1' -> {'pixel shader': 2, 'vertex shader': 1}"""
    out = {}
    for part in (text or "").split(", "):
        m = re.match(r"(.+) (\d+)$", part.strip())
        if m:
            out[m.group(1)] = out.get(m.group(1), 0) + int(m.group(2))
    return out


class Log:
    """A pass's log as events by line index: the per-second records (`frames:`
    and the detail and interval lines after it) and everything a place is
    measured by."""

    def __init__(self, lines):
        self.lines = lines
        self.seconds = []     # (index, record)
        self.events = []      # (index, kind, data)
        self.version = None
        self.world = None
        self.rendering = None  # [w, h]: the last size the game rendered at
        self.render_scaled = False  # that size is an upscaler's output (render scale), the 3D smaller
        self.tour_done = False
        self.fatal = []
        for i, line in enumerate(lines):
            self._feed(i, line.rstrip("\n"))

    def _ev(self, i, kind, **data):
        self.events.append((i, kind, data))

    def _feed(self, i, line):
        if "] frame" in line:
            m = FRAMES.search(line)
            if m:
                w = WORK.search(line)
                g = GPU_BUSY.search(line)
                self.seconds.append((i, {
                    "secs": float(m.group(1)), "flips": int(m.group(2)), "fps": float(m.group(3)),
                    "displayed": float(m.group(4)), "avg_ms": float(m.group(5)), "p95_ms": float(m.group(6)),
                    "max_ms": float(m.group(7)), "over_16_7": int(m.group(8)), "over_33_3": int(m.group(9)),
                    "cpu_pct": int(m.group(10)),
                    "work": [float(w.group(k)) for k in (1, 2, 3)] if w else None,
                    "gpu_busy": float(g.group(1)) if g else None, "detail": None, "dispatch_detail": None, "intervals": []}))
                return
            m = DETAIL.search(line)
            if m and self.seconds:
                self.seconds[-1][1]["detail"] = {
                    "draws": int(m.group(1)), "lifted": int(m.group(2)), "translated": int(m.group(3)),
                    "fallback": int(m.group(4)), "none": int(m.group(5)), "failures": int(m.group(6)),
                    "reasons": parse_reasons(m.group(7))}
                return
            m = DISPATCH_DETAIL.search(line)
            if m and self.seconds:
                self.seconds[-1][1]["dispatch_detail"] = {"dispatches": int(m.group(1)), "lifted": int(m.group(2)), "translated": int(m.group(3))}
                return
            m = INTERVALS.search(line)
            if m and self.seconds:
                self.seconds[-1][1]["intervals"].extend(float(v) for v in m.group(1).split())
                return
        if "mapval " in line and PROBE_LINE.search(line):
            for kind, rx in (("pos", POS), ("travel", TRAVEL), ("travel_done", TRAVEL_DONE), ("travel_failed", TRAVEL_FAILED),
                             ("mark", MARK), ("at", AT), ("quiet", QUIET), ("camera", CAMERA), ("death", DEATH),
                             ("placed", PLACED), ("probe_loading", PROBE_LOADING)):
                m = rx.search(line)
                if m:
                    if kind == "pos":
                        self._ev(i, kind, t=float(m.group(1)), block=m.group(2), pos=[float(m.group(k)) for k in (3, 4, 5)],
                                 hp=int(m.group(7)))
                    elif kind == "travel":
                        self._ev(i, kind, area=m.group(1), t=float(m.group(2)), return_point=int(m.group(3)),
                                 block=m.group(4), queued=m.group(5) == "queued")
                    elif kind == "travel_done":
                        self._ev(i, kind, area=m.group(1), t=float(m.group(2)), block=m.group(3), seconds=float(m.group(4)),
                                 loading_s=float(m.group(5)) if m.group(5) else None)
                    elif kind == "travel_failed":
                        self._ev(i, kind, area=m.group(1), t=float(m.group(2)), block=m.group(3), seconds=float(m.group(4)))
                    elif kind == "mark":
                        self._ev(i, kind, area=m.group(1), name=m.group(2), t=float(m.group(3)), block=m.group(4),
                                 pos=[float(m.group(k)) for k in (5, 6, 7)], yaw=float(m.group(8)),
                                 hp=int(m.group(9)) if m.group(9) is not None else None,
                                 loading=m.group(10) == "1" if m.group(10) is not None else None)
                    elif kind == "death":
                        self._ev(i, kind, t=float(m.group(1)), block=m.group(2), pos=[float(m.group(k)) for k in (3, 4, 5)])
                    elif kind == "placed":
                        self._ev(i, kind, t=float(m.group(1)), block=m.group(2))
                    elif kind == "probe_loading":
                        self._ev(i, kind, begins=m.group(1) == "begins", t=float(m.group(2)))
                    elif kind == "at":
                        self._ev(i, kind, area=m.group(1), t=float(m.group(2)), block=m.group(3),
                                 pos=[float(m.group(k)) for k in (4, 5, 6)])
                    elif kind == "quiet":
                        self._ev(i, kind, switched_off=int(m.group(1)))
                    else:
                        self._ev(i, kind, result=m.group(1))
                    return
            if REWARP.search(line):
                self._ev(i, "rewarp")
            elif RETRAVEL.search(line):
                self._ev(i, "retravel")
            elif TOUR_START.search(line):
                self._ev(i, "tour_start")
            elif TOUR_DONE.search(line):
                self.tour_done = True
                self._ev(i, "tour_done")
            return
        for kind, rx in (("dump", DUMP_DONE), ("capture", CAPTURE_WROTE), ("capture_rejected", CAPTURE_REJECTED),
                         ("loading", LOADING), ("load_begins", LOAD_BEGINS), ("slow_pipeline", SLOW_PIPELINE),
                         ("slow_library", SLOW_LIBRARY), ("stall", STALL), ("long_frame", LONG_FRAME), ("ps_lifted", PS_LIFTED),
                         ("ps_not_lifted", PS_NOT_LIFTED), ("pipeline_failed", PIPELINE_FAILED), ("world", WORLD),
                         ("memory", MEMORY), ("image_heap", IMAGE_HEAP), ("memory_total", MEMORY_TOTAL),
                         ("tap_pressed", TAP_PRESSED), ("tap_refused", TAP_REFUSED), ("pad_read", PAD_READ)):
            m = rx.search(line)
            if not m:
                continue
            if kind == "dump":
                self._ev(i, kind, flip=int(m.group(1)), path=m.group(2), ok=not m.group(3))
            elif kind == "capture":
                self._ev(i, kind, dir=m.group(1), pipeline=m.group(2), flip=int(m.group(3)))
            elif kind == "capture_rejected":
                self._ev(i, kind, pipeline=m.group(1), why=m.group(2))
            elif kind in ("loading", "slow_pipeline", "slow_library", "long_frame"):
                self._ev(i, kind, value=float(m.group(1)))
            elif kind == "stall":
                p = STALL_PIPELINE.search(line)
                self._ev(i, kind, value=float(m.group(1)), pipeline_ms=sum(int(x) for x in p.groups()) if p else 0)
            elif kind == "ps_lifted":
                self._ev(i, kind, ps=m.group(1))
            elif kind == "ps_not_lifted":
                self._ev(i, kind, ps=m.group(1), why=reason_key(m.group(2)))
            elif kind == "pipeline_failed":
                self._ev(i, kind, pipeline=m.group(1))
            elif kind == "world":
                self.world = {"flip": int(m.group(1)), "seconds": float(m.group(2))}
            elif kind == "load_begins":
                self._ev(i, kind, flip=int(m.group(1)))
            elif kind == "memory":
                heaps = [(int(h.group(1)), bool(h.group(2)), int(h.group(3)), int(h.group(4))) for h in HEAP_ENTRY.finditer(m.group(1))]
                self._ev(i, kind, device_mib=sum(u for _, dev, u, _ in heaps if dev),
                         device_budget_mib=sum(b for _, dev, _, b in heaps if dev),
                         host_mib=sum(u for _, dev, u, _ in heaps if not dev))
            elif kind == "image_heap":
                self._ev(i, kind, blocks=int(m.group(1)), mib=int(m.group(2)))
            elif kind == "memory_total":
                self._ev(i, kind, mib=int(m.group(1)))
            elif kind == "tap_pressed":
                self._ev(i, kind, hold_ms=int(m.group(2)), flip=int(m.group(3)))
            elif kind == "tap_refused":
                self._ev(i, kind, flip=int(m.group(2)))
            elif kind == "pad_read":
                self._ev(i, kind, buttons=int(m.group(2), 16), flip=int(m.group(3)))
            return
        m = VERSION.search(line)
        if m and not self.version:
            self.version = m.group(1)
        m = RENDERING.search(line)
        if m:
            self.rendering = [int(m.group(1)), int(m.group(2))]
            self.render_scaled = "upscaled to the output size" in m.group(3)
            self._ev(i, "rendering", size=list(self.rendering))
        if FATAL.search(line):
            self.fatal.append(line.strip()[:300])
        elif PROBLEM.search(line):
            self._ev(i, "problem", text=line.strip()[:300])

    def between(self, start, end, kinds=None):
        return [(i, k, d) for i, k, d in self.events if start < i < end and (kinds is None or k in kinds)]

    def time_at(self, index):
        """The probe's clock at a line: that of the last probe line at or
        before it (the probe logs where the player is once a second), or
        None before the first."""
        t = None
        for i, k, d in self.events:
            if i > index:
                break
            if d.get("t") is not None:
                t = d["t"]
        return t

    def rendering_at(self, index):
        """The size the game rendered at as of a line: the last 'rendering
        WxH' before it, or the run's last."""
        size = None
        for i, k, d in self.events:
            if i > index:
                break
            if k == "rendering":
                size = d["size"]
        return size or self.rendering

    def seconds_between(self, start, end):
        """The seconds wholly inside (start, end): the first `frames:` line after
        start covers a second that began before it, and is left out."""
        inside = [rec for i, rec in self.seconds if start < i < end]
        return inside[1:]


def percentile(sorted_values, p):
    """Nearest-rank percentile of an ascending list."""
    if not sorted_values:
        return None
    k = max(1, math.ceil(p / 100.0 * len(sorted_values)))
    return sorted_values[min(k, len(sorted_values)) - 1]


def summarize_values(values):
    if not values:
        return None
    s = sorted(values)
    return {"mean": round(sum(s) / len(s), 3), "p95": percentile(s, 95), "max": s[-1], "n": len(s)}


def window_stats(seconds):
    """What a window of per-second records says. Frame times are exact when
    every second carried its intervals (BBHOST_FRAME_DETAIL=1); otherwise fps
    and the worst second's p95 and max stand in, marked approximate."""
    if not seconds:
        return None
    secs = sum(r["secs"] for r in seconds)
    flips = sum(r["flips"] for r in seconds)
    out = {"seconds": round(secs, 2), "flips": flips, "fps": round(flips / secs, 2) if secs else None,
           "displayed_fps": round(sum(r["displayed"] * r["secs"] for r in seconds) / secs, 2) if secs else None,
           "over_16_7": sum(r["over_16_7"] for r in seconds), "over_33_3": sum(r["over_33_3"] for r in seconds),
           "cpu_pct": round(sum(r["cpu_pct"] for r in seconds) / len(seconds), 1)}
    intervals = [v for r in seconds for v in r["intervals"]]
    exact = all(r["intervals"] for r in seconds) and len(intervals) >= flips * 0.9
    if exact:
        s = sorted(intervals)
        out["frame_ms"] = {"mean": round(sum(s) / len(s), 3), "p50": percentile(s, 50), "p90": percentile(s, 90),
                           "p95": percentile(s, 95), "p99": percentile(s, 99), "max": s[-1], "n": len(s)}
        out["exact_percentiles"] = True
    else:
        out["frame_ms"] = {"mean": round(secs * 1000.0 / flips, 3) if flips else None,
                           "p95": max(r["p95_ms"] for r in seconds), "max": max(r["max_ms"] for r in seconds)}
        out["exact_percentiles"] = False
    busy = [r["gpu_busy"] for r in seconds if r["gpu_busy"] is not None]
    if busy:
        out["gpu_busy_ms_per_s"] = summarize_values(busy)
        out["gpu_ms_per_flip"] = round(sum(busy) / len(busy) / (flips / secs), 3) if flips and secs else None
    work = [r["work"] for r in seconds if r["work"]]
    if work:
        out["main_loop_work_ms"] = {"mean": round(sum(w[0] for w in work) / len(work), 3),
                                    "p95": round(sum(w[1] for w in work) / len(work), 3), "max": max(w[2] for w in work)}
    details = [r["detail"] for r in seconds if r["detail"]]
    if details:
        d = {k: sum(x[k] for x in details) for k in ("draws", "lifted", "translated", "fallback", "none", "failures")}
        shaded = d["lifted"] + d["translated"] + d["fallback"]
        d["lifted_share"] = round(d["lifted"] / shaded, 4) if shaded else None
        d["per_second"] = round(d["draws"] / secs, 1) if secs else None
        reasons = {}
        for x in details:
            for k, v in x["reasons"].items():
                reasons[k] = reasons.get(k, 0) + v
        d["failure_reasons"] = reasons
        out["draws"] = d
    # The window's compute dispatches by whether their shader ran its lift
    # (bbhost's `frame detail: dispatches` line; seconds without one had none).
    dd = [r.get("dispatch_detail") for r in seconds if r.get("dispatch_detail")]
    if dd:
        d = {k: sum(x[k] for x in dd) for k in ("dispatches", "lifted", "translated")}
        d["lifted_share"] = round(d["lifted"] / d["dispatches"], 4) if d["dispatches"] else None
        d["per_second"] = round(d["dispatches"] / secs, 1) if secs else None
        out["dispatches"] = d
    return out


def hitches(events):
    """Compiles, stalls and long frames among (index, kind, data) events."""
    def pick(kind):
        return [d["value"] for _, k, d in events if k == kind]
    slow, lib, stalls, longf = pick("slow_pipeline"), pick("slow_library"), pick("stall"), pick("long_frame")
    return {
        "slow_pipelines": {"count": len(slow), "ms": round(sum(slow)), "max_ms": max(slow, default=0)},
        "slow_libraries": {"count": len(lib), "ms": round(sum(lib)), "max_ms": max(lib, default=0)},
        "stalls": {"count": len(stalls), "max_ms": max(stalls, default=0),
                   "pipeline_ms": sum(d.get("pipeline_ms", 0) for _, k, d in events if k == "stall")},
        "long_frames": {"count": len(longf), "over_50": sum(1 for v in longf if v >= 50), "max_ms": max(longf, default=0)},
    }


def area_segments(log, area_ids):
    """{area: (start index, end index)}: from its travel line to the next
    place's, or the tour's end."""
    travels = [(i, d["area"]) for i, k, d in log.events if k == "travel" and d["area"] in area_ids]
    end_of_log = len(log.lines)
    done = next((i for i, k, _ in log.events if k == "tour_done"), end_of_log)
    out = {}
    for n, (i, area) in enumerate(travels):
        if area in out:
            continue  # a retravel of the same place: the first visit is the place's
        nxt = next((j for j, a in travels[n + 1:] if a != area), done)
        out[area] = (i, nxt)
    return out


def block_name(packed):
    """'15000000' -> 'm21_00_00_00'; '00000000' (no player) -> 'no map'."""
    try:
        v = int(packed, 16)
    except (TypeError, ValueError):
        return str(packed)
    if not v:
        return "no map"
    return "m%02d_%02d_%02d_%02d" % (v >> 24, (v >> 16) & 0xff, (v >> 8) & 0xff, v & 0xff)


def presence(log, area, start, end, marks, kind):
    """Whether the player was at the place for its numbers, from the probe's
    lines: each mark's map block (and, from probes that log them, HP and the
    loading screen), deaths, the player placed in a map again (a respawn, a
    bounce out of an area), loading screens, the once-a-second positions in
    the window, the movement from the arrival on and a view's standpoint.
    Returns (status or None, details)."""
    want = area.block_hex()
    evs = log.between(start, end)
    mk = {d["name"]: (i, d) for i, k, d in evs if k == "mark" and d["area"] == area.id}
    out = {"marks": {n: {"block": d["block"], "pos": d["pos"], "hp": d.get("hp"), "loading": d.get("loading")}
                     for n, (i, d) in mk.items() if n in ("arrived", "measure", "measured")}}
    a_i = mk["arrived"][0] if "arrived" in mk else start
    w0 = mk["measure"][0] if "measure" in mk else (mk["capture"][0] if "capture" in mk else None)
    w1 = mk["measured"][0] if "measured" in mk else (mk["end"][0] if "end" in mk else end)
    span = "the window" if kind == "perf" else "the captures"

    def when(i):
        if w0 is None or i < w0:
            return "before " + span
        return "in " + span if i <= w1 else "after " + span

    status = None
    for name in ("arrived", "measure", "measured"):
        if name in mk and mk[name][1]["block"] != want:
            status = status or "not there: %s at the %s mark" % (block_name(mk[name][1]["block"]), name)
    deaths = [i for i, k, d in evs if k == "death" and i > a_i]
    pos = [(i, d) for i, k, d in evs if k == "pos" and i > a_i]
    run = 0
    for i, d in pos:  # a probe without death lines: two seconds in a row at 0 HP
        run = run + 1 if d["hp"] <= 0 and d["block"] == want else 0
        if run == 2:
            deaths.append(i)
    for i, d in mk.values():
        if d.get("hp") is not None and d["hp"] <= 0 and d["block"] == want and i > a_i:
            deaths.append(i)
    if deaths:
        out["death"] = when(min(deaths))
        status = status or "died " + when(min(deaths))
    placed = [i for i, k, d in evs if k == "placed" and i > a_i]
    if placed:
        out["placed_again"] = when(min(placed))
        status = status or "placed in a map again " + when(min(placed))
    if w0 is not None:
        loads = [i for i, k, d in evs if (k in ("load_begins", "loading") or (k == "probe_loading")) and w0 < i < w1]
        loads += [i for n in ("measure", "measured") if n in mk and mk[n][1].get("loading") for i in [mk[n][0]]]
        if loads:
            status = status or "a loading screen in " + span
    if "arrived" in mk:
        p0 = mk["arrived"][1]["pos"]
        last = mk.get("measured", mk.get("end", (None, None)))[1]
        moved = []
        if last and last["block"] == want:
            moved.append((math.hypot(last["pos"][0] - p0[0], last["pos"][2] - p0[2]), abs(last["pos"][1] - p0[1])))
        if w0 is not None and "measure" in mk:
            pm = mk["measure"][1]["pos"]
            moved += [(math.hypot(d["pos"][0] - pm[0], d["pos"][2] - pm[2]), abs(d["pos"][1] - pm[1]))
                      for i, d in pos if w0 < i < w1 and d["block"] == want]
        if moved:
            across, up = max(m[0] for m in moved), max(m[1] for m in moved)
            out["moved_m"] = [round(across, 2), round(up, 2)]
            if across > STAY_ACROSS or up > STAY_UP:
                status = status or "moved %.0f m in %s" % (max(across, up), "the window" if kind == "perf" else "the visit")
    v = area.view()
    at_mark = mk.get("measure", mk.get("capture", mk.get("arrived")))
    if v and at_mark and at_mark[1]["block"] == want:
        off = math.hypot(at_mark[1]["pos"][0] - v[0], at_mark[1]["pos"][2] - v[2])
        out["view_off_m"] = round(off, 2)
        if off > VIEW_REACH:
            status = status or "not at the view (%.0f m from it)" % off
    # The settle that was had: from the last loading screen's end before the
    # window (or the arrival) to the window.
    if "arrived" in mk and w0 is not None:
        t_w = mk["measure"][1]["t"] if "measure" in mk else mk["capture"][1]["t"]
        ends = [d["t"] for i, k, d in evs if k == "probe_loading" and not d["begins"] and a_i < i < w0]
        ends += [t for i, k, d in evs if k == "loading" and a_i < i < w0 for t in [log.time_at(i)] if t is not None]
        t0 = max([mk["arrived"][1]["t"]] + ends)
        out["settle_s"] = round(t_w - t0, 1)
        if ends:
            out["loading_after_arrival"] = True
    return status, out


def memory_at(log, start, end):
    """What the last 5-second report in (start, end) said of memory: the
    device-local heaps' use (and budget), the host heaps', the image heap's
    blocks and use, and everything bbhost allocated; None without one."""
    out = {}
    for _, k, d in log.between(start, end, {"memory", "image_heap", "memory_total"}):
        if k == "memory":
            out.update(device_mib=d["device_mib"], device_budget_mib=d["device_budget_mib"], host_mib=d["host_mib"])
        elif k == "image_heap":
            out.update(image_heap_mib=d["mib"], image_heap_blocks=d["blocks"])
        else:
            out["allocated_mib"] = d["mib"]
    return out or None


def area_report(log, area, seg, kind):
    """One place's numbers from one pass's log."""
    start, end = seg
    evs = log.between(start, end)
    marks = {d["name"]: i for i, k, d in evs if k == "mark" and d["area"] == area.id}
    rep = {"id": area.id, "name": area.name, "block": area.block}
    failed = next((d for _, k, d in evs if k == "travel_failed" and d["area"] == area.id), None)
    done = next((d for _, k, d in evs if k == "travel_done" and d["area"] == area.id), None)
    rep["travel"] = {"seconds": done["seconds"] if done else None, "block": (done or failed or {}).get("block"),
                     "failed": bool(failed), "retravels": sum(1 for _, k, _ in evs if k == "retravel")}
    at = next((d for _, k, d in evs if k == "at" and d["area"] == area.id), None)
    if area.view():
        rep["view"] = {"reached": bool(at), "pos": at["pos"] if at else None,
                       "rewarps": sum(1 for _, k, _ in evs if k == "rewarp")}
    rep["quiet"] = sum(d["switched_off"] for _, k, d in evs if k == "quiet")
    rep["camera"] = next((d["result"] for _, k, d in evs if k == "camera"), None)
    arrived = marks.get("arrived")
    where, rep["presence"] = presence(log, area, start, end, marks, kind)
    if failed or arrived is None:
        rep["status"] = "travel failed" if failed else "not reached"
    elif done and done["block"] != area.block_hex():
        rep["status"] = "wrong block"
    elif area.view() and not at:
        rep["status"] = "view not reached"
    else:
        rep["status"] = where or "ok"
    # The arrival: the travel and the settle, up to the window (or, in the
    # capture pass, to the captures).
    arrival_end = marks.get("measure" if kind == "perf" else "capture", marks.get("end", end))
    arrival = log.between(start, arrival_end)
    lifted = sorted({d["ps"] for _, k, d in arrival if k == "ps_lifted"})
    not_lifted = {}
    for _, k, d in arrival:
        if k == "ps_not_lifted":
            not_lifted.setdefault(d["why"], set()).add(d["ps"])
    rep["arrival"] = dict(hitches(arrival), loads=[d["value"] for _, k, d in arrival if k == "loading"],
                          pipelines_failed=sorted({d["pipeline"] for _, k, d in arrival if k == "pipeline_failed"}),
                          new_pixel_shaders={"lifted": len(lifted),
                                             "translated": sum(len(v) for v in not_lifted.values()),
                                             "reasons": {w: len(v) for w, v in sorted(not_lifted.items(), key=lambda kv: -len(kv[1]))},
                                             "translated_shaders": {w: sorted(v) for w, v in not_lifted.items()}},
                          draw_failures=sum((r["detail"] or {}).get("failures", 0) for r in
                                            [rec for i, rec in log.seconds if start < i < arrival_end]),
                          problems=[d["text"] for _, k, d in arrival if k == "problem"][:20])
    if kind == "perf" and "measure" in marks and "measured" in marks:
        w0, w1 = marks["measure"], marks["measured"]
        rep["window"] = window_stats(log.seconds_between(w0, w1))
        inside = log.between(w0, w1)
        if rep["window"] is not None:
            rep["window"].update(hitches(inside))
            rep["window"]["problems"] = [d["text"] for _, k, d in inside if k == "problem"][:20]
        rep["frames"] = {}
        for i, k, d in log.between(w1, marks.get("end", end), {"dump"}):
            name = Path(d["path"]).stem
            prefix = area.id + "-"
            rep["frames"][name[len(prefix):] if name.startswith(prefix) else name] = {
                "path": d["path"], "flip": d["flip"], "ok": d["ok"], "crop": log.rendering_at(i)}
        if not rep["window"] and rep["status"] == "ok":
            rep["status"] = "no window"
    elif kind == "perf" and rep["status"] == "ok":
        rep["status"] = "no window"
    # Memory as the place was left: the last report before its end.
    rep["memory"] = memory_at(log, start, marks.get("end", end))
    if kind == "capture":
        cap = log.between(start, end, {"capture", "capture_rejected"})
        rep["captures"] = {"written": [{"dir": d["dir"], "pipeline": d["pipeline"], "flip": d["flip"]} for _, k, d in cap if k == "capture"],
                           "rejected": [{"pipeline": d["pipeline"], "why": d["why"]} for _, k, d in cap if k == "capture_rejected"]}
    return rep


def title_report(log):
    """The way through the title, up to the world's first frame: the confirm
    presses asked for, those pressed in a menu and those that met none, and
    the first press the game read (BBHOST_TRACE_PAD=1; None from a build
    without the trace or a run that never read one)."""
    world_i = next((i for i, l in enumerate(log.lines) if WORLD.search(l)), len(log.lines))
    evs = [(i, k, d) for i, k, d in log.events if i < world_i and k in ("tap_pressed", "tap_refused", "pad_read")]
    pressed = [d for _, k, d in evs if k == "tap_pressed"]
    first = next((d for _, k, d in evs if k == "pad_read" and d["buttons"]), None)
    return {"pressed": len(pressed), "refused": sum(1 for _, k, _ in evs if k == "tap_refused"),
            "held_ms": sorted({d["hold_ms"] for d in pressed}), "first_read_flip": first["flip"] if first else None,
            "traced": any(k == "pad_read" for _, k, _ in evs)}


def pass_report(lines, areas, kind):
    """A pass's report from its log lines."""
    log = Log(lines)
    segs = area_segments(log, {a.id for a in areas})
    out = {"kind": kind, "version": log.version, "world": log.world, "tour_done": log.tour_done, "fatal": log.fatal[:20],
           "rendering": log.rendering, "render_scaled": log.render_scaled, "title": title_report(log), "areas": {}}
    for a in areas:
        if a.id in segs:
            out["areas"][a.id] = area_report(log, a, segs[a.id], kind)
        else:
            out["areas"][a.id] = {"id": a.id, "name": a.name, "block": a.block, "status": "not reached"}
    # Memory growth, place by place in the order they were visited: what was
    # left held since the place before and since the first.
    prev = first = None
    for a in areas:
        m = out["areas"][a.id].get("memory") or {}
        if m.get("device_mib") is None:
            continue
        for key in ("device_mib", "image_heap_mib", "allocated_mib"):
            if m.get(key) is None:
                continue
            if prev and prev.get(key) is not None:
                m[key.replace("_mib", "_growth_mib")] = m[key] - prev[key]
            if first and first.get(key) is not None:
                m[key.replace("_mib", "_since_first_mib")] = m[key] - first[key]
        prev, first = m, first or m
    return out


# --- frames -----------------------------------------------------------------------

try:
    import numpy as np  # optional: the same numbers, faster
except ImportError:  # pragma: no cover - CI has no numpy
    np = None


class Image:
    def __init__(self, width, height, rgb):
        self.width, self.height, self.rgb = width, height, rgb  # bytes, RGB8 rows


def read_ppm(path):
    data = Path(path).read_bytes()
    fields, at = [], 0
    while len(fields) < 4:
        while data[at:at + 1].isspace():
            at += 1
        if data[at:at + 1] == b"#":
            at = data.index(b"\n", at) + 1
            continue
        end = at
        while end < len(data) and not data[end:end + 1].isspace():
            end += 1
        if end == at:
            raise ValueError("%s: not a PPM" % path)
        fields.append(data[at:end])
        at = end
    if fields[0] != b"P6" or int(fields[3]) != 255:
        raise ValueError("%s: not an 8-bit binary PPM" % path)
    w, h = int(fields[1]), int(fields[2])
    rgb = data[at + 1:at + 1 + w * h * 3]
    if len(rgb) != w * h * 3:
        raise ValueError("%s: short pixel data" % path)
    return Image(w, h, rgb)


def write_ppm(path, image):
    Path(path).write_bytes(b"P6\n%d %d\n255\n" % (image.width, image.height) + bytes(image.rgb))


def luma_list(img):
    d = img.rgb
    return [0.299 * d[k] + 0.587 * d[k + 1] + 0.114 * d[k + 2] for k in range(0, len(d), 3)]


def image_stats(img):
    """Mean of each channel and of the luma: enough to spot a black or white frame."""
    if np is not None:
        a = np.frombuffer(img.rgb, np.uint8).reshape(img.height, img.width, 3).astype(np.float64)
        mean = a.reshape(-1, 3).mean(axis=0).tolist()
    else:
        n = img.width * img.height
        mean = [sum(img.rgb[c::3]) / n for c in range(3)]
    return {"width": img.width, "height": img.height, "mean_rgb": [round(v, 2) for v in mean],
            "mean_luma": round(0.299 * mean[0] + 0.587 * mean[1] + 0.114 * mean[2], 2)}


def crop_image(img, w, h):
    """The top-left w x h of a dumped frame: the picture, where bbhost's
    display buffers are the largest size the Resolution setting offers
    (5120x2160 on Linux) and the game renders into their corner. Scored over
    the whole buffer, the black 4K frames once read brighter than the good
    ones."""
    if not w or not h or (w >= img.width and h >= img.height):
        return img
    w, h = min(w, img.width), min(h, img.height)
    if np is not None:
        a = np.frombuffer(img.rgb, np.uint8).reshape(img.height, img.width, 3)[:h, :w]
        return Image(w, h, a.tobytes())
    stride = img.width * 3
    return Image(w, h, b"".join(bytes(img.rgb[y * stride:y * stride + w * 3]) for y in range(h)))


# A band edge: a step in the picture's luma between two neighbouring columns
# (or rows) that runs all the way down (or across) - the black world with a
# grey band over its right quarter at 4K. A scene's own edges (a doorway, a
# horizon) run part of the way or slant. Flagged: a step of BAND_MIN levels
# or more that BAND_AGREE of BAND_SLABS slabs across the picture share, the
# same way and at least half as large. Measured on the 1,185 frames of 100
# earlier runs: the broken 4K and ultrawide frames step 74-197 levels in all
# eight slabs; no other frame has a step of 12 levels shared by seven slabs
# (the nearest: a loading screen's rule, 68 levels across six).
BAND_MIN = 12.0
BAND_SLABS = 8
BAND_AGREE = 7
# A picture this dark is black: nothing drawn (the 4K Forbidden Woods' 0.5).
# The darkest scenes of earlier runs read 18 or more.
BLACK_LUMA = 2.0

# The water check. 11-10: the owner and players saw Moonside Lake drawn as nothing - the fog's or the sky's flat grey
# where the water should be, for a whole visit - and no gate looked at the water. A place whose views show water names,
# per frame, the part of the picture the water fills (Area.water: a region of WATER_REGIONS); the frame is measured
# there, and the luma's standard deviation is the water's texture - its waves, glints and the shore's shading. At the
# Moonside Lake lamp it read 21-57 with the water (1080p dumps; the 2560x1600 output of TAA, FSR 3 and DLSS; standing
# and looking down; v0.2.29-v0.2.31, Linux and Windows; 31.6-44.4 in 40 frames of the RTX's kept visits) and 4.8-13.4
# without it (40 frames of the RTX's lost visits and the laptop's, 11-10: the shore view the highest, the others under
# 10.5). A frame under WATER_MIN_STD fails its place.
WATER_MIN_STD = 15.0
# Regions as boxes of the picture (x0, y0, x1, y1 as fractions of its width and height), the hunter in the middle left
# out: "band", the lower band of a view standing in or by the water (just below the horizon to the feet); "sides", the
# camera held looking down at the water round the hunter (a look's {"pitch": 0.9}), below the HUD.
WATER_REGIONS = {
    "band": ((0.05, 0.62, 0.38, 0.95), (0.62, 0.62, 0.95, 0.95)),
    "sides": ((0.02, 0.25, 0.36, 0.95), (0.64, 0.25, 0.98, 0.95)),
}


def water_stats(img, region):
    """The water check's numbers for one picture over a WATER_REGIONS region: the luma's mean, standard deviation and
    detail (the mean difference between neighbouring pixels), and whether it reads as water (std >= WATER_MIN_STD)."""
    w, h = img.width, img.height
    boxes = [(int(x0 * w), int(y0 * h), max(int(x0 * w) + 2, int(x1 * w)), max(int(y0 * h) + 2, int(y1 * h)))
             for x0, y0, x1, y1 in WATER_REGIONS[region]]
    if np is not None:
        a = np.frombuffer(img.rgb, np.uint8).reshape(h, w, 3).astype(np.float32)
        lum = a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114
        parts = [lum[y0:y1, x0:x1] for x0, y0, x1, y1 in boxes]
        vals = np.concatenate([q.ravel() for q in parts])
        mean, std = float(vals.mean()), float(vals.std())
        detail = sum(float(np.abs(np.diff(q, axis=1)).mean() + np.abs(np.diff(q, axis=0)).mean()) / 2 for q in parts) / len(parts)
    else:
        d = img.rgb
        def l(x, y):
            k = (y * w + x) * 3
            return 0.299 * d[k] + 0.587 * d[k + 1] + 0.114 * d[k + 2]
        vals, diffs = [], []
        for x0, y0, x1, y1 in boxes:  # every other pixel each way: the same answer, a quarter of the work
            for y in range(y0, y1 - 2, 2):
                for x in range(x0, x1 - 2, 2):
                    v = l(x, y)
                    vals.append(v)
                    diffs.append((abs(l(x + 1, y) - v) + abs(l(x, y + 1) - v)) / 2)
        mean = sum(vals) / len(vals)
        std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
        detail = sum(diffs) / len(diffs)
    return {"region": region, "mean": round(mean, 1), "std": round(std, 1), "detail": round(detail, 2),
            "ok": std >= WATER_MIN_STD}


def band_edges(img):
    """{'column': edge, 'row': edge}: each axis's largest step, where it is
    (at: the first column or row past it), its luma before and after, how
    many slabs agree and whether that is a band edge."""
    w, h = img.width, img.height
    if w < 2 or h < 2:
        return {}
    if np is not None:
        a = np.frombuffer(img.rgb, np.uint8).reshape(h, w, 3).astype(np.float32)
        lum = a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114
        rows = None
    else:
        d = img.rgb
        rows = [[0.299 * d[k] + 0.587 * d[k + 1] + 0.114 * d[k + 2] for k in range((y * w) * 3, (y * w + w) * 3, 3)] for y in range(h)]
    out = {}
    for axis in ("column", "row"):
        if np is not None:
            m = lum if axis == "column" else lum.T  # m[i][j]: j along the axis the edge crosses
            n, length = m.shape
            prof = m.mean(axis=0).tolist()
        else:
            m = rows if axis == "column" else [list(c) for c in zip(*rows)]
            n, length = len(m), len(m[0])
            prof = [sum(r[j] for r in m) / n for j in range(length)]
        if length < 2:
            continue
        steps = [prof[j + 1] - prof[j] for j in range(length - 1)]
        j = max(range(length - 1), key=lambda k: abs(steps[k]))
        slabs = min(BAND_SLABS, n)
        agree = 0
        for k in range(slabs):
            lo, hi = k * n // slabs, (k + 1) * n // slabs
            if np is not None:
                sk = float((m[lo:hi, j + 1] - m[lo:hi, j]).mean())
            else:
                sk = sum(m[i][j + 1] - m[i][j] for i in range(lo, hi)) / (hi - lo)
            if sk * steps[j] > 0 and abs(sk) >= 0.5 * abs(steps[j]):
                agree += 1
        out[axis] = {"axis": axis, "at": j + 1, "from": round(prof[j], 1), "to": round(prof[j + 1], 1), "step": round(steps[j], 1),
                     "agree": agree, "slabs": slabs,
                     "flagged": abs(steps[j]) >= BAND_MIN and agree >= min(BAND_AGREE, slabs)}
    return out


GRID = 8  # the frame in GRID x GRID blocks for the block table
BLUR = 4  # box radius, pixels, of the blurred luma difference


def box_mean(values, w, h, r):
    """Mean over the (2r+1)^2 box around each pixel, clipped at the edges (a
    summed-area table)."""
    sat = [0.0] * ((w + 1) * (h + 1))
    for y in range(h):
        row = 0.0
        base, prev = (y + 1) * (w + 1), y * (w + 1)
        for x in range(w):
            row += values[y * w + x]
            sat[base + x + 1] = sat[prev + x + 1] + row
    out = [0.0] * (w * h)
    for y in range(h):
        y0, y1 = max(0, y - r), min(h, y + r + 1)
        for x in range(w):
            x0, x1 = max(0, x - r), min(w, x + r + 1)
            s = sat[y1 * (w + 1) + x1] - sat[y0 * (w + 1) + x1] - sat[y1 * (w + 1) + x0] + sat[y0 * (w + 1) + x0]
            out[y * w + x] = s / ((y1 - y0) * (x1 - x0))
    return out


def compare_images(a, b):
    """How B's frame differs from A's:
      changed_pct      pixels with a channel more than 8 levels apart
      mean_abs         mean absolute difference over every channel, in levels
      mean_signed      mean luma difference (B - A): a tint or exposure shift
      blocks           the luma difference's mean in each of GRID x GRID blocks
      max_block        the largest of those, in absolute value: a region gone or changed
      blurred_pct      pixels whose box-blurred luma moved more than 4 levels:
                       changes larger than flicker and noise"""
    if (a.width, a.height) != (b.width, b.height):
        return {"error": "sizes differ: %dx%d against %dx%d" % (a.width, a.height, b.width, b.height)}
    w, h = a.width, a.height
    gx_n, gy_n = min(GRID, w), min(GRID, h)  # a frame smaller than the grid: a block a pixel
    bw, bh = w // gx_n, h // gy_n
    if np is not None:
        A = np.frombuffer(a.rgb, np.uint8).reshape(h, w, 3).astype(np.float64)
        B = np.frombuffer(b.rgb, np.uint8).reshape(h, w, 3).astype(np.float64)
        d = B - A
        changed = float((np.abs(d).max(axis=2) > 8).mean() * 100.0)
        mean_abs = float(np.abs(d).mean())
        dl = d[..., 0] * 0.299 + d[..., 1] * 0.587 + d[..., 2] * 0.114
        blocks = [[float(dl[gy * bh:(gy + 1) * bh if gy < gy_n - 1 else h, gx * bw:(gx + 1) * bw if gx < gx_n - 1 else w].mean())
                   for gx in range(gx_n)] for gy in range(gy_n)]
        sat = np.zeros((h + 1, w + 1))
        sat[1:, 1:] = dl.cumsum(0).cumsum(1)
        ys, xs = np.arange(h), np.arange(w)
        y0, y1 = np.maximum(ys - BLUR, 0), np.minimum(ys + BLUR + 1, h)
        x0, x1 = np.maximum(xs - BLUR, 0), np.minimum(xs + BLUR + 1, w)
        s = sat[y1][:, x1] - sat[y0][:, x1] - sat[y1][:, x0] + sat[y0][:, x0]
        blurred = s / np.outer(y1 - y0, x1 - x0)
        blurred_pct = float((np.abs(blurred) > 4).mean() * 100.0)
        mean_signed = float(dl.mean())
    else:
        ra, rb = a.rgb, b.rgb
        n = w * h
        changed_n, abs_sum = 0, 0
        dl = [0.0] * n
        for p in range(n):
            k = p * 3
            d0, d1, d2 = rb[k] - ra[k], rb[k + 1] - ra[k + 1], rb[k + 2] - ra[k + 2]
            if max(abs(d0), abs(d1), abs(d2)) > 8:
                changed_n += 1
            abs_sum += abs(d0) + abs(d1) + abs(d2)
            dl[p] = 0.299 * d0 + 0.587 * d1 + 0.114 * d2
        changed = changed_n * 100.0 / n
        mean_abs = abs_sum / (3.0 * n)
        mean_signed = sum(dl) / n
        blocks = []
        for gy in range(gy_n):
            row = []
            for gx in range(gx_n):
                ya, yb = gy * bh, (gy + 1) * bh if gy < gy_n - 1 else h
                xa, xb = gx * bw, (gx + 1) * bw if gx < gx_n - 1 else w
                vals = [dl[y * w + x] for y in range(ya, yb) for x in range(xa, xb)]
                row.append(sum(vals) / len(vals) if vals else 0.0)
            blocks.append(row)
        blurred = box_mean(dl, w, h, BLUR)
        blurred_pct = sum(1 for v in blurred if abs(v) > 4) * 100.0 / n
    flat = [v for row in blocks for v in row]
    return {"changed_pct": round(changed, 3), "mean_abs": round(mean_abs, 3), "mean_signed": round(mean_signed, 3),
            "max_block": round(max((abs(v) for v in flat), default=0.0), 3), "blurred_pct": round(blurred_pct, 3),
            "blocks": [[round(v, 2) for v in row] for row in blocks]}


def diff_image(a, b, gain=4):
    """|B - A| per channel, times gain: where two frames differ."""
    if np is not None:
        A = np.frombuffer(a.rgb, np.uint8).astype(np.int16)
        B = np.frombuffer(b.rgb, np.uint8).astype(np.int16)
        return Image(a.width, a.height, np.clip(np.abs(B - A) * gain, 0, 255).astype(np.uint8).tobytes())
    return Image(a.width, a.height, bytes(min(255, abs(y - x) * gain) for x, y in zip(a.rgb, b.rgb)))


# Thresholds past the noise floor: a difference counts when it is more than
# NOISE_FACTOR times the largest same-build difference plus these margins.
NOISE_FACTOR = 1.5
FRAME_MARGINS = {"changed_pct": 1.0, "max_block": 2.0, "blurred_pct": 0.5, "mean_signed": 0.5}


def frame_verdict(ab_pairs, noise_pairs):
    """ab_pairs, noise_pairs: compare_images results (A against B; a build
    against its own repeat). A frame differs beyond noise when a metric of every
    A-B pair passes the floor the repeats set."""
    ab_pairs = [p for p in ab_pairs if "error" not in p]
    noise_pairs = [p for p in noise_pairs if "error" not in p]
    if not ab_pairs:
        return {"verdict": "not compared"}
    worst = {k: max(abs(p[k]) for p in ab_pairs) for k in FRAME_MARGINS}
    least = {k: min(abs(p[k]) for p in ab_pairs) for k in FRAME_MARGINS}
    if not noise_pairs:
        return {"verdict": "no noise floor", "ab": worst}
    floor = {k: max(abs(p[k]) for p in noise_pairs) for k in FRAME_MARGINS}
    limit = {k: floor[k] * NOISE_FACTOR + FRAME_MARGINS[k] for k in FRAME_MARGINS}
    beyond = sorted(k for k in FRAME_MARGINS if least[k] > limit[k])
    return {"verdict": "differs" if beyond else "within noise", "beyond": beyond, "ab": worst, "noise": floor,
            "limit": {k: round(v, 3) for k, v in limit.items()}}


# --- comparing runs -----------------------------------------------------------------

# Per-window metrics: (path in the window, better when higher, the smallest
# difference worth reporting).
PERF_METRICS = (
    ("fps", ("fps",), True, 0.3),
    ("frame p50 ms", ("frame_ms", "p50"), False, 0.2),
    ("frame p95 ms", ("frame_ms", "p95"), False, 0.3),
    ("frame p99 ms", ("frame_ms", "p99"), False, 0.5),
    ("frame max ms", ("frame_ms", "max"), False, 2.0),
    ("frames over 33.3 ms", ("over_33_3",), False, 1),
    ("GPU busy ms/s", ("gpu_busy_ms_per_s", "mean"), False, 5.0),
    ("GPU ms a flip", ("gpu_ms_per_flip",), False, 0.1),
    ("main loop work ms", ("main_loop_work_ms", "mean"), False, 0.2),
    ("CPU %", ("cpu_pct",), False, 5.0),
)
# Memory as each place was left (the 5-second report's): growth here is
# what a leak looks like.
MEMORY_METRICS = (
    ("device memory MiB", ("device_mib",), False, 128),
    ("image heap MiB", ("image_heap_mib",), False, 64),
)
ARRIVAL_METRICS = (
    ("slow pipelines", ("slow_pipelines", "count"), False, 2),
    ("slow pipeline ms", ("slow_pipelines", "ms"), False, 100),
    ("stalls", ("stalls", "count"), False, 2),
    ("long frames", ("long_frames", "count"), False, 2),
    ("draw failures", ("draw_failures",), False, 1),
)


def dig(d, path):
    for k in path:
        if not isinstance(d, dict) or d.get(k) is None:
            return None
        d = d[k]
    return d


def metric_delta(a_vals, b_vals, higher_better, min_abs):
    """Mean of each arm, their difference, and whether it is beyond the noise:
    the larger of the two arms' own spreads (max - min), when each has two or
    more runs."""
    a_vals = [v for v in a_vals if v is not None]
    b_vals = [v for v in b_vals if v is not None]
    if not a_vals or not b_vals:
        return None
    ma, mb = sum(a_vals) / len(a_vals), sum(b_vals) / len(b_vals)
    delta = mb - ma
    out = {"a": [round(v, 3) for v in a_vals], "b": [round(v, 3) for v in b_vals], "a_mean": round(ma, 3), "b_mean": round(mb, 3),
           "delta": round(delta, 3), "rel_pct": round(delta * 100.0 / ma, 2) if ma else None}
    if len(a_vals) >= 2 and len(b_vals) >= 2:
        noise = max(max(a_vals) - min(a_vals), max(b_vals) - min(b_vals))
        out["noise"] = round(noise, 3)
        if abs(delta) > noise and abs(delta) >= min_abs:
            out["verdict"] = "better" if (delta > 0) == higher_better else "worse"
        else:
            out["verdict"] = "within noise"
    else:
        out["verdict"] = "no noise floor" if abs(delta) >= min_abs else "same"
    return out


def lift_rows(report_area):
    """{pixel shader: status} from a place's lift results."""
    rows = ((report_area.get("lift") or {}).get("rows")) or []
    out = {}
    for r in rows:
        ps = capture_ps(r.get("name", ""))
        if ps:
            out[ps] = r.get("status")
    return out


def capture_ps(name):
    """The pixel shader of a capture directory '<vs>+<ps>-f<flip>-d<draw>'."""
    m = re.match(r"[^+]*\+([0-9a-f]+)", name)
    return m.group(1) if m else None


def compare_reports(a_runs, b_runs, frame_pairs=None):
    """Two builds' run reports (one or more each) compared place by place.
    frame_pairs: {area: {frame: {"ab": [...], "noise": [...]}}} from
    compare_frames, when the frames were read."""
    ids = []
    for r in a_runs + b_runs:
        for k in r.get("areas", {}):
            if k not in ids:
                ids.append(k)
    out = {"schema": SCHEMA + "-ab", "a_runs": [r.get("dir") for r in a_runs], "b_runs": [r.get("dir") for r in b_runs],
           "a_version": sorted({str(r["run"]["version"]) for r in a_runs if (r.get("run") or {}).get("version")}),
           "b_version": sorted({str(r["run"]["version"]) for r in b_runs if (r.get("run") or {}).get("version")}), "areas": {}}
    for aid in ids:
        A_all = [r["areas"].get(aid, {}) for r in a_runs]
        B_all = [r["areas"].get(aid, {}) for r in b_runs]
        ent = {"status": {"a": [x.get("status") for x in A_all], "b": [x.get("status") for x in B_all]}, "perf": {}, "arrival": {},
               "memory": {}}
        # Only a visit that measured the place counts: a death, a load or the
        # player somewhere else made other numbers.
        A = [x if x.get("status") == "ok" else {} for x in A_all]
        B = [x if x.get("status") == "ok" else {} for x in B_all]
        for label, path, hb, mn in PERF_METRICS:
            d = metric_delta([dig(x.get("window"), path) for x in A], [dig(x.get("window"), path) for x in B], hb, mn)
            if d:
                ent["perf"][label] = d
        for label, path, hb, mn in ARRIVAL_METRICS:
            d = metric_delta([dig(x.get("arrival"), path) for x in A], [dig(x.get("arrival"), path) for x in B], hb, mn)
            if d:
                ent["arrival"][label] = d
        for label, path, hb, mn in MEMORY_METRICS:
            d = metric_delta([dig(x.get("memory"), path) for x in A], [dig(x.get("memory"), path) for x in B], hb, mn)
            if d:
                ent["memory"][label] = d
        share = metric_delta([dig(x.get("window"), ("draws", "lifted_share")) for x in A],
                             [dig(x.get("window"), ("draws", "lifted_share")) for x in B], True, 0.001)
        if share:
            ent["lifted_share"] = share
        wf = metric_delta([dig(x.get("window"), ("draws", "failures")) for x in A],
                          [dig(x.get("window"), ("draws", "failures")) for x in B], False, 1)
        if wf:
            ent["window_draw_failures"] = wf
        # The lift checks are the capture pass's, whatever the perf pass met.
        la = next((x.get("lift") for x in A_all if x.get("lift")), None)
        lb = next((x.get("lift") for x in B_all if x.get("lift")), None)
        if la or lb:
            ra = next((lift_rows(x) for x in A_all if x.get("lift")), {})
            rb = next((lift_rows(x) for x in B_all if x.get("lift")), {})
            changed = {ps: {"a": ra.get(ps), "b": rb.get(ps)} for ps in sorted(set(ra) & set(rb)) if ra.get(ps) != rb.get(ps)}
            ent["lift"] = {"a": (la or {}).get("totals"), "b": (lb or {}).get("totals"), "changed": changed,
                           "b_different": sorted(ps for ps, s in rb.items() if s in ("different", "invalid"))}
        if frame_pairs and aid in frame_pairs:
            ent["frames"] = {name: dict(frame_verdict(p.get("ab", []), p.get("noise", [])),
                                        diff=p.get("diff"), blocks=p.get("blocks"))
                             for name, p in sorted(frame_pairs[aid].items())}
        out["areas"][aid] = ent
    flagged, improved = [], []
    for aid, ent in out["areas"].items():
        for group in ("perf", "arrival", "memory"):
            for label, d in ent.get(group, {}).items():
                if d.get("verdict") in ("worse", "better"):
                    (flagged if d["verdict"] == "worse" else improved).append(
                        "%s: %s %s (%+.3g, noise %.3g)" % (aid, label, d["verdict"], d["delta"], d.get("noise", 0)))
        for name, f in (ent.get("frames") or {}).items():
            if f.get("verdict") == "differs":
                flagged.append("%s: frame %s differs beyond noise (%s)" % (aid, name, ", ".join(f["beyond"])))
        if (ent.get("lift") or {}).get("b_different"):
            flagged.append("%s: lifts that render differently in B: %s" % (aid, ", ".join(ent["lift"]["b_different"])))
        wf = ent.get("window_draw_failures")
        if wf and wf["b_mean"] > wf["a_mean"]:
            flagged.append("%s: more draw failures in B's window (%g against %g)" % (aid, wf["b_mean"], wf["a_mean"]))
        if any(s != "ok" for s in ent["status"]["a"] + ent["status"]["b"]):
            flagged.append("%s: not measured in every run (A %s, B %s)" % (aid, ent["status"]["a"], ent["status"]["b"]))
    out["flagged"] = flagged
    out["improved"] = improved
    return out


def compare_frames(a_dirs, b_dirs, area_ids, out_dir=None):
    """Reads the runs' frames: every A-B pair, and the repeats within each
    build as the noise floor. Writes a difference image of the first A-B pair
    of each frame into out_dir/diffs."""
    def frames_of(run_dir):
        try:
            rep = json.loads((Path(run_dir) / "report.json").read_text())
        except (OSError, ValueError):
            return {}
        return {aid: {n: (f["path"], tuple(f.get("crop") or (0, 0))) for n, f in (a.get("frames") or {}).items() if f.get("ok")}
                for aid, a in rep.get("areas", {}).items() if a.get("status") == "ok"}
    fa = [frames_of(d) for d in a_dirs]
    fb = [frames_of(d) for d in b_dirs]
    cache = {}

    def load(p):
        if p not in cache:
            try:
                cache[p] = crop_image(read_ppm(p[0]), *p[1])
            except (OSError, ValueError):
                cache[p] = None
        return cache[p]
    out = {}
    for aid in area_ids:
        names = sorted({n for f in fa + fb for n in f.get(aid, {})})
        for name in names:
            pa = [f[aid][name] for f in fa if name in f.get(aid, {})]
            pb = [f[aid][name] for f in fb if name in f.get(aid, {})]
            ent = {"ab": [], "noise": []}
            for x in pa:
                for y in pb:
                    ia, ib = load(x), load(y)
                    if not (ia and ib):
                        continue
                    c = compare_images(ia, ib)
                    blocks = c.pop("blocks", None)
                    if "blocks" not in ent and blocks:
                        ent["blocks"] = blocks  # the first pair's block table
                    ent["ab"].append(c)
                    if out_dir and "diff" not in ent and "error" not in c:
                        d = Path(out_dir) / "diffs"
                        d.mkdir(parents=True, exist_ok=True)
                        target = d / ("%s-%s.ppm" % (aid, name))
                        write_ppm(target, diff_image(ia, ib))
                        ent["diff"] = str(target)
            for group in (pa, pb):
                for i in range(len(group)):
                    for j in range(i + 1, len(group)):
                        ia, ib = load(group[i]), load(group[j])
                        if ia and ib:
                            c = compare_images(ia, ib)
                            c.pop("blocks", None)
                            ent["noise"].append(c)
            out.setdefault(aid, {})[name] = ent
        cache.clear()  # a place's frames at a time: 6 MB each at 1080p
    return out


# --- text ----------------------------------------------------------------------------

def fmt(v, spec="%.1f"):
    return "-" if v is None else spec % v


def summary_text(report):
    """The run's report to read."""
    run = report.get("run", {})
    out = ["area check: %s" % report.get("dir", ""),
           "build %s (%s), sha256 %s" % (run.get("version") or "?", run.get("bbhost"), (run.get("bbhost_sha256") or "?")[:16]),
           "pinned to NUMA node %s; %s fps; pipeline cache %s; started %s" % (
               run.get("numa_node"), run.get("fps"), "seed's" if run.get("pipeline_cache") else "off", run.get("started_utc"))]
    for kind in ("perf", "capture"):
        p = report.get("passes", {}).get(kind)
        if p:
            out.append("%s pass: %s in %.0f s, world %s, tour %s%s%s" % (
                kind, p.get("stop_reason"), p.get("elapsed_s", 0), "reached" if p.get("world") else "NOT reached",
                "done" if p.get("tour_done") else "NOT done",
                (", rendering %dx%d" % tuple(p["rendering"])) if p.get("rendering") else "",
                ("; FATAL: " + p["fatal"][0]) if p.get("fatal") else ""))
            ti = p.get("title")
            if ti:
                out.append("  title: %d confirm presses in a menu (held %s ms), %d with none open; %s%s" % (
                    ti["pressed"], "/".join(str(h) for h in ti["held_ms"]) or "-", ti["refused"],
                    ("the game read the first at flip %d" % ti["first_read_flip"]) if ti.get("first_read_flip") is not None else
                    ("the game read none" if ti.get("traced") else "no pad trace in this build"),
                    ("; the world at %.1f s" % p["world"]["seconds"]) if p.get("world") else ""))
            files = p.get("build_files") or []
            if files:
                out.append("  written under %s/build: %s%s" % (kind, ", ".join(Path(f).name for f in files[:6]),
                                                              " and %d more" % (len(files) - 6) if len(files) > 6 else ""))
    out.append("")
    for aid, a in report.get("areas", {}).items():
        out.append("%-19s %s (%s): %s" % (aid, a.get("name"), a.get("block"), a.get("status")))
        pr = a.get("presence") or {}
        where = []
        if pr.get("settle_s") is not None:
            where.append("settled %.0f s%s" % (pr["settle_s"], " (counted from the loading screen's end)" if pr.get("loading_after_arrival") else ""))
        if pr.get("view_off_m") is not None:
            where.append("%.1f m from the view" % pr["view_off_m"])
        if pr.get("moved_m"):
            where.append("moved %.1f m across, %.1f m up or down" % tuple(pr["moved_m"]))
        if where:
            out.append("  where: " + "; ".join(where))
        w = a.get("window")
        if w:
            fm = w.get("frame_ms", {})
            out.append("  window %s s: %s fps; frame ms p50 %s p95 %s p99 %s max %s%s; over 33.3 ms %d" % (
                fmt(w.get("seconds"), "%.0f"), fmt(w.get("fps"), "%.2f"), fmt(fm.get("p50"), "%.2f"), fmt(fm.get("p95"), "%.2f"),
                fmt(fm.get("p99"), "%.2f"), fmt(fm.get("max"), "%.1f"), "" if w.get("exact_percentiles") else " (approximate)",
                w.get("over_33_3", 0)))
            out.append("  GPU busy %s ms/s (%s ms a flip); main loop work %s ms; CPU %s%%" % (
                fmt(dig(w, ("gpu_busy_ms_per_s", "mean")), "%.0f"), fmt(w.get("gpu_ms_per_flip"), "%.2f"),
                fmt(dig(w, ("main_loop_work_ms", "mean")), "%.2f"), fmt(w.get("cpu_pct"), "%.0f")))
            d = w.get("draws")
            if d:
                out.append("  draws %s/s: pixel shader lifted %s (%s), translated %d, fallback %d, none %d; draw failures %d%s" % (
                    fmt(d.get("per_second"), "%.0f"), d["lifted"], fmt((d.get("lifted_share") or 0) * 100, "%.1f%%"), d["translated"],
                    d["fallback"], d["none"], d["failures"],
                    (" (" + ", ".join("%s %d" % kv for kv in d["failure_reasons"].items()) + ")") if d.get("failure_reasons") else ""))
            dd = w.get("dispatches")
            if dd:
                out.append("  dispatches %s/s: compute shader lifted %d (%s), translated %d" % (
                    fmt(dd.get("per_second"), "%.0f"), dd["lifted"], fmt((dd.get("lifted_share") or 0) * 100, "%.1f%%"), dd["translated"]))
            out.append("  in the window: %d slow pipelines, %d stalls (worst %d ms), %d main-loop frames over 33 ms" % (
                w["slow_pipelines"]["count"], w["stalls"]["count"], w["stalls"]["max_ms"], w["long_frames"]["count"]))
        ar = a.get("arrival")
        if ar:
            t = a.get("travel", {})
            nps = ar.get("new_pixel_shaders", {})
            out.append("  arrival: travel %s s, loads %s; %d slow pipelines (%d ms, worst %d), %d stalls (worst %d ms), "
                       "%d long frames; draw failures %d" % (
                           fmt(t.get("seconds")), ", ".join("%.1f s" % v for v in ar.get("loads", [])) or "-",
                           ar["slow_pipelines"]["count"], ar["slow_pipelines"]["ms"], ar["slow_pipelines"]["max_ms"],
                           ar["stalls"]["count"], ar["stalls"]["max_ms"], ar["long_frames"]["count"], ar.get("draw_failures", 0)))
            if nps.get("lifted") or nps.get("translated"):
                reasons = "; ".join("%s x%d" % kv for kv in list(nps.get("reasons", {}).items())[:4])
                out.append("  pixel shaders first met here: %d lifted, %d translated%s" % (
                    nps.get("lifted", 0), nps.get("translated", 0), (" (" + reasons + ")") if reasons else ""))
            if ar.get("pipelines_failed"):
                out.append("  pipelines that failed to build: " + ", ".join(ar["pipelines_failed"][:8]))
        m = a.get("memory")
        if m and m.get("device_mib") is not None:
            def grew(key):
                v = m.get(key)
                return "" if v is None else " (%+d since the last place)" % v
            out.append("  memory at the end: device %d MiB%s, image heap %s MiB in %s blocks%s, allocated %s MiB" % (
                m["device_mib"], grew("device_growth_mib"), fmt(m.get("image_heap_mib"), "%d"), fmt(m.get("image_heap_blocks"), "%d"),
                grew("image_heap_growth_mib"), fmt(m.get("allocated_mib"), "%d")))
        fr = a.get("frames")
        if fr:
            out.append("  frames: " + ", ".join("%s %s" % (n, frame_note(f)) for n, f in sorted(fr.items())))
        lf = a.get("lift")
        if lf:
            tot = lf.get("totals", {})
            out.append("  lift checks on %d captures: %s" % (sum(tot.values()), ", ".join("%s %d" % kv for kv in sorted(tot.items())) or "none"))
            for why, n in (lf.get("rejection_reasons") or [])[:3]:
                out.append("    rejected x%d: %s" % (n, why[:100]))
        elif a.get("captures") is not None:
            c = a["captures"]
            out.append("  captures: %d written, %d rejected" % (len(c.get("written", [])), len(c.get("rejected", []))))
    if report.get("problems"):
        out.append("")
        out.extend("problem: " + p for p in report["problems"])
    return "\n".join(out) + "\n"


def frame_note(f):
    """'luma 61.2 (1920x1080)', with a band edge's flag."""
    if not f.get("ok"):
        return "missing"
    st = f.get("stats")
    if not st:
        return "-"
    out = "luma %.1f (%dx%d)%s" % (st["mean_luma"], st["width"], st["height"], " BLACK" if st["mean_luma"] < BLACK_LUMA else "")
    wt = f.get("water")
    if wt and not wt.get("missing"):
        out += " water std %.1f%s" % (wt["std"], "" if wt["ok"] else " NO WATER")
    for edge in (f.get("bands") or {}).values():
        if edge.get("flagged"):
            out += " BAND EDGE at %s=%d (%.0f -> %.0f)" % ("x" if edge["axis"] == "column" else "y", edge["at"], edge["from"], edge["to"])
    return out


def ab_text(ab):
    out = ["area check A/B", "A: %s (%s)" % (", ".join(str(d) for d in ab["a_runs"]), ", ".join(ab["a_version"]) or "?"),
           "B: %s (%s)" % (", ".join(str(d) for d in ab["b_runs"]), ", ".join(ab["b_version"]) or "?"), ""]
    for aid, e in ab["areas"].items():
        out.append("%s: A %s, B %s" % (aid, "/".join(str(s) for s in e["status"]["a"]), "/".join(str(s) for s in e["status"]["b"])))
        for group in ("perf", "arrival", "memory"):
            for label, d in e.get(group, {}).items():
                out.append("  %-22s A %-9s B %-9s %+8.3f%s  %s" % (
                    label, fmt(d["a_mean"], "%.3f"), fmt(d["b_mean"], "%.3f"), d["delta"],
                    (" (noise %.3f)" % d["noise"]) if "noise" in d else "", d.get("verdict", "")))
        if "lifted_share" in e:
            s = e["lifted_share"]
            out.append("  %-22s A %.1f%% B %.1f%%" % ("draws lifted", s["a_mean"] * 100, s["b_mean"] * 100))
        for name, f in (e.get("frames") or {}).items():
            ab_m = f.get("ab", {})
            out.append("  frame %-4s %-15s changed %s%% blurred %s%% max block %s levels%s" % (
                name, f["verdict"], fmt(ab_m.get("changed_pct")), fmt(ab_m.get("blurred_pct")), fmt(ab_m.get("max_block")),
                (" (noise %s%% / %s%% / %s)" % (fmt(f["noise"]["changed_pct"]), fmt(f["noise"]["blurred_pct"]), fmt(f["noise"]["max_block"])))
                if f.get("noise") else ""))
        if e.get("lift"):
            l = e["lift"]
            out.append("  lift A %s; B %s" % (l["a"], l["b"]))
            for ps, s in list(l["changed"].items())[:10]:
                out.append("    %s: %s -> %s" % (ps, s["a"], s["b"]))
    out.append("")
    out.append("flagged:" if ab["flagged"] else "nothing worse beyond the noise floor")
    out.extend("  " + f for f in ab["flagged"])
    if ab.get("improved"):
        out.append("better beyond the noise floor:")
        out.extend("  " + f for f in ab["improved"])
    return "\n".join(out) + "\n"


# --- checks (no GPU) ---------------------------------------------------------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_paths(config):
    """app0 and eboot from a test config's [paths] (relative paths from its folder)."""
    import tomllib
    data = tomllib.loads(Path(config).read_text())
    paths = data.get("paths", {})
    base = Path(config).resolve().parent

    def resolve(v):
        return str((base / v).resolve()) if v and not Path(v).is_absolute() else v
    return resolve(paths.get("app0")), resolve(paths.get("eboot"))


def check_areas(areas, app0):
    """Each place's lamp and view against the game's data: the ReturnPointParam
    row is there and in the place's block, the block's layout is there, a fog
    wall's view stands within 3 m of a map object (the wall it was taken from)
    and a standpoint within STAND_REACH of something the layout puts on the
    ground (an object, a character, a player start) - not out in the void, or
    in the block's own frame instead of the MSB's."""
    import bbparam
    import msb
    rows = dict(bbparam.load_table("ReturnPointParam", app0))
    results = []
    for a in areas:
        r = {"id": a.id, "problems": []}
        row = rows.get(a.return_point)
        if row is None:
            r["problems"].append("no ReturnPointParam row %d" % a.return_point)
        else:
            blk = "m%02d_%02d_00_00" % (row["areaNo"], row["blockNo"])
            r["lamp"] = {"row": a.return_point, "block": blk, "headstone_slot": row["warpChairNo"]}
            if blk != a.block:
                r["problems"].append("row %d is in %s, not %s" % (a.return_point, blk, a.block))
        path = Path(app0) / "dvdroot_ps4" / "map" / "mapstudio" / (a.block + ".msb.dcx")
        if a.chalice:
            # A chalice dungeon's layout is its map id's: mapstudio/m29_BB_RR_00/m29_BB_RR_VV.msb.dcx.
            m = a.chalice["map_id"]
            parts4 = (m >> 24 & 0xff, m >> 16 & 0xff, m >> 8 & 0xff, m & 0xff)
            path = (Path(app0) / "dvdroot_ps4" / "map" / "mapstudio" / ("m%02d_%02d_%02d_00" % parts4[:3]) /
                    ("m%02d_%02d_%02d_%02d.msb.dcx" % parts4))
        if not path.is_file():
            r["problems"].append("no layout %s" % path.name)
        elif a.fog or a.stand:
            parts = msb.parts(msb.load(str(path)))
            if a.fog:
                fx, fy, fz, _ = a.fog
                near = min(((p["pos"][0] - fx) ** 2 + (p["pos"][1] - fy) ** 2 + (p["pos"][2] - fz) ** 2, p["name"])
                           for p in parts if p["type"] == 1)
                r["fog_object"] = {"name": near[1], "distance_m": round(math.sqrt(near[0]), 3)}
                if near[0] > 9.0:
                    r["problems"].append("no map object within 3 m of the fog wall position (nearest %s at %.1f m)" % (near[1], math.sqrt(near[0])))
            if a.stand:
                sx, sy, sz, _ = a.stand
                near = min((((p["pos"][0] - sx) ** 2 + (p["pos"][1] - sy) ** 2 + (p["pos"][2] - sz) ** 2, p["name"])
                            for p in parts if p["type"] in (1, 2, 4)), default=(math.inf, None))
                r["stand_near"] = {"name": near[1], "distance_m": round(math.sqrt(near[0]), 3)}
                if near[0] > STAND_REACH ** 2:
                    r["problems"].append("nothing the layout places within %.0f m of the standpoint (nearest %s at %.1f m)" % (
                        STAND_REACH, near[1], math.sqrt(near[0])))
        results.append(r)
    return results


def check_note(c):
    """What a place's check found the view near: 'fog object o349000_0000 at 0.00 m'."""
    out = []
    if c.get("fog_object"):
        out.append("fog object %s at %.2f m" % (c["fog_object"]["name"], c["fog_object"]["distance_m"]))
    if c.get("stand_near"):
        out.append("standpoint %.2f m from %s" % (c["stand_near"]["distance_m"], c["stand_near"]["name"]))
    return "; ".join(out)


def tool_paths(bbhost):
    d = Path(bbhost).resolve().parent
    return {"gcnlift": d / "gcnlift", "drawreplay": d / "drawreplay"}


# --- running -------------------------------------------------------------------------

def build_probe(out_so):
    out_so.parent.mkdir(parents=True, exist_ok=True)
    cc = os.environ.get("CC", "cc")
    r = subprocess.run([cc, "-shared", "-fPIC", "-O2", "-Wall", "-I" + str(ROOT / "include"), "-o", str(out_so),
                        str(ROOT / "tools" / "mapval_plugin.c"), "-lm"], capture_output=True, text=True)
    if r.returncode != 0:
        raise ValueError("the probe did not build:\n" + r.stderr)


def prepare_pass(pass_dir, kind, areas, opts, paths):
    """Everything a pass needs, in its folder: the seed's copy with the probe,
    the config, the tour."""
    seed = Path(opts["seed"])
    pass_dir.mkdir(parents=True)
    # build/: where BBHOST_DUMP_FRAME, BBHOST_DUMP_AT_DRAW and other switches
    # write, relative to the game's folder - the pass's - and fail without it.
    for sub in ("cfg", "requests", "frames", "captures", "build"):
        (pass_dir / sub).mkdir()
    shutil.copytree(seed, pass_dir / "data", symlinks=False)
    copy = world_baseline.file_inventory(pass_dir / "data")
    if copy != opts["seed_files"]:
        raise ValueError("the seed's copy in %s differs from the seed" % (pass_dir / "data"))
    (pass_dir / "data" / "plugins").mkdir(exist_ok=True)
    shutil.copy2(opts["probe"], pass_dir / "data" / "plugins" / "mapval.so")
    toml = run_toml(paths["app0"], paths["eboot"], pass_dir / "data", opts["p2p_port"], opts["width"], opts["height"],
                    old_hunters=any(a.dlc for a in areas), plugins=opts.get("plugins", ()),
                    plugin_settings=opts.get("plugin_settings", ()))
    (pass_dir / "cfg" / "bbhost.toml").write_text(toml)
    if opts.get("options_file"):
        shutil.copy2(opts["options_file"], pass_dir / "cfg" / "bbhost-options.toml")
    (pass_dir / "tour.txt").write_text(tour(areas, opts, kind))
    settings = pass_settings(pass_dir, areas, opts, kind)
    argv = world_baseline.launch_argv([str(Path(opts["bbhost"]).resolve()), "--config", str(pass_dir / "cfg" / "bbhost.toml")],
                                      opts["numa_node"])
    plan = {"kind": kind, "argv": argv, "cwd": str(pass_dir), "settings": settings, "budget_s": pass_budget(areas, opts, kind),
            "estimate_s": estimate(areas, opts, kind), "fill_window": bool(opts.get("fill_window"))}
    (pass_dir / "pass-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


# What every game these harnesses start has unless its run says otherwise: the
# log and the reports they read (tooling is off by default since v0.2.38). The
# caller's environment may set these (BBHOST_TOOLING=0 measures with it off),
# and a run's own settings and its --env ones override both.
HARNESS_DEFAULTS = {"BBHOST_TOOLING": "1"}


def game_env(settings, environ=None):
    """The game's environment for one run: the caller's (`environ`, the
    process's by default) without its BBHOST_ and GCN2SPV_ variables - a run's
    settings are its own, not whatever the shell that started the harness
    carries - then the harness's defaults (HARNESS_DEFAULTS, which the caller's
    environment may set), then the run's own settings, --env's among them."""
    environ = os.environ if environ is None else environ
    env = {k: v for k, v in environ.items() if not k.startswith(("BBHOST_", "GCN2SPV_"))}
    env.update({k: environ.get(k, v) for k, v in HARNESS_DEFAULTS.items()})
    env.update(settings)
    env["SDL_AUDIO_DRIVER"] = "dummy"  # a test run makes no sound on the machine it runs on
    return env


def title_tap(requests, n, hold_ms=None):
    """The n-th press of the menus' confirm button on the way through the
    title, as a request file the host carries out on a flip (after the probe's
    numbered ones, which sort first) - written beside and renamed into place,
    as the probe writes its own, so the host never reads half of one. hold_ms:
    how long it is held (the host's 200 ms when None)."""
    tmp = requests / ("title-%03d.tmp" % n)
    tmp.write_text("menutap confirm%s\n" % (" %d" % hold_ms if hold_ms else ""))
    os.replace(tmp, requests / ("title-%03d.req" % n))


WINDOW_UP = re.compile(r"^\[bbhost\] window (\d+)x(\d+)$")


def fill_window(display, say):
    """Size the game's window to the X screen, at its top-left (xdotool): what a window manager does for a borderless
    window on a player's desktop. Best effort - the run goes on without it."""
    env = dict(os.environ, DISPLAY=display)
    try:
        geo = subprocess.run(["xdotool", "getdisplaygeometry"], env=env, capture_output=True, text=True, timeout=10).stdout.split()
        ids = subprocess.run(["xdotool", "search", "--name", "Bloodborne"], env=env, capture_output=True, text=True, timeout=10).stdout.split()
        if len(geo) != 2 or not ids:
            say("the window was not filled (screen %s, windows %s)" % (geo, ids))
            return
        subprocess.run(["xdotool", "windowmove", ids[-1], "0", "0", "windowsize", ids[-1], geo[0], geo[1]], env=env, timeout=10)
        say("the window filled the %sx%s screen" % (geo[0], geo[1]))
    except (OSError, subprocess.SubprocessError) as exc:
        say("the window was not filled: %s" % exc)


def launch(pass_dir, plan, say):
    """Runs the game until the tour is done (or it dies, or the budget is out),
    with its log in run.log. Until the world's first frame it presses confirm
    in the title's menus (TITLE_TAP_EVERY_S), each press held
    TITLE_TAP_SEARCH_MS until the game has read one."""
    env = game_env(plan["settings"])
    requests = Path(plan["settings"]["BBHOST_TEST_REQUESTS"])
    started = time.monotonic()
    deadline = started + plan["budget_s"]
    world_deadline = started + 300
    next_tap, taps = started + TITLE_TAP_FIRST_S, 0
    stop_reason, term_at, pending = None, None, b""
    world = done = read_one = False
    with (pass_dir / "run.log").open("wb") as log:
        with subprocess.Popen(plan["argv"], cwd=pass_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              start_new_session=True) as proc:
            sel = selectors.DefaultSelector()
            sel.register(proc.stdout, selectors.EVENT_READ)
            try:
                while sel.get_map():
                    now = time.monotonic()
                    if stop_reason is None and now > deadline:
                        stop_reason = "out of time"
                    if stop_reason is None and not world and now > world_deadline:
                        stop_reason = "the world was not reached"
                    if not world and stop_reason is None and now >= next_tap:
                        taps += 1
                        title_tap(requests, taps, None if read_one else TITLE_TAP_SEARCH_MS)
                        next_tap = now + TITLE_TAP_EVERY_S
                    if stop_reason and term_at is None:
                        proc.send_signal(signal.SIGTERM)
                        term_at = now
                    if term_at is not None and now - term_at > 15 and proc.poll() is None:
                        proc.kill()
                    if term_at is not None and now - term_at > 30:
                        break  # something else holds the pipe open; the game is gone
                    for key, _ in sel.select(timeout=0.25):
                        chunk = os.read(key.fd, 65536)
                        if not chunk:
                            sel.unregister(key.fileobj)
                            continue
                        log.write(chunk)
                        pending += chunk
                        while b"\n" in pending:
                            raw, pending = pending.split(b"\n", 1)
                            line = raw.decode(errors="replace")
                            if not world and WORLD.search(line):
                                world = True
                                say("world reached")
                            if plan.get("fill_window") and WINDOW_UP.match(line):
                                fill_window(plan["settings"]["DISPLAY"], say)
                            if not read_one:
                                m = PAD_READ.search(line)
                                if m and int(m.group(2), 16):
                                    read_one = True
                                    say("the game read a press at flip %s" % m.group(3))
                            m = MARK.search(line)
                            if m:
                                say("%s: %s" % (m.group(1), m.group(2)))
                            m = TRAVEL_FAILED.search(line)
                            if m:
                                say("%s: travel failed" % m.group(1))
                            if TOUR_DONE.search(line) and not done:
                                done = True
                                stop_reason = stop_reason or "tour done"
                            if stop_reason is None and FATAL.search(line):
                                stop_reason = "the game died: " + line.strip()[:160]
                    log.flush()
                rc = proc.wait(timeout=30)
            except BaseException:
                proc.kill()
                proc.wait()
                raise
            finally:
                sel.close()
    return {"returncode": rc, "stop_reason": stop_reason or "the game exited", "elapsed_s": round(time.monotonic() - started, 1)}


def verify_lifts(pass_dir, areas, opts, say):
    """tools/lift_verify.py over each place's captures: lifted against
    translated, byte for byte (drawreplay; this needs the GPU)."""
    tools = tool_paths(opts["bbhost"])
    out = {}
    for a in areas:
        cap = pass_dir / "captures" / a.id
        if not cap.is_dir() or not any((p / "manifest.json").is_file() for p in cap.iterdir()):
            continue
        dest = pass_dir / "lift" / a.id
        argv = [sys.executable, str(ROOT / "tools" / "lift_verify.py"), str(cap), "--out", str(dest),
                "--gcnlift", str(tools["gcnlift"]), "--drawreplay", str(tools["drawreplay"])]
        if not opts["keep_captures"]:
            argv.append("--delete-verified")
        say("%s: checking the lifts of its captures" % a.id)
        r = subprocess.run(argv, capture_output=True, text=True)
        (dest.parent).mkdir(parents=True, exist_ok=True)
        (pass_dir / "lift" / (a.id + ".txt")).write_text(r.stdout + r.stderr)
        try:
            s = json.loads((dest / "summary.json").read_text())
        except (OSError, ValueError):
            s = {"error": (r.stderr or r.stdout).strip().splitlines()[-1:] or ["no summary"]}
        out[a.id] = s
    return out


def build_files(pass_dir, limit=200):
    """What the game wrote under the pass's build/ (frame dumps a --env switch
    asked for, render-target dumps, shader listings), relative to the pass."""
    root = pass_dir / "build"
    if not root.is_dir():
        return []
    found = sorted(str(p.relative_to(pass_dir)) for p in root.rglob("*") if p.is_file())
    return found[:limit]


def finish_pass(pass_dir, areas, kind, launched, opts):
    lines = (pass_dir / "run.log").read_text(errors="replace").splitlines() if (pass_dir / "run.log").is_file() else []
    rep = pass_report(lines, areas, kind)
    rep.update(launched or {})
    rep["build_files"] = build_files(pass_dir)
    if not opts.get("keep_data"):
        shutil.rmtree(pass_dir / "data", ignore_errors=True)
    return rep


def merge(perf, capture, lifts, areas):
    """The places' report from the two passes: the perf pass's numbers, the
    capture pass's captures and lift results."""
    out = {}
    for a in areas:
        ent = dict((perf or {}).get("areas", {}).get(a.id) or {"id": a.id, "name": a.name, "block": a.block, "status": "not run"})
        for name, f in (ent.get("frames") or {}).items():
            if f.get("ok") and Path(f["path"]).is_file():
                try:
                    img = crop_image(read_ppm(f["path"]), *(f.get("crop") or (0, 0)))
                    f["stats"] = image_stats(img)
                    f["bands"] = band_edges(img)
                    if name in a.water:
                        f["water"] = water_stats(img, a.water[name])
                except (OSError, ValueError) as exc:
                    f["error"] = str(exc)
        if a.water and ent.get("status") == "ok":
            # Each frame the place says shows water must be there: one the tour did not dump is a failure too.
            for name in a.water:
                if name not in (ent.get("frames") or {}):
                    ent.setdefault("frames", {})[name] = {"ok": False, "water": {"region": a.water[name], "ok": False, "missing": True}}
        if capture:
            c = capture.get("areas", {}).get(a.id) or {}
            ent["capture_pass"] = {"status": c.get("status"), "arrival": c.get("arrival")}
            ent["captures"] = c.get("captures")
            if lifts and a.id in lifts:
                s = lifts[a.id]
                ent["lift"] = {"totals": s.get("totals", {}), "rejection_reasons": s.get("rejection_reasons", []),
                               "rows": [{k: r.get(k) for k in ("name", "status", "detail", "pipeline")} for r in s.get("rows", [])],
                               "error": s.get("error")}
        out[a.id] = ent
    return out


def problems_of(report):
    out = []
    for kind, p in report.get("passes", {}).items():
        if p.get("fatal"):
            out.append("%s pass: the game died (%s)" % (kind, p["fatal"][0][:120]))
        if not p.get("tour_done"):
            out.append("%s pass: the tour did not finish (%s)" % (kind, p.get("stop_reason")))
        size = report.get("run", {}).get("size")
        if size and p.get("rendering") and list(p["rendering"]) != list(size) and not p.get("render_scaled"):
            out.append("%s pass: rendered at %dx%d, not the %dx%d asked for" % (kind, p["rendering"][0], p["rendering"][1], size[0], size[1]))
    for aid, a in report.get("areas", {}).items():
        if a.get("status") != "ok":
            out.append("%s: %s" % (aid, a.get("status")))
        cp = a.get("capture_pass")
        if cp and cp.get("status") != "ok":
            out.append("%s: %s in the capture pass" % (aid, cp.get("status")))
        tot = (a.get("lift") or {}).get("totals", {})
        if tot.get("different") or tot.get("invalid"):
            out.append("%s: %d lifted shaders render differently, %d invalid" % (aid, tot.get("different", 0), tot.get("invalid", 0)))
        # A settle cut to less than half by a loading screen still up at the
        # arrival (an older probe declared a lamp travel done under it).
        settle = report.get("run", {}).get("settle_s")
        pr = a.get("presence") or {}
        if a.get("status") == "ok" and settle and pr.get("settle_s") is not None and pr["settle_s"] < settle / 2:
            out.append("%s: settled %.0f s of the %.0f asked: the loading screen was still up at the arrival" % (aid, pr["settle_s"], settle))
        for name, f in sorted((a.get("frames") or {}).items()):
            wt = f.get("water")
            if wt and not wt.get("ok"):
                if wt.get("missing"):
                    out.append("%s: frame %s, which the water check needs, was not dumped" % (aid, name))
                else:
                    out.append("%s: frame %s shows no water - the %s region's luma std %.1f under %.0f (mean %.1f, detail %.2f)" % (
                        aid, name, wt["region"], wt["std"], WATER_MIN_STD, wt["mean"], wt["detail"]))
            if f.get("stats") and f["stats"]["mean_luma"] < BLACK_LUMA:
                out.append("%s: frame %s is black (luma %.1f)" % (aid, name, f["stats"]["mean_luma"]))
            for edge in (f.get("bands") or {}).values():
                if edge.get("flagged"):
                    out.append("%s: frame %s has a band edge at %s=%d (luma %.0f -> %.0f, %d of %d slabs)" % (
                        aid, name, "x" if edge["axis"] == "column" else "y", edge["at"], edge["from"], edge["to"], edge["agree"], edge["slabs"]))
    return out


def resolve_options(args):
    """The run's options from the command line, checked; raises ValueError."""
    areas = pick_areas(args.areas)
    if args.config:
        app0, eboot = read_paths(args.config)
    else:
        app0, eboot = None, None
    app0 = args.app0 or app0
    eboot = args.eboot or eboot
    if not app0 or not (Path(app0) / "dvdroot_ps4").is_dir():
        raise ValueError("the game folder (--app0, or [paths] app0 in --config) has no dvdroot_ps4: %s" % app0)
    if not eboot or not Path(eboot).is_file():
        raise ValueError("no eboot (--eboot, or [paths] eboot in --config): %s" % eboot)
    seed = Path(args.seed).resolve()
    if not (seed / "saves").is_dir():
        raise ValueError("the seed %s has no saves/ folder (a data folder holding a character in the world)" % seed)
    numa = args.numa_node
    if numa == "auto":
        numa = auto_numa_node() if shutil.which("numactl") else None
    elif numa == "none":
        numa = None
    else:
        numa = int(numa)
        if not shutil.which("numactl"):
            raise ValueError("--numa-node needs numactl")
    opts = dict(DEFAULTS)
    opts.update({"settle": args.settle, "settle_flips": args.settle_flips, "measure": args.measure, "dumps": args.dumps,
                 "quiet": args.quiet, "start": args.start,
                 "fps": args.fps, "captures": args.captures, "capture_window": args.capture_window,
                 "pipeline_cache": args.pipeline_cache == "seed", "p2p_port": args.p2p_port, "width": args.width,
                 "height": args.height, "env": args.env, "keep_data": args.keep_data, "keep_captures": args.keep_captures,
                 "numa_node": numa, "seed": str(seed), "f12_looks": args.f12_looks})
    for name in args.plugin:
        if not re.fullmatch(r"[a-z0-9_]+", name):
            raise ValueError("--plugin takes a plugin's name (letters, digits, _): %r" % name)
    opts["plugins"] = list(args.plugin)
    opts["plugin_settings"] = [plugin_setting(t) for t in args.plugin_set]
    if args.display:
        if not re.fullmatch(r":[0-9]+", args.display) or args.display == ":0":
            raise ValueError("--display takes a private X display such as :91 (never :0)")
        opts["display"] = args.display
    if args.options:
        if not Path(args.options).is_file():
            raise ValueError("--options: no such file: %s" % args.options)
        opts["options_file"] = str(Path(args.options).resolve())
        # A borderless or fullscreen window fills the screen on a player's desktop - the window manager sizes it. A
        # private Xvfb has none, so the run does (launch, fill_window): the present's scaling as the player has it.
        if opts.get("display") and re.search(r'^\s*window_mode\s*=\s*"(Borderless|Fullscreen)"', Path(args.options).read_text(), re.M):
            opts["fill_window"] = True
    if opts["measure"] < 5 or opts["settle"] < 0 or opts["dumps"] < 0 or opts["dumps"] > 8 or opts["captures"] < 0:
        raise ValueError("--measure must be 5 s or more, --settle and --captures not negative, --dumps 0-8")
    return areas, {"app0": str(Path(app0).resolve()), "eboot": str(Path(eboot).resolve())}, opts


def start_out(out):
    """A new output folder, or one a dry run left (which a real run replaces).
    No whitespace in it: the probe's requests to the host are space-separated."""
    out = Path(out).resolve()
    if any(c.isspace() for c in str(out)):
        raise ValueError("--out must not contain whitespace: %s" % out)
    if out.exists():
        if (out / "dry-run.json").is_file() and not (out / "report.json").exists():
            shutil.rmtree(out)
        elif any(out.iterdir()):
            raise ValueError("%s exists: give a new --out" % out)
    out.mkdir(parents=True, exist_ok=True)
    return out


def do_run(args, bbhost=None, out=None, captures=True, say=print):
    """One build: the perf pass, the capture pass and its lift checks, the
    report. With --dry-run, everything up to starting the game."""
    areas, paths, opts = resolve_options(args)
    opts["bbhost"] = str(Path(bbhost or args.bbhost).resolve())
    out = start_out(out or args.out)
    seed = Path(opts["seed"])
    if out.is_relative_to(seed) or seed.is_relative_to(out):
        raise ValueError("--out and the seed must not contain each other")
    problems = []
    if not os.access(opts["bbhost"], os.X_OK):
        problems.append("%s is not an executable" % opts["bbhost"])
    eboot_sha = sha256_file(paths["eboot"])
    if eboot_sha != EBOOT_109_SHA256:
        problems.append("the eboot is not the 1.09 build (sha256 %s): the probe and the warps need it" % eboot_sha)
    do_captures = captures and opts["captures"] > 0
    if do_captures:
        for name, p in tool_paths(opts["bbhost"]).items():
            if not os.access(p, os.X_OK):
                problems.append("no %s beside the build (%s): the lift checks need it (or --captures 0)" % (name, p))
    if problems:
        raise ValueError("; ".join(problems))
    say("area check: %d places, %s" % (len(areas), ", ".join(a.id for a in areas)))
    opts["seed_files"] = world_baseline.file_inventory(seed)
    opts["probe"] = out / "probe" / "mapval.so"
    build_probe(opts["probe"])
    kinds = ["perf"] + (["capture"] if do_captures else [])
    plans = {k: prepare_pass(out / k, k, areas, opts, paths) for k in kinds}
    checks = check_areas(areas, paths["app0"])
    plan = {"schema": SCHEMA + "-plan", "areas": [a.as_dict() for a in areas], "area_checks": checks,
            "options": {k: v for k, v in opts.items() if k not in ("seed_files", "probe")}, "paths": paths,
            "bbhost_sha256": world_baseline.digest(Path(opts["bbhost"])), "passes": plans}
    (out / "plan.json").write_text(json.dumps(plan, indent=2, default=str) + "\n")
    bad = [c for c in checks if c["problems"]]
    for c in checks:
        extra = ("; " + check_note(c)) if check_note(c) else ""
        say("  %-19s lamp %s%s%s" % (c["id"], (c.get("lamp") or {}).get("row", "?"), extra,
                                      ("; PROBLEM: " + "; ".join(c["problems"])) if c["problems"] else ""))
    for k, p in plans.items():
        say("%s pass: about %.0f min (at most %.0f), %s" % (k, p["estimate_s"] / 60, p["budget_s"] / 60, " ".join(p["argv"])))
    if args.dry_run:
        for k in kinds:  # the copies were checked; a dry run leaves no 400 MB behind
            shutil.rmtree(out / k / "data", ignore_errors=True)
        (out / "dry-run.json").write_text(json.dumps({"ok": not bad, "area_problems": bad}, indent=2) + "\n")
        say("dry run: %s; plan in %s" % ("ready" if not bad else "PROBLEMS with %d places" % len(bad), out / "plan.json"))
        return 0 if not bad else 1
    if bad:
        raise ValueError("places with problems: " + "; ".join("%s: %s" % (c["id"], ", ".join(c["problems"])) for c in bad))
    report = {"schema": SCHEMA, "version": 1, "dir": str(out), "run": {
        "bbhost": opts["bbhost"], "bbhost_sha256": plan["bbhost_sha256"], "numa_node": opts["numa_node"], "fps": opts["fps"],
        "pipeline_cache": opts["pipeline_cache"], "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(), "load_before": os.getloadavg() if hasattr(os, "getloadavg") else None,
        "settle_s": opts["settle"], "measure_s": opts["measure"], "size": [opts["width"], opts["height"]]}, "passes": {}}
    passes, lifts = {}, None
    for k in kinds:
        t0 = time.monotonic()

        def say_t(msg, k=k, t0=t0):
            say("[%s %4.0f s] %s" % (k, time.monotonic() - t0, msg))
        say_t("starting (%s)" % (out / k))
        launched = launch(out / k, plans[k], say_t)
        passes[k] = finish_pass(out / k, areas, k, launched, opts)
        report["passes"][k] = {x: passes[k].get(x) for x in ("stop_reason", "returncode", "elapsed_s", "world", "tour_done", "fatal", "version",
                                                             "rendering", "render_scaled", "build_files", "title")}
        say_t("%s after %.0f s" % (launched["stop_reason"], launched["elapsed_s"]))
        if k == "capture":
            lifts = verify_lifts(out / k, areas, opts, say_t)
    report["run"]["version"] = (passes.get("perf") or {}).get("version")
    report["run"]["load_after"] = os.getloadavg() if hasattr(os, "getloadavg") else None
    report["run"]["seed_unchanged"] = world_baseline.file_inventory(seed) == opts["seed_files"]
    report["areas"] = merge(passes.get("perf"), passes.get("capture"), lifts, areas)
    report["problems"] = problems_of(report)
    if not report["run"]["seed_unchanged"]:
        report["problems"].append("the seed changed during the run")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    text = summary_text(report)
    (out / "summary.txt").write_text(text)
    say(text)
    return 1 if report["problems"] else 0


def do_report(args):
    """The report again from a run's logs (after a change to this script)."""
    run = Path(args.run).resolve()
    plan = json.loads((run / "plan.json").read_text())
    areas = []
    for entry in plan["areas"]:
        if entry["id"] not in AREA_BY_ID:
            continue
        # The water check as the run's own plan had it: a run from before it (or of a place an id named differently
        # then - moonside-lake was the balcony's doorway until 11-10) is not held to it.
        a = copy.copy(AREA_BY_ID[entry["id"]])
        a.water = dict(entry.get("water") or {})
        areas.append(a)
    old = {}
    if (run / "report.json").is_file():
        old = json.loads((run / "report.json").read_text())
    passes = {}
    for k in ("perf", "capture"):
        if (run / k / "run.log").is_file():
            passes[k] = pass_report((run / k / "run.log").read_text(errors="replace").splitlines(), areas, k)
            passes[k].update({x: (old.get("passes", {}).get(k) or {}).get(x) for x in ("stop_reason", "returncode", "elapsed_s")})
            passes[k]["build_files"] = build_files(run / k)
    lifts = {}
    for a in areas:
        p = run / "capture" / "lift" / a.id / "summary.json"
        if p.is_file():
            lifts[a.id] = json.loads(p.read_text())
    report = {"schema": SCHEMA, "version": 1, "dir": str(run), "run": old.get("run", {}), "passes": {
        k: {x: v.get(x) for x in ("stop_reason", "returncode", "elapsed_s", "world", "tour_done", "fatal", "version", "rendering",
                                  "build_files", "title")}
        for k, v in passes.items()}}
    report["areas"] = merge(passes.get("perf"), passes.get("capture"), lifts, areas)
    report["problems"] = problems_of(report)
    (run / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    text = summary_text(report)
    (run / "summary.txt").write_text(text)
    print(text)
    return 1 if report["problems"] else 0


def load_report(run):
    rep = json.loads((Path(run) / "report.json").read_text())
    rep["dir"] = str(Path(run).resolve())
    return rep


def do_compare(a_dirs, b_dirs, out, say=print):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    a = [load_report(d) for d in a_dirs]
    b = [load_report(d) for d in b_dirs]
    ids = list(dict.fromkeys(k for r in a + b for k in r.get("areas", {})))
    frames = compare_frames(a_dirs, b_dirs, ids, out)
    ab = compare_reports(a, b, frames)
    (out / "ab.json").write_text(json.dumps(ab, indent=2) + "\n")
    text = ab_text(ab)
    (out / "ab.txt").write_text(text)
    say(text)
    return 1 if ab["flagged"] else 0


def do_ab(args):
    """A and B alternately, --rounds rounds; captures in the first round."""
    out = start_out(args.out)
    rounds = max(1, args.rounds)
    a_dirs, b_dirs = [], []
    status = 0
    for r in range(1, rounds + 1):
        for arm, binary, dirs in (("a", args.a, a_dirs), ("b", args.b, b_dirs)):
            d = out / ("%s%d" % (arm, r))
            print("=== %s round %d: %s" % (arm.upper(), r, binary), flush=True)
            rc = do_run(args, bbhost=binary, out=d, captures=(r == 1), say=lambda m: print(m, flush=True))
            status |= rc
            dirs.append(d)
        if args.dry_run:
            return status
    return do_compare(a_dirs, b_dirs, out) | status


def do_areas(args):
    areas = pick_areas(args.areas)
    for a in areas:
        v = a.view()
        print("%-19s %s, %s (0x%s), lamp %d%s%s" % (a.id, a.name, a.block, a.block_hex(), a.return_point,
                                                    (", view %.2f %.2f %.2f yaw %.3f" % v) if v else "", ", The Old Hunters" if a.dlc else ""))
    if args.app0:
        bad = 0
        for c in check_areas(areas, args.app0):
            bad += bool(c["problems"])
            print("  %-19s %s" % (c["id"], "; ".join(c["problems"]) or ("ok" + (" (%s)" % check_note(c) if check_note(c) else ""))))
        return 1 if bad else 0
    return 0


def add_run_options(p):
    p.add_argument("--config", help="a test config: its [paths] app0 and eboot are used (nothing else of it)")
    p.add_argument("--app0", help="the game folder (the one that contains dvdroot_ps4)")
    p.add_argument("--eboot", help="the 1.09 eboot")
    p.add_argument("--seed", required=True, help="the data folder to copy for each pass (its saves/ hold the character)")
    p.add_argument("--out", required=True, help="a new folder for the run")
    p.add_argument("--areas", default="all", help="comma list of places (ids or prefixes), in order; default all")
    p.add_argument("--settle", type=float, default=DEFAULTS["settle"], help="seconds at a place before the window")
    p.add_argument("--settle-flips", type=int, default=DEFAULTS["settle_flips"],
                   help="frames past the loading screen's end before the window as well (0: seconds only)")
    p.add_argument("--measure", type=float, default=DEFAULTS["measure"], help="seconds of the window")
    p.add_argument("--dumps", type=int, default=DEFAULTS["dumps"], help="frames dumped after the window, 2 s apart")
    p.add_argument("--captures", type=int, default=DEFAULTS["captures"],
                   help="pixel shaders captured at each place for the lift checks; 0: no capture pass")
    p.add_argument("--capture-window", type=float, default=DEFAULTS["capture_window"], help="seconds the captures may take at a place")
    p.add_argument("--quiet", type=float, default=QUIET_RADIUS, help="metres around the view whose enemies are switched off; 0: none")
    p.add_argument("--start", type=float, default=DEFAULTS["start"], help="seconds in the world before the first travel")
    p.add_argument("--fps", type=int, default=DEFAULTS["fps"], choices=(0, 30, 60, 90, 120, 150, 180, 240, 360, 480, 960),
                   help="the game's frame rate (BBHOST_GAME_FPS; 0 Display-Limited: the display's refresh rate, 60 headless)")
    p.add_argument("--pipeline-cache", choices=("seed", "off"), default="seed",
                   help="seed: the seed's shader caches and stage manifest, as a player's after an update (default); "
                        "off: BBHOST_PIPELINE_CACHE=0, every shader compiled when first met")
    p.add_argument("--numa-node", default="auto",
                   help="pin the game to this NUMA node (numactl); auto: when numactl exists, the node an outer numactl or "
                        "taskset confined this harness to, node 0 when it may run anywhere, none when it was confined to part "
                        "of a node or to several; none: the affinity as given")
    p.add_argument("--p2p-port", type=int, default=9446, help="the run's own P2P port (never the one a player's game uses)")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--env", action="append", default=[], metavar="BBHOST_NAME=VALUE", help="another setting for the game (repeatable)")
    p.add_argument("--display", metavar=":N",
                   help="run the game in a window on this X display (a private Xvfb, never a player's), not headless: the "
                        "swapchain, the present's scaling and the window's size as a player has them; the frame dumps are "
                        "still the display buffers'")
    p.add_argument("--options", metavar="FILE",
                   help="the game's settings to start from (a bbhost-options.toml, as the in-game PC menus write it), copied "
                        "into each pass's own config folder; default: none, the defaults")
    p.add_argument("--plugin", action="append", default=[], metavar="NAME",
                   help="a plugin turned on in the run's config (repeatable): one beside the build's bbhost (its plugins/) "
                        "or in the seed's")
    p.add_argument("--plugin-set", action="append", default=[], metavar="PLUGIN.KEY=VALUE",
                   help="a plugin's setting in the run's config (repeatable): [PLUGIN] KEY = VALUE, as the plugin reads it "
                        "with config(\"PLUGIN.KEY\")")
    p.add_argument("--keep-data", action="store_true", help="keep each pass's copy of the seed")
    p.add_argument("--f12-looks", action="store_true",
                   help="take an F12 at each extra view that asks for one (with --env BBHOST_F12_TEXTURES=1 for its textures)")
    p.add_argument("--keep-captures", action="store_true", help="keep captures whose lift was shown identical (~50 MB each)")
    p.add_argument("--dry-run", action="store_true", help="check and prepare everything, start nothing")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="one build")
    p.add_argument("--bbhost", required=True, help="the build's bbhost (gcnlift and drawreplay beside it)")
    add_run_options(p)
    p = sub.add_parser("ab", help="two builds, alternately, then compared")
    p.add_argument("--a", required=True, help="build A's bbhost")
    p.add_argument("--b", required=True, help="build B's bbhost")
    p.add_argument("--rounds", type=int, default=2, help="runs of each build (2+: a noise floor)")
    add_run_options(p)
    p = sub.add_parser("compare", help="compare finished runs")
    p.add_argument("--a", nargs="+", required=True, help="build A's run folders")
    p.add_argument("--b", nargs="+", required=True, help="build B's run folders")
    p.add_argument("--out", required=True)
    p = sub.add_parser("report", help="a run's report again from its logs")
    p.add_argument("run")
    p = sub.add_parser("areas", help="list the places (and check them against the game's data)")
    p.add_argument("--app0")
    p.add_argument("--areas", default="all")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "run":
            return do_run(args)
        if args.cmd == "ab":
            return do_ab(args)
        if args.cmd == "compare":
            return do_compare(args.a, args.b, args.out)
        if args.cmd == "report":
            return do_report(args)
        return do_areas(args)
    except (ValueError, OSError, KeyError) as exc:
        print("area_check: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
