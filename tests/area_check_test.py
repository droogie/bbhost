"""tools/area_check.py's pure parts: the tours, the log's reading (lines made
with the host's own format strings), the window statistics, the frame
comparison and the A/B verdicts. No game, no GPU."""

import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import textwrap
import types
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location("area_check", Path(__file__).resolve().parents[1] / "tools/area_check.py")
ac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ac)


# The host's lines, with the format strings they are printed with.
def frames_line(fps=60, intervals=None, gpu_busy=420, work=8.1):
    iv = intervals or [1000.0 / fps] * fps
    n = len(iv)
    s = sorted(iv)
    return ("[bbhost] frames: %.2f s: %d flips (%.1f/s), displayed %.1f/s, interval avg %.1f p95 %.1f max %.1f ms, %d over 16.7, "
            "%d over 33.3; cpu %.0f%%:%s; main loop waited %.0f ms, slept %.0f ms, file I/O %.0f ms%s%s") % (
        sum(iv) / 1000.0, n, n / (sum(iv) / 1000.0), n / (sum(iv) / 1000.0), sum(iv) / n, s[int(0.95 * n)], s[-1],
        sum(1 for v in iv if v > 17.5), sum(1 for v in iv if v > 34.5), 250, " main:101 90% bb-cp0:102 60%", 100, 500, 0,
        "; main loop work avg %.1f p95 %.1f max %.1f ms, %d over 16.7" % (work, work + 1, work + 3, 0),
        "; gpu busy %.0f ms/s (%.0f%%)" % (gpu_busy, gpu_busy / 10.0))


def detail_lines(intervals, draws=(6000, 2500, 400, 100), failures=None):
    failures = failures or {}
    why = ""
    for k, v in failures.items():
        why += (" (" if not why else ", ") + "%s %d" % (k, v)
    if why:
        why += ")"
    out = ["[bbhost] frame detail: draws %d: pixel shader lifted %d, translated %d, fallback %d, none %d; draw failures %d%s" % (
        sum(draws), draws[0], draws[1], draws[2], draws[3], sum(failures.values()), why)]
    for at in range(0, len(intervals), 100):
        out.append("[bbhost] frame intervals ms:" + "".join(" %.2f" % v for v in intervals[at:at + 100]))
    return out


def second(intervals, **kw):
    return [frames_line(intervals=intervals, **{k: v for k, v in kw.items() if k in ("gpu_busy", "work")})] + \
        detail_lines(intervals, **{k: v for k, v in kw.items() if k in ("draws", "failures")})


def mapval(fmt, *args):
    """A probe line as bbhost logs a plugin's."""
    return "[bbhost] plugin: " + (fmt % args)


def mark(area, name, t, block, at, hp=None, loading=0):
    """A mark line; `hp` given: as a probe that logs HP and the loading screen prints it."""
    line = "mapval mark %s %.3f %s %.3f %.3f %.3f yaw %.3f" % (area.id + ":" + name, t, block, at[0], at[1], at[2], 0.5)
    if hp is not None:
        line += " hp %d loading %d" % (hp, loading)
    return mapval("%s", line)


def area_lines(area, t, block, window_intervals, view=None, settle_events=(), dump_dir="frames", kind="perf", captures=(),
               window_events=(), at=None, hp=None):
    """A place's lines as the probe and the host print them. The player stands
    at the view, or where the travel put it."""
    at = at or (view[:3] if view else (1.0, 2.0, 3.0))
    out = [mapval("mapval step %d travel %s %.3f return point %d block %s -> %s", 1, area.id, t, area.return_point, block, "queued"),
           "[bbhost] loading: begins, flip 1000", "[bbhost] loading: %.2f s (flips %d-%d, %d of them not shown)" % (3.25, 1000, 1200, 10),
           mapval("mapval travel-done %s %.3f %s %.3f %.3f %.3f after %.1f s", area.id, t + 6, block, 1.0, 2.0, 3.0, 6.0)]
    if view:
        out.append(mapval("mapval step %d warp %s %.3f target %.3f %.3f %.3f yaw %.3f -> %s", 2, area.id + ":view", t + 6, *view[:3], view[3], "queued"))
        out.append(mapval("mapval at %s %.3f %s %.3f %.3f %.3f yaw %.3f", area.id + ":view", t + 7.5, block, view[0], view[1], view[2], view[3]))
    out.append(mapval("mapval quiet %.3f %d enemies within %.0f m switched off, %d other characters left", t + 8, 3, 40.0, 1))
    out.append(mapval("mapval camera %.3f %s", t + 8, "reset"))
    out.append(mark(area, "arrived", t + 8, block, at, hp))
    out.extend(second([16.67] * 60))  # a settle second
    out.extend(settle_events)
    if kind == "perf":
        out.append(mark(area, "measure", t + 23, block, at, hp))
        for k, iv in enumerate(window_intervals):
            out.extend(second(iv))
            if k == len(window_intervals) // 2:
                out.extend(window_events)
        out.append(mark(area, "measured", t + 43, block, at, hp))
        for k in "ab":
            out.append(mapval("mapval dump %s %.3f", "%s-%s" % (area.id, k), t + 44))
            out.append("[bbhost] test: frame dump at flip %d to %s/%s-%s.ppm" % (5000, dump_dir, area.id, k))
    else:
        out.append(mapval("mapval capture %d %s %.3f", 6, area.id, t + 18))
        out.append("[bbhost] test: draw captures armed for %d at flip %d into %s" % (6, 4000, "/c/" + area.id))
        out.append(mark(area, "capture", t + 18, block, at, hp))
        for name in captures:
            out.append("[bbhost] capture: wrote %s/manifest.json (%s, flip %d, draw %d, %d blobs, %d bytes)" % (
                "/c/%s/%s-f4001-d9" % (area.id, name), name, 4001, 9, 40, 50000000))
        out.append("[bbhost] capture: %s draw %d (flip %d) not captured: %s" % ("aaaa0000+bbbb0000", 12, 4002, "indirect draw: its arguments are GPU data"))
    out.append(mark(area, "end", t + 47, block, at, hp))
    return out


class TourTest(unittest.TestCase):
    def test_places_and_views(self):
        self.assertEqual(len(ac.AREAS), 16)
        self.assertEqual(len({a.id for a in ac.AREAS}), 16)
        # Cainhurst: the roof lamp is the arrival cutscene and says so; the courtyard's lamp is play, with the flag
        # that skips that cutscene - set by the travel, so it comes after the roof in the list. The roof's travel
        # turns that flag off, so the cutscene plays whatever the save says.
        roof, court = ac.AREA_BY_ID["cainhurst-roof"], ac.AREA_BY_ID["cainhurst-courtyard"]
        self.assertEqual((roof.return_point, roof.flags, roof.flags_off), (2502951, (), (12500000,)))
        self.assertIn("cutscene", roof.name)
        self.assertEqual((court.return_point, court.flags, court.flags_off), (2502950, (12500000,), ()))
        ids = [a.id for a in ac.AREAS]
        self.assertLess(ids.index("cainhurst-roof"), ids.index("cainhurst-courtyard"))
        self.assertEqual(roof.as_dict()["flags_off"], [12500000])
        lines = ac.tour([roof, court], dict(ac.DEFAULTS), "perf").splitlines()
        self.assertEqual([l for l in lines if l.startswith("travel ")],
                         ["travel 2502951 19000000 cainhurst-roof 12500000=0",
                          "travel 2502950 19000000 cainhurst-courtyard 12500000"])
        # The flag goes with the travel, the place's first step, which a failed travel before it skips to.
        self.assertTrue(lines[lines.index("# cainhurst-roof: " + roof.name) + 1].startswith("travel 2502951 "))
        self.assertNotIn("flags", "\n".join(l for l in lines if not l.startswith("#")).split())
        cy = ac.AREA_BY_ID["central-yharnam"]
        self.assertEqual(cy.block_hex(), "18010000")
        self.assertIsNone(cy.view())
        rom = ac.AREA_BY_ID["byrgenwerth-balcony"]
        x, y, z, yaw = rom.view()
        fx, fy, fz, deg = rom.fog
        # Behind the wall by the stand-off, facing as the wall does.
        self.assertAlmostEqual(math.hypot(x - fx, z - fz), ac.FOG_STANDOFF, places=5)
        self.assertAlmostEqual(yaw, math.radians(deg))
        self.assertAlmostEqual(x - fx, math.sin(yaw) * ac.FOG_STANDOFF)
        self.assertTrue(all(a.dlc for a in ac.AREAS if a.block[:3] in ("m34", "m35", "m36")))
        self.assertFalse(any(a.dlc for a in ac.AREAS if a.block[:3] not in ("m34", "m35", "m36")))
        # The free views: a standpoint of their own, no wall.
        for ident in ("nightmare-of-mensis", "laurence-staircase"):
            a = ac.AREA_BY_ID[ident]
            self.assertIsNone(a.fog)
            sx, sy, sz, sdeg = a.stand
            self.assertEqual(a.view(), (sx, sy, sz, math.radians(sdeg)))

    def test_standpoint(self):
        """A standpoint is the view as it is, the facing in radians - over a
        fog wall's, if a place had both - and the plan keeps it."""
        fog = (-450.9, 1535.71, -292.69, -150.0)
        walled = ac.Area("x", "X", "m34_00_00_00", 3402950, fog=fog)
        both = ac.Area("x", "X", "m34_00_00_00", 3402950, fog=fog, stand=(-472.9, 1526.28, -330.8, 30.0))
        self.assertEqual(both.view(), (-472.9, 1526.28, -330.8, math.radians(30.0)))
        self.assertNotEqual(walled.view(), both.view())
        d = both.as_dict()
        self.assertEqual(d["stand"], [-472.9, 1526.28, -330.8, 30.0])
        self.assertEqual(d["view"], [-472.9, 1526.28, -330.8, round(math.radians(30.0), 4)])
        self.assertEqual(d["fog"], list(fog))
        self.assertIsNone(walled.as_dict()["stand"])
        self.assertIsNone(ac.AREA_BY_ID["central-yharnam"].as_dict()["view"])
        json.dumps(d)

    def test_pick_areas(self):
        self.assertEqual([a.id for a in ac.pick_areas("all")], [a.id for a in ac.AREAS])
        self.assertEqual([a.id for a in ac.pick_areas("old,central")], ["old-yharnam", "central-yharnam"])
        with self.assertRaises(ValueError):
            ac.pick_areas("hunters")  # the Dream or the Nightmare
        with self.assertRaises(ValueError):
            ac.pick_areas("nowhere")
        with self.assertRaises(ValueError):
            ac.pick_areas("central,central-yharnam")

    def test_perf_tour(self):
        areas = ac.pick_areas("central-yharnam,byrgenwerth-balcony")
        text = ac.tour(areas, dict(ac.DEFAULTS), "perf")
        steps = [l.split()[0] for l in text.splitlines() if l and not l.startswith("#")]
        # Each place begins with its travel: what a failed travel skips to.
        self.assertEqual(steps.count("travel"), 2)
        first = text.splitlines().index(next(l for l in text.splitlines() if l.startswith("travel 2412951")))
        self.assertIn("travel 2412951 18010000 central-yharnam", text)
        self.assertIn("travel 3202950 20000000 byrgenwerth-balcony 13200040 13200120\n", text)
        self.assertIn("warp byrgenwerth-balcony:view", text)
        self.assertNotIn("warp central-yharnam:view", text)
        self.assertIn("mark central-yharnam:measure", text)
        self.assertIn("dump central-yharnam-a", text)
        self.assertIn("dump central-yharnam-b", text)
        self.assertNotIn("capture", text)
        self.assertGreater(first, 0)
        # The window is the measure hold.
        lines = text.splitlines()
        k = lines.index("mark central-yharnam:measure")
        self.assertEqual(lines[k + 1], "hold %.1f" % ac.DEFAULTS["measure"])
        self.assertEqual(lines[k + 2], "mark central-yharnam:measured")
        # The settle waits frames past the loading screen too: a slow renderer's fade-out outlasts the seconds.
        k = lines.index("hold %.1f" % ac.DEFAULTS["settle"])
        self.assertEqual(lines[k + 1], "flips %d" % ac.DEFAULTS["settle_flips"])
        self.assertLess(k + 1, lines.index("mark central-yharnam:measure"))
        self.assertNotIn("flips", ac.tour(areas, dict(ac.DEFAULTS, settle_flips=0), "perf"))
        self.assertIn("flips 60\ncapture 6 central-yharnam", ac.tour(areas[:1], dict(ac.DEFAULTS), "capture"))
        # A standpoint's warp comes right after the travel, as a fog wall's does.
        text = ac.tour(ac.pick_areas("laurence-staircase"), dict(ac.DEFAULTS), "perf")
        x, y, z, yaw = ac.AREA_BY_ID["laurence-staircase"].view()
        self.assertIn("travel 3402950 22000000 laurence-staircase\nwarp laurence-staircase:view %.3f %.3f %.3f %.4f 1.0\n"
                      % (x, y, z, yaw), text)

    def test_chalice_place(self):
        """A chalice place fills its altar slot before its travel, keeps its
        enemies (no quiet; the player hidden and kept alive there, undone after
        it - and again after the next place's travel, which a failed travel
        skips to) and turns the camera after each extra view's warp."""
        a = ac.AREA_BY_ID["chalice-aynbgu4m"]
        self.assertNotIn(a, ac.AREAS)  # 'all' leaves it out
        self.assertTrue(a.enemies)
        self.assertTrue(a.as_dict()["enemies"])
        text = ac.tour(ac.pick_areas("chalice-aynbgu4m,central-yharnam"), dict(ac.DEFAULTS), "perf")
        lines = text.splitlines()
        k = lines.index("chalice 1d140001 6 chalice-aynbgu4m")
        self.assertIn("bits 94600128 32 00001838", lines[:k])  # slot 6's config id (6200) at +0x80
        self.assertEqual(lines[k + 1], "god hide")
        self.assertTrue(lines[k + 2].startswith("warp chalice-aynbgu4m:view 110.500 33.000 52.000 3.1416 "))
        end = lines.index("mark chalice-aynbgu4m:end")
        self.assertFalse([l for l in lines[k:end] if l.startswith("quiet")])
        self.assertEqual(lines[end - 1], "god off")
        for name in ("room-south", "hall"):
            w = next(i for i, l in enumerate(lines) if l.startswith("warp chalice-aynbgu4m:%s " % name))
            self.assertEqual(lines[w + 1], "camera")
            self.assertIn("dump chalice-aynbgu4m-%s" % name, lines[w:w + 5])
        # The Evil Labyrinth Spirit fades in and out: a timeline of five frames 2.5 s apart; its F12 only when the run
        # asks for the views' F12s.
        w = next(i for i, l in enumerate(lines) if l.startswith("warp chalice-aynbgu4m:spirit "))
        self.assertEqual(lines[w + 1], "camera")
        self.assertEqual([l for l in lines[w:end] if l.startswith("dump")], ["dump chalice-aynbgu4m-spirit-%d" % k for k in range(1, 6)])
        self.assertEqual(lines[w:end].count("hold 2.5"), 4)
        self.assertFalse([l for l in lines if l.startswith("f12")])
        with_f12 = ac.tour(ac.pick_areas("chalice-aynbgu4m"), dict(ac.DEFAULTS, f12_looks=True), "perf").splitlines()
        self.assertEqual([l for l in with_f12 if l.startswith("f12")], ["f12 chalice-aynbgu4m-spirit"])
        self.assertLess(with_f12.index("f12 chalice-aynbgu4m-spirit"), with_f12.index("god off"))
        self.assertGreater(ac.pass_budget([a], dict(ac.DEFAULTS, f12_looks=True), "perf"), ac.pass_budget([a], dict(ac.DEFAULTS), "perf"))
        self.assertEqual(a.as_dict()["looks"][2], ["spirit", 53.5, 39.0, -33.0, 0.0, {"dumps": 5, "gap": 2.5, "f12": True}])
        t = lines.index("travel 2412951 18010000 central-yharnam")
        self.assertEqual(lines[t + 1], "god off")
        self.assertIn("quiet %.0f" % ac.DEFAULTS["quiet"], lines[t:])
        # A tour without such a place has no god steps.
        self.assertNotIn("god", ac.tour(ac.pick_areas("central-yharnam,byrgenwerth-balcony"), dict(ac.DEFAULTS), "perf"))

    def test_rom_water_place(self):
        """Rom's arena in the lake's water: byrgenwerth-balcony's travel and doors, the
        warp down into the water, the enemies kept, and the feet view with the
        camera held looking down (released before the god step is undone)."""
        a = ac.AREA_BY_ID["rom-water"]
        self.assertNotIn(a, ac.AREAS)
        self.assertTrue(a.enemies)
        lines = ac.tour([a], dict(ac.DEFAULTS, f12_looks=True), "perf").splitlines()
        self.assertEqual(lines[2:5], ["travel 3202950 20000000 rom-water 13200040 13200120", "god hide",
                                      "warp rom-water:view -508.000 -270.500 378.000 1.0210 1.0"])
        self.assertFalse([l for l in lines if l.startswith("quiet")])
        w = lines.index(next(l for l in lines if l.startswith("warp rom-water:feet ")))
        self.assertEqual(lines[w + 1:w + 3], ["camera", "pitch 0.9000"])
        self.assertLess(lines.index("f12 rom-water-feet"), lines.index("pitch off"))
        self.assertLess(lines.index("pitch off"), lines.index("god off"))
        self.assertEqual(len([l for l in lines if l.startswith("dump rom-water-arena-")]), 5)
        self.assertNotIn("pitch", ac.tour(ac.pick_areas("chalice-aynbgu4m"), dict(ac.DEFAULTS), "perf"))

    def test_moonside_lake_place(self):
        """moonside-lake is the lake's own lamp (3202952), in the water: no
        wall or standpoint to warp to, the enemies kept (Rom on a save that has
        not killed her), the water at the player's feet with an F12 when the
        run asks, the shore behind - and every frame of it held to the water
        check. The balcony's doorway it was until 11-10 keeps a name of its own."""
        a = ac.AREA_BY_ID["moonside-lake"]
        self.assertIn(a, ac.AREAS)
        self.assertEqual((a.block, a.return_point, a.fog, a.stand, a.flags), ("m32_00_00_00", 3202952, None, None, ()))
        self.assertIsNone(a.view())
        self.assertTrue(a.enemies)
        self.assertEqual(a.water, {"a": "band", "b": "band", "feet": "sides", "shore": "band"})
        self.assertEqual(set(a.water.values()) - set(ac.WATER_REGIONS), set())
        lines = ac.tour([a], dict(ac.DEFAULTS, f12_looks=True), "perf").splitlines()
        self.assertEqual(lines[2:5], ["travel 3202952 20000000 moonside-lake", "god hide", "camera"])
        self.assertFalse([l for l in lines if l.startswith("warp moonside-lake:view") or l.startswith("quiet")])
        for name in ("a", "b", "feet", "shore"):
            self.assertIn("dump moonside-lake-" + name, lines)
        w = lines.index(next(l for l in lines if l.startswith("warp moonside-lake:feet ")))
        self.assertEqual(lines[w + 1:w + 3], ["camera", "pitch 0.9000"])
        self.assertLess(lines.index("f12 moonside-lake-feet"), lines.index("pitch off"))
        self.assertEqual(a.as_dict()["water"], a.water)
        old = ac.AREA_BY_ID["byrgenwerth-balcony"]
        self.assertNotIn(old, ac.AREAS)
        self.assertEqual((old.return_point, old.flags, old.water), (3202950, (13200040, 13200120), {}))
        self.assertIsNotNone(old.view())

    def test_auto_numa_node(self):
        """--numa-node auto: node 0 with every CPU allowed, the node an outer numactl confined the harness to (a
        lavapipe slot's node 1), none where the affinity is part of a node or spans several."""
        self.assertEqual(ac.parse_cpulist("0-19,40-59\n"), set(range(0, 20)) | set(range(40, 60)))
        self.assertEqual(ac.parse_cpulist("3"), {3})
        nodes = {0: set(range(0, 20)) | set(range(40, 60)), 1: set(range(20, 40)) | set(range(60, 80))}
        every = nodes[0] | nodes[1]
        self.assertEqual(ac.auto_numa_node(every, nodes), 0)
        self.assertEqual(ac.auto_numa_node(set(nodes[1]), nodes), 1)
        self.assertEqual(ac.auto_numa_node(set(nodes[0]), nodes), 0)
        self.assertIsNone(ac.auto_numa_node(set(range(0, 6)) | set(range(40, 46)), nodes))
        self.assertIsNone(ac.auto_numa_node(set(range(0, 4)) | set(range(20, 24)), nodes))
        self.assertEqual(ac.auto_numa_node(set(range(4)), {}), 0)  # no NUMA facts: today's node 0

    def test_sewer_places(self):
        """The sewers under Central Yharnam: four standpoints outside the 12,
        each Central Yharnam's lamp travel and then a warp onto the sewer's
        floor."""
        for ident in ("sewer-tunnel", "sewer-rats", "sewer-pit", "sewer-west"):
            a = ac.AREA_BY_ID[ident]
            self.assertNotIn(a, ac.AREAS)  # 'all' leaves them out
            self.assertEqual((a.block, a.return_point), ("m24_01_00_00", 2412951))
            self.assertIsNotNone(a.as_dict()["stand"])
        lines = ac.tour(ac.pick_areas("sewer-pit"), dict(ac.DEFAULTS), "perf").splitlines()
        t = lines.index("travel 2412951 18010000 sewer-pit")
        self.assertEqual(lines[t + 1], "warp sewer-pit:view -182.000 -74.500 -76.000 -2.1066 1.0")
        self.assertIn("mark sewer-pit:measure", lines)

    def test_capture_tour_and_settings(self):
        areas = ac.pick_areas("hunters-nightmare")
        opts = dict(ac.DEFAULTS, pipeline_cache=True, env=[])
        text = ac.tour(areas, opts, "capture")
        self.assertIn("capture 6 hunters-nightmare", text)
        self.assertIn("capture 0", text)
        self.assertNotIn("dump", text)
        s = ac.pass_settings(Path("/r/capture"), areas, opts, "capture")
        self.assertEqual(s["BBHOST_CAPTURE_DRAW"], "*ps")
        self.assertEqual(s["BBHOST_CAPTURE_ARMED"], "1")
        self.assertEqual((s["BBHOST_FRAME_STATS"], s["BBHOST_FRAME_DETAIL"]), ("1", "1"))
        self.assertEqual(s["BBHOST_TEST_REQUESTS"], "/r/capture/requests")
        self.assertEqual(s["BBHOST_SET_CACHE"], "0")  # captures gcnlift can rebuild
        perf = ac.pass_settings(Path("/r/perf"), ac.pick_areas("central-yharnam"), opts, "perf")
        self.assertNotIn("BBHOST_CAPTURE_DRAW", perf)
        self.assertNotIn("BBHOST_SET_CACHE", perf)  # measured as players run
        with self.assertRaises(ValueError):
            ac.pass_settings(Path("/r"), areas, dict(opts, env=["BBHOST_FRAME_STATS=1"]), "perf")
        with self.assertRaises(ValueError):
            ac.pass_settings(Path("/r"), areas, dict(opts, env=["PATH=/x"]), "perf")
        self.assertEqual(ac.pass_settings(Path("/r"), areas, dict(opts, env=["BBHOST_X=1"]), "perf")["BBHOST_X"], "1")
        # No presses at fixed times: the title is passed with menutap requests (launch).
        self.assertNotIn("BBHOST_AUTOPRESS", perf)

    def test_travel_limit(self):
        """AREA_TRAVEL_S reaches the probe (BBHOST_MAPVAL_TRAVEL_S) and the pass budget; --env's value wins."""
        areas = ac.pick_areas("central-yharnam")
        opts = dict(ac.DEFAULTS, pipeline_cache=True, env=[])
        with mock.patch.dict(ac.os.environ, {}, clear=False):
            ac.os.environ.pop("AREA_TRAVEL_S", None)
            self.assertNotIn("BBHOST_MAPVAL_TRAVEL_S", ac.pass_settings(Path("/r"), areas, opts, "perf"))
            self.assertEqual(ac.travel_seconds(opts), 150)
            seconds_only = dict(opts, settle_flips=0)
            base = ac.pass_budget(areas, seconds_only, "perf")
            ac.os.environ["AREA_TRAVEL_S"] = "600"
            self.assertEqual(ac.pass_settings(Path("/r"), areas, opts, "perf")["BBHOST_MAPVAL_TRAVEL_S"], "600")
            self.assertEqual(ac.pass_budget(areas, seconds_only, "perf"), base + 450)
            given = dict(opts, env=["BBHOST_MAPVAL_TRAVEL_S=1500"])
            self.assertEqual(ac.pass_settings(Path("/r"), areas, given, "perf")["BBHOST_MAPVAL_TRAVEL_S"], "1500")
            self.assertEqual(ac.travel_seconds(given), 1500)
            # a slow renderer's frames past the loading screen take seconds each: the budget allows for them
            self.assertGreater(ac.pass_budget(areas, opts, "perf"), ac.pass_budget(areas, dict(opts, settle_flips=0), "perf") + 150)

    def test_title_taps_until_the_world(self):
        """launch() asks for the menus' confirm button until the world's first
        frame, and no more after it, each press held long until the game has
        read one (a pad the game finds disconnected it reads once a second):
        a stand-in game answers three requests - reading the first press -,
        then logs the world and the end of the tour."""
        game = textwrap.dedent("""
            import os, sys, time
            req = sys.argv[1]
            seen = 0
            t0 = time.monotonic()
            while time.monotonic() - t0 < 20:
                for name in sorted(os.listdir(req)):
                    if not name.endswith(".req"):
                        continue
                    path = os.path.join(req, name)
                    print("[bbhost] test: " + open(path).read().strip() + " from " + name, flush=True)
                    os.remove(path)
                    seen += 1
                    if seen == 1:
                        print("[bbhost] pad: buttons 0x00000 -> 0x04000 at flip 60 (read 1, 0 reads since that flip, ts 1 us)", flush=True)
                if seen >= 3:
                    print("[bbhost] world: the first in-game frame, flip 1200, 31.0 s after start", flush=True)
                    time.sleep(0.5)
                    leftover = sorted(os.listdir(req))
                    print("[bbhost] leftover %d" % len(leftover), flush=True)
                    print("[bbhost] plugin: mapval tour-done 1.000", flush=True)
                    time.sleep(0.2)
                    sys.exit(0)
                time.sleep(0.02)
            sys.exit(3)
        """)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "requests").mkdir()
            (d / "game.py").write_text(game)
            plan = {"argv": [sys.executable, str(d / "game.py"), str(d / "requests")], "budget_s": 30,
                    "settings": {"BBHOST_TEST_REQUESTS": str(d / "requests")}}
            said = []
            with mock.patch.object(ac, "TITLE_TAP_FIRST_S", 0.1), mock.patch.object(ac, "TITLE_TAP_EVERY_S", 0.5):
                out = ac.launch(d, plan, said.append)
            log = (d / "run.log").read_text()
        self.assertEqual(out["stop_reason"], "tour done")
        # Held until the game read one, the host's 200 ms after.
        self.assertIn("test: menutap confirm %d from title-001.req" % ac.TITLE_TAP_SEARCH_MS, log)
        self.assertIn("test: menutap confirm from title-002.req", log)
        self.assertIn("test: menutap confirm from title-003.req", log)
        self.assertIn("the game read a press at flip 60", said)
        # Nothing asked for after the world's first frame.
        self.assertIn("leftover 0", log)
        self.assertNotIn("title-004", log)
        # The hold outlasts the game's once-a-second look and leaves a gap.
        self.assertGreater(ac.TITLE_TAP_SEARCH_MS, 1000)
        self.assertLess(ac.TITLE_TAP_SEARCH_MS, ac.TITLE_TAP_EVERY_S * 1000 - 300)

    def test_title_from_the_log(self):
        """The title phase in the report: presses in a menu, presses that met
        none, and the first the game read."""
        lines = ["[bbhost] test: menutap confirm at flip 1: no menu has the input, not pressed",
                 "[bbhost] test: menutap confirm (0x4000) for 1500 ms at flip 35",
                 "[bbhost] test: menutap confirm (0x4000) for 1500 ms at flip 150",
                 "[bbhost] pad: buttons 0x00000 -> 0x04000 at flip 6226 (read 309, 0 reads since that flip, ts 9 us)",
                 "[bbhost] pad: buttons 0x04000 -> 0x00000 at flip 6227 (read 315, 0 reads since that flip, ts 9 us)",
                 "[bbhost] test: menutap confirm (0x4000) for 200 ms at flip 6332",
                 "[bbhost] world: the first in-game frame, flip 7258, 117.9 s after start",
                 "[bbhost] test: menutap confirm (0x4000) for 200 ms at flip 7300"]
        t = ac.pass_report(lines, [], "perf")["title"]
        self.assertEqual(t, {"pressed": 3, "refused": 1, "held_ms": [200, 1500], "first_read_flip": 6226, "traced": True})
        self.assertIsNone(ac.pass_report(lines[:3], [], "perf")["title"]["first_read_flip"])
        self.assertFalse(ac.pass_report(lines[:3], [], "perf")["title"]["traced"])
        s = ac.pass_settings(Path("/r/perf"), [], dict(ac.DEFAULTS, pipeline_cache=True, env=[]), "perf")
        self.assertEqual(s["BBHOST_TRACE_PAD"], "1")

    def test_run_toml(self):
        import tomllib
        t = tomllib.loads(ac.run_toml("/g/CUSA00900", "/e/eboot.bin", Path("/r/perf/data"), 9446, 1920, 1080))
        self.assertEqual(t["paths"], {"app0": "/g/CUSA00900", "data": "/r/perf/data", "eboot": "/e/eboot.bin"})
        self.assertEqual(t["online"], {"host": "127.0.0.1", "p2p_port": 9446})
        # The render size (the Resolution setting), not only the window's.
        self.assertEqual(t["video"], {"width": 1920, "height": 1080, "resolution": "1920x1080"})
        wide = tomllib.loads(ac.run_toml("/g", "/e", Path("/d"), 9446, 3440, 1440))
        self.assertEqual(wide["video"]["resolution"], "3440x1440")
        self.assertFalse(t["plugins"]["hello"])
        self.assertNotIn("patches", t)
        dlc = tomllib.loads(ac.run_toml("/g", "/e", Path("/d"), 9446, 1920, 1080, old_hunters=True))
        self.assertIs(dlc["patches"]["old-hunters"], True)
        # --plugin: turned on beside the harness's own switches.
        self.assertNotIn("lohit", t["plugins"])
        plug = tomllib.loads(ac.run_toml("/g", "/e", Path("/d"), 9446, 1920, 1080, plugins=["lohit", "debug_menu"]))
        self.assertEqual(plug["plugins"], {"hello": False, "join_modded_worlds": False, "lohit": True, "debug_menu": True})
        # --plugin-set: a section of the plugin's own, numbers and true/false bare, the rest quoted.
        sets = [ac.plugin_setting(t) for t in ("draw_probe.list_frame=120", "draw_probe.hide=3e/05", "draw_probe.on=true")]
        conf = tomllib.loads(ac.run_toml("/g", "/e", Path("/d"), 9446, 1920, 1080, plugins=["draw_probe"], plugin_settings=sets))
        self.assertEqual(conf["draw_probe"], {"list_frame": 120, "hide": "3e/05", "on": True})
        for bad in ("paths.app0=/x", "draw_probe=1", "Draw.x=1", "draw_probe.x=a\"b"):
            with self.assertRaises(ValueError):
                ac.plugin_setting(bad)
        # As bbhost reads it: what is between the quotes, as it is.
        self.assertEqual(ac.toml_str("/jeux/Bloodborne é"), '"/jeux/Bloodborne é"')
        for bad in ('/a"b', "C:\\game", "/a\nb"):
            with self.assertRaises(ValueError):
                ac.toml_str(bad)


class CheckAreasTest(unittest.TestCase):
    def test_lamps_fog_walls_and_standpoints(self):
        """check_areas against stand-in game data: the lamp's row and its block,
        a fog wall's object, a standpoint near something the layout puts on the
        ground (an object, a character or a start - not a map piece, which sits
        at the block's origin)."""
        rows = {3402950: {"areaNo": 34, "blockNo": 0, "warpChairNo": 44},
                2602950: {"areaNo": 26, "blockNo": 0, "warpChairNo": 28}}
        layout = [{"name": "o349000_0000", "type": 1, "pos": [-450.9, 1535.71, -292.69]},
                  {"name": "c4010_0001", "type": 2, "pos": [-472.49, 1525.72, -330.776]},
                  {"name": "m000000_0000", "type": 0, "pos": [27.0, 26.0, 169.0]},
                  {"name": "h000000_0000", "type": 5, "pos": [27.0, 26.0, 169.0]}]
        fakes = {"bbparam": types.SimpleNamespace(load_table=lambda table, app0: list(rows.items())),
                 "msb": types.SimpleNamespace(load=lambda path: path, parts=lambda raw: layout)}
        stairs = (-472.9, 1526.28, -330.8, -150.0)
        areas = [ac.Area("fog", "F", "m34_00_00_00", 3402950, fog=(-450.9, 1535.71, -292.69, -150.0)),
                 ac.Area("stand", "S", "m34_00_00_00", 3402950, stand=stairs),
                 # The block's own frame (the MSB's less its MapOffset): nothing near.
                 ac.Area("local", "L", "m34_00_00_00", 3402950, stand=(27.1, 26.28, 169.2, -150.0)),
                 ac.Area("wrong-lamp", "W", "m34_00_00_00", 2602950, stand=stairs),
                 ac.Area("no-layout", "N", "m26_00_00_00", 2602950, stand=(-56.79, 974.82, 18.92, -75.0))]
        with tempfile.TemporaryDirectory() as tmp:
            maps = Path(tmp) / "dvdroot_ps4" / "map" / "mapstudio"
            maps.mkdir(parents=True)
            (maps / "m34_00_00_00.msb.dcx").write_bytes(b"")
            with mock.patch.dict(sys.modules, fakes):
                got = {c["id"]: c for c in ac.check_areas(areas, tmp)}
        self.assertEqual(got["fog"]["problems"], [])
        self.assertEqual(got["fog"]["fog_object"], {"name": "o349000_0000", "distance_m": 0.0})
        self.assertEqual(got["fog"]["lamp"], {"row": 3402950, "block": "m34_00_00_00", "headstone_slot": 44})
        self.assertEqual(got["stand"]["problems"], [])
        self.assertNotIn("fog_object", got["stand"])
        self.assertEqual(ac.check_note(got["stand"]), "standpoint 0.69 m from c4010_0001")
        self.assertEqual(len(got["local"]["problems"]), 1)
        self.assertIn("within %.0f m of the standpoint" % ac.STAND_REACH, got["local"]["problems"][0])
        self.assertEqual(got["wrong-lamp"]["problems"], ["row 2602950 is in m26_00_00_00, not m34_00_00_00"])
        self.assertEqual(got["no-layout"]["problems"], ["no layout m26_00_00_00.msb.dcx"])


class LogTest(unittest.TestCase):
    def run_lines(self):
        cy, rom = ac.AREA_BY_ID["central-yharnam"], ac.AREA_BY_ID["byrgenwerth-balcony"]
        rng = random.Random(7)
        window = [[16.67 + rng.uniform(-0.3, 0.3) for _ in range(60)] for _ in range(20)]
        window[5][10] = 40.0  # one hitch
        lines = ["[bbhost] bbhost v0.2.16-14-g2291ffe+ (2291ffe+, Linux x86-64)",
                 "[bbhost] world: the first in-game frame, flip %d, %.1f s after start" % (1500, 31.0),
                 "[bbhost] plugin: mapval tour-start %.3f" % 100.0]
        lines += area_lines(cy, 100.0, "18010000", window, settle_events=[
            "[bbhost] render: PS a22c7f71 lifted (%d words; translated %d)" % (900, 2000),
            "[bbhost] render: PS 6c5edb96 not lifted, translated shader kept: %s" % "0x01c: ds_swizzle_b32 is not lifted",
            "[bbhost] render: PS 7f03e945 not lifted, translated shader kept: %s" % "0x2a0: ds_swizzle_b32 is not lifted",
            "[bbhost] render: slow pipeline %s%s on %s: vkCreateGraphicsPipelines %d ms; SPIR-V words VS %d, PS %d%s; VS params %d, "
            "PS images %d, buffers VS %d PS %d" % ("8747a367+a22c7f71", " (no-fallback)", "a worker", 120, 3000, 2000, "", 4, 6, 1, 2),
            "[bbhost] stall: flip #%d came %d ms after the previous one (cp-backlog %d); in between cp-thread ms: draw=1; graphics "
            "pipelines 1, draws 1, dispatches 1, texture uploads 1, texture hashes 1 in 1 ms, surfaces replaced 0; texture ms: images 0, "
            "staging 0, untile 0, record 0, views 0; pipeline ms: translate %d, modules %d, create %d; stage translations 1, stages reused 1"
            % (1234, 85, 2, 10, 5, 50),
            "[bbhost] main loop: a %.1f ms frame before flip %d, %.1f ms of it waiting" % (52.0, 1300, 40.0),
            "[bbhost] render: pipeline %s failed to build; its draws are skipped (first at flip %d)" % ("1111+2222", 1300)])
        view = rom.view()
        lines += area_lines(rom, 160.0, "20000000", [[16.7] * 60 for _ in range(20)], view=view)
        lines.append("[bbhost] plugin: mapval tour-done %.3f" % 220.0)
        return lines, window

    def test_probe_lines_with_and_without_the_plugin_prefix(self):
        line = "mapval mark central-yharnam:arrived 108.000 18010000 1.000 2.000 3.000 yaw 0.500"
        for prefix in ("[bbhost] plugin: ", "[bbhost] "):
            m = ac.MARK.search(prefix + line)
            self.assertIsNotNone(m, prefix)
            self.assertEqual((m.group(1), m.group(2)), ("central-yharnam", "arrived"))
        self.assertTrue(ac.TOUR_DONE.search("[bbhost] plugin: mapval tour-done 1.000"))

    def test_render_size_is_checked(self):
        lines = ["[bbhost] resolution: display buffers 5120x2160, rendering 1920x1080",
                 "[bbhost] world: the first in-game frame, flip 1500, 31.0 s after start"]
        rep = ac.pass_report(lines, ac.pick_areas("hunters-dream"), "perf")
        self.assertEqual(rep["rendering"], [1920, 1080])
        report = {"run": {"size": [3840, 2160]}, "passes": {"perf": dict(rep, tour_done=True)}, "areas": {}}
        self.assertIn("perf pass: rendered at 1920x1080, not the 3840x2160 asked for", ac.problems_of(report))
        report["run"]["size"] = [1920, 1080]
        self.assertFalse([p for p in ac.problems_of(report) if "rendered at" in p])
        # The line since 11-08 (d9b90b81): the back buffer and the scan-out buffers, then the picture's size; an
        # upscaler below the window renders the picture at the output's size, which is not a wrong size.
        lines[0] = ("[bbhost] resolution: back buffer 2560x1440 (scan-out buffers 2560x1440), rendering 1920x1080; the scene "
                    "renders into a target of its own")
        rep = ac.pass_report(lines, ac.pick_areas("hunters-dream"), "perf")
        self.assertEqual((rep["rendering"], rep["render_scaled"]), ([1920, 1080], False))
        lines[0] = ("[bbhost] resolution: back buffer 2560x1600 (scan-out buffers 2560x1600), rendering 2560x1600; the scene "
                    "renders at the render size, upscaled to the output size (render scale)")
        rep = ac.pass_report(lines, ac.pick_areas("hunters-dream"), "perf")
        self.assertEqual((rep["rendering"], rep["render_scaled"]), ([2560, 1600], True))
        report = {"run": {"size": [1920, 1080]}, "passes": {"perf": dict(rep, tour_done=True)}, "areas": {}}
        self.assertFalse([p for p in ac.problems_of(report) if "rendered at" in p])

    def test_places_from_the_log(self):
        lines, window = self.run_lines()
        rep = ac.pass_report(lines, ac.pick_areas("central-yharnam,byrgenwerth-balcony,hunters-dream"), "perf")
        self.assertTrue(rep["tour_done"])
        self.assertEqual(rep["version"], "v0.2.16-14-g2291ffe+")
        self.assertEqual(rep["world"], {"flip": 1500, "seconds": 31.0})
        cy = rep["areas"]["central-yharnam"]
        self.assertEqual(cy["status"], "ok")
        self.assertEqual(cy["travel"]["seconds"], 6.0)
        self.assertEqual(cy["quiet"], 3)
        w = cy["window"]
        # The first second after the mark straddles it and is left out.
        kept = [v for iv in window[1:] for v in iv]
        self.assertEqual(w["flips"], len(kept))
        self.assertTrue(w["exact_percentiles"])
        s = sorted(round(v, 2) for v in kept)
        self.assertEqual(w["frame_ms"]["p50"], ac.percentile(s, 50))
        self.assertEqual(w["frame_ms"]["max"], 40.0)
        self.assertEqual(w["frame_ms"]["p99"], ac.percentile(s, 99))
        self.assertEqual(w["over_33_3"], 1)
        self.assertAlmostEqual(w["fps"], len(kept) / (sum(s) / 1000.0), places=1)
        self.assertEqual(w["gpu_busy_ms_per_s"]["mean"], 420)
        self.assertEqual(w["draws"]["lifted"], 6000 * 19)
        self.assertAlmostEqual(w["draws"]["lifted_share"], 6000 / 8900, places=4)
        self.assertEqual(w["draws"]["failures"], 0)
        ar = cy["arrival"]
        self.assertEqual(ar["loads"], [3.25])
        self.assertEqual(ar["slow_pipelines"], {"count": 1, "ms": 120, "max_ms": 120})
        self.assertEqual(ar["stalls"]["count"], 1)
        self.assertEqual(ar["stalls"]["pipeline_ms"], 65)
        self.assertEqual(ar["long_frames"]["over_50"], 1)
        self.assertEqual(ar["pipelines_failed"], ["1111+2222"])
        nps = ar["new_pixel_shaders"]
        self.assertEqual((nps["lifted"], nps["translated"]), (1, 2))
        self.assertEqual(nps["reasons"], {"ds_swizzle_b32 is not lifted": 2})
        self.assertEqual(sorted(cy["frames"]), ["a", "b"])
        self.assertTrue(cy["frames"]["a"]["path"].endswith("central-yharnam-a.ppm"))
        rom = rep["areas"]["byrgenwerth-balcony"]
        self.assertEqual(rom["status"], "ok")
        self.assertTrue(rom["view"]["reached"])
        # Nothing of Central Yharnam's spills into the next place.
        self.assertEqual(rom["arrival"]["slow_pipelines"]["count"], 0)
        self.assertEqual(rep["areas"]["hunters-dream"]["status"], "not reached")

    def test_failed_travel_and_missing_view(self):
        cy, rom = ac.AREA_BY_ID["central-yharnam"], ac.AREA_BY_ID["byrgenwerth-balcony"]
        lines = [mapval("mapval step %d travel %s %.3f return point %d block %s -> %s", 1, rom.id, 10.0, rom.return_point, "20000000", "queued"),
                 mapval("mapval travel-failed %s %.3f in %s after %.1f s", rom.id, 160.0, "15000000", 150.0)]
        lines += area_lines(cy, 170.0, "18010000", [[16.7] * 60 for _ in range(5)])
        rep = ac.pass_report(lines, [rom, cy], "perf")
        self.assertEqual(rep["areas"]["byrgenwerth-balcony"]["status"], "travel failed")
        self.assertEqual(rep["areas"]["central-yharnam"]["status"], "ok")
        self.assertFalse(rep["tour_done"])
        # A view that was never reached.
        lines = area_lines(rom, 10.0, "20000000", [[16.7] * 60 for _ in range(5)])
        lines = [l for l in lines if "mapval at " not in l]
        self.assertEqual(ac.pass_report(lines, [rom], "perf")["areas"]["byrgenwerth-balcony"]["status"], "view not reached")

    def test_a_place_never_reached_is_not_ok(self):
        """The marks say where the player was: a run once read "ok" at The Old
        Hunters' places it never reached (growth-repro r5, 2026-10-09): the
        arrival found no player (a load), the window stood in the Hunter's
        Dream - and at a view the player fell through a world that was not the
        place's. These are that run's lines."""
        fh, ac_, lw = (ac.AREA_BY_ID[k] for k in ("fishing-hamlet", "astral-clocktower", "lumenwood-garden"))
        lines = [
            "[bbhost] plugin: mapval step 85 travel fishing-hamlet 1791582854.413 return point 3602950 block 24000000 -> queued",
            "[bbhost] plugin: mapval travel-done fishing-hamlet 1791582855.965 24000000 -619.200 1594.660 -817.200 after 1.6 s",
            "[bbhost] plugin: mapval at fishing-hamlet:view 1791582860.824 24000000 -700.200 1580.517 -905.200 yaw 0.000",
            "[bbhost] plugin: mapval mark fishing-hamlet:arrived 1791582861.528 00000000 0.000 0.000 0.000 yaw 0.000"]
        lines += second([16.7] * 60) + second([16.7] * 60)
        lines += ["[bbhost] plugin: mapval mark fishing-hamlet:measure 1791582876.567 15000000 -9.200 -6.771 -19.400 yaw -2.356"]
        lines += [l for _ in range(5) for l in second([16.7] * 60)]
        lines += ["[bbhost] plugin: mapval mark fishing-hamlet:measured 1791582896.585 15000000 -9.200 -6.771 -19.400 yaw -2.356",
                  "[bbhost] plugin: mapval mark fishing-hamlet:end 1791582899.648 15000000 -9.200 -6.771 -19.400 yaw -2.356",
                  "[bbhost] plugin: mapval step 100 travel astral-clocktower 1791582899.666 return point 3502950 block 23000000 -> queued",
                  "[bbhost] plugin: mapval travel-done astral-clocktower 1791582901.064 23000000 -318.670 1553.020 -824.221 after 1.4 s",
                  "[bbhost] plugin: mapval at astral-clocktower:view 1791582905.578 23000000 -451.000 1595.571 -824.410 yaw 1.571",
                  "[bbhost] plugin: mapval mark astral-clocktower:arrived 1791582906.586 23000000 -451.000 1595.571 -824.410 yaw 1.571"]
        lines += second([16.7] * 60)
        lines += ["[bbhost] plugin: mapval mark astral-clocktower:measure 1791582921.605 15000000 -9.200 -6.771 -19.400 yaw -2.356"]
        lines += [l for _ in range(5) for l in second([16.7] * 60)]
        lines += ["[bbhost] plugin: mapval mark astral-clocktower:measured 1791582941.630 15000000 -9.200 -6.771 -19.400 yaw -2.356",
                  "[bbhost] plugin: mapval mark astral-clocktower:end 1791582944.695 15000000 -9.200 -6.771 -19.400 yaw -2.356",
                  "[bbhost] plugin: mapval step 115 travel lumenwood-garden 1791582944.711 return point 3502950 block 23000000 -> queued",
                  "[bbhost] plugin: mapval travel-done lumenwood-garden 1791582946.191 23000000 -318.670 1553.020 -824.221 after 1.5 s",
                  "[bbhost] plugin: mapval at lumenwood-garden:view 1791582957.231 15000000 -377.540 1577.735 -824.550 yaw 1.571",
                  "[bbhost] plugin: mapval mark lumenwood-garden:arrived 1791582958.261 15000000 -377.540 1554.905 -824.550 yaw 1.571"]
        lines += second([16.7] * 60)
        lines += ["[bbhost] plugin: mapval mark lumenwood-garden:measure 1791582973.311 15000000 -377.540 826.339 -824.550 yaw 1.571"]
        lines += [l for _ in range(5) for l in second([16.7] * 60)]
        lines += ["[bbhost] plugin: mapval mark lumenwood-garden:measured 1791582993.328 15000000 -377.540 -177.683 -824.550 yaw 1.571",
                  "[bbhost] plugin: mapval mark lumenwood-garden:end 1791582996.394 15000000 -377.540 -286.382 -824.550 yaw 1.571",
                  "[bbhost] plugin: mapval tour-done 1791582999.000"]
        rep = ac.pass_report(lines, [fh, ac_, lw], "perf")
        st = {k: a["status"] for k, a in rep["areas"].items()}
        self.assertEqual(st["fishing-hamlet"], "not there: no map at the arrived mark")
        self.assertEqual(st["astral-clocktower"], "not there: m21_00_00_00 at the measure mark")
        self.assertTrue(st["lumenwood-garden"].startswith("not there: m21_00_00_00"), st["lumenwood-garden"])
        self.assertEqual(rep["areas"]["fishing-hamlet"]["presence"]["marks"]["measure"]["block"], "15000000")
        # The window still has its numbers to look at; the A/B leaves them out.
        self.assertIsNotNone(rep["areas"]["astral-clocktower"]["window"])
        report = {"run": {}, "passes": {"perf": dict(rep)}, "areas": rep["areas"]}
        problems = ac.problems_of(report)
        self.assertIn("fishing-hamlet: not there: no map at the arrived mark", problems)

    def test_death_load_and_movement_in_the_window(self):
        """A death, the player placed in a map again, a loading screen or a
        move inside the window: the place is marked, not measured as normal."""
        cy = ac.AREA_BY_ID["central-yharnam"]
        win = [[16.7] * 60 for _ in range(6)]

        def status(**kw):
            rep = ac.pass_report(area_lines(cy, 100.0, "18010000", win, **kw), [cy], "perf")
            return rep["areas"]["central-yharnam"]["status"], rep["areas"]["central-yharnam"]

        self.assertEqual(status()[0], "ok")
        self.assertEqual(status(hp=500)[0], "ok")
        st, a = status(window_events=[mapval("mapval death %.3f %s %.3f %.3f %.3f", 125.0, "18010000", 1.0, 2.0, 3.0)])
        self.assertEqual(st, "died in the window")
        self.assertEqual(a["presence"]["death"], "in the window")
        # A death while settling.
        st, _ = status(settle_events=[mapval("mapval death %.3f %s %.3f %.3f %.3f", 110.0, "18010000", 1.0, 2.0, 3.0)])
        self.assertEqual(st, "died before the window")
        # A probe without death lines: two seconds in a row at 0 HP.
        zero = [mapval("mapval pos %.3f %s %.3f %.3f %.3f %.3f %d", 125.0 + k, "18010000", 1.0, 2.0, 3.0, 0.5, 0) for k in range(2)]
        self.assertEqual(status(window_events=zero)[0], "died in the window")
        self.assertEqual(status(window_events=zero[:1])[0], "ok")  # one reading of 0 is not a death
        # A mark that reads no HP (a probe that logs it).
        self.assertTrue(status(hp=0)[0].startswith("died"))
        # Placed in a map again: a respawn or a bounce out of the area.
        st, _ = status(window_events=[mapval("mapval placed %.3f %s", 126.0, "18010000")])
        self.assertEqual(st, "placed in a map again in the window")
        # A loading screen in the window, from the host or the probe.
        self.assertEqual(status(window_events=["[bbhost] loading: begins, flip 9000"])[0], "a loading screen in the window")
        self.assertEqual(status(window_events=[mapval("mapval loading-begins %.3f", 126.0)])[0], "a loading screen in the window")
        # A fall: a second of the window 20 m below.
        fall = [mapval("mapval pos %.3f %s %.3f %.3f %.3f %.3f %d", 126.0, "18010000", 1.0, -18.0, 3.0, 0.5, 500)]
        st, a = status(window_events=fall)
        self.assertEqual(st, "moved 20 m in the window")
        self.assertEqual(a["presence"]["moved_m"], [0.0, 20.0])
        # A step aside is nothing.
        step = [mapval("mapval pos %.3f %s %.3f %.3f %.3f %.3f %d", 126.0, "18010000", 2.0, 2.0, 3.5, 0.5, 500)]
        self.assertEqual(status(window_events=step)[0], "ok")

    def test_view_and_settle(self):
        """A view's place measured away from its standpoint is not the view;
        the settle that was had counts from the loading screen's end."""
        rom = ac.AREA_BY_ID["byrgenwerth-balcony"]
        v = rom.view()
        win = [[16.7] * 60 for _ in range(4)]
        rep = ac.pass_report(area_lines(rom, 100.0, "20000000", win, view=v), [rom], "perf")
        a = rep["areas"]["byrgenwerth-balcony"]
        self.assertEqual(a["status"], "ok")
        self.assertEqual(a["presence"]["view_off_m"], 0.0)
        self.assertEqual(a["presence"]["settle_s"], 15.0)  # arrived at 108, the window at 123
        self.assertNotIn("loading_after_arrival", a["presence"])
        away = (v[0] + 8.0, v[1], v[2], v[3])
        rep = ac.pass_report(area_lines(rom, 100.0, "20000000", win, view=v, at=away[:3]), [rom], "perf")
        self.assertEqual(rep["areas"]["byrgenwerth-balcony"]["status"], "not at the view (8 m from it)")
        # The loading screen still up at the arrival: it ended at 113.
        late = [mapval("mapval loading-ends %.3f after %.1f s", 113.0, 9.0)]
        rep = ac.pass_report(area_lines(rom, 100.0, "20000000", win, view=v, settle_events=late), [rom], "perf")
        p = rep["areas"]["byrgenwerth-balcony"]["presence"]
        self.assertEqual(p["settle_s"], 10.0)
        self.assertTrue(p["loading_after_arrival"])
        # The travel says how long its loading screen was up.
        line = mapval("mapval travel-done %s %.3f %s 1.000 2.000 3.000 after %.1f s, %.1f s of it loading", rom.id, 9.0, "20000000", 9.0, 6.5)
        self.assertEqual(ac.Log([line]).events[0][2]["loading_s"], 6.5)

    def test_capture_pass(self):
        cy = ac.AREA_BY_ID["central-yharnam"]
        lines = area_lines(cy, 10.0, "18010000", [], kind="capture", captures=["8747a367+a22c7f71", "1234abcd+6c5edb96"])
        rep = ac.pass_report(lines, [cy], "capture")
        c = rep["areas"]["central-yharnam"]
        self.assertEqual(c["status"], "ok")
        self.assertEqual(len(c["captures"]["written"]), 2)
        self.assertEqual(c["captures"]["rejected"][0]["why"], "indirect draw: its arguments are GPU data")
        self.assertNotIn("window", c)
        self.assertEqual(ac.capture_ps("1234abcd+6c5edb96-f4001-d9"), "6c5edb96")

    def test_approximate_without_intervals(self):
        recs = [ac.Log([frames_line()]).seconds[0][1] for _ in range(3)]
        w = ac.window_stats(recs)
        self.assertFalse(w["exact_percentiles"])
        self.assertEqual(w["flips"], 180)
        self.assertNotIn("draws", w)

    def test_memory_at_each_place(self):
        """Device memory and the image heap as each place was left, from the
        5-second reports, and what each place added."""
        cy, cw = ac.AREA_BY_ID["central-yharnam"], ac.AREA_BY_ID["cathedral-ward"]

        def report(device, heap_mib, blocks, total):
            return ["[bbhost]   image heap: %d blocks, %d MiB in use; 64 textures placed in it, 0 with memory of their own, "
                    "0 in host memory for want of video memory; blocks made on the command processor 1, released 0; upload "
                    "staging free 256 MiB; view epoch 8" % (blocks, heap_mib),
                    "[bbhost]   gpu: memory by heap: heap 0 (device) %d/10929 MiB; heap 1 5512/193149 MiB; heap 2 (device) 34/211 MiB;"
                    % device,
                    "[bbhost]   gpu: memory by site (MiB, blocks live; allocations made, driver ms): total %d; gpu.cpp:281 5081/6 "
                    "(7, 1303.1);" % total]
        win = [[16.7] * 60 for _ in range(3)]
        lines = area_lines(cy, 100.0, "18010000", win, window_events=report(3000, 400, 2, 6000) + report(3100, 420, 2, 6100))
        lines += area_lines(cw, 200.0, "18000000", win, window_events=report(3600, 700, 3, 6800))
        rep = ac.pass_report(lines, [cy, cw], "perf")
        m1, m2 = rep["areas"]["central-yharnam"]["memory"], rep["areas"]["cathedral-ward"]["memory"]
        self.assertEqual((m1["device_mib"], m1["image_heap_mib"], m1["image_heap_blocks"], m1["allocated_mib"]), (3134, 420, 2, 6100))
        self.assertEqual(m1["host_mib"], 5512)
        self.assertNotIn("device_growth_mib", m1)
        self.assertEqual((m2["device_growth_mib"], m2["image_heap_growth_mib"], m2["allocated_growth_mib"]), (500, 280, 700))
        self.assertEqual(m2["device_since_first_mib"], 500)
        report_ = {"dir": "/r", "run": {}, "passes": {"perf": {"stop_reason": "tour done", "elapsed_s": 1, "world": None,
                                                               "tour_done": True, "fatal": []}},
                   "areas": ac.merge(rep, None, None, [cy, cw])}
        self.assertIn("memory at the end: device 3634 MiB (+500 since the last place), image heap 700 MiB in 3 blocks (+280 since "
                      "the last place), allocated 6800 MiB",
                      ac.summary_text(report_))

    def test_failure_reasons(self):
        log = ac.Log(second([16.7] * 60, failures={"pixel shader": 2, "descriptor set": 1}))
        d = log.seconds[0][1]["detail"]
        self.assertEqual(d["failures"], 3)
        self.assertEqual(d["reasons"], {"pixel shader": 2, "descriptor set": 1})
        self.assertEqual(ac.reason_key("0x01c: ds_swizzle_b32 is not lifted"), "ds_swizzle_b32 is not lifted")
        self.assertEqual(ac.reason_key("12: backward s_branch"), "backward s_branch")

    def test_percentile(self):
        s = list(range(1, 101))
        self.assertEqual(ac.percentile(s, 50), 50)
        self.assertEqual(ac.percentile(s, 95), 95)
        self.assertEqual(ac.percentile(s, 100), 100)
        self.assertEqual(ac.percentile([5.0], 99), 5.0)
        self.assertIsNone(ac.percentile([], 50))


def image(w, h, fill, seed=None, spot=None):
    rng = random.Random(seed)
    px = bytearray()
    for y in range(h):
        for x in range(w):
            v = fill
            if seed is not None:
                v = max(0, min(255, fill + rng.randint(-3, 3)))
            if spot and spot[0] <= x < spot[2] and spot[1] <= y < spot[3]:
                v = 255
            px += bytes((v, v, v))
    return ac.Image(w, h, bytes(px))


class FrameTest(unittest.TestCase):
    def test_ppm_round_trip(self):
        img = image(5, 3, 40)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.ppm"
            Path(p).write_bytes(b"P6\n# a comment\n5 3\n255\n" + img.rgb)
            back = ac.read_ppm(p)
            self.assertEqual((back.width, back.height, back.rgb), (5, 3, img.rgb))
            ac.write_ppm(p, img)
            self.assertEqual(ac.read_ppm(p).rgb, img.rgb)
        self.assertEqual(ac.image_stats(img)["mean_luma"], 40.0)
        with tempfile.TemporaryDirectory() as d:
            for bad in (b"", b"P6\n5 3", b"P6\n5 3\n255\n" + img.rgb[:10]):
                (Path(d) / "bad.ppm").write_bytes(bad)
                with self.assertRaises(ValueError):
                    ac.read_ppm(Path(d) / "bad.ppm")

    def test_identical_and_changed(self):
        a = image(32, 32, 100)
        same = ac.compare_images(a, a)
        self.assertEqual((same["changed_pct"], same["max_block"], same["blurred_pct"]), (0.0, 0.0, 0.0))
        b = image(32, 32, 100, spot=(0, 0, 8, 8))  # one corner block white
        c = ac.compare_images(a, b)
        self.assertAlmostEqual(c["changed_pct"], 100.0 * 64 / 1024, places=3)
        self.assertAlmostEqual(c["max_block"], 155.0, places=1)
        self.assertGreater(c["blurred_pct"], 5.0)
        self.assertAlmostEqual(c["mean_signed"], 155.0 * 64 / 1024, places=2)
        self.assertEqual(ac.compare_images(a, image(16, 16, 100))["error"][:11], "sizes diffe")

    def test_pure_and_numpy_agree(self):
        if ac.np is None:
            self.skipTest("no numpy")
        a, b = image(40, 24, 90, seed=1), image(40, 24, 95, seed=2, spot=(30, 10, 40, 24))
        fast = ac.compare_images(a, b)
        saved = ac.np
        try:
            ac.np = None
            slow = ac.compare_images(a, b)
        finally:
            ac.np = saved
        for k in ("changed_pct", "mean_abs", "mean_signed", "max_block", "blurred_pct"):
            self.assertAlmostEqual(fast[k], slow[k], places=2, msg=k)
        self.assertEqual(len(fast["blocks"]), ac.GRID)
        tiny = ac.compare_images(image(3, 2, 10), image(3, 2, 20))  # smaller than the grid: a block a pixel
        self.assertEqual((len(tiny["blocks"]), len(tiny["blocks"][0])), (2, 3))
        self.assertAlmostEqual(tiny["max_block"], 10.0, places=3)

    def test_frames_are_scored_on_the_picture(self):
        """A dump is the whole display buffer; the picture is its top-left at
        the render size. The black 4K world with a grey band, scored over the
        buffer, read brighter than a good frame: cropped it does not, and the
        band's edge is flagged."""
        def frame(dw, dh, w, h, pixel, outside=200):
            px = bytearray()
            for y in range(dh):
                for x in range(dw):
                    v = pixel(x, y) if x < w and y < h else outside
                    px += bytes((v, v, v))
            return ac.Image(dw, dh, bytes(px))
        # The buffer around the picture holds what the game left there.
        black = frame(96, 60, 64, 40, lambda x, y: 3 if x < 48 else 160, outside=230)
        good = frame(96, 60, 64, 40, lambda x, y: 60 + (x * 7 + y * 3) % 23, outside=10)
        self.assertGreater(ac.image_stats(black)["mean_luma"], ac.image_stats(good)["mean_luma"])  # the old reading
        b, g = ac.crop_image(black, 64, 40), ac.crop_image(good, 64, 40)
        self.assertEqual((b.width, b.height), (64, 40))
        self.assertLess(ac.image_stats(b)["mean_luma"], ac.image_stats(g)["mean_luma"])
        self.assertAlmostEqual(ac.image_stats(b)["mean_luma"], (48 * 3 + 16 * 160) / 64.0, places=1)
        edge = ac.band_edges(b)["column"]
        self.assertTrue(edge["flagged"])
        self.assertEqual((edge["at"], edge["from"], edge["to"]), (48, 3.0, 160.0))
        self.assertFalse(ac.band_edges(b)["row"]["flagged"])
        self.assertFalse(any(e["flagged"] for e in ac.band_edges(g).values()))
        # A scene's own edge runs part of the way: a lit doorway in the middle rows.
        door = ac.crop_image(frame(64, 40, 64, 40, lambda x, y: 200 if 30 <= x < 40 and 12 <= y < 28 else 20), 64, 40)
        self.assertFalse(any(e["flagged"] for e in ac.band_edges(door).values()))
        # A band across: the bottom rows grey (an ultrawide's).
        low = ac.crop_image(frame(64, 40, 64, 40, lambda x, y: 4 if y < 27 else 150), 64, 40)
        e = ac.band_edges(low)
        self.assertTrue(e["row"]["flagged"])
        self.assertEqual(e["row"]["at"], 27)
        self.assertFalse(e["column"]["flagged"])
        # A crop no smaller than the frame is the frame; the same without numpy.
        self.assertIs(ac.crop_image(g, 64, 40), g)
        self.assertIs(ac.crop_image(g, 0, 0), g)
        saved = ac.np
        try:
            ac.np = None
            slow_crop = ac.crop_image(black, 64, 40)
            slow = ac.band_edges(slow_crop)
        finally:
            ac.np = saved
        self.assertEqual(slow_crop.rgb, b.rgb)
        self.assertEqual(slow["column"]["at"], 48)
        self.assertTrue(slow["column"]["flagged"])
        self.assertFalse(slow["row"]["flagged"])
        # A black picture is a problem of its own; a dark scene is not.
        rep = {"run": {}, "passes": {}, "areas": {"x": {"status": "ok", "frames": {
            "a": {"ok": True, "stats": {"mean_luma": 0.5, "width": 4, "height": 4}, "bands": {}},
            "b": {"ok": True, "stats": {"mean_luma": 19.0, "width": 4, "height": 4}, "bands": {}}}}}}
        self.assertEqual(ac.problems_of(rep), ["x: frame a is black (luma 0.5)"])
        self.assertIn("BLACK", ac.frame_note(rep["areas"]["x"]["frames"]["a"]))
        self.assertNotIn("BLACK", ac.frame_note(rep["areas"]["x"]["frames"]["b"]))

    def test_water_check(self):
        """The water check over a frame's water region: the lake's texture
        (the luma's spread) against the flat fog or sky of a lake drawn as
        nothing - with numpy and without - and the problems it gives: a frame
        with no water, and a frame the check needs that was never dumped."""
        rng = random.Random(3)

        def frame(w, h, water):
            px = bytearray()
            for y in range(h):
                for x in range(w):
                    if water and y > h // 2:
                        v = max(0, min(255, int(rng.gauss(60, 35))))  # the lake: dark water and bright glints
                    else:
                        v = 180 + (x + y) % 3  # the fog, near flat
                    px += bytes((v, v, v))
            return ac.Image(w, h, bytes(px))
        wet, dry = frame(64, 40, True), frame(64, 40, False)
        for region in ("band", "sides"):
            g, b = ac.water_stats(wet, region), ac.water_stats(dry, region)
            self.assertTrue(g["ok"], g)
            self.assertFalse(b["ok"], b)
            self.assertGreater(g["std"], ac.WATER_MIN_STD)
            self.assertLess(b["std"], 2.0)
            self.assertEqual(g["region"], region)
        saved = ac.np
        try:
            ac.np = None
            slow = ac.water_stats(wet, "band")
        finally:
            ac.np = saved
        fast = ac.water_stats(wet, "band")
        self.assertEqual(slow["ok"], fast["ok"])
        self.assertAlmostEqual(slow["std"], fast["std"], delta=3.0)  # every other pixel: near, not equal
        self.assertAlmostEqual(slow["mean"], fast["mean"], delta=3.0)
        # The problems, and the frame's note in the summary.
        rep = {"run": {}, "passes": {}, "areas": {"moonside-lake": {"status": "ok", "frames": {
            "a": {"ok": True, "stats": {"mean_luma": 170.0, "width": 64, "height": 40}, "bands": {}, "water": ac.water_stats(dry, "band")},
            "b": {"ok": True, "stats": {"mean_luma": 120.0, "width": 64, "height": 40}, "bands": {}, "water": ac.water_stats(wet, "band")},
            "feet": {"ok": False, "water": {"region": "sides", "ok": False, "missing": True}}}}}}
        probs = ac.problems_of(rep)
        self.assertEqual(len(probs), 2, probs)
        self.assertTrue(probs[0].startswith("moonside-lake: frame a shows no water - the band region's luma std "), probs[0])
        self.assertEqual(probs[1], "moonside-lake: frame feet, which the water check needs, was not dumped")
        self.assertIn("NO WATER", ac.frame_note(rep["areas"]["moonside-lake"]["frames"]["a"]))
        self.assertNotIn("NO WATER", ac.frame_note(rep["areas"]["moonside-lake"]["frames"]["b"]))
        self.assertIn("water std", ac.frame_note(rep["areas"]["moonside-lake"]["frames"]["b"]))
        # merge scores the place's water frames from their files, and a water frame the run never dumped fails.
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moonside-lake-a.ppm"
            ac.write_ppm(path, dry)
            perf = {"areas": {"moonside-lake": {"id": "moonside-lake", "status": "ok", "frames": {
                "a": {"path": str(path), "flip": 1, "ok": True, "crop": [64, 40]}}}}}
            got = ac.merge(perf, None, None, [ac.AREA_BY_ID["moonside-lake"]])["moonside-lake"]["frames"]
            self.assertFalse(got["a"]["water"]["ok"])
            self.assertEqual(sorted(n for n, f in got.items() if (f.get("water") or {}).get("missing")), ["b", "feet", "shore"])
            # A place without water frames is not held to it.
            perf = {"areas": {"central-yharnam": {"id": "central-yharnam", "status": "ok", "frames": {
                "a": {"path": str(path), "flip": 1, "ok": True, "crop": [64, 40]}}}}}
            got = ac.merge(perf, None, None, [ac.AREA_BY_ID["central-yharnam"]])["central-yharnam"]["frames"]
            self.assertNotIn("water", got["a"])

    def test_verdict_against_the_noise_floor(self):
        noise = [{"changed_pct": 12.0, "max_block": 3.0, "blurred_pct": 1.0, "mean_signed": 0.4}]
        within = [{"changed_pct": 14.0, "max_block": 3.5, "blurred_pct": 1.2, "mean_signed": 0.5}]
        beyond = [{"changed_pct": 14.0, "max_block": 25.0, "blurred_pct": 9.0, "mean_signed": 0.5}]
        self.assertEqual(ac.frame_verdict(within, noise)["verdict"], "within noise")
        v = ac.frame_verdict(beyond, noise)
        self.assertEqual(v["verdict"], "differs")
        self.assertEqual(v["beyond"], ["blurred_pct", "max_block"])
        self.assertEqual(ac.frame_verdict(beyond, [])["verdict"], "no noise floor")
        self.assertEqual(ac.frame_verdict([], noise)["verdict"], "not compared")


class CompareTest(unittest.TestCase):
    def report(self, fps, p95, busy, lifted_share, status="ok", lift=None, failures=0):
        w = {"fps": fps, "frame_ms": {"p50": 16.7, "p95": p95, "p99": p95 + 1, "max": 20.0}, "over_33_3": 0,
             "gpu_busy_ms_per_s": {"mean": busy}, "gpu_ms_per_flip": busy / fps, "main_loop_work_ms": {"mean": 8.0}, "cpu_pct": 250,
             "draws": {"lifted_share": lifted_share, "failures": failures}}
        a = {"status": status, "window": w, "arrival": {"slow_pipelines": {"count": 3, "ms": 300}, "stalls": {"count": 1},
                                                        "long_frames": {"count": 0}, "draw_failures": 0}}
        if lift:
            a["lift"] = lift
        return {"dir": "x", "version": "v1", "areas": {"central-yharnam": a}}

    def test_noise_floor(self):
        d = ac.metric_delta([59.8, 60.0], [59.9, 59.95], True, 0.3)
        self.assertEqual(d["verdict"], "within noise")
        d = ac.metric_delta([59.8, 60.0], [55.0, 55.2], True, 0.3)
        self.assertEqual(d["verdict"], "worse")
        self.assertAlmostEqual(d["delta"], -4.8)
        d = ac.metric_delta([17.0, 17.1], [16.0, 16.1], False, 0.3)
        self.assertEqual(d["verdict"], "better")
        self.assertEqual(ac.metric_delta([60.0], [55.0], True, 0.3)["verdict"], "no noise floor")
        self.assertEqual(ac.metric_delta([60.0], [59.9], True, 0.3)["verdict"], "same")
        self.assertIsNone(ac.metric_delta([None], [60.0], True, 0.3))

    def test_reports(self):
        lift_a = {"totals": {"identical": 3, "rejected": 2}, "rows": [{"name": "1+aaaa0001-f1-d1", "status": "rejected"},
                                                                    {"name": "1+aaaa0002-f1-d2", "status": "identical"}]}
        lift_b = {"totals": {"identical": 4, "different": 1}, "rows": [{"name": "1+aaaa0001-f9-d1", "status": "identical"},
                                                                      {"name": "1+aaaa0002-f9-d2", "status": "different"}]}
        a = [self.report(60.0, 17.0, 400, 0.70, lift=lift_a), self.report(59.9, 17.1, 410, 0.70)]
        b = [self.report(55.0, 19.0, 300, 0.80, lift=lift_b, failures=2), self.report(55.1, 19.2, 305, 0.80, failures=2)]
        ab = ac.compare_reports(a, b)
        e = ab["areas"]["central-yharnam"]
        self.assertEqual(e["perf"]["fps"]["verdict"], "worse")
        self.assertEqual(e["perf"]["GPU busy ms/s"]["verdict"], "better")
        self.assertEqual(e["lifted_share"]["b_mean"], 0.8)
        self.assertEqual(e["lift"]["changed"], {"aaaa0001": {"a": "rejected", "b": "identical"},
                                                "aaaa0002": {"a": "identical", "b": "different"}})
        self.assertEqual(e["lift"]["b_different"], ["aaaa0002"])
        text = "\n".join(ab["flagged"])
        self.assertIn("fps worse", text)
        self.assertIn("render differently in B: aaaa0002", text)
        self.assertIn("more draw failures", text)
        self.assertIn("GPU busy ms/s better", "\n".join(ab["improved"]))
        self.assertIn("flagged:", ac.ab_text(ab))

    def test_places_not_measured_leave_the_numbers(self):
        """A visit that did not measure the place (a death, the wrong map) is
        out of the A/B's numbers and named in its flags."""
        a = [self.report(60.0, 17.0, 400, 0.70), self.report(59.9, 17.1, 410, 0.70)]
        b = [self.report(30.0, 40.0, 900, 0.70, status="died in the window"), self.report(59.8, 17.0, 405, 0.70),
             self.report(59.9, 17.1, 400, 0.70)]
        ab = ac.compare_reports(a, b)
        e = ab["areas"]["central-yharnam"]
        self.assertEqual(e["perf"]["fps"]["b"], [59.8, 59.9])
        self.assertEqual(e["perf"]["fps"]["verdict"], "within noise")
        self.assertEqual(e["status"]["b"], ["died in the window", "ok", "ok"])
        self.assertTrue(any("not measured in every run" in f for f in ab["flagged"]))

    def test_memory_in_the_ab(self):
        a = [self.report(60.0, 17.0, 400, 0.7), self.report(60.0, 17.0, 400, 0.7)]
        b = [self.report(60.0, 17.0, 400, 0.7), self.report(60.0, 17.0, 400, 0.7)]
        for r, dev in zip(a + b, (3000, 3010, 3900, 3920)):
            r["areas"]["central-yharnam"]["memory"] = {"device_mib": dev, "image_heap_mib": 500}
        ab = ac.compare_reports(a, b)
        d = ab["areas"]["central-yharnam"]["memory"]["device memory MiB"]
        self.assertEqual(d["verdict"], "worse")
        self.assertEqual(ab["areas"]["central-yharnam"]["memory"]["image heap MiB"]["verdict"], "within noise")
        self.assertTrue(any("device memory MiB worse" in f for f in ab["flagged"]))
        self.assertIn("device memory MiB", ac.ab_text(ab))

    def test_summary_text(self):
        lines, _ = LogTest().run_lines()
        perf = ac.pass_report(lines, ac.pick_areas("central-yharnam,byrgenwerth-balcony"), "perf")
        rep = {"dir": "/r", "run": {"version": perf["version"], "numa_node": 0, "fps": 60}, "passes": {"perf": {
            "stop_reason": "tour done", "elapsed_s": 300, "world": perf["world"], "tour_done": True, "fatal": []}},
               "areas": ac.merge(perf, None, None, ac.pick_areas("central-yharnam,byrgenwerth-balcony"))}
        rep["problems"] = ac.problems_of(rep)
        self.assertEqual(rep["problems"], [])
        text = ac.summary_text(rep)
        self.assertIn("central-yharnam", text)
        self.assertIn("pixel shaders first met here: 1 lifted, 2 translated", text)
        self.assertIn("fps", text)


# A stand-in for the game: it follows the tour as the probe would and prints
# the probe's and the host's lines, writes the frames the dump requests ask
# for and the captures the capture requests allow - in no time - then waits
# to be stopped, as the game does.
GAME = r"""
import json, os, sys, time
from pathlib import Path
tour = Path(os.environ["BBHOST_MAPVAL_TOUR"]).read_text().splitlines()
dumps, captures = Path(os.environ["BBHOST_MAPVAL_DUMPS"]), Path(os.environ["BBHOST_MAPVAL_CAPTURES"])
assert os.environ["BBHOST_FRAME_STATS"] == "1" and os.environ["BBHOST_FRAME_DETAIL"] == "1" and os.environ["BBHOST_TEST_WARP"] == "1"
out = sys.stdout
def log(s):
    out.write("[bbhost] " + s + "\n")
log("bbhost v9.9.9-test (abc, Linux x86-64)")
log("resolution: display buffers 8x8, rendering 4x4")
log("world: the first in-game frame, flip 900, 30.0 s after start")
t, flip, block, step = 1000.0, 1000, "15000000", 0
at = ["1.000", "2.000", "3.000"]
def second(fps=60):
    iv = [1000.0 / fps] * fps
    log("frames: 1.00 s: %d flips (%.1f/s), displayed %.1f/s, interval avg 16.7 p95 16.7 max 16.7 ms, 0 over 16.7, 0 over 33.3; "
        "cpu 250%%: main:1 90%%; main loop waited 1 ms, slept 1 ms, file I/O 0 ms; main loop work avg 8.0 p95 9.0 max 10.0 ms, "
        "0 over 16.7; gpu busy 400 ms/s (40%%)" % (fps, fps, fps))
    log("frame detail: draws 9000: pixel shader lifted 6000, translated 2900, fallback 50, none 50; draw failures 0")
    log("frame intervals ms:" + "".join(" %.2f" % v for v in iv))
for line in tour:
    w = line.split()
    if not w or w[0].startswith("#"):
        continue
    step += 1
    if w[0] == "travel":
        block = w[2]
        log("mapval step %d travel %s %.3f return point %s block %s -> queued" % (step, w[3], t, w[1], block))
        log("loading: 3.00 s (flips %d-%d, 0 of them not shown)" % (flip, flip + 90))
        log("render: PS %08x lifted (100 words; translated 200)" % (step,))
        t += 6
        log("mapval travel-done %s %.3f %s 1.000 2.000 3.000 after 6.0 s, 3.0 s of it loading" % (w[3], t, block))
        at = ["1.000", "2.000", "3.000"]
    elif w[0] == "warp":
        log("mapval at %s %.3f %s %s %s %s yaw %s" % (w[1], t, block, w[2], w[3], w[4], w[5]))
        at = w[2:5]
    elif w[0] == "quiet":
        log("mapval quiet %.3f 2 enemies within %s m switched off, 0 other characters left" % (t, w[1]))
    elif w[0] == "camera":
        log("mapval camera %.3f reset" % t)
    elif w[0] == "mark":
        log("mapval mark %s %.3f %s %s %s %s yaw 0.500 hp 500 loading 0" % (w[1], t, block, at[0], at[1], at[2]))
    elif w[0] == "hold":
        for _ in range(int(float(w[1]) + 0.5)):
            second()
            log("mapval pos %.3f %s %s %s %s 0.500 500" % (t, block, at[0], at[1], at[2]))
            t += 1
            flip += 60
    elif w[0] == "dump":
        p = dumps / (w[1] + ".ppm")  # the picture top-left in a display buffer twice its size
        p.write_bytes(b"P6\n8 8\n255\n" + b"".join(bytes([100]) * 12 + bytes([255]) * 12 if y < 4 else bytes([255]) * 24 for y in range(8)))
        (Path("build") / "frame-1000.ppm").write_bytes(b"P6\n1 1\n255\n" + bytes(3))  # BBHOST_DUMP_FRAME's own, under the cwd
        log("test: frame dump at flip %d to %s" % (flip, p))
    elif w[0] == "capture" and int(w[1]) > 0:
        for k in range(min(2, int(w[1]))):
            d = captures / w[2] / ("%04x+%08x-f%d-d%d" % (k, 0xa0000000 + step * 16 + k, flip, k))
            d.mkdir(parents=True)
            (d / "manifest.json").write_text(json.dumps({"bound": "lifted" if k else "translated"}))
            log("capture: wrote %s/manifest.json (%s, flip %d, draw %d, 3 blobs, 100 bytes)" % (d, d.name.split("-")[0], flip, k))
log("mapval tour-done %.3f" % t)
out.flush()
time.sleep(60)
"""


class EndToEndTest(unittest.TestCase):
    """`run` twice and `compare`, with the stand-in game and the lift_verify
    stand-ins: the launching, the log's reading, the passes merged, the lift
    checks, the reports and the A/B."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.d = d
        build = d / "build"
        build.mkdir()
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import lift_verify_test as lv
        lv.script(build / "bbhost", GAME)
        lv.script(build / "gcnlift", lv.GCNLIFT)
        lv.script(build / "drawreplay", lv.DRAWREPLAY)
        (d / "app0" / "dvdroot_ps4").mkdir(parents=True)
        (d / "eboot.bin").write_bytes(b"not the game")
        (d / "seed" / "saves" / "SPRJ0005").mkdir(parents=True)
        (d / "seed" / "saves" / "SPRJ0005" / "userdata0000").write_bytes(b"save")
        self.saved = (ac.EBOOT_109_SHA256, ac.check_areas)
        ac.EBOOT_109_SHA256 = ac.sha256_file(d / "eboot.bin")
        ac.check_areas = lambda areas, app0: [{"id": a.id, "problems": []} for a in areas]

    def tearDown(self):
        ac.EBOOT_109_SHA256, ac.check_areas = self.saved
        self.tmp.cleanup()

    def run_once(self, name):
        d = self.d
        args = ["run", "--bbhost", str(d / "build" / "bbhost"), "--app0", str(d / "app0"), "--eboot", str(d / "eboot.bin"),
                "--seed", str(d / "seed"), "--out", str(d / name), "--areas", "central-yharnam,byrgenwerth-balcony", "--numa-node", "none",
                "--captures", "2", "--capture-window", "3", "--settle", "3", "--measure", "6", "--width", "4", "--height", "4"]
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            return ac.main(args)

    def test_run_and_compare(self):
        self.assertEqual(self.run_once("a1"), 0, (self.d / "a1" / "summary.txt").read_text())
        rep = json.loads((self.d / "a1" / "report.json").read_text())
        self.assertEqual(rep["problems"], [])
        self.assertTrue(rep["run"]["seed_unchanged"])
        self.assertEqual(rep["run"]["version"], "v9.9.9-test")
        cy = rep["areas"]["central-yharnam"]
        self.assertEqual(cy["status"], "ok")
        self.assertEqual(cy["window"]["flips"], 5 * 60)  # 6 s, the first left out
        self.assertTrue(cy["window"]["exact_percentiles"])
        self.assertEqual(cy["window"]["draws"]["lifted"], 5 * 6000)
        self.assertEqual(cy["frames"]["a"]["stats"]["mean_luma"], 100.0)  # the picture, not the buffer around it
        self.assertEqual(cy["frames"]["a"]["crop"], [4, 4])
        self.assertFalse(any(e["flagged"] for e in cy["frames"]["a"]["bands"].values()))
        self.assertIn("build/frame-1000.ppm", rep["passes"]["perf"]["build_files"])  # relative to the pass's folder
        self.assertEqual(cy["arrival"]["new_pixel_shaders"]["lifted"], 1)
        self.assertEqual(cy["capture_pass"]["status"], "ok")
        self.assertEqual(cy["lift"]["totals"], {"identical": 2})
        self.assertTrue(rep["areas"]["byrgenwerth-balcony"]["view"]["reached"])
        self.assertFalse((self.d / "a1" / "perf" / "data").exists())  # the seed's copy goes
        self.assertIn("central-yharnam", (self.d / "a1" / "summary.txt").read_text())
        # The report again from the logs.
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ac.main(["report", str(self.d / "a1")]), 0)
        again = json.loads((self.d / "a1" / "report.json").read_text())
        self.assertEqual(again["areas"]["central-yharnam"]["window"], cy["window"])
        # Two runs compared: the same numbers, the same frames.
        self.assertEqual(self.run_once("b1"), 0)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ac.main(["compare", "--a", str(self.d / "a1"), "--b", str(self.d / "b1"), "--out", str(self.d / "ab")]), 0)
        ab = json.loads((self.d / "ab" / "ab.json").read_text())
        self.assertEqual(ab["flagged"], [])
        f = ab["areas"]["central-yharnam"]["frames"]["a"]
        self.assertEqual(f["verdict"], "no noise floor")
        self.assertEqual(f["ab"]["changed_pct"], 0.0)
        self.assertEqual(ab["areas"]["central-yharnam"]["perf"]["fps"]["verdict"], "same")
        self.assertTrue((self.d / "ab" / "ab.txt").is_file())


class GameEnvTest(unittest.TestCase):
    """The game's environment for a run (game_env): the harness's defaults -
    the log and the reports these runs read - reach the game, the caller's
    other BBHOST_ and GCN2SPV_ variables do not, and the run's own settings,
    --env's among them, have the last word."""

    OPTS = {"pipeline_cache": True, "fps": 60, "start": 8, "captures": 0, "env": []}

    def test_the_defaults_reach_the_game(self):
        settings = ac.pass_settings(Path("/tmp/pass"), ["central-yharnam"], dict(self.OPTS), "perf")
        env = ac.game_env(settings, environ={"PATH": "/usr/bin", "BBHOST_STRAY": "1", "GCN2SPV_DUMP": "1"})
        self.assertEqual(env["BBHOST_TOOLING"], "1")
        self.assertEqual(env["BBHOST_TEST_WARP"], "1")
        self.assertEqual(env["PATH"], "/usr/bin")
        self.assertEqual(env["SDL_AUDIO_DRIVER"], "dummy")
        self.assertNotIn("BBHOST_STRAY", env)
        self.assertNotIn("GCN2SPV_DUMP", env)

    def test_the_caller_may_set_a_default(self):
        self.assertEqual(ac.game_env({}, environ={"BBHOST_TOOLING": "0"})["BBHOST_TOOLING"], "0")

    def test_env_has_the_last_word(self):
        opts = dict(self.OPTS, env=["BBHOST_TOOLING=0", "BBHOST_HOST_LISTS_PROVE=1"])
        settings = ac.pass_settings(Path("/tmp/pass"), ["central-yharnam"], opts, "perf")
        env = ac.game_env(settings, environ={"BBHOST_TOOLING": "1", "BBHOST_HOST_LISTS_PROVE": "0"})
        self.assertEqual(env["BBHOST_TOOLING"], "0")
        self.assertEqual(env["BBHOST_HOST_LISTS_PROVE"], "1")

    def test_the_process_environment_by_default(self):
        with mock.patch.dict(ac.os.environ, {"BBHOST_STRAY": "1"}, clear=False):
            env = ac.game_env({})
        self.assertEqual(env["BBHOST_TOOLING"], ac.os.environ.get("BBHOST_TOOLING", "1"))
        self.assertNotIn("BBHOST_STRAY", env)


if __name__ == "__main__":
    unittest.main()
