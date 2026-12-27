#!/usr/bin/env python3
"""The game's movies, checked: every frame the player gives the game is shown, and the first one shown is not green.

    tools/movie_check.py --bbhost BUILD/bbhost --config TEST.toml --seed DATA --out NEW_FOLDER
                         [--wait 300] [--watch 60] [--frames 48] [--width 640 --height 360] [--numa-node auto|N]
                         [--p2p-port 9447] [--env BBHOST_NAME=VALUE ...]

The game is started on a copy of the seed (offline, its own config) and left at its title, nothing pressed: after
about 110 seconds there it plays its trailer (sprj_advertise.mp4), as a player who leaves it alone sees it. Each movie
frame reaches two textures made without data (luma and chroma) by a copy, and is drawn once.

Read from the run:
- frames given against uploads: the periodic "media:" lines' movie-frames and texture-uploads-copied (the uploads of
  what a copy wrote into a texture's memory) from the first line after the movie started to the last - two uploads a
  frame (both planes) when every frame is shown, one when every second is. On a build older than that counter, the
  same from texture-uploads (every upload; the title's own are few).
- the first frames: from the player's opening of the movie, the next --frames flips dumped one by one (the game's
  "dumpseq <dir> <n> movie" request, made before the movie opens: the flips that show its very first frame are among
  them); none may be green - a plane cleared to zero (Y = U = V = 0), or read before the first frame's copy has reached
  its memory, shows green, the image's colour where it should be the movie's fade-in from black. A build older than that
  request is asked once the opening is seen in its log, which misses the first two frames or so.
- the planes read by the CPU before their frame's copy had landed (the exit report's count: such a plane shows the frame
  before until it is uploaded again): none. Not said by a build older than that count.

Writes OUT/report.json and OUT/frames/seq-*.png (the frame's corner at the run's size; the dumps themselves are
removed once read). Exit 0: both held; 1: one did not; 2: the run could not say (no movie, no media lines).
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import area_check  # noqa: E402  (run_toml, game_env, read_paths, read_ppm, auto_numa_node)
import world_baseline  # noqa: E402  (launch_argv)

MEDIA = re.compile(r"\bmedia: movie-frames=(\d+) .*?texture-uploads=(\d+)(?: texture-uploads-copied=(\d+))?")
OPENED = re.compile(r"avplayer: (\d+)x(\d+) pitch \d+, ([\d.]+) fps")
FIRST_FRAME = "avplayer: video frame "
SEQ_ASKED = re.compile(r"test: frame sequence of \d+ asked for at flip \d+(, from the next movie's opening,)? into ")
READ_EARLY = re.compile(r"read by the GPU after it (\d+) \(\d+ of them made ahead\), but (\d+) of them by the CPU before it"
                        r"|with a GPU write still to land on their bytes (\d+) \([^)]*\): .*?; read by the CPU before a write and uploaded again (\d+)")
# The uploads that waited for a GPU write over their own bytes, in play (v0.2.42's exit report): none may.
WAITED_IN_PLAY = re.compile(r"with a GPU write still to land on their bytes \d+ \([^)]*\): waited for at a loading screen \d+ \([^)]*\), in play (\d+) "
                            r"\(([\d.]+) ms, the longest ([\d.]+)\)")
SEQ_DONE = re.compile(r"test: frame sequence (done|stopped, a dump failed) at flip (\d+) \((\d+) frames\)")


def settings(out, width, height, extra):
    s = {"BBHOST_HEADLESS": "1", "BBHOST_NP_SIGNED_OUT": "1", "BBHOST_SETUP_WINDOW": "0", "BBHOST_SKIP_INTRO": "1",
         "BBHOST_CONFIG_DIR": str(out / "cfg"), "BBHOST_OPTIONS_PATH": str(out / "cfg" / "bbhost-options.toml"),
         "BBHOST_PIPELINE_CACHE": "1", "BBHOST_GAME_FPS": "60", "BBHOST_FRAME_STATS": "1",
         "BBHOST_TEST_REQUESTS": str(out / "requests")}
    for item in extra:
        name, sep, value = item.partition("=")
        if not sep or not name.startswith("BBHOST_") or name in s:
            raise ValueError("--env takes BBHOST_NAME=VALUE and must not override the run's own settings: %s" % item)
        s[name] = value
    return s


def ask(requests, tag, line):
    """One test request (BBHOST_TEST_REQUESTS): written whole, then named .req."""
    tmp = requests / ("%s.tmp" % tag)
    tmp.write_text(line + "\n")
    os.replace(tmp, requests / ("%s.req" % tag))


def green_share(img, w, h):
    """The share of the frame's corner (w x h) that is green: G well above both R and B."""
    n = g = 0
    for y in range(min(h, img.height)):
        row = y * img.width * 3
        for x in range(0, min(w, img.width), 2):  # every second pixel: plenty for a share
            i = row + x * 3
            r, gg, b = img.rgb[i], img.rgb[i + 1], img.rgb[i + 2]
            n += 1
            g += gg > 48 and gg > r + 40 and gg > b + 40
    return g / max(1, n)


def mean_luma(img, w, h):
    total = n = 0
    for y in range(0, min(h, img.height), 2):
        row = y * img.width * 3
        for x in range(0, min(w, img.width), 2):
            i = row + x * 3
            total += (img.rgb[i] * 2 + img.rgb[i + 1] * 5 + img.rgb[i + 2]) / 8
            n += 1
    return total / max(1, n)


def save_png(img, w, h, path):
    try:
        from PIL import Image
    except ImportError:
        return False
    data = bytearray()
    for y in range(min(h, img.height)):
        row = y * img.width * 3
        data += img.rgb[row:row + min(w, img.width) * 3]
    Image.frombytes("RGB", (min(w, img.width), min(h, img.height)), bytes(data)).save(path)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bbhost", required=True)
    ap.add_argument("--config", required=True, help="a test config: its [paths] app0 and eboot are used (nothing else of it)")
    ap.add_argument("--seed", required=True, help="the data folder to copy for the run")
    ap.add_argument("--out", required=True, help="a new folder for the run")
    ap.add_argument("--wait", type=float, default=300, help="seconds at the title for the movie to start (it does at about 110)")
    ap.add_argument("--watch", type=float, default=60, help="seconds of movie before the game is asked to exit")
    ap.add_argument("--frames", type=int, default=48, help="flips dumped one by one from the movie's opening")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--numa-node", default="auto")
    ap.add_argument("--p2p-port", type=int, default=9447)
    ap.add_argument("--env", action="append", default=[], metavar="BBHOST_NAME=VALUE")
    a = ap.parse_args(argv)

    out = Path(a.out)
    if out.exists():
        sys.exit("movie_check: %s exists; pick a new folder" % out)
    app0, eboot = area_check.read_paths(a.config)
    for sub in ("cfg", "requests", "frames", "build"):
        (out / sub).mkdir(parents=True)
    shutil.copytree(a.seed, out / "data", symlinks=False)
    (out / "cfg" / "bbhost.toml").write_text(area_check.run_toml(app0, eboot, out / "data", a.p2p_port, a.width, a.height))
    node = area_check.auto_numa_node() if a.numa_node == "auto" else (None if a.numa_node == "none" else int(a.numa_node))
    argv = world_baseline.launch_argv([str(Path(a.bbhost).resolve()), "--config", str(out / "cfg" / "bbhost.toml")], node)
    env = area_check.game_env(settings(out, a.width, a.height, a.env))
    log_path = out / "run.log"
    say = lambda s: print("[movie %5.0f s] %s" % (time.time() - t0, s), flush=True)  # noqa: E731
    t0 = time.time()
    with open(log_path, "wb") as logf:
        proc = subprocess.Popen(argv, cwd=str(out), env=env, stdout=logf, stderr=subprocess.STDOUT)
    say("started (%s)" % " ".join(argv))
    ask(out / "requests", "seq", "dumpseq %s %d movie" % (out / "frames", a.frames))
    opened_at = first_at = None
    asked_exit = False
    from_opening = None  # whether this build takes the request ahead of the movie
    text = ""
    while proc.poll() is None:
        time.sleep(0.25)
        try:
            text = log_path.read_text(errors="replace")
        except OSError:
            continue
        now = time.time() - t0
        if from_opening is None and SEQ_ASKED.search(text):
            from_opening = SEQ_ASKED.search(text).group(1) is not None
            if not from_opening:
                say("an older build: the flips it dumps now are the title's; asked again once the movie opens")
        if opened_at is None and OPENED.search(text):
            opened_at = now
            if not from_opening:
                ask(out / "requests", "seq", "dumpseq %s %d" % (out / "frames", a.frames))
            say("the movie opened (%s): %d flips dumped from here" % (OPENED.search(text).group(0), a.frames))
        if first_at is None and FIRST_FRAME in text:
            first_at = now
            say("its first frame given to the game")
        if not asked_exit and ((first_at is not None and now - first_at >= a.watch) or (opened_at is None and now >= a.wait)):
            ask(out / "requests", "exit", "exit")
            asked_exit = True
            say("exit asked (%s)" % ("the movie watched" if first_at is not None else "no movie in %.0f s" % a.wait))
        if asked_exit and now > (first_at or a.wait) + a.watch + 120:
            say("the game has not exited 120 s after it was asked; stopping it")
            proc.terminate()
            break
    proc.wait(timeout=60)
    text = log_path.read_text(errors="replace")
    say("ended (exit %s)" % proc.returncode)

    report = {"bbhost": str(Path(a.bbhost).resolve()), "exit": proc.returncode, "movie_opened_s": opened_at, "first_frame_s": first_at,
              "flips_from_the_opening": bool(from_opening)}
    # Frames given against uploads, from the media lines after the movie's first frame.
    lines = [(m.start(), int(m.group(1)), int(m.group(2)), int(m.group(3)) if m.group(3) is not None else None) for m in MEDIA.finditer(text)]
    start = text.find(FIRST_FRAME)
    after = [l for l in lines if start >= 0 and l[0] > start and l[1] > 0]
    verdict_upload = None
    if len(after) >= 2:
        f0, f1 = after[0][1], after[-1][1]
        u0, u1 = after[0][2], after[-1][2]
        c0, c1 = after[0][3], after[-1][3]
        frames = f1 - f0
        per = (c1 - c0) / frames if frames > 0 and c0 is not None else None
        per_all = (u1 - u0) / frames if frames > 0 else None
        report.update({"frames_given": frames, "uploads_copied_per_frame": per, "uploads_per_frame": per_all})
        if frames > 0:
            verdict_upload = (per if per is not None else per_all) >= 1.8
        say("frames given %d between the media lines; uploads a frame: %s copied-in, %.2f in all" %
            (frames, "%.2f" % per if per is not None else "n/a (an older build)", per_all or 0))
    else:
        say("fewer than two media lines after the movie's first frame: no count")
    # The planes read too early, from the exit report.
    verdict_early = None
    if early := READ_EARLY.search(text):
        pending, read = (early.group(1), early.group(2)) if early.group(1) is not None else (early.group(3), early.group(4))
        report.update({"planes_with_a_copy_to_land": int(pending), "planes_read_before_it": int(read)})
        verdict_early = int(read) == 0
        say("uploads whose memory a copy had still to reach: %s, read before it by the CPU %s" % (pending, read))
    verdict_wait = None
    if waited := WAITED_IN_PLAY.search(text):
        report.update({"uploads_waited_in_play": int(waited.group(1)), "wait_in_play_ms": float(waited.group(2)),
                       "wait_in_play_longest_ms": float(waited.group(3))})
        verdict_wait = int(waited.group(1)) == 0
        say("uploads that waited for a GPU write over their bytes in play: %s (%s ms, the longest %s)" % waited.groups())
    # The first frames: the dumped flips, none green.
    seqs = sorted((out / "frames").glob("seq-*.ppm"))
    shots = []
    for p in seqs:
        img = area_check.read_ppm(p)
        g = green_share(img, a.width, a.height)
        shots.append({"file": p.name, "green": round(g, 4), "luma": round(mean_luma(img, a.width, a.height), 1)})
        save_png(img, a.width, a.height, p.with_suffix(".png"))
        p.unlink()
    report["frames"] = shots
    greens = [s for s in shots if s["green"] > 0.25]
    verdict_green = None if not shots else not greens
    if shots:
        say("%d flips dumped from the opening: %d green (more than a quarter of the frame), the first %s; mean luma %s" %
            (len(shots), len(greens), greens[0]["file"] if greens else "none",
             " ".join("%.0f" % s["luma"] for s in shots[:16])))
    report["held"] = {"every_frame_uploaded": verdict_upload, "first_frames_not_green": verdict_green, "no_plane_read_early": verdict_early,
                      "no_wait_in_play": verdict_wait}
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    if verdict_upload is None or verdict_green is None:
        say("NOT SAID: %s" % ("no movie" if first_at is None else "no count" if verdict_upload is None else "no frames"))
        return 2
    ok = verdict_upload and verdict_green and verdict_early is not False and verdict_wait is not False
    say("%s: every frame uploaded %s, first frames not green %s, no plane read early %s, no wait in play %s" %
        ("HELD" if ok else "FAILED", verdict_upload, verdict_green, "not said" if verdict_early is None else verdict_early,
         "not said" if verdict_wait is None else verdict_wait))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
