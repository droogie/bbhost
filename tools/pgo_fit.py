#!/usr/bin/env python3
"""How much of a stored PGO profile a build could not use.

  tools/pgo_fit.py BUILD.log pgo/bbhost-linux.proftext [--most N] [--warn PERCENT]

Clang drops a function's profile when its branches no longer have the shape
they had when it was recorded, and builds the function as without one: a new
`if` in the renderer's draw function is enough to lose the most valuable record
of all. The build says so, in one warning a function, among hundreds for
functions that hardly ever run. This adds up what the dropped functions had
counted, as a share of everything the profile holds, and names the largest.
The test programs and the tools are left out: their stand-ins have the names of
bbhost's functions, and no recording fits them. From PERCENT on (3) it says that the profile should be recorded again
(docs/building.md), in GitHub's workflows as a warning of the run's. It never
fails a build: one whose profile has aged is slower, not wrong.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

DROPPED = re.compile(r"warning: (\S+): function control flow change detected \(hash mismatch\) (\S+) Hash = ")
# Ninja's line in front of what a command wrote; an object's names its target and its source.
COMMAND = re.compile(r"\[\d+/\d+\] ")
OBJECT = re.compile(r"\[\d+/\d+\] Building \S+ object (?:\S*/)?CMakeFiles/([^/]+)\.dir/(\S+)")


def counts(text):
    """{name: the sum of its counters} of a profile in LLVM's text form: one
    record a function, an empty line after each. A file-local function is
    named FILE;NAME, FILE without the tree's path (tools/pgo_store.sh's
    @SRC@)."""
    out = {}
    for block in text.split("\n\n"):
        lines = block.strip().split("\n")
        if "# Counter Values:" not in lines:
            continue
        name = next(line for line in lines if line and line[0] not in "#:")
        name = name[6:] if name.startswith("@SRC@/") else name
        n = int(lines[lines.index("# Num Counters:") + 1])
        first = lines.index("# Counter Values:") + 1
        out[name] = out.get(name, 0) + sum(int(v) for v in lines[first:first + n])
    return out


def of_bbhost(log):
    """LOG without what was written for the test programs' and the tools'
    objects: the targets that build a source in tests/ or tools/, the sources
    they share with bbhost included."""
    parts, others = [(None, [])], set()
    for line in log.split("\n"):
        if COMMAND.match(line):
            m = OBJECT.match(line)
            parts.append((m.group(1) if m else None, []))
            if m and m.group(2).split("/", 1)[0] in ("tests", "tools"):
                others.add(m.group(1))
        parts[-1][1].append(line)
    return "\n".join("\n".join(lines) for target, lines in parts if target not in others)


def dropped(log, held):
    """The profile's names (HELD's keys) whose functions the build's log says
    changed. The log names a file-local function without its file: that
    stands in front, with the building tree's path."""
    keys = {}  # a function's own name -> its keys
    for key in held:
        keys.setdefault(key.rsplit(";", 1)[-1], []).append(key)
    out = set()
    for source, name in DROPPED.findall(log):
        for key in keys.get(name, []):
            file = key.rsplit(";", 1)[0] if ";" in key else ""
            if not file or source.replace("\\", "/").endswith("/" + file):
                out.add(key)
    return out


def demangled(names):
    if not names or not shutil.which("c++filt"):
        return names
    r = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True, check=False)
    out = r.stdout.split("\n")[:len(names)]
    return out if r.returncode == 0 and len(out) == len(names) else names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("profile")
    ap.add_argument("--most", type=int, default=8, help="how many of the dropped functions are named (8)")
    ap.add_argument("--warn", type=float, default=3.0, help="the share, in percent, from which it warns (3)")
    args = ap.parse_args()
    with open(args.profile, encoding="utf-8", errors="replace") as f:
        held = counts(f.read())
    with open(args.log, encoding="utf-8", errors="replace") as f:
        lost = dropped(of_bbhost(f.read()), held)
    whole = max(sum(held.values()), 1)
    share = 100.0 * sum(held[k] for k in lost) / whole
    print("pgo_fit: %d of the profile's %d functions changed since it was recorded and are built without it: %.1f%% of what it counted"
          % (len(lost), len(held), share))
    most = [k for k in sorted(lost, key=lambda k: (-held[k], k))[:args.most] if held[k]]
    for key, shown in zip(most, demangled([k.rsplit(";", 1)[-1] for k in most])):
        print("  %5.1f%%  %s" % (100.0 * held[key] / whole, shown[:150]))
    if share >= args.warn:
        text = ("%.1f%% of the PGO profile %s no longer fits the code: this build is slower than it could be, record the profile again "
                "(docs/building.md)" % (share, os.path.basename(args.profile)))
        print(("::warning::" if os.environ.get("GITHUB_ACTIONS") == "true" else "pgo_fit: ") + text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
