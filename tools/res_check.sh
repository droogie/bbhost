#!/bin/bash
export BBHOST_TOOLING="${BBHOST_TOOLING:-1}"  # the log and reports these runs read (off by default since v0.2.38)
# Resolutions and aspect ratios this machine's screen cannot show: the game run
# headless at each size (BBHOST_RES), its displayed frame saved at the seconds
# asked for - the title, the loading screen, the world - and each frame turned
# into a small PNG to look at, the full-size dumps deleted.
#
#   tools/res_check.sh [WxH ...]
#
# Default sizes: 3840x2160 (16:9 4K), 2560x1600 (16:10), 1280x800 (16:10, the
# Steam Deck), 3440x1440 (21:9), 5120x1440 (32:9), 1366x768, 1024x768 (4:3).
# Environment: RES_AT, the seconds to save the frame at (default
# "12,22,32,45,70": title, Continue, loading screen, first world frames,
# standing); RES_SECONDS (90); RES_OUT, the PNGs' folder (default
# build/res-check, emptied first); RES_WIDTH, the PNGs' width (960); plus
# tools/perf_pass_win.sh's own (BBHOST_EXE, PERF_TOML, PERF_SAVES, ...).
# PERF_TAPS default to the title's presses; RES_NEWGAME=1 drives New Game
# instead of Continue (the character creation path, #33's report).
#
# Each run plays on a copy of the saves (perf_pass_win.sh: build/perf/data);
# the player's own save and options are never read or written. After the run
# build/res-check holds WxH-<s>.png and WxH.txt (fps and the log's errors);
# the PPMs and the run's log are deleted.
set -u
cd "$(dirname "$0")/.."
sizes=("$@")
[ ${#sizes[@]} -eq 0 ] && sizes=(3840x2160 2560x1600 1280x800 3440x1440 5120x1440 1366x768 1024x768)
at=${RES_AT:-12,22,32,45,70}
secs=${RES_SECONDS:-90}
out=${RES_OUT:-build/res-check}
width=${RES_WIDTH:-960}
command -v ffmpeg > /dev/null || { echo "res_check: ffmpeg is needed for the PNGs"; exit 1; }
rm -rf "$out"
mkdir -p "$out"
extra=()
if [ "${RES_NEWGAME:-0}" = 1 ]; then
    # Title, then down to New Game and through its first prompts.
    export PERF_TAPS=${PERF_TAPS-"20:cross,25:cross,29:down,30:down,31:cross,35:cross,39:cross,43:cross,47:cross,51:cross"}
fi
for size in "${sizes[@]}"; do
    case "$size" in [0-9]*x[0-9]*) ;; *) echo "res_check: $size is not WxH"; continue ;; esac
    name="res-$size"
    echo "== $size"
    PERF_SECONDS=$secs PERF_DUMP_AT=$at PERF_UNCAPPED=0 tools/perf_pass_win.sh "$name" BBHOST_RES="$size" "${extra[@]}" > "$out/$size.txt" 2>&1
    {
        echo "--- the log's warnings and errors"
        grep -iE "error|device lost|validation|failed|could not|out of memory" "build/perf/$name.log" | grep -v "^\[bbhost\] config:" | head -40
        tail -1 "build/perf/$name.log"
    } >> "$out/$size.txt"
    grep -E "fps mean|exit" "$out/$size.txt" | head -2
    for s in ${at//,/ }; do
        ppm="build/perf/$name-$s.ppm"
        if [ -f "$ppm" ]; then
            ffmpeg -loglevel error -y -i "$ppm" -vf "scale=$width:-1" "$out/$size-$s.png" && rm -f "$ppm"
        else
            echo "  no frame at ${s}s"
        fi
    done
    rm -f "build/perf/$name.log" "build/perf/$name.perfmon"
done
echo "res_check: $(ls "$out"/*.png 2>/dev/null | wc -l) frames in $out"
