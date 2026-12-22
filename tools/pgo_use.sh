#!/bin/bash
# tools/pgo_use.sh OUT.profdata [SRCDIR [linux]]: the repository's PGO profile
# (pgo/bbhost.proftext, or pgo/bbhost-linux.proftext with "linux";
# tools/pgo_store.sh) for this tree: @SRC@ written as SRCDIR (this checkout by
# default) and merged into OUT for -DBBHOST_PGO. llvm-profdata reads the text
# form whatever its version; the compiler must be the one it was recorded with.
set -eu
cd "$(dirname "$0")/.."
out=${1:?output .profdata}
src=${2:-$PWD}
in=pgo/bbhost${3:+-$3}.proftext
command -v cygpath > /dev/null && src=$(cygpath -m "$src")
src=${src%/}
[ -f "$in" ] || { echo "pgo_use: no $in"; exit 1; }
sed "s|^@SRC@/|${src}/|" "$in" > "$out.txt"
llvm-profdata merge -o "$out" "$out.txt"
rm -f "$out.txt"
echo "pgo_use: $out for $src ($in)"
