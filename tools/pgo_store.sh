#!/bin/bash
# tools/pgo_store.sh PROFDATA SRCDIR [linux]: a PGO profile (llvm-profdata
# merge of a BBHOST_PGO=generate build's runs, docs/building.md) into the
# repository as pgo/bbhost.proftext (the Windows release's) or, with "linux",
# pgo/bbhost-linux.proftext - LLVM's text form, which any later llvm-profdata
# reads, with the tree it was built from (SRCDIR) written @SRC@: a file-local
# function's name in a profile carries its source's absolute path (about 40%
# of them), which differs on every machine that builds. tools/pgo_use.sh
# writes it back for the tree building.
set -eu
cd "$(dirname "$0")/.."
in=${1:?profdata}
src=${2:?the source tree the instrumented build was made from}
out=pgo/bbhost${3:+-$3}.proftext
command -v cygpath > /dev/null && src=$(cygpath -m "$src")
src=${src%/}
mkdir -p pgo
llvm-profdata merge --text -o "$out.tmp" "$in"
sed "s|^${src}/|@SRC@/|" "$out.tmp" > "$out"
rm -f "$out.tmp"
echo "$out: $(grep -c '^# Func Hash' "$out") functions, $(grep -c '^@SRC@/' "$out") named by path, $(grep -c '^[A-Za-z]:/\|^/' "$out" || true) paths outside $src"
