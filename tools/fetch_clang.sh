#!/bin/bash
# The Clang of the Windows release: the version its PGO profile
# (pgo/bbhost.proftext, docs/building.md) was recorded with, which is also the
# one its packages were tried with. The release workflow's Arch Linux container
# has the newest Clang there is, and another version gives some functions'
# branches another shape: those are then built without their profile. On one
# tree (2026-12-22) Clang 23.1.7 could not use the profile of 863 functions,
# 22.1.6, which recorded it, of 439.
#
#   tools/fetch_clang.sh DIR        Clang, LLD and LLVM's tools into DIR/clang-<version>: its usr/bin
#                                   for PATH, its usr/lib for LD_LIBRARY_PATH (tools/ci_windows.sh)
#   tools/fetch_clang.sh --version  the pinned version
#
# Arch's own packages from its archive, pinned below by version and SHA-256; a
# download that does not match is deleted and the run fails. They need an x86-64
# Linux with a C library as new as theirs (glibc 2.43). A profile recorded with
# another Clang goes in together with that version and its packages' SHA-256
# here.
set -eu
cd "$(dirname "$0")/.."
VERSION=22.1.6
RELEASE=1
SHA256_clang=85ab6fcefbe196cb72e029038242cc003c92262a61a337597bbc2f5da4dba66c
SHA256_llvm_libs=6ced8a3e24c933e7b4c1c37cbaf26e497fe4a1f9f891ffe249fde0521900e339
SHA256_llvm=272b342b7ad7432595ec440df3b6cbd75cfc72dc73e35f57acb8de836eb6c128
SHA256_lld=2c369793a14dacc432297a19b244c8561b51beb1810c47c7ad8de022382ac36e

fail() { echo "fetch_clang: $*" >&2; exit 1; }
[ "${1:-}" = --version ] && { echo "$VERSION"; exit 0; }
[ -n "${1:-}" ] || fail "usage: tools/fetch_clang.sh DIR"
mkdir -p "$1"
dest=$(cd "$1" && pwd)/clang-$VERSION  # there only when complete: renamed at the end
if [ -d "$dest" ]; then
    echo "fetch_clang: Clang $VERSION is in $dest"
    exit 0
fi
rm -rf "$dest.part"
mkdir "$dest.part"
for package in clang llvm-libs llvm lld; do
    file=$package-$VERSION-$RELEASE-x86_64.pkg.tar.zst
    want=SHA256_${package//-/_}
    url=https://archive.archlinux.org/packages/${package:0:1}/$package/$file
    echo "fetch_clang: $url"
    curl -fsSL --retry 4 --retry-delay 10 --retry-all-errors --connect-timeout 30 -m 600 -o "$dest.part/$file" "$url" || fail "download failed: $file"
    got=$(sha256sum "$dest.part/$file" | cut -d' ' -f1)
    [ "$got" = "${!want}" ] || { rm -f "$dest.part/$file"; fail "$file: SHA-256 $got, not the pinned ${!want}"; }
    tar --zstd -xf "$dest.part/$file" -C "$dest.part" usr
    rm -f "$dest.part/$file"
done
LD_LIBRARY_PATH=$dest.part/usr/lib "$dest.part/usr/bin/clang" --version | grep -q "clang version $VERSION" ||
    fail "the unpacked Clang does not run here"
mv "$dest.part" "$dest"
echo "fetch_clang: Clang $VERSION in $dest"
