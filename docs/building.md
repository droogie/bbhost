# Building

bbhost builds with CMake on x86-64 Linux. The Windows executable is
cross-compiled from Linux with Clang and the mingw-w64 runtime; MSVC is not
supported, because the host needs `__attribute__((sysv_abi))` to call into
the game's code.

## Linux

Requirements:

- Clang or GCC with C++20, CMake 3.20+, Ninja or Make
- libstdc++ 14 or newer
- recent Vulkan headers (Ubuntu 24.04's 1.3.275 are too old; CI uses 1.4.350)
  and the Vulkan loader
- zlib (required); libcurl, SDL3, ffmpeg (libavcodec, libavformat, libavutil,
  libswscale, libswresample) and SPIRV-Tools are optional but needed for a
  usable build: networking, windowing, audio, movies and shader optimisation
  are compiled out without them
- for the HLSL shader path, the default, DXC's `libdxcompiler.so`, which bbhost
  loads at run time: the one `BBHOST_HLSL_DXC` names, else the one beside the
  executable, else the system's. `tools/fetch_dxc.sh linux build` puts the
  packages' pinned library beside `build/bbhost`. Without one, every shader
  keeps the lifter's SPIR-V
- for DLSS, NVIDIA's NGX SDK (its headers and `libnvsdk_ngx.a`), which the
  configure step fetches from NVIDIA's DLSS repository with
  `tools/fetch_ngx.sh`, each file pinned by SHA-256 (kept in `build/ngx`,
  `NGX_CACHE` elsewhere). It builds `build/libbbhost_ngx_bridge.so`, bbhost's
  NGX bridge (`src/ngx_bridge`, MIT, not GPL: the only thing NVIDIA's library
  is linked into), which bbhost loads at run time from beside itself.
  `-DBBHOST_NGX=OFF`, or no network, builds without it: DLSS is then off and
  everything else is the same. `tools/fetch_ngx.sh runtime build` puts
  NVIDIA's DLSS runtime beside `build/bbhost`, for DLSS on an RTX card
- for FSR 3, AMD's FidelityFX SDK source (its API, Vulkan backend and FSR 3
  upscaler, MIT), which the configure step fetches from AMD's FidelityFX SDK
  repository with `tools/fetch_fidelityfx.sh`, each file pinned by SHA-256
  and patched by `third_party/fidelityfx/patches` (kept in `build/fidelityfx`,
  `FFX_CACHE` elsewhere; it needs `patch`), and DXC's command-line compiler
  (`tools/fetch_dxc.sh linux-cli`, from the same pinned release). The build
  compiles FSR 3's shaders into the permutation headers AMD's source includes
  (`tools/ffx_permutations.py`: every blob through `spirv-val`, so it needs
  SPIRV-Tools' `spirv-val` and `python3`) and links
  `build/libbbhost_fidelityfx_vk.so`, bbhost's FidelityFX library (AMD's
  source with `src/ffx_vk`'s portability files, MIT, not GPL; it exports the
  FidelityFX API alone), which bbhost loads at run time from beside itself.
  `-DBBHOST_FFX=OFF`, or no network, builds without it: FSR is then off on
  Linux and everything else is the same

On Arch Linux the packages are `vulkan-headers vulkan-icd-loader sdl3 ffmpeg
curl zlib spirv-tools`. On Ubuntu 24.04 the distribution's Vulkan headers and
SDL are too old; `tools/ci_build.sh` builds them into a prefix and is the
reference for a from-scratch build there.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j
```

The result is `build/bbhost`, plus the official plugins in `build/plugins/`
and the developer tools (`gcn2spv`, `gcndis`, `drawreplay`, ...).

`-DBBHOST_RELEASE=ON` makes a release build, which by default checks at start
whether a newer release is out and offers to open its page in the browser.

`-DBBHOST_LTO=ON` builds every target with ThinLTO (`-flto=thin`), so the
command processor's calls across files (the render path into the buffer
shadow and the GPU layer) can be inlined: about 3-5% more frame rate where the
command processor is the limit (Kyo's Central Yharnam save on a Radeon 8060S,
~137 to ~143-145 fps; on an RTX 4070 with two Xeon Gold 6230 at 1080p, Old
Yharnam ~100 to ~104 fps and the Cainhurst courtyard ~107 to ~110). Off by
default; the release packages (Windows, Linux and the Steam Deck kit) are
built with it. It applies to the first configure of a build directory, as the
other `-D` options do.

`-DBBHOST_PGO=generate` builds an instrumented bbhost (Clang's IR profiles;
MSYS2 needs `mingw-w64-ucrt-x86_64-compiler-rt`, the version of its clang).
Run it through the places that matter with
`LLVM_PROFILE_FILE=<dir>/run-%p.profraw`; a timed exit (`BBHOST_EXIT_SECONDS`)
or closing the window writes the profile - bbhost writes it itself, since it
ends the process without the runtime's exit handler. Then
`llvm-profdata merge -o bbhost.profdata <dir>/*.profraw`, and
`-DBBHOST_PGO=<absolute path>/bbhost.profdata` (with `-DBBHOST_LTO=ON`) builds
the optimized one in a build directory of its own. With two headless runs at
Kyo's Central Yharnam save (640x360 and 1080p) as the profile, where the
command processor is the limit on a Radeon 8060S: 148 and 136 fps against 134
and 124 for the same build without it, alternating (+10%). A profile outlives
small changes: a function it no longer matches is built as without one.
`tools/pgo_fit.py <build log> pgo/bbhost.proftext` says how much of what the
profile counted that is, and in which functions: one new branch in the
renderer's draw function is 9% of it. `tools/ci_build.sh` and
`tools/ci_windows.sh` print it after a build with a profile, with a warning
from 3% on: then record it again.

The release's builds are built with the repository's profiles:
`pgo/bbhost.proftext` for Windows (`CI_PGO=1 tools/ci_windows.sh`, the release
workflow), `pgo/bbhost-linux.proftext` for Linux and the Steam Deck kit
(`CI_PGO=1 tools/ci_build.sh`). Each is recorded with the Clang that builds its
release, since a profile names a function's branches by the shape that Clang
gave it: Clang 22.1.6 for Windows, Ubuntu 24.04's Clang 18 for Linux. Where
another Clang is installed - the release workflow's Arch Linux container has
the newest - `tools/ci_windows.sh` takes the profile's from Arch's archive
(`tools/fetch_clang.sh`, which pins it): the newest, 23.1.7, could not use the
profile of about twice as many functions. A profile recorded with another
Clang goes in together with that version there.
They are LLVM's text form, which any later `llvm-profdata` reads, with the source tree
it was recorded in written `@SRC@` - a file-local function's name carries its
source's absolute path (about 40% of them), so a profile used from another
checkout would miss those. `tools/pgo_store.sh <profdata> <tree it was built
from> [linux]` stores a new one; `tools/pgo_use.sh <out.profdata> [tree
[linux]]` makes the `.profdata` for a tree. Record it again before a release (an instrumented
build from a clean tree, headless runs in the places that limit the frame -
Kyo's Central Yharnam house, the clinic, the burning Hunter's Dream - with
`BBHOST_RUN_COMMIT=0 BBHOST_GXVK_BUFFERS=0`: a profile with the run commit's
parts in it was no faster. Each run's `occlusion totals` line at exit must
say what a player's does - most of the tested pairs occluded: on AMD's driver
the game's culling tests are `counted by fragments`, since its occlusion
queries go unanswered whenever another window is in front, and a recording
made with `BBHOST_OCCLUSION_FRAGMENTS=0`, or with a bbhost from before that
counting, records the game culling nothing unless every run has a borderless
or fullscreen window of its own. A headless run has no display to take its
frame rate from, and Display-Limited settles at 60: give the runs that are not
held to 60 the rate a window's display would have, above 60
(`BBHOST_UNCAPPED_FPS=180`; the log's `frame rate:` line says it), or the code
that runs only above 60 - the render queue's cut - goes unrecorded. What only a
window runs stays unrecorded headless: the presenter's pacing, the window's
events and keys, and frame generation, which needs a window's swapchain. A
profiling build
(`BBHOST_TRACY`) is never the one to check: its zones change the functions)
and check it against the build without it.

The Linux profile is recorded in an Ubuntu 24.04 container or root with
`libclang-rt-18-dev` beside `tools/ci_build.sh`'s packages, LTO off as for
Windows, from headless runs at the players' defaults in the places above, on a
graphics card and on a Steam Deck. The instrumented Linux build counts no
values (`-disable-vp`): that counting may allocate, and the decompiled leaves
run on the game's FS, where the host's allocator must not be called.
Its first one gave a Steam Deck 2-6% more frames than the same build without it
(1280x800, headless, uncapped, alternating: Old Yharnam +6.1%, Central Yharnam
+2.2%, Vicar Amelia's room +2.8%, the Nightmare of Mensis +2.9%).

A ThreadSanitizer build (`-DCMAKE_CXX_FLAGS=-fsanitize=thread`, the same in
`CMAKE_C_FLAGS` and the linker flags) runs with the write watch off unless
`BBHOST_WRITE_WATCH=1`: a write fault inside one of ThreadSanitizer's atomics on
guest memory makes it wait on its own lock, which stopped such builds at the
first loading screen. On a software driver (`VK_DRIVER_FILES`) with
`BBHOST_RENDER_MIN=1` - everything recorded, no draw or dispatch given to the
GPU, so a black picture with the host's threads at work as in play - a place
takes about five minutes. Most of its reports are guest memory the game's own
threads share; one where a draw pool's thread (`bb-list0`) meets the command
processor in a table of the host's is a fault.

## Windows (cross-compiled)

Requirements on the Linux machine: Clang, lld and llvm tools, the mingw-w64
sysroot (`x86_64-w64-mingw32`), and wine for running the tests and the smoke
run.

```sh
tools/win_deps.sh       # once: zlib, SDL3, libcurl (schannel), ffmpeg and SPIRV-Tools for the target
cmake -S . -B build-win -G Ninja -DCMAKE_TOOLCHAIN_FILE=cmake/mingw-toolchain.cmake \
      -DCMAKE_PREFIX_PATH=$PWD/build/win-deps/prefix -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build-win
```

The result is `build-win/bbhost.exe`, a single static executable that needs
only the system DLLs and the GPU driver's `vulkan-1.dll` (and, for the HLSL
shader path, `dxcompiler.dll` beside it, which the package carries).
SPIRV-Tools gives it the SPIR-V validator the HLSL path uses; shader liveness,
which the Linux build also takes from SPIRV-Tools, is left out of the Windows
build until it has been run there. It is linked at a
fixed base (`0x600000000`) because the game's memory windows are reserved at
fixed addresses before anything else runs.

Thread-local storage is native unless the sysroot's libstdc++ was built with
emulated TLS and its headers name those `thread_local`s directly (Ubuntu's
mingw-w64 GCC 13: its `thread_local`s are `__emutls_v.*` symbols, and
`std::call_once` fails to link without the flag). The toolchain file looks for
those symbols in that `libstdc++.a`, then in `bits/os_defines.h`: a libstdc++
that defines `_GLIBCXX_NO_EXTERN_THREAD_LOCAL` (Arch's GCC 16, the release
container) keeps emulated TLS inside the library but reaches it through
functions, so code built against it needs no flag. It adds `-femulated-tls`
only when the symbols are there and that define is not; the configure log
says which (`mingw-toolchain: emulated TLS ON|OFF`), and
`-DMINGW_EMULATED_TLS=ON` or `OFF` decides it by hand. Emulated TLS turns
every `thread_local` access into a call to `__emutls_get_address`. With the
flag on for every build (December 2026), the release exe had 2,857 such calls,
recording a draw took 65-81% longer, and an RTX 3070 Ti Laptop ran 16-30%
fewer frames a second. `llvm-objdump -d bbhost.debug.exe | grep -c
'call.*__emutls_get_address'` should be 1 for a release built in the Arch
container: libstdc++'s own `std::call_once`.

`tools/win_syntax_check.sh <file>` checks one source file for the Windows
target while editing; `tools/win_tests.sh` builds and runs the low-level host
tests (calling-convention thunks, TLS, `setjmp`/`longjmp`, `va_list`) under
wine.

## Tests

```sh
cd build && ctest --output-on-failure
```

Tests that read game files skip unless `BBHOST_APP0` names the game folder
(the one that contains `dvdroot_ps4`). No game file is ever part of the
repository.

`cmake --build build --target smoke` boots the game to the title screen and
checks the log for crashes and unimplemented system calls; it needs a
configured `bbhost.toml` with the game paths (see [running.md](running.md)).
The Windows build has the same target under wine (`build-win`, target
`smoke`).

`build/gcn2spv --check <dvdroot_ps4>/shader/*.dcx` translates and validates
every shader in the game's shader bundles.

`bbhost --compile-selftest DIR` (ctest's `shader_compile_e2e`) runs the setup
window's **Compile shaders now** end to end: bbhost started again as the
window starts it, with children that pretend the compile (no GPU, no game
files; the folder, eboot and configuration they use are made in `DIR`), whose
lines arrive, end without a newline, are lost after the first ones, or never
come. The Windows build runs it under wine the same way; started with no
file or pipe for its output, it opens a console as a double-clicked
`bbhost.exe` does.

`bbhost --options-selftest DIR` (ctest's `options_file_test`) reads an
options file as an earlier version wrote it and writes it back, the way a run
does, in `DIR`'s own `bbhost-options.toml` (never the player's): Character
motion's `Velocity map`, Off's name until v0.2.32, reads as Off and is
written back as `Off`.

## Packages

| Target or script | Produces |
|---|---|
| `cmake --build build-win --target package-win` | `build/win/bbhost-win-<rev>.zip`, and the unstripped `.debug.exe` for symbolising crash reports |
| `tools/package_linux.sh <bbhost> <outdir>` | a Linux tarball (built with `tools/linux_portable_build.sh` for a portable binary) |
| `tools/package_steamdeck.sh` | the Linux package with the Steam Deck's settings |
| `tools/package_plugins.sh` | the official plugins with their signatures |
| `tools/package_playtest.sh` | tester kits for a playtest on a dev server, built by hand |
| `tools/package_hlsl_sweep.sh` | a kit that runs the HLSL path's driver-acceptance sweep (`gcn2hlsl --sweep`) on another machine's GPU, built by hand ([rendering.md](rendering.md)) |

Every package carries the DirectX Shader Compiler for the HLSL shader path
beside the executable: `libdxcompiler.so` (Linux, Steam Deck) or the x64
`dxcompiler.dll` (Windows) from DXC's own GitHub release, unmodified, with its
licences in `licenses/dxc` (`third_party/dxc`). `tools/fetch_dxc.sh` pins the
release by tag and checks both the archive and the library by SHA-256; the
CI tests compile the HLSL printer's tests with the same library, and
`tools/check_release_bundle.sh` fails a release without it or with DXC's
DXIL validator (`dxil.dll`, which SPIR-V does not need and whose licence is
not open). A new DXC version is a new pin and the HLSL path's checks run
again with it.

The release workflow (`.github/workflows/release.yml`) builds the Windows,
Linux and Steam Deck packages from a `v*` tag, signs `SHA256SUMS` and the
official plugins with the release key, and publishes the release that bbhost's
update check looks for. The bare executables it attaches are named the same in
every release (`bbhost.exe`, and `bbhost` for Linux), so a shortcut or a Steam
entry pointing at one keeps working when it is replaced. The packages pick no
server, so they play on the live server (`https://thehuntersdream.com`),
bbhost's default; `tools/check_release_bundle.sh` fails a release whose
packages would go anywhere else, or that carries a playtest kit.

The Windows package carries the upscalers' runtime beside `bbhost.exe`
(`tools/fetch_upscalers.sh`): AMD's FidelityFX DLLs and NVIDIA's
`nvngx_dlss.dll`, each from its maker's repository at a pinned tag and
SHA-256 with its licence, and Numity1504's `upscaler_bridge.dll`. The Linux
package carries DLSS the same way: the NGX bridge the build made and NVIDIA's
`libnvidia-ngx-dlss.so.310.9.16` (`tools/fetch_ngx.sh runtime`), with their
licences in `licenses/dlss`, `licenses/ngx_bridge` and
`licenses/upscaler_bridge`; the Steam Deck kit leaves them out. The Linux
package and the Steam Deck kit carry FSR 3: the FidelityFX library the build
made, from the same SDK tag as the Windows DLLs (so both run FSR 3.1.6), with
AMD's licence and bbhost's in `licenses/fidelityfx` - and FSR 4: AMD's loader
and upscaler DLLs, the Windows package's own two (`tools/fetch_upscalers.sh
--fsr4`; `BBHOST_PACKAGE_FSR4=0 tools/package_linux.sh` leaves them out, 32 MB of
the tarball). A development build finds them beside `build/bbhost` after
`tools/fetch_upscalers.sh --fsr4 build`. None of NVIDIA's or
AMD's files is in the repository, and bbhost itself links none of their code.
`tools/check_release_bundle.sh` fails a release whose Windows or Linux
package or Steam Deck kit lacks its files, or whose Steam Deck kit has DLSS's.

The Windows and Linux packages (and so the Steam Deck kit) carry the pipeline
list beside the executable, `pipeline-list.bin`: every pipeline a tour of the
whole game drew, which a first start builds before the player reaches it
([full-tour.md](full-tour.md)). It is an asset of its own release, and
`tools/fetch_pipeline_list.sh` downloads it pinned by tag and SHA-256 (kept in
`build/pipeline-list`). `BBHOST_PACKAGE_PIPELINE_LIST=<file>` packs a local
list instead, `BBHOST_PIPELINE_LIST_FETCH=0` leaves it out (a development
kit), and `tools/check_release_bundle.sh` fails a release whose packages lack
the pinned list. The pin is `pipeline-list-v5`, a pre-release of its own with
1141 pipelines (32 of them the GPU particles' geometry-shader pipelines)
and 8 compute records: 650 for every start, 245 for Colour precision at Full
and 246 for Reduced. With the pin left empty, the packages carry no list and
the check asks for none.

## Continuous integration

`.github/workflows/build.yml` runs `tools/ci_build.sh` (a Linux build from
scratch on Ubuntu 24.04, with the tests) and the Windows cross build on every
push and pull request.
