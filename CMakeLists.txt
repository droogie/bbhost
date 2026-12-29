cmake_minimum_required(VERSION 3.20)
project(bbhost LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(WIN32 AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  message(FATAL_ERROR
    "bbhost must be built with Clang on Windows so guest SysV functions can be implemented with __attribute__((sysv_abi)).")
endif()

# BBHOST_LTO=ON: ThinLTO across every target. The command processor's draw
# path crosses files at every step (render.cpp into buffer_shadow.cpp and
# gpu.cpp - the shadow's lookups, locate, the twins' and copy versions'
# checks), and calls it cannot inline otherwise: Kyo's Central Yharnam save on
# the Radeon 8060S, CP-bound, went from ~137 to ~143-144 fps; on an RTX 4070
# with two Xeon Gold 6230, 1080p, Old Yharnam +3.7% and the Cainhurst
# courtyard +3.1%. Off by default; the release packages are built with it
# (.github/workflows/release.yml).
option(BBHOST_LTO "build with ThinLTO (-flto=thin)" OFF)
if(BBHOST_LTO)
  add_compile_options(-flto=thin)
  add_link_options(-flto=thin)
endif()

# BBHOST_PGO=generate: an instrumented build, whose run writes a profile at its
# exit (LLVM_PROFILE_FILE names it; main.cpp writes it before the process ends,
# which skips the runtime's own exit handler). BBHOST_PGO=<file.profdata>: a
# build optimized by such a profile (llvm-profdata merge -o file.profdata
# *.profraw). Clang's IR profiles; MSYS2 needs mingw-w64-ucrt-x86_64-compiler-rt.
set(BBHOST_PGO "" CACHE STRING "profile-guided optimization: generate, or the .profdata file to use")
if(BBHOST_PGO STREQUAL "generate")
  add_compile_options(-fprofile-generate)
  add_link_options(-fprofile-generate)
  add_compile_definitions(BBHOST_PGO_GENERATE=1)
  if(NOT WIN32)
    # No value profiling under Linux: its runtime call may allocate, and the
    # decompiled leaves run on the game's FS, where the host's allocator would
    # read the game's thread block as its own.
    add_compile_options("SHELL:-mllvm -disable-vp=true")
  endif()
elseif(BBHOST_PGO)
  add_compile_options(-fprofile-use=${BBHOST_PGO} -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date)
  add_link_options(-fprofile-use=${BBHOST_PGO})
  if(NOT WIN32)
    # Recorded without values (above): none looked for either, or each source
    # warns that its functions' value sites are missing.
    add_compile_options("SHELL:-mllvm -disable-vp=true")
  endif()
endif()

# LibAtrac9 (MIT, https://github.com/Thealexbarney/LibAtrac9): ATRAC9 decoding for sceAjm.
file(GLOB LIBATRAC9_SOURCES third_party/libatrac9/C/src/*.c)
add_library(atrac9 STATIC ${LIBATRAC9_SOURCES})
target_include_directories(atrac9 PUBLIC third_party/libatrac9/C/src)
set_target_properties(atrac9 PROPERTIES C_STANDARD 99 POSITION_INDEPENDENT_CODE ON)
target_compile_options(atrac9 PRIVATE -w)

# Monocypher (BSD-2-Clause or CC0, https://monocypher.org): Ed25519 signature
# checks for the official plugins (host/plugins.cpp, host/updater.cpp).
add_library(monocypher STATIC third_party/monocypher/monocypher.c third_party/monocypher/monocypher-ed25519.c)
target_include_directories(monocypher PUBLIC third_party/monocypher)
set_target_properties(monocypher PROPERTIES C_STANDARD 99 POSITION_INDEPENDENT_CODE ON)

# Sea Islands shader decoder and the offline tools built on it.
find_package(ZLIB REQUIRED)
add_library(gcn STATIC src/gcn/decode.cpp src/gcn/container.cpp src/gcn/spirv.cpp src/gcn/half.cpp src/gcn/translate.cpp src/gcn/lift.cpp src/gcn/image_dims.cpp src/gcn/wave.cpp src/gcn/names.cpp src/gcn/hlsl.cpp src/gcn/masked_writes.cpp src/gcn/range_guards.cpp src/gcn/gs_vertex.cpp)
target_include_directories(gcn PUBLIC src)
target_link_libraries(gcn PUBLIC ZLIB::ZLIB)
add_executable(gcndis tools/gcndis.cpp)
target_link_libraries(gcndis PRIVATE gcn)
find_library(SPIRV_TOOLS_LIB SPIRV-Tools)
# The headers: the system's on Linux, the dependency prefix's in the Windows
# cross build (tools/win_deps.sh), where the toolchain searches only the
# sysroot and the prefix.
find_path(SPIRV_TOOLS_INCLUDE_DIR spirv-tools/libspirv.hpp)
if(SPIRV_TOOLS_LIB AND NOT SPIRV_TOOLS_INCLUDE_DIR)
  set(SPIRV_TOOLS_LIB "")
endif()
if(SPIRV_TOOLS_LIB)
  include_directories(SYSTEM ${SPIRV_TOOLS_INCLUDE_DIR})
  add_executable(gcn2spv tools/gcn2spv.cpp)
  target_link_libraries(gcn2spv PRIVATE gcn ${SPIRV_TOOLS_LIB})
  # The lifted shaders as HLSL, compiled with DXC (loaded at run time) and checked.
  find_package(Threads REQUIRED)
  add_executable(gcn2hlsl tools/gcn2hlsl.cpp src/host/dxc.cpp)
  target_link_libraries(gcn2hlsl PRIVATE gcn ${SPIRV_TOOLS_LIB} ${CMAKE_DL_LIBS} Threads::Threads)
endif()


add_executable(bbhost
  src/main.cpp
  src/core/memory.cpp
  src/core/write_watch.cpp
  src/core/access_watch.cpp
  src/core/elf.cpp
  src/core/imports.cpp
  src/core/thunk.cpp
  src/core/portable.cpp
  src/core/paced_file.cpp
  src/core/inflate_stream.cpp
  src/core/host_clock.cpp
  src/core/futex.cpp
  src/core/win_vm.cpp
  src/core/linux_vm.cpp
  src/core/win_watch.cpp
  src/host/win_crash.cpp
  src/host/plugins.cpp
  src/host/draw_hooks.cpp
  src/host/task_hooks.cpp
  src/host/script_hooks.cpp
  src/host/chr_hooks.cpp
  src/host/render_hooks.cpp
  src/host/shader_overrides.cpp
  src/host/scene_look.cpp
  src/core/tls_rewrite.cpp
  src/core/legacy_cpu.cpp
  src/core/legacy_cpu_code.cpp
  src/core/config.cpp
  src/core/trophies.cpp
  src/core/mods.cpp
  src/core/config_move.cpp
  src/engine/image_text.cpp
  src/engine/image_changes.cpp
  src/core/sha256.cpp
  src/core/sfo.cpp
  src/core/image_file.cpp
  src/host/gs_emit_gate.cpp
  src/engine/guest.cpp
  src/engine/patch_manifest.cpp
  src/engine/patch_manifest_file.cpp
  src/engine/gx_resources.cpp
  src/engine/texture_origin.cpp
  src/engine/texture_mods.cpp
  src/engine/gx_state.cpp
  src/engine/params.cpp
  src/engine/paramdef.cpp
  src/engine/lua_events.cpp
  src/engine/event_flags.cpp
  src/engine/player_data.cpp
  src/engine/world_chr.cpp
  src/engine/chr_rate.cpp
  src/engine/playlog.cpp
  src/engine/sos_signs.cpp
  src/engine/change_appearance.cpp
  src/engine/esd.cpp
  src/engine/menu_steps.cpp
  src/engine/rebirth.cpp
  src/engine/rebirth_script.cpp
  src/engine/dream_mirror_layout.cpp
  src/engine/facegen_jobs.cpp
  src/engine/chara_id.cpp
  src/engine/five_players.cpp
  src/engine/phantom_hp.cpp
  src/engine/auto_replenish.cpp
  src/engine/maiden_events.cpp
  src/engine/option_menu.cpp
  src/engine/plugin_dialog.cpp
  src/engine/menu_assets.cpp
  src/engine/menu_pointer.cpp
  src/engine/menu_close.cpp
  src/engine/matching_region.cpp
  src/engine/key_prompts.cpp
  src/engine/yebis.cpp
  src/engine/yebis_bind.cpp
  src/engine/graphics_patch.cpp
  src/engine/scene_copy.cpp
  src/engine/font_handle_set.cpp
  src/engine/live_resolution.cpp
  src/engine/render_scale.cpp
  src/engine/loading.cpp
  src/engine/world_pause.cpp
  src/engine/camera.cpp
  src/engine/mouse_camera.cpp
  src/engine/mouse_camera_stubs.cpp
  src/engine/fmod_probe.cpp
  src/engine/fmod_ring.cpp
  src/engine/sf_text_layout.cpp
  src/engine/hud_layout.cpp
  src/engine/menu_memory.cpp
  src/engine/frame_rate.cpp
  src/engine/safe_place.cpp
  src/engine/light_angles.cpp
  src/engine/nav_faces.cpp
  src/engine/frame_tick.cpp
  src/engine/sound_wake.cpp
  src/engine/cloth_wind.cpp
  src/engine/shadow_cadence.cpp
  src/engine/frame_pool.cpp
  src/engine/sf_heap_probe.cpp
  src/engine/debug_menu.cpp
  src/engine/summon_invite.cpp
  src/engine/np_test.cpp
  src/net/account.cpp
  src/net/http.cpp
  src/net/session.cpp
  src/net/stun.cpp
  src/net/nat_probe.cpp
  src/net/nat_job.cpp
  src/hle/np_matching2.cpp
  src/hle/np_signaling.cpp
  src/host/window.cpp
  src/host/text_entry.cpp
  src/host/overlay.cpp
  src/host/present_pass.cpp
  src/host/ingame_menu.cpp
  src/host/plugin_panel.cpp
  src/host/plugin_menu.cpp
  src/host/game_font.cpp
  src/host/game_menu_art.cpp
  src/host/controls_page.cpp
  src/host/trophy_card.cpp
  src/host/framegen.cpp
  src/host/options.cpp
  src/host/updater.cpp
  src/host/discord_presence.cpp
  src/host/update_verify.cpp
  src/host/bindings.cpp
  src/host/audio.cpp
  src/host/audio_crush.cpp
  src/host/frame_stats.cpp
  src/host/pace_trace.cpp
  src/host/slow_calls.cpp
  src/host/draw_digest.cpp
  src/host/perf_meter.cpp
  src/host/perf_graphs.cpp
  src/host/main_wait.cpp
  src/host/sampler.cpp
  src/host/foreign_hooks.cpp
  src/hle/runtime.cpp
  src/hle/libc.cpp
  src/hle/guest_console.cpp
  src/hle/sysv_va.cpp
  src/hle/pthread.cpp
  src/hle/sync.cpp
  src/hle/kernel.cpp
  src/hle/fs.cpp
  src/hle/save_commit.cpp
  src/hle/fios.cpp
  src/hle/dialog.cpp
  src/hle/avplayer.cpp
  src/hle/video.cpp
  src/hle/gnm.cpp
  src/hle/gnm_exec.cpp
  src/host/host_lists.cpp
  src/host/list_resolve.cpp
  src/host/gxvk_lists.cpp
  src/host/gxvk_lists_leaf.cpp
  src/host/gxvk_lists_pool.cpp
  src/host/cache_rw.cpp
  src/host/cb_capture.cpp
  src/host/cb_proof.cpp
  src/host/gxvk_census.cpp
  src/host/gxvk_buffers.cpp
  src/host/gxvk_arena.cpp
  src/host/gxvk_heapsnap.cpp
  src/hle/gx_trace.cpp
  src/hle/audio.cpp
  src/hle/net.cpp
  src/hle/http.cpp
  src/hle/ajm.cpp
  src/hle/system.cpp
  src/host/label_landing.cpp
  src/host/host_completions.cpp
  src/host/gxvk_list_token.cpp
)

target_include_directories(bbhost PRIVATE src include ${CMAKE_BINARY_DIR}/gen third_party/upscaler_bridge third_party/fidelityfx)
# The port's menu strings, built in (engine/menu_assets.cpp makes the message
# bundle from them at start): tools/pc_option_messages.tsv as a string literal.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tools/pc_option_messages.tsv)
file(READ ${CMAKE_SOURCE_DIR}/tools/pc_option_messages.tsv BBHOST_PC_MESSAGES)
file(WRITE ${CMAKE_BINARY_DIR}/gen/pc_option_messages.inc "R\"tsv(${BBHOST_PC_MESSAGES})tsv\"\n")
target_link_libraries(bbhost PRIVATE ZLIB::ZLIB)

# The git revision the binary logs on its first line (build/gen/bbhost_version.h,
# rewritten by every build only when it changes): a crash report from a
# machine names the build to symbolize it against.
add_custom_target(bbhost_version
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_SOURCE_DIR} -DOUT=${CMAKE_BINARY_DIR}/gen/bbhost_version.h
          -P ${CMAKE_SOURCE_DIR}/cmake/version.cmake
  BYPRODUCTS ${CMAKE_BINARY_DIR}/gen/bbhost_version.h)
add_dependencies(bbhost bbhost_version)
# The translator's sources without their comments and spacing (build/gen/gcn_source_hash.h): the
# tessellation, geometry and export stages' cache entries are keyed by it (cmake/gcn_source_hash.cmake).
add_custom_target(bbhost_gcn_source_hash
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_SOURCE_DIR} -DOUT=${CMAKE_BINARY_DIR}/gen/gcn_source_hash.h
          -P ${CMAKE_SOURCE_DIR}/cmake/gcn_source_hash.cmake
  BYPRODUCTS ${CMAKE_BINARY_DIR}/gen/gcn_source_hash.h)
add_dependencies(bbhost bbhost_gcn_source_hash)

# The Windows exe's icon, manifest (UTF-8 as its code page) and version details.
if(WIN32)
  enable_language(RC)
  target_sources(bbhost PRIVATE res/bbhost.rc)
  set_source_files_properties(res/bbhost.rc PROPERTIES
    OBJECT_DEPENDS "${CMAKE_SOURCE_DIR}/res/bbhost.ico;${CMAKE_SOURCE_DIR}/res/bbhost.manifest;${CMAKE_BINARY_DIR}/gen/bbhost_version.h")
endif()

# The example plugins (examples/plugins, include/bbhost_plugin.h): built beside
# bbhost (build/hello.so or .dll), never into build/plugins/ - where every run
# would list and load them - and in no package (tools/package_plugins.sh names
# the official plugins). hello is built with bbhost, so the API's first example
# keeps compiling.
add_library(bb_plugin_hello MODULE examples/plugins/hello/hello.c)
target_include_directories(bb_plugin_hello PRIVATE include)
set_target_properties(bb_plugin_hello PROPERTIES OUTPUT_NAME hello PREFIX "")
# The main loop's points (plugin API 32), in C++; under Windows with its own C++
# runtime, as the official plugins.
add_library(bb_plugin_frame_points MODULE examples/plugins/frame_points/frame_points.cpp)
target_include_directories(bb_plugin_frame_points PRIVATE include)
set_target_properties(bb_plugin_frame_points PROPERTIES OUTPUT_NAME frame_points PREFIX "" CXX_STANDARD 17)
if(WIN32)
  target_link_options(bb_plugin_frame_points PRIVATE -static)
endif()
# The scripts' lines (plugin API 32), the same way.
add_library(bb_plugin_script_lines MODULE examples/plugins/script_lines/script_lines.cpp)
target_include_directories(bb_plugin_script_lines PRIVATE include)
set_target_properties(bb_plugin_script_lines PROPERTIES OUTPUT_NAME script_lines PREFIX "" CXX_STANDARD 17)
if(WIN32)
  target_link_options(bb_plugin_script_lines PRIVATE -static)
endif()
# A character's own time (plugin API 33), the same way.
add_library(bb_plugin_own_time MODULE examples/plugins/own_time/own_time.cpp)
target_include_directories(bb_plugin_own_time PRIVATE include)
set_target_properties(bb_plugin_own_time PROPERTIES OUTPUT_NAME own_time PREFIX "" CXX_STANDARD 17)
if(WIN32)
  target_link_options(bb_plugin_own_time PRIVATE -static)
endif()
# The in-game menu example (plugin API 29, docs/plugins.md's In-game menus,
# which holds it whole - plugin_menu_docs_test checks they are the same).
add_library(bb_plugin_menu_example MODULE examples/plugins/menu/menu.c)
target_include_directories(bb_plugin_menu_example PRIVATE include)
set_target_properties(bb_plugin_menu_example PROPERTIES OUTPUT_NAME menu PREFIX "")

# The shader overrides' example (plugin API 27, examples/plugins/shader_tint):
# built only when asked for (and by its test).
add_library(shader_tint_probe MODULE EXCLUDE_FROM_ALL examples/plugins/shader_tint/shader_tint.c)
target_include_directories(shader_tint_probe PRIVATE include)
set_target_properties(shader_tint_probe PROPERTIES OUTPUT_NAME shader_tint PREFIX "")
# The per-draw hook's example (plugin API 31, examples/plugins/draw_probe): built
# only when asked for (and by its test).
find_package(Threads REQUIRED)
add_library(draw_probe MODULE EXCLUDE_FROM_ALL examples/plugins/draw_probe/draw_probe.c)
target_include_directories(draw_probe PRIVATE include)
target_link_libraries(draw_probe PRIVATE Threads::Threads)
set_target_properties(draw_probe PROPERTIES OUTPUT_NAME draw_probe PREFIX "" C_STANDARD 11)

# Official plugins (docs/plugins.md): C++ against
# include/bbhost (sdk.hpp), built to build/plugins next to the example. On
# Windows each carries its own C++ runtime, so a DLL needs nothing beside it.
function(bb_plugin name)
  add_library(bb_plugin_${name} MODULE ${ARGN})
  target_include_directories(bb_plugin_${name} PRIVATE include)
  target_compile_features(bb_plugin_${name} PRIVATE cxx_std_17)
  set_target_properties(bb_plugin_${name} PROPERTIES OUTPUT_NAME ${name} PREFIX ""
    CXX_VISIBILITY_PRESET hidden LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/plugins)
  if(WIN32)
    target_link_options(bb_plugin_${name} PRIVATE -static -static-libgcc -static-libstdc++)
  endif()
endfunction()
bb_plugin(randomizer plugins/randomizer/randomizer.cpp)
bb_plugin(boss_rush plugins/boss_rush/boss_rush.cpp)
bb_plugin(mutators plugins/mutators/mutators.cpp)
bb_plugin(quake plugins/quake/quake.cpp)
bb_plugin(lohit plugins/lohit/lohit.cpp)
bb_plugin(ps1 plugins/ps1/ps1.cpp)
bb_plugin(iso plugins/iso/iso.cpp)
bb_plugin(hunter_cam plugins/hunter_cam/hunter_cam.cpp)
# The Debug Menu plugin carries its glyphs (plugins/debug_menu/font14.bin,
# tools/make_debug_font.py) as bytes: build/gen/debug_font14.inc, rewritten
# only when the file changes.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/plugins/debug_menu/font14.bin)
file(READ ${CMAKE_SOURCE_DIR}/plugins/debug_menu/font14.bin BB_FONT14_HEX HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," BB_FONT14_BYTES "${BB_FONT14_HEX}")
file(WRITE ${CMAKE_BINARY_DIR}/gen/debug_font14.inc.new "${BB_FONT14_BYTES}\n")
configure_file(${CMAKE_BINARY_DIR}/gen/debug_font14.inc.new ${CMAKE_BINARY_DIR}/gen/debug_font14.inc COPYONLY)
# ... and its English (plugins/debug_menu/strings_en.tsv) as a string.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/plugins/debug_menu/strings_en.tsv)
file(READ ${CMAKE_SOURCE_DIR}/plugins/debug_menu/strings_en.tsv BB_DEBUG_MENU_EN)
file(WRITE ${CMAKE_BINARY_DIR}/gen/debug_menu_strings_en.inc.new "R\"tsv(${BB_DEBUG_MENU_EN})tsv\"\n")
configure_file(${CMAKE_BINARY_DIR}/gen/debug_menu_strings_en.inc.new ${CMAKE_BINARY_DIR}/gen/debug_menu_strings_en.inc COPYONLY)
bb_plugin(debug_menu plugins/debug_menu/debug_menu.cpp)
target_include_directories(bb_plugin_debug_menu PRIVATE ${CMAKE_BINARY_DIR}/gen)

target_link_libraries(bbhost PRIVATE atrac9 monocypher)
# A release build (the release workflow) looks for updates by default; one
# built from source only when update.check says so.
# BBHOST_TRACY=<Tracy's source tree, v0.15.0>: a profiling build - the Tracy
# profiler's client built in and the zones of core/profile.h on (each busy
# thread's loop, its waits and spins apart from its work, the draws, the timed
# driver calls, a frame mark at each flip). Never a release. Read with Tracy's
# own tools of the same version (tracy-capture, tracy-profiler,
# tracy-csvexport); docs/performance.md, "Tracy".
set(BBHOST_TRACY "" CACHE PATH "Tracy's source tree: a profiling build with its zones on")
if(BBHOST_TRACY)
  target_sources(bbhost PRIVATE ${BBHOST_TRACY}/public/TracyClient.cpp)
  target_include_directories(bbhost PRIVATE ${BBHOST_TRACY}/public)
  # On demand: nothing is kept until tracy-capture or the profiler connects, so a capture is the window it is started for.
  target_compile_definitions(bbhost PRIVATE BBHOST_TRACY=1 TRACY_ENABLE TRACY_ON_DEMAND TRACY_NO_FRAME_IMAGE)
  if(WIN32)
    target_link_libraries(bbhost PRIVATE ws2_32 dbghelp)
  endif()
endif()

option(BBHOST_RELEASE "build a release: updates are checked for by default" OFF)
# A release never carries Tracy's client: a cache left from a profiling build stops the configure here.
if(BBHOST_RELEASE AND BBHOST_TRACY)
  message(FATAL_ERROR "BBHOST_TRACY is a profiling build's, never a release's: configure with -DBBHOST_TRACY= (empty)")
endif()
if(BBHOST_RELEASE)
  target_compile_definitions(bbhost PRIVATE BBHOST_RELEASE_BUILD=1)
endif()
if(UNIX)
  target_link_libraries(bbhost PRIVATE pthread dl m)
elseif(WIN32)
  # hle/net.cpp, net/session.cpp; timeBeginPeriod; WaitOnAddress (core/futex.cpp)
  target_link_libraries(bbhost PRIVATE ws2_32 winmm synchronization version)
  # The SysV convention our guest-facing functions follow lets a leaf keep
  # data in the 128 bytes below rsp, and on Windows an exception - a
  # write-watch fault in a decomp leaf's write, say - builds its frame right
  # there (decomp/sfx/ribbons.cpp). Clang leaves it out on this target today;
  # the flag makes sure no compiler does.
  target_compile_options(bbhost PRIVATE -mno-red-zone)
  # The image must stay out of the guest's fixed windows (4-10 GiB CPU dmem,
  # 0xff00000000 GPU alias): a fixed base above them, no ASLR.
  target_link_options(bbhost PRIVATE -Wl,--image-base=0x600000000 -Wl,--disable-dynamicbase)
  # A GUI program: Windows opens no console for it. The log takes a file, a
  # pipe or the terminal it was started with, or a console it makes when
  # Tooling and logging is on (main.cpp, log_console); off, there is no window.
  target_link_options(bbhost PRIVATE -Wl,--subsystem,windows)
endif()

find_package(CURL QUIET)
if(CURL_FOUND)
  message(STATUS "bbhost: libcurl ${CURL_VERSION_STRING} found; sceHttp is real")
  target_compile_definitions(bbhost PRIVATE BBHOST_HAVE_CURL=1)
  target_link_libraries(bbhost PRIVATE CURL::libcurl)
endif()

find_package(SDL3 CONFIG QUIET)
# Movies (sceAvPlayer stage 2): ffmpeg as an optional LGPL dynamic dependency.
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(FFMPEG IMPORTED_TARGET libavcodec libavformat libavutil libswscale libswresample)
endif()
if(FFMPEG_FOUND)
  message(STATUS "bbhost: ffmpeg found; movies decode")
  target_compile_definitions(bbhost PRIVATE BBHOST_HAVE_FFMPEG=1)
  target_link_libraries(bbhost PRIVATE PkgConfig::FFMPEG)
else()
  message(STATUS "bbhost: ffmpeg not found; movies are skipped")
endif()

find_package(Vulkan QUIET)
if(Vulkan_FOUND)
  # Draw capture manifests and raw-texel comparison.
  add_library(replay_common STATIC src/replay/json.cpp src/replay/compare.cpp)
  target_include_directories(replay_common PUBLIC src)
  target_link_libraries(replay_common PUBLIC Vulkan::Headers)
  target_sources(bbhost PRIVATE src/host/gpu.cpp src/host/overlay_layers.cpp src/host/gpu_busy.cpp src/host/gpu_memtrack.cpp src/host/transfer_census.cpp src/host/gpu_mutex.cpp src/host/buffer_shadow.cpp src/host/gxvk_vk.cpp src/host/gxvk_homes_vk.cpp src/host/recorder.cpp src/host/bindless.cpp src/host/render.cpp src/host/vertex_snap.cpp src/host/vertex_cutaway.cpp src/host/pixel_cutaway.cpp src/host/textures.cpp src/host/depth_copy.cpp src/host/indirect_clamp.cpp src/host/fsr.cpp src/host/upscaler.cpp src/host/upscaler_ffx.cpp src/host/upscale_pass.cpp src/host/ssr_pass.cpp src/host/glitch.cpp src/host/occlusion.cpp src/host/draw_capture.cpp src/host/stream_selftest.cpp
                                src/host/nativeplus.cpp
                                src/host/copy_census.cpp src/host/copy_compare.cpp src/host/post_tiles.cpp src/host/glow_regions.cpp src/host/merge_draws.cpp src/host/grading_table.cpp src/host/motion_tiles.cpp src/host/front_compare.cpp src/host/mw_copies.cpp
                                src/host/vertex_affine.cpp src/host/recipe_table.cpp src/host/mesh_runs.cpp src/host/mesh_table.cpp
                               src/host/mesh_thread.cpp src/host/home_bytes.cpp src/host/draw_runs.cpp src/host/draw_runs_check.cpp src/host/card_limit.cpp
                                src/host/translation_cache.cpp src/host/dxc.cpp src/host/shader_bundles.cpp)
  target_link_libraries(bbhost PRIVATE Vulkan::Vulkan gcn replay_common)
  # FSR 4 on Linux through AMD's own Windows DLLs (host/pe_loader.h; experimental, off unless
  # linux_fsr4 is on): x86-64 only, the DLLs' architecture.
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_sources(bbhost PRIVATE src/host/pe_loader.cpp)
  endif()
  # The render probe (plugin API 27's frame info, render hooks and
  # anti-aliasing claim checked on the GPU: examples/plugins/render_probe): an
  # example and a test aid, built beside bbhost, never into plugins/ - where
  # every run would load it - and in no package (tools/package_plugins.sh names
  # the official ones). A test kit copies it into its own plugins folder.
  add_library(render_probe MODULE examples/plugins/render_probe/render_probe.cpp)
  target_include_directories(render_probe PRIVATE include examples/plugins/render_probe)
  target_compile_features(render_probe PRIVATE cxx_std_17)
  target_link_libraries(render_probe PRIVATE Vulkan::Headers)
  set_target_properties(render_probe PROPERTIES PREFIX "" CXX_VISIBILITY_PRESET hidden)
  if(WIN32)
    target_link_options(render_probe PRIVATE -static -static-libgcc -static-libstdc++)
  endif()
  # The SPIR-V validator: the HLSL path validates the modules DXC compiled
  # without its own validator (a sample's run-time offset; host/translation_cache.cpp).
  # Without it those keep the lift.
  if(SPIRV_TOOLS_LIB)
    target_compile_definitions(bbhost PRIVATE BBHOST_HAVE_SPIRV_TOOLS=1)
    target_link_libraries(bbhost PRIVATE ${SPIRV_TOOLS_LIB})
  endif()
  # Which user-data tables a no-fallback shader still reads, from the SPIRV-Tools
  # optimizer; without it every table is built - every GX draw's user data in
  # full, each table's pointer into GX's ring, and the draw pool's list mode
  # stops at each constant buffer read through one. Windows too: the prefix
  # (tools/win_deps.sh) builds the optimizer at the Linux builds' tag.
  target_sources(bbhost PRIVATE src/host/shader_liveness.cpp)
  find_library(SPIRV_TOOLS_OPT_LIB SPIRV-Tools-opt)
  if(SPIRV_TOOLS_LIB AND SPIRV_TOOLS_OPT_LIB)
    target_compile_definitions(bbhost PRIVATE BBHOST_HAVE_SPIRV_OPT=1)
    target_link_libraries(bbhost PRIVATE ${SPIRV_TOOLS_OPT_LIB} ${SPIRV_TOOLS_LIB})
  endif()
  # gcn2hlsl --sweep: each module built into the renderer's pipelines on a
  # device, for the driver's verdict (tools/pipeline_probe.h).
  if(TARGET gcn2hlsl)
    target_sources(gcn2hlsl PRIVATE tools/pipeline_probe.cpp)
    target_compile_definitions(gcn2hlsl PRIVATE GCN2HLSL_HAVE_VULKAN=1)
    target_link_libraries(gcn2hlsl PRIVATE Vulkan::Vulkan)
  endif()
  # The HLSL path against the lift on random inputs (run it on lavapipe).
  add_executable(hlsl_equiv tools/hlsl_equiv.cpp src/host/dxc.cpp)
  target_include_directories(hlsl_equiv PRIVATE src)
  target_link_libraries(hlsl_equiv PRIVATE gcn Vulkan::Vulkan ${CMAKE_DL_LIBS})
  # Offline replay of BBHOST_CAPTURE_DRAW captures.
  add_executable(drawreplay tools/drawreplay.cpp src/core/sha256.cpp)
  target_include_directories(drawreplay PRIVATE src)
  target_link_libraries(drawreplay PRIVATE replay_common Vulkan::Vulkan)
  if(SPIRV_TOOLS_LIB)
    target_compile_definitions(drawreplay PRIVATE DRAWREPLAY_HAVE_SPIRV_TOOLS=1)
    target_link_libraries(drawreplay PRIVATE ${SPIRV_TOOLS_LIB})
    # Lift a captured draw's pixel shader.
    add_executable(gcnlift tools/gcnlift.cpp)
    target_link_libraries(gcnlift PRIVATE gcn replay_common ${SPIRV_TOOLS_LIB})
  endif()
else()
  target_sources(bbhost PRIVATE src/host/gpu_stub.cpp)
endif()
if(SDL3_FOUND AND Vulkan_FOUND)
  message(STATUS "bbhost: SDL3 ${SDL3_VERSION} + Vulkan found; building the window shell")
  target_compile_definitions(bbhost PRIVATE BBHOST_HAVE_SDL3=1)
  target_link_libraries(bbhost PRIVATE SDL3::SDL3 Vulkan::Vulkan)
  # The setup window (host/launcher.h): Dear ImGui (MIT,
  # https://github.com/ocornut/imgui, third_party/imgui/VERSION) on SDL3's 2D renderer.
  add_library(imgui STATIC third_party/imgui/imgui.cpp third_party/imgui/imgui_draw.cpp
    third_party/imgui/imgui_tables.cpp third_party/imgui/imgui_widgets.cpp
    third_party/imgui/backends/imgui_impl_sdl3.cpp third_party/imgui/backends/imgui_impl_sdlrenderer3.cpp
    third_party/imgui/backends/imgui_impl_vulkan.cpp)
  target_include_directories(imgui PUBLIC third_party/imgui)
  target_link_libraries(imgui PUBLIC SDL3::SDL3 Vulkan::Vulkan)
  target_compile_options(imgui PRIVATE -w)
  target_sources(bbhost PRIVATE src/host/launcher.cpp src/host/launcher_ui.cpp src/host/plugin_ui.cpp src/host/shader_compile.cpp
                                src/host/nativeplus_present.cpp src/host/nativeplus_menu.cpp)
  # The setup window's backgrounds (res/launcher-art/*.png: Kyo's screenshots,
  # their light only, coloured by the palette at load; one picked each start),
  # taken in whole by the assembler's .incbin: build/gen/launcher_art.inc,
  # rewritten only when the folder's list changes. Too many bytes for the
  # hex text the debug menu's font is carried as. The labels are global: under
  # LTO the code reading them can land in another module than the asm.
  file(GLOB BB_LAUNCHER_ART CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/res/launcher-art/*.png)
  list(SORT BB_LAUNCHER_ART)
  set(BB_LAUNCHER_ART_ASM "")
  set(BB_LAUNCHER_ART_DECL "")
  set(BB_LAUNCHER_ART_LIST "")
  set(i 0)
  foreach(png IN LISTS BB_LAUNCHER_ART)
    string(APPEND BB_LAUNCHER_ART_ASM ".globl bb_launcher_art_${i}, bb_launcher_art_${i}_end\nbb_launcher_art_${i}:\n.incbin \"${png}\"\nbb_launcher_art_${i}_end:\n")
    string(APPEND BB_LAUNCHER_ART_DECL "extern \"C\" const unsigned char bb_launcher_art_${i}[], bb_launcher_art_${i}_end[];\n")
    string(APPEND BB_LAUNCHER_ART_LIST "    {bb_launcher_art_${i}, bb_launcher_art_${i}_end},\n")
    math(EXPR i "${i} + 1")
  endforeach()
  file(WRITE ${CMAKE_BINARY_DIR}/gen/launcher_art.inc.new
    "#ifdef _WIN32\n#define BB_ART_SECTION \".section .rdata,\\\"dr\\\"\\n\"\n#else\n#define BB_ART_SECTION \".section .rodata\\n\"\n#endif\n"
    "asm(BB_ART_SECTION R\"asm(\n.balign 16\n${BB_LAUNCHER_ART_ASM}.text\n)asm\");\n#undef BB_ART_SECTION\n"
    "${BB_LAUNCHER_ART_DECL}const ArtPng kArtPngs[] = {\n${BB_LAUNCHER_ART_LIST}};\n")
  configure_file(${CMAKE_BINARY_DIR}/gen/launcher_art.inc.new ${CMAKE_BINARY_DIR}/gen/launcher_art.inc COPYONLY)
  set_source_files_properties(src/host/launcher_ui.cpp PROPERTIES OBJECT_DEPENDS "${BB_LAUNCHER_ART}")
  target_link_libraries(bbhost PRIVATE imgui)
  set_source_files_properties(src/host/window.cpp PROPERTIES COMPILE_OPTIONS "-Wno-missing-field-initializers")
  set_source_files_properties(src/host/overlay.cpp src/host/present_pass.cpp src/host/nativeplus_present.cpp PROPERTIES COMPILE_OPTIONS "-Wno-missing-field-initializers")
  set_source_files_properties(src/host/ingame_menu.cpp PROPERTIES COMPILE_OPTIONS "-Wno-missing-field-initializers")
  set_source_files_properties(src/host/buffer_shadow.cpp PROPERTIES COMPILE_OPTIONS "-Wno-missing-field-initializers")
  set_source_files_properties(src/host/depth_copy.cpp src/host/copy_compare.cpp src/host/post_tiles.cpp src/host/glow_regions.cpp src/host/grading_table.cpp src/host/motion_tiles.cpp src/host/front_compare.cpp src/host/mw_copies.cpp src/host/indirect_clamp.cpp src/host/fsr.cpp src/host/glitch.cpp src/host/occlusion.cpp PROPERTIES COMPILE_OPTIONS "-Wno-missing-field-initializers")
else()
  message(STATUS "bbhost: SDL3/Vulkan not found; headless only")
endif()

# NVIDIA DLSS on Linux: bbhost's NGX bridge (src/ngx_bridge, MIT, not GPL: it
# links NVIDIA's NGX SDK), libbbhost_ngx_bridge.so beside bbhost, which bbhost
# loads at run time (host/upscaler.cpp) as the Windows build loads
# Numity1504's upscaler_bridge.dll - bbhost itself never links NVIDIA's code.
# NVIDIA's headers and static library come from its DLSS repository at a
# pinned tag, each checked by SHA-256 (tools/fetch_ngx.sh, kept in NGX_CACHE,
# build/ngx by default); never in the repository. BBHOST_NGX=OFF, or the files
# not fetched (offline): no bridge, and DLSS stays off on Linux. The DLSS
# runtime it needs at run time (libnvidia-ngx-dlss.so.<version>) the package
# fetches; for a build here, tools/fetch_ngx.sh runtime build.
if(UNIX AND NOT APPLE AND Vulkan_FOUND)
  option(BBHOST_NGX "build the NGX bridge (DLSS on Linux) with NVIDIA's NGX SDK, fetched pinned by tools/fetch_ngx.sh" ON)
  if(BBHOST_NGX)
    set(BBHOST_NGX_SDK ${CMAKE_BINARY_DIR}/ngx-sdk)
    execute_process(COMMAND ${CMAKE_SOURCE_DIR}/tools/fetch_ngx.sh sdk ${BBHOST_NGX_SDK}
      RESULT_VARIABLE ngx_rc OUTPUT_VARIABLE ngx_out ERROR_VARIABLE ngx_err TIMEOUT 600)
    execute_process(COMMAND ${CMAKE_SOURCE_DIR}/tools/fetch_ngx.sh --tag OUTPUT_VARIABLE ngx_tag OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(ngx_rc EQUAL 0 AND EXISTS ${BBHOST_NGX_SDK}/lib/libnvsdk_ngx.a)
      find_package(Threads REQUIRED)
      add_library(bbhost_ngx_bridge MODULE src/ngx_bridge/ngx_bridge.cpp src/ngx_bridge/bridge_core.cpp)
      target_include_directories(bbhost_ngx_bridge PRIVATE third_party/upscaler_bridge ${BBHOST_NGX_SDK}/include)
      string(REGEX REPLACE "^v" "" ngx_version "${ngx_tag}")
      target_compile_definitions(bbhost_ngx_bridge PRIVATE NGX_BRIDGE_SDK="${ngx_version}")
      target_compile_features(bbhost_ngx_bridge PRIVATE cxx_std_17)
      # NVIDIA's headers' own initialisers.
      target_compile_options(bbhost_ngx_bridge PRIVATE -Wno-missing-field-initializers -Wno-missing-braces)
      target_link_libraries(bbhost_ngx_bridge PRIVATE Vulkan::Headers ${BBHOST_NGX_SDK}/lib/libnvsdk_ngx.a ${CMAKE_DL_LIBS} Threads::Threads m)
      # One symbol out (ub_get_api), NVIDIA's library's kept in, and nothing left unresolved.
      target_link_options(bbhost_ngx_bridge PRIVATE -Wl,--exclude-libs,ALL
        -Wl,--version-script=${CMAKE_SOURCE_DIR}/src/ngx_bridge/exports.map -Wl,-z,defs)
      set_target_properties(bbhost_ngx_bridge PROPERTIES OUTPUT_NAME bbhost_ngx_bridge PREFIX lib
        CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        LINK_DEPENDS ${CMAKE_SOURCE_DIR}/src/ngx_bridge/exports.map)
      add_dependencies(bbhost bbhost_ngx_bridge)
      message(STATUS "bbhost: NVIDIA's NGX SDK ${ngx_version}; building the NGX bridge (DLSS on Linux), ${CMAKE_BINARY_DIR}/libbbhost_ngx_bridge.so")
    else()
      string(STRIP "${ngx_err}" ngx_err)
      string(REPLACE "\n" "; " ngx_err "${ngx_err}")
      message(STATUS "bbhost: NVIDIA's NGX SDK not fetched (${ngx_err}); no NGX bridge: DLSS stays off on Linux")
    endif()
  else()
    message(STATUS "bbhost: BBHOST_NGX=OFF; no NGX bridge: DLSS stays off on Linux")
  endif()
endif()

# AMD FSR 3 on Linux: bbhost's build of AMD's FidelityFX library (src/ffx_vk,
# MIT), libbbhost_fidelityfx_vk.so beside bbhost, which bbhost loads at run
# time (host/upscaler_ffx.cpp) as the Windows build uses AMD's signed DLLs.
# AMD's sources - the FidelityFX API, its Vulkan backend and FSR 3 - come from
# its repository at a pinned tag, each file checked by SHA-256 and patched by
# third_party/fidelityfx/patches (tools/fetch_fidelityfx.sh, kept in FFX_CACHE,
# build/fidelityfx by default); never in the repository. Their compute shaders
# are compiled here into the permutation headers the sources include
# (tools/ffx_permutations.py, with the command-line DXC of tools/fetch_dxc.sh
# linux-cli, kept in DXC_CACHE, every blob checked by spirv-val). BBHOST_FFX=OFF,
# or anything of it missing (offline, no spirv-val): no library, and FSR stays
# off on Linux.
if(UNIX AND NOT APPLE AND Vulkan_FOUND)
  option(BBHOST_FFX "build bbhost's FidelityFX library (FSR 3 on Linux) from AMD's SDK, fetched pinned by tools/fetch_fidelityfx.sh" ON)
  if(BBHOST_FFX)
    find_package(Python3 COMPONENTS Interpreter)
    find_package(Threads REQUIRED)
    find_program(BBHOST_SPIRV_VAL spirv-val)
    set(BBHOST_FFX_SDK ${CMAKE_BINARY_DIR}/fidelityfx-sdk)
    set(BBHOST_FFX_DXC ${CMAKE_BINARY_DIR}/dxc-cli)
    execute_process(COMMAND ${CMAKE_SOURCE_DIR}/tools/fetch_fidelityfx.sh sdk ${BBHOST_FFX_SDK}
      RESULT_VARIABLE ffx_rc OUTPUT_VARIABLE ffx_out ERROR_VARIABLE ffx_err TIMEOUT 900)
    execute_process(COMMAND ${CMAKE_SOURCE_DIR}/tools/fetch_dxc.sh linux-cli ${BBHOST_FFX_DXC}
      RESULT_VARIABLE dxc_rc OUTPUT_VARIABLE dxc_out ERROR_VARIABLE dxc_err TIMEOUT 900)
    execute_process(COMMAND ${CMAKE_SOURCE_DIR}/tools/fetch_fidelityfx.sh --tag OUTPUT_VARIABLE ffx_tag OUTPUT_STRIP_TRAILING_WHITESPACE)
    set(ffx_kit ${BBHOST_FFX_SDK}/Kits/FidelityFX)
    if(NOT ffx_rc EQUAL 0)
      string(STRIP "${ffx_err}" ffx_why)
    elseif(NOT dxc_rc EQUAL 0)
      string(STRIP "DXC's command-line compiler: ${dxc_err}" ffx_why)
    elseif(NOT Python3_FOUND OR NOT BBHOST_SPIRV_VAL)
      set(ffx_why "python3 and spirv-val are needed to make its shaders")
    else()
      set(ffx_why "")
    endif()
    if(ffx_why STREQUAL "")
      # The shaders: the headers the SDK's *_shaderblobs.cpp includes, made
      # together by one run of the generator, which rewrites only what changed.
      set(ffx_blobs_cpp ${ffx_kit}/upscalers/fsr3/internal/ffx_fsr3upscaler_shaderblobs.cpp)
      set(ffx_gen ${CMAKE_BINARY_DIR}/ffx-permutations)
      file(STRINGS ${ffx_blobs_cpp} ffx_includes REGEX "^#include <.*_permutations\\.h>")
      set(ffx_headers "")
      foreach(line ${ffx_includes})
        string(REGEX REPLACE "^#include <(.*)>.*$" "${ffx_gen}/\\1" header "${line}")
        list(APPEND ffx_headers ${header})
      endforeach()
      file(GLOB_RECURSE ffx_shader_sources ${ffx_kit}/upscalers/fsr3/internal/shaders/*.hlsl ${ffx_kit}/upscalers/fsr3/include/gpu/*.h
        ${ffx_kit}/api/internal/gpu/*.h ${ffx_kit}/framegeneration/*.h)
      add_custom_command(OUTPUT ${ffx_gen}/ffx_permutations.stamp ${ffx_headers}
        COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/ffx_permutations.py --sdk ${ffx_kit} --dxc ${BBHOST_FFX_DXC}/bin/dxc
          --out ${ffx_gen} --spirv-val ${BBHOST_SPIRV_VAL} --compress --stamp ${ffx_gen}/ffx_permutations.stamp
        DEPENDS ${CMAKE_SOURCE_DIR}/tools/ffx_permutations.py ${ffx_blobs_cpp} ${ffx_kit}/upscalers/fsr3/internal/ffx_fsr3upscaler.cpp
          ${ffx_shader_sources} ${BBHOST_FFX_DXC}/bin/dxc
        COMMENT "FidelityFX: FSR 3's shader permutations (DXC, spirv-val)" VERBATIM)
      set(ffx_sources ${ffx_kit}/api/internal/ffx_api.cpp ${ffx_kit}/api/internal/ffx_assert.cpp ${ffx_kit}/api/internal/ffx_message.cpp
        ${ffx_kit}/api/internal/ffx_object_management.cpp ${ffx_kit}/api/internal/ffx_query_fallback.cpp ${ffx_kit}/backend/vk/ffx_backends_vk.cpp
        ${ffx_kit}/backend/vk/ffx_vk.cpp ${ffx_kit}/upscalers/fsr3/internal/ffx_fsr3upscaler.cpp ${ffx_blobs_cpp}
        ${ffx_kit}/upscalers/fsr3/internal/ffx_provider_fsr3upscale.cpp)
      add_library(bbhost_fidelityfx_vk MODULE ${ffx_sources} src/ffx_vk/ffx_providers_vk.cpp ${ffx_gen}/ffx_permutations.stamp)
      set_source_files_properties(${ffx_blobs_cpp} PROPERTIES OBJECT_DEPENDS "${ffx_headers}")
      target_include_directories(bbhost_fidelityfx_vk PRIVATE src/ffx_vk/include ${ffx_gen} ${ffx_kit} ${ffx_kit}/api/internal ${ffx_kit}/api/include)
      target_compile_definitions(bbhost_fidelityfx_vk PRIVATE FFX_BACKEND_VK FFX_UPSCALER)
      # AMD's sources as they are: MSVC's literal suffixes (ui64) take
      # -fms-extensions, src/ffx_vk/ffx_linux.h the rest; its MSVC pragmas and
      # deprecations are AMD's. A float handed to int abs() fails the build
      # (ffx_linux.h says why).
      target_compile_options(bbhost_fidelityfx_vk PRIVATE -fms-extensions -include ${CMAKE_SOURCE_DIR}/src/ffx_vk/ffx_linux.h
        -Wno-unknown-pragmas -Wno-unknown-warning-option -Wno-deprecated-declarations -Werror=absolute-value)
      target_link_libraries(bbhost_fidelityfx_vk PRIVATE Vulkan::Vulkan ZLIB::ZLIB Threads::Threads m)
      # The five API functions out, libstdc++ and libgcc inside, nothing left
      # unresolved: the library needs only the Vulkan loader, zlib and glibc.
      target_link_options(bbhost_fidelityfx_vk PRIVATE -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL
        -Wl,--version-script=${CMAKE_SOURCE_DIR}/src/ffx_vk/exports.map -Wl,-z,defs)
      set_target_properties(bbhost_fidelityfx_vk PROPERTIES OUTPUT_NAME bbhost_fidelityfx_vk PREFIX lib
        CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        LINK_DEPENDS ${CMAKE_SOURCE_DIR}/src/ffx_vk/exports.map)
      add_dependencies(bbhost bbhost_fidelityfx_vk)
      message(STATUS "bbhost: AMD's FidelityFX SDK ${ffx_tag}; building the FidelityFX library (FSR 3 on Linux), ${CMAKE_BINARY_DIR}/libbbhost_fidelityfx_vk.so")
    else()
      string(REPLACE "\n" "; " ffx_why "${ffx_why}")
      message(STATUS "bbhost: no FidelityFX library (${ffx_why}): FSR stays off on Linux")
    endif()
  else()
    message(STATUS "bbhost: BBHOST_FFX=OFF; no FidelityFX library: FSR stays off on Linux")
  endif()
endif()

# The game's functions as ours (src/decomp, docs/decomp.md), one folder per
# engine area. A leaf runs on the game's thread state, where FS may be the
# game's, so no decomp file reads the stack protector's canary through it; and
# ours reproduces the game's floating point bit for bit, so nothing is fused
# into a multiply-add.
set(BBHOST_DECOMP_SOURCES
  src/decomp/decomp.cpp
  src/decomp/insn.cpp
  src/decomp/areas.cpp
  src/decomp/events/flag_store.cpp
  src/decomp/events/interpreter.cpp
  src/decomp/player/player_data.cpp
  src/decomp/items/item_lots.cpp
  src/decomp/talk/evaluator.cpp
  src/decomp/talk/commands.cpp
  src/decomp/chalice/ritual.cpp
  src/decomp/camera/follow_camera.cpp
  src/decomp/gx/flush_wait.cpp
  src/decomp/gx/block_reclaim.cpp
  src/decomp/gx/block_release.cpp
  src/decomp/gx/pool_check.cpp
  src/decomp/gx/arena_retire.cpp
  src/decomp/gx/rename_wait.cpp
  src/decomp/gx/drain_token.cpp
  src/decomp/gx/query_token.cpp
  src/decomp/gx/dead_packets.cpp
  src/decomp/gx/labels.cpp
  src/decomp/gx/dma.cpp
  src/decomp/gx/constant_engine.cpp
  src/decomp/gx/draw.cpp
  src/decomp/gx/command_list.cpp
  src/decomp/gx/present.cpp
  src/decomp/gx/resources.cpp
  src/decomp/gx/water_gate.cpp
  src/decomp/gx/blink.cpp
  src/decomp/gx/upload_heap.cpp
  src/decomp/gx/render_queue.cpp
  src/decomp/gx/job_barrier.cpp
  src/decomp/gx/movie_draw.cpp
  src/decomp/gnmx/cue.cpp
  src/decomp/yebis/gnm.cpp
  src/decomp/yebis/context.cpp
  src/decomp/yebis/ppfx.cpp
  src/decomp/yebis/ppfx_setters.cpp
  src/decomp/yebis/clear.cpp
  src/decomp/memory/game_memcpy.cpp
  src/decomp/memory/ez_copy.cpp
  src/decomp/files/unpack.cpp
  src/decomp/sfx/ribbons.cpp
  src/decomp/sfx/step_gate.cpp
  src/decomp/sfx/node_update.cpp
  src/decomp/sfx/node_emit.cpp
  src/decomp/sfx/camera_quad.cpp
  src/decomp/sync/adaptive_mutex.cpp
  src/decomp/sync/ez_work.cpp
  src/decomp/sync/job_group.cpp
  src/decomp/tasks/runner.cpp
  src/decomp/physics/ragdoll_drive.cpp
  src/decomp/chr/chr_frame.cpp
  src/decomp/chr/replay_manipulator.cpp
  src/decomp/chr/chr_sync.cpp
  src/decomp/chr/move_blend.cpp
  src/decomp/input/pad_vibration.cpp
)
target_sources(bbhost PRIVATE ${BBHOST_DECOMP_SOURCES})
set_source_files_properties(${BBHOST_DECOMP_SOURCES} PROPERTIES COMPILE_OPTIONS "-fno-stack-protector;-ffp-contract=off")
# The packed files' unpacker runs in a decomp leaf (src/decomp/files/unpack.cpp).
set_source_files_properties(src/core/inflate_stream.cpp PROPERTIES COMPILE_OPTIONS "-fno-stack-protector")
# The host lists record from decomp leaves, on the game's threads with the game's FS.
set_source_files_properties(src/host/host_lists.cpp PROPERTIES COMPILE_OPTIONS "-fno-stack-protector")
# Stage 4's census records from decomp leaves too (host/gxvk_lists.h).
set_source_files_properties(src/host/gxvk_lists_leaf.cpp PROPERTIES COMPILE_OPTIONS "-fno-stack-protector")
# The follow camera's step is the game's own AVX, intrinsic for intrinsic
# (every CPU that runs the eboot has AVX).
set_property(SOURCE src/decomp/camera/follow_camera.cpp APPEND PROPERTY COMPILE_OPTIONS -mavx)

if(MSVC)
  target_compile_options(bbhost PRIVATE /W4)
else()
  target_compile_options(bbhost PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

enable_testing()
add_executable(libc_abi_test tests/libc_abi_test.cpp)
target_include_directories(libc_abi_test PRIVATE src)
target_compile_features(libc_abi_test PRIVATE cxx_std_17)
if(WIN32 AND CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
  set_property(TARGET libc_abi_test PROPERTY CROSSCOMPILING_EMULATOR wine)
endif()
add_test(NAME libc_abi_test COMMAND libc_abi_test)
add_executable(libc_stdio_test tests/libc_stdio_test.cpp src/hle/sysv_va.cpp)
target_include_directories(libc_stdio_test PRIVATE src)
target_compile_features(libc_stdio_test PRIVATE cxx_std_17)
find_package(Threads REQUIRED)
target_link_libraries(libc_stdio_test PRIVATE Threads::Threads)
if(WIN32 AND CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
  set_property(TARGET libc_stdio_test PROPERTY CROSSCOMPILING_EMULATOR wine)
endif()
add_test(NAME libc_stdio_test COMMAND libc_stdio_test)
# Retained signaling transports and reused Matching2 member slots; real NP
# and peer-table code, with controlled HTTP, UDP and callback boundaries.
add_executable(np_signaling_identity_test tests/np_signaling_identity_test.cpp
  tests/np_signaling_session_fixture.cpp tests/np_signaling_matching2_fixture.cpp src/replay/json.cpp)
target_include_directories(np_signaling_identity_test PRIVATE src include)
target_compile_features(np_signaling_identity_test PRIVATE cxx_std_17)
target_link_libraries(np_signaling_identity_test PRIVATE Threads::Threads)
if(WIN32)
  target_link_libraries(np_signaling_identity_test PRIVATE ws2_32)
endif()
if(WIN32 AND CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
  set_property(TARGET np_signaling_identity_test PROPERTY CROSSCOMPILING_EMULATOR wine)
endif()
add_test(NAME np_signaling_identity_test COMMAND np_signaling_identity_test)
set_tests_properties(np_signaling_identity_test PROPERTIES TIMEOUT 30)
# A second activation of a live connection: answered like the first.
add_executable(np_signaling_reactivate_test tests/np_signaling_reactivate_test.cpp
  tests/np_signaling_session_fixture.cpp tests/np_signaling_matching2_fixture.cpp src/replay/json.cpp)
target_include_directories(np_signaling_reactivate_test PRIVATE src include)
target_compile_features(np_signaling_reactivate_test PRIVATE cxx_std_17)
target_link_libraries(np_signaling_reactivate_test PRIVATE Threads::Threads)
if(WIN32)
  target_link_libraries(np_signaling_reactivate_test PRIVATE ws2_32)
endif()
if(WIN32 AND CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
  set_property(TARGET np_signaling_reactivate_test PROPERTY CROSSCOMPILING_EMULATOR wine)
endif()
add_test(NAME np_signaling_reactivate_test COMMAND np_signaling_reactivate_test)
set_tests_properties(np_signaling_reactivate_test PROPERTIES TIMEOUT 30)
add_executable(libc_errno_test tests/libc_errno_test.cpp)
target_include_directories(libc_errno_test PRIVATE src)
target_compile_features(libc_errno_test PRIVATE cxx_std_17)
if(WIN32 AND CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
  set_property(TARGET libc_errno_test PROPERTY CROSSCOMPILING_EMULATOR wine)
endif()
add_test(NAME libc_errno_test COMMAND libc_errno_test)
add_executable(guest_console_test tests/guest_console_test.cpp src/hle/guest_console.cpp)
target_include_directories(guest_console_test PRIVATE src)
target_compile_features(guest_console_test PRIVATE cxx_std_17)
if(WIN32 AND CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
  set_property(TARGET guest_console_test PROPERTY CROSSCOMPILING_EMULATOR wine)
endif()
add_test(NAME guest_console_test COMMAND guest_console_test)
# A save written whole or not at all: the commit at unmount, and a kill at
# each of its steps with the recovery after it (hle/save_commit.h; a child
# process forked on Linux, the test run again on Windows).
add_executable(save_commit_test tests/save_commit_test.cpp src/hle/save_commit.cpp)
target_include_directories(save_commit_test PRIVATE src)
target_compile_features(save_commit_test PRIVATE cxx_std_17)
if(WIN32 AND CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
  set_property(TARGET save_commit_test PROPERTY CROSSCOMPILING_EMULATOR wine)
endif()
add_test(NAME save_commit_test COMMAND save_commit_test)
add_executable(libc_wide_test tests/libc_wide_test.cpp src/hle/sysv_va.cpp)
target_include_directories(libc_wide_test PRIVATE src)
if(WIN32 AND CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
  set_property(TARGET libc_wide_test PROPERTY CROSSCOMPILING_EMULATOR wine)
endif()
add_test(NAME libc_wide_test COMMAND libc_wide_test)

if(UNIX)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME world_baseline_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/world_baseline_test.py)
    add_test(NAME area_check_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/area_check_test.py)
    add_test(NAME lift_verify_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lift_verify_test.py)
    add_test(NAME pipeline_list_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/pipeline_list_test.py)
    # tools/upscale_check.py on the reprojection check's log lines (host/upscale_pass.cpp).
    add_test(NAME upscale_check_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/upscale_check_test.py)
    add_test(NAME full_tour_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/full_tour_test.py)
    # tools/pgo_fit.py: how much of the stored profile a build could not use.
    add_test(NAME pgo_fit_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/pgo_fit_test.py)
    # tools/publish_releases.py and tools/announce_release.py: several releases published together, on a pretend GitHub.
    add_test(NAME publish_releases_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/publish_releases_test.py)
    # The Debug Menu plugin's English against the 1.09 eboot: skipped without
    # one (BBHOST_EBOOT, or eboot-109-decrypted.bin in the checkout).
    add_test(NAME debug_menu_strings_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/debug_menu_strings.py check)
    set_tests_properties(debug_menu_strings_test PROPERTIES SKIP_RETURN_CODE 77)
    # The legacy-CPU site table (core/legacy_cpu.h) against the eboot, and
    # every instruction of its code against the supported processors: skipped
    # without the eboot or capstone.
    add_test(NAME legacy_cpu_sites_table_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/legacy_cpu_sites.py check)
    set_tests_properties(legacy_cpu_sites_table_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
  endif()
  # The map-validation probe's tour steps (tools/area_check.py's) on a pretend
  # host. Built beside the tests, never into plugins/, where bbhost would load it.
  add_library(mapval_probe MODULE tools/mapval_plugin.c)
  target_include_directories(mapval_probe PRIVATE include)
  target_link_libraries(mapval_probe PRIVATE m)
  set_target_properties(mapval_probe PROPERTIES PREFIX "")
  add_executable(mapval_probe_test tests/mapval_probe_test.cpp)
  target_include_directories(mapval_probe_test PRIVATE include)
  target_link_libraries(mapval_probe_test PRIVATE ${CMAKE_DL_LIBS})
  add_dependencies(mapval_probe_test mapval_probe)
  add_test(NAME mapval_probe_test COMMAND mapval_probe_test $<TARGET_FILE:mapval_probe>)
  set_tests_properties(mapval_probe_test PROPERTIES SKIP_RETURN_CODE 77)
  # Plugin API 29's world_pause, world_step, pad, pad_take and world_state in a
  # running game, for a harness (tools/api29_probe.c). Built beside the tests,
  # never into plugins/, where bbhost would load it.
  add_library(api29_probe MODULE tools/api29_probe.c)
  target_include_directories(api29_probe PRIVATE include)
  set_target_properties(api29_probe PROPERTIES PREFIX "")
  # The boss rush plugin's travel and fog warp on a pretend host whose loads
  # are slow (plugins/boss_rush): nothing moves the player inside a loading
  # screen, and only a travel that truly fails stops the run.
  add_executable(boss_rush_test tests/boss_rush_test.cpp)
  target_include_directories(boss_rush_test PRIVATE include)
  target_compile_features(boss_rush_test PRIVATE cxx_std_17)
  target_link_libraries(boss_rush_test PRIVATE ${CMAKE_DL_LIBS})
  add_dependencies(boss_rush_test bb_plugin_boss_rush)
  add_test(NAME boss_rush_test COMMAND boss_rush_test $<TARGET_FILE:bb_plugin_boss_rush>)
  # The render probe (examples/plugins/render_probe) on a pretend host and a pretend
  # Vulkan device: what it asks of the device and records, and its own checks.
  if(TARGET render_probe)
    add_executable(render_probe_test tests/render_probe_test.cpp)
    target_include_directories(render_probe_test PRIVATE src include)
    target_compile_features(render_probe_test PRIVATE cxx_std_17)
    target_link_libraries(render_probe_test PRIVATE Vulkan::Headers ${CMAKE_DL_LIBS})
    add_dependencies(render_probe_test render_probe)
    add_test(NAME render_probe_test COMMAND render_probe_test $<TARGET_FILE:render_probe>)
  endif()
  # The PS1 Look plugin on a pretend host (plugins/ps1): the look it asks the
  # host for at the start and as its options change, and none on an older host.
  add_executable(ps1_plugin_test tests/ps1_plugin_test.cpp)
  target_include_directories(ps1_plugin_test PRIVATE include)
  target_compile_features(ps1_plugin_test PRIVATE cxx_std_17)
  target_link_libraries(ps1_plugin_test PRIVATE ${CMAKE_DL_LIBS})
  add_dependencies(ps1_plugin_test bb_plugin_ps1)
  add_test(NAME ps1_plugin_test COMMAND ps1_plugin_test $<TARGET_FILE:bb_plugin_ps1>)
  # The in-game menus' test plugin (tests/plugins/menu_demo.cpp: every part of
  # plugin API 29's menus) on a pretend host, and its menus in the host's panel
  # through the world's states (the game's own interruptions). Built beside the
  # tests, never into plugins/, where bbhost would load it.
  add_library(menu_demo MODULE tests/plugins/menu_demo.cpp)
  target_include_directories(menu_demo PRIVATE include)
  target_compile_features(menu_demo PRIVATE cxx_std_17)
  set_target_properties(menu_demo PROPERTIES PREFIX "")
  add_executable(plugin_menus_test tests/plugin_menus_test.cpp src/host/plugin_menu.cpp src/host/plugin_panel.cpp)
  target_include_directories(plugin_menus_test PRIVATE src include)
  target_compile_features(plugin_menus_test PRIVATE cxx_std_17)
  target_link_libraries(plugin_menus_test PRIVATE ${CMAKE_DL_LIBS})
  add_dependencies(plugin_menus_test menu_demo)
  add_test(NAME plugin_menus_test COMMAND plugin_menus_test $<TARGET_FILE:menu_demo>)
  # The shader overrides' example on a pretend host (examples/plugins/shader_tint):
  # its own source asked for until met, patched, on and off by turns, its
  # strength in its shader data each frame; nothing asked of an older host.
  add_executable(shader_tint_test tests/shader_tint_test.cpp)
  target_include_directories(shader_tint_test PRIVATE include)
  target_compile_features(shader_tint_test PRIVATE cxx_std_17)
  target_link_libraries(shader_tint_test PRIVATE ${CMAKE_DL_LIBS})
  add_dependencies(shader_tint_test shader_tint_probe)
  add_test(NAME shader_tint_test COMMAND shader_tint_test $<TARGET_FILE:shader_tint_probe>)
  # The per-draw hook's example on a pretend host (examples/plugins/draw_probe):
  # a pass hidden, one drawn as lines, a shader's draws of one pass given an
  # edited source, a texture swapped by name, a frame listed; nothing asked of
  # an older host.
  add_executable(draw_probe_test tests/draw_probe_test.cpp)
  target_include_directories(draw_probe_test PRIVATE include)
  target_compile_features(draw_probe_test PRIVATE cxx_std_17)
  target_link_libraries(draw_probe_test PRIVATE ${CMAKE_DL_LIBS})
  add_dependencies(draw_probe_test draw_probe)
  add_test(NAME draw_probe_test COMMAND draw_probe_test $<TARGET_FILE:draw_probe>)
  # The NGX bridge (src/ngx_bridge): its parts without NVIDIA's code always;
  # with the bridge built, the library itself through bbhost's call order, and
  # host/upscaler.cpp's Linux loader with it, under Numity1504's name, under
  # all three names (the first found loads) and with none. A pretend Vulkan (tests/fake_vulkan.h) stands in for the loader, so no
  # driver or GPU is touched.
  if(Vulkan_FOUND)
    add_executable(ngx_bridge_test tests/ngx_bridge_test.cpp src/ngx_bridge/bridge_core.cpp)
    target_include_directories(ngx_bridge_test PRIVATE src third_party/upscaler_bridge)
    target_link_libraries(ngx_bridge_test PRIVATE Vulkan::Headers ${CMAKE_DL_LIBS})
    add_executable(upscaler_load_test tests/upscaler_load_test.cpp src/host/upscaler.cpp src/host/upscaler_ffx.cpp)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
      target_sources(upscaler_load_test PRIVATE src/host/pe_loader.cpp)
    endif()
    target_include_directories(upscaler_load_test PRIVATE src third_party/upscaler_bridge third_party/fidelityfx ${CMAKE_BINARY_DIR}/gen)
    target_link_libraries(upscaler_load_test PRIVATE Vulkan::Headers ${CMAKE_DL_LIBS})
    add_dependencies(upscaler_load_test bbhost_version)
    add_test(NAME upscaler_load_none COMMAND upscaler_load_test none)
    add_test(NAME upscaler_load_layer COMMAND upscaler_load_test none)
    set_tests_properties(upscaler_load_layer PROPERTIES ENVIRONMENT BBHOST_UPSCALE_LAYER=1)
    if(TARGET bbhost_ngx_bridge)
      add_dependencies(ngx_bridge_test bbhost_ngx_bridge)
      add_dependencies(upscaler_load_test bbhost_ngx_bridge)
      add_test(NAME ngx_bridge_test COMMAND ngx_bridge_test $<TARGET_FILE:bbhost_ngx_bridge>)
      add_test(NAME upscaler_load_bridge COMMAND upscaler_load_test bridge $<TARGET_FILE:bbhost_ngx_bridge>)
      add_test(NAME upscaler_load_numity COMMAND upscaler_load_test numity $<TARGET_FILE:bbhost_ngx_bridge>)
      add_test(NAME upscaler_load_order COMMAND upscaler_load_test order $<TARGET_FILE:bbhost_ngx_bridge>)
    else()
      add_test(NAME ngx_bridge_test COMMAND ngx_bridge_test)
    endif()
    # What AMD's library is told of a device's memory (host/ffx_memory.h).
    add_executable(ffx_memory_test tests/ffx_memory_test.cpp)
    target_include_directories(ffx_memory_test PRIVATE src)
    target_link_libraries(ffx_memory_test PRIVATE Vulkan::Headers)
    add_test(NAME ffx_memory_test COMMAND ffx_memory_test)
    # host/upscaler.cpp's FSR on Linux: bbhost's FidelityFX library beside
    # bbhost, alone and with the NGX bridge, and on a device it cannot run on.
    if(TARGET bbhost_fidelityfx_vk)
      add_dependencies(upscaler_load_test bbhost_fidelityfx_vk)
      add_test(NAME upscaler_load_fsr COMMAND upscaler_load_test fsr $<TARGET_FILE:bbhost_fidelityfx_vk>)
      add_test(NAME upscaler_load_fsr_noquad COMMAND upscaler_load_test fsr-noquad $<TARGET_FILE:bbhost_fidelityfx_vk>)
      if(TARGET bbhost_ngx_bridge)
        add_test(NAME upscaler_load_fsr_bridge COMMAND upscaler_load_test fsr $<TARGET_FILE:bbhost_fidelityfx_vk> $<TARGET_FILE:bbhost_ngx_bridge>)
      endif()
    endif()
    # bbhost's FidelityFX library (src/ffx_vk) on a real device - lavapipe in
    # the tests: FSR 3 upscales a jittered synthetic picture, accumulated and
    # with the jitter read as the host means it. Exit 77 without a device.
    if(TARGET bbhost_fidelityfx_vk)
      add_executable(ffx_fsr3_test tests/ffx_fsr3_test.cpp)
      target_include_directories(ffx_fsr3_test PRIVATE third_party/fidelityfx)
      target_link_libraries(ffx_fsr3_test PRIVATE Vulkan::Vulkan ${CMAKE_DL_LIBS})
      target_compile_options(ffx_fsr3_test PRIVATE -Wno-missing-field-initializers)
      add_dependencies(ffx_fsr3_test bbhost_fidelityfx_vk)
      add_test(NAME ffx_fsr3_test COMMAND ffx_fsr3_test $<TARGET_FILE:bbhost_fidelityfx_vk>)
      set_tests_properties(ffx_fsr3_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
  endif()
  add_executable(thunk_args tests/thunk_args.cpp src/core/thunk.cpp src/core/tls_rewrite.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  target_include_directories(thunk_args PRIVATE src)
  target_link_libraries(thunk_args PRIVATE pthread)
  add_test(NAME thunk_args COMMAND thunk_args)
  add_executable(updater_test tests/updater_test.cpp src/host/update_verify.cpp src/replay/json.cpp)
  target_include_directories(updater_test PRIVATE src)
  target_link_libraries(updater_test PRIVATE monocypher)
  add_test(NAME updater_test COMMAND updater_test)
  add_executable(sdk_headers_test tests/sdk_headers_test.cpp)
  target_include_directories(sdk_headers_test PRIVATE include)
  target_compile_features(sdk_headers_test PRIVATE cxx_std_17)
  add_test(NAME sdk_headers_test COMMAND sdk_headers_test)
  # Plugin API 27 (host/render_api.h): a frame's cameras from the view block, its reset and cut test.
  add_executable(render_api_test tests/render_api_test.cpp)
  target_include_directories(render_api_test PRIVATE src include)
  target_compile_features(render_api_test PRIVATE cxx_std_17)
  add_test(NAME render_api_test COMMAND render_api_test)
  # The plugin API's version 27 structures as C: their sizes and places, which plugins are built against.
  add_executable(plugin_abi_test tests/plugin_abi_test.c)
  target_include_directories(plugin_abi_test PRIVATE include)
  set_target_properties(plugin_abi_test PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
  add_test(NAME plugin_abi_test COMMAND plugin_abi_test)
  add_executable(libc_native_test tests/libc_native_test.cpp src/hle/sysv_va.cpp)
  target_include_directories(libc_native_test PRIVATE src)
  target_compile_features(libc_native_test PRIVATE cxx_std_17)
  add_test(NAME libc_native_test COMMAND libc_native_test)
  set_tests_properties(libc_native_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(libc_ctype_test tests/libc_ctype_test.cpp)
  target_include_directories(libc_ctype_test PRIVATE src)
  target_compile_features(libc_ctype_test PRIVATE cxx_std_17)
  add_test(NAME libc_ctype_test COMMAND libc_ctype_test)
  add_executable(libc_random_test tests/libc_random_test.cpp)
  target_include_directories(libc_random_test PRIVATE src)
  target_compile_features(libc_random_test PRIVATE cxx_std_17)
  add_test(NAME libc_random_test COMMAND libc_random_test)
  add_executable(sysv_va_test tests/sysv_va_test.cpp src/hle/sysv_va.cpp)
  target_include_directories(sysv_va_test PRIVATE src)
  add_test(NAME sysv_va_test COMMAND sysv_va_test)
  add_executable(stun_test tests/stun_test.cpp src/net/stun.cpp)
  target_include_directories(stun_test PRIVATE src)
  add_test(NAME stun_test COMMAND stun_test)
  # Datagrams between two P2P sockets through hle/net.cpp, directly and
  # through the relay: the game's split into pieces of whole chunks, others
  # whole up to the largest UDP carries; whole with
  # BBHOST_NET_SPLIT_DATAGRAMS=0 (tests/net_p2p_test.cpp).
  add_executable(net_p2p_test tests/net_p2p_test.cpp src/hle/net.cpp src/net/stun.cpp src/core/futex.cpp)
  target_include_directories(net_p2p_test PRIVATE src)
  target_link_libraries(net_p2p_test PRIVATE pthread)
  add_test(NAME net_p2p_test COMMAND net_p2p_test)
  add_test(NAME net_p2p_whole_test COMMAND net_p2p_test)
  set_tests_properties(net_p2p_whole_test PROPERTIES ENVIRONMENT BBHOST_NET_SPLIT_DATAGRAMS=0)
  set_tests_properties(net_p2p_test net_p2p_whole_test PROPERTIES TIMEOUT 60)
  # The event poller's long polls and generations (net/poll_pacing.h).
  add_executable(poll_pacing_test tests/poll_pacing_test.cpp)
  target_include_directories(poll_pacing_test PRIVATE src)
  target_link_libraries(poll_pacing_test PRIVATE pthread)
  add_test(NAME poll_pacing_test COMMAND poll_pacing_test)
  set_tests_properties(poll_pacing_test PROPERTIES TIMEOUT 60)  # a turn never handed back hangs its threads
  # sceNpScoreSanitizeComment's answer: the character names the game shows
  # under Player Name Display "Name" come back whole (hle/np_score.h).
  add_executable(np_score_test tests/np_score_test.cpp)
  target_include_directories(np_score_test PRIVATE src)
  add_test(NAME np_score_test COMMAND np_score_test)
  # The setup window's sign-in check and relay switch: the server's answers
  # read (net/sign_in_check.h).
  add_executable(sign_in_check_test tests/sign_in_check_test.cpp src/replay/json.cpp)
  target_include_directories(sign_in_check_test PRIVATE src)
  add_test(NAME sign_in_check_test COMMAND sign_in_check_test)
  # The setup window's links out (host/links.h): the addresses, and no browser
  # from a test's window.
  add_executable(launcher_links_test tests/launcher_links_test.cpp)
  target_include_directories(launcher_links_test PRIVATE src)
  add_test(NAME launcher_links_test COMMAND launcher_links_test)
  # The setup window's connection test (net/nat_check.h): the exchange from a
  # port against a test server of its own on loopback - a router that keeps
  # one port, one that changes it, none answering, the first seconds held,
  # every send refused, the port check open, closed and absent, this PC's own
  # address - the server's answers read, and the card's words for each
  # reading, the relay switch's and the P2P port's (~25 s of waits).
  add_executable(nat_check_test tests/nat_check_test.cpp src/net/nat_probe.cpp src/net/stun.cpp src/replay/json.cpp)
  target_include_directories(nat_check_test PRIVATE src)
  target_link_libraries(nat_check_test PRIVATE Threads::Threads)
  add_test(NAME nat_check_test COMMAND nat_check_test)
  set_tests_properties(nat_check_test PROPERTIES TIMEOUT 120)
  add_executable(uncapped_limit_test tests/uncapped_limit_test.cpp)
  target_include_directories(uncapped_limit_test PRIVATE src)
  add_test(NAME uncapped_limit_test COMMAND uncapped_limit_test)
  add_executable(fg_pace_test tests/fg_pace_test.cpp)
  target_include_directories(fg_pace_test PRIVATE src)
  add_test(NAME fg_pace_test COMMAND fg_pace_test)
  add_executable(framegen_inputs_test tests/framegen_inputs_test.cpp)
  target_include_directories(framegen_inputs_test PRIVATE src)
  add_test(NAME framegen_inputs_test COMMAND framegen_inputs_test)
  add_executable(fp_contract_test tests/fp_contract_test.cpp)
  target_link_libraries(fp_contract_test PRIVATE gcn)
  target_include_directories(fp_contract_test PRIVATE src)
  add_test(NAME fp_contract_test COMMAND fp_contract_test)
  add_executable(steady_pace_test tests/steady_pace_test.cpp)
  target_include_directories(steady_pace_test PRIVATE src)
  add_test(NAME steady_pace_test COMMAND steady_pace_test)
  add_executable(draw_path_test tests/draw_path_test.cpp)
  target_include_directories(draw_path_test PRIVATE src)
  add_test(NAME draw_path_test COMMAND draw_path_test)
  add_executable(shader_cache_files_test tests/shader_cache_files_test.cpp)
  target_include_directories(shader_cache_files_test PRIVATE src)
  add_test(NAME shader_cache_files_test COMMAND shader_cache_files_test)
  add_executable(frame_timing_test tests/frame_timing_test.cpp)
  target_include_directories(frame_timing_test PRIVATE src)
  add_test(NAME frame_timing_test COMMAND frame_timing_test)
  add_executable(frame_clock_test tests/frame_clock_test.cpp)
  target_include_directories(frame_clock_test PRIVATE src)
  add_test(NAME frame_clock_test COMMAND frame_clock_test)
  add_executable(sfx_schedule_test tests/sfx_schedule_test.cpp)
  target_include_directories(sfx_schedule_test PRIVATE src)
  add_test(NAME sfx_schedule_test COMMAND sfx_schedule_test)
  add_executable(wind_pace_test tests/wind_pace_test.cpp)
  target_include_directories(wind_pace_test PRIVATE src)
  add_test(NAME wind_pace_test COMMAND wind_pace_test)
  add_executable(cloth_wind_test tests/cloth_wind_test.cpp)
  target_include_directories(cloth_wind_test PRIVATE src)
  add_test(NAME cloth_wind_test COMMAND cloth_wind_test)
  add_executable(shadow_cadence_test tests/shadow_cadence_test.cpp)
  target_include_directories(shadow_cadence_test PRIVATE src)
  add_test(NAME shadow_cadence_test COMMAND shadow_cadence_test)
  add_executable(clear_parts_test tests/clear_parts_test.cpp)
  target_include_directories(clear_parts_test PRIVATE src)
  add_test(NAME clear_parts_test COMMAND clear_parts_test)
  # WAIT_REG_MEM's compare and its can-never-pass rule on synthetic packets
  # (tests/wait_reg_mem_test.cpp).
  add_executable(wait_reg_mem_test tests/wait_reg_mem_test.cpp)
  target_include_directories(wait_reg_mem_test PRIVATE src)
  add_test(NAME wait_reg_mem_test COMMAND wait_reg_mem_test)
  # The slow-call registry without the game: the line, the counts, the test
  # hook and its lock, the cost of a timed call (tests/slow_calls_test.cpp).
  add_executable(slow_calls_test tests/slow_calls_test.cpp src/host/slow_calls.cpp src/core/host_clock.cpp)
  target_include_directories(slow_calls_test PRIVATE src)
  target_link_libraries(slow_calls_test PRIVATE Threads::Threads)
  add_test(NAME slow_calls_test COMMAND slow_calls_test)
  set_tests_properties(slow_calls_test PROPERTIES TIMEOUT 60)
  # FMOD's sound-group ring guard without the game (tests/fmod_ring_test.cpp).
  add_executable(fmod_ring_test tests/fmod_ring_test.cpp)
  target_include_directories(fmod_ring_test PRIVATE src)
  add_test(NAME fmod_ring_test COMMAND fmod_ring_test)
  # The guard for a Scaleform text shown before its layout exists, without the
  # game (tests/sf_text_layout_test.cpp).
  add_executable(sf_text_layout_test tests/sf_text_layout_test.cpp src/hle/sync.cpp src/host/main_wait.cpp src/core/futex.cpp)
  target_include_directories(sf_text_layout_test PRIVATE src)
  target_link_libraries(sf_text_layout_test PRIVATE pthread)
  add_test(NAME sf_text_layout_test COMMAND sf_text_layout_test)
  set_tests_properties(sf_text_layout_test PROPERTIES TIMEOUT 60)  # a lock left held hangs its threads
  add_executable(debug_font_test tests/debug_font_test.cpp)
  target_include_directories(debug_font_test PRIVATE plugins/debug_menu)
  target_compile_definitions(debug_font_test PRIVATE BB_FONT14_PATH="${CMAKE_SOURCE_DIR}/plugins/debug_menu/font14.bin")
  add_test(NAME debug_font_test COMMAND debug_font_test)
  add_executable(image_file_test tests/image_file_test.cpp src/core/image_file.cpp)
  target_include_directories(image_file_test PRIVATE src)
  target_link_libraries(image_file_test PRIVATE ZLIB::ZLIB)
  add_test(NAME image_file_test COMMAND image_file_test)
  add_executable(trophies_test tests/trophies_test.cpp src/core/trophies.cpp)
  target_include_directories(trophies_test PRIVATE src)
  add_test(NAME trophies_test COMMAND trophies_test ${CMAKE_BINARY_DIR}/trophies_test_dir)
  add_executable(config_test tests/config_test.cpp src/core/config.cpp src/core/config_move.cpp src/core/sfo.cpp)
  target_include_directories(config_test PRIVATE src ${CMAKE_BINARY_DIR}/gen)
  target_compile_definitions(config_test PRIVATE CONFIG_MUTANTS)  # the play-log migration's mutants
  add_dependencies(config_test bbhost_version)
  add_test(NAME config_test COMMAND config_test)
  # The mods folder's packages (core/mods.h): both layouts, the load order,
  # the switches and the example mod, in a temporary folder.
  add_executable(mods_test tests/mods_test.cpp src/core/mods.cpp src/core/config.cpp src/core/config_move.cpp src/core/sfo.cpp)
  target_include_directories(mods_test PRIVATE src ${CMAKE_BINARY_DIR}/gen)
  add_dependencies(mods_test bbhost_version)
  add_test(NAME mods_test COMMAND mods_test)
  # The per-user settings folder's move on Linux (core/config_move.h), in
  # temporary folders: a HOME and XDG folders of its own.
  add_executable(config_move_test tests/config_move_test.cpp src/core/config.cpp src/core/config_move.cpp src/core/sfo.cpp)
  target_include_directories(config_move_test PRIVATE src ${CMAKE_BINARY_DIR}/gen)
  target_compile_definitions(config_move_test PRIVATE CONFIG_MOVE_TEST)
  add_dependencies(config_move_test bbhost_version)
  add_test(NAME config_move_test COMMAND config_move_test)
  # The session's online rules: a gameplay patch manifest makes them say modded.
  add_executable(ruleset_test tests/ruleset_test.cpp src/core/config.cpp src/core/config_move.cpp src/core/sfo.cpp)
  target_include_directories(ruleset_test PRIVATE src ${CMAKE_BINARY_DIR}/gen)
  target_compile_definitions(ruleset_test PRIVATE BB_PATCHES_DIR="${CMAKE_SOURCE_DIR}/patches")
  add_dependencies(ruleset_test bbhost_version)
  add_test(NAME ruleset_test COMMAND ruleset_test)
  # The shipped manifests read as the game reads them: the ones on by default
  # are exactly the expected list (Screen Space Reflections stays off).
  add_executable(patch_defaults_test tests/patch_defaults_test.cpp src/engine/patch_manifest_file.cpp src/core/config.cpp src/core/config_move.cpp src/core/sfo.cpp)
  target_include_directories(patch_defaults_test PRIVATE src ${CMAKE_BINARY_DIR}/gen)
  target_compile_definitions(patch_defaults_test PRIVATE BB_PATCHES_DIR="${CMAKE_SOURCE_DIR}/patches")
  add_dependencies(patch_defaults_test bbhost_version)
  add_test(NAME patch_defaults_test COMMAND patch_defaults_test)
  # The rings in video memory the CPU writes only within the heap's budget.
  add_executable(ring_budget_test tests/ring_budget_test.cpp)
  target_include_directories(ring_budget_test PRIVATE src)
  add_test(NAME ring_budget_test COMMAND ring_budget_test)
  # The staged rings' bookkeeping: what a recording's copies take across, against a model of the GPU, with mutants
  # (host/staged_rings.h).
  add_executable(staged_rings_test tests/staged_rings_test.cpp)
  target_include_directories(staged_rings_test PRIVATE src)
  add_test(NAME staged_rings_test COMMAND staged_rings_test)
  add_executable(vertex_recorded_test tests/vertex_recorded_test.cpp)
  target_include_directories(vertex_recorded_test PRIVATE src)
  add_test(NAME vertex_recorded_test COMMAND vertex_recorded_test)
  # The flip keeper replayed against recorded flip timelines (hle/flip_pacing.h).
  # Stage 4b.3a(i): the copy-back captures and their pieces' laps, without the game (tests/cb_capture_test.cpp).
  add_executable(cb_capture_test tests/cb_capture_test.cpp)
  target_include_directories(cb_capture_test PRIVATE src include)
  target_link_libraries(cb_capture_test PRIVATE Threads::Threads)
  add_test(NAME cb_capture_test COMMAND cb_capture_test)
  set_tests_properties(cb_capture_test PROPERTIES ENVIRONMENT "BBHOST_GXVK_HOMES=1")
  # Stage 4b.3c: the index of live homes by address and its page filter, against a plain list (host/gxvk_homes_index.h).
  add_executable(gxvk_homes_test tests/gxvk_homes_test.cpp)
  target_include_directories(gxvk_homes_test PRIVATE src include)
  target_link_libraries(gxvk_homes_test PRIVATE Threads::Threads)
  add_test(NAME gxvk_homes_test COMMAND gxvk_homes_test)
  # GX's tables ring: the command processor's serial guard and the pool's arena (host/gx_tables_ring.h).
  add_executable(gx_tables_ring_test tests/gx_tables_ring_test.cpp)
  target_include_directories(gx_tables_ring_test PRIVATE src include)
  target_link_libraries(gx_tables_ring_test PRIVATE Threads::Threads)
  add_test(NAME gx_tables_ring_test COMMAND gx_tables_ring_test)
  add_executable(gxvk_rest_test tests/gxvk_rest_test.cpp)
  target_include_directories(gxvk_rest_test PRIVATE src include)
  add_test(NAME gxvk_rest_test COMMAND gxvk_rest_test)
  # The upscaler's sub-pixel offset of each frame, by its number, for the threads that record its draws (host/frame_offsets.h).
  add_executable(frame_offsets_test tests/frame_offsets_test.cpp)
  target_include_directories(frame_offsets_test PRIVATE src include)
  target_link_libraries(frame_offsets_test PRIVATE Threads::Threads)
  add_test(NAME frame_offsets_test COMMAND frame_offsets_test)
  # What a draw is made by beside its own records: the same at a pool's commit and at its splice (host/frame_rules.h).
  add_executable(frame_rules_test tests/frame_rules_test.cpp)
  target_include_directories(frame_rules_test PRIVATE src include)
  target_link_libraries(frame_rules_test PRIVATE Threads::Threads)
  add_test(NAME frame_rules_test COMMAND frame_rules_test)
  # The meshes the game moves, learned at their draws' places and asked for ahead of them (host/moving_meshes.h).
  add_executable(moving_meshes_test tests/moving_meshes_test.cpp)
  target_include_directories(moving_meshes_test PRIVATE src include)
  target_link_libraries(moving_meshes_test PRIVATE Threads::Threads)
  add_test(NAME moving_meshes_test COMMAND moving_meshes_test)
  # What is said once, asked by several drawing threads at a time (host/seen_once.h).
  add_executable(seen_once_test tests/seen_once_test.cpp)
  target_include_directories(seen_once_test PRIVATE src include)
  target_link_libraries(seen_once_test PRIVATE Threads::Threads)
  add_test(NAME seen_once_test COMMAND seen_once_test)
  # Which of two copies of a plugin is loaded: the later folder's, an official one only while it is not the older (host/plugin_files.h).
  add_executable(plugin_files_test tests/plugin_files_test.cpp)
  target_include_directories(plugin_files_test PRIVATE src include)
  add_test(NAME plugin_files_test COMMAND plugin_files_test)
  # The plugins' list of the world's characters: the same as place by place, in a fraction of the reads (host/chr_sets.h).
  add_executable(chr_sets_test tests/chr_sets_test.cpp)
  target_include_directories(chr_sets_test PRIVATE src include)
  add_test(NAME chr_sets_test COMMAND chr_sets_test)
  # The number of the game's frame a GX call belongs to, by GX's own counts (hle/gx_frames.h).
  add_executable(gx_frames_test tests/gx_frames_test.cpp)
  target_include_directories(gx_frames_test PRIVATE src include)
  add_test(NAME gx_frames_test COMMAND gx_frames_test)
  # Where the views kept by their GX id lie: two places an id (host/id_view_table.h).
  add_executable(id_view_table_test tests/id_view_table_test.cpp)
  target_include_directories(id_view_table_test PRIVATE src include)
  add_test(NAME id_view_table_test COMMAND id_view_table_test)
  add_executable(thread_plan_test tests/thread_plan_test.cpp)
  target_include_directories(thread_plan_test PRIVATE src include)
  add_test(NAME thread_plan_test COMMAND thread_plan_test)
  add_executable(recorder_rest_test tests/recorder_rest_test.cpp)
  target_include_directories(recorder_rest_test PRIVATE src include)
  add_test(NAME recorder_rest_test COMMAND recorder_rest_test)
  # The recorder holds a replayed list packet from the pool while the next replay may compare against it (host/list_hold.h).
  add_executable(list_hold_test tests/list_hold_test.cpp)
  target_include_directories(list_hold_test PRIVATE src include)
  add_test(NAME list_hold_test COMMAND list_hold_test)
  # Stage 4b.1b/4b.2: the list arena's memo binds a copy only while the guest's bytes are the ones it took (host/list_cb_memo.h).
  add_executable(list_cb_memo_test tests/list_cb_memo_test.cpp)
  target_include_directories(list_cb_memo_test PRIVATE src include)
  add_test(NAME list_cb_memo_test COMMAND list_cb_memo_test)
  # The draw pool's segments: each its thread's until it takes the next, taken again only once nothing can still read it
  # (host/list_segments.h).
  add_executable(list_segments_test tests/list_segments_test.cpp)
  target_include_directories(list_segments_test PRIVATE src include)
  target_link_libraries(list_segments_test PRIVATE Threads::Threads)
  add_test(NAME list_segments_test COMMAND list_segments_test)
  add_executable(start_hooks_test tests/start_hooks_test.cpp)
  target_include_directories(start_hooks_test PRIVATE src include)
  add_test(NAME start_hooks_test COMMAND start_hooks_test)
  # The markers between the draws a device-loss report reads (host/gpu_markers.h).
  add_executable(gpu_markers_test tests/gpu_markers_test.cpp)
  target_include_directories(gpu_markers_test PRIVATE src include)
  add_test(NAME gpu_markers_test COMMAND gpu_markers_test)
  # The draw pool's threads by default, counted from the process's affinity (host/gxvk_lists.h pool_threads_for).
  add_executable(pool_threads_test tests/pool_threads_test.cpp src/core/portable.cpp)
  target_include_directories(pool_threads_test PRIVATE src include)
  target_link_libraries(pool_threads_test PRIVATE Threads::Threads)
  add_test(NAME pool_threads_test COMMAND pool_threads_test)
  # Stage 4b.1a's lock: readers on eight threads beside one writer (host/cache_rw.h).
  add_executable(cache_rw_test tests/cache_rw_test.cpp src/host/cache_rw.cpp)
  target_include_directories(cache_rw_test PRIVATE src)
  target_link_libraries(cache_rw_test PRIVATE Threads::Threads)
  add_test(NAME cache_rw_test COMMAND cache_rw_test)
  # Stage 7: a Gnm shader's input-usage slots in GX's descriptor dialect (host/gnm_usage.h).
  add_executable(gnm_usage_test tests/gnm_usage_test.cpp)
  target_include_directories(gnm_usage_test PRIVATE src)
  add_test(NAME gnm_usage_test COMMAND gnm_usage_test)
  # The bottleneck meter's verdict (host/bottleneck.h).
  add_executable(bottleneck_test tests/bottleneck_test.cpp)
  target_include_directories(bottleneck_test PRIVATE src)
  add_test(NAME bottleneck_test COMMAND bottleneck_test)
  add_executable(flip_pacing_test tests/flip_pacing_test.cpp)
  target_include_directories(flip_pacing_test PRIVATE src)
  add_test(NAME flip_pacing_test COMMAND flip_pacing_test)
  # The display lock: the flip clock on the compositor's refreshes and each frame on its slot, in a model of a Steam
  # Deck's screen and the game's flips, with its mistakes (host/display_lock.h, host/present_target.h).
  add_executable(display_lock_test tests/display_lock_test.cpp)
  target_include_directories(display_lock_test PRIVATE src)
  add_test(NAME display_lock_test COMMAND display_lock_test)
  add_executable(present_target_test tests/present_target_test.cpp)
  target_include_directories(present_target_test PRIVATE src)
  add_test(NAME present_target_test COMMAND present_target_test)
  # Who waits for the display, the presenting thread or the graphics card, and the slots of the copies under way
  # (host/display_watch.h, host/present_slots.h).
  add_executable(display_watch_test tests/display_watch_test.cpp)
  target_include_directories(display_watch_test PRIVATE src)
  add_test(NAME display_watch_test COMMAND display_watch_test)
  # GX's objects by address and their generations: the tables the draws ask, swept while they do (engine/live_table.h).
  add_executable(live_table_test tests/live_table_test.cpp)
  target_include_directories(live_table_test PRIVATE src)
  target_link_libraries(live_table_test PRIVATE Threads::Threads)
  add_test(NAME live_table_test COMMAND live_table_test)
  # GX's buffers by where their memory starts, for the threads that record a frame: the word, and the table beside the registry's index (engine/buffers_at.h).
  add_executable(buffers_at_test tests/buffers_at_test.cpp)
  target_include_directories(buffers_at_test PRIVATE src)
  target_link_libraries(buffers_at_test PRIVATE Threads::Threads)
  add_test(NAME buffers_at_test COMMAND buffers_at_test)
  # How many characters move every frame: the game's count, the setting's, and the game's again beside another player (engine/chr_rate.h).
  add_executable(chr_rate_test tests/chr_rate_test.cpp)
  target_include_directories(chr_rate_test PRIVATE src)
  add_test(NAME chr_rate_test COMMAND chr_rate_test)
  # The local player's numbers by name, on a small world with the game's own arithmetic for the frames after a set (engine/player_data.h).
  add_executable(player_data_test tests/player_data_test.cpp src/engine/player_data.cpp src/core/portable.cpp)
  target_include_directories(player_data_test PRIVATE src)
  target_link_libraries(player_data_test PRIVATE Threads::Threads)
  add_test(NAME player_data_test COMMAND player_data_test)
  # The presenting thread's turns, a picture's copy and its present apart, on an acted-out card and display (host/present_turns.h).
  add_executable(present_turns_test tests/present_turns_test.cpp)
  target_include_directories(present_turns_test PRIVATE src)
  add_test(NAME present_turns_test COMMAND present_turns_test)
  # The vertex clamp's lookup, only where its result is used (host/vertex_clamp.h).
  add_executable(vertex_clamp_test tests/vertex_clamp_test.cpp)
  target_include_directories(vertex_clamp_test PRIVATE src)
  add_test(NAME vertex_clamp_test COMMAND vertex_clamp_test)
  # A draw's highest 16-bit index, eight at once, against the plain loop, with its mistakes (host/index_max.h).
  add_executable(index_max_test tests/index_max_test.cpp)
  target_include_directories(index_max_test PRIVATE src)
  add_test(NAME index_max_test COMMAND index_max_test)
  # A recorder block's words kept across its growths, grown at most twice, with its mistakes (host/stream_words.h).
  add_executable(stream_words_test tests/stream_words_test.cpp)
  target_include_directories(stream_words_test PRIVATE src)
  add_test(NAME stream_words_test COMMAND stream_words_test)
  # The run's lookups answered from the last one while what it was made of is unchanged, with their mistakes (host/run_lookups.h).
  add_executable(run_lookups_test tests/run_lookups_test.cpp)
  target_include_directories(run_lookups_test PRIVATE src)
  add_test(NAME run_lookups_test COMMAND run_lookups_test)
  # The GX layer's catch-up: the flush's outcome with the GPU's time waited for outside the renderer's lock, with its
  # mistakes (host/gpu_catch_up.h).
  add_executable(gpu_catch_up_test tests/gpu_catch_up_test.cpp)
  target_include_directories(gpu_catch_up_test PRIVATE src)
  add_test(NAME gpu_catch_up_test COMMAND gpu_catch_up_test)
  # GX resource memory held past its release while a GPU write into it is still to run: the coarse table of GPU
  # writes by region and the list of held memory, with mutants (host/held_memory.h).
  add_executable(held_memory_test tests/held_memory_test.cpp)
  target_include_directories(held_memory_test PRIVATE src)
  add_test(NAME held_memory_test COMMAND held_memory_test)
  # GPU writes by guest page, noted by one thread and asked by any: against a model, readers beside its rebuilds, with
  # mutants (host/page_serials.h).
  add_executable(page_serials_test tests/page_serials_test.cpp)
  target_include_directories(page_serials_test PRIVATE src)
  target_link_libraries(page_serials_test PRIVATE Threads::Threads)
  add_test(NAME page_serials_test COMMAND page_serials_test)
  # The pipeline cache's file: another device's or driver version's told apart, and when it is written while the game runs
  # (host/pipeline_cache_file.h).
  add_executable(pipeline_cache_file_test tests/pipeline_cache_file_test.cpp)
  target_include_directories(pipeline_cache_file_test PRIVATE src)
  add_test(NAME pipeline_cache_file_test COMMAND pipeline_cache_file_test)
  # Completions the host writes once their submission has run, a counter for the GPU, with mutants (host/host_completions.h).
  add_executable(host_completions_test tests/host_completions_test.cpp)
  target_include_directories(host_completions_test PRIVATE src)
  target_compile_definitions(host_completions_test PRIVATE HOST_COMPLETIONS_MUTANTS)
  target_link_libraries(host_completions_test PRIVATE pthread)
  add_test(NAME host_completions_test COMMAND host_completions_test)
  # The render targets' sizes learned by their geometry, and the rule by the address alone failing (host/rt_extent.h).
  add_executable(rt_extent_test tests/rt_extent_test.cpp)
  target_include_directories(rt_extent_test PRIVATE src)
  add_test(NAME rt_extent_test COMMAND rt_extent_test)
  # The game's last pass held to the picture (host/screen_pass.h).
  add_executable(screen_pass_test tests/screen_pass_test.cpp)
  target_include_directories(screen_pass_test PRIVATE src)
  add_test(NAME screen_pass_test COMMAND screen_pass_test)
  # Which brightnesses make that pass a copy of the picture, with mutants (host/screen_copy.h).
  add_executable(screen_copy_test tests/screen_copy_test.cpp)
  target_include_directories(screen_copy_test PRIVATE src)
  add_test(NAME screen_copy_test COMMAND screen_copy_test)
  # The copy watch: its granules, then its ranges searched in halves (host/gxvk_watch.h).
  add_executable(gxvk_arena_test tests/gxvk_arena_test.cpp src/host/gxvk_arena.cpp)
  target_include_directories(gxvk_arena_test PRIVATE src)
  target_compile_definitions(gxvk_arena_test PRIVATE GXVK_ARENA_TESTING GXVK_ARENA_MUTANTS)
  add_test(NAME gxvk_arena_test COMMAND gxvk_arena_test)
  # Stage 1d.1: the heap's constant buffers with the lookups' answers known - the choice and the writers' guards, with mutants.
  add_executable(gxvk_heapsnap_test tests/gxvk_heapsnap_test.cpp src/host/gxvk_heapsnap.cpp)
  target_include_directories(gxvk_heapsnap_test PRIVATE src)
  target_compile_definitions(gxvk_heapsnap_test PRIVATE GXVK_HEAPSNAP_TESTING GXVK_HEAPSNAP_MUTANTS)
  add_test(NAME gxvk_heapsnap_test COMMAND gxvk_heapsnap_test)
  add_executable(gxvk_watch_test tests/gxvk_watch_test.cpp)
  target_include_directories(gxvk_watch_test PRIVATE src)
  target_link_libraries(gxvk_watch_test PRIVATE Threads::Threads)
  add_test(NAME gxvk_watch_test COMMAND gxvk_watch_test)
  # BBHOST_GXVK_BUFFERS's modes, unset and given, by the device's kind.
  add_executable(gxvk_buffers_mode_test tests/gxvk_buffers_mode_test.cpp)
  target_include_directories(gxvk_buffers_mode_test PRIVATE src)
  add_test(NAME gxvk_buffers_mode_test COMMAND gxvk_buffers_mode_test)
  add_executable(gxvk_place_test tests/gxvk_place_test.cpp src/host/cache_rw.cpp)
  target_include_directories(gxvk_place_test PRIVATE src)
  target_link_libraries(gxvk_place_test PRIVATE Threads::Threads)
  add_test(NAME gxvk_place_test COMMAND gxvk_place_test)
  add_executable(gxvk_budget_test tests/gxvk_budget_test.cpp)
  target_include_directories(gxvk_budget_test PRIVATE src)
  add_test(NAME gxvk_budget_test COMMAND gxvk_budget_test)
  # The memory policy: GX's buffers, their budget, the imports and the staging, decided once for the device.
  add_executable(memory_policy_test tests/memory_policy_test.cpp)
  target_include_directories(memory_policy_test PRIVATE src)
  add_test(NAME memory_policy_test COMMAND memory_policy_test)
  # A start without a graphics card: how long it looks again, what it runs on in the end, what the player is told.
  add_executable(gpu_search_test tests/gpu_search_test.cpp)
  target_include_directories(gpu_search_test PRIVATE src)
  add_test(NAME gpu_search_test COMMAND gpu_search_test)
  # Where a direct mapping goes when the kernel chooses its address: the view's blocks, the offset kept, the alignment.
  add_executable(dmem_place_test tests/dmem_place_test.cpp)
  target_include_directories(dmem_place_test PRIVATE src)
  add_test(NAME dmem_place_test COMMAND dmem_place_test)
  # The buffer shadow's page copies grow a run only where both ends meet.
  add_executable(copy_runs_test tests/copy_runs_test.cpp)
  target_include_directories(copy_runs_test PRIVATE src)
  add_test(NAME copy_runs_test COMMAND copy_runs_test)
  # Texture quality: the levels a reduced texture's image leaves out, and its views' levels.
  add_executable(texture_quality_test tests/texture_quality_test.cpp)
  target_include_directories(texture_quality_test PRIVATE src)
  add_test(NAME texture_quality_test COMMAND texture_quality_test)
  # A copy into a GX texture's memory as a write of it: what it reaches, the first content, the movie's every frame.
  add_executable(gx_written_test tests/gx_written_test.cpp)
  target_include_directories(gx_written_test PRIVATE src)
  add_test(NAME gx_written_test COMMAND gx_written_test)
  # The sRGB twins of the texture formats; a replacement's view sRGB as each bind's T# asks.
  if(TARGET Vulkan::Headers)
    add_executable(tex_formats_test tests/tex_formats_test.cpp)
    target_include_directories(tex_formats_test PRIVATE src)
    target_link_libraries(tex_formats_test PRIVATE Vulkan::Headers)
    add_test(NAME tex_formats_test COMMAND tex_formats_test)
    # A clear's colour, the game's numbers into the bytes it writes them to.
    add_executable(clear_colour_test tests/clear_colour_test.cpp)
    target_include_directories(clear_colour_test PRIVATE src)
    target_link_libraries(clear_colour_test PRIVATE Vulkan::Headers)
    add_test(NAME clear_colour_test COMMAND clear_colour_test)
  endif()
  # The buffer shadow's choices for pages an integrated GPU reads in place.
  add_executable(shadow_place_test tests/shadow_place_test.cpp)
  target_include_directories(shadow_place_test PRIVATE src)
  add_test(NAME shadow_place_test COMMAND shadow_place_test)
  # Which GX buffers the import thread imports as GX makes them (window imports).
  add_executable(import_prefetch_test tests/import_prefetch_test.cpp)
  target_include_directories(import_prefetch_test PRIVATE src)
  add_test(NAME import_prefetch_test COMMAND import_prefetch_test)
  # The GPU particles' stages, by the switch and the GPU.
  add_executable(particle_path_test tests/particle_path_test.cpp)
  target_include_directories(particle_path_test PRIVATE src)
  add_test(NAME particle_path_test COMMAND particle_path_test)
  # Whole spans or windows: the environment, the config, then the device and the platform.
  add_executable(import_mode_test tests/import_mode_test.cpp)
  target_include_directories(import_mode_test PRIVATE src)
  add_test(NAME import_mode_test COMMAND import_mode_test)
  # What an integrated GPU gives back: the switches, the caches' budget, the drain's thresholds, the spare blocks.
  add_executable(apu_memory_test tests/apu_memory_test.cpp)
  target_include_directories(apu_memory_test PRIVATE src)
  add_test(NAME apu_memory_test COMMAND apu_memory_test)
  # What serves a draw's range in no guest-memory import: the mirrors, a copy, or nothing and why.
  add_executable(import_fallback_test tests/import_fallback_test.cpp)
  target_include_directories(import_fallback_test PRIVATE src)
  add_test(NAME import_fallback_test COMMAND import_fallback_test)
  # The page table's view of the window imports: a merge's windows keep the older import until the queue sees the new one.
  add_executable(import_table_test tests/import_table_test.cpp)
  target_include_directories(import_table_test PRIVATE src)
  add_test(NAME import_table_test COMMAND import_table_test)
  # Window imports let go while idle: the switch, which imports a check finds idle, the check's cap.
  add_executable(import_retire_test tests/import_retire_test.cpp)
  target_include_directories(import_retire_test PRIVATE src)
  add_test(NAME import_retire_test COMMAND import_retire_test)
  # Ranges across an import window's border (host/import_straddle.h).
  add_executable(import_straddle_test tests/import_straddle_test.cpp)
  target_include_directories(import_straddle_test PRIVATE src)
  add_test(NAME import_straddle_test COMMAND import_straddle_test)
  # How long an import that went stays while the pool's draws may name it (BBHOST_GXVK_IN_PLACE).
  add_executable(import_linger_test tests/import_linger_test.cpp)
  target_include_directories(import_linger_test PRIVATE src)
  add_test(NAME import_linger_test COMMAND import_linger_test)
  # The image heap's placement in its blocks and its compaction's policy: the block chosen, the room kept, the pace, the stop.
  add_executable(heap_compact_test tests/heap_compact_test.cpp)
  target_include_directories(heap_compact_test PRIVATE src)
  add_test(NAME heap_compact_test COMMAND heap_compact_test)
  # The image heap's haste while the vertex copies are refused room: the pressure, the drain's quiet time and choice, the keeper.
  add_executable(heap_drain_test tests/heap_drain_test.cpp)
  target_include_directories(heap_drain_test PRIVATE src)
  add_test(NAME heap_drain_test COMMAND heap_drain_test)
  # Where a plugin's read() reads: the image by Binary Ninja address, the rest at runtime - the slid Windows layout too.
  add_executable(plugin_address_test tests/plugin_address_test.cpp)
  target_include_directories(plugin_address_test PRIVATE src)
  add_test(NAME plugin_address_test COMMAND plugin_address_test)
  add_executable(text_entry_test tests/text_entry_test.cpp src/host/text_entry.cpp)
  target_include_directories(text_entry_test PRIVATE src)
  add_test(NAME text_entry_test COMMAND text_entry_test)
  # The keyboard's movement keys on the stick, frame by frame at 30, 60 and 120 fps.
  add_executable(key_move_test tests/key_move_test.cpp src/host/bindings.cpp)
  target_include_directories(key_move_test PRIVATE src)
  add_test(NAME key_move_test COMMAND key_move_test)
  # The menus' own keys: their tabs, shortcuts and switches, apart from play's.
  add_executable(menu_keys_test tests/menu_keys_test.cpp src/host/bindings.cpp)
  target_include_directories(menu_keys_test PRIVATE src)
  if(SDL3_FOUND)
    target_compile_definitions(menu_keys_test PRIVATE BBHOST_HAVE_SDL3=1)
    target_link_libraries(menu_keys_test PRIVATE SDL3::SDL3)
  endif()
  add_test(NAME menu_keys_test COMMAND menu_keys_test)
  # The settings' publication: its listeners are told of a change once, never
  # asked per frame (host/settings_store.h).
  add_executable(settings_store_test tests/settings_store_test.cpp)
  target_include_directories(settings_store_test PRIVATE src)
  target_link_libraries(settings_store_test PRIVATE Threads::Threads)
  add_test(NAME settings_store_test COMMAND settings_store_test)
  add_executable(camera_settings_test tests/camera_settings_test.cpp src/engine/camera.cpp)
  target_include_directories(camera_settings_test PRIVATE src)
  target_link_libraries(camera_settings_test PRIVATE Threads::Threads)
  add_test(NAME camera_settings_test COMMAND camera_settings_test)
  # The quads an effect fills the view with from the camera, in a wider view (decomp/sfx/camera_quad.h).
  add_executable(camera_quad_test tests/camera_quad_test.cpp)
  target_include_directories(camera_quad_test PRIVATE src)
  add_test(NAME camera_quad_test COMMAND camera_quad_test)
  # The menus' full-screen layers on a screen that is not 16:9 (hle/menu_layers.h).
  add_executable(menu_layers_test tests/menu_layers_test.cpp)
  target_include_directories(menu_layers_test PRIVATE src)
  add_test(NAME menu_layers_test COMMAND menu_layers_test)
  # When the presenter shows the 16:9 stage alone, black beside it (host/stage_bars.h).
  add_executable(stage_bars_test tests/stage_bars_test.cpp)
  target_include_directories(stage_bars_test PRIVATE src)
  add_test(NAME stage_bars_test COMMAND stage_bars_test)
  # The HUD's pieces at the edges of a screen that is not 16:9 (engine/hud_layout.h).
  add_executable(hud_layout_test tests/hud_layout_test.cpp)
  target_include_directories(hud_layout_test PRIVATE src)
  add_test(NAME hud_layout_test COMMAND hud_layout_test)
  # Scaleform's font-handle set removed by the handle's own pointer (engine/font_handle_set.h)
  # against models of the game's add, lookup and removal: the stock game's tables the same, two
  # handles of one name (a live Text scale change) without the use-after-free.
  add_executable(font_handle_set_test tests/font_handle_set_test.cpp src/engine/font_handle_set.cpp)
  target_include_directories(font_handle_set_test PRIVATE src)
  add_test(NAME font_handle_set_test COMMAND font_handle_set_test)
  set_tests_properties(font_handle_set_test PROPERTIES TIMEOUT 60)
  set_tests_properties(settings_store_test camera_settings_test PROPERTIES TIMEOUT 30)
  # A plugin's look's arithmetic (engine/look_math.h): what apply_look writes
  # into YEBIS's block for the motion blur's samples and the depth of field.
  add_executable(look_math_test tests/look_math_test.cpp)
  target_include_directories(look_math_test PRIVATE src)
  add_test(NAME look_math_test COMMAND look_math_test)
  # Who reads the velocity map and the small depths (engine/unread_maps.h).
  add_executable(unread_maps_test tests/unread_maps_test.cpp)
  target_include_directories(unread_maps_test PRIVATE src)
  add_test(NAME unread_maps_test COMMAND unread_maps_test)
  # The renderer's switches that settings turn (engine/renderer_switches.h), against a plain model of the rules.
  add_executable(renderer_switches_test tests/renderer_switches_test.cpp)
  target_include_directories(renderer_switches_test PRIVATE src)
  target_link_libraries(renderer_switches_test PRIVATE Threads::Threads)
  add_test(NAME renderer_switches_test COMMAND renderer_switches_test)
  # The scene's copy, left out of the views nobody reads it in (engine/scene_copy.h): the rule over views
  # recorded and played in every order, against a model of the texture's contents.
  add_executable(scene_copy_test tests/scene_copy_test.cpp src/engine/scene_copy.cpp)
  target_include_directories(scene_copy_test PRIVATE src)
  target_link_libraries(scene_copy_test PRIVATE Threads::Threads)
  add_test(NAME scene_copy_test COMMAND scene_copy_test)
  # The sun shadow's blur by tiles (host/post_tiles.h): its rules, and the blur itself drawn both ways on the CPU.
  add_executable(post_tiles_test tests/post_tiles_test.cpp)
  target_include_directories(post_tiles_test PRIVATE src tests)
  add_test(NAME post_tiles_test COMMAND post_tiles_test)
  # The glow by regions (host/glow_regions.h): its rules, and chains of passes drawn both ways on the CPU.
  add_executable(glow_regions_test tests/glow_regions_test.cpp)
  target_include_directories(glow_regions_test PRIVATE src tests)
  add_test(NAME glow_regions_test COMMAND glow_regions_test)
  # The motion blur by tiles (host/motion_tiles.h): its rules, and pairs of its passes drawn both ways on the CPU.
  add_executable(motion_tiles_test tests/motion_tiles_test.cpp)
  target_include_directories(motion_tiles_test PRIVATE src tests)
  add_test(NAME motion_tiles_test COMMAND motion_tiles_test)
  # The game's menu font read from the dump and its glyphs rasterised
  # (host/game_font.h); skipped without the dump (BBHOST_APP0).
  add_executable(game_font_test tests/game_font_test.cpp src/host/game_font.cpp)
  target_include_directories(game_font_test PRIVATE src)
  target_compile_definitions(game_font_test PRIVATE BBHOST_GAME_FONT_NO_FS=1)
  add_test(NAME game_font_test COMMAND game_font_test)
  set_tests_properties(game_font_test PROPERTIES SKIP_RETURN_CODE 77)
  # A plugin's in-game menus as the host keeps them (host/plugin_menu.h): the
  # pages and menus a table declares, rows set at run time, the back stack.
  add_executable(plugin_menu_test tests/plugin_menu_test.cpp src/host/plugin_menu.cpp)
  target_include_directories(plugin_menu_test PRIVATE src include)
  add_test(NAME plugin_menu_test COMMAND plugin_menu_test)
  # docs/plugins.md's In-game menus example is examples/plugins/menu/menu.c as it is.
  add_executable(plugin_menu_docs_test tests/plugin_menu_docs_test.cpp)
  add_test(NAME plugin_menu_docs_test COMMAND plugin_menu_docs_test ${CMAKE_SOURCE_DIR}/docs/plugins.md
           ${CMAKE_SOURCE_DIR}/examples/plugins/menu/menu.c)
  # The game's menu art: its BC7 decoder against Pillow's, the tiling, the
  # TPF, DCX, the five-part stretch and the packing (host/game_menu_art.h); with
  # the dump (BBHOST_APP0) every piece of menu/common.tpf.dcx too.
  add_executable(game_menu_art_test tests/game_menu_art_test.cpp src/host/game_menu_art.cpp)
  target_include_directories(game_menu_art_test PRIVATE src)
  target_compile_definitions(game_menu_art_test PRIVATE BBHOST_GAME_MENU_ART_NO_FS=1)
  target_link_libraries(game_menu_art_test PRIVATE ZLIB::ZLIB)
  add_test(NAME game_menu_art_test COMMAND game_menu_art_test)
  # Mouse sensitivity's scale and the old scale's settings read on it
  # (engine/mouse_camera_step.h).
  add_executable(mouse_sensitivity_test tests/mouse_sensitivity_test.cpp)
  target_include_directories(mouse_sensitivity_test PRIVATE src)
  add_test(NAME mouse_sensitivity_test COMMAND mouse_sensitivity_test)
  add_executable(engine_layout tests/engine_layout.cpp)
  target_include_directories(engine_layout PRIVATE src)
  add_test(NAME engine_layout COMMAND engine_layout)
  # The routines a processor without BMI1, LZCNT or MOVBE runs for the game's
  # instructions (core/legacy_cpu_code.h): every family, size, operand form and
  # register aliasing against the instruction itself and legacy_apply, and
  # mutants of them that must fail. No game files.
  add_executable(legacy_cpu_test tests/legacy_cpu_test.cpp src/core/legacy_cpu_code.cpp src/decomp/insn.cpp)
  target_include_directories(legacy_cpu_test PRIVATE src tests)
  add_test(NAME legacy_cpu_test COMMAND legacy_cpu_test)
  # The same on processors without them, where qemu-x86_64 is installed: its
  # Ivy Bridge (no BMI1, LZCNT or MOVBE) and Bulldozer (no BMI1 or MOVBE) -
  # the routines must need none of the three.
  find_program(QEMU_X86_64 qemu-x86_64)
  if(QEMU_X86_64)
    add_test(NAME legacy_cpu_test_ivybridge COMMAND ${QEMU_X86_64} -cpu IvyBridge $<TARGET_FILE:legacy_cpu_test>)
    add_test(NAME legacy_cpu_test_bulldozer COMMAND ${QEMU_X86_64} -cpu Opteron_G4 $<TARGET_FILE:legacy_cpu_test>)
    # qemu's own LZCNT is no oracle: its Bulldozer claims LZCNT in CPUID and
    # runs it as BSR. The routines are compared with legacy_apply there.
    set_tests_properties(legacy_cpu_test_ivybridge legacy_cpu_test_bulldozer PROPERTIES TIMEOUT 1800
                         ENVIRONMENT LEGACY_CPU_TEST_NO_NATIVE=1)
  endif()
  add_executable(write_watch_test tests/write_watch_test.cpp src/core/write_watch.cpp)
  target_include_directories(write_watch_test PRIVATE src)
  target_link_libraries(write_watch_test PRIVATE pthread)
  add_test(NAME write_watch_test COMMAND write_watch_test)
  add_executable(paced_file_test tests/paced_file_test.cpp src/core/paced_file.cpp)
  target_include_directories(paced_file_test PRIVATE src)
  add_test(NAME paced_file_test COMMAND paced_file_test)
  # The game's file calls (hle/fs.cpp): which file a path names under mods, plugins and the update, links, errors, and a read
  # that waits for its drive holding up nobody else.
  add_executable(fs_test tests/fs_test.cpp src/hle/fs.cpp src/core/portable.cpp)
  target_include_directories(fs_test PRIVATE src include)
  target_link_libraries(fs_test PRIVATE pthread)
  add_test(NAME fs_test COMMAND fs_test)
  # The unpacker of the game's packed files (core/inflate_stream.h) on streams made at random and on broken ones,
  # its input and output each against a page that cannot be touched, with mutants.
  add_executable(inflate_stream_test tests/inflate_stream_test.cpp)
  target_include_directories(inflate_stream_test PRIVATE src tests)
  target_compile_options(inflate_stream_test PRIVATE -fno-stack-protector)
  add_test(NAME inflate_stream_test COMMAND inflate_stream_test)
  # The guest windows on Linux: reserved, mapped into and given back, not replaced where asked not to (core/linux_vm.h).
  add_executable(linux_vm_test tests/linux_vm_test.cpp src/core/linux_vm.cpp)
  target_include_directories(linux_vm_test PRIVATE src)
  target_link_libraries(linux_vm_test PRIVATE pthread)
  add_test(NAME linux_vm_test COMMAND linux_vm_test)
  # The decomp's tests (tests/decomp, docs/decomp.md "How one is checked"):
  # the eboot kit loads the 1.09 eboot with bbhost's own loader, every import a
  # trap, and a test runs the game's functions beside ours. They skip (77)
  # without the eboot.
  add_library(eboot_kit STATIC tests/decomp/eboot_kit.cpp src/core/elf.cpp src/core/memory.cpp src/core/sha256.cpp
              src/core/tls_rewrite.cpp)
  target_include_directories(eboot_kit PUBLIC src include tests tests/decomp)
  target_compile_definitions(eboot_kit PRIVATE BBHOST_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
  # decomp_<name>: tests/decomp/<name>_test.cpp, with SOURCES built beside it,
  # LIBS linked, and ARGS for its run.
  function(bbhost_decomp_test name)
    cmake_parse_arguments(T "" "" "SOURCES;LIBS;ARGS" ${ARGN})
    add_executable(decomp_${name} tests/decomp/${name}_test.cpp ${T_SOURCES})
    target_compile_options(decomp_${name} PRIVATE -fno-stack-protector -ffp-contract=off)
    target_link_libraries(decomp_${name} PRIVATE eboot_kit pthread ${T_LIBS})
    add_test(NAME decomp_${name} COMMAND decomp_${name} ${T_ARGS})
    set_tests_properties(decomp_${name} PROPERTIES SKIP_RETURN_CODE 77)
  endfunction()
  # Every site of the eboot rewritten in a loaded image as bbhost does it
  # (core/legacy_cpu.h), each region run as the game's bytes and as rewritten,
  # and the illegal-instruction path on what is left. Skips without the eboot.
  add_executable(legacy_cpu_sites_test tests/legacy_cpu_sites_test.cpp src/core/legacy_cpu.cpp src/core/legacy_cpu_code.cpp
                 src/decomp/insn.cpp)
  target_link_libraries(legacy_cpu_sites_test PRIVATE eboot_kit pthread)
  target_include_directories(legacy_cpu_sites_test PRIVATE src tests)
  add_test(NAME legacy_cpu_sites_test COMMAND legacy_cpu_sites_test)
  set_tests_properties(legacy_cpu_sites_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
  # The heap router's code recognized as bbhost loads the eboot (host/held_memory.h is_heap_router): its four copies,
  # the frees of GX's two buffer allocators among them, and nothing else in the text. Skips without the eboot.
  add_executable(heap_router_test tests/heap_router_test.cpp)
  target_link_libraries(heap_router_test PRIVATE eboot_kit pthread)
  target_include_directories(heap_router_test PRIVATE src tests)
  add_test(NAME heap_router_test COMMAND heap_router_test)
  set_tests_properties(heap_router_test PROPERTIES SKIP_RETURN_CODE 77)
  # The player's last safe place as far back at every frame rate as at 30 (engine/safe_place.h): the in-game update's
  # own code with ours in place. Skips without the eboot.
  add_executable(safe_place_test tests/safe_place_test.cpp)
  target_link_libraries(safe_place_test PRIVATE eboot_kit pthread)
  target_include_directories(safe_place_test PRIVATE src tests)
  add_test(NAME safe_place_test COMMAND safe_place_test)
  set_tests_properties(safe_place_test PROPERTIES SKIP_RETURN_CODE 77)
  # A map block's parts, 20 a frame in play and all at once on a loading screen (engine/map_parts.h): the game's own walk
  # of them with ours in place. Skips without the eboot.
  add_executable(map_parts_test tests/map_parts_test.cpp)
  target_link_libraries(map_parts_test PRIVATE eboot_kit pthread)
  target_include_directories(map_parts_test PRIVATE src tests)
  add_test(NAME map_parts_test COMMAND map_parts_test)
  set_tests_properties(map_parts_test PROPERTIES SKIP_RETURN_CODE 77)
  # The wait between an old area and a new one, counted in frames on a loading screen (engine/area_wait.h): the world's
  # own update with ours in place. Skips without the eboot.
  add_executable(area_wait_test tests/area_wait_test.cpp)
  target_link_libraries(area_wait_test PRIVATE eboot_kit pthread)
  target_include_directories(area_wait_test PRIVATE src tests)
  add_test(NAME area_wait_test COMMAND area_wait_test)
  set_tests_properties(area_wait_test PROPERTIES SKIP_RETURN_CODE 77)
  # An area's lights straight up or down, and all of them over many frames (engine/light_angles.h): every place of the
  # game's inline arcsine, its own code against ours, and the light set's update. Skips without the eboot.
  add_executable(light_angles_test tests/light_angles_test.cpp)
  target_link_libraries(light_angles_test PRIVATE eboot_kit pthread)
  target_include_directories(light_angles_test PRIVATE src tests)
  add_test(NAME light_angles_test COMMAND light_angles_test)
  set_tests_properties(light_angles_test PROPERTIES SKIP_RETURN_CODE 77)
  # A navigation mesh's changed faces, their tables grown while other characters read them (engine/nav_faces.h): the
  # game's own growth and its own readers, with ours in place and without. Skips without the eboot.
  add_executable(nav_faces_test tests/nav_faces_test.cpp)
  target_link_libraries(nav_faces_test PRIVATE eboot_kit pthread)
  target_include_directories(nav_faces_test PRIVATE src tests)
  add_test(NAME nav_faces_test COMMAND nav_faces_test)
  set_tests_properties(nav_faces_test PROPERTIES SKIP_RETURN_CODE 77)
  if(QEMU_X86_64)
    add_test(NAME legacy_cpu_sites_test_ivybridge COMMAND ${QEMU_X86_64} -cpu IvyBridge $<TARGET_FILE:legacy_cpu_sites_test>)
    set_tests_properties(legacy_cpu_sites_test_ivybridge PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600
                         ENVIRONMENT LEGACY_CPU_TEST_NO_NATIVE=1)
  endif()
  bbhost_decomp_test(insn SOURCES src/decomp/insn.cpp)
  bbhost_decomp_test(insn_eboot SOURCES src/decomp/insn.cpp)
  bbhost_decomp_test(event_interpreter SOURCES src/decomp/events/flag_store.cpp)
  # The scripts' lines that are a plugin's: in the event interpreter, and below in the talk scripts' evaluator and commands.
  bbhost_decomp_test(event_own_lines SOURCES src/decomp/events/flag_store.cpp src/host/script_hooks.cpp)
  bbhost_decomp_test(player_data)
  bbhost_decomp_test(item_lots SOURCES src/core/thunk.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  bbhost_decomp_test(talk_evaluator SOURCES src/engine/esd.cpp src/host/script_hooks.cpp LIBS gcn)
  bbhost_decomp_test(talk_commands SOURCES src/host/script_hooks.cpp)
  bbhost_decomp_test(chalice_ritual)
  # Scaleform's font-handle set: the removal by pointer (engine/font_handle_set.h) against the game's
  # HashSet RemoveAlt on sets its own add builds - the same bytes with one entry a key, the right entry with two.
  bbhost_decomp_test(font_set_removal SOURCES src/engine/font_handle_set.cpp)
  bbhost_decomp_test(follow_camera SOURCES src/decomp/camera/follow_camera.cpp src/engine/mouse_camera_stubs.cpp ARGS 2000)
  # What the camera settings hold, in our step alone: no eboot.
  add_executable(follow_camera_hold_test tests/decomp/follow_camera_hold_test.cpp src/decomp/camera/follow_camera.cpp
                 src/engine/mouse_camera_stubs.cpp)
  target_include_directories(follow_camera_hold_test PRIVATE src include tests)
  target_compile_options(follow_camera_hold_test PRIVATE -fno-stack-protector -ffp-contract=off)
  add_test(NAME follow_camera_hold_test COMMAND follow_camera_hold_test)
  bbhost_decomp_test(sfx_ribbons SOURCES src/core/write_watch.cpp)
  bbhost_decomp_test(sfx_step_gate SOURCES src/decomp/sfx/node_update.cpp src/decomp/sfx/node_emit.cpp)
  bbhost_decomp_test(sfx_particle_kicks SOURCES src/decomp/sfx/node_update.cpp src/decomp/sfx/node_emit.cpp)
  bbhost_decomp_test(sfx_node_update SOURCES src/decomp/sfx/node_emit.cpp)
  bbhost_decomp_test(sfx_node_emit)
  bbhost_decomp_test(sfx_emission_clock SOURCES src/decomp/sfx/node_emit.cpp)
  bbhost_decomp_test(sfx_classes)
  bbhost_decomp_test(adaptive_mutex)
  bbhost_decomp_test(ez_work)
  bbhost_decomp_test(job_group)
  bbhost_decomp_test(task_runner)
  bbhost_decomp_test(message_lookup)
  bbhost_decomp_test(ez_node_cache)
  bbhost_decomp_test(gx_drain_token SOURCES src/host/host_lists.cpp src/core/thunk.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  bbhost_decomp_test(gx_dead_packets SOURCES src/core/thunk.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  bbhost_decomp_test(gx_labels SOURCES src/host/host_lists.cpp src/core/thunk.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  bbhost_decomp_test(gx_block_release SOURCES src/decomp/gx/pool_check.cpp src/host/host_completions.cpp src/host/host_lists.cpp src/core/thunk.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  target_compile_definitions(decomp_gx_block_release PRIVATE DECOMP_GX_BLOCK_RELEASE_MUTANTS)
  # GX's block pool, the game's code with our releases and host completions: the routes to a release list
  # that runs into the free list (the walk never returning), and the check that sets such a list aside.
  bbhost_decomp_test(gx_pool_cycle SOURCES src/decomp/gx/pool_check.cpp src/host/host_lists.cpp src/host/host_completions.cpp src/core/thunk.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  target_compile_definitions(decomp_gx_pool_cycle PRIVATE DECOMP_GX_POOL_CHECK_MUTANTS)
  bbhost_decomp_test(gx_arena_retire SOURCES src/host/host_lists.cpp src/core/thunk.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  target_compile_definitions(decomp_gx_arena_retire PRIVATE DECOMP_GX_ARENA_RETIRE_MUTANTS)
  bbhost_decomp_test(gx_dma SOURCES src/core/thunk.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  bbhost_decomp_test(gx_constant_engine SOURCES src/core/thunk.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  bbhost_decomp_test(gx_draw SOURCES src/core/thunk.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  bbhost_decomp_test(gx_command_list SOURCES src/host/gxvk_lists_leaf.cpp src/host/host_lists.cpp src/core/portable.cpp)
  bbhost_decomp_test(gx_present)
  bbhost_decomp_test(gx_resources SOURCES src/core/thunk.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  bbhost_decomp_test(gx_upload_heap)
  bbhost_decomp_test(gx_water_gate)
  bbhost_decomp_test(gx_blink)
  bbhost_decomp_test(gx_render_queue SOURCES src/core/thunk.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  bbhost_decomp_test(gx_job_barrier)
  bbhost_decomp_test(gx_movie_draw)
  bbhost_decomp_test(yebis_gnm SOURCES src/decomp/gx/draw.cpp src/core/thunk.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  bbhost_decomp_test(yebis_context SOURCES src/host/host_lists.cpp src/core/thunk.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  bbhost_decomp_test(yebis_ppfx)
  bbhost_decomp_test(yebis_ppfx_setters)
  bbhost_decomp_test(gnmx_cue)
  bbhost_decomp_test(gnmx_cue_ccb SOURCES src/core/thunk.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  bbhost_decomp_test(yebis_clear SOURCES src/host/host_lists.cpp src/core/thunk.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  bbhost_decomp_test(physics_ragdoll_drive SOURCES src/core/thunk.cpp src/core/portable.cpp src/hle/sysv_va.cpp src/host/main_wait.cpp)
  bbhost_decomp_test(chr_frame)
  bbhost_decomp_test(chr_replay_manipulator)
  bbhost_decomp_test(chr_sync)
  bbhost_decomp_test(chr_move_blend)
  bbhost_decomp_test(pad_vibration)
  bbhost_decomp_test(files_unpack SOURCES src/core/inflate_stream.cpp src/core/write_watch.cpp)
  # Stage 4b.5's list programs without the game, a walk compared with them, with mutants (tests/gxvk_list_token_test.cpp).
  add_executable(gxvk_list_token_test tests/gxvk_list_token_test.cpp src/host/host_lists.cpp src/host/gxvk_lists_leaf.cpp src/core/portable.cpp)
  target_include_directories(gxvk_list_token_test PRIVATE src include)
  target_compile_options(gxvk_list_token_test PRIVATE -fno-stack-protector)
  target_compile_definitions(gxvk_list_token_test PRIVATE GXVK_LIST_TOKEN_MUTANTS)
  target_link_libraries(gxvk_list_token_test PRIVATE pthread)
  add_test(NAME gxvk_list_token_test COMMAND gxvk_list_token_test)
  # The host command lists without the game (tests/host_lists_test.cpp), each hand-over checked against a walk of its
  # range; the command processor's programs over them, with mutants.
  add_executable(host_lists_test tests/host_lists_test.cpp src/core/portable.cpp)
  target_include_directories(host_lists_test PRIVATE src include)
  target_compile_options(host_lists_test PRIVATE -fno-stack-protector)
  target_compile_definitions(host_lists_test PRIVATE HOST_LISTS_MUTANTS)
  target_link_libraries(host_lists_test PRIVATE pthread)
  add_test(NAME host_lists_test COMMAND host_lists_test)
  # What the command processor is handed for each range: its program, nothing, or none - and none runs - with mutants
  # (tests/cp_handover_test.cpp).
  add_executable(cp_handover_test tests/cp_handover_test.cpp src/host/host_lists.cpp src/core/portable.cpp)
  target_include_directories(cp_handover_test PRIVATE src include)
  target_compile_options(cp_handover_test PRIVATE -fno-stack-protector)
  target_compile_definitions(cp_handover_test PRIVATE CP_HANDOVER_MUTANTS)
  target_link_libraries(cp_handover_test PRIVATE pthread)
  add_test(NAME cp_handover_test COMMAND cp_handover_test)
  # The decomp's install report in parts a log line holds (tests/decomp_lines_test.cpp).
  add_executable(decomp_lines_test tests/decomp_lines_test.cpp)
  target_include_directories(decomp_lines_test PRIVATE src)
  add_test(NAME decomp_lines_test COMMAND decomp_lines_test)
  # The blend state of a colour target a draw writes no channel of (tests/masked_blend_test.cpp).
  add_executable(masked_blend_test tests/masked_blend_test.cpp)
  target_include_directories(masked_blend_test PRIVATE src)
  add_test(NAME masked_blend_test COMMAND masked_blend_test)
  # Copies left unmade (tests/copy_elide_test.cpp): the ledger against a model in which every copy is made.
  add_executable(copy_elide_test tests/copy_elide_test.cpp)
  target_include_directories(copy_elide_test PRIVATE src)
  add_test(NAME copy_elide_test COMMAND copy_elide_test)
  # Whether a draw writes every pixel of a target (tests/full_write_test.cpp): the state rules and the geometry.
  add_executable(full_write_test tests/full_write_test.cpp)
  target_include_directories(full_write_test PRIVATE src)
  add_test(NAME full_write_test COMMAND full_write_test)
  # The game's plain copy pass by its program's code (host/copy_pass.h), and the names the renderer goes by for other
  # passes, each the only one of its code: against the game's programs (BBHOST_APP0, BBHOST_EBOOT).
  add_executable(copy_pass_test tests/copy_pass_test.cpp src/host/shader_bundles.cpp)
  target_include_directories(copy_pass_test PRIVATE src)
  target_compile_definitions(copy_pass_test PRIVATE BBHOST_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
  target_link_libraries(copy_pass_test PRIVATE gcn)
  add_test(NAME copy_pass_test COMMAND copy_pass_test)
  # The colour grading's table in a format that filters faster (host/grading_table.h): the rules, and the copy's program by its code.
  add_executable(grading_table_test tests/grading_table_test.cpp src/host/shader_bundles.cpp)
  target_include_directories(grading_table_test PRIVATE src)
  target_compile_definitions(grading_table_test PRIVATE BBHOST_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
  target_link_libraries(grading_table_test PRIVATE gcn)
  add_test(NAME grading_table_test COMMAND grading_table_test)
  # Which draws start a command buffer of their own on lavapipe (tests/lvp_split_test.cpp).
  add_executable(lvp_split_test tests/lvp_split_test.cpp)
  target_include_directories(lvp_split_test PRIVATE src)
  add_test(NAME lvp_split_test COMMAND lvp_split_test)
  # PA_CL_CLIP_CNTL as depth clamp and rasterizer discard (tests/clip_control_test.cpp).
  add_executable(clip_control_test tests/clip_control_test.cpp)
  target_include_directories(clip_control_test PRIVATE src)
  add_test(NAME clip_control_test COMMAND clip_control_test)
  # GX's state descriptions made from register words against a reading of the words, and the registry (tests/gx_state_words_test.cpp).
  add_executable(gx_state_words_test tests/gx_state_words_test.cpp src/engine/gx_state.cpp)
  target_include_directories(gx_state_words_test PRIVATE src)
  add_test(NAME gx_state_words_test COMMAND gx_state_words_test)
  # Plugin API 31's draw hooks on their own: the merge, the live switch, a throw, a removal while called (tests/draw_hooks_test.cpp).
  find_package(Threads REQUIRED)
  add_executable(draw_hooks_test tests/draw_hooks_test.cpp src/host/draw_hooks.cpp src/engine/gx_state.cpp)
  target_include_directories(draw_hooks_test PRIVATE src include)
  target_link_libraries(draw_hooks_test PRIVATE Threads::Threads)
  add_test(NAME draw_hooks_test COMMAND draw_hooks_test)
  # Plugin API 32's callbacks at the main loop's points on their own (tests/task_hooks_test.cpp).
  add_executable(task_hooks_test tests/task_hooks_test.cpp src/host/task_hooks.cpp)
  target_include_directories(task_hooks_test PRIVATE src include)
  target_link_libraries(task_hooks_test PRIVATE Threads::Threads)
  add_test(NAME task_hooks_test COMMAND task_hooks_test)
  # Plugin API 32's lines of the scripts on their own (tests/script_hooks_test.cpp).
  add_executable(script_hooks_test tests/script_hooks_test.cpp src/host/script_hooks.cpp)
  target_include_directories(script_hooks_test PRIVATE src include)
  target_link_libraries(script_hooks_test PRIVATE Threads::Threads)
  add_test(NAME script_hooks_test COMMAND script_hooks_test)
  # Plugin API 33's callbacks on a character's own time on their own (tests/chr_hooks_test.cpp).
  add_executable(chr_hooks_test tests/chr_hooks_test.cpp src/host/chr_hooks.cpp src/core/portable.cpp)
  target_include_directories(chr_hooks_test PRIVATE src include)
  target_link_libraries(chr_hooks_test PRIVATE Threads::Threads)
  add_test(NAME chr_hooks_test COMMAND chr_hooks_test)
  # What a plugin changed in the image before its start gave up, put back (tests/image_changes_test.cpp).
  add_executable(image_changes_test tests/image_changes_test.cpp src/engine/image_changes.cpp src/engine/image_text.cpp src/core/memory.cpp)
  target_include_directories(image_changes_test PRIVATE src include)
  target_link_libraries(image_changes_test PRIVATE Threads::Threads)
  add_test(NAME image_changes_test COMMAND image_changes_test)
  # The plugins' hooks: a list the game's threads read while one is added (host/stable_list.h), and the jump to one
  # written over an entry other threads run into (engine/entry_jump.h).
  add_executable(stable_list_test tests/stable_list_test.cpp)
  target_include_directories(stable_list_test PRIVATE src include)
  target_link_libraries(stable_list_test PRIVATE Threads::Threads)
  add_test(NAME stable_list_test COMMAND stable_list_test)
  add_executable(entry_jump_test tests/entry_jump_test.cpp)
  target_include_directories(entry_jump_test PRIVATE src include)
  target_link_libraries(entry_jump_test PRIVATE Threads::Threads)
  add_test(NAME entry_jump_test COMMAND entry_jump_test)
  set_tests_properties(entry_jump_test PROPERTIES SKIP_RETURN_CODE 77)
  # Code changed while threads run it (engine/code_store.h), and its pages opened by two writers at once (core/memory.h).
  add_executable(code_store_test tests/code_store_test.cpp)
  target_include_directories(code_store_test PRIVATE src)
  target_link_libraries(code_store_test PRIVATE Threads::Threads)
  add_test(NAME code_store_test COMMAND code_store_test)
  add_executable(code_pages_test tests/code_pages_test.cpp src/core/memory.cpp)
  target_include_directories(code_pages_test PRIVATE src)
  target_link_libraries(code_pages_test PRIVATE Threads::Threads)
  add_test(NAME code_pages_test COMMAND code_pages_test)
  # The clears kept for a target that has no image yet, against a picture each is painted on (tests/kept_clears_test.cpp).
  add_executable(kept_clears_test tests/kept_clears_test.cpp)
  target_include_directories(kept_clears_test PRIVATE src)
  add_test(NAME kept_clears_test COMMAND kept_clears_test)
  # The CPU's detile of the tiled textures against the per-element reference (tests/detile_test.cpp).
  add_executable(detile_test tests/detile_test.cpp)
  target_include_directories(detile_test PRIVATE src)
  add_test(NAME detile_test COMMAND detile_test)
  # The texture dump's DDS files (tests/dds_test.cpp).
  add_executable(dds_test tests/dds_test.cpp)
  target_include_directories(dds_test PRIVATE src)
  add_test(NAME dds_test COMMAND dds_test)
  # The DDS reader over the mods folder's files, untrusted input: good files of every format taken, and truncated,
  # oversized, zero-sized and random headers (tests/dds_read_test.cpp).
  add_executable(dds_read_test tests/dds_read_test.cpp)
  target_include_directories(dds_read_test PRIVATE src)
  add_test(NAME dds_read_test COMMAND dds_read_test)
  # The mods folder's texture index with its watcher: a walk cut short keeps the index; a file that cannot be read gives
  # the texture back to the game's at once and is read again later (tests/texture_mods_test.cpp).
  add_executable(texture_mods_test tests/texture_mods_test.cpp src/engine/texture_mods.cpp)
  target_include_directories(texture_mods_test PRIVATE src)
  target_link_libraries(texture_mods_test PRIVATE Threads::Threads)
  add_test(NAME texture_mods_test COMMAND texture_mods_test)
  # A YEBIS texture's update kept for the texture made for it (tests/tex_update_test.cpp).
  add_executable(tex_update_test tests/tex_update_test.cpp)
  target_include_directories(tex_update_test PRIVATE src)
  add_test(NAME tex_update_test COMMAND tex_update_test)
  # The engine's per-view block found at every screen shape and field of view (tests/view_block_test.cpp).
  add_executable(view_block_test tests/view_block_test.cpp)
  target_include_directories(view_block_test PRIVATE src)
  add_test(NAME view_block_test COMMAND view_block_test)
  # The constant-buffer proof's copies and compares without the game (tests/cb_proof_test.cpp).
  add_executable(cb_proof_test tests/cb_proof_test.cpp)
  target_include_directories(cb_proof_test PRIVATE src include)
  target_link_libraries(cb_proof_test PRIVATE pthread)
  add_test(NAME cb_proof_test COMMAND cb_proof_test)
  set_tests_properties(cb_proof_test PROPERTIES ENVIRONMENT "BBHOST_CB_RECORD_PROOF=1")
  # The twins' miss filter against the map walks it stands in for, without the GPU (tests/twin_filter_test.cpp;
  # twin_filter_test --bench times the miss path both ways).
  add_executable(twin_filter_test tests/twin_filter_test.cpp)
  target_include_directories(twin_filter_test PRIVATE src)
  add_test(NAME twin_filter_test COMMAND twin_filter_test)
  # A pipeline recipe recorded where draws pack their vertex elements, replayed where they do not
  # (host/vertex_plan.h; tests/vertex_plan_test.cpp).
  if(TARGET Vulkan::Headers)
    add_executable(vertex_plan_test tests/vertex_plan_test.cpp)
    target_include_directories(vertex_plan_test PRIVATE src)
    target_link_libraries(vertex_plan_test PRIVATE Vulkan::Headers)
    add_test(NAME vertex_plan_test COMMAND vertex_plan_test)
    # The buffer shadow's mirror-page copies: a page copied twice in one upload command buffer waits behind a barrier,
    # and the upload commands' last barrier orders the copies before shaders' reads too (host/shadow_copy_order.h).
    add_executable(shadow_copy_order_test tests/shadow_copy_order_test.cpp)
    target_include_directories(shadow_copy_order_test PRIVATE src)
    target_link_libraries(shadow_copy_order_test PRIVATE Vulkan::Headers)
    add_test(NAME shadow_copy_order_test COMMAND shadow_copy_order_test)
    # The device memory tracker's owners and heap classes, with the driver's
    # allocation calls faked (host/gpu_memtrack.h; tests/gpu_memtrack_test.cpp).
    add_executable(gpu_memtrack_test tests/gpu_memtrack_test.cpp src/host/gpu_memtrack.cpp src/host/slow_calls.cpp src/core/host_clock.cpp)
    target_include_directories(gpu_memtrack_test PRIVATE src)
    target_link_libraries(gpu_memtrack_test PRIVATE Vulkan::Headers Threads::Threads)
    add_test(NAME gpu_memtrack_test COMMAND gpu_memtrack_test)
  endif()
  # The engine's classes by the names they register (tools/class_catalog.cpp).
  add_executable(class_catalog tools/class_catalog.cpp src/decomp/insn.cpp)
  target_link_libraries(class_catalog PRIVATE eboot_kit)
  add_executable(sync_test tests/sync_test.cpp src/hle/sync.cpp src/host/main_wait.cpp src/core/futex.cpp)
  target_include_directories(sync_test PRIVATE src)
  target_link_libraries(sync_test PRIVATE pthread)
  add_test(NAME sync_test COMMAND sync_test)
  add_executable(at9_test tests/at9_test.cpp src/hle/ajm.cpp src/host/main_wait.cpp)
  target_include_directories(at9_test PRIVATE src third_party/libatrac9/C/src)
  target_link_libraries(at9_test PRIVATE atrac9 pthread)
  add_test(NAME at9_test COMMAND at9_test)
  set_tests_properties(at9_test PROPERTIES SKIP_RETURN_CODE 77)
  # Old-hardware sound (host/audio_crush.h, plugin API 21) on hand-made buffers.
  add_executable(audio_crush_test tests/audio_crush_test.cpp src/host/audio_crush.cpp)
  target_include_directories(audio_crush_test PRIVATE src)
  add_test(NAME audio_crush_test COMMAND audio_crush_test)
  # The movie player's events, and its close from inside one of them (tests/avplayer_events_test.cpp).
  add_executable(avplayer_events_test tests/avplayer_events_test.cpp)
  target_include_directories(avplayer_events_test PRIVATE src include)
  target_link_libraries(avplayer_events_test PRIVATE pthread)
  add_test(NAME avplayer_events_test COMMAND avplayer_events_test)
  set_tests_properties(avplayer_events_test PROPERTIES TIMEOUT 60)
  # An occlusion query block's words (tests/query_block_test.cpp).
  add_executable(query_block_test tests/query_block_test.cpp)
  target_include_directories(query_block_test PRIVATE src)
  add_test(NAME query_block_test COMMAND query_block_test)
  # Labels written by the host once their submission has run, a counter for the GPU (tests/label_landing_test.cpp).
  add_executable(label_landing_test tests/label_landing_test.cpp src/core/portable.cpp)
  target_include_directories(label_landing_test PRIVATE src include)
  target_link_libraries(label_landing_test PRIVATE pthread)
  add_test(NAME label_landing_test COMMAND label_landing_test)
  if(SDL3_FOUND)
    # Audio output lifetimes under concurrent writes, on SDL's dummy driver.
    add_executable(host_audio_test tests/host_audio_test.cpp src/host/audio.cpp src/host/audio_crush.cpp src/core/portable.cpp)
    target_include_directories(host_audio_test PRIVATE src)
    target_compile_definitions(host_audio_test PRIVATE BBHOST_HAVE_SDL3=1)
    target_link_libraries(host_audio_test PRIVATE SDL3::SDL3 pthread)
    add_test(NAME host_audio_test COMMAND host_audio_test)
    set_tests_properties(host_audio_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  endif()
  if(Vulkan_FOUND)
    add_executable(replay_compare_test tests/replay_compare_test.cpp)
    target_link_libraries(replay_compare_test PRIVATE replay_common)
    add_test(NAME replay_compare_test COMMAND replay_compare_test)
  endif()
  add_executable(dream_mirror_layout_test tests/dream_mirror_layout_test.cpp src/engine/dream_mirror_layout.cpp src/core/sha256.cpp)
  target_include_directories(dream_mirror_layout_test PRIVATE src)
  target_compile_features(dream_mirror_layout_test PRIVATE cxx_std_17)
  target_link_libraries(dream_mirror_layout_test PRIVATE gcn)
  add_test(NAME dream_mirror_layout_test COMMAND dream_mirror_layout_test)
  set_tests_properties(dream_mirror_layout_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(esd_test tests/esd_test.cpp src/engine/esd.cpp)
  target_include_directories(esd_test PRIVATE src)
  target_compile_features(esd_test PRIVATE cxx_std_17)
  target_link_libraries(esd_test PRIVATE gcn)
  add_test(NAME esd_test COMMAND esd_test)
  set_tests_properties(esd_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(rebirth_script_test tests/rebirth_script_test.cpp src/engine/rebirth_script.cpp src/engine/esd.cpp src/core/sha256.cpp)
  target_include_directories(rebirth_script_test PRIVATE src)
  target_compile_features(rebirth_script_test PRIVATE cxx_std_17)
  target_link_libraries(rebirth_script_test PRIVATE gcn)
  add_test(NAME rebirth_script_test COMMAND rebirth_script_test)
  set_tests_properties(rebirth_script_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(maiden_events_test tests/maiden_events_test.cpp src/engine/maiden_events.cpp src/core/sha256.cpp)
  target_include_directories(maiden_events_test PRIVATE src)
  target_compile_features(maiden_events_test PRIVATE cxx_std_17)
  target_link_libraries(maiden_events_test PRIVATE gcn)
  add_test(NAME maiden_events_test COMMAND maiden_events_test)
  set_tests_properties(maiden_events_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(randomizer_files_test tests/randomizer_files_test.cpp)
  target_include_directories(randomizer_files_test PRIVATE include src)
  target_compile_features(randomizer_files_test PRIVATE cxx_std_17)
  target_link_libraries(randomizer_files_test PRIVATE gcn)
  add_test(NAME randomizer_files_test COMMAND randomizer_files_test)
  set_tests_properties(randomizer_files_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(gcn_decode_test tests/gcn_decode_test.cpp)
  target_link_libraries(gcn_decode_test PRIVATE gcn)
  add_test(NAME gcn_decode_test COMMAND gcn_decode_test)
  set_tests_properties(gcn_decode_test PROPERTIES SKIP_RETURN_CODE 77)
  # The translation cache (src/host/translation_cache.cpp, which it includes)
  # against the shipped shader bundles.
  add_executable(translation_cache_test tests/translation_cache_test.cpp src/core/paced_file.cpp src/host/dxc.cpp src/host/shader_overrides.cpp)
  target_include_directories(translation_cache_test PRIVATE src ${CMAKE_BINARY_DIR}/gen)
  target_link_libraries(translation_cache_test PRIVATE gcn ZLIB::ZLIB ${CMAKE_DL_LIBS})
  add_dependencies(translation_cache_test bbhost_gcn_source_hash)
  add_test(NAME translation_cache_test COMMAND translation_cache_test)
  set_tests_properties(translation_cache_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # The translator's stamps (src/gcn/stamp.h) against what the translator, the lifts and the HLSL printer make of
  # every program in the game's shader bundles, two device profiles (tests/golden/translator_stamp.txt).
  add_executable(translator_stamp_test tests/translator_stamp_test.cpp src/core/paced_file.cpp src/host/dxc.cpp src/host/shader_overrides.cpp)
  target_include_directories(translator_stamp_test PRIVATE src ${CMAKE_BINARY_DIR}/gen)
  target_compile_definitions(translator_stamp_test PRIVATE BBHOST_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
  target_link_libraries(translator_stamp_test PRIVATE gcn ZLIB::ZLIB ${CMAKE_DL_LIBS})
  add_dependencies(translator_stamp_test bbhost_gcn_source_hash)
  add_test(NAME translator_stamp_test COMMAND translator_stamp_test)
  set_tests_properties(translator_stamp_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
  # The HLSL default (translation_cache.cpp, which it includes): compiles
  # behind the game, their lanes, the dump and edited HLSL; synthetic shaders,
  # skipped without DXC.
  add_executable(hlsl_default_test tests/hlsl_default_test.cpp src/core/paced_file.cpp src/host/dxc.cpp src/host/shader_overrides.cpp)
  target_include_directories(hlsl_default_test PRIVATE src ${CMAKE_BINARY_DIR}/gen)
  target_link_libraries(hlsl_default_test PRIVATE gcn ZLIB::ZLIB ${CMAKE_DL_LIBS})
  add_dependencies(hlsl_default_test bbhost_gcn_source_hash)
  add_test(NAME hlsl_default_test COMMAND hlsl_default_test)
  set_tests_properties(hlsl_default_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # Edited shaders as variants (host/shader_overrides.h, with translation_cache.cpp
  # included): salts, owners, sources compiled once, names; synthetic shaders,
  # skipped without DXC.
  add_executable(shader_overrides_test tests/shader_overrides_test.cpp src/core/paced_file.cpp src/host/dxc.cpp src/host/shader_overrides.cpp)
  target_include_directories(shader_overrides_test PRIVATE src ${CMAKE_BINARY_DIR}/gen)
  target_link_libraries(shader_overrides_test PRIVATE gcn ZLIB::ZLIB ${CMAKE_DL_LIBS})
  if(SPIRV_TOOLS_LIB)  # an edited shader's module validated as the host validates it
    target_compile_definitions(shader_overrides_test PRIVATE BBHOST_HAVE_SPIRV_TOOLS=1)
    target_link_libraries(shader_overrides_test PRIVATE ${SPIRV_TOOLS_LIB})
  endif()
  add_dependencies(shader_overrides_test bbhost_gcn_source_hash)
  add_test(NAME shader_overrides_test COMMAND shader_overrides_test)
  set_tests_properties(shader_overrides_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # The PC options' generated menu assets (engine/menu_assets.cpp, which it
  # includes) against the game's option movie and message bundles. The
  # config is menu_assets_ensure's (SKILL ISSUE in the bundle's stamp): clang
  # drops that call with the test's empty roots, GCC keeps it.
  add_executable(menu_assets_test tests/menu_assets_test.cpp src/core/config.cpp src/core/config_move.cpp src/core/sfo.cpp)
  target_include_directories(menu_assets_test PRIVATE src ${CMAKE_BINARY_DIR}/gen)
  target_link_libraries(menu_assets_test PRIVATE ZLIB::ZLIB)
  add_dependencies(menu_assets_test bbhost_version)
  add_test(NAME menu_assets_test COMMAND menu_assets_test)
  set_tests_properties(menu_assets_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # The setup window's "Compile shaders now" recommendation (host/shader_compile.h).
  add_executable(shader_compile_advice_test tests/shader_compile_advice_test.cpp)
  target_include_directories(shader_compile_advice_test PRIVATE src)
  add_test(NAME shader_compile_advice_test COMMAND shader_compile_advice_test)
  # Its child's stdout read to its end, and the result from its record
  # (host/shader_compile_read.h), on a scripted stream.
  add_executable(shader_compile_read_test tests/shader_compile_read_test.cpp)
  target_include_directories(shader_compile_read_test PRIVATE src)
  add_test(NAME shader_compile_read_test COMMAND shader_compile_read_test)
  if(SDL3_FOUND AND Vulkan_FOUND)
    # The same end to end: bbhost started again as the setup window starts
    # it, with children that pretend the compile (no GPU, no game).
    add_test(NAME shader_compile_e2e COMMAND bbhost --compile-selftest ${CMAKE_BINARY_DIR}/shader-compile-e2e)
    set_tests_properties(shader_compile_e2e PROPERTIES TIMEOUT 120)
  endif()
  # An older options file read and written back by bbhost itself
  # (host/options.h host_options_selftest), in a folder of its own: Character
  # motion's Velocity map, Off's name until 2026-11-10, reads as Off and is
  # written back as Off, and the Native frame clock's Off of the time it was
  # the default reads as On.
  add_test(NAME options_file_test COMMAND bbhost --options-selftest ${CMAKE_BINARY_DIR}/options-selftest)
  set_tests_properties(options_file_test PROPERTIES TIMEOUT 60)
  add_executable(gcn_wave_test tests/gcn_wave_test.cpp)
  target_link_libraries(gcn_wave_test PRIVATE gcn)
  add_test(NAME gcn_wave_test COMMAND gcn_wave_test)
  add_executable(gcn_half_device_test tests/gcn_half_device_test.cpp)
  target_link_libraries(gcn_half_device_test PRIVATE gcn)
  add_test(NAME gcn_half_device_test COMMAND gcn_half_device_test)
  add_executable(gcn_bindings_test tests/gcn_bindings_test.cpp)
  target_link_libraries(gcn_bindings_test PRIVATE gcn)
  add_test(NAME gcn_bindings_test COMMAND gcn_bindings_test)
  set_tests_properties(gcn_bindings_test PROPERTIES SKIP_RETURN_CODE 77)
  # The page-table walk census's scan (host/walk_census.h), on hand-made modules and the translator's own.
  add_executable(walk_census_test tests/walk_census_test.cpp)
  target_include_directories(walk_census_test PRIVATE src)
  target_link_libraries(walk_census_test PRIVATE gcn)
  add_test(NAME walk_census_test COMMAND walk_census_test)
  if(SPIRV_TOOLS_LIB)
    add_executable(gcn_translate_test tests/gcn_translate_test.cpp)
    target_link_libraries(gcn_translate_test PRIVATE gcn ${SPIRV_TOOLS_LIB})
    add_test(NAME gcn_translate_test COMMAND gcn_translate_test)
  set_tests_properties(gcn_translate_test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(gcn_lds_window_test tests/gcn_lds_window_test.cpp)
    target_link_libraries(gcn_lds_window_test PRIVATE gcn ${SPIRV_TOOLS_LIB})
    add_test(NAME gcn_lds_window_test COMMAND gcn_lds_window_test)
    add_executable(gcn_lift_test tests/gcn_lift_test.cpp)
    target_link_libraries(gcn_lift_test PRIVATE gcn ${SPIRV_TOOLS_LIB})
    add_test(NAME gcn_lift_test COMMAND gcn_lift_test)
  set_tests_properties(gcn_lift_test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(gcn_tess_lift_test tests/gcn_tess_lift_test.cpp)
    target_link_libraries(gcn_tess_lift_test PRIVATE gcn ${SPIRV_TOOLS_LIB})
    add_test(NAME gcn_tess_lift_test COMMAND gcn_tess_lift_test)
    set_tests_properties(gcn_tess_lift_test PROPERTIES SKIP_RETURN_CODE 77)
    # The geometry-shader lifts (ES and GS) on the effects bundle's particles, through HLSL and DXC where installed.
    add_executable(gcn_gs_lift_test tests/gcn_gs_lift_test.cpp src/host/dxc.cpp src/host/gs_emit_gate.cpp)
    target_link_libraries(gcn_gs_lift_test PRIVATE gcn ${SPIRV_TOOLS_LIB} ${CMAKE_DL_LIBS})
    add_test(NAME gcn_gs_lift_test COMMAND gcn_gs_lift_test)
    set_tests_properties(gcn_gs_lift_test PROPERTIES SKIP_RETURN_CODE 77)
    # What a lift loses to the pass over its masked writes (gcn/masked_writes.h): each module, and with the dump every
    # program of the game, run before and behind it on made-up inputs (tests/spirv_run.h).
    add_executable(masked_writes_test tests/masked_writes_test.cpp)
    target_link_libraries(masked_writes_test PRIVATE gcn ${SPIRV_TOOLS_LIB} Threads::Threads)
    add_test(NAME masked_writes_test COMMAND masked_writes_test)
    set_tests_properties(masked_writes_test PROPERTIES TIMEOUT 900)
    # A light behind a branch where it does not reach (gcn/range_guards.h): lights written for a rule each, and with the
    # dump every pixel program of the game, run before and behind the pass on made-up inputs.
    add_executable(range_guards_test tests/range_guards_test.cpp)
    target_link_libraries(range_guards_test PRIVATE gcn ${SPIRV_TOOLS_LIB} Threads::Threads)
    add_test(NAME range_guards_test COMMAND range_guards_test)
    set_tests_properties(range_guards_test PROPERTIES TIMEOUT 900)
    # PS1 vertex snapping (host/vertex_snap.h) on small hand-made vertex and geometry stages, validated.
    add_executable(vertex_snap_test tests/vertex_snap_test.cpp src/host/vertex_snap.cpp src/host/vertex_cutaway.cpp src/host/pixel_cutaway.cpp)
    target_include_directories(vertex_snap_test PRIVATE src)
    target_link_libraries(vertex_snap_test PRIVATE ${SPIRV_TOOLS_LIB})
    add_test(NAME vertex_snap_test COMMAND vertex_snap_test)
    # Where a vertex stage puts a mesh on the screen, read out of its module (host/vertex_affine.h), on small hand-made stages.
    add_executable(vertex_affine_test tests/vertex_affine_test.cpp src/host/vertex_affine.cpp)
    target_include_directories(vertex_affine_test PRIVATE src)
    target_link_libraries(vertex_affine_test PRIVATE ${SPIRV_TOOLS_LIB})
    add_test(NAME vertex_affine_test COMMAND vertex_affine_test)
    # The characters' store taken out of a finished vertex module, or kept and marked (host/vertex_capture.h): hand-made stages
    # and every vertex program of the game (with BBHOST_APP0), run as they were and as the driver gets them.
    add_executable(vertex_capture_test tests/vertex_capture_test.cpp)
    target_include_directories(vertex_capture_test PRIVATE src)
    target_link_libraries(vertex_capture_test PRIVATE gcn ${SPIRV_TOOLS_LIB} Threads::Threads)
    add_test(NAME vertex_capture_test COMMAND vertex_capture_test)
    set_tests_properties(vertex_capture_test PROPERTIES TIMEOUT 900)
    # A mesh's runs of triangles, and the ones outside the view a draw leaves out (host/mesh_runs.h).
    add_executable(mesh_runs_test tests/mesh_runs_test.cpp src/host/mesh_runs.cpp src/host/vertex_affine.cpp)
    target_include_directories(mesh_runs_test PRIVATE src)
    add_test(NAME mesh_runs_test COMMAND mesh_runs_test)
    # The meshes kept by the buffers they are drawn from (host/mesh_table.h): never one cut from another buffer's bytes.
    add_executable(mesh_table_test tests/mesh_table_test.cpp src/host/mesh_table.cpp src/host/mesh_thread.cpp src/host/mesh_runs.cpp
                                   src/host/vertex_affine.cpp src/host/cache_rw.cpp)
    target_include_directories(mesh_table_test PRIVATE src)
    target_link_libraries(mesh_table_test PRIVATE Threads::Threads)
    add_test(NAME mesh_table_test COMMAND mesh_table_test)
    # The recipes kept by the pipelines (host/recipe_table.h): a draw gets the one its own shape makes of the stage, or none.
    add_executable(recipe_table_test tests/recipe_table_test.cpp src/host/recipe_table.cpp src/host/mesh_thread.cpp)
    target_include_directories(recipe_table_test PRIVATE src)
    target_link_libraries(recipe_table_test PRIVATE Threads::Threads)
    add_test(NAME recipe_table_test COMMAND recipe_table_test)
    # What a constant buffer's home holds, for the CPU (host/home_bytes.h): never one change's bytes under another's number.
    add_executable(home_bytes_test tests/home_bytes_test.cpp src/host/home_bytes.cpp)
    target_include_directories(home_bytes_test PRIVATE src)
    target_link_libraries(home_bytes_test PRIVATE Threads::Threads)
    add_test(NAME home_bytes_test COMMAND home_bytes_test)
    # What of a draw's mesh the GPU has to be given (host/draw_runs.h): every triangle left out is outside, and by numbers
    # that are the draw's.
    add_executable(draw_runs_test tests/draw_runs_test.cpp src/host/draw_runs.cpp src/host/mesh_runs.cpp
                                  src/host/vertex_affine.cpp src/host/cache_rw.cpp)
    target_include_directories(draw_runs_test PRIVATE src)
    target_link_libraries(draw_runs_test PRIVATE ${SPIRV_TOOLS_LIB} Threads::Threads)
    add_test(NAME draw_runs_test COMMAND draw_runs_test)
    # Which walls may be drawn first by their depth (host/depth_first.h): both orders drawn pixel by pixel.
    add_executable(depth_first_test tests/depth_first_test.cpp)
    target_include_directories(depth_first_test PRIVATE src)
    add_test(NAME depth_first_test COMMAND depth_first_test)
    # Whether a graphics card is what the frame rate waits for (host/card_limit.h): cards and processors of any speed acted out.
    add_executable(card_limit_test tests/card_limit_test.cpp)
    target_include_directories(card_limit_test PRIVATE src)
    add_test(NAME card_limit_test COMMAND card_limit_test)
    # A pixel shader given the colour of the copy drawn before it (host/merge_draws.h).
    add_executable(merge_draws_test tests/merge_draws_test.cpp src/host/merge_draws.cpp)
    target_include_directories(merge_draws_test PRIVATE src)
    target_link_libraries(merge_draws_test PRIVATE ${SPIRV_TOOLS_LIB})
    add_test(NAME merge_draws_test COMMAND merge_draws_test)
    add_executable(gcn_names_test tests/gcn_names_test.cpp)
    target_link_libraries(gcn_names_test PRIVATE gcn ${SPIRV_TOOLS_LIB})
    add_test(NAME gcn_names_test COMMAND gcn_names_test)
    set_tests_properties(gcn_names_test PROPERTIES SKIP_RETURN_CODE 77)
    # The HLSL printer on synthetic lifts; compiled by DXC where it is installed.
    add_executable(gcn_hlsl_test tests/gcn_hlsl_test.cpp src/host/dxc.cpp)
    target_link_libraries(gcn_hlsl_test PRIVATE gcn ${SPIRV_TOOLS_LIB} ${CMAKE_DL_LIBS})
    add_test(NAME gcn_hlsl_test COMMAND gcn_hlsl_test)
    if(Vulkan_FOUND)
      add_executable(gcn_sampling_test tests/gcn_sampling_test.cpp)
      target_link_libraries(gcn_sampling_test PRIVATE gcn ${SPIRV_TOOLS_LIB} Vulkan::Vulkan)
      add_test(NAME gcn_sampling_test COMMAND gcn_sampling_test)
      set_tests_properties(gcn_sampling_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
      add_executable(indirect_clamp_test tests/indirect_clamp_test.cpp)
      target_include_directories(indirect_clamp_test PRIVATE src)
      target_link_libraries(indirect_clamp_test PRIVATE Vulkan::Vulkan)
      add_test(NAME indirect_clamp_test COMMAND indirect_clamp_test)
      set_tests_properties(indirect_clamp_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
      # The same tiles sorted and placed by the shaders (shaders/post_tiles.comp, .vert), against the CPU's.
      add_executable(post_tiles_gpu_test tests/post_tiles_gpu_test.cpp)
      target_include_directories(post_tiles_gpu_test PRIVATE src tests)
      target_link_libraries(post_tiles_gpu_test PRIVATE Vulkan::Vulkan)
      add_test(NAME post_tiles_gpu_test COMMAND post_tiles_gpu_test)
      set_tests_properties(post_tiles_gpu_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
      # A chain of the glow's passes by regions (shaders/glow_regions.comp, .vert) beside the same drawn whole, on the GPU.
      add_executable(glow_regions_gpu_test tests/glow_regions_gpu_test.cpp)
      target_include_directories(glow_regions_gpu_test PRIVATE src tests)
      target_link_libraries(glow_regions_gpu_test PRIVATE Vulkan::Vulkan)
      add_test(NAME glow_regions_gpu_test COMMAND glow_regions_gpu_test)
      set_tests_properties(glow_regions_gpu_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
      # A copy and the draw of the alpha over it (host/merge_draws.h) beside the same made one draw, on the GPU.
      add_executable(merge_draws_gpu_test tests/merge_draws_gpu_test.cpp src/host/merge_draws.cpp)
      target_include_directories(merge_draws_gpu_test PRIVATE src tests)
      target_link_libraries(merge_draws_gpu_test PRIVATE Vulkan::Vulkan)
      add_test(NAME merge_draws_gpu_test COMMAND merge_draws_gpu_test)
      set_tests_properties(merge_draws_gpu_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
      # The motion blur by tiles (shaders/motion_tiles.comp, _mask.vert, _rest.*) beside both its passes drawn whole, on the GPU.
      add_executable(motion_tiles_gpu_test tests/motion_tiles_gpu_test.cpp)
      target_include_directories(motion_tiles_gpu_test PRIVATE src tests)
      target_link_libraries(motion_tiles_gpu_test PRIVATE Vulkan::Vulkan)
      add_test(NAME motion_tiles_gpu_test COMMAND motion_tiles_gpu_test)
      set_tests_properties(motion_tiles_gpu_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    endif()
  endif()
endif()

# `cmake --build build --target smoke`: 60 s run must time out (124) without a core dump.
# For the Windows cross build (`cmake --build build-win --target smoke`) the
# run is bbhost.exe under wine, ended by BBHOST_EXIT_FLIP (tools/win_smoke.sh).
if(CMAKE_SYSTEM_NAME STREQUAL "Windows" AND CMAKE_CROSSCOMPILING)
  add_custom_target(smoke
    COMMAND ${CMAKE_SOURCE_DIR}/tools/win_smoke.sh $<TARGET_FILE:bbhost> ${CMAKE_BINARY_DIR}/smoke-run.log ${CMAKE_SOURCE_DIR}
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    DEPENDS bbhost
    USES_TERMINAL)
  # `cmake --build build-win --target package-win`: the zip a Windows machine
  # runs from (tools/win_package.sh; docs/building.md).
  add_custom_target(package-win
    COMMAND ${CMAKE_SOURCE_DIR}/tools/win_package.sh $<TARGET_FILE:bbhost> ${CMAKE_SOURCE_DIR}/build/win
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    # The official plugins too: the package carries them, and a CI build makes
    # nothing it is not asked for (v0.2.0's Windows zip shipped without them).
    DEPENDS bbhost bb_plugin_randomizer bb_plugin_boss_rush bb_plugin_mutators bb_plugin_quake bb_plugin_lohit bb_plugin_ps1 bb_plugin_iso bb_plugin_hunter_cam bb_plugin_debug_menu
    USES_TERMINAL)
else()
  add_custom_target(smoke
    COMMAND ${CMAKE_SOURCE_DIR}/tools/smoke.sh $<TARGET_FILE:bbhost> ${CMAKE_BINARY_DIR}/smoke-run.log ${CMAKE_SOURCE_DIR}
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    DEPENDS bbhost
    USES_TERMINAL)
endif()
