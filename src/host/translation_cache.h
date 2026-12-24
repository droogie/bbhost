#pragma once

// The translation cache (<data root>/bbhost/translation-cache.bin, beside the
// pipeline cache and off with it; BBHOST_TRANSLATION_CACHE=0 turns it off
// alone): what gcn::translate made of a program, kept between runs.
//
// Every start used to translate every shader GX creates again - ~1,350 pixel
// and ~1,660 vertex shaders, each twice (once for its resource paths, once for
// its stage) and then lifted, the stage manifest's few hundred and the compute
// shaders: 14 s of worker CPU in a world run on the Radeon 8060S (translate
// and lift 9.9 s + 3.8 s, libraries 0.2 s - the driver's pipeline cache had
// already made the compiles free; cpu.md CPU-13). The translation is a pure
// function of the program, its TranslateOptions and a few process-wide
// switches (gcn::translation_switches), and the lift one of the same and the
// translation, so a start can take an earlier one's results instead: keyed on
// all three, and on the translator's own sources (src/gcn,
// cmake/translator_fingerprint.cmake), so a build with another translator or
// lifter starts the file again. Kyo's preload keeps its SPIR-V the same way.
//
// Entries are compressed (zlib) and read lazily, at a lookup; the file is read
// whole at device start, rewritten whole (to a temporary a chunk at a time,
// then renamed) once 4 MiB or 2% of new translations have come in - at most
// once a minute - and at exit.

#include "gcn/lift.h"
#include "gcn/translate.h"

#include <string>

namespace gpu {

// What a translation is for. kPaths: read for its metadata only - its bindings
// (paths_for, the resource paths a compile at creation offers it), and a
// lift's reference where the stage is lifted (render.cpp translation_for) -
// so its entry keeps no SPIR-V and the result has none, taken from the cache
// or not. The lifts' entries are kept under uses of their own (lift_cached).
enum class TranslationUse : std::uint8_t { kStage = 0, kPaths = 1, kLiftPixel = 2, kLiftVertex = 3, kLiftLs = 4, kLiftDomain = 5, kLiftHull = 6,
                                           kLiftCompute = 7, kHlsl = 8, kLiftEs = 9, kLiftGs = 10 };

// gcn::translate through the cache.
gcn::TranslateResult translate_cached(const gcn::Program& prog, const gcn::TranslateOptions& o,
                                      TranslationUse use = TranslationUse::kStage);
// gcn::lift_pixel_shader (`vertex` false) or gcn::lift_vertex_shader through
// the cache. `reference` must be translate_cached(prog, o)'s result, as every
// lift's is: the entry is keyed on the program and options alone. A lift taken
// from the cache has its SPIR-V and rejections, not its proof or listing,
// which no caller reads.
gcn::LiftResult lift_cached(bool vertex, const gcn::Program& prog, const gcn::TranslateOptions& o, const gcn::TranslateResult& reference);
// gcn::lift_compute_shader through the cache, the same way: `reference` is
// translate_cached(prog, o)'s result, the dispatch's translation.
gcn::LiftResult lift_compute_cached(const gcn::Program& prog, const gcn::TranslateOptions& o, const gcn::TranslateResult& reference);
// A tessellation stage's lift (gcn::lift_ls_shader for kLiftLs,
// gcn::lift_hull_shader for kLiftHull, gcn::lift_domain_shader for
// kLiftDomain) the same way, keyed on its TessLift too.
gcn::LiftResult lift_tess_cached(TranslationUse use, const gcn::Program& prog, const gcn::TranslateOptions& o, const gcn::TranslateResult& reference,
                                 const gcn::TessLift& tess);
// A geometry-shader draw's ES (kLiftEs, gcn::lift_es_shader) or GS (kLiftGs,
// gcn::lift_gs_shader) the same way, keyed on its GsLift too.
gcn::LiftResult lift_gs_cached(TranslationUse use, const gcn::Program& prog, const gcn::TranslateOptions& o, const gcn::TranslateResult& reference,
                               const gcn::GsLift& gs);

// HLSL, on by default: every lift lift_cached, lift_compute_cached and
// lift_tess_cached return is printed as HLSL (gcn/hlsl.h) and compiled by DXC
// (host/dxc.h, libdxcompiler loaded at run time), and the stage takes DXC's
// SPIR-V in place of the lifter's when it declares the same interface and
// keeps the lift's operations (gcn::hlsl_interface_diff, hlsl_operation_diff).
// Anything else - DXC not found, a module the printer does not take, a
// compile error, a difference - keeps the lifter's SPIR-V and is counted by
// reason in the exit report. The result is kept in this cache under its own
// use (kHlsl), keyed on the lifted module, DXC's version and its arguments.
//
// Nothing waits on DXC (the default, BBHOST_HLSL=2): a stage takes DXC's
// module when the cache has it and the lift's otherwise, and bb-hlsl threads
// (BBHOST_HLSL_THREADS, two; one below eight hardware threads) compile the
// missing modules at the lowest priority, after the start's own compiles, in
// the order hlsl_lane gives - for the next start, which takes them. So the
// first start is the lift's, and each later one has DXC's modules for every
// stage met before. BBHOST_HLSL=1 compiles at use instead (the start waits
// on DXC: for checks), BBHOST_HLSL=0 is the lift alone; either wins over the
// Shaders setting (hlsl_set_setting). BBHOST_HLSL_O=0..3 sets DXC's
// optimization level (default 3), BBHOST_HLSL_DXC the library to load,
// BBHOST_HLSL_DUMP=<dir> (or 1: <data>/bbhost/hlsl-dump) writes each module's
// HLSL there - made from the game's shaders, it stays on this machine - and
// <data>/bbhost/shaders/ holds edited copies of those files, which replace the
// stage's module (hlsl_set_folders).
bool hlsl_on();
// 0 lift only, 1 compile at use, 2 compile behind the game (the default).
int hlsl_mode();
// The Shaders setting, read before the first lift: HLSL (true) or the lift
// alone. BBHOST_HLSL wins over it.
void hlsl_set_setting(bool hlsl);
// The compile session (host_gpu_set_compile_session): the missing modules are
// compiled where the stage is made, at once, not behind the game.
void hlsl_set_inline(bool on);
// For the session's report: stages that took DXC's module, compiled now, and
// kept the lift, with the reasons ("why xN" a line).
void hlsl_counts(std::uint64_t& taken, std::uint64_t& compiled, std::uint64_t& kept, std::string& reasons);
// The calling thread's lane for the modules it meets (bb-hlsl takes the
// lowest first; within one, in the order met): a draw's (the default), the
// manifests' replays of what earlier starts drew, GX's creation of every
// shader at the start, and predictions or the opt-in sweep.
enum HlslLane { kHlslLaneDrawn = 0, kHlslLaneManifest = 1, kHlslLaneCreated = 2, kHlslLaneLater = 3 };
void hlsl_lane(int lane);
int hlsl_lane_now();
// The program the calling thread's next lift is made from (its GX name, or
// the eboot's footer hash): the dump's and an edited file's header names it,
// so a modder finds a shader by name. `salt`: the edited shaders the stage's
// key names (host/shader_overrides.h override_salt), which that lift compiles
// with - 0, none: a key without the salt holds the lift's own module, or
// DXC's. Taken by that lift: every caller names its lift on the line before.
void hlsl_name_next(std::string name, std::uint64_t salt = 0);
// Whether the calling thread's last lift took an edited shader's module (its
// stage, pipelines and libraries are the run's own: never kept in a file).
bool hlsl_took_override();
// A program's stable name, as the dump and the edited files name it: its
// bundle entry and GX's name ("GXGuiShader_Tex.ppo@6d921b0b"), or GX's name
// alone for the eboot's own programs.
std::string hlsl_file_name(const std::string& program);
// A cloth mesh's velocity vertex shader, by its GX name: its lift reads its
// inputs 0 and 1 again at locations 14 and 15 for the previous position
// (translation_cache.cpp velo_cloth_prev; render.cpp binds them).
bool velo_cloth_vs(const std::string& name);
// gpu.cpp's: a GX name's bundle entry ("GXFlver_Sword_Gbuf_[A].ppo"), for the
// dump's header; read only when a dump or an edited file is printed.
void hlsl_set_name_lookup(std::string (*lookup)(const std::string& name));
// render.cpp's stage cache: the stage `stage_key` holds the lift this thread
// met last, whose DXC module waits behind the game; and a draw took that
// stage, so its module goes to the front.
void hlsl_tag_stage(std::uint64_t stage_key);
void hlsl_note_drawn(std::uint64_t stage_key);
// render.cpp's precompile workers: bb-hlsl waits while this says they are busy.
void hlsl_set_busy_probe(bool (*busy)());
// At device start: <bbhost_dir>/hlsl-dump, BBHOST_HLSL_DUMP=1's folder, and
// <bbhost_dir>/shaders, edited HLSL named as the dump names its files, which
// replaces the module of the stages it is named for (host/shader_overrides.h).
// The off switch first (hlsl_set_overrides): `on` false, or the HLSL path
// off, and no edited shader applies - `why_off` says what turned them off.
void hlsl_set_overrides(bool on, const std::string& why_off);
void hlsl_set_folders(const std::string& bbhost_dir);
// BBHOST_HLSL: whether `module` is DXC's module of a lift - one the switch gave
// a stage in the lift's place; the engine's names put on it afterwards leave
// it the same module - and if so, the lift's own SPIR-V in `lift`. A driver
// that refuses a pipeline of DXC's modules gets it built from the lifts'
// instead (render.cpp create_gfx_pipeline, gpu.cpp's compute pipelines): the
// draw or dispatch is never skipped for it.
bool hlsl_lift_of(const std::vector<std::uint32_t>& module, std::vector<std::uint32_t>& lift);
// The words to read what a stage works out from (host/vertex_affine.h): the
// lift's where `module` is DXC's of one, else the module's own. Empty where it
// is an edited shader's, which may work out something else than the lift it
// stands for, and where the lift is not to be had any more.
std::vector<std::uint32_t> hlsl_arithmetic_of(const std::vector<std::uint32_t>& module);
// Such a refusal (`what` was being built), with the number of stages built
// from their lifts instead and whether the driver took that; counted by
// `what` in the exit report's HLSL line.
void hlsl_note_refused(const char* what, int stages, bool rebuilt);
// Stages a later pipeline gave their lift's module before its first attempt,
// their DXC module refused in an earlier one; counted in the same line.
void hlsl_note_lift_again(int stages);
// A pipeline holding this module was refused by the driver: when it is an
// edited shader's, that shader's state says so.
void hlsl_note_override_refused(const std::vector<std::uint32_t>& module);

// At device start, after the device's features are given to the translator
// (they are part of every key).
void translation_cache_load(const std::string& path);
// The whole file, when translations were added since the last write; `force`
// writes now (the exit), otherwise once 4 MiB or 2% of it is new, at most once
// a minute.
void translation_cache_save(const std::string& path, bool force);
// The same on a thread of its own (the 300-flip report's).
void translation_cache_save_async(const std::string& path);
// The exit report's line.
void translation_cache_report();
// Since the last call: "translations N cached (x ms), M translated (y ms)", or
// empty when there were none (the 300-flip report).
std::string translation_cache_window();
// The translator's and the HLSL printer's stamps (gcn/stamp.h), which the
// shader caches are stamped with: another one starts them all again. They name
// what the two make, not their sources: a comment, a refactor or the cache's
// own file keeps every cache.
const char* translator_fingerprint();
// The calling thread's translations and lifts join the cache only while it
// holds less than its byte limit, so they never push out what the game used:
// the first start's compile of every shader in the game's bundles (render.cpp,
// the shader sweep). Their count left out, for its report.
void translation_cache_bounded(bool on);
std::uint64_t translation_cache_bounded_left_out();
// Translations and lifts the cache did not have so far (made and stored): the
// loading screen's wait asks whether a load's shader work was cold.
std::uint64_t translation_cache_miss_count();
// This start had no translations to take: the cache was empty, unreadable or
// another translator's, so every shader is translated again. False with the
// cache off, and before it is loaded.
bool translation_cache_cold();

}  // namespace gpu
