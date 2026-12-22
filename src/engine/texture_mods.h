#pragma once
// Loose-file textures: a DDS file in the mods folder takes the place of one of
// the game's textures, by the name its TPF gives it (engine/texture_origin.h).
//
//   <mods>/textures/<pack>/<entry>.dds         the loose files: win over every mod
//   <mods>/<Mod>/textures/<pack>/<entry>.dds   each enabled mod's, in the Mods tab's order
//   <mods>[/<Mod>]/textures/<entry>.dds        that entry in every pack
//
// <pack> and <entry> as BBHOST_TEX_DUMP writes them (host/textures.cpp's
// dump_path_part), so a dumped file put back replaces its texture. Names are
// compared lower-case. The index is built once at start on a thread of its own:
// every file's header is read and checked there (host/dds.h's read: the files
// are untrusted input), so a texture's creation only looks a name up. With no
// textures folder anywhere it costs one stat a folder at start and one relaxed
// load a texture made after. The same thread walks the folders again every 2 s:
// a file changed, added or removed moves epoch(), and the GPU side makes again
// the images concerned (host/textures.cpp's textures_follow_mods_locked).
#include "host/dds.h"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace texture_mods {

// A replacement file as the index read it.
struct Source {
    std::filesystem::path file;  // the file
    std::string shown;     // "<mod>/textures/<relative path>" for the log and F12
    std::uint64_t size = 0;  // its length when indexed
    std::int64_t mtime = 0;  // its time then (a re-walk reads the header again only when one of the two changed)
    gpu::dds::Info info;   // its header, checked
    std::uint32_t id = 0;  // 1-based, for the log
    // Not read when its texture was made (note_failed), or left out (exclude): the surfaces made from it are made again
    // from the game's data.
    mutable std::atomic<bool> failed{false};
    // When its read failed (steady clock, ms; 0: never): a walk 30 s later reads it again as a new Source, which
    // replaces the texture again if the file can be read by then (a file an editor or a scanner held for a moment).
    mutable std::atomic<std::int64_t> read_failed_ms{0};
    std::uint32_t failed_before = 0;  // the reads of this same file that failed before this Source: each doubles the wait
};

// Starts building the index: `root` the mods folder (its loose files win), `mod_dirs` the enabled mods' folders, the one
// that wins first (core/mods.h's mods_enabled_dirs). Returns at once; textures made before it is done are not replaced.
void start(const std::string& root, const std::vector<std::string>& mod_dirs);
// Whether a textures folder with a file to use was found (a relaxed load): false, nothing else here is asked a texture.
bool on();
// Moved by every change of the folders the watcher found (0 until one): the GPU side compares it once a submission.
std::uint64_t epoch();
// Whether `s` is still the file the index has at its path (not changed, removed or left out since).
bool current(const Source& s);
// The file replacing the texture named `name` (texture_origin's id), or null: by "pack/entry", then by "entry". Answered
// once a name, then from its cache.
std::shared_ptr<const Source> source_for(std::uint32_t name);
// Reads the levels [first, info.levels) of every layer of `s` into `dst`: level l of layer k at dst_off[l - first] +
// k * dst_slice[l - first], each dds::level_bytes(info, l) long. The file's length is asked again first (it may have
// changed since the index): false, and nothing read past its end, when it no longer holds them.
bool read_levels(const Source& s, std::uint32_t first, std::uint8_t* dst, const std::vector<std::size_t>& dst_off,
                 const std::vector<std::size_t>& dst_slice);
// A replacement made into an image of `bytes` of video memory in place of a texture of `game_bytes`, or let go (add false).
void note_made(const Source& s, std::uint64_t bytes, std::uint64_t game_bytes, bool add);
// A file that could not be read when its texture was made (changed or gone since the index): logged once, never used again.
void note_failed(const Source& s);
// A replacement something reads or writes in the game's texture's terms (a copy, a shader's store): the file is left out
// from then on, `why` logged once.
void exclude(const Source& s, const char* why);
// The exit report's line: what was indexed and refused, and what the replacements hold in video memory over the
// textures they replace ("" with no textures folder).
std::string report();
// The video-memory report's: the replacements' video memory now ("" with none made).
std::string memory_line();

}  // namespace texture_mods
