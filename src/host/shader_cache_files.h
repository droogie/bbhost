// The translation cache's files in <data root>/bbhost (host/translation_cache.h):
// one per descriptor mode (bindless or a set per draw: Bindless descriptors, host/draw_path.h).
//
// A translation, its lift and DXC's module differ between the two modes, and
// one file's cap (256 MiB) held one mode of a few places, not both: after Old
// Yharnam, Central Yharnam and the Nightmare of Mensis, bindless took about
// 230 MiB and a set per draw about 245 MiB, so a start in the other mode than
// the last one's found most of its stages gone and compiled ~3,200 DXC modules
// behind the game again, 2-3 minutes of two threads - and "Compile shaders
// now" compiled both modes into a file that kept neither whole. So each mode
// has its own file, and a start loads only its own: the memory a start holds
// for it is one mode's, as before (the Steam Deck's included). The set per
// draw's keeps the file's old name. The pipeline cache is the driver's and
// holds both.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>

namespace shader_cache_files {

constexpr const char* kTranslationSets = "translation-cache.bin";
constexpr const char* kTranslationBindless = "translation-cache-bindless.bin";
constexpr const char* translation(bool bindless) { return bindless ? kTranslationBindless : kTranslationSets; }

// The temporaries a write of the cache file at `path` cut short left behind,
// removed: a start ended from outside (SIGTERM, a Steam stop) while the file
// was written leaves its temporary - the file's name, ".tmp" and the writing
// thread's id (translation_cache.cpp's path_tmp), as large as the file - under
// a name of its own each time, so they gathered. Their count, and their bytes
// added to `bytes`. Called at the start, before the load and any save (gpu.cpp);
// kept out of translation_cache.cpp, which is in the translator's fingerprint.
inline std::size_t remove_temporaries(const std::string& path, std::uint64_t& bytes) {
    if (path.empty()) return 0;
    const std::filesystem::path file(path);
    const std::string stem = file.filename().string() + ".tmp";
    std::size_t count = 0;
    std::error_code ec;
    std::filesystem::directory_iterator it(file.parent_path(), ec), end;
    for (; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name.size() <= stem.size() || name.compare(0, stem.size(), stem) != 0) continue;
        if (!std::all_of(name.begin() + static_cast<std::ptrdiff_t>(stem.size()), name.end(), [](char c) { return c >= '0' && c <= '9'; })) {
            continue;  // path_tmp's names alone: the thread's id
        }
        std::error_code es, er;
        const std::uintmax_t size = std::filesystem::file_size(it->path(), es);
        if (!std::filesystem::remove(it->path(), er)) continue;
        ++count;
        if (!es) bytes += size;
    }
    return count;
}

}  // namespace shader_cache_files
