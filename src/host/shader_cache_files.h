// The translation cache's files in <data root>/bbhost (host/translation_cache.h):
// one per descriptor mode (bindless or a set per draw: Bindless descriptors, host/draw_path.h).
//
// A translation, its lift and DXC's module differ between the two modes, and
// one file's cap (256 MiB then) held one mode of a few places, not both: after
// Old Yharnam, Central Yharnam and the Nightmare of Mensis, bindless took about
// 230 MiB and a set per draw about 245 MiB, so a start in the other mode than
// the last one's found most of its stages gone and compiled ~3,200 DXC modules
// behind the game again, 2-3 minutes of two threads - and "Compile shaders
// now" compiled both modes into a file that kept neither whole. So each mode
// has its own file, and a start opens only its own. The set per draw's keeps
// the file's old name. The pipeline cache is the driver's and holds both.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>

namespace shader_cache_files {

// What one translation cache file may hold (compressed), past which it is
// written again whole and the entries the writing start did not use are left
// out, oldest first. Disk, not memory: a start holds the file's index and
// reads each entry as it takes it (host/translation_cache.cpp). The twelve
// places of the tour came to 246 MiB, 96% of the old 256 MiB cap: 13,211
// entries - 4,866 translations (169 MiB), 3,407 lifts (41 MiB), 3,400 DXC
// modules (36 MiB) and 1,538 resource paths - almost all of them made as the
// game created its shaders at the start, before the first place. Not one of
// the translator's stamps (gcn/stamp.h): a change keeps the shader caches.
constexpr std::uint64_t kTranslationMaxBytes = 1024ull << 20;

constexpr const char* kTranslationSets = "translation-cache.bin";
constexpr const char* kTranslationBindless = "translation-cache-bindless.bin";
constexpr const char* translation(bool bindless) { return bindless ? kTranslationBindless : kTranslationSets; }

// The temporaries a write of the cache file at `path` cut short left behind,
// removed: a start ended from outside (SIGTERM, a Steam stop) while the file
// was written leaves its temporary - the file's name, ".tmp" and the writing
// thread's id (translation_cache.cpp's path_tmp), as large as the file - under
// a name of its own each time, so they gathered. Their count, and their bytes
// added to `bytes`. Called at the start, before the load and any save (gpu.cpp).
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
