// The translation cache's temporaries a write cut short left behind
// (host/shader_cache_files.h remove_temporaries): path_tmp's names go - the
// file's name, ".tmp" and a thread id - and nothing else.
#include "host/shader_cache_files.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

namespace {
int g_fail = 0;
#define CHECK(c)                                                     \
    do {                                                             \
        if (!(c)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                \
        }                                                            \
    } while (0)
void put(const std::filesystem::path& p, std::size_t n) { std::ofstream(p, std::ios::binary) << std::string(n, 'x'); }
}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("bbhost-shader-cache-files-test-" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    using shader_cache_files::kTranslationBindless;
    using shader_cache_files::kTranslationSets;
    const std::string sets = (dir / kTranslationSets).string(), bindless = (dir / kTranslationBindless).string();
    put(sets, 10);                                           // the cache itself
    put(sets + ".tmp4154117", 1000);                         // a write cut short
    put(sets + ".tmp12", 24);                                // another
    put(sets + ".tmp", 5);                                   // no thread id: not path_tmp's
    put(sets + ".tmpx1", 5);                                 // not an id
    put(bindless + ".tmp7", 7);                              // the other mode's: its own call
    put(dir / "vulkan-pipeline-cache.bin.tmp", 3);           // the pipeline cache's own
    put(dir / "translation-cache.bin.bak.tmp9", 3);          // another file's
    std::uint64_t bytes = 0;
    CHECK(shader_cache_files::remove_temporaries(sets, bytes) == 2 && bytes == 1024);
    CHECK(fs::exists(sets) && !fs::exists(sets + ".tmp4154117") && !fs::exists(sets + ".tmp12"));
    CHECK(fs::exists(sets + ".tmp") && fs::exists(sets + ".tmpx1") && fs::exists(bindless + ".tmp7"));
    CHECK(fs::exists(dir / "vulkan-pipeline-cache.bin.tmp") && fs::exists(dir / "translation-cache.bin.bak.tmp9"));
    CHECK(shader_cache_files::remove_temporaries(bindless, bytes) == 1 && bytes == 1031 && !fs::exists(bindless + ".tmp7"));
    CHECK(shader_cache_files::remove_temporaries(sets, bytes) == 0 && bytes == 1031);  // nothing left of them
    CHECK(shader_cache_files::remove_temporaries("", bytes) == 0);
    CHECK(shader_cache_files::remove_temporaries((dir / "none" / kTranslationSets).string(), bytes) == 0);  // no such folder
    fs::remove_all(dir, ec);
    if (g_fail) return 1;
    std::printf("shader_cache_files_test: ok\n");
    return 0;
}
