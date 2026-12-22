// The pipeline cache's file (host/pipeline_cache_file.h): a cache of another device or driver version is not taken for ours,
// and what a driver holds after it dropped the file's is written while the game runs.
#include "host/pipeline_cache_file.h"

#include <cstdio>
#include <vector>

namespace {
int g_failed = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failed;
    std::printf("FAIL: %s\n", what);
}

using pipeline_cache_file::Id;
using pipeline_cache_file::is_ours;
using pipeline_cache_file::worth_writing;

std::vector<char> cache_of(const Id& id, std::uint32_t length, std::uint32_t version, std::size_t size) {
    std::vector<char> v(size < 32 ? 32 : size, '\x5a');
    const std::uint32_t head[4] = {length, version, id.vendor, id.device};
    std::memcpy(v.data(), head, sizeof head);
    std::memcpy(v.data() + 16, id.uuid, 16);
    v.resize(size);
    return v;
}
}  // namespace

int main() {
    Id ours{0x10de, 0x2786, {}};
    for (int k = 0; k < 16; ++k) ours.uuid[k] = static_cast<std::uint8_t>(3 * k + 1);
    const auto taken = [&](const std::vector<char>& v) { return is_ours(v.data(), v.size(), ours); };

    check(taken(cache_of(ours, 32, 1, 4096)), "our own cache is ours");
    check(taken(cache_of(ours, 32, 1, 32)), "a cache of the header alone is ours");
    check(taken(cache_of(ours, 48, 1, 4096)), "a longer header of the same version is ours");
    check(!taken({}), "no bytes are nobody's");
    check(!taken(cache_of(ours, 32, 1, 31)), "a header cut short is not ours");
    check(!taken(cache_of(ours, 31, 1, 4096)), "a header that says it is shorter than one is not ours");
    check(!taken(cache_of(ours, 64, 1, 48)), "a header longer than the file is not ours");
    check(!taken(cache_of(ours, 32, 2, 4096)), "another version's header is not ours");
    for (int k = 0; k < 16; ++k) {
        Id other = ours;
        other.uuid[k] ^= 0x80;
        check(!taken(cache_of(other, 32, 1, 4096)), "another driver version's cache is not ours");
    }
    Id other = ours;
    other.vendor = 0x1002;
    check(!taken(cache_of(other, 32, 1, 4096)), "another vendor's cache is not ours");
    other = ours;
    other.device ^= 1;
    check(!taken(cache_of(other, 32, 1, 4096)), "another device's cache is not ours");

    constexpr std::size_t kMib = std::size_t{1} << 20;
    check(!worth_writing(200 * kMib, 200 * kMib), "an unchanged cache stays unwritten");
    check(!worth_writing(200 * kMib + 39 * 1024, 200 * kMib), "a little more waits for a later save");
    check(!worth_writing(303 * kMib, 300 * kMib), "under 4 MiB more waits");
    check(!worth_writing(305 * kMib, 300 * kMib), "under 2% more waits");
    check(worth_writing(306 * kMib, 300 * kMib), "2% more is written");
    check(worth_writing(104 * kMib, 100 * kMib), "4 MiB more is written");
    check(!worth_writing(103 * kMib, 100 * kMib), "3 MiB more waits");
    check(!worth_writing(0, 0), "nothing is not written");
    check(!worth_writing(3 * kMib, 0), "the first 3 MiB wait");
    check(worth_writing(4 * kMib, 0), "the first 4 MiB are written");
    // The driver dropped the file's 211 MiB (another process's, a driver's that says nothing): what it has built since is written.
    check(worth_writing(104 * kMib, 211 * kMib), "a cache under half the file is all new");
    check(!worth_writing(2 * kMib, 211 * kMib), "2 MiB in place of the file's wait, as the first 2 MiB would");
    // AMD's Windows driver took the file and gave back 9 KiB less (41,797 KiB read, 41,788 at the save): not written again.
    check(!worth_writing(41788 * 1024, 41797 * 1024), "a little smaller than the file is the file taken: not written");
    check(!worth_writing(150 * kMib, 211 * kMib), "smaller, but over half the file: the file taken, not written");
    check(worth_writing(105 * kMib, 211 * kMib), "under half the file is written");

    if (g_failed) {
        std::printf("%d checks failed\n", g_failed);
        return 1;
    }
    std::printf("pipeline cache file: ok\n");
    return 0;
}
