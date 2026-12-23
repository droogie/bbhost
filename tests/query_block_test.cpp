// The occlusion query block's words (host/query_block.h): a total split over
// the eight depth blocks adds up to itself; a begin and an end read as the
// samples between them, whatever the totals' remainders; a block is not ready
// until all sixteen words are valid - so not after its begin alone, nor with
// an older query's ends left in it - and a dump writes nothing past its words.
#include "host/query_block.h"

#include <cstdio>
#include <cstring>
#include <random>

namespace {
int g_failed = 0;
void check_that(bool ok, const char* what, int line) {
    if (ok) return;
    if (++g_failed <= 40) std::printf("FAIL (line %d): %s\n", line, what);
}
#define CHECK(x) check_that((x), #x, __LINE__)
}  // namespace

int main() {
    using namespace query_block;
    CHECK(kBytes == 128 && kDumpBytes == 120);

    std::mt19937_64 rng(7);
    for (int n = 0; n < 200000; ++n) {
        const std::uint64_t total = n < 64 ? static_cast<std::uint64_t>(n) : rng() >> (4 + rng() % 56);
        std::uint64_t sum = 0;
        for (std::uint32_t k = 0; k < kPipes; ++k) {
            const std::uint64_t w = word(total, k);
            CHECK(w & kValid);
            sum += w & ~kValid;
        }
        CHECK(sum == total);
    }

    // [guard, block, guard]
    std::uint64_t mem[18];
    std::uint64_t* const block = mem + 1;
    for (int n = 0; n < 200000; ++n) {
        const std::uint64_t begin = rng() >> (8 + rng() % 40);
        const std::uint64_t passed = n % 3 == 0 ? 0 : n % 3 == 1 ? rng() % 16 : rng() >> 40;
        const bool cleared = n & 1;  // by the game, at its Begin; else an older query's words are still in it
        for (std::uint64_t& w : mem) w = 0xa5a5a5a5a5a5a5a5ull;
        if (cleared) std::memset(block, 0, kBytes);
        std::uint64_t got = ~0ull;
        if (cleared) CHECK(!samples(block, &got));
        store(block, begin, true);
        CHECK(!samples(block, &got) && got == ~0ull);  // begun, not ended
        store(block + 1, begin + passed, false);
        CHECK(samples(block, &got) && got == passed);
        CHECK(mem[0] == 0xa5a5a5a5a5a5a5a5ull && mem[17] == 0xa5a5a5a5a5a5a5a5ull);
        // One word not written yet: not ready.
        const std::uint32_t k = static_cast<std::uint32_t>(rng() % 16);
        const std::uint64_t kept = block[k];
        block[k] = 0;
        CHECK(!samples(block, &got));
        block[k] = kept;
    }

    // A dump at the block without a query's begin (kind 2) leaves the ends as they are.
    std::memset(block, 0, kBytes);
    store(block + 1, 40, false);
    store(block, 8, false);
    std::uint64_t got = 0;
    CHECK(samples(block, &got) && got == 32);

    std::printf("query_block_test: %s\n", g_failed ? "FAILED" : "ok");
    return g_failed ? 1 : 0;
}
