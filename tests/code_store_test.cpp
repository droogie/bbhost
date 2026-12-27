// Code changed while threads run it (engine/code_store.h): what lies within one aligned word goes in with one store, so a
// thread that runs it finds the one instruction or the other - Quake's dash step is such a site, five bytes changed back
// and forth in play. Longer ones end as asked, word by word, and nothing beside them moves.
#include "engine/code_store.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include <immintrin.h>
#include <sys/mman.h>

namespace {

int g_failed = 0;
#define CHECK(what)                                                     \
    do {                                                                \
        if (!(what)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #what); \
            ++g_failed;                                                 \
        }                                                               \
    } while (0)

void places() {
    // Every length up to 40 bytes at every place in a word, code and value.
    alignas(64) std::uint8_t at[80], was[80];
    std::uint8_t to[40];
    for (std::size_t n = 1; n <= sizeof(to); ++n) {
        for (std::size_t off = 8; off < 16; ++off) {
            for (const bool code : {false, true}) {
                for (std::size_t k = 0; k < sizeof(at); ++k) at[k] = was[k] = static_cast<std::uint8_t>(3 * k + n);
                for (std::size_t k = 0; k < n; ++k) to[k] = static_cast<std::uint8_t>(k ? 0x80 + k : 0xe9);
                code_store::write(at + off, to, n, code);
                CHECK(std::memcmp(at + off, to, n) == 0);
                CHECK(std::memcmp(at, was, off) == 0);
                CHECK(std::memcmp(at + off + n, was + off + n, sizeof(at) - off - n) == 0);
            }
        }
    }
    CHECK(code_store::in_one_word(at, 8) && code_store::in_one_word(at + 3, 5));
    CHECK(!code_store::in_one_word(at + 4, 5) && !code_store::in_one_word(at, 9) && !code_store::in_one_word(at, 0));
}

// A function of two instructions, `mov eax, 1; ret`, the first by turns a jump to `mov eax, 2; ret`, at `off` in a word.
void run(std::size_t off) {
    void* const m = mmap(nullptr, 0x1000, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) {
        std::printf("no page to run code from\n");
        return;
    }
    auto* const page = static_cast<std::uint8_t*>(m);
    std::uint8_t* const f = page + 64 + off;
    std::uint8_t* const other = page + 0x700;
    constexpr std::uint8_t kOne[] = {0xb8, 1, 0, 0, 0}, kTwo[] = {0xb8, 2, 0, 0, 0, 0xc3};
    std::memcpy(f, kOne, sizeof(kOne));
    f[5] = 0xc3;
    std::memcpy(other, kTwo, sizeof(kTwo));
    std::uint8_t jump[5] = {0xe9};
    const auto rel = static_cast<std::int32_t>(other - (f + 5));
    std::memcpy(jump + 1, &rel, 4);
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> ones{0}, twos{0}, wrong{0};
    std::vector<std::thread> callers;
    for (int t = 0; t < 3; ++t) {
        callers.emplace_back([&] {
            std::uint64_t one = 0, two = 0, bad = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                const int got = reinterpret_cast<int (*)()>(f)();
                (got == 1 ? one : got == 2 ? two : bad) += 1;
            }
            ones += one;
            twos += two;
            wrong += bad;
        });
    }
    for (int k = 0; k < 40000 || (k < 4000000 && (k & 1023)); ++k) {
        code_store::write(f, k & 1 ? kOne : jump, 5, true);
        for (int w = 0; w < 20; ++w) _mm_pause();
        if (k % 256 == 0) std::this_thread::yield();
    }
    stop = true;
    for (std::thread& t : callers) t.join();
    std::printf("at %zu in its word: %llu calls answered by the one, %llu by the other, %llu wrong\n", off,
                static_cast<unsigned long long>(ones.load()), static_cast<unsigned long long>(twos.load()),
                static_cast<unsigned long long>(wrong.load()));
    CHECK(wrong == 0);
    CHECK(ones + twos > 0);
    munmap(m, 0x1000);
}

}  // namespace

int main() {
    places();
    for (std::size_t off = 0; off < 4; ++off) run(off);
    if (g_failed) return 1;
    std::printf("code_store_test: ok\n");
    return 0;
}
