// The highest of a draw's 16-bit indices (host/index_max.h) is the plain loop's
// for every count, alignment and spread of values: counts 0-300 at each of
// eight starting offsets, then long index buffers, indices around the top bit's
// edge (0x7fff, 0x8000, 0xffff), the highest at each place of a step, and
// buffers all of one value. Then five deliberate mistakes, each of which must
// be caught.
#define INDEX_MAX_MUTANTS
#include "host/index_max.h"

#include <cstdio>
#include <random>
#include <vector>

int g_index_max_mutant = 0;

namespace {

int g_failed = 0;
long g_checks = 0;
void check(bool ok, const char* what, std::uint32_t n, std::uint32_t off) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        if (!g_index_max_mutant && g_failed <= 8) std::printf("FAIL: %s (count %u, offset %u)\n", what, n, off);
    }
}

void same(const std::uint16_t* p, std::uint32_t n, std::uint32_t off, const char* what) {
    check(index_max::u16(p, n) == index_max::u16_loop(p, n), what, n, off);
}

void all_cases() {
    std::mt19937 r(7);
    std::vector<std::uint16_t> buf(70000 + 16);
    const std::uint32_t tops[] = {1, 2, 0x100, 0x7fff, 0x8000, 0x8001, 0xffff, 0x10000};
    // Every count from 0 to 300 at offsets 0-7 (16-byte loads at every alignment), values under each top.
    for (std::uint32_t top : tops)
        for (std::uint32_t off = 0; off < 8; ++off)
            for (std::uint32_t n = 0; n <= 300; ++n) {
                for (std::uint32_t k = 0; k < n; ++k) buf[off + k] = static_cast<std::uint16_t>(r() % top);
                same(buf.data() + off, n, off, "random indices under a top");
            }
    // The highest at each place, the others below it: every lane of every running maximum, and the tail.
    for (std::uint32_t n : {32u, 33u, 64u, 95u, 96u, 127u, 200u})
        for (std::uint32_t at = 0; at < n; ++at)
            for (std::uint16_t hi : {std::uint16_t(1), std::uint16_t(0x7fff), std::uint16_t(0x8000), std::uint16_t(0xffff)}) {
                for (std::uint32_t k = 0; k < n; ++k) buf[k] = static_cast<std::uint16_t>(r() % hi);
                buf[at] = hi;
                same(buf.data(), n, 0, "the highest at each place");
            }
    // Long buffers (a large mesh's indices), all one value, and values on both sides of the top bit.
    for (std::uint32_t n : {1000u, 4097u, 65536u, 70000u}) {
        for (std::uint32_t k = 0; k < n; ++k) buf[k] = static_cast<std::uint16_t>(r());
        same(buf.data(), n, 0, "a long buffer");
        for (std::uint32_t k = 0; k < n; ++k) buf[k] = static_cast<std::uint16_t>(r() % 0x8000);
        same(buf.data(), n, 0, "a long buffer under the top bit");
        for (std::uint16_t v : {std::uint16_t(0), std::uint16_t(0x7fff), std::uint16_t(0x8000), std::uint16_t(0xffff)}) {
            for (std::uint32_t k = 0; k < n; ++k) buf[k] = v;
            same(buf.data(), n, 0, "all one value");
        }
        for (std::uint32_t k = 0; k < n; ++k) buf[k] = static_cast<std::uint16_t>(k & 1 ? 0x7fff : 0x8000);
        same(buf.data(), n, 0, "0x7fff and 0x8000 in turn");
    }
    check(index_max::u16(buf.data(), 0) == 0, "no indices: 0", 0, 0);
}

}  // namespace

int main() {
    all_cases();
    int failed = g_failed;
    const long checks = g_checks;
    static const char* const kMistakes[5] = {"each maximum starting at 0x8000 (0 not flipped)", "the top bit not flipped",
                                             "the fourth running maximum never taken", "a step of the last eight left out",
                                             "the indices after the last whole step left out"};
    for (int m = 1; m <= 5; ++m) {
        g_failed = 0;
        g_index_max_mutant = m;
        all_cases();
        g_index_max_mutant = 0;
        if (g_failed == 0) {
            std::printf("FAIL: mistake %d (%s) not caught\n", m, kMistakes[m - 1]);
            ++failed;
        } else {
            std::printf("mistake %d (%s) caught: %d checks failed\n", m, kMistakes[m - 1], g_failed);
        }
    }
    if (failed)
        std::printf("index_max_test: %d failed\n", failed);
    else
        std::printf("index_max_test: ok (%ld checks)\n", checks);
    return failed ? 1 : 0;
}
