// A recorder block's words (host/stream_words.h) keep every record appended,
// in order, across each growth, as a block is filled, handed over at 4,096
// words and opened again, thousands of times with ops of every size; and a
// block is allocated once, a whole block's words at its first op, unless an op
// longer than a block's room comes. Then four deliberate mistakes, each of
// which must be caught.
#define STREAM_WORDS_MUTANTS
#include "host/stream_words.h"

#include <cstdio>
#include <random>
#include <vector>

int g_stream_words_mutant = 0;

namespace {

int g_failed = 0;
long g_checks = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        if (!g_stream_words_mutant && g_failed <= 8) std::printf("FAIL: %s\n", what);
    }
}

constexpr std::size_t kBlockWords = 4096, kWhole = kBlockWords + 1024, kSlack = 256;  // (recorder.cpp's)

void all_cases() {
    std::mt19937_64 r(11);
    for (int b = 0; b < 64; ++b) {  // 64 blocks, each opened again many times
        stream_words::Words w;
        std::vector<std::uint64_t> model;
        bool big_op = false;  // an op past a whole block's room came (it may grow more)
        for (int open = 0; open < 200; ++open) {
            model.clear();
            std::size_t used = 0;
            // A block's ops until it passes kBlockWords (handed over), or fewer (a submission).
            const std::size_t stop = r() % 4 ? kBlockWords : 1 + r() % kBlockWords;
            std::uint64_t serial = (static_cast<std::uint64_t>(b) << 40) | (static_cast<std::uint64_t>(open) << 20);
            while (used < stop) {
                const int kind = static_cast<int>(r() % 100);
                // (Half the blocks also take ops longer than a block's room: an update's 64 KiB, a run of many draws.)
                const std::size_t words = kind < 85 ? 2 + r() % 16 : kind < 99 || b % 2 ? 16 + r() % 600 : 600 + r() % 9000;
                if (used + words > kWhole) big_op = true;
                w.reserve(used, used + words, kWhole, kSlack);
                for (std::size_t k = 0; k < words; ++k) {
                    w[used + k] = ++serial;
                    model.push_back(serial);
                }
                used += words;
                check(w.size() >= used, "room for every word appended");
            }
            bool same = true;
            for (std::size_t k = 0; k < used; ++k) same = same && w[k] == model[k];
            check(same, "every record's words as appended, in order, across the growths");
        }
        check(big_op || w.growths == 1, "one allocation, at the first op, without an op past a whole block's room");
        check(b % 2 == 0 || !big_op, "(the blocks without long ops never pass a whole block's room)");
    }
    // A block that only ever holds a draw's state or two: a whole block's words at its first op, no growth after.
    stream_words::Words small;
    for (int open = 0; open < 1000; ++open) {
        small.reserve(0, 40, kWhole, kSlack);
        small.reserve(40, 80, kWhole, kSlack);
    }
    check(small.growths == 1 && small.size() == kWhole, "a small block: one allocation, a whole block's words");
}

}  // namespace

int main() {
    all_cases();
    int failed = g_failed;
    const long checks = g_checks;
    static const char* const kMistakes[4] = {"the first allocation by the op's need alone", "the words not kept across a growth",
                                             "the last word not kept", "the size not raised to the allocation"};
    for (int m = 1; m <= 4; ++m) {
        g_failed = 0;
        g_stream_words_mutant = m;
        all_cases();
        g_stream_words_mutant = 0;
        if (g_failed == 0) {
            std::printf("FAIL: mistake %d (%s) not caught\n", m, kMistakes[m - 1]);
            ++failed;
        } else {
            std::printf("mistake %d (%s) caught: %d checks failed\n", m, kMistakes[m - 1], g_failed);
        }
    }
    if (failed)
        std::printf("stream_words_test: %d failed\n", failed);
    else
        std::printf("stream_words_test: ok (%ld checks)\n", checks);
    return failed ? 1 : 0;
}
