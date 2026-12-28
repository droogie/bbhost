// The last pass where it is a copy (host/screen_copy.h), without the game or a GPU: the pass worked out for all 256 steps of
// all three channels the way GPUs may differ in it - the place in the table rounded down, to the nearest or up to a 256th of
// an entry, or a 128th beside it; the result stored as the nearest step, or as any step it lies within 0.6 of - over tables
// that are nearly the plain one in many ways. Whatever the rule calls a copy has to come out as it went in on every one of
// them, and the plain table, and what is clearly it, has to be called one. Five planted mistakes must be caught.
#define SCREEN_COPY_MUTANT(n) (g_mutant == (n))
int g_mutant = 0;
#include "host/screen_copy.h"

#include <cstdio>
#include <limits>
#include <memory>
#include <random>

namespace {

using screen_copy::kChannels;
using screen_copy::kEntries;
struct Ramp {
    screen_copy::Table t;
};

void plain(Ramp& r) {
    for (int i = 0; i < kEntries; ++i) {
        for (int c = 0; c < kChannels; ++c) r.t[i][c] = static_cast<float>(i) / 1024.0f;
    }
}

// Whether every step of every channel comes out as itself whatever a GPU may make of the place and of the result.
bool unchanged_everywhere(const Ramp& r) {
    for (int c = 0; c < kChannels; ++c) {
        for (int k = 0; k < 256; ++k) {
            const double at = k / 255.0 * kEntries - 0.5;
            const double places[] = {at, std::floor(at * 256) / 256, std::round(at * 256) / 256, std::ceil(at * 256) / 256, at - 1.0 / 128, at + 1.0 / 128};
            for (const double p : places) {
                const double held = std::min(std::max(p, 0.0), kEntries - 1.0);
                const int i = held >= kEntries - 1 ? kEntries - 2 : static_cast<int>(held);
                const double a = r.t[i][c], b = r.t[i + 1][c], v = a * (1 - (held - i)) + b * (held - i);
                if (!(std::fabs(v) < 60000)) return false;
                // Toward zero, eleven bits of it.
                int e = 0;
                const double m = std::frexp(static_cast<double>(static_cast<float>(v)), &e);
                const double half = std::ldexp(std::trunc(m * 2048), e - 11);
                const double stored = std::min(std::max(half, 0.0), 1.0) * 255;
                // Any step within 0.6 of it may be stored: it has to be k alone.
                if (std::fabs(stored - k) > 0.6) return false;
                if ((k > 0 && std::fabs(stored - (k - 1)) <= 0.6) || (k < 255 && std::fabs(stored - (k + 1)) <= 0.6)) return false;
            }
        }
    }
    return true;
}

struct Result {
    long tables = 0, copies = 0, wrong = 0, missed = 0;
};

// A table near the plain one, `kind` in one of its ways.
void make(Ramp& r, int kind, std::mt19937& rng) {
    std::uniform_real_distribution<double> one(-1, 1);
    std::uniform_int_distribution<int> entry(0, kEntries - 1), channel(0, kChannels - 1), step(0, 255);
    plain(r);
    const int c = channel(rng);
    switch (kind) {
        case 0: {  // noise of up to a step
            const double most = std::fabs(one(rng)) / 255;
            for (auto& e : r.t) {
                for (float& v : e) v += static_cast<float>(one(rng) * most);
            }
            break;
        }
        case 1: {  // another brightness: a power near 1, of one channel or all
            const double g = 1 + one(rng) * 0.02;
            const bool all = one(rng) > 0;
            for (int i = 0; i < kEntries; ++i) {
                for (int k = 0; k < kChannels; ++k) {
                    if (all || k == c) r.t[i][k] = static_cast<float>(std::pow(i / 1024.0, g));
                }
            }
            break;
        }
        case 2: {  // one entry elsewhere, one that a step reads
            const double at = step(rng) / 255.0 * kEntries - 0.5;
            const int i = std::min(std::max(static_cast<int>(at) + (one(rng) > 0), 0), kEntries - 1);
            const double weight = std::max(1 - std::fabs(at - i), 1e-3);
            r.t[i][c] += static_cast<float>(one(rng) * 0.55 / 255 / weight);  // what the step reads moves by up to 0.55
            break;
        }
        case 3: {  // lifted or lowered, stretched
            const double up = one(rng) * 0.5 / 255, by = 1 + one(rng) * 0.002;
            for (auto& e : r.t) e[c] = static_cast<float>(e[c] * by + up);
            break;
        }
        case 4: {  // one entry no number, or none that a picture has
            const float odd[] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), -1.0f, 2.0f};
            const double at = step(rng) / 255.0 * kEntries - 0.5;
            r.t[std::min(std::max(static_cast<int>(at), 0), kEntries - 1)][c] = odd[entry(rng) % 5];
            break;
        }
        default:  // another table altogether
            for (int i = 0; i < kEntries; ++i) r.t[i][c] = static_cast<float>((one(rng) + 1) / 2);
    }
}

Result run(int n, unsigned seed) {
    std::mt19937 rng(seed);
    Result out;
    const auto r = std::make_unique<Ramp>();
    for (int k = 0; k < n; ++k) {
        make(*r, k % 6, rng);
        const bool copies = screen_copy::judge(r->t).copies;
        ++out.tables;
        out.copies += copies;
        if (copies && !unchanged_everywhere(*r)) ++out.wrong;
    }
    // What is clearly the plain table: itself; a little noise; its ends past what a picture holds; i / 1024 worked out in other ways.
    for (int k = 0; k < 40; ++k) {
        plain(*r);
        if (k % 4 == 1) {
            std::uniform_real_distribution<float> little(-0.1f / 255, 0.1f / 255);
            for (auto& e : r->t) {
                for (float& v : e) v += little(rng);
            }
        } else if (k % 4 == 2) {
            for (int c = 0; c < kChannels; ++c) r->t[kEntries - 1][c] = 1.5f, r->t[0][c] = -0.5f;
        } else if (k % 4 == 3) {
            for (int i = 0; i < kEntries; ++i) {
                for (int c = 0; c < kChannels; ++c) r->t[i][c] = static_cast<float>(std::pow(i * (1.0 / 1024), 1.0));
            }
        }
        if (!screen_copy::judge(r->t).copies) ++out.missed;
        if (!unchanged_everywhere(*r)) ++out.wrong;  // (the test's own idea of it)
    }
    return out;
}

bool modes() {
    using namespace screen_copy;
    return mode_for(nullptr) == kLeave && mode_for("") == kLeave && mode_for("1") == kLeave && mode_for("0") == kDraw && mode_for("compare") == kCompare &&
           mode_for("2") == kCompare;
}

// Judged again once a byte has changed, and only then; and what it says of the first value that changes.
bool memory() {
    const auto r = std::make_unique<Ramp>();
    const auto j = std::make_unique<screen_copy::Judged>();
    plain(*r);
    bool changed = false;
    if (!j->of(r->t, changed).copies || !changed) return false;
    if (!j->of(r->t, changed).copies || changed) return false;
    for (int i = 0; i < kEntries; ++i) r->t[i][1] = static_cast<float>(std::sqrt(i / 1024.0));
    const screen_copy::Verdict& v = j->of(r->t, changed);
    if (v.copies || !changed || v.channel != 1 || v.step != 1 || v.becomes < 14.5f || v.becomes > 15.5f) return false;
    plain(*r);
    return j->of(r->t, changed).copies && changed;
}

}  // namespace

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 6000;
    int failed = 0;
    if (!modes()) ++failed, std::printf("FAIL: the switch\n");
    if (!memory()) ++failed, std::printf("FAIL: the table remembered\n");
    const Result r = run(n, 1);
    if (r.wrong || r.missed || r.copies < n / 20 || r.copies > n - n / 10) {
        ++failed;
        std::printf("FAIL: %ld tables, %ld called a copy, %ld of them wrongly, %ld plain ones not\n", r.tables, r.copies, r.wrong, r.missed);
    }
    for (g_mutant = 1; g_mutant <= 5; ++g_mutant) {
        const Result m = run(n, 1);
        if (argc > 2) std::printf("planted mistake %d: %ld called a copy wrongly, %ld plain ones not\n", g_mutant, m.wrong, m.missed);
        if (!m.wrong && !m.missed) ++failed, std::printf("FAIL: planted mistake %d not caught\n", g_mutant);
    }
    g_mutant = 0;
    if (failed) return std::printf("screen_copy_test: %d failed\n", failed), 1;
    std::printf("screen_copy_test: ok - %ld tables, %ld of them copies, 5 planted mistakes caught\n", r.tables, r.copies);
}
