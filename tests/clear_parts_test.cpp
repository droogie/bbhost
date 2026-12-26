// host/clear_parts.h against a picture every part is painted on: what an owed
// clear's parts cover, and when they are all of the image.
#include "host/clear_parts.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

using gpu::clear_parts::Parts;
using gpu::clear_parts::Rect;

namespace {
int g_bad = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++g_bad;
    std::printf("FAIL: %s\n", what);
}

struct Picture {
    unsigned w, h;
    std::vector<char> at = std::vector<char>(static_cast<std::size_t>(w) * h);
    void paint(const Rect& r) {
        for (unsigned y = r[1]; y < static_cast<unsigned>(r[1]) + r[3]; ++y)
            for (unsigned x = r[0]; x < static_cast<unsigned>(r[0]) + r[2]; ++x) at[static_cast<std::size_t>(y) * w + x] = 1;
    }
    bool full() const { return std::all_of(at.begin(), at.end(), [](char c) { return c != 0; }); }
};
Picture of(const Parts& p, unsigned w, unsigned h) {
    Picture pic{w, h};
    for (int i = 0; i < p.n; ++i) pic.paint(p.rect[i]);
    return pic;
}

// The atlas' four quadrants, in every order: all of it with the last, not before.
void quadrants() {
    const Rect q[4] = {{0, 0, 2048, 2048}, {2048, 0, 2048, 2048}, {0, 2048, 2048, 2048}, {2048, 2048, 2048, 2048}};
    int order[4] = {0, 1, 2, 3};
    int orders = 0;
    do {
        Parts p;
        for (int k = 0; k < 4; ++k) {
            check(p.add(q[order[k]]), "a quadrant has room");
            check(p.n == k + 1, "every quadrant is a part of its own");
            check(p.all_of(4096, 4096) == (k == 3), "the quadrants are the atlas with the fourth, and not before");
        }
        check(!p.all_of(4096, 4097) && !p.all_of(4097, 4096) && !p.all_of(4096, 4095), "they are not all of an image of another size");
        ++orders;
    } while (std::next_permutation(order, order + 4));
    check(orders == 24, "every order");
}

void rules() {
    Parts p;
    check(!p.all_of(4, 4) && !p.all_of(0, 0), "no part is not all of an image");
    check(p.add({0, 0, 4, 4}) && p.all_of(4, 4), "one part may be all of it");
    check(p.add({1, 1, 2, 2}) && p.n == 1 && p.all_of(4, 4), "one inside another adds nothing");
    p = {};
    check(p.add({1, 1, 1, 1}) && p.add({3, 3, 1, 1}) && p.add({0, 0, 4, 2}) && p.n == 2, "the ones a new one covers go");
    check(p.add({0, 2, 4, 2}) && p.n == 2 && p.all_of(4, 4), "two halves");
    check(p.add({0, 0, 4, 4}) && p.n == 1 && p.all_of(4, 4), "one that covers them all is the only one");
    p = {};
    check(p.add({0, 0, 4, 3}) && p.add({0, 1, 4, 3}) && p.n == 2 && !p.all_of(4, 4), "two that meet stay parts");
    p = {};
    // Two that meet and have the image's number of texels together, a corner of it left out.
    check(p.add({0, 0, 4, 2}) && p.add({0, 1, 4, 2}) && !p.all_of(4, 4), "as many texels are not all of them");
    p = {};
    for (std::uint16_t k = 0; k < 4; ++k) check(p.add({k, 0, 1, 1}), "room for four");
    check(!p.add({4, 0, 1, 1}) && p.n == 4, "none for a fifth");
    check(p.add({2, 0, 1, 1}) && p.n == 4, "but for one that is there");
    check(p.add({0, 0, 2, 1}) && p.n == 3 && p.add({4, 0, 1, 1}) && p.n == 4, "and for one that covers some");
    // As large as an image gets: no sum of a place and a size is cut off.
    p = {};
    check(p.add({0, 0, 32768, 65535}) && p.add({32768, 0, 32767, 65535}) && p.all_of(65535, 65535), "the largest");
}

// Random parts of small images: the parts kept cover what every part added covers, and all of the image is said only
// where that is so - and where they lie apart, always.
void lots() {
    std::uint64_t seed = 20261225;
    const auto lot = [&](unsigned n) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<unsigned>(seed >> 33) % n;
    };
    int full = 0, said = 0, apart_full = 0, refused = 0;
    for (int round = 0; round < 60000; ++round) {
        const unsigned w = 1 + lot(6), h = 1 + lot(6);
        Picture want{w, h};
        Parts p;
        const unsigned adds = 1 + lot(8);
        for (unsigned k = 0; k < adds; ++k) {
            Rect r{};
            r[0] = static_cast<std::uint16_t>(lot(w));
            r[1] = static_cast<std::uint16_t>(lot(h));
            r[2] = static_cast<std::uint16_t>(1 + lot(w - r[0]));
            r[3] = static_cast<std::uint16_t>(1 + lot(h - r[1]));
            if (!p.add(r)) {
                ++refused;
                check(p.n == Parts::kMost && of(p, w, h).at == want.at, "a part without room changes nothing");
                break;
            }
            want.paint(r);
            check(p.n <= Parts::kMost, "no more parts than there is room for");
            check(of(p, w, h).at == want.at, "the parts cover what was added");
            bool meet = false;
            for (int i = 0; i < p.n; ++i)
                for (int j = 0; j < i; ++j) {
                    Picture a{w, h}, b{w, h};
                    a.paint(p.rect[i]);
                    b.paint(p.rect[j]);
                    for (std::size_t at = 0; at < a.at.size(); ++at) meet = meet || (a.at[at] && b.at[at]);
                }
            const bool all = p.all_of(w, h);
            check(!all || want.full(), "all of it is said of parts that are");
            check(all == (want.full() && !meet), "and of every such parts that do not meet");
            full += want.full();
            said += all;
            apart_full += all && p.n > 1;
        }
    }
    std::printf("clear_parts_test: %d times all of an image, said so %d times, %d of several parts; no room %d times\n", full, said, apart_full, refused);
    check(full > 1000 && apart_full > 500 && refused > 500, "the random parts reach every case");
}
}  // namespace

int main() {
    quadrants();
    rules();
    lots();
    std::printf("clear_parts_test: %s\n", g_bad ? "FAIL" : "ok");
    return g_bad != 0;
}
