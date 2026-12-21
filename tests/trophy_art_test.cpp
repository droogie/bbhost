// core/trophy_art.h: a trophy pack made here (no game file) read into the
// atlas - the entries, a PNG in each filter and channel count, the half-size
// picture and its place - and packs and pictures that are cut short or lie
// about their sizes refused. With BBHOST_APP0, the dump's own pack: all 40.
#include "core/trophy_art.h"

#include <zlib.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

void host_log(const char* fmt, ...) { (void)fmt; }

namespace {
using Bytes = std::vector<std::uint8_t>;
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
void put(Bytes& b, std::uint64_t v, int bytes) {
    for (int i = bytes - 1; i >= 0; --i) b.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}
void chunk(Bytes& png, const char* type, const Bytes& body) {
    put(png, body.size(), 4);
    Bytes b(type, type + 4);
    b.insert(b.end(), body.begin(), body.end());
    png.insert(png.end(), b.begin(), b.end());
    put(png, crc32(0, b.data(), static_cast<uInt>(b.size())), 4);
}
int paeth(int a, int b, int c) {
    const int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}
// Row y filtered with y % 5, so every filter is met.
Bytes make_png(int w, int h, int channels, const Bytes& px) {
    Bytes png{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'}, head, rows;
    put(head, w, 4);
    put(head, h, 4);
    head.insert(head.end(), {8, static_cast<std::uint8_t>(channels == 1 ? 0 : channels == 2 ? 4 : channels == 3 ? 2 : 6), 0, 0, 0});
    chunk(png, "IHDR", head);
    const int n = w * channels;
    for (int y = 0; y < h; ++y) {
        const int f = y % 5;
        rows.push_back(static_cast<std::uint8_t>(f));
        for (int i = 0; i < n; ++i) {
            const int a = i >= channels ? px[y * n + i - channels] : 0, b = y ? px[(y - 1) * n + i] : 0;
            const int c = y && i >= channels ? px[(y - 1) * n + i - channels] : 0;
            const int guess = f == 1 ? a : f == 2 ? b : f == 3 ? (a + b) / 2 : f == 4 ? paeth(a, b, c) : 0;
            rows.push_back(static_cast<std::uint8_t>(px[y * n + i] - guess));
        }
    }
    uLongf len = compressBound(static_cast<uLong>(rows.size()));
    Bytes packed(len);
    compress(packed.data(), &len, rows.data(), static_cast<uLong>(rows.size()));
    // In two chunks, as an encoder may cut it.
    chunk(png, "IDAT", Bytes(packed.begin(), packed.begin() + len / 2));
    chunk(png, "IDAT", Bytes(packed.begin() + len / 2, packed.begin() + len));
    chunk(png, "IEND", {});
    return png;
}
Bytes make_trp(const std::vector<std::pair<std::string, Bytes>>& files) {
    Bytes head{0xdc, 0xa2, 0x4d, 0x00}, data;
    const std::size_t start = 0x60 + files.size() * 0x40;
    std::size_t total = start;
    for (const auto& f : files) total += f.second.size();
    put(head, 3, 4);
    put(head, total, 8);
    put(head, files.size(), 4);
    put(head, 0x40, 4);
    head.resize(0x60);
    for (const auto& [name, body] : files) {
        Bytes e(name.begin(), name.end());
        e.resize(0x20);
        put(e, start + data.size(), 8);
        put(e, body.size(), 8);
        e.resize(0x40);
        head.insert(head.end(), e.begin(), e.end());
        data.insert(data.end(), body.begin(), body.end());
    }
    head.insert(head.end(), data.begin(), data.end());
    return head;
}
}  // namespace

int main() {
    using namespace trophy_art;
    for (int channels = 1; channels <= 4; ++channels) {
        const int w = 13, h = 11;
        Bytes px(static_cast<std::size_t>(w * h * channels));
        for (std::size_t i = 0; i < px.size(); ++i) px[i] = static_cast<std::uint8_t>(i * 37 + i / 7 * 11);
        const Bytes png = make_png(w, h, channels, px);
        Image im;
        bool same = decode_png(png.data(), png.size(), im) && im.width == w && im.height == h;
        for (int i = 0; same && i < w * h; ++i) {
            const std::uint8_t *s = &px[i * channels], *d = &im.rgba[i * 4];
            const bool grey = channels < 3;
            same = d[0] == s[0] && d[1] == s[grey ? 0 : 1] && d[2] == s[grey ? 0 : 2] &&
                   d[3] == (channels == 2 ? s[1] : channels == 4 ? s[3] : 255);
        }
        expect(same, "a PNG read back, every filter");
        bool refused = true;
        for (std::size_t n = 0; n + 12 < png.size(); ++n) {
            Bytes cut(png.begin(), png.begin() + static_cast<std::ptrdiff_t>(n));
            refused = refused && !decode_png(cut.data(), cut.size(), im);
        }
        expect(refused, "a PNG cut short refused");
        // Any one byte changed: read or refused, never outside the data.
        for (std::size_t n = 0; n < png.size(); ++n) {
            Bytes bad = png;
            bad[n] ^= 0xff;
            decode_png(bad.data(), bad.size(), im);
        }
    }
    // Two opaque pixels and two clear ones: their colour alone, half the alpha.
    const Image quarter = resize(Image{2, 2, {200, 0, 0, 255, 200, 0, 0, 255, 0, 255, 0, 0, 0, 255, 0, 0}}, 1, 1);
    expect(quarter.rgba == Bytes({200, 0, 0, 128}), "the average weighted by alpha");

    const auto flat = [](int side, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
        Bytes px;
        for (int i = 0; i < side * side; ++i) px.insert(px.end(), {r, g, b});
        return make_png(side, side, 3, px);
    };
    const Bytes trp = make_trp({{"TROP.ESFM", {1, 2, 3}},
                                {"ICON0.PNG", flat(8, 9, 9, 9)},
                                {"TROP000.PNG", flat(240, 10, 20, 30)},
                                {"TROP039.PNG", flat(240, 40, 50, 60)},
                                {"TROP040.PNG", flat(240, 70, 80, 90)},
                                {"TROP012.PNG", {1, 2, 3}}});
    std::vector<Entry> entries;
    expect(parse_trp(trp, entries) && entries.size() == 6 && entries[2].name == "TROP000.PNG", "the entries");
    Atlas a;
    expect(build(trp, a), "the atlas");
    expect(a.find(0) && a.find(39) && !a.find(1) && !a.find(12) && !a.find(40) && !a.find(-1), "the pictures it has");
    const auto at = [&](float u, float v) {
        const int x = static_cast<int>(u * static_cast<float>(a.width)), y = static_cast<int>(v * static_cast<float>(a.height));
        return &a.rgba[static_cast<std::size_t>(y * a.width + x) * 4];
    };
    if (const Atlas::Cell* c = a.find(39)) {
        const std::uint8_t want[4] = {40, 50, 60, 255};
        expect(!std::memcmp(at((c->u0 + c->u1) / 2, (c->v0 + c->v1) / 2), want, 4), "39's picture in its place");
        expect(!std::memcmp(at(c->u0, c->v0) - 4, want, 4), "its edge repeated around it");
    }
    Bytes bad = trp;
    bad[0] = 0;
    expect(!parse_trp(bad, entries), "another magic refused");
    bad = trp;
    std::memset(&bad[0x60 + 0x20], 0xff, 8);
    expect(!parse_trp(bad, entries), "an entry outside the file refused");
    bad = trp;
    std::memset(&bad[0x10], 0xff, 4);
    expect(!parse_trp(bad, entries), "more entries than the file holds refused");
    expect(!parse_trp(Bytes(trp.begin(), trp.begin() + 0x50), entries) && !parse_trp({}, entries), "a file cut short refused");
    expect(!build(make_trp({{"TROP.ESFM", {1}}}), a), "a pack without pictures: none");

    if (const char* app0 = std::getenv("BBHOST_APP0"); app0 && *app0) {
        const std::string pack = std::string(app0) + "/sce_sys/trophy/trophy00.trp";
        if (std::filesystem::exists(pack)) {
            set_source({"no-such-folder/trophy00.trp", pack});
            std::shared_ptr<const Atlas> got;
            for (int i = 0; i < 1000 && !(got = atlas()); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            int n = 0;
            for (int id = 0; got && id < kTrophies; ++id) n += got->find(id) != nullptr;
            expect(n == kTrophies, "the dump's pack: every trophy's picture");
            std::printf("the dump's pack: %d pictures\n", n);
        }
    }
    if (failures) return 1;
    std::printf("trophy_art_test ok\n");
    return 0;
}
