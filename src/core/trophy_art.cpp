#include "core/trophy_art.h"

#include "log.h"

#include <zlib.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>

namespace trophy_art {

namespace {

constexpr std::size_t kHeader = 0x60, kEntry = 0x40;
constexpr int kColumns = 8, kGap = 2, kPitch = kCell + 2 * kGap;
constexpr std::uint32_t kMaxSide = 2048;  // a picture larger than this is no trophy's

std::uint32_t be32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) << 24 | static_cast<std::uint32_t>(p[1]) << 16 | static_cast<std::uint32_t>(p[2]) << 8 | p[3];
}
std::uint64_t be64(const std::uint8_t* p) { return static_cast<std::uint64_t>(be32(p)) << 32 | be32(p + 4); }

int paeth(int a, int b, int c) {
    const int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return a;
    return pb <= pc ? b : c;
}

// TROPnnn.PNG's nnn, or -1.
int trophy_id(const std::string& name) {
    if (name.size() != 11 || name.compare(0, 4, "TROP") != 0 || name.compare(7, 4, ".PNG") != 0) return -1;
    int id = 0;
    for (int i = 4; i < 7; ++i) {
        if (name[i] < '0' || name[i] > '9') return -1;
        id = id * 10 + (name[i] - '0');
    }
    return id;
}

}  // namespace

bool parse_trp(const std::vector<std::uint8_t>& file, std::vector<Entry>& out) {
    out.clear();
    static const std::uint8_t kMagic[4] = {0xdc, 0xa2, 0x4d, 0x00};
    if (file.size() < kHeader || std::memcmp(file.data(), kMagic, 4) != 0) return false;
    const std::size_t count = be32(&file[0x10]);
    if (be32(&file[0x14]) != kEntry || count > (file.size() - kHeader) / kEntry) return false;
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint8_t* e = &file[kHeader + i * kEntry];
        const std::uint64_t offset = be64(e + 0x20), size = be64(e + 0x28);
        if (offset > file.size() || size > file.size() - offset) return false;
        const char* name = reinterpret_cast<const char*>(e);
        out.push_back({std::string(name, std::find(name, name + 0x20, '\0')), static_cast<std::size_t>(offset), static_cast<std::size_t>(size)});
    }
    return true;
}

bool decode_png(const std::uint8_t* data, std::size_t size, Image& out) {
    static const std::uint8_t kSignature[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    if (size < 8 || std::memcmp(data, kSignature, 8) != 0) return false;
    std::uint32_t w = 0, h = 0;
    std::size_t channels = 0;
    std::vector<std::uint8_t> packed;
    for (std::size_t at = 8; size - at >= 12;) {
        const std::size_t n = be32(data + at);
        const std::uint8_t *type = data + at + 4, *body = data + at + 8;
        if (n > size - at - 12) return false;
        if (std::memcmp(type, "IHDR", 4) == 0) {
            if (n != 13) return false;
            w = be32(body);
            h = be32(body + 4);
            channels = body[9] == 0 ? 1 : body[9] == 2 ? 3 : body[9] == 4 ? 2 : body[9] == 6 ? 4 : 0;
            if (!w || !h || w > kMaxSide || h > kMaxSide || body[8] != 8 || !channels || body[10] || body[11] || body[12]) return false;
        } else if (std::memcmp(type, "IDAT", 4) == 0) {
            packed.insert(packed.end(), body, body + n);
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            break;
        }
        at += n + 12;
    }
    if (!channels) return false;
    // The rows, each its filter's byte and then the filtered pixels.
    const std::size_t stride = w * channels;
    std::vector<std::uint8_t> rows((stride + 1) * h);
    uLongf have = static_cast<uLongf>(rows.size());
    if (uncompress(rows.data(), &have, packed.data(), static_cast<uLong>(packed.size())) != Z_OK || have != rows.size()) return false;
    out.width = static_cast<int>(w);
    out.height = static_cast<int>(h);
    out.rgba.resize(static_cast<std::size_t>(w) * h * 4);
    const std::vector<std::uint8_t> none(stride, 0);
    const std::uint8_t* up = none.data();
    for (std::uint32_t y = 0; y < h; ++y) {
        std::uint8_t* row = &rows[y * (stride + 1)];
        const int filter = *row++;
        if (filter > 4) return false;
        for (std::size_t i = 0; i < stride; ++i) {
            const int a = i >= channels ? row[i - channels] : 0, b = up[i], c = i >= channels ? up[i - channels] : 0;
            const int guess = filter == 1 ? a : filter == 2 ? b : filter == 3 ? (a + b) / 2 : filter == 4 ? paeth(a, b, c) : 0;
            row[i] = static_cast<std::uint8_t>(row[i] + guess);
        }
        std::uint8_t* px = &out.rgba[static_cast<std::size_t>(y) * w * 4];
        for (std::uint32_t x = 0; x < w; ++x, px += 4) {
            const std::uint8_t* s = row + x * channels;
            const bool grey = channels < 3;
            px[0] = s[0];
            px[1] = grey ? s[0] : s[1];
            px[2] = grey ? s[0] : s[2];
            px[3] = channels == 2 ? s[1] : channels == 4 ? s[3] : 255;
        }
        up = row;
    }
    return true;
}

Image resize(const Image& in, int w, int h) {
    Image out;
    if (in.width <= 0 || in.height <= 0 || w <= 0 || h <= 0) return out;
    out.width = w;
    out.height = h;
    out.rgba.resize(static_cast<std::size_t>(w) * h * 4);
    for (int y = 0; y < h; ++y) {
        const int y0 = y * in.height / h, y1 = std::max(y0 + 1, (y + 1) * in.height / h);
        for (int x = 0; x < w; ++x) {
            const int x0 = x * in.width / w, x1 = std::max(x0 + 1, (x + 1) * in.width / w);
            std::uint64_t sum[4] = {};  // the colours weighted by their alpha
            for (int j = y0; j < y1; ++j) {
                for (int i = x0; i < x1; ++i) {
                    const std::uint8_t* p = &in.rgba[(static_cast<std::size_t>(j) * in.width + i) * 4];
                    for (int c = 0; c < 3; ++c) sum[c] += static_cast<std::uint64_t>(p[c]) * p[3];
                    sum[3] += p[3];
                }
            }
            const std::uint64_t n = static_cast<std::uint64_t>(y1 - y0) * (x1 - x0);
            std::uint8_t* o = &out.rgba[(static_cast<std::size_t>(y) * w + x) * 4];
            for (int c = 0; c < 3; ++c) o[c] = static_cast<std::uint8_t>(sum[3] ? (sum[c] + sum[3] / 2) / sum[3] : 0);
            o[3] = static_cast<std::uint8_t>((sum[3] + n / 2) / n);
        }
    }
    return out;
}

bool build(const std::vector<std::uint8_t>& trp, Atlas& out) {
    out = Atlas{};
    std::vector<Entry> entries;
    if (!parse_trp(trp, entries)) return false;
    out.width = kColumns * kPitch;
    out.height = (kTrophies + kColumns - 1) / kColumns * kPitch;
    out.rgba.assign(static_cast<std::size_t>(out.width) * out.height * 4, 0);
    bool any = false;
    for (const Entry& e : entries) {
        const int id = trophy_id(e.name);
        Image full;
        if (id < 0 || id >= kTrophies || !decode_png(trp.data() + e.offset, e.size, full)) continue;
        const Image small = resize(full, kCell, kCell);
        const int left = id % kColumns * kPitch + kGap, top = id / kColumns * kPitch + kGap;
        for (int y = -kGap; y < kCell + kGap; ++y) {
            for (int x = -kGap; x < kCell + kGap; ++x) {
                const std::size_t from = static_cast<std::size_t>(std::clamp(y, 0, kCell - 1)) * kCell + std::clamp(x, 0, kCell - 1);
                std::memcpy(&out.rgba[(static_cast<std::size_t>(top + y) * out.width + left + x) * 4], &small.rgba[from * 4], 4);
            }
        }
        const float w = static_cast<float>(out.width), h = static_cast<float>(out.height);
        out.cell[id] = {true, left / w, top / h, (left + kCell) / w, (top + kCell) / h};
        any = true;
    }
    return any;
}

namespace {

struct State {
    std::mutex mu;
    std::vector<std::string> paths;
    unsigned generation = 0;  // the source's: a read that ends after another change is dropped
    std::shared_ptr<const Atlas> atlas;
};
// Never freed: a read's thread may still be running as the process ends.
State& state() {
    static State* s = new State;
    return *s;
}

std::shared_ptr<const Atlas> load(const std::vector<std::string>& paths) {
    for (const std::string& path : paths) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) continue;
        std::vector<std::uint8_t> file(static_cast<std::size_t>(std::max<std::streamoff>(0, f.tellg())));
        f.seekg(0);
        f.read(reinterpret_cast<char*>(file.data()), static_cast<std::streamsize>(file.size()));
        auto atlas = std::make_shared<Atlas>();
        if (!f || !build(file, *atlas)) {
            host_log("trophies: no pictures this reads in %s; the grades' gems stand in", path.c_str());
            return nullptr;
        }
        const auto n = std::count_if(std::begin(atlas->cell), std::end(atlas->cell), [](const Atlas::Cell& c) { return c.present; });
        host_log("trophies: %d of %d pictures from %s", static_cast<int>(n), kTrophies, path.c_str());
        return atlas;
    }
    host_log("trophies: no sce_sys/trophy/trophy00.trp in the dump; the grades' gems stand in for the pictures");
    return nullptr;
}

}  // namespace

void set_source(const std::vector<std::string>& paths) {
    static const bool off = [] {
        const char* e = std::getenv("BBHOST_TROPHY_ART");
        return e && e[0] == '0';
    }();
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (off || paths == s.paths) return;
    s.paths = paths;
    s.atlas = nullptr;
    const unsigned generation = ++s.generation;
    std::thread([paths, generation] {
        std::shared_ptr<const Atlas> a = load(paths);
        State& st = state();
        std::lock_guard<std::mutex> done(st.mu);
        if (st.generation == generation) st.atlas = std::move(a);
    }).detach();
}

std::shared_ptr<const Atlas> atlas() {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.atlas;
}

}  // namespace trophy_art
