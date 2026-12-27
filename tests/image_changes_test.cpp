// A plugin's changes of the image taken back (engine/image_changes.h), on a small image of random code and data: patches,
// writes, hooks' jumps and replaced texts (engine/image_text.h), many over each other, across pages and in both kinds of
// segment. After the undo every byte outside the text's own room is what it was, the code cannot be written, and the
// places of the code were reported to core/legacy_cpu.h. One change that is not noted is found.
#include "engine/image_changes.h"

#include "core/elf.h"
#include "core/legacy_cpu.h"
#include "core/memory.h"
#include "engine/image_text.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static std::vector<std::pair<std::uint64_t, std::size_t>> g_back;
void legacy_cpu_back(std::uint64_t va, std::size_t n) { g_back.push_back({va, n}); }

namespace {

int g_failed = 0;
#define CHECK(c)                                                        \
    do {                                                                \
        if (!(c)) {                                                     \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);    \
            ++g_failed;                                                 \
        }                                                               \
    } while (0)

constexpr std::size_t kCode = 0x8000, kData = 0x4000, kTail = 0x4000, kSize = kCode + kData + kTail;
constexpr std::uint64_t kSlide = 0x7a0000000ull;

struct World {
    ElfImage image;
    std::vector<std::uint64_t> strings;  // ELF addresses, in the read-only part of the code's segment

    explicit World(std::mt19937_64& r) {
        if (!guest_alloc(&image.mem, kSlide, kSize)) std::printf("no memory\n"), std::exit(1);
        auto* p = static_cast<std::uint8_t*>(image.mem.base);
        for (std::size_t i = 0; i < kCode + kData; ++i) p[i] = static_cast<std::uint8_t>(r());
        image.segments = {{0, kCode, kCode, 1 | 4}, {kCode, kData, kData, 2 | 4}};
        image.tail_va = kCode + kData;
        image.tail_size = kTail;
        // Strings at the code segment's end, each named by a few leas and by a relocated pointer.
        for (int k = 0; k < 12; ++k) {
            const std::uint64_t at = kCode - 0x400 + 0x40u * static_cast<unsigned>(k);
            const char16_t text[] = u"text";
            std::memcpy(p + at, text, sizeof text);
            strings.push_back(at);
            for (int l = 0; l < 3; ++l) {
                const std::uint64_t lea = 0x100 + 0x200u * static_cast<unsigned>(3 * k + l) + r() % 0x1f0;
                const std::int32_t disp = static_cast<std::int32_t>(static_cast<std::int64_t>(at) - static_cast<std::int64_t>(lea + 7));
                p[lea] = 0x48, p[lea + 1] = 0x8d, p[lea + 2] = 0x05;
                std::memcpy(p + lea + 3, &disp, 4);
            }
            const std::uint32_t slot = static_cast<std::uint32_t>(kCode + 0x80u * static_cast<unsigned>(k) + 8 * (r() % 16));
            const std::uint64_t to = kSlide + at;
            std::memcpy(p + slot, &to, 8);
            image.relative.push_back({slot, static_cast<std::uint32_t>(at)});
        }
        guest_mark_executable(&image.mem, kSlide, kCode);
        guest_protect_rx(&image.mem, kSlide, kCode);
    }
    ~World() { guest_free(&image.mem); }

    std::vector<std::uint8_t> bytes() const {
        const auto* p = static_cast<const std::uint8_t*>(image.mem.base);
        return {p, p + kCode + kData};
    }
};

// As host/plugins.cpp's patch and hook do in the code, and its write in the data.
void change(World& w, ImageChanges* c, std::uint64_t at, std::size_t n, std::mt19937_64& r) {
    GuestMemory& mem = w.image.mem;
    const std::uint64_t lo = at & ~0xfffull, hi = (at + n + 0xfff) & ~0xfffull;
    const bool code = at - kSlide < kCode;
    CHECK(code ? guest_protect_rwx(&mem, lo, hi - lo) : guest_protect_rw(&mem, lo, hi - lo));
    if (c) c->note(w.image, at, n);
    auto* p = static_cast<std::uint8_t*>(guest_ptr(mem, at));
    for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<std::uint8_t>(r());
    if (code) guest_protect_rx(&mem, lo, hi - lo);
}

bool code_writable(const World& w) {
#if defined(__linux__)
    std::ifstream maps("/proc/self/maps");
    const auto base = reinterpret_cast<std::uintptr_t>(w.image.mem.base);
    for (std::string line; std::getline(maps, line);) {
        unsigned long long lo = 0, hi = 0;
        char rights[8] = {};
        if (std::sscanf(line.c_str(), "%llx-%llx %7s", &lo, &hi, rights) == 3 && lo < base + kCode && hi > base && rights[1] == 'w') return true;
    }
#endif
    return false;
}

}  // namespace

int main() {
    std::mt19937_64 r(20261224);
    std::size_t places = 0, texts = 0;
    for (int round = 0; round < 300; ++round) {
        World w(r);
        const std::vector<std::uint8_t> was = w.bytes();
        ImageChanges changes;
        std::size_t noted = 0;
        g_back.clear();
        std::size_t in_code = 0;
        const auto some = [&](int most) {
            for (int k = static_cast<int>(r() % static_cast<unsigned>(most)); k > 0; --k) {
                const std::size_t n = 1 + r() % 40;
                const bool code = r() % 2;
                const std::uint64_t at = kSlide + (code ? r() % (kCode - n) : kCode + r() % (kData - n));
                change(w, &changes, at, n, r);
                ++noted;
                in_code += code;
            }
        };
        some(30);
        std::vector<ImageText> items;
        for (const std::uint64_t at : w.strings)
            if (r() % 2) items.push_back({at, u"another text"});
        const ImageTextResult t = image_replace_text(&w.image, items.data(), items.size(), &changes);
        noted += t.leas + t.pointers;
        in_code += t.leas;
        texts += t.leas + t.pointers;
        some(30);
        // One in ten is not noted: found.
        const bool missed = round % 10 == 9;
        const std::uint64_t at = kSlide + 0x20;
        if (missed) change(w, nullptr, at, 8, r);
        CHECK(noted == 0 || w.bytes() != was);
        CHECK(changes.undo(&w.image) == noted);
        CHECK((w.bytes() == was) == !missed);
        CHECK(g_back.size() == in_code);
        CHECK(!code_writable(w));
        CHECK(changes.undo(&w.image) == 0);  // and nothing is left in it
        places += noted;
    }
    std::printf("image_changes_test: %zu places changed and put back in 300 images, %zu of them a text's: %d failures\n", places, texts, g_failed);
    return g_failed || texts < 1000 ? 1 : 0;
}
