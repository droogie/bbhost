// What a constant buffer's home holds, kept for the CPU (src/host/home_bytes.h): which changes are taken, what a reader gets of
// them, that it never gets two changes' bytes as one, and that the number it gets says whether the home has changed since.
#include "host/home_bytes.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

int g_failed = 0;
#define CHECK(c)                                                      \
    do {                                                              \
        if (!(c)) {                                                   \
            std::printf("line %d: %s\n", __LINE__, #c);               \
            ++g_failed;                                               \
        }                                                             \
    } while (0)

using home_bytes::Kept;

std::vector<std::uint32_t> pattern(std::uint32_t seed, std::uint32_t dwords) {
    std::vector<std::uint32_t> v(dwords);
    for (std::uint32_t i = 0; i < dwords; ++i) v[i] = seed * 0x01000193u ^ i * 0x9e3779b1u;
    return v;
}
// What a reader gets of all of `size` bytes: whether it is `want`.
bool gives(Kept& k, const std::vector<std::uint32_t>& want, std::uint32_t* number = nullptr) {
    std::vector<std::uint32_t> to(want.size() + 8, 0xdeadbeefu);
    std::uint32_t n = 0;
    const std::uint32_t got = home_bytes::read(k, 0, static_cast<std::uint32_t>(to.size()), to.data(), &n);
    if (number) *number = n;
    return got == want.size() && !std::memcmp(to.data(), want.data(), want.size() * 4) && to[want.size()] == 0xdeadbeefu;
}
bool unknown(Kept& k) {
    std::uint32_t to[4], n;
    return home_bytes::read(k, 0, 4, to, &n) == 0;
}

void one_home() {
    Kept k;
    CHECK(unknown(k));
    const auto a = pattern(1, 40), b = pattern(2, 40);
    home_bytes::change(k, 160, 0, a.data(), 160, 10);
    std::uint32_t na = 0, nb = 0;
    CHECK(gives(k, a, &na));
    CHECK(home_bytes::holds(k, na));
    // From inside, and up to its end.
    std::uint32_t to[8] = {}, n = 0;
    CHECK(home_bytes::read(k, 37, 8, to, &n) == 3 && to[0] == a[37] && to[2] == a[39] && to[3] == 0);
    CHECK(home_bytes::read(k, 40, 8, to, &n) == 0);
    CHECK(home_bytes::read(k, 4000, 8, to, &n) == 0);
    // Another change: the number says so.
    home_bytes::change(k, 160, 0, b.data(), 160, 10);
    CHECK(!home_bytes::holds(k, na));
    CHECK(gives(k, b, &nb) && nb != na && home_bytes::holds(k, nb));
    // A part of it.
    home_bytes::change(k, 160, 16, a.data(), 8, 11);
    CHECK(!home_bytes::holds(k, nb));
    auto c = b;
    c[4] = a[0];
    c[5] = a[1];
    CHECK(gives(k, c));
    // The same bytes again are a change like any other.
    std::uint32_t nc = 0;
    CHECK(gives(k, c, &nc));
    home_bytes::change(k, 160, 0, c.data(), 160, 12);
    CHECK(!home_bytes::holds(k, nc) && gives(k, c));
    // What was written is not known: neither is a part of it afterwards, until the whole is written.
    home_bytes::change(k, 160, 0, nullptr, 160, 13);
    CHECK(unknown(k));
    home_bytes::change(k, 160, 0, a.data(), 80, 14);
    CHECK(unknown(k));
    home_bytes::change(k, 160, 0, a.data(), 160, 15);
    CHECK(gives(k, a, &na));
    // The GPU may have written it: never again, whatever is copied into it, until it is another buffer's.
    home_bytes::lose(k);
    CHECK(!home_bytes::holds(k, na) && unknown(k));
    const std::uint64_t taken = home_bytes::counts().taken;
    home_bytes::change(k, 160, 0, a.data(), 160, 16);
    CHECK(unknown(k) && home_bytes::counts().taken == taken);
    home_bytes::start(k);
    CHECK(unknown(k) && !home_bytes::holds(k, na));
    home_bytes::change(k, 64, 0, b.data(), 64, 17);
    CHECK(gives(k, std::vector<std::uint32_t>(b.begin(), b.begin() + 16)));
}

void sizes() {
    for (const std::uint32_t size : {4u, 252u, 256u, 260u, 1024u, 4092u, 4096u}) {
        Kept k;
        const auto a = pattern(size, size / 4);
        home_bytes::change(k, size, 0, a.data(), size, 5);
        CHECK(gives(k, a));
        home_bytes::start(k);
    }
    // Too large, of no size, not whole dwords, past its end: not known, and not kept from an earlier change either.
    const auto a = pattern(9, 2048);
    const struct {
        std::uint32_t size, at, bytes;
    } bad[] = {{4100, 0, 4100}, {8192, 0, 8192}, {0, 0, 0}, {3, 0, 0}, {162, 0, 162}, {160, 2, 8}, {160, 0, 158}, {160, 156, 8}, {160, 4000, 8}, {160, 0, 164}};
    for (const auto& b : bad) {
        Kept k;
        if (b.size == 160) home_bytes::change(k, 160, 0, a.data(), 160, 1);
        home_bytes::change(k, b.size, b.at, a.data(), b.bytes, 2);
        CHECK(unknown(k));
        home_bytes::start(k);
    }
}

// Which changes are taken: the first eight, one after a pause, and all once a draw has asked.
void which() {
    const auto a = pattern(3, 16), b = pattern(4, 16);
    const auto dwords = [](const Kept& k) { return k.dwords.load(); };  // (read() would ask for it)
    Kept k;
    for (int i = 0; i < 8; ++i) {
        home_bytes::change(k, 64, 0, a.data(), 64, 100);
        CHECK(dwords(k) == 16);
    }
    const std::uint32_t before = k.number.load();
    home_bytes::change(k, 64, 0, b.data(), 64, 100);
    CHECK(dwords(k) == 0 && k.number.load() == before + 2);
    home_bytes::change(k, 64, 0, b.data(), 64, 101);
    CHECK(dwords(k) == 0);
    home_bytes::change(k, 64, 0, b.data(), 64, 103);  // two flips on
    CHECK(dwords(k) == 16);
    home_bytes::change(k, 64, 0, a.data(), 64, 104);
    CHECK(dwords(k) == 0);
    CHECK(unknown(k));  // asked for
    home_bytes::change(k, 64, 0, b.data(), 64, 105);
    CHECK(dwords(k) == 16 && gives(k, b));
    home_bytes::change(k, 64, 0, a.data(), 64, 105);
    CHECK(gives(k, a));
    home_bytes::start(k);  // another buffer's: nobody has asked for that one, and its first changes are its own
    for (int i = 0; i < 8; ++i) {
        home_bytes::change(k, 64, 0, a.data(), 64, 105);
        CHECK(dwords(k) == 16);
    }
    home_bytes::change(k, 64, 0, a.data(), 64, 105);
    CHECK(dwords(k) == 0);
}

// The words' memory goes round: homes made again and again of every size take no more of it.
void memory() {
    std::vector<Kept> homes(64);
    const auto a = pattern(7, 1024);
    std::uint64_t kept = 0;
    for (int round = 0; round < 50; ++round) {
        for (std::size_t i = 0; i < homes.size(); ++i) {
            const auto size = static_cast<std::uint32_t>((i * 37 % 256 + 1) * 16);
            home_bytes::start(homes[i]);
            home_bytes::change(homes[i], size, 0, a.data(), size, 1);
        }
        if (round == 0) kept = home_bytes::counts().kept_bytes;
    }
    CHECK(home_bytes::counts().kept_bytes == kept);
    // A home of another size takes other memory, and gives its old back.
    Kept k;
    for (int round = 0; round < 50; ++round) {
        for (const std::uint32_t size : {512u, 4096u}) {
            home_bytes::start(k);
            home_bytes::change(k, size, 0, a.data(), size, 1);
            CHECK(gives(k, std::vector<std::uint32_t>(a.begin(), a.begin() + size / 4)));
        }
    }
    CHECK(home_bytes::counts().kept_bytes <= kept + 512 + 4096);
    // ... also one that grows without being made again.
    const std::uint64_t before = home_bytes::counts().kept_bytes;
    for (int round = 0; round < 50; ++round) {
        home_bytes::start(k);
        for (const std::uint32_t size : {512u, 4096u}) {
            home_bytes::change(k, size, 0, a.data(), size, 1);
            CHECK(gives(k, std::vector<std::uint32_t>(a.begin(), a.begin() + size / 4)));
        }
    }
    CHECK(home_bytes::counts().kept_bytes <= before + 512 + 4096);
    for (Kept& h : homes) home_bytes::start(h);
}

// A writer that changes a few homes as fast as it can, now whole, now in part, now not known, now for another buffer of another
// size, and readers beside it. Every word of a change says which change of which home it is of; the writer keeps, for the numbers
// each home has had, what it held under them.
void beside_each_other(int readers, std::uint32_t rounds) {
    constexpr std::uint32_t kHomes = 6;
    struct Said {  // of one number of one home
        std::atomic<std::uint32_t> id{0}, dwords{0};
    };
    std::vector<Kept> homes(kHomes);
    std::vector<std::vector<Said>> said(kHomes);
    for (auto& s : said) {
        std::vector<Said> v(std::size_t{rounds} + 8);
        s.swap(v);
    }
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> good{0}, wrong{0}, none{0}, stale{0}, seen_again{0};
    const auto word = [](std::uint32_t home, std::uint32_t id, std::uint32_t i) { return id * 64 + home * 8 + (i & 7); };
    std::vector<std::thread> threads;
    for (int r = 0; r < readers; ++r) {
        threads.emplace_back([&, r] {
            std::vector<std::uint32_t> to(1024);
            std::uint32_t h = static_cast<std::uint32_t>(r);
            while (!stop.load(std::memory_order_relaxed)) {
                h = (h + 1) % kHomes;
                std::uint32_t n = 0;
                const std::uint32_t got = home_bytes::read(homes[h], 0, 1024, to.data(), &n);
                if (!got) {
                    none.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                // (What the writer says of the number stands before the number does.)
                const Said& s = said[h][n / 2];
                const std::uint32_t id = s.id.load(std::memory_order_relaxed);
                bool ok = !(n & 1) && got == s.dwords.load(std::memory_order_relaxed);
                for (std::uint32_t i = 0; ok && i < got; ++i) ok = to[i] == word(h, id, i);
                (ok ? good : wrong).fetch_add(1, std::memory_order_relaxed);
                if (home_bytes::holds(homes[h], n)) seen_again.fetch_add(1, std::memory_order_relaxed);
                else stale.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    std::vector<std::uint32_t> size(kHomes, 0), numbers(kHomes, 0), words(1024);
    std::uint32_t seed = 12345;
    const auto next = [&seed](std::uint32_t below) {
        seed = seed * 1664525u + 1013904223u;
        return (seed >> 8) % below;
    };
    for (std::uint32_t round = 1; round <= rounds; ++round) {
        const std::uint32_t h = next(kHomes);
        const std::uint32_t kind = next(8);
        Said& s = said[h][++numbers[h]];
        if (!size[h] || kind == 0) {
            s.dwords.store(0, std::memory_order_relaxed);
            home_bytes::start(homes[h]);
            size[h] = (next(16) + 1) * 256;
            continue;
        }
        const std::uint32_t dwords = size[h] / 4;
        if (kind == 1) {
            s.dwords.store(0, std::memory_order_relaxed);
            home_bytes::change(homes[h], size[h], 0, nullptr, size[h], round);
            continue;
        }
        for (std::uint32_t i = 0; i < dwords; ++i) words[i] = word(h, round, i);
        s.id.store(round, std::memory_order_relaxed);
        s.dwords.store(dwords, std::memory_order_relaxed);
        home_bytes::change(homes[h], size[h], 0, words.data(), size[h], round * 2ull);
        if (round % 64 == 0) std::this_thread::yield();
    }
    stop.store(true);
    for (std::thread& t : threads) t.join();
    CHECK(wrong.load() == 0);
    CHECK(good.load() > rounds / 100);
    CHECK(stale.load() + seen_again.load() == good.load());
    std::printf("%d readers beside %u changes: %llu read right, %llu wrong, %llu not known; %llu unchanged when asked again, %llu changed\n", readers, rounds,
                static_cast<unsigned long long>(good.load()), static_cast<unsigned long long>(wrong.load()), static_cast<unsigned long long>(none.load()),
                static_cast<unsigned long long>(seen_again.load()), static_cast<unsigned long long>(stale.load()));
    for (Kept& k : homes) home_bytes::start(k);
}

}  // namespace

int main(int argc, char** argv) {
    one_home();
    sizes();
    which();
    memory();
    beside_each_other(3, argc > 1 ? static_cast<std::uint32_t>(std::atoi(argv[1])) : 300000);
    if (g_failed) {
        std::printf("%d checks failed\n", g_failed);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
