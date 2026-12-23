// The message look-up the prompts' hook answers (engine/message_lookup.h),
// beside the game's own (MsgRepositoryImp::LookupEntry, 0x136f340):
//
//   - text_of finds what the game's search returns, over repositories made at
//     random: versions and categories that are not there, entries between two
//     ranges and outside them, an entry without a text.
//   - The life of a block (the game frees every one when another language is
//     chosen at the title, and loads others): looked up with keys in the
//     prompts, given back - any touch of it afterwards ends the test -, a block
//     with other texts at the same address and one elsewhere, the device
//     switched in between. Every answer is the right one, the game's bytes are
//     never changed, a text given out stays as it is, and one text is kept once.
//
// Skips without the 1.09 eboot.
#include "engine/message_lookup.h"

#include "eboot_kit.h"
#include "guest_abi.h"

#include <sys/mman.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

const char* const kTest = "message_lookup_test";
int g_failed = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    if (++g_failed <= 20) std::printf("FAIL: %s\n", what);
}

using Lookup = GUEST_ABI const char16_t* (*)(void*, std::uint32_t, std::uint32_t, std::uint32_t);

template <class T>
void put(std::vector<std::uint8_t>& b, std::size_t at, T v) {
    if (b.size() < at + sizeof(v)) b.resize(at + sizeof(v));
    std::memcpy(b.data() + at, &v, sizeof(v));
}

// A category's block as the game has it once loaded: ranges of entries from
// +0x28, the offsets' table at +0x18 (made an address by the load), the texts.
struct Block {
    std::vector<std::uint8_t> bytes;
    std::size_t offsets = 0;  // where the table lies in it
    void place(std::uint8_t* at) {
        const std::uint64_t table = reinterpret_cast<std::uint64_t>(at) + offsets;
        put<std::uint64_t>(bytes, 0x18, table);
        std::memcpy(at, bytes.data(), bytes.size());
    }
};
struct Range {
    std::uint32_t first, last;
};
// `texts` in the order of the entries; an empty one has no text (offset 0).
Block make_block(const std::vector<Range>& ranges, const std::vector<std::u16string>& texts) {
    Block b;
    put<std::uint32_t>(b.bytes, 0x0c, static_cast<std::uint32_t>(ranges.size()));
    std::uint32_t index = 0;
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        put<std::uint32_t>(b.bytes, 0x28 + i * 16, index);
        put<std::uint32_t>(b.bytes, 0x2c + i * 16, ranges[i].first);
        put<std::uint32_t>(b.bytes, 0x30 + i * 16, ranges[i].last);
        put<std::uint32_t>(b.bytes, 0x34 + i * 16, 0);
        index += ranges[i].last - ranges[i].first + 1;
    }
    b.offsets = (b.bytes.size() + 7) & ~std::size_t{7};
    std::size_t at = b.offsets + std::size_t{index} * 8;
    for (std::uint32_t i = 0; i < index; ++i) {
        const std::u16string& t = texts[i];
        put<std::uint64_t>(b.bytes, b.offsets + std::size_t{i} * 8, t.empty() ? 0 : at);
        if (t.empty()) continue;
        for (std::size_t c = 0; c <= t.size(); ++c) put<char16_t>(b.bytes, at + c * 2, c < t.size() ? t[c] : u'\0');
        at += (t.size() + 1) * 2;
    }
    b.bytes.resize(at + 64);
    return b;
}

// The repository: its versions at +8, each a table of categories.
struct Repo {
    std::uint64_t words[8] = {};
    std::vector<std::uint64_t> versions;
    std::vector<std::vector<std::uint64_t>> categories;
    Repo(std::size_t v, std::size_t c) : versions(v), categories(v, std::vector<std::uint64_t>(c)) {
        words[1] = reinterpret_cast<std::uint64_t>(versions.data());
        for (std::size_t i = 0; i < v; ++i) versions[i] = reinterpret_cast<std::uint64_t>(categories[i].data());
    }
    std::uint64_t va() const { return reinterpret_cast<std::uint64_t>(words); }
};

void against_the_games() {
    const auto game = eboot_kit::fn<Lookup>(0x136f340);
    eboot_kit::Rng rng(20261223);
    std::uint64_t asked = 0, found = 0, none = 0, wrong = 0;
    for (int round = 0; round < 1500; ++round) {
        Repo repo(3, 6);
        std::vector<std::vector<std::uint8_t>> homes;
        homes.reserve(18);
        std::uint32_t top[3][6] = {};  // past a category's last entry
        for (std::size_t v = 0; v < 3; ++v) {
            for (std::size_t c = 0; c < 6; ++c) {
                if (rng.chance(0.2)) continue;  // no such category
                std::vector<Range> ranges;
                std::vector<std::u16string> texts;
                std::uint32_t at = static_cast<std::uint32_t>(rng.range(0, 40));
                for (int r = rng.range(1, 12); r > 0; --r) {
                    const std::uint32_t n = static_cast<std::uint32_t>(rng.range(1, 9));
                    ranges.push_back({at, at + n - 1});
                    for (std::uint32_t i = 0; i < n; ++i) {
                        std::u16string t;
                        if (!rng.chance(0.15)) t = u"text " + std::u16string(1, static_cast<char16_t>(u'a' + rng.range(0, 25)));
                        texts.push_back(t);
                    }
                    at += n + static_cast<std::uint32_t>(rng.range(0, 20));  // (a gap, or none)
                }
                top[v][c] = at;
                Block b = make_block(ranges, texts);
                homes.emplace_back(b.bytes.size());
                b.place(homes.back().data());
                repo.categories[v][c] = reinterpret_cast<std::uint64_t>(homes.back().data());
            }
        }
        if (rng.chance(0.2)) repo.versions[static_cast<std::size_t>(rng.range(0, 2))] = 0;  // a version not loaded
        for (int i = 0; i < 400; ++i) {
            const auto v = static_cast<std::uint32_t>(rng.range(0, 2)), c = static_cast<std::uint32_t>(rng.range(0, 5));
            const auto e = static_cast<std::uint32_t>(rng.range(0, static_cast<int>(top[v][c]) + 10));
            const char16_t* const theirs = game(repo.words, v, c, e);
            const char16_t* const ours = message_lookup::text_of(repo.va(), v, c, e);
            ++asked;
            (theirs ? found : none)++;
            if (theirs != ours) ++wrong;
        }
    }
    std::printf("the look-up beside the game's: %llu asked, %llu found, %llu with none, %llu different\n",
                static_cast<unsigned long long>(asked), static_cast<unsigned long long>(found),
                static_cast<unsigned long long>(none), static_cast<unsigned long long>(wrong));
    check(!wrong, "text_of finds what the game's look-up returns");
    check(found > 80000 && none > 80000, "both kinds of answers were asked for");
}

// The prompts' rewriting, as small as it gets: <?use?> is the device's button.
bool g_keyboard = true;
bool rewrite(const char16_t* in, std::u16string& out) {
    out = in;
    const std::u16string tag = u"<?use?>";
    const std::size_t at = out.find(tag);
    if (at == std::u16string::npos) return false;
    out.replace(at, tag.size(), g_keyboard ? u"[E]" : u"[F]");
    return true;
}

void life_of_a_block() {
    constexpr std::size_t kPages = 1u << 16;
    auto* const home = static_cast<std::uint8_t*>(mmap(nullptr, kPages, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    auto* const other = static_cast<std::uint8_t*>(mmap(nullptr, kPages, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (home == MAP_FAILED || other == MAP_FAILED) return check(false, "memory for the blocks");
    message_lookup::Kept kept;
    Repo repo(1, 1);
    std::uint64_t& category = repo.categories[0][0];
    // What the hook returns: ours, or the game's own.
    const auto look = [&](std::uint32_t entry) -> std::u16string {
        const char16_t* t = message_lookup::answer(repo.va(), 0, 0, entry, kept, &rewrite);
        if (!t) t = message_lookup::text_of(repo.va(), 0, 0, entry);
        return t ? std::u16string(t) : std::u16string(u"(none)");
    };
    const auto unchanged = [](const Block& b, const std::uint8_t* at) { return std::memcmp(b.bytes.data(), at, b.bytes.size()) == 0; };

    // At the title, with the keyboard.
    Block title = make_block({{10, 12}}, {u"<?use?>:Enter", u"No button here", u"a <b>tag</b>, not a button"});
    title.place(home);
    category = reinterpret_cast<std::uint64_t>(home);
    g_keyboard = true;
    const char16_t* const given = message_lookup::answer(repo.va(), 0, 0, 10, kept, &rewrite);
    check(given && std::u16string(given) == u"[E]:Enter", "a button is named by its key");
    check(look(11) == u"No button here" && look(12) == u"a <b>tag</b>, not a button", "a text without a button is the game's own");
    check(look(9) == u"(none)" && look(13) == u"(none)", "no text where the game has none");
    check(given == message_lookup::answer(repo.va(), 0, 0, 10, kept, &rewrite), "the same text again is the same pointer");
    check(unchanged(title, home), "the game's block is as it was");
    g_keyboard = false;
    check(look(10) == u"[F]:Enter", "the other device's button");
    check(kept.size() == 2, "each text is kept once");

    // Another language: the block is given back - from here on a touch of it
    // is a fault - and the menus' texts lie elsewhere, in other words.
    mprotect(home, kPages, PROT_NONE);
    Block spanish = make_block({{10, 12}}, {u"<?use?>:Aceptar", u"Sin bot\u00f3n", u"otra <?use?>"});
    spanish.place(other);
    category = reinterpret_cast<std::uint64_t>(other);
    g_keyboard = true;
    check(look(10) == u"[E]:Aceptar" && look(11) == u"Sin bot\u00f3n" && look(12) == u"otra [E]", "the new block's texts");
    g_keyboard = false;
    check(look(10) == u"[F]:Aceptar" && look(12) == u"otra [F]", "the new block's texts for the other device");
    check(unchanged(spanish, other), "the new block is as it was");

    // And one more at the first one's address, its entries laid out otherwise.
    mprotect(home, kPages, PROT_READ | PROT_WRITE);
    std::memset(home, 0xcd, kPages);
    Block again = make_block({{5, 6}, {10, 11}}, {u"five", u"<?use?>:Six", u"<?use?>:Ten", u"<?use?>:Eleven"});
    again.place(home);
    category = reinterpret_cast<std::uint64_t>(home);
    mprotect(other, kPages, PROT_NONE);
    g_keyboard = true;
    check(look(5) == u"five" && look(6) == u"[E]:Six" && look(10) == u"[E]:Ten" && look(11) == u"[E]:Eleven",
          "a new block at an old one's address has its own texts");
    check(unchanged(again, home), "the third block is as it was");
    check(std::u16string(given) == u"[E]:Enter", "a text given out long ago still reads the same");
    std::printf("a block's life: %zu texts kept\n", kept.size());
    munmap(home, kPages);
    munmap(other, kPages);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    eboot_kit::load(kTest);
    against_the_games();
    life_of_a_block();
    std::printf(g_failed ? "%d FAILED\n" : "ok\n", g_failed);
    return g_failed ? 1 : 0;
}
