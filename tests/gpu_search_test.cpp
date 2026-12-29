// A start without a graphics card (host/gpu_search.h): how long it looks again
// and for what, over all of its looks together, what it runs on in the end,
// and what the player is told, in lines a message box can show.
#include "host/box_lines.h"
#include "host/gpu_search.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
#define CHECK(c)                                                      \
    do {                                                              \
        if (!(c)) {                                                   \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

using namespace gpu_search;

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

Look sees(int kind, int result = kOk) {
    Look l;
    l.kind = kind;
    l.result = result;
    if (kind != kNone) l.card = "A Card";
    return l;
}

// Looks from `start` on, each taking `look` seconds, at a driver that answers `before` until `back` and `after` from then on:
// how many, when the last one was, and how it ended.
struct Asked {
    int looks = 0;
    double last = 0;
    Next end = Next::kEnd;
    int kind = kNone;
};
Asked ask(Search& s, double start, double back, const Look& before, const Look& after, double look = 0.01, bool window = true) {
    Asked a;
    for (double now = start;; now += kPause) {
        ++a.looks;
        now += look;
        a.last = now;
        const Look& l = now >= back ? after : before;
        a.kind = l.kind;
        a.end = s.next(l, now, window);
        if (a.end != Next::kAgain || a.looks > 1000) return a;
    }
}
constexpr double kNever = 1e9;

void the_time() {
    const Look card = sees(kCard);
    for (const int r : {kOk, kNoHostMemory, kNoCardMemory, kNotStarted, kLost, kNoDriver}) {
        // Never back: ten seconds of looks from the first that failed, no more.
        Search s;
        const Asked a = ask(s, 100, kNever, sees(kNone, r), card);
        CHECK(a.end == Next::kEnd && a.looks == 20);
        CHECK(a.last - 100.01 <= kLongest && a.last - 100.01 > kLongest - 2 * kPause);
        // The next look of the same start: one, and no waiting.
        const Asked b = ask(s, a.last + 0.2, kNever, sees(kNone, r), card);
        CHECK(b.end == Next::kEnd && b.looks == 1);
        // And found by it all the same where the card is there again.
        CHECK(ask(s, b.last + 0.2, 0, card, card).end == Next::kTake);
    }
    {
        // There at once: nothing waited for, and nothing begun.
        Search s;
        const Asked a = ask(s, 5, 0, card, card);
        CHECK(a.end == Next::kTake && a.looks == 1 && !s.asking());
    }
    {
        // Back after three seconds: found within a pause of it.
        Search s;
        const Asked a = ask(s, 50, 53, sees(kNone), card, 0.02);
        CHECK(a.end == Next::kTake && a.last >= 53 && a.last < 53 + kPause + 0.1 && !s.asking());
        // Gone again a minute later: the whole time once more (what this is for: the first look found the card).
        const Asked b = ask(s, 113, 119, sees(kNone, kNotStarted), card, 0.02);
        CHECK(b.end == Next::kTake && b.last >= 119 && b.last < 119 + kPause + 0.1);
        const Asked c = ask(s, 200, kNever, sees(kNone), card, 0.02);
        CHECK(c.end == Next::kEnd && c.looks > 15 && c.last - 200 <= kLongest + 0.1);
    }
    {
        // Slow looks (a driver that takes two seconds to say no) count too.
        Search s;
        const Asked a = ask(s, 10, kNever, sees(kNone, kNoCardMemory), card, 2.0);
        CHECK(a.end == Next::kEnd && a.looks > 2 && a.last - 12 <= kLongest);
    }
    {
        // The card's own start, asked the same way; the clock may begin at nothing.
        Search s;
        CHECK(s.again(0.0, kNoCardMemory) && s.asking());
        CHECK(s.again(9.5, kNotStarted));
        CHECK(!s.again(9.6, kNotStarted));
        s.started();
        CHECK(s.again(9.7, kNotStarted));
    }
}

void what_ends_it() {
    // What another try can't change ends it at once, also in the middle of it.
    for (const int r : {kNoExtension, kNoFeature, -6, -1000}) {
        CHECK(!may_pass(r));
        Search s;
        CHECK(!s.again(1, r) && !s.asking());
        CHECK(s.again(2, kOk));
        CHECK(!s.again(3, r));
        CHECK(s.next(sees(kNone, r), 4, true) == Next::kEnd);
    }
    // No driver installed.
    Look none = sees(kNone, kNoDriver);
    none.installed = none.started = false;
    Search s;
    CHECK(s.next(none, 1, true) == Next::kEnd && !s.asking());
    // Only cards the game can't run on: they won't get any younger ...
    Look old = sees(kNone);
    old.unfit = {"GeForce GTX 660: Vulkan below 1.3"};
    CHECK(s.next(old, 2, true) == Next::kEnd && !s.asking());
    Look soft = sees(kSoftware);
    soft.unfit = old.unfit;
    CHECK(s.next(soft, 3, true) == Next::kEnd && !s.asking());
    // ... unless a better one was there a moment ago.
    CHECK(s.next(sees(kCard), 4, true) == Next::kTake);
    CHECK(s.next(old, 5, true) == Next::kAgain);
    // Beside a card it can run on they change nothing.
    Search t;
    Look both = sees(kIntegrated);
    both.unfit = old.unfit;
    CHECK(t.next(both, 1, true) == Next::kTake);
}

void what_it_runs_on() {
    const Look card = sees(kCard), on_board = sees(kIntegrated), soft = sees(kSoftware);
    // Every kind that draws on a GPU at once, with a window or without.
    for (const int k : {kOther, kVirtual, kIntegrated, kCard}) {
        for (const bool window : {false, true}) {
            Search s;
            CHECK(s.next(sees(k), 1, window) == Next::kTake && !s.asking());
        }
    }
    {
        // The first look saw the card, the second only the processor's own GPU: waited for, and taken once it is back ...
        Search s;
        CHECK(s.next(card, 1, false) == Next::kTake);
        const Asked a = ask(s, 2, 6, on_board, card);
        CHECK(a.end == Next::kTake && a.kind == kCard && a.last >= 6 && a.last < 6.6);
        // ... and with the card gone for good the game runs on the other.
        const Asked b = ask(s, 20, kNever, on_board, card);
        CHECK(b.end == Next::kTake && b.kind == kIntegrated && b.looks == 20);
    }
    {
        // The other way round nothing is waited for: a better one than the first look's.
        Search s;
        CHECK(s.next(on_board, 1, false) == Next::kTake && s.next(card, 2, true) == Next::kTake);
    }
    for (const bool window : {false, true}) {
        // Only a software renderer that nobody asked for: the card waited for; without it a window ends, and a run without
        // one (a test, the shader build) goes on.
        Search s;
        const Asked a = ask(s, 1, 4, soft, card, 0.01, window);
        CHECK(a.end == Next::kTake && a.kind == kCard);
        Search t;
        const Asked b = ask(t, 1, kNever, soft, card, 0.01, window);
        CHECK(b.looks == 20 && b.end == (window ? Next::kEnd : Next::kTake));
        // Asked for by name: at once.
        Look named = soft;
        named.named = true;
        Search u;
        CHECK(u.next(named, 1, window) == Next::kTake && !u.asking());
    }
    {
        // As the two looks of a start on a PC with nothing else: ten seconds in all, then the message.
        Search s;
        CHECK(ask(s, 1, kNever, soft, card, 0.01, false).end == Next::kTake);
        const Asked a = ask(s, 12, kNever, soft, card);
        CHECK(a.end == Next::kEnd && a.looks == 1);
    }
}

void the_texts() {
    // Each says what is wrong and what to do; none is empty, runs into the next sentence or names an error that wasn't one.
    const Step steps[] = {Step::kDriver, Step::kCards, Step::kDevice, Step::kSetup};
    for (const Step st : steps) {
        for (const int r : {kOk, kNoHostMemory, kNoCardMemory, kNotStarted, kLost, kNoExtension, kNoFeature, kNoDriver}) {
            const std::string t = told({st, r, "NVIDIA GeForce RTX 4070", "", {}});
            CHECK(has(t, "\n\n") && t.back() == '.' && !has(t, "  ") && !has(t, "..") && !has(t, "()"));
            CHECK(has(t, name(r).c_str()) == (r != kOk));
            CHECK(!has(t, "VkResult 0"));
            CHECK(has(t, "Close other games") == may_pass(r));
            CHECK(has(t, "current driver"));
            CHECK(has(t, "the NVIDIA GeForce RTX 4070") == (st == Step::kDevice || st == Step::kSetup));
        }
    }
    CHECK(has(told({Step::kDevice, kNotStarted, "", "", {}}), "could not start the graphics card (VK_ERROR_INITIALIZATION_FAILED)"));

    // What each look that ended the search is told as.
    Look l = sees(kNone);
    CHECK(told(failure(l)).rfind("The graphics driver lists no graphics card, so bbhost cannot draw the game.\n\n", 0) == 0);
    l.result = kNotStarted;
    CHECK(has(told(failure(l)), "lists no graphics card (VK_ERROR_INITIALIZATION_FAILED), so"));
    l.started = false;
    l.result = kNoDriver;
    CHECK(has(told(failure(l)), "did not start (VK_ERROR_INCOMPATIBLE_DRIVER)") && has(told(failure(l)), "Close other games"));
    l.installed = false;
    const std::string none = told(failure(l));
    CHECK(has(none, "no Vulkan driver") && has(none, "current driver") && !has(none, "VK_") && !has(none, "Close other games"));
    l = sees(kSoftware);
    l.card = "llvmpipe (LLVM 21.1.6, 256 bits)";
    const std::string soft = told(failure(l));
    CHECK(has(soft, "no graphics card, only llvmpipe (LLVM 21.1.6, 256 bits), which draws on the processor") && has(soft, "Close other games"));
    l.unfit = {"GeForce GTX 660: Vulkan below 1.3", "Intel HD Graphics: no VK_EXT_external_memory_host"};
    const std::string unfit = told(failure(l));
    CHECK(has(unfit, "This computer has:\n- GeForce GTX 660: Vulkan below 1.3\n- Intel HD Graphics: no VK_EXT_external_memory_host\n\n"));
    CHECK(has(unfit, "too old") && !has(unfit, "Close other games") && !has(unfit, "llvmpipe"));
    // The window's.
    CHECK(has(told({Step::kWindow, kOk, "", "no surface", {}}), "bbhost's window (no surface).\n\n"));
    CHECK(has(told({Step::kWindow, kOk, "", "", {}}), "bbhost's window.\n\n"));
    // The one line of it.
    CHECK(brief(told({Step::kCards, kOk, "", "", {}})) == "The graphics driver lists no graphics card, so bbhost cannot draw the game");
    CHECK(brief(unfit) == "bbhost needs a graphics card with Vulkan 1.3");
    CHECK(brief("") == "" && brief("One.") == "One" && brief("One.\n\nTwo.") == "One");
}

// The texts cut into lines (host/box_lines.h): only blanks become line breaks,
// no line is longer than asked but one of a single word, and none ends before
// it has to.
void the_lines() {
    const auto characters = [](const std::string& s) {
        std::size_t n = 0;
        for (const char c : s) n += (static_cast<unsigned char>(c) & 0xc0) != 0x80;
        return n;
    };
    const auto check = [&](const std::string& text, std::size_t most) {
        const std::string c = box_lines::cut(text, most);
        CHECK(c.size() == text.size());
        if (c.size() != text.size()) return;
        for (std::size_t from = 0; from <= c.size();) {
            const std::size_t end = std::min(c.find('\n', from), c.size());
            const std::string line = c.substr(from, end - from);
            CHECK(characters(line) <= most || line.find(' ') == std::string::npos);
            if (end < c.size() && text[end] == ' ') {  // cut here: the next word had no room
                const std::size_t next = std::min(c.find_first_of(" \n", end + 1), c.size());
                CHECK(characters(line) + 1 + characters(c.substr(end + 1, next - end - 1)) > most);
            }
            from = end + 1;
        }
        for (std::size_t i = 0; i < c.size(); ++i) CHECK(c[i] == text[i] || (text[i] == ' ' && c[i] == '\n'));
    };
    std::vector<std::string> texts = {"", "One.", "One.\n\nTwo.", "\n", "abcdefghijklmnopqrstuvwxyz and more", "a b c d e f g h i j k l m n o p"};
    for (const Step st : {Step::kNoDriver, Step::kDriver, Step::kCards, Step::kSoftware, Step::kUnfit, Step::kDevice, Step::kSetup, Step::kWindow})
        texts.push_back(told({st, kNotStarted, "NVIDIA GeForce RTX 4070", "a detail", {"GeForce GTX 660: Vulkan below 1.3"}}));
    unsigned seed = 1;
    const auto roll = [&seed](unsigned n) { return (seed = seed * 1103515245u + 12345u) / 65536u % n; };
    for (int i = 0; i < 400; ++i) {
        std::string t;
        for (unsigned w = roll(40); w; --w) {
            for (unsigned l = 1 + roll(roll(10) ? 9 : 40); l; --l)
                t += roll(12) ? std::string(1, static_cast<char>('a' + roll(26))) : std::string("\xc3\xa4");
            t += roll(9) ? " " : "\n";
        }
        texts.push_back(t + "end");
    }
    for (const std::string& t : texts)
        for (const std::size_t most : {std::size_t{10}, std::size_t{31}, box_lines::kMost}) check(t, most);
    CHECK(box_lines::cut("one two three", 7) == "one two\nthree");
    CHECK(box_lines::cut("one two three", 6) == "one\ntwo\nthree");
}

}  // namespace

int main() {
    the_time();
    what_ends_it();
    what_it_runs_on();
    the_texts();
    the_lines();
    std::printf("gpu_search_test: %d failed\n", g_fail);
    return g_fail ? 1 : 0;
}
