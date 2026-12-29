// The unpacker of the game's packed files (core/inflate_stream.h) without the
// game:
//   - Streams made at random (deflate_maker.h) come out whole, however their
//     input is cut into pieces and their output into stretches, by both of
//     its loops. The input ends and the output ends against a page that
//     cannot be touched, so a byte read or written past either is a crash.
//   - Broken ones give the bytes and the answer a second unpacker gives,
//     which takes them a bit at a time - and keep the answer.
//   - What a call leaves of its input is never more than kMostLeft.
//   - A table answers each of its code's symbols, whatever bits follow, and
//     has the room it says it needs.
//   - The checksum is RFC 1950's at every length and with every byte 255.
// Each of the source's mutants caught, in a process of its own: some of them
// run over the pages' ends.
//   inflate_stream_test [cases]
#define INFLATE_STREAM_MUTANTS
int g_inflate_stream_mutant = 0;
#include "core/inflate_stream.cpp"

#include "deflate_maker.h"

#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

using deflate_maker::Bytes;
using deflate_maker::End;
using deflate_maker::Maker;
using inflate_stream::State;
using inflate_stream::Status;

namespace {

int g_failed = 0;
bool g_quiet = false;
void fail(long c, const char* what) {
    if (++g_failed <= 20 && !g_quiet) std::printf("FAIL: case %ld: %s\n", c, what);
}

// Memory whose end nothing can be read or written behind.
class Walled {
public:
    explicit Walled(std::size_t most) : size_((most + 4095) & ~static_cast<std::size_t>(4095)) {
        void* p = mmap(nullptr, size_ + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED || mprotect(static_cast<char*>(p) + size_, 4096, PROT_NONE) != 0) {
            std::puts("no memory with a wall");
            std::exit(1);
        }
        end_ = static_cast<std::uint8_t*>(p) + size_;
    }
    std::uint8_t* end() const { return end_; }
    std::size_t size() const { return size_; }

private:
    std::size_t size_;
    std::uint8_t* end_ = nullptr;
};

constexpr std::size_t kMostOut = 4 << 20, kBefore = 64;
Walled g_in(1 << 20), g_out(kMostOut);

struct Answer {
    Status status;
    Bytes plain;
    std::size_t rest;  // input left
};

const char* g_wrong = nullptr;  // what a run did that no answer shows

// Unpacks as a reader with a buffer does: a piece at a time, what a call
// leaves put in front of the next one.
Answer unpack(const Bytes& packed, std::size_t room, Maker& m, bool cut_output) {
    static State st;
    std::memset(&st, 0xaa, sizeof st);
    inflate_stream::begin(&st);
    std::uint8_t *const wall = g_out.end(), *const start = wall - room;
    std::memset(start - kBefore, 0x5a, kBefore);
    std::memset(start, 0xa5, room);
    std::uint8_t* out = start;
    std::uint8_t* end = cut_output ? start + m.range(0, static_cast<int>(room < 3000 ? room : 3000)) : wall;
    std::size_t at = 0, rest = 0;
    const int pieces = m.range(0, 4);
    Status q;
    for (;;) {
        static constexpr int kPieces[5] = {1, 7, 200, 16384, 65536};
        std::size_t n = static_cast<std::size_t>(m.range(m.chance(0.1) ? 0 : 1, kPieces[pieces]));
        if (n > packed.size() - at) n = packed.size() - at;
        std::uint8_t* const in_end = g_in.end();
        std::memmove(in_end - n - rest, in_end - rest, rest);
        if (n) std::memcpy(in_end - n, packed.data() + at, n);
        at += n;
        const std::uint8_t *in = in_end - n - rest, *const from = in;
        std::uint8_t* const before = out;
        q = inflate_stream::run(&st, &in, in_end, start, &out, end);
        if (in < from || in > in_end || out < before || out > end) {
            g_wrong = "a pointer left its range";
            break;
        }
        rest = static_cast<std::size_t>(in_end - in);
        for (std::uint8_t* p = out; p < end && p < out + 300; ++p) {  // room is there to be written over before a call's end
            if (cut_output) *p = 0xa5;
        }
        if (q == Status::kMore) {
            if (rest > inflate_stream::kMostLeft) g_wrong = "a call left more of its input than kMostLeft";
            if (at == packed.size()) break;
            continue;
        }
        if (q == Status::kFull && end < wall) {
            if (out != end) g_wrong = "full, and room left";
            const std::size_t left = static_cast<std::size_t>(wall - end);
            end += m.chance(0.1) ? left : static_cast<std::size_t>(m.range(1, static_cast<int>(left < 700 ? left : 700)));
            continue;
        }
        break;
    }
    for (std::size_t i = 1; i <= kBefore; ++i) {
        if (*(start - i) != 0x5a) g_wrong = "written before the output's start";
    }
    Answer a{q, Bytes(start, out), rest};
    if (q == Status::kEnd || q == Status::kBad) {  // and it stays so
        const std::uint8_t *in = g_in.end() - rest, *was = in;
        std::uint8_t* const before = out;
        if (inflate_stream::run(&st, &in, g_in.end(), start, &out, wall) != q || out != before || (q == Status::kEnd && in != was)) g_wrong = "an end that did not stay one";
    }
    return a;
}

void check(long c, const Answer& a, Status status, const Bytes& plain, const char* what) {
    if (g_wrong) fail(c, g_wrong);
    g_wrong = nullptr;
    if (a.status != status || a.plain != plain) {
        fail(c, what);
        if (g_failed <= 5 && !g_quiet) std::printf("  answer %d, wanted %d; %zu bytes, wanted %zu\n", static_cast<int>(a.status), static_cast<int>(status), a.plain.size(), plain.size());
    }
}

// Tables of whole codes drawn at random, each symbol looked up.
void check_tables(int main_bits, int entries, int symbols, const std::uint32_t* of, Maker& m, int rounds) {
    using namespace inflate_stream;
    std::vector<std::uint32_t> table(static_cast<std::size_t>(entries) + 4096);
    for (int r = 0; r < rounds; ++r) {
        const int n = r % 3 ? symbols : m.range(2, symbols);
        const double deep = m.chance(0.3) ? 0.02 : m.chance(0.5) ? 0.3 : 0.7;
        std::vector<int> leaves{0};
        while (static_cast<int>(leaves.size()) < n) {
            std::size_t i = m.chance(deep) ? leaves.size() - 1 : static_cast<std::size_t>(m.range(0, static_cast<int>(leaves.size()) - 1));
            while (leaves[i] >= 15) i = static_cast<std::size_t>(m.range(0, static_cast<int>(leaves.size()) - 1));
            leaves.push_back(++leaves[i]);
        }
        leaves.resize(static_cast<std::size_t>(symbols));
        std::shuffle(leaves.begin(), leaves.end(), m.rng());
        std::uint8_t lengths[288];
        for (int i = 0; i < symbols; ++i) lengths[i] = static_cast<std::uint8_t>(leaves[static_cast<std::size_t>(i)]);
        std::fill(table.begin(), table.end(), 0x12345678u);
        if (!make_table(table.data(), main_bits, lengths, symbols, of, true)) fail(r, "a whole code refused");
        for (std::size_t i = static_cast<std::size_t>(entries); i < table.size(); ++i) {
            if (table[i] != 0x12345678u) {
                fail(r, "a table larger than its room");
                break;
            }
        }
        std::uint32_t code = 0;
        int before = 0;
        for (int l = 1; l < 16; ++l) {
            for (int i = 0; i < symbols; ++i) {
                if (lengths[i] != l) continue;
                code <<= l - before;
                before = l;
                std::uint64_t bits = 0;
                for (int b = 0; b < l; ++b) bits |= static_cast<std::uint64_t>(code >> (l - 1 - b) & 1) << b;
                ++code;
                Cursor c{nullptr, nullptr, bits | static_cast<std::uint64_t>(m.range(0, 0x7fffffff)) << l, 63};
                std::uint32_t e = 0;
                const bool got = look_up(table.data(), main_bits, c, &e);
                const std::uint32_t took = 63 - c.count, rest = static_cast<std::uint32_t>(l) - took;
                if (!got || e != entry_of(of[i], rest)) {
                    fail(r, "a symbol's look-up");
                    return;
                }
            }
        }
    }
}

struct Seen {
    long whole = 0, ended = 0, wrong = 0, cut = 0;
    std::size_t bytes = 0;
};

Seen run_cases(long cases, std::uint64_t seed) {
    Maker m(seed);
    Seen seen;
    for (long c = 0; c < cases && !(g_quiet && g_failed); ++c) {
        const std::size_t about = static_cast<std::size_t>(m.chance(0.4) ? m.range(0, 300) : m.chance(0.9) ? m.range(0, 9000) : m.range(0, 200000));
        const deflate_maker::Made made = m.make(about);
        if (made.plain.size() + 4096 > kMostOut) continue;
        inflate_stream::use_plain_loop(m.chance(0.5));
        const Answer a = unpack(made.packed, made.plain.size(), m, m.chance(0.3));
        check(c, a, Status::kEnd, made.plain, "a whole stream came out wrong");
        if (a.rest) fail(c, "input left behind a whole stream");
        ++seen.whole;
        seen.bytes += made.plain.size();
        if (made.plain.size() > 200000) continue;  // (the slow one is slow)
        for (int k = 0; k < 5; ++k) {
            const Bytes b = k > 1 ? deflate_maker::broken(made.packed, m)
                            : k   ? m.make_too_far(static_cast<std::size_t>(m.range(0, 9000)))
                                  : m.make_wrong_header(static_cast<std::size_t>(m.range(0, 2000))).packed;
            const deflate_maker::Unpacked u = deflate_maker::unpack_slowly(b);
            const std::size_t room = u.plain.size() + static_cast<std::size_t>(m.range(1, 600));
            if (room > kMostOut - kBefore) continue;
            const Status want = u.end == End::kDone ? Status::kEnd : u.end == End::kWrong ? Status::kBad : Status::kMore;
            ++(u.end == End::kDone ? seen.ended : u.end == End::kWrong ? seen.wrong : seen.cut);
            check(c, unpack(b, room, m, m.chance(0.3)), want, u.plain, "a broken stream's answer");
        }
    }
    // Every stream header there is.
    for (int h = 0; h < 0x10000; ++h) {
        const std::uint8_t head[2] = {static_cast<std::uint8_t>(h >> 8), static_cast<std::uint8_t>(h)};
        const bool good = h % 31 == 0 && (h >> 8 & 15) == 8 && h >> 12 <= 7 && !(h & 0x20);
        inflate_stream::State st;
        inflate_stream::begin(&st);
        const std::uint8_t* in = head;
        std::uint8_t none = 0, *out = &none;
        if (inflate_stream::run(&st, &in, head + 2, &none, &out, &none + 1) != (good ? Status::kMore : Status::kBad) || out != &none) fail(h, "a stream's header");
    }
    check_tables(inflate_stream::kLitBits, inflate_stream::kLitEntries, 288, inflate_stream::kSymbolsOf.lit, m, 400);
    check_tables(inflate_stream::kDistBits, inflate_stream::kDistEntries, 32, inflate_stream::kSymbolsOf.dist, m, 400);
    // The checksum by itself: every short length, then long ones, any bytes and all 255.
    Bytes b(70000, 0xff);
    for (int k = 0; k < 2; ++k) {
        for (std::size_t n = 0; n < b.size(); n += n < 200 ? 1 : 997) {
            const Bytes part(b.begin(), b.begin() + static_cast<std::ptrdiff_t>(n));
            if (inflate_stream::adler32(1, part.data(), n) != deflate_maker::adler(part)) fail(static_cast<long>(n), "the checksum");
        }
        const std::uint32_t whole = inflate_stream::adler32(1, b.data(), b.size());
        const std::size_t half = static_cast<std::size_t>(m.range(0, 70000));
        if (inflate_stream::adler32(inflate_stream::adler32(1, b.data(), half), b.data() + half, b.size() - half) != whole) fail(0, "the checksum in two parts");
        for (std::uint8_t& v : b) v = static_cast<std::uint8_t>(m.range(0, 255));
    }
    return seen;
}

constexpr int kMutants = 17;

}  // namespace

int main(int argc, char** argv) {
    const long cases = argc > 1 ? std::atol(argv[1]) : 1500;
    const Seen seen = run_cases(cases, 0x2a258a0);
    if (g_failed) {
        std::printf("%d failed\n", g_failed);
        return 1;
    }
    std::fflush(stdout);
    int missed = 0;
    for (int n = 1; n <= kMutants; ++n) {
        const pid_t child = fork();
        if (child == 0) {
            g_quiet = true;
            g_inflate_stream_mutant = n;
            alarm(120);
            run_cases(std::min(cases, 1500l), 0x2467ac0);
            _exit(g_failed ? 1 : 0);
        }
        int status = 0;
        if (child < 0 || waitpid(child, &status, 0) != child) return 1;
        if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
            std::printf("FAIL: mutant %d was not noticed\n", n);
            ++missed;
        }
    }
    std::printf("%s - %ld streams of %zu MB whole, %ld broken ones (%ld wrong, %ld cut short, %ld whole after all); %d of %d mutants caught\n",
                missed ? "FAIL" : "ok", seen.whole, seen.bytes / 1000000, seen.wrong + seen.cut + seen.ended, seen.wrong, seen.cut, seen.ended, kMutants - missed, kMutants);
    return missed != 0;
}
