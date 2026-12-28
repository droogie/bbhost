// Zlib streams for the unpacker's tests (tests/inflate_stream_test.cpp,
// tests/decomp/files_unpack_test.cpp), each with the bytes it unpacks to.
//
// Not an encoder: nothing is searched for. The blocks, the symbols and the
// codes are drawn at random within what RFC 1951 allows, so a stream holds
// what a real encoder never or seldom writes - codes of 15 bits, a single
// distance, an alphabet with symbols no block uses, repeats that run from the
// one table's lengths into the other's, empty blocks, matches that reach back
// to the first byte.
//
// And a second unpacker to hold ours against where a stream is broken: slow,
// a bit at a time, written from the RFC alone, with the answers the game's
// zlib (1.2.3) gives.
#pragma once

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

namespace deflate_maker {

using Bytes = std::vector<std::uint8_t>;

struct Made {
    Bytes packed, plain;
};

constexpr int kLengthBase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
constexpr int kLengthExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
constexpr int kDistBase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
constexpr int kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
constexpr int kLengthOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

inline std::uint32_t adler(const Bytes& b) {
    std::uint32_t x = 1, y = 0;
    for (std::uint8_t v : b) {
        x = (x + v) % 65521;
        y = (y + x) % 65521;
    }
    return y << 16 | x;
}

class Maker {
public:
    explicit Maker(std::uint64_t seed) : g_(seed) {}

    int range(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(g_); }
    bool chance(double p) { return std::uniform_real_distribution<double>(0, 1)(g_) < p; }
    std::mt19937_64& rng() { return g_; }

    // One that would be right but for a mistake in a table's header that a
    // reader has to look for: more literal or distance codes than there are
    // symbols, or a repeat of the length before the first.
    Made make_wrong_header(std::size_t about) {
        wrong_ = range(1, 3);
        Made m = make(about);
        wrong_ = 0;
        return m;
    }

    // One with a match that reaches back past the first byte, most often by
    // one, somewhere in it; it goes on behind that as if nothing were wrong.
    Bytes make_too_far(std::size_t about) {
        wrong_ = kTooFar;
        Made m = make(about);
        wrong_ = 0;
        return m.packed;
    }

    // A stream of `about` bytes or some more.
    Made make(std::size_t about) {
        m_ = {};
        hold_ = 0;
        held_ = 0;
        style();
        const int window = range(0, 7), cmf = window << 4 | 8;
        int flags = range(0, 3) << 6;
        flags += 31 - (cmf << 8 | flags) % 31;
        m_.packed.push_back(static_cast<std::uint8_t>(cmf));
        m_.packed.push_back(static_cast<std::uint8_t>(flags));
        for (bool last = false; !last;) {
            last = m_.plain.size() >= about;
            if (chance(0.2)) style();
            block(last);
        }
        align();
        const std::uint32_t sum = adler(m_.plain);
        for (int i = 24; i >= 0; i -= 8) m_.packed.push_back(static_cast<std::uint8_t>(sum >> i));
        return std::move(m_);
    }

private:
    static constexpr int kTooFar = 4;  // of wrong_; 1 to 3 are a header's (tables())
    struct Token {
        int symbol;                         // literal or length symbol
        int length_extra, dist, dist_extra; // a match's; dist < 0: a literal
    };

    void style() {
        literals_ = chance(0.3) ? range(1, 4) : range(1, 256);
        first_literal_ = chance(0.2) ? 256 - literals_ : range(0, 256 - literals_);
        matches_ = chance(0.2) ? 0.0 : chance(0.5) ? 0.9 : 0.3;
        lengths_ = range(0, 3);
        dists_ = range(0, 5);
        deep_ = chance(0.5) ? 0.9 : 0.2;
        spare_ = chance(0.5) ? 0 : range(1, 40);
    }

    void put(std::uint32_t v, int bits) {
        hold_ |= static_cast<std::uint64_t>(v) << held_;
        held_ += bits;
        while (held_ >= 8) {
            m_.packed.push_back(static_cast<std::uint8_t>(hold_));
            hold_ >>= 8;
            held_ -= 8;
        }
    }
    void align() {
        if (held_) put(chance(0.5) ? 0 : static_cast<std::uint32_t>(range(0, (1 << (8 - held_)) - 1)), 8 - held_);
    }

    // The codes RFC 1951 gives a list of lengths, first bit first.
    static std::vector<std::uint32_t> codes(const std::vector<int>& lengths) {
        int count[16] = {};
        for (int l : lengths) ++count[l];
        count[0] = 0;
        std::uint32_t next[16] = {}, code = 0;
        for (int l = 1; l < 16; ++l) next[l] = code = (code + static_cast<std::uint32_t>(count[l - 1])) << 1;
        std::vector<std::uint32_t> out(lengths.size());
        for (std::size_t i = 0; i < lengths.size(); ++i) {
            if (!lengths[i]) continue;
            const std::uint32_t c = next[lengths[i]]++;
            for (int b = 0; b < lengths[i]; ++b) out[i] |= (c >> (lengths[i] - 1 - b) & 1) << b;
        }
        return out;
    }

    // Lengths for the symbols of `used` (any order), which fill the code
    // space; a single one gets one bit.
    std::vector<int> lengths_for(std::vector<int> used, int alphabet, int most) {
        std::vector<int> leaves{0};
        while (leaves.size() < used.size()) {
            std::size_t i = chance(deep_) ? leaves.size() - 1 : static_cast<std::size_t>(range(0, static_cast<int>(leaves.size()) - 1));
            while (leaves[i] >= most) i = static_cast<std::size_t>(range(0, static_cast<int>(leaves.size()) - 1));
            leaves.push_back(++leaves[i]);
        }
        if (leaves.size() == 1) leaves[0] = 1;
        std::shuffle(used.begin(), used.end(), g_);
        std::vector<int> out(static_cast<std::size_t>(alphabet));
        for (std::size_t i = 0; i < used.size(); ++i) out[static_cast<std::size_t>(used[i])] = leaves[i];
        return out;
    }

    static void also(std::vector<int>& set, int symbol) {
        if (std::find(set.begin(), set.end(), symbol) == set.end()) set.push_back(symbol);
    }

    int a_length() {
        switch (lengths_) {
        case 0: return range(3, 10);
        case 1: return chance(0.5) ? 258 : range(3, 258);
        case 2: return range(3, 40);
        default: return range(3, 258);
        }
    }
    int a_distance(int most) {
        int d = 1;
        switch (dists_) {
        case 0: d = 1; break;
        case 1: d = range(1, 17); break;
        case 2: d = range(1, 300); break;
        case 3: d = most; break;  // the first byte, or as far back as there is
        case 4: d = range(1, 32768); break;
        default: d = 1 << range(0, 15); break;
        }
        return std::min(d, most);
    }

    void block(bool last) {
        put(last, 1);
        const int kind = wrong_ && wrong_ != kTooFar ? 2 : chance(0.15) ? 0 : chance(0.2) ? 1 : 2;
        put(static_cast<std::uint32_t>(kind), 2);
        if (kind == 0) {
            align();
            const int n = chance(0.1) ? 0 : chance(0.05) ? 65535 : range(1, chance(0.5) ? 40 : 9000);
            put(static_cast<std::uint32_t>(n), 16);
            put(static_cast<std::uint32_t>(n) ^ 0xffff, 16);
            for (int i = 0; i < n; ++i) {
                const std::uint8_t v = static_cast<std::uint8_t>(first_literal_ + range(0, literals_ - 1));
                m_.packed.push_back(v);  // (nothing is held behind the 32 bits)
                m_.plain.push_back(v);
            }
            return;
        }
        std::vector<Token> tokens;
        const int n = chance(0.05) ? 0 : range(1, chance(0.5) ? 60 : chance(0.8) ? 500 : 6000);
        std::vector<int> lit_used{256}, dist_used;
        std::vector<char> lit_seen(286), dist_seen(30);
        for (int i = 0; i < n; ++i) {
            const bool too_far = wrong_ == kTooFar && !m_.plain.empty() && m_.plain.size() < 32000 && chance(0.02);
            if (m_.plain.empty() || (!too_far && !chance(matches_))) {
                const int v = first_literal_ + range(0, literals_ - 1);
                tokens.push_back({v, 0, -1, 0});
                m_.plain.push_back(static_cast<std::uint8_t>(v));
                if (!lit_seen[static_cast<std::size_t>(v)]) lit_seen[static_cast<std::size_t>(v)] = 1, lit_used.push_back(v);
                continue;
            }
            const int length = a_length(), most = static_cast<int>(std::min<std::size_t>(m_.plain.size(), 32768));
            const int distance = too_far ? most + (chance(0.7) ? 1 : range(1, 700)) : a_distance(most);
            if (too_far) wrong_ = 0;
            int ls = 28, ds = 29;
            while (kLengthBase[ls] > length) --ls;
            if (ls == 28 && chance(0.3)) ls = 27;  // 258 the long way: 227 + 31
            while (kDistBase[ds] > distance) --ds;
            tokens.push_back({257 + ls, length - kLengthBase[ls], ds, distance - kDistBase[ds]});
            if (!lit_seen[static_cast<std::size_t>(257 + ls)]) lit_seen[static_cast<std::size_t>(257 + ls)] = 1, lit_used.push_back(257 + ls);
            if (!dist_seen[static_cast<std::size_t>(ds)]) dist_seen[static_cast<std::size_t>(ds)] = 1, dist_used.push_back(ds);
            for (int k = 0; k < length; ++k) {
                const std::size_t at = m_.plain.size(), back = static_cast<std::size_t>(distance);
                m_.plain.push_back(back <= at ? m_.plain[at - back] : 0);
            }
        }
        std::vector<int> lit(288), dist(32);
        if (kind == 1) {
            for (int i = 0; i < 288; ++i) lit[static_cast<std::size_t>(i)] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
            for (int& l : dist) l = 5;
        } else {
            for (int i = 0; i < spare_; ++i) also(lit_used, range(0, 285));
            if (spare_ && chance(0.5)) also(dist_used, range(0, 29));
            if (spare_ && chance(0.3)) {
                for (int i = 0; i < 12; ++i) also(dist_used, range(0, 29));
            }
            lit = lengths_for(lit_used, 286, 15);
            dist = dist_used.empty() ? std::vector<int>(30) : lengths_for(dist_used, 30, 15);
            tables(lit, dist);
        }
        const std::vector<std::uint32_t> lit_codes = codes(lit), dist_codes = codes(dist);
        for (const Token& t : tokens) {
            put(lit_codes[static_cast<std::size_t>(t.symbol)], lit[static_cast<std::size_t>(t.symbol)]);
            if (t.dist < 0) continue;
            put(static_cast<std::uint32_t>(t.length_extra), kLengthExtra[t.symbol - 257]);
            put(dist_codes[static_cast<std::size_t>(t.dist)], dist[static_cast<std::size_t>(t.dist)]);
            put(static_cast<std::uint32_t>(t.dist_extra), kDistExtra[t.dist]);
        }
        put(lit_codes[256], lit[256]);
    }

    // A dynamic block's two tables.
    void tables(const std::vector<int>& lit, const std::vector<int>& dist) {
        int lits = 286, dists = 30;
        while (lits > 257 && !lit[static_cast<std::size_t>(lits - 1)]) --lits;
        while (dists > 1 && !dist[static_cast<std::size_t>(dists - 1)]) --dists;
        if (chance(0.2)) lits = range(lits, 286);
        if (chance(0.2)) dists = range(dists, 30);
        if (wrong_ == 1) lits = range(287, 288);
        if (wrong_ == 2) dists = range(31, 32);
        std::vector<int> all(lit), of_dist(dist);
        all.resize(static_cast<std::size_t>(lits));
        of_dist.resize(static_cast<std::size_t>(dists));
        all.insert(all.end(), of_dist.begin(), of_dist.end());
        struct Step {
            int symbol, extra, bits;
        };
        std::vector<Step> steps;
        std::vector<int> used;
        for (std::size_t i = 0; i < all.size();) {
            std::size_t run = 1;
            while (i + run < all.size() && all[i + run] == all[i]) ++run;
            const auto pick = [&](int lo, int hi) { return range(lo, static_cast<int>(std::min<std::size_t>(run, static_cast<std::size_t>(hi)))); };
            int took = 1;
            const bool first_wrong = !i && wrong_ == 3;
            if (!all[i] && run >= 11 && !first_wrong && chance(0.8)) {
                took = pick(11, 138);
                steps.push_back({18, took - 11, 7});
            } else if (!all[i] && run >= 3 && !first_wrong && chance(0.8)) {
                took = pick(3, 10);
                steps.push_back({17, took - 3, 3});
            } else if ((i ? all[i - 1] == all[i] : wrong_ == 3 && !all[0]) && run >= 3 && (!i || chance(0.8))) {
                took = pick(3, 6);
                steps.push_back({16, took - 3, 2});
            } else {
                steps.push_back({all[i], 0, 0});
            }
            also(used, steps.back().symbol);
            i += static_cast<std::size_t>(took);
        }
        if (chance(0.3)) also(used, range(0, 18));
        while (used.size() < 2) also(used, range(0, 18));  // this one must be whole
        const std::vector<int> len = lengths_for(used, 19, 7);
        const std::vector<std::uint32_t> len_codes = codes(len);
        int sent = 19;
        while (sent > 4 && !len[static_cast<std::size_t>(kLengthOrder[sent - 1])]) --sent;
        if (chance(0.2)) sent = range(sent, 19);
        put(static_cast<std::uint32_t>(lits - 257), 5);
        put(static_cast<std::uint32_t>(dists - 1), 5);
        put(static_cast<std::uint32_t>(sent - 4), 4);
        for (int i = 0; i < sent; ++i) put(static_cast<std::uint32_t>(len[static_cast<std::size_t>(kLengthOrder[i])]), 3);
        for (const Step& s : steps) {
            put(len_codes[static_cast<std::size_t>(s.symbol)], len[static_cast<std::size_t>(s.symbol)]);
            put(static_cast<std::uint32_t>(s.extra), s.bits);
        }
    }

    std::mt19937_64 g_;
    Made m_;
    std::uint64_t hold_ = 0;
    int held_ = 0;
    int literals_ = 256, first_literal_ = 0, lengths_ = 0, dists_ = 0, spare_ = 0, wrong_ = 0;
    double matches_ = 0.5, deep_ = 0.5;
};

// ---- the second unpacker ----

enum class End { kDone, kWrong, kShort };  // the stream's end; no valid stream; the input ended before it

struct Unpacked {
    End end;
    Bytes plain;  // what came before the end, or before the mistake
};

namespace slow {

struct Short {};
struct Wrong {};

struct In {
    const Bytes& b;
    std::size_t bit = 0;
    int one() {
        if (bit >= b.size() * 8) throw Short{};
        const int v = b[bit >> 3] >> (bit & 7) & 1;
        ++bit;
        return v;
    }
    int bits(int n) {
        int v = 0;
        for (int i = 0; i < n; ++i) v |= one() << i;
        return v;
    }
};

struct Code {
    int count[16] = {};
    std::vector<int> symbols;
    // As the game's zlib takes a table: too many codes are wrong, too few
    // too, but for a single code of one bit; none at all is only wrong once
    // it is used (its code-length table then reads as zeros of one bit).
    Code(const int* lengths, int n, bool whole) {
        for (int i = 0; i < n; ++i) ++count[lengths[i]];
        const int none = count[0];
        count[0] = 0;
        if (none == n) {
            empty = true;
            return;
        }
        int left = 1, most = 0;
        for (int l = 1; l < 16; ++l) {
            left = left * 2 - count[l];
            if (left < 0) throw Wrong{};
            if (count[l]) most = l;
        }
        if (left > 0 && (whole || most != 1)) throw Wrong{};
        for (int l = 1; l < 16; ++l) {
            for (int i = 0; i < n; ++i) {
                if (lengths[i] == l) symbols.push_back(i);
            }
        }
    }
    bool empty = false;
    int read(In& in) const {
        int code = 0, first = 0, at = 0;
        for (int l = 1; l < 16; ++l) {
            code |= in.one();
            if (empty) throw Wrong{};
            if (code - count[l] < first) return symbols[static_cast<std::size_t>(at + code - first)];
            at += count[l];
            first = (first + count[l]) << 1;
            code <<= 1;
            if (symbols.size() == 1) throw Wrong{};  // the other bit of a single code
        }
        throw Wrong{};
    }
};

}  // namespace slow

inline Unpacked unpack_slowly(const Bytes& packed) {
    using namespace slow;
    Unpacked u{End::kDone, {}};
    Bytes& out = u.plain;
    In in{packed};
    try {
        const int cmf = in.bits(8), flags = in.bits(8);
        if ((cmf << 8 | flags) % 31 || (cmf & 15) != 8 || cmf >> 4 > 7 || flags & 0x20) throw Wrong{};
        for (bool last = false; !last;) {
            last = in.one() != 0;
            const int kind = in.bits(2);
            if (kind == 3) throw Wrong{};
            if (kind == 0) {
                in.bit = (in.bit + 7) & ~static_cast<std::size_t>(7);
                const int n = in.bits(16), not_n = in.bits(16);
                if ((n ^ 0xffff) != not_n) throw Wrong{};
                for (int i = 0; i < n; ++i) out.push_back(static_cast<std::uint8_t>(in.bits(8)));
                continue;
            }
            int lengths[320] = {}, lits = 288, dists = 32;
            if (kind == 1) {
                for (int i = 0; i < 288; ++i) lengths[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
                for (int i = 0; i < 32; ++i) lengths[288 + i] = 5;
            } else {
                lits = 257 + in.bits(5);
                dists = 1 + in.bits(5);
                const int sent = 4 + in.bits(4);
                if (lits > 286 || dists > 30) throw Wrong{};
                int len[19] = {};
                for (int i = 0; i < sent; ++i) len[kLengthOrder[i]] = in.bits(3);
                const Code c(len, 19, true);
                for (int i = 0; i < lits + dists;) {
                    const int s = c.empty ? (in.one(), 0) : c.read(in);
                    if (s < 16) {
                        lengths[i++] = s;
                        continue;
                    }
                    const int times = s == 16 ? 3 + in.bits(2) : s == 17 ? 3 + in.bits(3) : 11 + in.bits(7);
                    if ((s == 16 && !i) || i + times > lits + dists) throw Wrong{};
                    const int v = s == 16 ? lengths[i - 1] : 0;
                    for (int k = 0; k < times; ++k) lengths[i++] = v;
                }
            }
            const Code lit(lengths, lits, false), dist(lengths + lits, dists, false);
            for (;;) {
                const int s = lit.read(in);
                if (s < 256) {
                    out.push_back(static_cast<std::uint8_t>(s));
                    continue;
                }
                if (s == 256) break;
                if (s > 285) throw Wrong{};
                const int length = kLengthBase[s - 257] + in.bits(kLengthExtra[s - 257]), d = dist.read(in);
                if (d > 29) throw Wrong{};
                const std::size_t distance = static_cast<std::size_t>(kDistBase[d] + in.bits(kDistExtra[d]));
                if (distance > out.size()) throw Wrong{};
                for (int k = 0; k < length; ++k) out.push_back(out[out.size() - distance]);
            }
        }
        in.bit = (in.bit + 7) & ~static_cast<std::size_t>(7);
        std::uint32_t sum = 0;
        for (int i = 0; i < 4; ++i) sum = sum << 8 | static_cast<std::uint32_t>(in.bits(8));
        if (sum != adler(out)) throw Wrong{};
    } catch (Short) {
        u.end = End::kShort;
    } catch (Wrong) {
        u.end = End::kWrong;
    }
    return u;
}

// A stream made wrong somewhere: a few bits turned, bytes left out or put
// in, the end cut off, or its checksum changed.
inline Bytes broken(Bytes b, Maker& m) {
    if (b.empty()) return b;
    const int n = static_cast<int>(b.size());
    switch (m.range(0, 5)) {
    case 0: b.resize(static_cast<std::size_t>(m.range(0, n - 1))); break;
    case 1: b[static_cast<std::size_t>(m.range(std::max(0, n - 4), n - 1))] ^= static_cast<std::uint8_t>(1 << m.range(0, 7)); break;
    case 2: b.erase(b.begin() + m.range(0, n - 1)); break;
    case 3: b.insert(b.begin() + m.range(0, n - 1), static_cast<std::uint8_t>(m.range(0, 255))); break;
    case 4: b[static_cast<std::size_t>(m.range(0, std::min(n - 1, 80)))] ^= static_cast<std::uint8_t>(1 << m.range(0, 7)); break;  // a header, most likely
    default:
        for (int i = m.range(1, 3); i; --i) b[static_cast<std::size_t>(m.range(0, n - 1))] ^= static_cast<std::uint8_t>(1 << m.range(0, 7));
        break;
    }
    return b;
}

}  // namespace deflate_maker
