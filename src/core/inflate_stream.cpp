// See inflate_stream.h.
#include "core/inflate_stream.h"

#include <bit>
#include <cstring>
#include <immintrin.h>

#ifdef INFLATE_STREAM_MUTANTS
extern int g_inflate_stream_mutant;  // tests/inflate_stream_test.cpp plants one mistake at a time
#define MUTANT(n) (g_inflate_stream_mutant == (n))
#else
#define MUTANT(n) false
#endif

namespace inflate_stream {
namespace {

enum Mode : std::uint32_t { kHeader, kBlock, kStored, kSymbols, kTrailer, kDone, kWrong };

// A table's entry. A literal: kLiteral, its byte in bits 16-23, its code's
// length in bits 0-7. A match's length or distance: the base in bits 16-30,
// the code's length in bits 8-11, code and extra bits together in bits 0-7.
// Else kOther: the end of the block, a second look-up (its table's start in
// bits 16-30, its bits in 8-11; the first look-up's in 0-7), or, with neither
// flag, a code no symbol has.
constexpr std::uint32_t kLiteral = 0x80000000u, kOther = 0x8000u, kSecond = 0x4000u, kBlockEnd = 0x2000u;

constexpr std::uint32_t literal(std::uint32_t byte) { return kLiteral | byte << 16; }
constexpr std::uint32_t based(std::uint32_t base, std::uint32_t extra) { return base << 16 | extra; }

struct Symbols {
    std::uint32_t lit[288]{}, dist[32]{}, len[19]{};
    constexpr Symbols() {
        for (std::uint32_t i = 0; i < 256; ++i) lit[i] = literal(i);
        lit[256] = kOther | kBlockEnd;
        std::uint32_t base = 3;
        for (std::uint32_t i = 0; i < 28; ++i) {
            const std::uint32_t extra = i < 8 ? 0 : i / 4 - 1;
            lit[257 + i] = based(base, extra);
            base += 1u << extra;
        }
        lit[285] = based(258, 0);
        lit[286] = lit[287] = kOther;  // in the fixed code, never in a stream
        base = 1;
        for (std::uint32_t i = 0; i < 30; ++i) {
            const std::uint32_t extra = i < 4 ? 0 : i / 2 - 1;
            dist[i] = based(base, extra);
            base += 1u << extra;
        }
        dist[30] = dist[31] = kOther;
        for (std::uint32_t i = 0; i < 19; ++i) len[i] = based(i, 0);
    }
};
constexpr Symbols kSymbolsOf;

// The table entry of a symbol whose code has `length` bits left to take.
constexpr std::uint32_t entry_of(std::uint32_t symbol, std::uint32_t length) {
    return symbol & (kLiteral | kOther) ? symbol + length : symbol + (length << 8 | length);
}

// The next code of the same length, codes being read from the lowest bit on:
// counting up in the reversed bits.
inline std::uint32_t next_code(std::uint32_t code, std::uint32_t length) {
    std::uint32_t bit = 1u << (length - 1);
    while (code & bit) bit >>= 1;
    return bit ? (code & (bit - 1)) + bit : 0;
}

// The look-up table of a code given by its symbols' code lengths. False when
// the lengths make no code: more codes than there is room for, or room left
// over - but for a single code of one bit, which a block with one distance
// has. No code at all is taken as the game's zlib takes it: wrong once a bit
// of it is read, or, for the code that must be whole, its first symbol.
bool make_table(std::uint32_t* table, int main_bits, const std::uint8_t* lengths, int n, const std::uint32_t* symbols, bool may_be_short) {
    std::uint16_t count[16] = {}, first[17], sorted[288];
    for (int i = 0; i < n; ++i) ++count[lengths[i]];
    int most = 15;
    while (most && !count[most]) --most;
    const std::uint32_t size = 1u << main_bits;
    if (!most) {
        for (std::uint32_t i = 0; i < size; ++i) table[i] = entry_of(may_be_short ? kOther : symbols[0], 1);
        return true;
    }
    int left = 1;
    for (int l = 1; l <= 15; ++l) {
        left = left * 2 - count[l];
        if (left < 0 && !MUTANT(1)) return false;
    }
    if (left > 0 && (!may_be_short || (most != 1 && !MUTANT(2)))) return false;
    first[1] = 0;
    for (int l = 1; l < 16; ++l) first[l + 1] = static_cast<std::uint16_t>(first[l] + count[l]);
    for (int i = 0; i < n; ++i) {
        if (lengths[i]) sorted[first[lengths[i]]++] = static_cast<std::uint16_t>(i);
    }
    const std::uint16_t* sym = sorted;
    std::uint32_t code = 0;
    if (left > 0) {  // the one short code
        for (std::uint32_t i = 0; i < size; i += 2) {
            table[i] = entry_of(symbols[*sym], 1);
            table[i + 1] = entry_of(kOther, 1);
        }
        return true;
    }
    // The table as if it had `l` bits, doubled for each further length: a
    // code's entries differ only in the bits behind it.
    std::uint32_t filled = 1;
    int l = 1;
    for (; l <= main_bits; ++l) {
        if (l > 1 || filled < 2) {
            // (a table of l bits holds that of l - 1 twice)
            if (l > 1) std::memcpy(table + filled, table, filled * sizeof *table);
            filled = 1u << l;
        }
        for (int k = count[l]; k; --k) {
            table[code] = entry_of(symbols[*sym++], static_cast<std::uint32_t>(l));
            code = next_code(code, static_cast<std::uint32_t>(l));
        }
    }
    if (l > most) return true;
    // Longer codes: behind each first look-up they share a table of its own.
    std::uint32_t at = size, sub_start = 0, sub_bits = 0, prefix = ~0u;
    for (; l <= most; ++l) {
        for (int k = count[l]; k; --k) {
            if ((code & (size - 1)) != prefix) {
                prefix = code & (size - 1);
                sub_start = at;
                sub_bits = static_cast<std::uint32_t>(l - main_bits);
                int room = (1 << sub_bits) - k;
                for (int m = l; room > 0 && m < most;) {
                    ++m;
                    ++sub_bits;
                    room = room * 2 - (MUTANT(3) ? 0 : count[m]);
                }
                at += 1u << sub_bits;
                table[prefix] = kOther | kSecond | sub_start << 16 | sub_bits << 8 | static_cast<std::uint32_t>(main_bits);
            }
            const std::uint32_t drop = static_cast<std::uint32_t>(l - main_bits), e = entry_of(symbols[*sym++], drop);
            for (std::uint32_t i = code >> main_bits; i < 1u << sub_bits; i += 1u << drop) table[sub_start + i] = e;
            code = next_code(code, static_cast<std::uint32_t>(l));
        }
    }
    return true;
}

inline std::uint64_t load64(const std::uint8_t* p) {
    std::uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
inline void copy8(std::uint8_t* to, const std::uint8_t* from) { std::memcpy(to, from, 8); }
inline void copy16(std::uint8_t* to, const std::uint8_t* from) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(to), _mm_loadu_si128(reinterpret_cast<const __m128i*>(from)));
}

// Where a run stands: `in` is the first byte not yet in `bits`, whose lowest
// `count` bits are the next ones.
struct Cursor {
    const std::uint8_t* in;
    std::uint8_t* out;
    std::uint64_t bits;
    std::uint32_t count;
};

enum Why { kRoom, kEndOfBlock, kWrongCode };

// What one round of the quick loop may read and write past its pointers.
constexpr std::ptrdiff_t kInRoom = 32, kOutRoom = 4 + 258 + 16;
#ifdef INFLATE_STREAM_MUTANTS
inline std::ptrdiff_t in_room() { return MUTANT(4) ? 1 : kInRoom; }
inline std::ptrdiff_t out_room() { return MUTANT(5) ? 2 : kOutRoom; }
#else
constexpr std::ptrdiff_t in_room() { return kInRoom; }
constexpr std::ptrdiff_t out_room() { return kOutRoom; }
#endif

// The quick loop: whole symbols while there is room for the longest on both
// sides. `bits` may hold more than `count` says (the same bits come again with
// the next load); of `count` only the low byte counts, so that a whole entry
// can be taken off it.
__attribute__((always_inline)) inline Why quick(const State& s, Cursor& c, const std::uint8_t* in_stop, const std::uint8_t* start,
                                                std::uint8_t* out_stop) {
    const std::uint32_t *const lit = s.lit, *const dst = s.dist;
    const std::uint8_t* in = c.in;
    std::uint8_t* out = c.out;
    std::uint64_t bits = c.bits, was;
    std::uint32_t n = c.count, e;
    Why why = kRoom;
    constexpr std::uint64_t kLitMask = (1u << kLitBits) - 1, kDistMask = (1u << kDistBits) - 1;
    const auto load = [&] {  // to 56 bits or more
        bits |= load64(in) << (n & 63);
        in += 7 - ((n >> 3) & 7);
        n |= 56;
    };
    const auto take = [&] {
        was = bits;
        bits >>= e & 63;
        n -= e;
    };
    const auto value = [&] { return (e >> 16) + static_cast<std::uint32_t>((was & ((1ull << (e & 63)) - 1)) >> ((e >> 8) & 63)); };
    load();
    e = lit[bits & kLitMask];
    do {
        take();
        if (e & kLiteral) {  // of up to kLitBits bits each: four of them and the next look-up fit in one load
            *out++ = static_cast<std::uint8_t>(e >> 16);
            e = lit[bits & kLitMask];
            take();
            if (e & kLiteral) {
                *out++ = static_cast<std::uint8_t>(e >> 16);
                e = lit[bits & kLitMask];
                take();
                if (e & kLiteral) {
                    *out++ = static_cast<std::uint8_t>(e >> 16);
                    e = lit[bits & kLitMask];
                    take();
                    if (e & kLiteral) {
                        *out++ = static_cast<std::uint8_t>(e >> 16);
                        e = lit[bits & kLitMask];
                        load();
                        continue;
                    }
                }
            }
        }
        if (e & kOther) [[unlikely]] {
            if (e & kSecond) {
                load();
                e = lit[(e >> 16) + (bits & ((1u << ((e >> 8) & 15)) - 1))];
                take();
                if (e & kLiteral) {
                    *out++ = static_cast<std::uint8_t>(e >> 16);
                    e = lit[bits & kLitMask];
                    load();
                    continue;
                }
            }
            if (e & kOther) {
                why = e & kBlockEnd ? kEndOfBlock : kWrongCode;
                break;
            }
        }
        const std::uint32_t length = value();
        e = dst[bits & kDistMask];
        load();
        if (e & kSecond) [[unlikely]] {
            take();
            e = dst[(e >> 16) + (bits & ((1u << ((e >> 8) & 15)) - 1))];
        }
        take();
        if (e & kOther) [[unlikely]] {
            why = kWrongCode;
            break;
        }
        const std::uint32_t distance = value();
        if (distance > static_cast<std::size_t>(out - start) + (MUTANT(6) ? 1 : 0)) [[unlikely]] {
            why = kWrongCode;
            break;
        }
        const std::uint8_t* from = out - distance;
        std::uint8_t* to = out;
        out += length;
        if (distance >= (MUTANT(7) ? 15 : 16)) {
            do {
                copy16(to, from);
                to += 16;
                from += 16;
            } while (to < out);
        } else if (distance >= (MUTANT(8) ? 7 : 8)) {
            do {
                copy8(to, from);
                to += 8;
                from += 8;
            } while (to < out);
        } else if (distance == 1) {
            const __m128i v = _mm_set1_epi8(static_cast<char>(*from));
            do {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(to), v);
                to += 16;
            } while (to < out);
        } else {  // `distance` right bytes at a time
            do {
                copy8(to, from);
                to += distance;
                from += distance;
            } while (to < out);
        }
        e = lit[bits & kLitMask];
        load();
    } while (in < in_stop && out < out_stop);
    n &= 63;
    c = {in, out, bits & ((1ull << n) - 1), n};
    return why;
}

Why quick_plain(const State& s, Cursor& c, const std::uint8_t* in_stop, const std::uint8_t* start, std::uint8_t* out_stop) {
    return quick(s, c, in_stop, start, out_stop);
}
// The same with shifts by any register that leave the flags alone.
__attribute__((target("bmi,bmi2"))) Why quick_bmi2(const State& s, Cursor& c, const std::uint8_t* in_stop, const std::uint8_t* start,
                                                   std::uint8_t* out_stop) {
    return quick(s, c, in_stop, start, out_stop);
}
bool g_bmi2 = __builtin_cpu_supports("bmi2") != 0;

// Byte by byte, to 56 bits or the input's end.
inline void fill(Cursor& c, const std::uint8_t* in_end) {
    while (c.count < 56 && c.in < in_end) {
        c.bits |= static_cast<std::uint64_t>(*c.in++) << c.count;
        c.count += 8;
    }
}
inline void drop(Cursor& c, std::uint32_t n) {
    c.bits >>= n;
    c.count -= n;
}

// A look-up among the bits at hand: false when they are too few for it.
inline bool look_up(const std::uint32_t* table, int main_bits, Cursor& c, std::uint32_t* entry) {
    std::uint32_t e = table[c.bits & ((1u << main_bits) - 1)];
    if (e & kSecond && !(e & kLiteral)) {
        if (c.count < static_cast<std::uint32_t>(main_bits)) return false;
        drop(c, static_cast<std::uint32_t>(main_bits));
        e = table[(e >> 16) + (c.bits & ((1u << ((e >> 8) & 15)) - 1))];
    }
    if (c.count < (e & 63)) return false;
    *entry = e;
    return true;
}
inline std::uint32_t value(Cursor& c, std::uint32_t e) {
    const std::uint32_t v = (e >> 16) + static_cast<std::uint32_t>((c.bits & ((1ull << (e & 63)) - 1)) >> ((e >> 8) & 63));
    drop(c, e & 63);
    return v;
}

// A block's header, and its tables: 1 made, 0 more input wanted, -1 wrong.
int block_header(State& s, Cursor& c, const std::uint8_t* in_end) {
    fill(c, in_end);
    if (c.count < 3) return 0;
    s.last = c.bits & 1;
    const std::uint32_t type = c.bits >> 1 & 3;
    drop(c, 3);
    if (type == 0) {
        drop(c, c.count & 7);
        fill(c, in_end);
        if (c.count < 32) return 0;
        const std::uint32_t n = c.bits & 0xffff, check = c.bits >> 16 & 0xffff;
        drop(c, 32);
        if ((n ^ 0xffff) != check && !MUTANT(9)) return -1;
        s.stored = n;
        s.mode = kStored;
        return 1;
    }
    if (type == 3) return -1;
    std::uint8_t lengths[320 + 138];  // (a repeat may run past the last; caught below)
    int lits = 288, dists = 32;
    if (type == 1) {
        std::memset(lengths, 8, 144);
        std::memset(lengths + 144, 9, 112);
        std::memset(lengths + 256, 7, 24);
        std::memset(lengths + 280, 8, 8);
        std::memset(lengths + 288, 5, 32);
    } else {
        if (c.count < 14) return 0;
        lits = 257 + (c.bits & 31);
        dists = 1 + (c.bits >> 5 & 31);
        const int codes = 4 + (c.bits >> 10 & 15);
        drop(c, 14);
        if ((lits > 286 || dists > 30) && !MUTANT(10)) return -1;
        static constexpr std::uint8_t kOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
        std::uint8_t of[19] = {};
        for (int i = 0; i < codes; ++i) {
            if (c.count < 3) {
                fill(c, in_end);
                if (c.count < 3) return 0;
            }
            of[kOrder[i]] = c.bits & 7;
            drop(c, 3);
        }
        std::uint32_t table[1 << 7];
        if (!make_table(table, 7, of, 19, kSymbolsOf.len, false)) return -1;
        for (int i = 0; i < lits + dists;) {
            if (c.count < 14) fill(c, in_end);
            const std::uint32_t e = table[c.bits & 127], sym = e >> 16;
            if (c.count < (e & 63)) return 0;
            if (sym < 16) {
                drop(c, e & 63);
                lengths[i++] = static_cast<std::uint8_t>(sym);
                continue;
            }
            const std::uint32_t extra = sym == 16 ? 2 : sym == 17 ? 3 : 7;
            if (c.count < (e & 63) + extra) return 0;
            drop(c, e & 63);
            const int times = static_cast<int>((sym == 18 ? 11 : 3) + (c.bits & ((1u << extra) - 1)));
            drop(c, extra);
            if (sym == 16 && !i && !MUTANT(11)) return -1;
            if (i + times > lits + dists) return -1;
            std::memset(lengths + i, sym == 16 && i ? lengths[i - 1] : 0, static_cast<std::size_t>(times));
            i += times;
        }
    }
    if (!make_table(s.lit, kLitBits, lengths, lits, kSymbolsOf.lit, true)) return -1;
    if (!make_table(s.dist, kDistBits, lengths + lits, dists, kSymbolsOf.dist, true)) return -1;
    s.mode = kSymbols;
    return 1;
}

}  // namespace

void use_plain_loop(bool plain) { g_bmi2 = !plain && __builtin_cpu_supports("bmi2"); }

std::uint32_t adler32(std::uint32_t sum, const std::uint8_t* p, std::size_t n) {
    std::uint32_t a = sum & 0xffff, b = sum >> 16;
    const __m128i zero = _mm_setzero_si128();
    while (n >= 32) {
        const std::size_t most = MUTANT(12) ? 5552 * 4 / 32 : 5552 / 32;  // before `b` can pass 32 bits
        std::size_t blocks = n / 32 < most ? n / 32 : most;
        n -= blocks * 32;
        // Per 32 bytes: a += their sum; b += 32 a (before them) + 32 p[0] + 31 p[1] ... The weights by 16-bit columns, to be taken at the end.
        b += a * static_cast<std::uint32_t>(blocks * 32);
        __m128i va = zero, vb = zero, c0 = zero, c1 = zero, c2 = zero, c3 = zero;
        do {
            const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), y = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
            p += 32;
            vb = _mm_add_epi32(vb, va);
            va = _mm_add_epi32(va, _mm_add_epi32(_mm_sad_epu8(x, zero), _mm_sad_epu8(y, zero)));
            c0 = _mm_add_epi16(c0, _mm_unpacklo_epi8(x, zero));
            c1 = _mm_add_epi16(c1, _mm_unpackhi_epi8(x, zero));
            c2 = _mm_add_epi16(c2, _mm_unpacklo_epi8(y, zero));
            c3 = _mm_add_epi16(c3, _mm_unpackhi_epi8(y, zero));
        } while (--blocks);
        // (173 blocks of bytes keep a column below 65,536; madd takes them signed, so in two halves)
        const auto weigh = [&](__m128i col, __m128i w) {
            const __m128i low = _mm_and_si128(col, _mm_set1_epi16(0x7fff)), high = _mm_srli_epi16(col, 15);
            return _mm_add_epi32(_mm_madd_epi16(low, w), _mm_slli_epi32(_mm_madd_epi16(high, w), 15));
        };
        vb = _mm_slli_epi32(vb, 5);
        vb = _mm_add_epi32(vb, weigh(c0, _mm_setr_epi16(32, 31, 30, 29, 28, 27, 26, 25)));
        vb = _mm_add_epi32(vb, weigh(c1, _mm_setr_epi16(24, 23, 22, 21, 20, 19, 18, 17)));
        vb = _mm_add_epi32(vb, weigh(c2, _mm_setr_epi16(16, 15, 14, 13, 12, 11, 10, 9)));
        vb = _mm_add_epi32(vb, weigh(c3, _mm_setr_epi16(8, 7, 6, 5, 4, 3, 2, 1)));
        const auto all = [](__m128i v) {
            v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4e));
            return static_cast<std::uint32_t>(_mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32(v, 0xb1))));
        };
        a = (a + all(va)) % 65521;
        b = (b + all(vb)) % 65521;
    }
    for (; n; --n) {
        a += *p++;
        b += a;
    }
    a %= 65521;
    return b % 65521 << 16 | a;
}

void begin(State* s) { std::memset(s, 0, offsetof(State, lit)), s->adler = 1; }

Status run(State* st, const std::uint8_t** in, const std::uint8_t* in_end, const std::uint8_t* start, std::uint8_t** out_at, std::uint8_t* out_end) {
    State& s = *st;
    Cursor c{*in, *out_at, s.bits, s.count};
    const std::uint8_t* summed = c.out;
    Status status = Status::kMore;
    for (bool on = true; on;) {
        on = false;  // each case says when to go on
        switch (s.mode) {
        case kHeader: {
            fill(c, in_end);
            if (c.count < 16) break;
            const std::uint32_t cmf = c.bits & 0xff, flags = c.bits >> 8 & 0xff;
            drop(c, 16);
            on = true;
            s.mode = ((cmf << 8 | flags) % 31 && !MUTANT(13)) || (cmf & 15) != 8 || cmf >> 4 > 7 || flags & 0x20 ? kWrong : kBlock;
            break;
        }
        case kBlock: {
            Cursor t = c;
            const int r = block_header(s, t, in_end);
            if (!r) break;
            c = t;
            on = true;
            if (r < 0) s.mode = kWrong;
            break;
        }
        case kStored: {
            // The bytes already in the bits come first, then straight from the input.
            while (c.count >= 8 && s.stored && c.out < out_end) {
                *c.out++ = static_cast<std::uint8_t>(c.bits);
                drop(c, 8);
                --s.stored;
            }
            std::size_t n = s.stored;
            if (n > static_cast<std::size_t>(out_end - c.out)) n = static_cast<std::size_t>(out_end - c.out);
            if (c.count < 8 && n > static_cast<std::size_t>(in_end - c.in)) n = static_cast<std::size_t>(in_end - c.in);
            if (c.count < 8 && n) {
                std::memcpy(c.out, c.in, n);
                c.in += n;
                c.out += n;
                s.stored -= static_cast<std::uint32_t>(n);
            }
            if (!s.stored) {
                s.mode = s.last ? kTrailer : kBlock;
                on = true;
            } else if (c.out == out_end) {
                status = Status::kFull;
            }
            break;
        }
        case kSymbols: {
            if (s.match) {  // the rest of one the last output's end had cut
                while (s.match && c.out < out_end && !MUTANT(14)) {
                    *c.out = *(c.out - s.distance);
                    ++c.out;
                    --s.match;
                }
                if (MUTANT(14)) s.match = 0;
                if (s.match) {
                    status = Status::kFull;
                    break;
                }
            }
            if (in_end - c.in > in_room() && out_end - c.out > out_room()) {
                const std::uint8_t* const in_stop = in_end - in_room();
                std::uint8_t* const out_stop = out_end - out_room();
                const Why why = g_bmi2 ? quick_bmi2(s, c, in_stop, start, out_stop) : quick_plain(s, c, in_stop, start, out_stop);
                if (why != kRoom) {
                    s.mode = why == kWrongCode ? kWrong : s.last ? kTrailer : kBlock;
                    on = true;
                    break;
                }
            }
            // One symbol, with every bit and byte counted.
            fill(c, in_end);
            Cursor t = c;
            std::uint32_t e;
            if (!look_up(s.lit, kLitBits, t, &e)) break;
            if (e & kLiteral) {
                if (t.out == out_end) {
                    status = Status::kFull;
                    break;
                }
                drop(t, e & 63);
                *t.out++ = static_cast<std::uint8_t>(e >> 16);
                c = t;
                on = true;
                break;
            }
            if (e & kOther) {
                drop(t, e & 63);
                c = t;
                s.mode = !(e & kBlockEnd) ? kWrong : s.last ? kTrailer : kBlock;
                on = true;
                break;
            }
            std::uint32_t length = value(t, e);
            if (!look_up(s.dist, kDistBits, t, &e)) break;
            const std::uint32_t distance = value(t, e);
            if (e & kOther || distance > static_cast<std::size_t>(t.out - start) + (MUTANT(15) ? 1 : 0)) {
                c = t;
                s.mode = kWrong;
                on = true;
                break;
            }
            if (t.out == out_end) {
                status = Status::kFull;
                break;
            }
            for (; length && t.out < out_end; --length, ++t.out) *t.out = *(t.out - distance);
            s.match = length;
            s.distance = distance;
            c = t;
            on = true;
            break;
        }
        case kTrailer: {
            Cursor t = c;
            drop(t, t.count & 7);
            fill(t, in_end);
            if (t.count < 32) break;
            const std::uint32_t sum = __builtin_bswap32(static_cast<std::uint32_t>(t.bits));
            drop(t, 32);
            c = t;
            s.adler = adler32(s.adler, summed, static_cast<std::size_t>(c.out - summed));
            summed = c.out;
            s.mode = s.adler == sum || MUTANT(16) ? kDone : kWrong;
            on = true;
            break;
        }
        case kDone: status = Status::kEnd; break;
        default: status = Status::kBad; break;
        }
    }
    s.adler = adler32(s.adler, summed, static_cast<std::size_t>(c.out - summed));
    // Whole bytes go back: they come again with the next input.
    if (!MUTANT(17)) c.in -= c.count >> 3;
    s.count = c.count & 7;
    s.bits = static_cast<std::uint32_t>(c.bits & ((1u << s.count) - 1));
    *in = c.in;
    *out_at = c.out;
    return status;
}

}  // namespace inflate_stream
