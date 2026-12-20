#pragma once
// The highest of a draw's 16-bit indices (render.cpp draw_last_vertex): its
// last vertex, where the read of a vertex record running on into a home whose
// bytes may differ stops. Read once a draw, for every such draw - on a Steam
// Deck at 30 fps 0.08-0.19 ms of the command processor a flip, nearly all of it
// the loop's own line: built for the baseline x86-64 a release targets, the
// compiler widened each index to 32 bits and took the unsigned maximum by a
// signed compare and a blend, four indices a step, one step after another.
// Here the indices keep their 16 bits and their top bit flipped, so the signed
// maximum of eight at once (SSE2's pmaxsw) orders them as unsigned, with four
// maxima running side by side; the top bit flipped back at the end. Exactly the
// loop's answer for every count and alignment (tests/index_max_test.cpp).

#include <cstdint>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define INDEX_MAX_SSE2 1
#endif

#ifdef INDEX_MAX_MUTANTS
extern int g_index_max_mutant;
#define INDEX_MAX_MUTANT(n) (g_index_max_mutant == (n))
#else
#define INDEX_MAX_MUTANT(n) false
#endif

namespace index_max {

// The largest of p[0..n) (0 for none): the plain loop.
inline std::uint32_t u16_loop(const std::uint16_t* p, std::uint32_t n) {
    std::uint32_t hi = 0;
    for (std::uint32_t i = 0; i < n; ++i) hi = p[i] > hi ? p[i] : hi;
    return hi;
}

// The same, 32 indices a step.
inline std::uint32_t u16(const std::uint16_t* p, std::uint32_t n) {
    std::uint32_t hi = 0, i = 0;
#ifdef INDEX_MAX_SSE2
    if (n >= 32) {
        const __m128i flip = _mm_set1_epi16(static_cast<short>(0x8000));
        // (Flipped, the smallest index - 0 - is the smallest signed value: each maximum starts there.)
        const __m128i none = INDEX_MAX_MUTANT(1) ? _mm_setzero_si128() : flip;
        __m128i m0 = none, m1 = none, m2 = none, m3 = none;
        const auto at = [&](std::uint32_t k) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + k));
            return INDEX_MAX_MUTANT(2) ? v : _mm_xor_si128(v, flip);
        };
        for (; i + 32 <= n; i += 32) {
            m0 = _mm_max_epi16(m0, at(i));
            m1 = _mm_max_epi16(m1, at(i + 8));
            m2 = _mm_max_epi16(m2, at(i + 16));
            if (!INDEX_MAX_MUTANT(3)) m3 = _mm_max_epi16(m3, at(i + 24));
        }
        m0 = _mm_max_epi16(_mm_max_epi16(m0, m1), _mm_max_epi16(m2, m3));
        m0 = _mm_max_epi16(m0, _mm_shuffle_epi32(m0, _MM_SHUFFLE(1, 0, 3, 2)));
        if (!INDEX_MAX_MUTANT(4)) m0 = _mm_max_epi16(m0, _mm_shuffle_epi32(m0, _MM_SHUFFLE(2, 3, 0, 1)));
        m0 = _mm_max_epi16(m0, _mm_shufflelo_epi16(m0, _MM_SHUFFLE(2, 3, 0, 1)));
        hi = static_cast<std::uint32_t>(_mm_extract_epi16(m0, 0)) ^ 0x8000u;
    }
#endif
    if (INDEX_MAX_MUTANT(5)) return hi;  // (the indices after the last whole step left out)
    for (; i < n; ++i) hi = p[i] > hi ? p[i] : hi;
    return hi;
}

}  // namespace index_max
