// Code of the game's changed while its threads may be running it: each aligned word of eight bytes in one store, so that
// none of them meets half of a change (engine/patch_manifest.cpp's live patches, host/plugins.cpp's api_patch).
//
// tests/code_store_test.cpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace code_store {

inline bool in_one_word(const std::uint8_t* p, std::size_t n) {
    const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(p);
    return n && n <= 8 && (a & ~std::uintptr_t{7}) == ((a + n - 1) & ~std::uintptr_t{7});
}

// One compare-and-swap of the aligned 8-byte word holding [p, p + n): no thread sees half of it. The word's other bytes
// are whatever is there.
inline void word(std::uint8_t* p, const std::uint8_t* bytes, std::size_t n) {
    using Eight [[gnu::may_alias]] = std::uint64_t;
    auto* const at = reinterpret_cast<Eight*>(reinterpret_cast<std::uintptr_t>(p) & ~std::uintptr_t{7});
    const std::size_t k = static_cast<std::size_t>(p - reinterpret_cast<std::uint8_t*>(at));
    Eight was = __atomic_load_n(at, __ATOMIC_ACQUIRE), now;
    do {
        now = was;
        std::memcpy(reinterpret_cast<std::uint8_t*>(&now) + k, bytes, n);
    } while (!__atomic_compare_exchange_n(at, &was, now, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE));
}

// [p, p + n) one aligned word at a time, the last first: a thread sees each word old or new.
inline void words(std::uint8_t* p, const std::uint8_t* bytes, std::size_t n) {
    const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(p);
    for (std::size_t end = n; end;) {
        const std::uintptr_t at = (a + end - 1) & ~std::uintptr_t{7};
        const std::size_t begin = at > a ? static_cast<std::size_t>(at - a) : 0;
        word(p + begin, bytes + begin, end - begin);
        end = begin;
    }
}

// An opcode a hook starts with (jmp, call, nop, ret, int3): the site starts an instruction, where a thread can arrive.
constexpr bool starts_insn(std::uint8_t b) { return b == 0xe9 || b == 0xe8 || b == 0xeb || b == 0x90 || b == 0xc3 || b == 0xcc; }

// The `n` bytes at `p` made `bytes`, the page open for it. `code`: instructions, not a value.
inline void write(std::uint8_t* p, const std::uint8_t* bytes, std::size_t n, bool code) {
    if (in_one_word(p, n)) {
        word(p, bytes, n);
    } else if (code && n > 2 && in_one_word(p, 2) && (starts_insn(p[0]) || starts_insn(bytes[0]))) {
        // jmp $ while the rest goes in: a thread arriving waits on it.
        static constexpr std::uint8_t kSelf[2] = {0xeb, 0xfe};
        word(p, kSelf, 2);
        words(p + 2, bytes + 2, n - 2);
        word(p, bytes, 2);
    } else {
        words(p, bytes, n);
    }
}

}  // namespace code_store
