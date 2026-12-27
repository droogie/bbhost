// A hook's jump at a function's entry, written while the game's threads may be running it (tests/entry_jump_test.cpp).
//
// Most hooks are placed before the game starts, when the fourteen bytes of a jump to anywhere can simply be written. A
// plugin may place one while the game runs (Quake does, at its first camera), and then a thread may be anywhere: on its
// way in, or put to sleep by the system between two of the instructions the jump goes over - to run whatever has become
// of them when it wakes. No wait is long enough for that one.
//
// So only the first byte is changed. A function of the game's with a frame (nine in ten of those of 128 bytes or more)
// begins with a push, one byte long (55, push rbp), and sets its frame up next (48 89 e5, mov rbp, rsp): with e9 in the
// push's place, the four bytes after it are, as they stand, the distance of a jump - to an address a fixed way past each
// function (1.1 GB with the usual 48 89 e5 41), where nothing is. The jump to the hook goes there first (the gate), then
// the one byte. A thread that comes finds the function or the hook, never a part of each, and one that was past the push
// runs on in the bytes it was in: they are all still there.
// A second hook on the same function moves the gate's address on, in one store too - or that of the whole jump, where the
// first one is that (placed before the game ran): nothing behind it is touched, where the first hook's way back leads.
//
// Where the entry is another (or its gate's address is taken) the whole jump is written behind a jump to itself: a thread
// that comes meanwhile waits there, and one inside has a moment to be out. That leaves the one put to sleep right there,
// or just past a push.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <immintrin.h>

namespace entry_jump {

constexpr std::size_t kBytes = 14;  // jmp [rip+0] and the address behind it

// The jump from anywhere to anywhere.
inline void jump(std::uint8_t* p, std::uint64_t dest) {
    p[0] = 0xff;
    p[1] = 0x25;
    std::memset(p + 2, 0, 4);
    std::memcpy(p + 6, &dest, 8);
}

// Whether that jump is at `p`, and whether its address lies in one cache line there: one store changes it at once.
inline bool is_jump(const std::uint8_t* p) { return p[0] == 0xff && p[1] == 0x25 && !(p[2] | p[3] | p[4] | p[5]); }
constexpr bool in_one_line(std::uint64_t jump_at) { return ((jump_at + 6) & 63) <= 56; }

// Where the function at `at`, whose first bytes are `code`, leads once its first byte is e9 and nothing else is changed. 0
// unless that byte is an instruction of its own that a jump may replace (a push of rax to rdi; the hook's stub runs it),
// and where the address in the gate's jump would lie over two cache lines, which one store does not change at once.
inline std::uint64_t gate_of(const std::uint8_t* code, std::uint64_t at) {
    if ((code[0] & 0xf8) != 0x50) return 0;
    std::int32_t rel = 0;
    std::memcpy(&rel, code + 1, sizeof(rel));
    const std::uint64_t gate = at + 5 + static_cast<std::uint64_t>(static_cast<std::int64_t>(rel));
    return in_one_line(gate) ? gate : 0;
}

// Its first byte, the gate's jump being there: from here on a call goes through the gate.
inline void write_first_byte(std::uint8_t* code) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *static_cast<volatile std::uint8_t*>(code) = 0xe9;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

// Where a gate leads, and its leading elsewhere from now on.
inline std::uint64_t dest_of(const std::uint8_t* gate) {
    std::uint64_t dest = 0;
    std::memcpy(&dest, gate + 6, sizeof(dest));
    return dest;
}
inline void lead_to(std::uint8_t* gate, std::uint64_t dest) {
    using Eight [[gnu::may_alias, gnu::aligned(1)]] = std::uint64_t;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *reinterpret_cast<volatile Eight*>(gate + 6) = dest;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

// Two bytes of code in one store (at any address: a function's entry is 16-aligned).
inline void store_two(std::uint8_t* p, std::uint8_t a, std::uint8_t b) {
    using Two [[gnu::may_alias, gnu::aligned(1)]] = std::uint16_t;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *reinterpret_cast<volatile Two*>(p) = static_cast<std::uint16_t>(a | b << 8);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

// The first `n` (at least kBytes) bytes at `p`, writable and executable: the whole jump to `dest`, traps behind it.
inline void write_whole(std::uint8_t* p, std::size_t n, std::uint64_t dest) {
    store_two(p, 0xeb, 0xfe);  // jmp to itself
    for (int i = 0; i < 64; ++i) _mm_pause();
    std::memset(p + 2, 0, 4);
    std::memcpy(p + 6, &dest, 8);
    std::memset(p + kBytes, 0xcc, n - kBytes);
    store_two(p, 0xff, 0x25);  // jmp [rip+0]
}

}  // namespace entry_jump
