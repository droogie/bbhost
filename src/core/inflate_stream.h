// A zlib stream (RFC 1950 around RFC 1951's deflate) unpacked into one stretch
// of memory, from input that comes in pieces: what the game's packed files are
// (decomp/files/unpack.cpp).
//
// A loading screen is mostly this: entering Central Yharnam unpacks 1.5 GB
// from 3,500 files. What makes it quick against the zlib of the game's time:
// 64 bits of input at once, tables whose entries already hold a literal or a
// match's base and its extra bits, up to four literals between two loads of
// input, matches copied 16 bytes at a time - and no window: the whole output
// lies in one piece, so a match is copied from where it was written.
//
// Nothing here touches the host's thread state (no thread-locals, locks or
// allocation), so a leaf on one of the game's threads may call it.
#pragma once

#include <cstddef>
#include <cstdint>

namespace inflate_stream {

enum class Status : std::uint32_t {
    kMore,  // the input holds no further whole symbol, block header or checksum: what is left of it comes again, with more behind it
    kFull,  // the output is full and the stream goes on
    kEnd,   // the stream has ended and its checksum fits
    kBad,   // this is no valid stream (it stays so); the input is taken up to the mistake, to the byte zlib would stop at
};

// The most input a kMore leaves: a block header with its code lengths.
constexpr std::size_t kMostLeft = 320;

constexpr int kLitBits = 10, kDistBits = 8;            // the first look-up's bits
constexpr int kLitEntries = 1334, kDistEntries = 402;  // with every second look-up's table the codes can ask for (zlib's examples/enough.c)

struct State {
    std::uint32_t mode;
    std::uint32_t last;            // the block at hand is the stream's last
    std::uint32_t bits, count;     // bits of a byte already taken: at most 7
    std::uint32_t stored;          // bytes of a stored block still to come
    std::uint32_t match, distance; // the rest of a match the output's end has cut
    std::uint32_t adler;           // the checksum of what is written
    std::uint32_t lit[kLitEntries];
    std::uint32_t dist[kDistEntries];
};

void begin(State* s);

// Unpacks from [*in, in_end) to [*out, out_end) and moves both on. `start` is
// the first byte of the stream's output; *out is where the last call left it.
// What lies behind it, up to out_end, may have been written over.
Status run(State* s, const std::uint8_t** in, const std::uint8_t* in_end, const std::uint8_t* start, std::uint8_t** out, std::uint8_t* out_end);

// RFC 1950's checksum of `n` more bytes.
std::uint32_t adler32(std::uint32_t sum, const std::uint8_t* p, std::size_t n);

// For the tests: 0 picks by the processor, 1 takes the plain loop.
void use_plain_loop(bool plain);

}  // namespace inflate_stream
