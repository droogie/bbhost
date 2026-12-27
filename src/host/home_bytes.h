#pragma once

// What a constant buffer's home (host/gxvk_homes.h) holds, for the CPU to read (host/home_bytes.cpp).
//
// A home is the GPU's: the buffer's first bytes and every copy-back go into it as the command processor's walk comes to them,
// and nothing here can read them there. What decides which runs of a mesh a draw gives the GPU (host/mesh_runs.h) are numbers
// from those buffers. So the walk puts them here too, as it goes.
//
// The pool's threads work a draw out ahead of the walk: what a home holds then is not yet what it holds at the draw's place
// when a copy-back lies between the two. Every change moves the home's number, a reader gets the number with the bytes, and
// the walk asks for it again when it comes to the draw (holds()). Another number, and the draw goes to the GPU whole.
//
// One writer at a time, the command processor or who holds its lock; readers on any thread, without one. The number is odd
// while the bytes change, and they are atomic words, so a reader that finds the same even number before and after has what
// one change left. The words' memory goes from home to home and is never given back: a reader late with an old home's words
// reads another's, and finds the number moved.
//
// Most homes nobody asks for, and some change with every picture. A change's bytes are taken for a home a draw has asked
// for, for its first few changes (a level's pieces are placed once, before the first draw of them), and after a pause;
// otherwise only the number moves, and the bytes count as not known until the next change that is taken.
#include <atomic>
#include <cstdint>
#include <string>

namespace home_bytes {

constexpr std::uint32_t kMost = 4096;     // bytes: of a larger home nothing is kept
constexpr std::uint32_t kFirst = 8;       // changes taken whether or not a draw has asked
constexpr std::uint64_t kPause = 2;       // ... and one this many flips after the one before

struct Kept {
    std::atomic<std::uint32_t> number{0};  // moves by two with every change; odd: one is being made
    std::atomic<std::uint32_t> dwords{0};  // held in `words`; 0: not known
    std::atomic<std::atomic<std::uint32_t>*> words{nullptr};
    std::atomic<bool> wanted{false};       // a draw has asked
    std::atomic<bool> lost{false};         // something on the GPU may have written the home: never known again
    // The writer's own.
    std::uint32_t room = 0;                // dwords
    std::uint32_t changes = 0;
    std::uint64_t flip = 0;                // the last change's
};

// The writer: the home is made, or made again for another buffer. Nothing of it is known.
void start(Kept& k);
// The writer: [at, at + bytes) of the home's `size` bytes are now `from`'s, in whole dwords. `from` null: what was written is not
// known here. `flip`: the flips so far.
void change(Kept& k, std::uint32_t size, std::uint32_t at, const void* from, std::uint32_t bytes, std::uint64_t flip);
// Any thread: something on the GPU may write the home from now on, or have written it.
void lose(Kept& k);

// Any thread: the home's dwords from `at` on into `to`, at most `dwords` of them and no further than the home goes, and the
// number they stand under. How many; 0: not known, and the home's next changes are taken.
std::uint32_t read(Kept& k, std::uint32_t at, std::uint32_t dwords, std::uint32_t* to, std::uint32_t* number);
// Whether the home still holds what a reader got under `number`. The walk's, at the draw's place.
bool holds(const Kept& k, std::uint32_t number);

struct Counts {
    std::uint64_t changes = 0, taken = 0, taken_bytes = 0;  // changes; those whose bytes were taken
    std::uint64_t reads = 0, unknown = 0;                   // read; asked for and not known
    std::uint64_t kept_bytes = 0;                           // of the words' memory
};
Counts counts();

}  // namespace home_bytes

namespace gpu {  // host/gxvk_homes_vk.cpp

// What the home `handle` names holds from guest address `base` on (under g.asks_meshes()): up to `dwords` dwords, how many (0: not
// known), and the `number` they stand under. On a pool's thread that is as far as the walk has come: homes_bytes_hold asks at
// the draw's place whether it still is so.
std::uint32_t homes_read_bytes(std::uint32_t handle, std::uint64_t base, std::uint32_t dwords, std::uint32_t* to, std::uint32_t* number);
bool homes_bytes_hold(std::uint32_t handle, std::uint32_t number);

}  // namespace gpu
