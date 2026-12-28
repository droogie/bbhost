#pragma once

// How many of a map block's parts are looked at in a frame.
//
// A block (a street, a church: up to some 4,000 parts, the models the map is
// built of) keeps up which of them are there and which are shown by walking
// them in turn, one call a frame (sub_19934d0): a part's masks against the
// block's, and the part told to load, to show or to go (sub_1987ed0). A call
// ends after 20 parts that are to be there, and the next goes on behind them.
// In play that spreads the work of a street coming up over frames nobody is
// to notice, and it stays so.
//
// The loading screen asks the same walk whether the area is ready, and the
// answer is yes only once it has been round with every part in place. There
// the 20 are nothing but waiting: in Cathedral Ward a round takes 150
// frames, 5 s at the console's 30 a second, and a load goes round three
// times, once to ask for the files, once to find them there, once more just
// before the game begins. So while a loading screen is up a call goes
// through all of them. What it does with a part, and in which order, stays
// the game's, and nothing it fills has room for fewer than all: the list of
// changed parts is made with a place for each of the block's (0x1992840) and
// takes a part once, and the queues of files grow.
//
// BBHOST_LOADING_PARTS=20: 20 there too, as the game has it.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace map_parts {

// The game's code (Binary Ninja addresses): the budget put into r14d, the
// compare behind it, and the budget put there a second time, where nothing
// but the first one's way leads.
inline constexpr std::uint64_t kBudget = 0x1993764, kBudgetOn = 0x199376a, kAgain = 0x1993773;
inline constexpr std::uint8_t kBudgetBytes[] = {0x41, 0xbe, 0x14, 0x00, 0x00, 0x00};  // mov r14d, 20
// cmp eax, r12d; jae 0x1993aca; mov r14d, 20; jmp 0x19937b0
inline constexpr std::uint8_t kOnBytes[] = {0x44, 0x39, 0xe0, 0x0f, 0x83, 0x57, 0x03, 0x00, 0x00, 0x41, 0xbe, 0x14, 0x00, 0x00, 0x00, 0xeb, 0x35};
inline constexpr std::uint8_t kNop[sizeof(kBudgetBytes)] = {0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00};

inline constexpr std::int32_t kInPlay = 20, kAll = INT32_MAX;

inline bool rel32(std::uint64_t from_end, std::uint64_t to, std::uint8_t* out) {
    const std::int64_t d = static_cast<std::int64_t>(to) - static_cast<std::int64_t>(from_end);
    if (d < INT32_MIN || d > INT32_MAX) return false;
    const auto v = static_cast<std::int32_t>(d);
    std::memcpy(out, &v, 4);
    return true;
}

// The stub, written to `out` to run at `at`: *budget into r14d, and on behind
// the game's own. `slide`: what the image's addresses lie above the ones here.
// The bytes written, kStubBytes; 0 when the jump does not reach.
inline constexpr std::size_t kStubBytes = 18;
inline std::size_t stub(std::uint8_t* out, std::uint64_t at, std::uint64_t slide, const std::atomic<std::int32_t>* budget) {
    const auto from = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(budget));
    out[0] = 0x49, out[1] = 0xbe;  // movabs r14, budget
    std::memcpy(out + 2, &from, 8);
    out[10] = 0x45, out[11] = 0x8b, out[12] = 0x36;  // mov r14d, [r14]
    out[13] = 0xe9;                                  // jmp kBudgetOn
    return rel32(at + kStubBytes, slide + kBudgetOn, out + 14) ? kStubBytes : 0;
}

// The jump to it, over the first of the two.
inline bool jump(std::uint8_t (&out)[sizeof(kBudgetBytes)], std::uint64_t slide, std::uint64_t stub_at) {
    std::memset(out, 0x90, sizeof(out));
    out[0] = 0xe9;
    return rel32(slide + kBudget + 5, stub_at, out + 1);
}

}  // namespace map_parts
