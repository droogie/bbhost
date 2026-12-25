// SprjCloth: how many characters' cloth moves in a frame, and how near.
#pragma once

#include "bbhost/engine/base.hpp"

namespace bb {

struct ChrIns;

inline constexpr Rva SPRJ_CLOTH_SINGLETON_PTR{0x5540218};
inline constexpr std::size_t SPRJ_CLOTH_PREFIX_SIZE = 0x64;

// (ChrIns*, state): writes ChrIns::cloth_state, and marks cloth that begins to
// move again.
inline constexpr Rva CHR_INS_SET_CLOTH_STATE_FN{0x18ccc50};
// (SprjClothCandidates*): sorts this frame's fully updated characters by their
// distance from `from` and gives each its cloth state. Those with an update
// interval of 0 or 2 that are nearer than SprjCloth::moving_distance move,
// moving_limit of them at most.
inline constexpr Rva SPRJ_CLOTH_SHARE_OUT_FN{0x191d7a0};

// What SPRJ_CLOTH_SHARE_OUT_FN is handed: a place and a vector of characters.
// It reads the place and the vector's two ends, sorts what lies between them,
// and keeps nothing.
struct alignas(16) SprjClothCandidates {
    float from[4];
    void* _unk10;
    ChrIns** begin;
    ChrIns** end;
    ChrIns** capacity;
    void* allocator;
};

// Prefix of the singleton.
struct SprjCloth {
    Unknown<0x10> _unk00;
    std::int32_t moving_limit;
    Unknown<0x3c> _unk14;
    float moving_distance;
    // This frame's characters by cloth state: 0, -1, -2, and -3 together with
    // those that have no cloth or are not updated. Counted anew each frame.
    std::int32_t state_0_count;
    std::int32_t state_1_count;
    std::int32_t state_2_count;
    std::int32_t state_3_count;

    static constexpr Rva SINGLETON_PTR = SPRJ_CLOTH_SINGLETON_PTR;
};

namespace detail::cloth_layout {
BB_SIZE(SprjCloth, SPRJ_CLOTH_PREFIX_SIZE);
BB_OFFSET(SprjCloth, moving_limit, 0x10);
BB_OFFSET(SprjCloth, moving_distance, 0x50);
BB_OFFSET(SprjCloth, state_0_count, 0x54);
BB_OFFSET(SprjCloth, state_3_count, 0x60);
BB_SIZE(SprjClothCandidates, 0x40);
BB_OFFSET(SprjClothCandidates, begin, 0x18);
BB_OFFSET(SprjClothCandidates, end, 0x20);
BB_OFFSET(SprjClothCandidates, allocator, 0x30);
}  // namespace detail::cloth_layout

}  // namespace bb
