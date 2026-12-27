// A fill that met no image, and the texture made over its memory afterwards.
//
// GX clears a texture it has just made with a fill (GX's clear 0x2ab4ef0 for
// one without CMASK, a fill token here). When no image is at that memory yet
// - nothing has drawn into or sampled the texture - render.cpp
// (render_handle_fill_locked) keeps the fill pending for a render target made
// there later and runs nothing, so the memory keeps what it held before. A
// texture made there afterwards (textures.cpp) was uploaded from that memory.
// The water's interaction height maps are such textures: three R16G16 float
// maps for each water object near the player (0x12bb960), made 2x2 and
// cleared to 0, 0, 0, 1, then read by the water's domain shader for the
// height of its waves. Made over memory an area visited before had used,
// they came out as garbage and NaN, and every vertex of Moonside Lake's water
// was displaced off the screen for the whole visit (2026-11-10).
//
// The texture takes the fill's colour instead, as the console's fill left the
// memory, when the fill was made for the resource the texture is: the live GX
// texture whose memory begins at the fill's base, named by its generation (a
// resource made later over the same memory has another, and its own data),
// which GX has not written since (the registry's write sequence: a Map puts
// the CPU's data there after the fill), a texture at that base no longer than
// the fill, and a colour fill - an HTILE word's fill is not one (its first
// channel is not finite).
// BBHOST_FILL_AT_MAKE=0: such a texture is uploaded from the memory, as before.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace gpu {

// A pending fill as the rule reads it.
struct PendingFillFor {
    std::uint64_t base = 0;  // the fill's first byte
    std::size_t bytes = 0;   // its length
    std::uint64_t gen = 0;   // the generation of the GX texture whose memory began at `base` when it came; 0 for none
    std::uint64_t write_seq = 0;  // that resource's write sequence then (GxResourceInfo::write_seq)
    float rgba[4] = {};      // its colour
};

// Whether a texture made at `base`, `bytes` long, of the live GX resource of
// generation `gen` and write sequence `write_seq` now, takes the pending fill `f`.
inline bool pending_fill_takes(const PendingFillFor& f, std::uint64_t base, std::size_t bytes, std::uint64_t gen, std::uint64_t write_seq) {
    if (f.gen == 0 || gen != f.gen || base != f.base || write_seq != f.write_seq) return false;
    if (bytes == 0 || bytes > f.bytes) return false;
    for (float c : f.rgba) {
        if (!std::isfinite(c)) return false;
    }
    return true;
}

// A copy token from a texture with such a fill still owed to it (pending_fill_takes, for the source's resource): its
// memory holds none of the fill, so a copy of it gives the destination stale bytes. Where the fill is zeros - the same
// bytes in every format - and nothing else holds or reads the destination's memory, the destination takes the same
// clear instead and nothing is copied (gpu.cpp, copy_of_owed_zero_fill_locked); else the copy goes as before. Why, for
// the exit report.
enum OwedCopy : int {
    kOwedClear,       // the destination cleared as the source was, nothing copied
    kOwedNotTexture,  // the destination is not a live texture's whole memory: copied
    kOwedNotZero,     // the fill is not zeros (its bytes would depend on the two formats): copied
    kOwedTarget,      // a target at or over the destination (its image is what draws read there): copied
    kOwedTwin,        // a twin over or across the destination: copied
    kOwedGpuWrite,    // a GPU write over the destination still to land (the clear would come before it): copied
    kOwedGpuRead,     // a read of the destination in place still to run (it would read the clear): copied
    kOwedWhys
};
struct OwedCopyAt {
    float rgba[4] = {};          // the source's owed fill
    bool whole_texture = false;  // the destination is a live GX texture's whole memory
    bool target = false, twin = false, gpu_write = false, gpu_read = false;
};
inline int owed_copy_decide(const OwedCopyAt& c) {
    if (!c.whole_texture) return kOwedNotTexture;
    for (float v : c.rgba) {
        if (v != 0.0f) return kOwedNotZero;
    }
    if (c.target) return kOwedTarget;
    if (c.twin) return kOwedTwin;
    if (c.gpu_write) return kOwedGpuWrite;
    if (c.gpu_read) return kOwedGpuRead;
    return kOwedClear;
}
inline const char* owed_copy_why_name(int why) {
    static const char* const kName[kOwedWhys] = {"cleared their destination as the source was",
                                                 "copied: not into a texture's whole memory",
                                                 "copied: not zeros",
                                                 "copied: a target at or over the destination",
                                                 "copied: a twin over the destination",
                                                 "copied: a GPU write over the destination still to land",
                                                 "copied: a read of the destination in place still to run"};
    return why >= 0 && why < kOwedWhys ? kName[why] : "?";
}

}  // namespace gpu
