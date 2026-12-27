#pragma once

// How the GPU particles are drawn - a draw of a point a particle that binds a
// geometry shader (BBHOST_GX_PARTICLES=vs or gs; unset, by the GPU):
//
//   kVs  one vertex stage (gcn/gs_vertex.h). Each output vertex runs its
//        particle's export and geometry shaders and keeps the one vertex it
//        stands for: both run once a vertex, eight times a standard particle
//        (four with its trail off).
//   kGs  the export shader as the vertex stage and the geometry shader as the
//        geometry stage: both run once a particle.
//
// The vertex stage is the default: NVIDIA's geometry stage took as long as it
// or longer, and on GCN under AMD's own driver the geometry stage drew the
// particles as streaks across the screen. An AMD GPU from RDNA on draws with
// the geometry stage. In Vicar Amelia's room, with 38,000 particles, a Steam
// Deck (RDNA 2 under Mesa's RADV, 1280x800) took 8 to 11 ms of GPU a frame for
// them with the vertex stage and 1.2 with the geometry stage, 61 fps against
// 38 to 43; a Radeon 680M (RDNA 2 under AMD's own driver for Windows, 960x540)
// 13.8 ms and 2.1, 78 fps against 40.
// (tests/particle_path_test.cpp)

#include <cstdint>
#include <cstring>

namespace gpu {

enum class ParticlePath : std::uint8_t { kGs, kVs };

// `env`: BBHOST_GX_PARTICLES, null when it is not set. `amd`: the driver is
// Mesa's RADV or AMD's own. `subgroup_min`: the device's smallest subgroup
// size - under either 32 from RDNA on, 64 on GCN.
inline ParticlePath particle_path_for(const char* env, bool amd, std::uint32_t subgroup_min) {
    if (env && std::strcmp(env, "gs") == 0) return ParticlePath::kGs;
    if (env && std::strcmp(env, "vs") == 0) return ParticlePath::kVs;
    return amd && subgroup_min == 32 ? ParticlePath::kGs : ParticlePath::kVs;
}

}  // namespace gpu
