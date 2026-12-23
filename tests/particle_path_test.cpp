// host/particle_path.h: which stages draw the GPU particles, by the switch and the GPU.
#include "host/particle_path.h"

#include <cstdio>
#include <initializer_list>

using gpu::ParticlePath;
using gpu::particle_path_for;

int main() {
    int failed = 0;
    const auto check = [&](ParticlePath got, ParticlePath want, const char* what) {
        if (got == want) return;
        std::printf("particle path: FAIL %s\n", what);
        ++failed;
    };
    const auto vs = ParticlePath::kVs, gs = ParticlePath::kGs;
    check(particle_path_for(nullptr, true, 32), gs, "RADV on RDNA: the geometry stage");
    check(particle_path_for(nullptr, true, 64), vs, "RADV on GCN: the vertex stage");
    check(particle_path_for(nullptr, false, 32), vs, "RDNA under AMD's own driver, or NVIDIA: the vertex stage");
    check(particle_path_for(nullptr, false, 64), vs, "GCN under AMD's own driver: the vertex stage");
    check(particle_path_for(nullptr, false, 8), vs, "Intel, lavapipe: the vertex stage");
    for (const bool radv : {false, true}) {
        for (const std::uint32_t sub : {8u, 32u, 64u}) {
            check(particle_path_for("gs", radv, sub), gs, "BBHOST_GX_PARTICLES=gs on any GPU");
            check(particle_path_for("vs", radv, sub), vs, "BBHOST_GX_PARTICLES=vs on any GPU");
            for (const char* other : {"", "1", "auto"})
                check(particle_path_for(other, radv, sub), particle_path_for(nullptr, radv, sub), "another value is the GPU's own");
        }
    }
    if (!failed) std::printf("particle path: ok\n");
    return failed ? 1 : 0;
}
