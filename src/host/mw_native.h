// Stage 7 of GX on Vulkan: the middleware's draws - YEBIS's (the post
// effects), Scaleform's (the menus and the HUD) - as GX-native draws built
// from their libraries' own objects. Today such a draw
// reaches the command processor as a token whose inputs are GCN-shaped -
// programs, user data, descriptor tables in guest memory, target register
// words - and the command processor rebuilds it through address lookups (the
// texture cache by T#, the buffer shadow and its write watch, targets by
// base address). By identity, the draw carries GX's records instead
// (host/gnm_usage.h's conversion of its shaders' tables), its views by id
// (stage 2's entries), its targets by their resources' generations and its
// buffers as memory whose answers are known, and the command processor draws
// it through GX's records path.
//
// The switches, read once:
//   BBHOST_YEBIS_OBJECTS  1 YEBIS's draws by identity (the default since its
//                         gate), 0 the path before it (kept for one release),
//                         2 compare (both drawn, compared)
//   BBHOST_PPFX_OBJECTS   0/1/2 the same for the frame's colour and depth PPFX
//                         hands YEBIS (YEBIS's wrappers of GX textures: their
//                         views named by the GX resource's generation); unset,
//                         it follows BBHOST_YEBIS_OBJECTS, so
//                         BBHOST_YEBIS_OBJECTS=0 alone gives the path before
//   BBHOST_SF_OBJECTS     0 Scaleform's draws as before (the default until its
//                         gate), 1 from GX's records built at the HAL's draw
//                         call, 2 compare (both drawn - colour, depth and
//                         stencil - compared)
#pragma once

#include <cstdint>
#include <cstdlib>

namespace mw_native {

// A switch's mode: 0, 1 or 2 as set; unset, empty or anything else, its default.
inline int mode_of(const char* value, int fallback) {
    if (!value || !*value || value[1] || value[0] < '0' || value[0] > '2') return fallback;
    return value[0] - '0';
}
inline int env_mode(const char* name, int fallback) { return mode_of(std::getenv(name), fallback); }

inline int yebis_objects() {
    static const int mode = env_mode("BBHOST_YEBIS_OBJECTS", 1);
    return mode;
}
inline int ppfx_objects() {
    static const int mode = env_mode("BBHOST_PPFX_OBJECTS", yebis_objects());
    return mode;
}
// BBHOST_SF_OBJECTS (S7.4): 0 Scaleform's draws as today (the default until
// its gate), 1 from GX's records built at the HAL's draw call, 2 both drawn
// and compared.
inline int sf_objects() {
    static const int mode = env_mode("BBHOST_SF_OBJECTS", 0);
    return mode;
}
// BBHOST_SF_KNOWN_VERTEX: Scaleform's vertex records as memory whose bytes are known (1: copied by their bytes, as
// YEBIS's geometry is - what the draw pool's list mode will need), or (0, the default) bound as before S7.4: through
// the buffer shadow's mirror of Scaleform's mesh cache. In order the mirror is the cheaper: hundreds of small meshes
// a flip in a menu, most of them new bytes, against YEBIS's few repeated quads.
inline int sf_known_vertex() {
    static const int mode = env_mode("BBHOST_SF_KNOWN_VERTEX", 0);
    return mode;
}

// A binding a middleware draw's records name as memory whose answers are
// known - the bytes its library wrote on the CPU before the draw and keeps
// until the draw's work has run (YEBIS's Map keeps D3D11's contract with its
// flush label) - in the handle fields GX's records carry for its own buffers
// (GxDrawObjects::vtx_handle / ib_handle, GxStageRecords::cb_home): the
// renderer copies such a range as the draw records, with no copy version,
// twin, GPU write, mirror or mapping asked. No GX handle is ever this value.
constexpr std::uint32_t kKnownHandle = 0xffffffffu;

}  // namespace mw_native
