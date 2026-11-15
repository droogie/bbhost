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
//   BBHOST_YEBIS_OBJECTS  0 today's path (the default until its gate), 1 YEBIS's
//                         draws by identity, 2 compare (both drawn, compared)
//   BBHOST_PPFX_OBJECTS   0/1/2 the same for the frame's colour and depth PPFX
//                         hands YEBIS (YEBIS's wrappers of GX textures: their
//                         views named by the GX resource's generation)
#pragma once

#include <cstdint>
#include <cstdlib>

namespace mw_native {

inline int env_mode(const char* name) {
    const char* e = std::getenv(name);
    if (!e || !*e) return 0;
    const int v = std::atoi(e);
    return v < 0 || v > 2 ? 0 : v;
}

inline int yebis_objects() {
    static const int mode = env_mode("BBHOST_YEBIS_OBJECTS");
    return mode;
}
inline int ppfx_objects() {
    static const int mode = env_mode("BBHOST_PPFX_OBJECTS");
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
