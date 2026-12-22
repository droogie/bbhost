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
// YEBIS's draws are always drawn by identity, the frame's colour and depth PPFX
// hands YEBIS (its wrappers of GX textures) with them: their views named by the
// GX resource's generation; Scaleform's from GX's records built at the HAL's
// draw call.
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

// The library a middleware draw's objects are (GxDrawObjects::middleware); kWrapper: the wrapper's own draws (the
// gamma pass, the present draw), whose objects are no library's.
enum : std::uint8_t { kYebis = 1, kScaleform = 2, kWrapper = 3 };

// BBHOST_SF_KNOWN_VERTEX: Scaleform's vertex records as memory whose bytes are known - written into its mesh cache on
// the CPU before the draw's call, the memory used again only after the draw's fence - each copied as its draw
// records, the bytes it reads (1, the default), as YEBIS's geometry is; 0: bound as before, through the buffer
// shadow's mirror of the mesh cache and its write watch; 2 (compare): as before, each copy 1 would make checked at
// the draw against the bytes the old way binds and against the draw's indices read again (render.cpp
// mw_known_compare_locked).
inline int sf_known_vertex() {
    static const int mode = env_mode("BBHOST_SF_KNOWN_VERTEX", 1);
    return mode;
}

// BBHOST_WRAPPER_KNOWN: the wrapper's own draws' vertex records (from the vertex table the wrapper wrote) and index
// data as memory whose bytes are known - the full-screen geometry of the gamma pass and the present draw, written once
// and never again - each copied as its draw records (1, the default), as Scaleform's; 0: read in place as before;
// 2 (compare): as before, each vertex copy 1 would make checked as BBHOST_SF_KNOWN_VERTEX=2 checks Scaleform's.
inline int wrapper_known() {
    static const int mode = env_mode("BBHOST_WRAPPER_KNOWN", 1);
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
