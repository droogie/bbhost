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

// The library a middleware draw's objects are (GxDrawObjects::middleware); kWrapper: the wrapper's own draws (the
// gamma pass, the present draw), whose objects are no library's.
enum : std::uint8_t { kYebis = 1, kScaleform = 2, kWrapper = 3 };

// Scaleform's vertex records are memory whose bytes are known - written into its mesh cache on the CPU before the
// draw's call, the memory used again only after the draw's fence - each copied as its draw records, the bytes it reads,
// as YEBIS's geometry is. So are the wrapper's own draws' vertex records (from the vertex table the wrapper wrote) and
// index data: the full-screen geometry of the gamma pass and the present draw, written once and never again.

// A binding a middleware draw's records name as memory whose answers are
// known - the bytes its library wrote on the CPU before the draw and keeps
// until the draw's work has run (YEBIS's Map keeps D3D11's contract with its
// flush label) - in the handle fields GX's records carry for its own buffers
// (GxDrawObjects::vtx_handle / ib_handle, GxStageRecords::cb_home): the
// renderer copies such a range as the draw records, with no copy version,
// twin, GPU write, mirror or mapping asked. No GX handle is ever this value.
constexpr std::uint32_t kKnownHandle = 0xffffffffu;

}  // namespace mw_native
