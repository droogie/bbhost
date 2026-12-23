// GX's resource creators as source (decomp/gx/resources.cpp): what the GX
// resource registry (engine/gx_resources.cpp) and ours share.
#pragma once

#include <cstdint>

namespace decomp_gx {

// The host's entry for a buffer GX made or refused, which ours of
// gx_create_buffer calls last: buffer_made(holder, description, initial
// data, result) - the holder 0 when none was made, initial data 1 when the
// call brought some, the creator's result (0 made; 8 a description it
// refuses; 5 or 9 an allocation that failed). Behind the FS-switching thunk
// (thunk_wrap). Set by the registry once the decomp list is placed; null
// without the registry, and ours is then the game's creator alone.
// g_buffer_made_host is the same function unwrapped, for the compare run's
// stand-in, which is hosted already (the thunk's return would put the game's
// FS back under it).
extern void* g_buffer_made_entry;
extern void* g_buffer_made_host;

// The host's entry ours of gx_create_buffer calls first, before it reads the
// description: buffer_entry() - the memory the host holds past a release
// (engine/gx_resources.cpp) given back before the creator allocates. Behind
// the FS-switching thunk as g_buffer_made_entry is; g_buffer_entry_host is
// the same function unwrapped, for the compare run's stand-in. Null without
// the registry.
extern void* g_buffer_entry;
extern void* g_buffer_entry_host;

// The host's entry ours calls when the resource maker answered 9 (an
// allocation that failed): buffer_room(description) - the memory the host
// holds past a release that it can give back given back - nonzero when any
// went back, and ours makes the resource once more, once (as the host calls a
// hooked creator once more). Behind the thunk as the others;
// g_buffer_room_host unwrapped, for the compare run's stand-in. Null without
// the registry: no second try.
extern void* g_buffer_room_entry;
extern void* g_buffer_room_host;

}  // namespace decomp_gx
