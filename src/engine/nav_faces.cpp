#include "guest_abi.h"
#include "engine/nav_faces.h"

#include "core/elf.h"
#include "core/memory.h"
#include "core/portable.h"
#include "core/thunk.h"
#include "engine/addr.h"
#include "engine/graphics_patch.h"
#include "log.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace {

using nav_faces::Block;
using nav_faces::Table;

nav_faces::Outgrown g_outgrown;
bool g_keep = false;
std::uint64_t g_hold_us = 0;
std::atomic<std::uint64_t> g_grown{0}, g_beside{0};
std::uint64_t g_most = 0;            // the main thread's
thread_local bool t_main = false;    // set by the first frame

void* method(std::uint64_t object, std::size_t slot) {
    const auto methods = *reinterpret_cast<const std::uint64_t*>(static_cast<std::uintptr_t>(object));
    return *reinterpret_cast<void* const*>(static_cast<std::uintptr_t>(methods + slot));
}

void* host(std::uint64_t p) { return reinterpret_cast<void*>(static_cast<std::uintptr_t>(p)); }

void let_go(const Block& b) {
    // A test: as its next owner would leave it - a face with 32,639 edges, the first far outside every mesh.
    if (g_hold_us) std::memset(host(b.data), 0x7f, b.bytes);
    hle_call_guest<std::int64_t>(method(b.allocator, nav_faces::kFree), b.allocator, b.data, b.bytes);
}

// A table about to be given `places` places. 0: the game's growth goes on.
std::int64_t grow(std::uint64_t allocator, Table& t, std::int32_t places, std::int32_t place_bytes) {
    if (!nav_faces::owns(t)) return 0;
    g_grown.fetch_add(1, std::memory_order_relaxed);
    if (!t_main) g_beside.fetch_add(1, std::memory_order_relaxed);
    if (g_keep) {
        g_outgrown.keep(allocator, t, static_cast<std::uint32_t>(place_bytes));
        if (g_hold_us) host_sleep_us(g_hold_us);
        return 0;
    }
    // The game's own order, held open: only where a test asks for it.
    std::int32_t bytes = places * place_bytes;
    const auto data = hle_call_guest<std::uint64_t>(method(allocator, nav_faces::kMake), allocator, &bytes);
    std::memcpy(host(data), host(t.data), static_cast<std::size_t>(t.count) * static_cast<std::size_t>(place_bytes));
    let_go({allocator, t.data, (t.capacity & nav_faces::kPlaces) * static_cast<std::uint32_t>(place_bytes)});
    host_sleep_us(g_hold_us);
    t.data = data;
    t.capacity = static_cast<std::uint32_t>(bytes / place_bytes);
    return 1;
}

// `saved`: r9, r8, rcx, rdx, rsi, rdi as the call has them (core/thunk.h).
GUEST_ABI std::int64_t faces_hook(std::uint64_t, std::uint64_t* saved) {
    Table& t = *reinterpret_cast<Table*>(static_cast<std::uintptr_t>(saved[4]));
    return grow(saved[5], t, t.count ? 2 * t.count : 1, static_cast<std::int32_t>(saved[3]));
}

GUEST_ABI std::int64_t data_hook(std::uint64_t, std::uint64_t* saved) {
    Table& t = *reinterpret_cast<Table*>(static_cast<std::uintptr_t>(saved[4]));
    return grow(saved[5], t, static_cast<std::int32_t>(saved[3]), static_cast<std::int32_t>(saved[2]));
}

}  // namespace

void nav_faces_install(ElfImage* image) {
    const char* const keep = std::getenv("BBHOST_NAV_FACES");
    g_keep = !(keep && keep[0] == '0');
    if (const char* e = std::getenv("BBHOST_TEST_NAV_FACES"); e && *e) g_hold_us = std::strtoull(e, nullptr, 10);
    if (!g_keep)
        host_log("navigation: a block a mesh's changed faces outgrew is freed at once, as the game has it (BBHOST_NAV_FACES=0)");
    if (g_hold_us)
        host_log("navigation: a test: each growth of a mesh's changed faces held for %llu us (BBHOST_TEST_NAV_FACES)",
                 static_cast<unsigned long long>(g_hold_us));
    if (!g_keep && !g_hold_us) return;
    const std::uint64_t s = image->mem.slide - kPreferredGuestSlide;
    if (!engine_call_site_hook(image, s + nav_faces::kFacesCall, s + nav_faces::kDouble, reinterpret_cast<void*>(&faces_hook)) ||
        !engine_call_site_hook(image, s + nav_faces::kDataCall, s + nav_faces::kReserve, reinterpret_cast<void*>(&data_hook)))
        host_log("navigation: 0x%llx or 0x%llx is not the growth of a mesh's changed faces; a character can still read a freed one",
                 static_cast<unsigned long long>(nav_faces::kFacesCall), static_cast<unsigned long long>(nav_faces::kDataCall));
}

void nav_faces_frame() {
    t_main = true;
    g_most = std::max<std::uint64_t>(g_most, g_outgrown.let_go(&let_go));
}

void nav_faces_report() {
    const std::uint64_t grown = g_grown.load(std::memory_order_relaxed);
    if (!grown) return;
    host_log("navigation: a mesh's changed faces outgrew their block %llu times, %llu of them on a character thread; the old blocks "
             "freed %s, at most %llu in a frame",
             static_cast<unsigned long long>(grown), static_cast<unsigned long long>(g_beside.load(std::memory_order_relaxed)),
             g_keep ? "at the next frame's start" : "at once", static_cast<unsigned long long>(g_most));
}
