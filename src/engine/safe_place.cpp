#include "engine/safe_place.h"

#include "core/elf.h"
#include "core/memory.h"
#include "engine/addr.h"
#include "engine/frame_clock.h"
#include "engine/graphics_patch.h"
#include "log.h"

#include <cstdlib>
#include <cstring>

bool safe_place_install(ElfImage* image) {
    using namespace safe_place;
    if (const char* e = std::getenv("BBHOST_SAFE_PLACE_STEP"); e && e[0] == '0') {
        host_log("frame rate: the player's last safe place stays one of the last five frames, whatever their length (BBHOST_SAFE_PLACE_STEP=0)");
        return false;
    }
    static_assert(sizeof(frame_clock::g_ticks30) == 4 && decltype(frame_clock::g_ticks30)::is_always_lock_free);
    const std::uint64_t slide = image->mem.slide - kPreferredGuestSlide, push = slide + kPush;
    auto* p = static_cast<std::uint8_t*>(guest_ptr(image->mem, push));
    const auto* counted = static_cast<const std::uint8_t*>(guest_ptr(image->mem, slide + kCounted));
    const bool ours = std::memcmp(p, kPushBytes, sizeof(kPushBytes)) == 0 && std::memcmp(counted, kCountedBytes, sizeof(kCountedBytes)) == 0;
    auto* c = ours ? static_cast<std::uint8_t*>(engine_exec_page_near(push)) : nullptr;
    const std::uint64_t at = reinterpret_cast<std::uint64_t>(c);
    const std::uint64_t lo = push & ~0xfffull, hi = (push + sizeof(kPushBytes) + 0xfff) & ~0xfffull;
    std::uint8_t to_stub[sizeof(kPushBytes)];
    if (!c || stub(c, at, slide, &frame_clock::g_ticks30) != kStubBytes || !jump(to_stub, slide, at) ||
        !guest_protect_rwx(&image->mem, lo, hi - lo)) {
        host_log("frame rate: 0x%llx is not where the player's place is kept: the last safe one stays one of the last five frames",
                 static_cast<unsigned long long>(kPush));
        return false;
    }
    std::memcpy(p, to_stub, sizeof(to_stub));
    guest_protect_rx(&image->mem, lo, hi - lo);
    host_log("frame rate: the player's last safe place is as far back as at 30, counted in 30 fps frames of game time "
             "(BBHOST_SAFE_PLACE_STEP=0: in frames)");
    return true;
}
