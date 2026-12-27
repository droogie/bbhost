#include "engine/light_angles.h"

#include "core/elf.h"
#include "core/memory.h"
#include "engine/addr.h"
#include "engine/graphics_patch.h"
#include "log.h"

#include <atomic>
#include <cstdlib>
#include <iterator>

namespace {

std::atomic<std::uint32_t> g_held{0};  // counted by the stubs
static_assert(sizeof(g_held) == 4 && decltype(g_held)::is_always_lock_free);
int g_placed = 0;

// `n` bytes of the game's code at `va`, `game` there, made `ours`.
bool put(ElfImage* image, std::uint64_t va, const std::uint8_t* game, const std::uint8_t* ours, std::size_t n) {
    auto* p = static_cast<std::uint8_t*>(guest_ptr(image->mem, va));
    const std::uint64_t lo = va & ~0xfffull, hi = (va + n + 0xfff) & ~0xfffull;
    if (std::memcmp(p, game, n) != 0 || !guest_protect_rwx(&image->mem, lo, hi - lo)) return false;
    std::memcpy(p, ours, n);
    guest_protect_rx(&image->mem, lo, hi - lo);
    return true;
}

}  // namespace

void light_angles_install(ElfImage* image) {
    using namespace light_angles;
    if (const char* e = std::getenv("BBHOST_LIGHT_ANGLES"); e && e[0] == '0') {
        host_log("area lights: the game's own angles, made of their directions again every frame (BBHOST_LIGHT_ANGLES=0)");
        return;
    }
    const std::uint64_t slide = image->mem.slide - kPreferredGuestSlide;
    constexpr std::size_t kEach = 80;  // a stub's room, its start 16-byte aligned
    static_assert(sizeof(kKeep) + std::size(kSites) * kEach <= 0x1000 && kEach >= kStubBytes);
    auto* page = static_cast<std::uint8_t*>(engine_exec_page_near(slide + kSites[0].at));
    const std::uint64_t keep_at = reinterpret_cast<std::uint64_t>(page);
    if (page) std::memcpy(page, kKeep, sizeof(kKeep));
    for (const Site& s : kSites) {
        if (!page) break;
        std::uint8_t* c = page + sizeof(kKeep) + static_cast<std::size_t>(g_placed) * kEach;
        const std::uint64_t site = slide + s.at, at = reinterpret_cast<std::uint64_t>(c);
        std::uint8_t game[kSiteBytes], ours[kSiteBytes];
        site_bytes(s.x, game);
        if (stub(c, at, s.x, keep_at, site + kSiteBytes, &g_held) == kStubBytes && jump(ours, site, at) && put(image, site, game, ours, sizeof(ours)))
            ++g_placed;
        else
            host_log("area lights: the arcsine at 0x%x stays the game's", s.at);
    }
    const bool kept = put(image, slide + kKept, kKeptBytes, kLeftBytes, sizeof(kLeftBytes));
    host_log("area lights: a direction straight up or down has its angle on every processor (%d of %zu places), and a light %s "
             "(BBHOST_LIGHT_ANGLES=0: the game's own)",
             g_placed, std::size(kSites), kept ? "keeps the angles its area gives it" : "gets its angles of its direction every frame, as the game has it");
}

void light_angles_report() {
    if (g_placed) host_log("area lights: %u directions a rounding step past 1 held to it", g_held.load(std::memory_order_relaxed));
}
