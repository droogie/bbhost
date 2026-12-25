#include "engine/chr_rate.h"

#include "core/elf.h"
#include "engine/addr.h"
#include "host/plugins.h"
#include "host/settings.h"
#include "log.h"

#include <atomic>
#include <cstdlib>

namespace {

constexpr std::uint64_t kWorldChrManDbg = 0x593e880;  // WorldChrManDbg*: 0 where there is no world
constexpr std::uint64_t kNearest = 0x24;              // s32: how many of the nearest move every frame

// The players in this world are counted every so many frames: a dozen careful
// reads, and somebody who joins is a member of the session seconds before they
// stand in it.
constexpr unsigned kCountEvery = 16;

const std::uint64_t* g_dbg = nullptr;
std::atomic<bool> g_setting{false};

void on_settings(const HostSettings& s) { g_setting.store(s.distant_every_frame, std::memory_order_relaxed); }

}  // namespace

void chr_rate_install(ElfImage* image) {
    if (image->sha256 != kEboot109Sha256) return;
    g_dbg = static_cast<const std::uint64_t*>(guest_ptr(image->mem, image->mem.slide + (kWorldChrManDbg - kPreferredGuestSlide)));
    if (const char* e = std::getenv("BBHOST_DISTANT_CHARACTERS"); e && (e[0] == '0' || e[0] == '1') && !e[1]) {
        g_setting.store(e[0] == '1', std::memory_order_relaxed);
        host_log("characters: the distant ones on the screen move %s (BBHOST_DISTANT_CHARACTERS)",
                 e[0] == '1' ? "every frame" : "as the game has it, every second frame");
        return;
    }
    host_settings_listen(&on_settings);
}

void chr_rate_tick() {
    if (!g_dbg || !*g_dbg) return;
    const bool setting = g_setting.load(std::memory_order_relaxed);
    static unsigned frame = 0;
    static std::uint32_t others = 0;
    if (setting && frame++ % kCountEvery == 0) others = host_world_others();
    auto* count = reinterpret_cast<std::int32_t*>(static_cast<std::uintptr_t>(*g_dbg + kNearest));
    const std::int32_t now = *count, want = chr_rate::nearest(now, chr_rate::every_frame(setting, others));
    if (want == now) return;
    *count = want;
    // (Once a change, not at every world the game makes.)
    static int said = -1;
    if (const int way = want == chr_rate::kEvery ? 1 : setting ? 2 : 0; said != way) {
        said = way;
        host_log("characters: the distant ones on the screen move %s", way == 1   ? "every frame (Distant characters)"
                                                                      : way == 2 ? "every second frame, the game's own: another player is in this world"
                                                                                 : "every second frame, the game's own");
    }
}
