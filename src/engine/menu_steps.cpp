#include "engine/menu_steps.h"

#include "core/elf.h"
#include "core/portable.h"
#include "core/thunk.h"
#include "engine/addr.h"
#include "engine/graphics_patch.h"
#include "log.h"

#include <atomic>
#include <cstring>

namespace {

constexpr std::uint64_t kStepCtor = 0x201cce0;  // (step, ctx, type, name, factory, ...)
// The class it gives the step, and the one that two of its six callers (sub_201dbe0, sub_201dd40) give it after.
constexpr std::uint64_t kStepVtables[] = {0x5745ee0, 0x5745f10};
constexpr std::uint64_t kStepType = 0x28;  // where it keeps the type, and the name after it
constexpr std::uint8_t kStepPrologue[16] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56,
                                            0x53, 0x50, 0x4d, 0x89, 0xce, 0x48, 0x89, 0xfb};

struct Watch {
    std::uint64_t type = 0;
    const char16_t* name = nullptr;
    std::uint64_t made_name = 0;  // the name's address in the step made last; `made` publishes it
    std::atomic<std::uint64_t> made{0};
};
constexpr int kMaxWatches = 8;
Watch g_watches[kMaxWatches];
std::atomic<int> g_count{0};
int g_installed = -1;  // -1 not tried, 0 failed, 1 hooked
std::uint64_t g_step_vtables[2] = {};  // kStepVtables where the image lies

// saved[] is r9, r8, rcx, rdx, rsi, rdi: the step rdi, its type rdx, its name rcx.
GUEST_ABI std::int64_t step_hook(std::uint64_t, const std::uint64_t* saved) {
    const auto* name = reinterpret_cast<const char16_t*>(static_cast<std::uintptr_t>(saved[2]));
    if (!name) return 0;
    const int n = g_count.load(std::memory_order_acquire);
    for (int w = 0; w < n; ++w) {
        Watch& x = g_watches[w];
        if (saved[3] != x.type) continue;
        int i = 0;
        while (x.name[i] && name[i] == x.name[i]) ++i;
        if (x.name[i] || name[i]) continue;
        x.made_name = saved[2];
        x.made.store(saved[5], std::memory_order_release);
    }
    return 0;
}

std::uint64_t rd64(std::uint64_t a) {
    std::uint64_t v;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(a)), sizeof v);
    return v;
}

// A step noted at its constructor may be gone a frame later, and its memory another object's: a count raised there
// would be a stray write.
bool still_that_step(std::uint64_t step, std::uint64_t type, std::uint64_t name) {
    std::uint64_t head[2] = {}, what[2] = {};
    const auto get = [&](std::uint64_t at, void* out) {
        return host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(step + at)), out, 16);
    };
    return get(0, head) && (head[0] == g_step_vtables[0] || head[0] == g_step_vtables[1]) &&
           static_cast<std::int32_t>(head[1]) >= 1 && get(kStepType, what) && what[0] == type && what[1] == name;
}

}  // namespace

int menu_steps_watch(std::uint64_t type, const char16_t* name) {
    const int w = g_count.load(std::memory_order_relaxed);
    if (w >= kMaxWatches || !name) return -1;
    g_watches[w].type = type;
    g_watches[w].name = name;
    g_count.store(w + 1, std::memory_order_release);
    return w;
}

bool menu_steps_install(ElfImage* image) {
    if (g_installed >= 0) return g_installed == 1;
    g_installed = 0;
    if (!image || image->sha256 != kEboot109Sha256) return false;
    const std::uint64_t at = image->mem.slide + (kStepCtor - kPreferredGuestSlide);
    for (int k = 0; k < 2; ++k) g_step_vtables[k] = image->mem.slide + (kStepVtables[k] - kPreferredGuestSlide);
    if (engine_prologue_hook(image, at, kStepPrologue, sizeof(kStepPrologue), reinterpret_cast<void*>(&step_hook))) g_installed = 1;
    else host_log("menu steps: the step constructor is not as expected; menus are not watched");
    return g_installed == 1;
}

std::uint64_t menu_steps_take(int watch) {
    if (watch < 0 || watch >= g_count.load(std::memory_order_acquire)) return 0;
    Watch& x = g_watches[watch];
    const std::uint64_t step = x.made.exchange(0, std::memory_order_acq_rel);
    return step && still_that_step(step, x.type, x.made_name) ? step : 0;
}

// The game counts with locked instructions (`lock inc`, `lock xadd`); so do these.
void menu_step_hold(std::uint64_t step) { __atomic_add_fetch(menu_step_count(step), 1, __ATOMIC_SEQ_CST); }

void menu_step_release(std::uint64_t step) {
    if (__atomic_sub_fetch(menu_step_count(step), 1, __ATOMIC_SEQ_CST) == 0)
        hle_call_guest<std::int64_t>(reinterpret_cast<void*>(static_cast<std::uintptr_t>(rd64(rd64(step)))), step);
}
