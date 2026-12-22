#include "engine/hud_layout.h"

#include "core/elf.h"
#include "core/thunk.h"
#include "engine/addr.h"
#include "engine/graphics_patch.h"
#include "guest_abi.h"
#include "host/settings.h"
#include "log.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace {

using namespace hud_layout;

// The HUD's constructor, sub_1ff41c0(hud, parent). A HUD begins as a wrapper of
// the movie's root (sub_1edb220 makes one for a clip): the movie's handle at
// +0x20 and a GFx::Value from +0x28.
constexpr std::uint64_t kHudMake = 0x1ff41c0;
constexpr std::uint8_t kHudMakePrologue[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                             0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0xe8, 0x0d, 0x00, 0x00};
constexpr std::uint64_t kHudRoot = 0x30;

// A GFx::Value past its vtable, as the game makes an empty one.
struct Value {
    std::uint64_t prev = ~0ull, next = ~0ull;  // the interface's list of the values it counts
    std::uint64_t iface = 0;                   // the movie's object interface
    std::uint32_t type = 0, pad = 0;
    std::uint64_t data = 0, aux = 0;
};
constexpr std::uint32_t kTypeMask = 0x8f, kManaged = 0x40, kDisplayObject = 10;
// The object interface's methods, by their place in its vtable.
constexpr std::uint64_t kObjectRelease = 0x18;   // (interface, value, data)
constexpr std::uint64_t kGetMember = 0x28;       // (interface, data, name, value out, a display object's)
constexpr std::uint64_t kGetDisplayInfo = 0xe0;  // (interface, data, info out)
constexpr std::uint64_t kSetDisplayInfo = 0xe8;  // (interface, data, info): the members its flags name

// GFx::Value::DisplayInfo, as sub_2369050 (the game's own set-position) lays it out.
struct alignas(16) DisplayInfo {
    double x = 0, y = 0, rotation = 0, x_scale = 0, y_scale = 0, alpha = 0, z = 0, x_rotation = 0, y_rotation = 0, z_scale = 0,
           field_of_view = 0, unused = 0;
    float view[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    float projection[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    std::uint32_t edge_aa = 0;
    std::uint16_t given = 0;  // 1 x, 2 y
    std::uint8_t visible = 0;
};
static_assert(offsetof(DisplayInfo, view) == 0x60 && offsetof(DisplayInfo, projection) == 0x90 && offsetof(DisplayInfo, given) == 0xd4 &&
              offsetof(DisplayInfo, visible) == 0xd6 && sizeof(DisplayInfo) == 0xe0);
constexpr std::uint16_t kGivenPosition = 3;

// Where the pieces should be: margins(), both floats in one word (0: their own
// places), from the setting and the screen's size, which change on threads of
// their own.
std::atomic<std::uint64_t> g_want{0};
std::mutex g_want_mu;
bool g_anchored = false;
std::uint32_t g_width = 0, g_height = 0;

std::uint64_t pack(const Margins& m) {
    std::uint64_t v = 0;
    std::memcpy(&v, &m, sizeof(v));
    return v;
}
Margins unpack(std::uint64_t v) {
    Margins m;
    std::memcpy(&m, &v, sizeof(v));
    return m;
}
static_assert(sizeof(Margins) == sizeof(std::uint64_t));

// With g_want_mu held.
void want_changed() { g_want.store(g_anchored ? pack(margins(g_width, g_height)) : 0, std::memory_order_release); }

// The HUDs with moved pieces. One is alive at a time but for the change of one
// for the next at a load. A HUD's entry is its update's alone; only `hud` is
// cleared by the constructor, for a HUD made where an earlier one was.
struct Hud {
    std::atomic<std::uint64_t> hud{0};
    Places places;
};
constexpr int kHuds = 4;
Hud g_huds[kHuds];
std::atomic<unsigned> g_next{0};

GUEST_ABI std::int64_t hud_make_hook(std::uint64_t, std::uint64_t* saved) {
    for (Hud& h : g_huds) {
        std::uint64_t was = saved[5];  // rdi: the HUD
        h.hud.compare_exchange_strong(was, 0);
    }
    return 0;
}

template <class T>
T at(std::uint64_t a) {
    T v;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(a)), sizeof(v));
    return v;
}

template <class... A>
bool call(const Value& v, std::uint64_t method, A... a) {
    void* fn = reinterpret_cast<void*>(static_cast<std::uintptr_t>(at<std::uint64_t>(at<std::uint64_t>(v.iface) + method)));
    return (hle_call_guest<std::int64_t>(fn, v.iface, a...) & 0xff) != 0;
}

void release(Value& v) {
    if (v.type & kManaged) call(v, kObjectRelease, &v, v.data);
    v.type = 0;
}

// The clip `path` names from the HUD's root, or an empty value. The caller
// releases it, where it is: the interface may keep a managed one in a list.
void find_clip(std::uint64_t hud, const char* path, Value& out) {
    Value at_root;
    std::memcpy(&at_root, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(hud + kHudRoot)), sizeof(at_root));
    Value step[2];
    const Value* parent = &at_root;
    for (int k = 0;; k ^= 1) {
        char name[32];
        std::size_t n = 0;
        while (*path && *path != '/' && n + 1 < sizeof(name)) name[n++] = *path++;
        name[n] = 0;
        const bool last = *path != '/';
        Value& v = last ? out : step[k];
        if ((parent->type & kTypeMask) == kDisplayObject) call(*parent, kGetMember, parent->data, &name[0], &v, 1);
        release(step[k ^ 1]);
        if (last) return;
        parent = &v;
        ++path;
    }
}

void move(std::uint64_t hud, Hud& h, const Margins& m) {
    int missing = 0;
    const auto with = [&](int i, auto&& fn) {
        Value v;
        find_clip(hud, kPieces[i].clip, v);
        const bool ok = (v.type & kTypeMask) == kDisplayObject && fn(v);
        release(v);
        return ok;
    };
    const int moved = place(
        h.places, m,
        [&](int i, double* x, double* y) {
            DisplayInfo d;
            const bool ok = with(i, [&](Value& v) { return call(v, kGetDisplayInfo, v.data, &d); });
            *x = d.x;
            *y = d.y;
            missing += ok ? 0 : 1;
            return ok;
        },
        [&](int i, double x, double y) {
            DisplayInfo d;
            d.x = x;
            d.y = y;
            d.given = kGivenPosition;
            return with(i, [&](Value& v) { return call(v, kSetDisplayInfo, v.data, &d); });
        });
    host_log("hud: %d pieces %s (%.0f across, %.0f up and down, in stage pixels)%s", moved,
             m.any() ? "at the screen's edges" : "at their own places again", static_cast<double>(m.x), static_cast<double>(m.y),
             missing ? " - some of the clips are not in this movie" : "");
}

void settings_changed(const HostSettings& s) {
    std::lock_guard<std::mutex> lk(g_want_mu);
    g_anchored = s.hud_anchored;
    want_changed();
}

}  // namespace

void hud_layout_screen(std::uint32_t w, std::uint32_t h) {
    std::lock_guard<std::mutex> lk(g_want_mu);
    g_width = w;
    g_height = h;
    want_changed();
}

float hud_layout_side_margin() { return unpack(g_want.load(std::memory_order_relaxed)).x; }

void hud_layout_updated(std::uint64_t hud) {
    const std::uint64_t want = g_want.load(std::memory_order_acquire);
    Hud* h = nullptr;
    for (Hud& k : g_huds)
        if (k.hud.load(std::memory_order_relaxed) == hud) h = &k;
    if (!h) {
        if (!want) return;  // a HUD at its own places
        h = &g_huds[g_next.fetch_add(1) % kHuds];
        h->places = Places{};
        h->hud.store(hud, std::memory_order_relaxed);
    }
    if (pack(h->places.at) != want) move(hud, *h, unpack(want));
}

void hud_layout_install(ElfImage* image) {
    const std::uint64_t at = image->mem.slide + (kHudMake - kPreferredGuestSlide);
    if (!engine_prologue_hook(image, at, kHudMakePrologue, sizeof(kHudMakePrologue), reinterpret_cast<void*>(&hud_make_hook))) {
        host_log("hud: 0x%llx is not the HUD's constructor; HUD layout stays Centered", static_cast<unsigned long long>(kHudMake));
        return;
    }
    host_settings_listen(&settings_changed);
}
