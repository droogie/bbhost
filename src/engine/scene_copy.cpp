// The scene's copy left out of the views nobody reads it in (scene_copy.h).
#include "engine/scene_copy.h"

#include "engine/unread_maps.h"
#include "log.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace scene_copy {

int g_mode = unread_maps::mode_of(std::getenv("BBHOST_UNREAD_MAPS"));
std::atomic<std::uint64_t> g_bits{0};

namespace {

using ull = unsigned long long;

constexpr std::size_t kTexture = 0x1060;    // the renderer's copy: its texture object
constexpr std::size_t kTextureView = 0x48;  // a texture object's shader resource view
constexpr std::size_t kViewWords = 0x10;    // a view's descriptor

// The renderers met: the scene's own, a mirror's, a menu's. One more than
// there are places takes the place of the one longest without a view; the
// numbers of a place's views go on, so a copy of the old one still waiting for
// its turn is judged by its own view.
struct Renderer {
    const std::uint8_t* at = nullptr;    // the running thread's alone
    std::uint64_t last = 0;              // its latest view among all of them; the running thread's alone
    std::atomic<std::uint32_t> word{0};  // its texture's; 0: it has none
    std::atomic<bool> outside{false};    // something took the texture outside a view: its copies are all made
    std::atomic<bool> stale{false};      // compare: the last copy in turn would have been left out
    Views views;
};
constexpr int kRenderers = 6;
constexpr int kPlaceShift = 56;  // copied()'s number: the place + 1 above, the view below
Renderer g_renderers[kRenderers];
std::atomic<int> g_running{-1};  // the place of the renderer whose view is being recorded; -1: none
std::atomic<std::uint64_t> g_views{0}, g_copies{0}, g_left{0}, g_recording{0}, g_outside{0}, g_stale_reads{0};

// BBHOST_UNREAD_MAPS_MUTANT=1 with compare: no draw's read is noted, so where
// some effect bends the view the check must count reads.
const bool g_mutant = [] {
    const char* e = std::getenv("BBHOST_UNREAD_MAPS_MUTANT");
    return e && e[0] == '1';
}();

// `r`'s texture is taken outside its views: its copies are made from now on.
void outside(Renderer& r) {
    if (!r.outside.exchange(true, std::memory_order_relaxed)) g_outside.fetch_add(1, std::memory_order_relaxed);
}

std::uint64_t at(std::uint64_t object, std::size_t offset) {
    std::uint64_t v;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(object + offset)), 8);
    return v;
}

}  // namespace

void begin(const std::uint8_t* renderer) {
    if (g_mode == unread_maps::kDrawn) return;
    // The last view never came to its end (the game can give one up at its start): a read noted since is nobody's.
    if (const int last = g_running.exchange(-1, std::memory_order_relaxed); last >= 0 && g_renderers[last].views.taken()) outside(g_renderers[last]);
    if (!renderer) return;
    int k = 0;
    for (int i = 0; i < kRenderers; ++i) {
        if (g_renderers[i].at == renderer) {
            k = i;
            break;
        }
        if (g_renderers[i].last < g_renderers[k].last) k = i;
    }
    Renderer& r = g_renderers[k];
    if (r.at != renderer) {
        r.at = renderer;
        r.outside.store(false, std::memory_order_relaxed);
    }
    const std::uint64_t texture = at(reinterpret_cast<std::uintptr_t>(renderer), kTexture);
    const std::uint64_t view = texture ? at(texture, kTextureView) : 0;
    const std::uint32_t word = view ? static_cast<std::uint32_t>(at(view, kViewWords)) : 0;
    if (r.word.load(std::memory_order_relaxed) != word) {
        // The memory is this one's alone from here on, and what lies in it: a renderer that went (each loading screen
        // makes a new one) leaves its texture's to the next.
        bool stale = false;
        for (Renderer& x : g_renderers) {
            if (!word || x.word.load(std::memory_order_relaxed) != word) continue;
            x.word.store(0, std::memory_order_relaxed);
            stale = x.stale.load(std::memory_order_relaxed) || stale;
        }
        r.stale.store(stale, std::memory_order_relaxed);
        r.word.store(word, std::memory_order_relaxed);
        std::uint64_t bits = 0;
        for (const Renderer& x : g_renderers) {
            if (const std::uint32_t w = x.word.load(std::memory_order_relaxed)) bits |= bit(w);
        }
        g_bits.store(bits, std::memory_order_relaxed);
    }
    r.last = g_views.fetch_add(1, std::memory_order_relaxed) + 1;
    r.views.begin();
    g_running.store(k, std::memory_order_release);
}

void recorded() {
    if (const int k = g_running.exchange(-1, std::memory_order_relaxed); k >= 0) g_renderers[k].views.recorded();
}

void read_one(std::uint32_t word) {
    if (!word || g_mutant) return;
    const int running = g_running.load(std::memory_order_acquire);
    for (int k = 0; k < kRenderers; ++k) {
        Renderer& r = g_renderers[k];
        if (r.word.load(std::memory_order_relaxed) != word) continue;
        if (k == running) {
            r.views.read();
        } else {
            outside(r);
        }
    }
}

std::uint64_t copied(std::uint64_t to) {
    const std::uint32_t word = static_cast<std::uint32_t>(to >> 8);
    if (!word || (to & 0xff) || !(g_bits.load(std::memory_order_relaxed) & bit(word))) return 0;
    const int k = g_running.load(std::memory_order_acquire);
    if (k < 0 || g_renderers[k].word.load(std::memory_order_relaxed) != word) return 0;
    return static_cast<std::uint64_t>(k + 1) << kPlaceShift | g_renderers[k].views.view();
}

bool made(std::uint64_t copy) {
    if (!copy) return true;
    Renderer& r = g_renderers[(copy >> kPlaceShift) - 1];
    const Views::Why why = r.views.why(copy & ((1ull << kPlaceShift) - 1));
    const bool left = why == Views::kUnread && !r.outside.load(std::memory_order_relaxed);
    g_copies.fetch_add(1, std::memory_order_relaxed);
    if (why == Views::kRecording) g_recording.fetch_add(1, std::memory_order_relaxed);
    if (left) g_left.fetch_add(1, std::memory_order_relaxed);
    if (g_mode != unread_maps::kCompare) return !left;
    r.stale.store(left, std::memory_order_relaxed);
    return true;
}

void drawn(const char* pipeline, const std::uint64_t* sampled, std::size_t n) {
    for (Renderer& r : g_renderers) {
        const std::uint64_t memory = static_cast<std::uint64_t>(r.word.load(std::memory_order_relaxed)) << 8;
        if (!memory || !r.stale.load(std::memory_order_relaxed)) continue;
        for (std::size_t i = 0; i < n; ++i) {
            if (sampled[i] != memory) continue;
            if (g_stale_reads.fetch_add(1, std::memory_order_relaxed) < 16)
                host_log("graphics: the scene's copy: %s reads the one at 0x%llx, which would have been left out", pipeline,
                         static_cast<ull>(memory));
            break;
        }
    }
}

std::string report() {
    const std::uint64_t copies = g_copies.load(std::memory_order_relaxed);
    if (!copies) return {};
    const bool compare = g_mode == unread_maps::kCompare;
    char buf[400];
    const int n = std::snprintf(buf, sizeof(buf),
                                "the scene's copy (BBHOST_UNREAD_MAPS=%s): %llu in %llu views, %llu %s (no draw of the view reads them), %llu made "
                                "with the view still being recorded, %llu renderers whose copy is read outside a view",
                                compare ? "compare" : "1", static_cast<ull>(copies), static_cast<ull>(g_views.load(std::memory_order_relaxed)),
                                static_cast<ull>(g_left.load(std::memory_order_relaxed)), compare ? "to be left out" : "left out",
                                static_cast<ull>(g_recording.load(std::memory_order_relaxed)),
                                static_cast<ull>(g_outside.load(std::memory_order_relaxed)));
    if (compare && n > 0 && static_cast<std::size_t>(n) < sizeof(buf))
        std::snprintf(buf + n, sizeof(buf) - n, "; draws that read one of those %llu",
                      static_cast<ull>(g_stale_reads.load(std::memory_order_relaxed)));
    return buf;
}

}  // namespace scene_copy
