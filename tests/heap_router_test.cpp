// The heap router's code (host/held_memory.h, is_heap_router) recognized in the 1.09 eboot as bbhost loads it - its
// TLS reads moved to GS - and in the file: the four copies of the free that finds a heap by address when it runs, the
// frees of GX's two buffer allocators among them (the default one's vtable 0x57aec90, the constant buffers' 0x575fad0,
// slot 0x70), and nothing else anywhere in the text. The registry holds a released resource's memory only when its
// allocator frees through such a copy (engine/gx_resources.cpp). Skips without the eboot.
#include "host/held_memory.h"

#include "core/tls_rewrite.h"
#include "decomp/eboot_kit.h"

#include <cstdio>
#include <set>

namespace {

constexpr std::uint64_t kTlsVar = 0x57e44a8, kLookup = 0x247b720;
constexpr std::uint64_t kRouters[] = {0x23411d0, 0x23417d0, 0x23bebb0, 0x25b34f0};
// GX's two buffer allocators and their frees (slot 0x70).
constexpr struct {
    std::uint64_t vtable, free;
} kAllocators[] = {{0x57aec90, 0x23bebb0}, {0x575fad0, 0x25b34f0}};
// Not routers: the heap lookup itself, the runtime heap's free and its body, the GPU memory heap's free.
constexpr std::uint64_t kOthers[] = {0x247b720, 0x2483070, 0x2482570, 0x23c4ba0};

int g_failed = 0;
void check(bool ok, const char* what, std::uint64_t at) {
    if (ok) return;
    ++g_failed;
    std::printf("FAIL: %s (0x%llx)\n", what, static_cast<unsigned long long>(at));
}

}  // namespace

int main() {
    const char* const name = "heap_router_test";
    eboot_kit::load(name);
    const std::int64_t gs = tls_gs_mode() ? static_cast<std::int64_t>(tls_gs_disp()) : -1;
    for (const std::uint64_t at : kRouters) {
        check(held_memory::is_heap_router(eboot_kit::at(at), at, kTlsVar, kLookup, gs), "a router, as loaded, not recognized", at);
        const std::uint8_t* file = eboot_kit::file_at(name, at);
        check(file && held_memory::is_heap_router(file, at, kTlsVar, kLookup, -1), "a router, in the file, not recognized", at);
    }
    for (const std::uint64_t at : kOthers)
        check(!held_memory::is_heap_router(eboot_kit::at(at), at, kTlsVar, kLookup, gs), "not a router, taken for one", at);
    // Every place in the text the code is recognized: the four, and no other.
    const eboot_kit::Range text = eboot_kit::text(name);
    std::set<std::uint64_t> found;
    for (std::uint64_t at = text.lo; at + held_memory::kRouterBytes <= text.hi; ++at) {
        const std::uint8_t* p = eboot_kit::at(at);
        if (p[0] != 0x55 || p[1] != 0x48) continue;
        if (held_memory::is_heap_router(p, at, kTlsVar, kLookup, gs)) found.insert(at);
    }
    check(found == std::set<std::uint64_t>(std::begin(kRouters), std::end(kRouters)), "the routers found in the text are not the four",
          found.size());
    // GX's buffer allocators free through two of them.
    for (const auto& a : kAllocators) {
        std::uint64_t target = 0;
        for (const eboot_kit::Relocated& r : eboot_kit::relocated())
            if (r.slot == a.vtable + 0x70) target = r.target;
        check(target == a.free, "an allocator's slot 0x70 is not the router expected", a.vtable);
    }
    if (g_failed) {
        std::printf("heap_router_test: %d failures\n", g_failed);
        return 1;
    }
    std::printf("heap_router_test: ok - %zu routers in the text (TLS reads %s), GX's two buffer allocators free through two of them\n",
                found.size(), gs >= 0 ? "moved to GS" : "through FS");
    return 0;
}
