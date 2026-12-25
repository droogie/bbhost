#pragma once
// The characters' capture in a finished vertex module. Every plain vertex stage
// can store its clip positions for the upscaler's motion
// (gcn::TranslateOptions::capture_position), and does where
// StageParams::lds_address is not 0: in the few dozen draws a frame of what
// moves (upscale_capture_draw_locked), in no other. But a stage that may write
// memory is another stage to a driver, whoever draws with it. RADV culls no
// triangle in it: on RDNA 1 and 2 under Linux, the Steam Deck among them, every
// triangle of the world's meshes went to the rasterizer, three in four of them
// turned away or off the screen.
//
// So a stage is handed to the driver without it: what compares that address
// with 0 answers as for an address of 0, and the driver drops the store behind.
// One word of the module changes, as it is handed over; nothing that the
// translation cache, the manifests or an edited shader hold does. A draw that
// is captured has a pipeline of its own, whose stage keeps the store
// (GfxPipeline::capture_variant). keep() marks that stage's words, so that they
// are not the plain stage's: every cache here knows a stage by its words.
//
// tests/vertex_capture_test.cpp.
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace vertex_capture {

// Where the address lies in the parameters' block, set 0 binding 0 (gcn::StageParams).
constexpr std::uint32_t kAddressOffset = 8;
// The mark: the lower half of the generator's word, its version, which says nothing about what the module does.
constexpr std::uint32_t kKept = 0xca97;

inline bool kept(const std::vector<std::uint32_t>& w) { return w.size() > 5 && (w[2] & 0xffffu) == kKept; }

// Calls found(at, address) for each comparison of the address with 0: the word that names the 0, and the address's id.
// False: not a module of one vertex stage, or not one a walk gets through.
template <class F>
bool each_test(const std::vector<std::uint32_t>& w, F&& found) {
    using Id = std::uint32_t;
    if (w.size() < 5 || w[0] != 0x07230203u) return false;
    int entries = 0;
    std::unordered_map<Id, int> bound_at;       // a variable -> 1 set 0, 2 binding 0
    std::unordered_map<Id, Id> member;          // a struct -> its member at the address's offset
    std::unordered_map<Id, Id> points_to;       // a pointer's type
    std::unordered_map<Id, Id> variable;        // -> its type
    std::unordered_map<Id, std::uint32_t> number;  // constants of one word
    std::unordered_set<Id> wide, zero, place, address;  // the type of a 64-bit integer; its 0; the address's pointers; it
    for (std::size_t i = 5; i < w.size();) {
        const std::uint32_t n = w[i] >> 16, op = w[i] & 0xffffu;
        if (!n || n > w.size() - i) return false;
        const std::uint32_t* a = &w[i];
        switch (op) {
        case 15:  // OpEntryPoint
            if (n < 4 || a[1] != 0 /* Vertex */) return false;
            ++entries;
            break;
        case 71:  // OpDecorate: DescriptorSet, Binding
            if (n == 4 && a[3] == 0 && (a[2] == 34 || a[2] == 33)) bound_at[a[1]] |= a[2] == 34 ? 1 : 2;
            break;
        case 72:  // OpMemberDecorate Offset
            if (n == 5 && a[3] == 35 && a[4] == kAddressOffset) member[a[1]] = a[2];
            break;
        case 21:  // OpTypeInt
            if (n == 4 && a[2] == 64) wide.insert(a[1]);
            break;
        case 32:  // OpTypePointer
            if (n == 4) points_to[a[1]] = a[3];
            break;
        case 43:  // OpConstant
            if (n == 4) number[a[2]] = a[3];
            if (n == 5 && wide.count(a[1]) && !a[3] && !a[4]) zero.insert(a[2]);
            break;
        case 46:  // OpConstantNull
            if (n == 3 && wide.count(a[1])) zero.insert(a[2]);
            break;
        case 59:  // OpVariable
            if (n >= 4) variable[a[2]] = a[1];
            break;
        case 65: case 66: {  // OpAccessChain, OpInBoundsAccessChain
            const auto v = n == 5 ? variable.find(a[3]) : variable.end();
            const auto b = n == 5 ? bound_at.find(a[3]) : bound_at.end();
            if (v == variable.end() || b == bound_at.end() || b->second != 3) break;
            const auto t = points_to.find(v->second);
            const auto k = number.find(a[4]);
            if (t == points_to.end() || k == number.end()) break;
            const auto m = member.find(t->second);
            if (m != member.end() && m->second == k->second) place.insert(a[2]);
            break;
        }
        case 61:  // OpLoad
            if (n >= 4 && place.count(a[3])) address.insert(a[2]);
            break;
        case 170: case 171:  // OpIEqual, OpINotEqual
            if (n != 5) break;
            if (address.count(a[3]) && zero.count(a[4])) found(i + 4, a[3]);
            else if (zero.count(a[3]) && address.count(a[4])) found(i + 3, a[4]);
            break;
        default: break;
        }
        i += n;
    }
    return entries == 1;
}

// `out`: `in` without its store. False, `out` as it was, where there is none, or where it stays (keep()).
inline bool off(const std::vector<std::uint32_t>& in, std::vector<std::uint32_t>& out) {
    if (kept(in)) return false;
    std::vector<std::pair<std::size_t, std::uint32_t>> tests;
    if (!each_test(in, [&](std::size_t at, std::uint32_t address) { tests.emplace_back(at, address); }) || tests.empty()) return false;
    out = in;
    for (const auto& [at, address] : tests) out[at] = address;  // (the address compared with itself)
    return true;
}

// Marks a module whose store stays; false, the module as it was, where it has none.
inline bool keep(std::vector<std::uint32_t>& w) {
    bool any = false;
    if (!each_test(w, [&](std::size_t, std::uint32_t) { any = true; }) || !any) return false;
    w[2] = (w[2] & 0xffff0000u) | kKept;
    return true;
}

}  // namespace vertex_capture
