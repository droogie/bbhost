// The world's characters, read out of the game's memory (tests/chr_sets_test.cpp): host/plugins.cpp's chr_list and the
// checks beside it.
//
// Every read is a checked one - a set can change under a load - and under Windows a checked read is a system call, about
// 0.6 us whether it brings 4 bytes or 100 KiB. The sets hold thousands of places, nearly all of them empty. Read place by
// place and field by field the list took 13 ms there, on the game's main loop: Boss Rush asks for it once a second in a
// fight, and every frame while a chalice boss is held at its health. Here a table comes in one read, and a character in
// six or seven.
//
// `read(at, out, bytes)` copies guest memory and returns whether all of it was there. Offsets: include/bbhost/engine
// (sprj/world_chr_man.hpp, chr_set.hpp, chr_ins.hpp, chr_module.hpp).
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

#include "bbhost_plugin.h"

namespace bbhost::chr_sets {

inline constexpr std::size_t kSets = 0x3e;         // ChrSet pointers at WorldChrMan+0x850, by a handle's bits 14-19
inline constexpr std::size_t kPlace = 0x38;        // a set's place; the character's pointer is its first field
inline constexpr std::uint32_t kPlacesMost = 4096;  // a set that says more isn't one

// Each character the sets hold, in their order, one held by two sets twice: fn(ins) until it returns false. Returns
// false when it was stopped.
template <class Read, class Fn>
bool each(std::uint64_t man, Read&& read, Fn&& fn) {
    std::uint64_t sets[kSets] = {};
    if (!man || !read(man + 0x850, sets, sizeof(sets))) return true;
    thread_local std::vector<std::uint8_t> places;
    for (const std::uint64_t set : sets) {
        struct {
            std::uint32_t places, pad;
            std::uint64_t at;
        } head{};
        if (!set || !read(set, &head, sizeof(head)) || !head.at || head.places > kPlacesMost) continue;
        const std::size_t bytes = head.places * kPlace;
        if (places.size() < bytes) places.resize(bytes);
        const bool whole = bytes == 0 || read(head.at, places.data(), bytes);
        for (std::uint32_t k = 0; k < head.places; ++k) {
            std::uint64_t ins = 0;
            // A table with a hole in it: each place by itself, as far as it is there.
            if (whole) std::memcpy(&ins, places.data() + k * kPlace, sizeof(ins));
            else if (!read(head.at + k * kPlace, &ins, sizeof(ins))) continue;
            if (ins && !fn(ins)) return false;
        }
    }
    return true;
}

// A character's fields for the plugins' list; false when it isn't there. `player_vtable`: the main player's, whose
// kind has no NpcParam row.
template <class Read>
bool fill(std::uint64_t ins, std::uint64_t player_vtable, Read&& read, BbChr* c) {
    const auto field = [](const auto& from, std::size_t base, std::size_t at, auto* out) { std::memcpy(out, from + (at - base), sizeof(*out)); };
    std::uint8_t head[0x90];
    std::uint64_t vt = 0;
    if (!ins || !read(ins, head, sizeof(head))) return false;
    field(head, 0, 0, &vt);
    if (!vt) return false;
    *c = BbChr{};
    c->ins = reinterpret_cast<void*>(static_cast<std::uintptr_t>(ins));
    field(head, 0, 0x08, &c->handle);
    field(head, 0, 0x78, &c->chr_type);
    field(head, 0, 0x88, &c->team_type);
    c->npc_param = -1;
    std::uint8_t refs[0x20];
    if (!read(ins + 0x3b0, refs, sizeof(refs))) return true;
    std::uint64_t modules = 0, ref = 0, data = 0, phys = 0;
    field(refs, 0x3b0, 0x3b0, &modules);
    if (vt != player_vtable) {
        // NpcIns+0x3c8: the NpcParam reference its constructor fills (an id, then the row at +8; 0x1ce4870).
        std::int32_t id = -1;
        field(refs, 0x3b0, 0x3c8, &ref);
        if (ref && read(ref, &id, sizeof(id))) c->npc_param = id;
    }
    std::uint8_t mods[0x50];
    if (modules && read(modules + 0x20, mods, sizeof(mods))) {
        field(mods, 0x20, 0x20, &data);
        field(mods, 0x20, 0x68, &phys);
    }
    std::uint8_t d[0x80];
    if (data && read(data + 0xf8, d, sizeof(d))) {
        field(d, 0xf8, 0xf8, &c->hp);
        field(d, 0xf8, 0xfc, &c->max_hp);
        // The character id ("c2560"): a small-string wide string at +0x158.
        std::uint16_t w[16] = {};
        std::uint64_t text = 0, len = 0, cap = 0;
        field(d, 0xf8, 0x158, &text);
        field(d, 0xf8, 0x168, &len);
        field(d, 0xf8, 0x170, &cap);
        if (len && len <= 16) {
            bool ok = true;
            if (cap <= 7) std::memcpy(w, d + (0x158 - 0xf8), 16);
            else ok = text && read(text, w, len * 2);
            if (ok && w[0] == 'c') {
                for (std::uint64_t i = 1; i < len && w[i] >= '0' && w[i] <= '9'; ++i) c->model = c->model * 10 + (w[i] - '0');
            }
        }
    }
    if (phys) read(phys + 0x1e0, c->pos, sizeof(c->pos));
    return true;
}

}  // namespace bbhost::chr_sets
