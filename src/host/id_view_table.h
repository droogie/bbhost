// Where the views kept by their GX id lie (textures.cpp, g_id_views), with no Vulkan in it.
//
// The table is indexed by the id's low bits. Ids are given in order over the
// whole session, to every object GX makes, so which of a frame's views share a
// place is a matter of the run. With one place an id, two views bound in one
// frame that shared it took turns in it, and each binding of either resolved
// its T# again: 1 to 85 of them a flip at the same spot from run to run, 4-5 us
// each of the submitting thread (the surface looked up by its address, the
// entry written and published). An id has two places: its own, and the one half
// the table away. The first is where it is looked for first and where it goes
// when that is free, so a view that meets no other costs one line, as before.
//
// tests/id_view_table_test.cpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace id_views {

constexpr std::size_t kPlaces = 16384;  // a power of two

inline std::size_t own_place(std::uint32_t id) { return id & (kPlaces - 1); }
inline std::size_t other_place(std::uint32_t id) { return own_place(id) ^ (kPlaces / 2); }

// The entry that holds `id`, whatever its epoch; else the one at the id's own
// place, whose id is another's (or 0, nobody's).
template <class Entry>
inline Entry& find(Entry* table, std::uint32_t id) {
    Entry& own = table[own_place(id)];
    if (own.id == id) [[likely]] return own;
    Entry& other = table[other_place(id)];
    return other.id == id ? other : own;
}

// Where `id`'s entry is written: over the one it has; else at its own place,
// or at the other one when only that is free (nobody's, or of an epoch gone
// by); else over the entry of the two that was refreshed longer ago - one in
// use is refreshed again at least every kStaticRecheckMs (textures.cpp).
// `refreshed` is a recording's number (its low 32 bits).
template <class Entry>
inline Entry& place(Entry* table, std::uint32_t id, std::uint32_t epoch) {
    Entry& own = table[own_place(id)];
    if (own.id == id) return own;
    Entry& other = table[other_place(id)];
    if (other.id == id) return other;
    if (!own.id || own.epoch != epoch) return own;
    if (!other.id || other.epoch != epoch) return other;
    return static_cast<std::int32_t>(other.refreshed - own.refreshed) < 0 ? other : own;
}

// A view that takes turns. Two targets a copy left unmade joins exchange their
// images once a frame (render.cpp, BBHOST_COPY_ELIDE), so the view a target's
// id names is one of two, the other one each frame. A pool's draw is recorded
// ahead of the submitting thread, often before the exchange its place in the
// frame comes after, and took the view from before it: found out where the
// draw was to be spliced, and drawn again there in order.
//
// A publication keeps the view before (`alt`) and the frame it was made in,
// and says whether the two take turns: a frame after the last change it
// changed back. A draw called an odd number of frames after it then takes the
// view before. A wrong guess is found as the old one was: the splice compares
// the view the draw was recorded with against the one at its place.
//
// `p`: the publication about to be made (its view, slot and frame set); `was`:
// the id's last one with the same flags, or null.
template <class Pub>
inline void follow_turns(Pub& p, const Pub* was) {
    if (!was) return;
    if (was->view == p.view) {
        // Resolved again to the view it had. Within a frame nothing has moved; in a later one no exchange came between.
        p.alt = was->alt;
        p.alt_slot = was->alt_slot;
        p.turns = was->turns && p.frame == was->frame;
        return;
    }
    p.turns = was->alt == p.view && p.frame == was->frame + 1;
    p.alt = was->view;
    p.alt_slot = was->slot;
}
// Whether a draw called in frame `frame` takes the view before.
template <class Pub>
inline bool takes_alt(const Pub& p, std::uint32_t frame) {
    return p.turns && ((frame - p.frame) & 1u) != 0;
}

// What an entry's view becomes when two targets alike exchange their images:
// `was` holds the views of the image it names a view of, `now` those of the
// other image, by the same keys (textures.cpp, render_target_view). Null when
// `was` has no such view or `now` none of its key yet.
template <class Views>
inline typename Views::mapped_type exchanged(const Views& was, const Views& now, typename Views::mapped_type view) {
    for (const auto& [key, v] : was) {
        if (v != view) continue;
        const auto it = now.find(key);
        return it == now.end() ? typename Views::mapped_type{} : it->second;
    }
    return typename Views::mapped_type{};
}

// The places of a table whose entry names a render target's view: what an
// exchange of two targets' images has to look through, instead of the whole
// table. A place is noted when such an entry is written there; a sweep lets go
// of those it finds holding something else by then.
template <std::size_t Places>
class TargetPlaces {
public:
    void note(std::size_t i) {
        if (listed_[i]) return;
        listed_[i] = 1;
        places_.push_back(static_cast<std::uint32_t>(i));
    }
    bool listed(std::size_t i) const { return listed_[i] != 0; }
    std::size_t size() const { return places_.size(); }
    // `keep(i)` is asked for each place noted, once: whether it still holds a target's live entry.
    template <class Keep>
    void sweep(Keep&& keep) {
        for (std::size_t k = 0; k < places_.size();) {
            const std::uint32_t i = places_[k];
            if (keep(static_cast<std::size_t>(i))) {
                ++k;
                continue;
            }
            listed_[i] = 0;
            places_[k] = places_.back();
            places_.pop_back();
        }
    }

private:
    std::vector<std::uint32_t> places_;
    std::uint8_t listed_[Places] = {};
};

}  // namespace id_views
