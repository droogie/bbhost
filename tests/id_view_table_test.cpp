// Where the views kept by their GX id lie (host/id_view_table.h).
//
//  - An entry written for an id is found by it, at its own place or the other
//    one, and an id never has two; an id with none finds another's entry or
//    nobody's, never one of its own id.
//  - Two views that share a place both stay: the bindings of a frame that
//    takes turns between them resolve neither again.
//  - An entry of an epoch gone by is written over first; of two live ones the
//    one refreshed longer ago goes, also across the recording number's wrap.
//  - Against a model (a map of what was written last for each id and has not
//    been written over since) over random ids, epochs and recordings.
//  - A view that takes turns: with two images exchanged once a frame, a draw
//    recorded any number of frames after the publication it reads gets the
//    view (and slot) its own frame will have; one that never changes, changes
//    now and then, or goes round three images is never guessed at, and a
//    pattern broken for a frame is taken up again after it came back.
//  - An exchange of two targets' images: a view of one becomes the other's of
//    the same key, both ways; one of no such key, or of neither, none.
//  - The list of targets' places: every live target entry's place is in it
//    whatever was written over what, a sweep asks each place once, and lets go
//    of exactly those not kept.
#include "host/id_view_table.h"

#include <cstdio>
#include <map>
#include <memory>
#include <random>
#include <set>

namespace {

int g_failures = 0;
#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            std::printf("%s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_failures;                                                \
        }                                                                \
    } while (0)

struct Entry {
    std::uint32_t id = 0, epoch = 0, refreshed = 0, view = 0;
    bool target = false;
};
using Table = std::unique_ptr<Entry[]>;
Table table() { return Table(new Entry[id_views::kPlaces]()); }

constexpr std::uint32_t kHalf = id_views::kPlaces / 2;

void write(Entry* t, std::uint32_t id, std::uint32_t epoch, std::uint32_t refreshed, std::uint32_t view) {
    Entry& e = id_views::place(t, id, epoch);
    e = Entry{};
    e.id = id;
    e.epoch = epoch;
    e.refreshed = refreshed;
    e.view = view;
}

// A frame's bindings in turn: how many of them resolve again.
int turns(std::uint32_t a, std::uint32_t b, std::uint32_t c = 0) {
    Table t = table();
    int resolved = 0;
    for (int k = 0; k < 100; ++k) {
        for (const std::uint32_t id : {a, b, c}) {
            if (!id) continue;
            Entry& e = id_views::find(t.get(), id);
            if (e.id == id && e.epoch == 1) {
                e.refreshed = static_cast<std::uint32_t>(k);
                continue;
            }
            ++resolved;
            write(t.get(), id, 1, static_cast<std::uint32_t>(k), id);
        }
    }
    return resolved;
}

void test_places() {
    const std::uint32_t n = static_cast<std::uint32_t>(id_views::kPlaces);
    CHECK(id_views::own_place(5) == 5 && id_views::own_place(5 + n) == 5);
    CHECK(id_views::other_place(5) == 5 + kHalf && id_views::other_place(5 + kHalf) == 5);
    CHECK(turns(5, 6) == 2);
    CHECK(turns(5, 5 + n) == 2);          // the same place
    CHECK(turns(5, 5 + kHalf) == 2);      // each other's other place
    CHECK(turns(5, 5 + 7 * n) == 2);
    CHECK(turns(5, 5 + n, 6) == 3);
    CHECK(turns(5, 5 + n, 5 + 2 * n) > 3);  // three in two places still take turns

    // Alone it lies at its own place.
    Table t = table();
    write(t.get(), 77, 1, 10, 1);
    CHECK(t[77].id == 77);
    // Its own place taken by a live one: the other; found there.
    write(t.get(), 77 + n, 1, 11, 2);
    CHECK(t[77].id == 77 && t[77 + kHalf].id == 77 + n);
    CHECK(id_views::find(t.get(), 77 + n).view == 2 && id_views::find(t.get(), 77).view == 1);
    // Written again it stays where it is.
    write(t.get(), 77 + n, 1, 12, 3);
    CHECK(t[77].id == 77 && t[77 + kHalf].view == 3);
    // A third: the one refreshed longer ago goes.
    write(t.get(), 77 + 2 * n, 1, 13, 4);
    CHECK(t[77].id == 77 + 2 * n && t[77 + kHalf].id == 77 + n);
    // Of an epoch gone by first, at its own place before the other.
    write(t.get(), 77 + 3 * n, 2, 14, 5);
    CHECK(t[77].id == 77 + 3 * n && t[77 + kHalf].id == 77 + n);
    write(t.get(), 77, 2, 15, 6);
    CHECK(t[77].id == 77 + 3 * n && t[77 + kHalf].id == 77);
    // An id whose own entry is of an epoch gone by is written there, not beside it.
    write(t.get(), 77, 3, 16, 7);
    CHECK(t[77 + kHalf].id == 77 && t[77 + kHalf].epoch == 3 && t[77].id == 77 + 3 * n);
    // The recording's number past its wrap is the later one.
    t = table();
    write(t.get(), 9, 1, 0xfffffff0u, 1);
    write(t.get(), 9 + n, 1, 5, 2);
    write(t.get(), 9 + 2 * n, 1, 6, 3);
    CHECK(t[9].id == 9 + 2 * n && t[9 + kHalf].id == 9 + n);
}

void test_model() {
    std::mt19937 rng(41);
    Table t = table();
    std::map<std::uint32_t, Entry> model;  // by id: what was written last, while it has not been written over
    std::uint32_t epoch = 1, recording = 0xffffff00u;
    int found = 0, evicted = 0;
    for (int k = 0; k < 400000; ++k) {
        recording += rng() % 2;
        if (rng() % 5000 == 0) ++epoch;
        // Few places, so they meet.
        const std::uint32_t id = 1 + rng() % 24 + (rng() % 12) * kHalf;
        Entry& e = id_views::find(t.get(), id);
        const auto m = model.find(id);
        CHECK((e.id == id) == (m != model.end()));
        if (e.id == id) {
            CHECK(e.view == m->second.view && e.epoch == m->second.epoch);
            ++found;
            if (e.epoch == epoch) {
                e.refreshed = m->second.refreshed = recording;
                continue;
            }
        }
        const Entry& to = id_views::place(t.get(), id, epoch);
        if (to.id && to.id != id) {
            // What goes: a stale one, or the older of two live ones.
            const Entry& own = t[id_views::own_place(id)];
            const Entry& other = t[id_views::other_place(id)];
            const Entry& stays = &to == &own ? other : own;
            CHECK(to.epoch != epoch || (stays.id && stays.epoch == epoch && static_cast<std::int32_t>(stays.refreshed - to.refreshed) >= 0));
            model.erase(to.id);
            ++evicted;
        }
        const std::uint32_t view = static_cast<std::uint32_t>(k) + 1;
        write(t.get(), id, epoch, recording, view);
        Entry w;
        w.id = id, w.epoch = epoch, w.refreshed = recording, w.view = view;
        model[id] = w;
        int copies = 0;
        for (const std::size_t p : {id_views::own_place(id), id_views::other_place(id)}) copies += t[p].id == id;
        CHECK(copies == 1);
        if (g_failures > 20) return;
    }
    CHECK(found > 10000 && evicted > 1000);
}

void test_targets() {
    std::mt19937 rng(4141);
    Table t = table();
    auto list = std::make_unique<id_views::TargetPlaces<id_views::kPlaces>>();
    std::uint32_t epoch = 1;
    std::size_t largest = 0;
    for (int k = 0; k < 200000; ++k) {
        const std::uint32_t id = 1 + rng() % 64 + (rng() % 6) * kHalf;
        Entry& e = id_views::place(t.get(), id, epoch);
        e = Entry{};
        e.id = id;
        e.epoch = epoch;
        e.refreshed = static_cast<std::uint32_t>(k);
        e.target = rng() % 3 == 0;
        if (e.target) list->note(static_cast<std::size_t>(&e - t.get()));
        if (rng() % 3000 == 0) ++epoch;
        if (rng() % 100) continue;
        // An exchange: every live target entry of some ids goes, found through the list alone.
        std::set<std::size_t> want, asked;
        const std::uint32_t gone = rng() % 8;
        for (std::size_t i = 0; i < id_views::kPlaces; ++i) {
            const Entry& x = t[i];
            if (x.id && x.epoch == epoch && x.target) {
                CHECK(list->listed(i));
                if (x.id % 8 == gone) want.insert(i);
            }
        }
        std::set<std::size_t> did, kept;
        list->sweep([&](std::size_t i) {
            CHECK(asked.insert(i).second);
            Entry& x = t[i];
            if (!x.id || x.epoch != epoch || !x.target) return false;
            if (x.id % 8 != gone) {
                kept.insert(i);
                return true;
            }
            x.epoch = 0;
            did.insert(i);
            return false;
        });
        CHECK(did == want);
        CHECK(list->size() == kept.size());
        for (const std::size_t i : kept) CHECK(list->listed(i));
        for (const std::size_t i : did) CHECK(!list->listed(i));
        largest = std::max(largest, list->size());
        if (g_failures > 20) return;
    }
    CHECK(largest > 8);
}

struct Pub {
    std::uint32_t view = 0, slot = 0, alt = 0, alt_slot = 0, frame = 0;
    bool turns = false;
};
Pub publish(const Pub* was, std::uint32_t frame, std::uint32_t view) {
    Pub p;
    p.view = view;
    p.slot = view + 1000;
    p.frame = frame;
    id_views::follow_turns(p, was);
    return p;
}
std::uint32_t taken(const Pub& p, std::uint32_t frame) {
    const bool alt = id_views::takes_alt(p, frame);
    CHECK((alt ? p.alt_slot : p.slot) == (alt ? p.alt : p.view) + 1000);
    return alt ? p.alt : p.view;
}

void test_turns() {
    // Two images, one exchange a frame, across the frame number's wrap.
    std::uint32_t frame = 0xfffffffau;
    const auto view = [](std::uint32_t f) { return f & 1u ? 11u : 22u; };
    Pub p = publish(nullptr, frame, view(frame));
    CHECK(!p.turns && taken(p, frame + 1) == view(frame));
    p = publish(&p, frame + 1, view(frame + 1));
    CHECK(!p.turns);  // one change is no pattern
    for (std::uint32_t f = frame + 2; f != frame + 40; ++f) {
        p = publish(&p, f, view(f));
        CHECK(p.turns);
        for (std::uint32_t ahead = 0; ahead < 4; ++ahead) CHECK(taken(p, f + ahead) == view(f + ahead));
        // Resolved again in its frame (every entry let go of): the same.
        p = publish(&p, f, view(f));
        CHECK(p.turns && taken(p, f + 1) == view(f + 1));
    }
    // No exchange for a frame: not guessed at, until it has come back twice.
    p = publish(nullptr, 1, 11);
    p = publish(&p, 2, 22);
    p = publish(&p, 3, 11);
    CHECK(p.turns);
    p = publish(&p, 4, 11);
    CHECK(!p.turns && taken(p, 5) == 11);
    p = publish(&p, 5, 22);
    CHECK(p.turns && taken(p, 6) == 11);  // (it kept the other: one change back is enough)
    // A frame it was not bound in: from the next change on.
    p = publish(&p, 7, 22);
    CHECK(!p.turns);
    p = publish(&p, 9, 11);
    CHECK(!p.turns);
    p = publish(&p, 10, 22);
    CHECK(p.turns);
    // Two exchanges in one frame: not turns by the frame.
    p = publish(&p, 11, 11);
    p = publish(&p, 11, 22);
    CHECK(!p.turns && taken(p, 12) == 22);
    // Never another view, and three in a round.
    p = publish(nullptr, 1, 5);
    for (std::uint32_t f = 2; f < 20; ++f) {
        p = publish(&p, f, 5);
        CHECK(!p.turns && taken(p, f + 1) == 5);
    }
    p = publish(nullptr, 1, 2);
    for (std::uint32_t f = 2; f < 20; ++f) {
        p = publish(&p, f, 1 + f % 3);
        CHECK(!p.turns && taken(p, f + 1) == 1 + f % 3);
    }
}

void test_exchanged() {
    using Views = std::map<std::uint64_t, std::uint32_t>;
    const Views a = {{1, 101}, {2, 102}, {5, 105}}, b = {{1, 201}, {3, 203}, {5, 205}};
    CHECK(id_views::exchanged(a, b, 101u) == 201);
    CHECK(id_views::exchanged(a, b, 105u) == 205);
    CHECK(id_views::exchanged(b, a, 205u) == 105);
    CHECK(id_views::exchanged(a, b, 102u) == 0);  // the other image has no view of its key yet
    CHECK(id_views::exchanged(a, b, 203u) == 0);  // not a view of this image
    CHECK(id_views::exchanged(a, b, 999u) == 0);
    CHECK(id_views::exchanged(Views{}, b, 201u) == 0 && id_views::exchanged(a, Views{}, 101u) == 0);
    // Twice is back where it was.
    for (const auto& [key, v] : a) {
        const std::uint32_t there = id_views::exchanged(a, b, v);
        CHECK(there == (b.contains(key) ? b.at(key) : 0));
        CHECK(!there || id_views::exchanged(b, a, there) == v);
    }
}

}  // namespace

int main() {
    test_places();
    test_model();
    test_targets();
    test_turns();
    test_exchanged();
    if (g_failures) return 1;
    std::printf("id_view_table_test: ok\n");
    return 0;
}
