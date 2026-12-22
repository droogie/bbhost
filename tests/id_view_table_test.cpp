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

}  // namespace

int main() {
    test_places();
    test_model();
    test_targets();
    if (g_failures) return 1;
    std::printf("id_view_table_test: ok\n");
    return 0;
}
