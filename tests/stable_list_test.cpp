// A list that grows while other threads read it (host/stable_list.h): an entry keeps its address and its content however
// many are added after it, one past the end is none, a full list takes no more, the last may be taken back - and readers
// beside an adding thread find every entry the count holds whole (under the thread and address sanitizers too: a vector
// here moves its entries away from under them).
#include "host/stable_list.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

int g_failed = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failed;
    std::printf("FAIL: %s\n", what);
}

struct Entry {
    std::uint64_t a, b, c;
};
Entry entry(std::uint64_t i) { return Entry{i, i * 3 + 1, ~i}; }
bool whole(const Entry& e, std::uint64_t i) { return e.a == i && e.b == i * 3 + 1 && e.c == ~i; }

void one_thread() {
    static StableList<Entry, 4, 3> l;  // (static: its chunks are never freed)
    check(l.size() == 0 && !l.at(0), "empty: none");
    check(l.push(entry(0)) && l.size() == 1, "one");
    const Entry* const first = l.at(0);
    check(first && whole(*first, 0) && !l.at(1), "its content, and none after it");
    for (std::uint64_t i = 1; i < 12; ++i) check(l.push(entry(i)), "as many as there is room for");
    check(!l.push(entry(12)) && l.size() == 12, "full: no more");
    check(l.at(0) == first && whole(*first, 0), "the first where it was");
    for (std::uint64_t i = 0; i < 12; ++i) check(l.at(i) && whole(*l.at(i), i), "each its own");
    l.pop();
    check(l.size() == 11 && !l.at(11) && l.at(10), "the last taken back");
    check(l.push(entry(77)) && whole(*l.at(11), 77), "... and its place used again");
    static StableList<Entry, 4, 3> none;
    none.pop();
    check(none.size() == 0, "nothing to take back");
}

void threads() {
    constexpr std::size_t kMost = 64 * 256;
    static StableList<Entry, 64, 256> l;
    std::atomic<bool> go{false};
    std::atomic<std::uint64_t> wrong{0}, read{0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&, t] {
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            const Entry* held = nullptr;  // the first entry it met, asked again to the end
            std::uint64_t n = 0;
            for (std::uint64_t k = static_cast<std::uint64_t>(t); l.size() < kMost; k += 7) {
                const std::size_t have = l.size();
                if (!have) continue;
                const std::size_t i = k % 3 ? static_cast<std::size_t>(k * 2654435761u % have) : have - 1;  // (the newest every third time)
                const Entry* const e = l.at(i);
                if (!e || !whole(*e, i)) wrong.fetch_add(1);
                if (!held) held = l.at(0);
                if (!held || !whole(*held, 0)) wrong.fetch_add(1);
                ++n;
            }
            read.fetch_add(n);
        });
    }
    go.store(true, std::memory_order_release);
    for (std::uint64_t i = 0; i < kMost; ++i) {
        if (!l.push(entry(i))) wrong.fetch_add(1);
        if (i % 16 == 0) std::this_thread::yield();
    }
    for (std::thread& t : readers) t.join();
    std::printf("threads: %llu entries read while %zu were added\n", static_cast<unsigned long long>(read.load()), kMost);
    check(wrong.load() == 0, "every entry the count holds is whole");
    check(read.load() > 1000, "the readers read");
}

}  // namespace

int main() {
    one_thread();
    threads();
    if (g_failed) {
        std::printf("%d checks failed\n", g_failed);
        return 1;
    }
    std::printf("stable list: all checks passed\n");
    return 0;
}
