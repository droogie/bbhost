#pragma once
// What the game's threads look up at every draw and a creator writes once,
// for things the game makes and ends all session long (gx_resources.cpp):
// read without a lock, written by one thread at a time (its owner's mutex).
//
// LiveTable: a number -> a few words. GX's objects by their address, a view's
// resource by the view's id. It never fills: once half its slots are used it
// is swept - what the owner says is alive goes to an empty table that takes
// this one's place, larger when it would start out more than a quarter full.
// So a table holds what is alive and what was made since the last sweep, and
// a look-up ends after a slot or two however long the session is. A sweep
// takes some milliseconds: it comes sooner while nobody minds (a loading
// screen), and so not in play.
//
// Lifetimes: which of a growing row of numbers are alive - the resources'
// generations, what a sweep asks by.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <deque>

#ifndef LIVE_TABLE_PAUSE
#define LIVE_TABLE_PAUSE() ((void)0)  // (tests/live_table_test.cpp: a look-up or a sweep halted here)
#endif

template <int Words>
class LiveTable {
    static_assert(Words > 0 && std::has_single_bit(static_cast<unsigned>(Words) + 1), "a slot's size is a power of two");

public:
    using Value = std::array<std::uint64_t, Words>;

    // `least`: the fewest slots (a power of two, 8 or more).
    explicit constexpr LiveTable(std::uint32_t least) : m_least(least) {}
    LiveTable(const LiveTable&) = delete;
    LiveTable& operator=(const LiveTable&) = delete;
    // (Its memory stays until the process ends: the game's threads read to the last.)

    // Any thread: the words put under `key`. A key put again while another
    // thread asks for it may give parts of both; one that is new, or has long
    // been there, is found whole whatever the writer does.
    bool find(std::uint64_t key, Value* out) const {
        if (!key) return false;
        for (;;) {
            const std::uint32_t turn = m_turn.load(std::memory_order_acquire);
            LIVE_TABLE_PAUSE();
            const Slots* const t = m_now.load(std::memory_order_acquire);
            if (!t) return false;
            const Slot* const slot = t->slot;
            const std::uint32_t mask = t->mask;
            bool found = false;
            for (std::uint32_t at = t->home(key), n = 0; n <= mask; ++n, at = (at + 1) & mask) {
                const Slot& s = slot[at];
                LIVE_TABLE_PAUSE();
                const std::uint64_t k = s.key.load(std::memory_order_acquire);
                if (k == key) {
                    LIVE_TABLE_PAUSE();
                    for (int w = 0; w < Words; ++w) (*out)[w] = s.word[w].load(std::memory_order_relaxed);
                    found = true;
                    break;
                }
                if (!k) break;
            }
            // A sweep fills a table again that an earlier one emptied: a thread
            // still in it (put to sleep in the middle of a look-up) asks anew.
            std::atomic_thread_fence(std::memory_order_acquire);
            if (m_turn.load(std::memory_order_relaxed) == turn) return found;
        }
    }

    // One thread at a time: `value` under `key` from now on. True when the key
    // was there before. `alive(value)`: whether a sweep keeps an entry; one it
    // drops may still be found until then. `idle`: nobody minds a sweep now.
    template <class Alive>
    bool put(std::uint64_t key, const Value& value, const Alive& alive, bool idle) {
        if (!key) return false;
        Slots* t = m_now.load(std::memory_order_relaxed);
        if (t) {
            if (Slot& s = place(*t, key); s.key.load(std::memory_order_relaxed) == key) {
                write(s, value);
                return true;
            }
        }
        if (!t || (used() + 1) * 8 > slots() * (idle ? 3 : 4)) t = sweep(alive);
        Slot& s = place(*t, key);
        write(s, value);
        s.key.store(key, std::memory_order_release);
        m_used.store(used() + 1, std::memory_order_relaxed);
        return false;
    }

    std::uint32_t used() const { return m_used.load(std::memory_order_relaxed); }
    std::uint32_t slots() const {
        const Slots* const t = m_now.load(std::memory_order_acquire);
        return t ? t->mask + 1 : 0;
    }
    std::uint32_t sweeps() const { return m_sweeps.load(std::memory_order_relaxed); }
    std::uint64_t dropped() const { return m_dropped.load(std::memory_order_relaxed); }
    std::uint64_t bytes() const { return m_bytes.load(std::memory_order_relaxed); }  // of every table ever made: at most two of a size

private:
    struct alignas(8 * (Words + 1)) Slot {
        std::atomic<std::uint64_t> key{0};  // stored last; 0: none
        std::atomic<std::uint64_t> word[Words] = {};
    };
    struct Slots {
        std::uint32_t mask, shift;
        Slot* slot;
        Slots* next;  // the next spare one of its size
        std::uint32_t home(std::uint64_t key) const { return static_cast<std::uint32_t>((key * 0x9e3779b97f4a7c15ull) >> shift); }
    };

    static Value read(const Slot& s) {
        Value v;
        for (int w = 0; w < Words; ++w) v[w] = s.word[w].load(std::memory_order_relaxed);
        return v;
    }
    static void write(Slot& s, const Value& v) {
        for (int w = 0; w < Words; ++w) s.word[w].store(v[w], std::memory_order_release);
    }
    // The key's slot, or the empty one it would take (there is one: no table is ever more than half used).
    static Slot& place(const Slots& t, std::uint64_t key) {
        for (std::uint32_t at = t.home(key);; at = (at + 1) & t.mask) {
            const std::uint64_t k = t.slot[at].key.load(std::memory_order_relaxed);
            if (k == key || !k) return t.slot[at];
        }
    }

    template <class Alive>
    Slots* sweep(const Alive& alive) {
        Slots* const old = m_now.load(std::memory_order_relaxed);
        std::uint32_t live = 0;
        if (old) {
            for (std::uint32_t i = 0; i <= old->mask; ++i)
                if (old->slot[i].key.load(std::memory_order_relaxed) && alive(read(old->slot[i]))) ++live;
        }
        std::uint32_t want = m_least;
        while (live + 1 > want / 4) want *= 2;
        const int size = std::countr_zero(want);
        Slots* to = m_spare[size];
        if (to) {
            m_spare[size] = to->next;
            // Whoever is still in it finds the turn moved; whoever sees the new turn (release) no longer finds this table in m_now.
            m_turn.store(m_turn.load(std::memory_order_relaxed) + 1, std::memory_order_release);
            std::atomic_thread_fence(std::memory_order_release);
            for (std::uint32_t i = 0; i < want; ++i) to->slot[i].key.store(0, std::memory_order_relaxed);
        } else {
            to = new Slots{want - 1, static_cast<std::uint32_t>(64 - size), new Slot[want], nullptr};
            m_bytes.store(bytes() + want * sizeof(Slot), std::memory_order_relaxed);
        }
        std::uint32_t kept = 0;
        if (old) {
            for (std::uint32_t i = 0; i <= old->mask; ++i) {
                const std::uint64_t key = old->slot[i].key.load(std::memory_order_relaxed);
                if (!key) continue;
                LIVE_TABLE_PAUSE();
                const Value v = read(old->slot[i]);
                if (!alive(v)) continue;  // (what died since the count above goes too)
                Slot& s = place(*to, key);
                write(s, v);
                s.key.store(key, std::memory_order_release);
                ++kept;
            }
            m_dropped.store(m_dropped.load(std::memory_order_relaxed) + used() - kept, std::memory_order_relaxed);
            m_sweeps.store(m_sweeps.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
            old->next = m_spare[std::countr_zero(old->mask + 1)];
            m_spare[std::countr_zero(old->mask + 1)] = old;
        }
        m_used.store(kept, std::memory_order_relaxed);
        m_now.store(to, std::memory_order_release);
        return to;
    }

    const std::uint32_t m_least;
    std::atomic<Slots*> m_now{nullptr};
    std::atomic<std::uint32_t> m_turn{0};  // how often a spare table was filled again
    std::atomic<std::uint32_t> m_used{0}, m_sweeps{0};
    std::atomic<std::uint64_t> m_dropped{0}, m_bytes{0};
    Slots* m_spare[32] = {};  // by size: tables a sweep left, read no more but by a sleeper
};

class LiveBits {  // a bit a number, in pieces made as the row grows
public:
    // One thread at a time: whether `n` is alive.
    void set(std::uint64_t n, bool alive) {
        if (n / kBits >= kChunks) return;
        std::atomic<Chunk*>& at = m_chunk[n / kBits];
        Chunk* c = at.load(std::memory_order_relaxed);
        if (!c) {
            c = new Chunk;
            at.store(c, std::memory_order_release);
        }
        std::atomic<std::uint64_t>& w = c->word[n % kBits / 64];
        const std::uint64_t bit = 1ull << (n % 64), was = w.load(std::memory_order_relaxed);
        w.store(alive ? was | bit : was & ~bit, std::memory_order_release);
    }
    // Any thread. A number past the last chunk counts as alive.
    bool get(std::uint64_t n) const {
        if (n / kBits >= kChunks) return true;
        const Chunk* const c = m_chunk[n / kBits].load(std::memory_order_acquire);
        return c && (c->word[n % kBits / 64].load(std::memory_order_acquire) >> (n % 64) & 1);
    }

    static constexpr std::uint64_t kBits = 1u << 16, kChunks = 1u << 12;

private:
    struct Chunk {
        std::atomic<std::uint64_t> word[kBits / 64] = {};
    };
    std::atomic<Chunk*> m_chunk[kChunks] = {};
};

class Lifetimes {
public:
    // A number counts as alive for `late` frames past its end: a draw recorded
    // before asks when its turn comes.
    explicit Lifetimes(std::uint64_t late) : m_late(late) {}
    // One thread at a time, at frame `now`.
    void born(std::uint64_t n, std::uint64_t now) {
        settle(now);
        m_alive.set(n, true);
    }
    void ended(std::uint64_t n, std::uint64_t now) {
        m_ended.push_back({n, now + m_late});
        settle(now);
    }
    // Any thread.
    bool alive(std::uint64_t n) const { return m_alive.get(n); }

private:
    struct Ended {
        std::uint64_t n, until;
    };
    void settle(std::uint64_t now) {
        for (; !m_ended.empty() && m_ended.front().until <= now; m_ended.pop_front()) m_alive.set(m_ended.front().n, false);
    }

    const std::uint64_t m_late;
    LiveBits m_alive;
    std::deque<Ended> m_ended;
};
