// Completions the host writes once their submission has run (host/host_completions.h).
#include "host/host_completions.h"
#include "core/tally.h"

#include "log.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

// tests/host_completions_test.cpp builds this file with mutants: small wrong
// turns it switches on one at a time and must catch.
#ifdef HOST_COMPLETIONS_MUTANTS
extern int g_hc_mutant;
#define MUTANT(n) (g_hc_mutant == (n))
#else
#define MUTANT(n) false
#endif

namespace host_completions {
namespace {

using ull = unsigned long long;

// Read on first use (other files' statics ask for it before this file's are made).
int read_requested(const char* name) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return 1;  // on by default
    return e[0] == '0' ? 0 : e[0] == '2' ? 2 : 1;
}

struct Entry {
    std::uint64_t due = 0, va = 0, value = 0;
    std::uint32_t bytes = 0;
    Kind kind = kPoolRelease;
};

// A queue in a ring that doubles when full (label_landing.cpp's): no
// allocation a completion once it has grown to a frame's.
class Ring {
public:
    explicit Ring(std::size_t cap) : buf_(cap) {}
    bool empty() const { return n_ == 0; }
    std::size_t size() const { return n_; }
    const Entry& front() const { return buf_[head_]; }
    void push_back(const Entry& v) {
        if (n_ == buf_.size()) grow();
        buf_[(head_ + n_) & (buf_.size() - 1)] = v;
        ++n_;
    }
    void pop_front() {
        head_ = (head_ + 1) & (buf_.size() - 1);
        --n_;
    }
    void clear() { head_ = n_ = 0; }

private:
    void grow() {
        std::vector<Entry> bigger(buf_.size() * 2);
        for (std::size_t k = 0; k < n_; ++k) bigger[k] = buf_[(head_ + k) & (buf_.size() - 1)];
        buf_.swap(bigger);
        head_ = 0;
    }
    std::vector<Entry> buf_;  // a power of two
    std::size_t head_ = 0, n_ = 0;
};

// Never destroyed: a GX thread's walk may apply past exit's static destructors.
struct State {
    std::mutex mu;
    Ring ring{4096};          // in the order added (each command processor's dues only grow), under mu
    std::uint64_t last_due = 0;  // under mu
};
State& g_st = *new State;

std::atomic<std::uint64_t> g_applied{0}, g_queued{0}, g_most{0};
std::atomic<std::uint64_t> g_added[kKinds] = {}, g_stored[kKinds] = {}, g_at_once[kKinds] = {};
std::atomic<std::uint64_t> g_applies{0}, g_applies_storing{0}, g_out_of_order{0};
const char* const kKindName[kKinds] = {"GX's block-pool releases", "GX's command-arena chunk retirements"};

// The compare (BBHOST_GX_HOST_COMPLETIONS=2): the token met last on this
// command processor's thread, waiting for its label.
struct Pending {
    std::uint64_t va = 0, due = 0;
    bool armed = false;
};
thread_local Pending t_pending;
std::atomic<std::uint64_t> g_cmp_same{0}, g_cmp_earlier{0}, g_cmp_later{0}, g_cmp_no_label{0};
std::atomic<int> g_cmp_said{0};
std::atomic<std::uint64_t> g_strict_checked{0}, g_strict_earlier{0};
std::atomic<int> g_strict_said{0};

#ifdef HOST_COMPLETIONS_MUTANTS
void (*g_test_on_store)(std::uint64_t va) = nullptr;  // the test's look at each store, just before it
#endif

}  // namespace

void (*g_before_store)(Kind kind, std::uint64_t va, std::uint64_t due) = nullptr;
void (*g_on_refused)(Kind kind, std::uint64_t va, std::uint64_t found, std::uint64_t due) = nullptr;

namespace {

std::atomic<std::uint64_t> g_refused[kKinds] = {};
std::atomic<int> g_refused_said{0};

// The completion into memory, guarded: only where the word still holds 2 -
// a block-pool node released and waiting for its 4, a command-arena chunk's
// marker retired and waiting for its 0. A node the pool has freed and handed
// out again, or a marker of a chunk in use again, is left alone (counted, the
// first few logged): a completion the walk or the acquire could only take for
// that newer holder's. Its 4 bytes go in as the whole word (the high half of
// the 2 they replace is 0). Every node and marker is 8-byte aligned; a word
// that is not is stored as before.
bool store(const Entry& e) {
#ifdef HOST_COMPLETIONS_MUTANTS
    if (g_test_on_store) g_test_on_store(e.va);
#endif
    if (g_before_store) g_before_store(e.kind, e.va, e.due);
    void* const p = reinterpret_cast<void*>(static_cast<std::uintptr_t>(e.va));
    if (!(e.va & 7)) {
        const std::uint64_t value = e.bytes == 8 && !MUTANT(4) ? e.value : static_cast<std::uint32_t>(e.value);
        std::uint64_t seen = 2;
        if (MUTANT(6)) {  // (unguarded)
            __atomic_store_n(static_cast<std::uint64_t*>(p), value, __ATOMIC_RELEASE);
            return true;
        }
        if (__atomic_compare_exchange_n(static_cast<std::uint64_t*>(p), &seen, value, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) return true;
        g_refused[e.kind].fetch_add(1, std::memory_order_relaxed);
        if (g_on_refused) {
            g_on_refused(e.kind, e.va, seen, e.due);
        } else if (g_refused_said.fetch_add(1, std::memory_order_relaxed) < 8) {
            host_log("host completions: %s for 0x%llx (submission %llu) not stored: the word holds 0x%llx, not the 2 it waits in",
                     e.kind == kArenaRetire ? "a chunk's retirement" : "a block's release", static_cast<ull>(e.va), static_cast<ull>(e.due),
                     static_cast<ull>(seen));
        }
        return false;
    }
    if (e.bytes == 4 && !(e.va & 3)) {
        __atomic_store_n(static_cast<std::uint32_t*>(p), static_cast<std::uint32_t>(e.value), __ATOMIC_RELEASE);
    } else {
        std::atomic_thread_fence(std::memory_order_release);
        std::memcpy(p, &e.value, e.bytes < 8 ? e.bytes : 8);
    }
    return true;
}

}  // namespace

int requested_mode(Kind kind) {
    static const int releases = read_requested("BBHOST_GX_HOST_COMPLETIONS");
    static const int retirements = read_requested("BBHOST_GX_ARENA_COMPLETIONS");
    return kind == kArenaRetire ? retirements : releases;
}

void add(Kind kind, std::uint64_t due, std::uint64_t va, std::uint64_t value, std::uint32_t bytes) {
    std::lock_guard<std::mutex> lk(g_st.mu);
    if (due < g_st.last_due) g_out_of_order.fetch_add(1, std::memory_order_relaxed);
    g_st.last_due = std::max(g_st.last_due, due);
    g_st.ring.push_back({MUTANT(1) ? due - 1 : due, va, value, bytes, kind});
    const std::uint64_t q = g_queued.fetch_add(1, std::memory_order_release) + 1;
    if (q > g_most.load(std::memory_order_relaxed)) g_most.store(q, std::memory_order_relaxed);
    count_own(g_added[kind]);  // (under g_st.mu)
}

std::uint64_t apply(std::uint64_t completed) {
    // The count first: whoever reads a completion stored below finds it past
    // that completion's submission.
    if (!MUTANT(2)) {
        for (std::uint64_t a = g_applied.load(std::memory_order_relaxed);
             completed > a && !g_applied.compare_exchange_weak(a, completed, std::memory_order_release, std::memory_order_relaxed);) {
        }
    }
    g_applies.fetch_add(1, std::memory_order_relaxed);
    if (!g_queued.load(std::memory_order_acquire)) return 0;
    std::uint64_t n = 0;
    {
        std::lock_guard<std::mutex> lk(g_st.mu);
        std::uint64_t taken = 0;
        while (!g_st.ring.empty() && (MUTANT(3) ? g_st.ring.front().due <= completed : g_st.ring.front().due < completed)) {
            const Entry e = g_st.ring.front();
            g_st.ring.pop_front();
            ++taken;
            if (!store(e)) continue;
            count_own(g_stored[e.kind]);  // (under g_st.mu)
            ++n;
        }
        if (taken && !MUTANT(5)) g_queued.fetch_sub(taken, std::memory_order_relaxed);
    }
    if (MUTANT(2)) {
        for (std::uint64_t a = g_applied.load(std::memory_order_relaxed);
             completed > a && !g_applied.compare_exchange_weak(a, completed, std::memory_order_release, std::memory_order_relaxed);) {
        }
    }
    if (n) g_applies_storing.fetch_add(1, std::memory_order_relaxed);
    return n;
}

std::uint64_t applied() { return g_applied.load(std::memory_order_acquire); }
std::uint64_t queued() { return g_queued.load(std::memory_order_relaxed); }
std::uint64_t stored() {
    std::uint64_t n = 0;
    for (int k = 0; k < kKinds; ++k) n += g_stored[k].load(std::memory_order_relaxed) + g_at_once[k].load(std::memory_order_relaxed);
    return n;
}

void stored_at_once(Kind kind, std::uint64_t va, std::uint64_t value, std::uint32_t bytes) {
    if (store({0, va, value, bytes, kind})) g_at_once[kind].fetch_add(1, std::memory_order_relaxed);
}

std::uint64_t refused(Kind kind) { return g_refused[kind].load(std::memory_order_relaxed); }

void compare_token(Kind kind, std::uint64_t va, std::uint64_t due) {
    (void)kind;
    if (t_pending.armed) {
        g_cmp_no_label.fetch_add(1, std::memory_order_relaxed);
        if (g_cmp_said.fetch_add(1, std::memory_order_relaxed) < 8) {
            host_log("host completions (compare): the token for 0x%llx (submission %llu) met no label before the next token",
                         static_cast<ull>(t_pending.va), static_cast<ull>(t_pending.due));
        }
    }
    t_pending = {va, due, true};
}

void compare_label(std::uint64_t label_va, std::uint64_t serial) {
    if (!t_pending.armed || label_va != t_pending.va) return;  // another writer's label
    t_pending.armed = false;
    if (serial == t_pending.due) {
        g_cmp_same.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // Earlier than the label: the 4 would be stored before the work it stands
    // behind had run - the one difference that must never be.
    (t_pending.due < serial ? g_cmp_earlier : g_cmp_later).fetch_add(1, std::memory_order_relaxed);
    if (g_cmp_said.fetch_add(1, std::memory_order_relaxed) < 8) {
        host_log("host completions (compare): 0x%llx due with submission %llu, its label recorded into %llu",
                     static_cast<ull>(label_va), static_cast<ull>(t_pending.due), static_cast<ull>(serial));
    }
}

void check_due(Kind kind, std::uint64_t va, std::uint64_t due, std::uint64_t recorded) {
    (void)kind;
    if (recorded == ~0ull) return;  // nothing recorded yet on this thread
    g_strict_checked.fetch_add(1, std::memory_order_relaxed);
    if (due >= recorded) return;
    g_strict_earlier.fetch_add(1, std::memory_order_relaxed);
    if (g_strict_said.fetch_add(1, std::memory_order_relaxed) < 8) {
        host_log("host completions (strict): 0x%llx due with submission %llu, the command processor's work before it recorded into %llu",
                 static_cast<ull>(va), static_cast<ull>(due), static_cast<ull>(recorded));
    }
}

std::string report() {
    std::string out;
    char b[640];
    for (int k = 0; k < kKinds; ++k) {
        if (!requested_mode(static_cast<Kind>(k)) && !g_added[k].load() && !g_at_once[k].load()) continue;
        std::snprintf(b, sizeof(b), "%s%s as host completions (mode %d): %llu queued by the command processor, %llu stored once their submission had run, "
                      "%llu stored at once (no GPU)",
                      out.empty() ? "" : "; ", kKindName[k], requested_mode(static_cast<Kind>(k)), static_cast<ull>(g_added[k].load()),
                      static_cast<ull>(g_stored[k].load()), static_cast<ull>(g_at_once[k].load()));
        out += b;
    }
    std::snprintf(b, sizeof(b), "; %llu still queued (at most %llu), %llu applies (%llu storing any), %llu out of order",
                  static_cast<ull>(g_queued.load()), static_cast<ull>(g_most.load()), static_cast<ull>(g_applies.load()),
                  static_cast<ull>(g_applies_storing.load()), static_cast<ull>(g_out_of_order.load()));
    out += b;
    if (requested_mode(kPoolRelease) == 2 || requested_mode(kArenaRetire) == 2) {
        std::snprintf(b, sizeof(b),
                      "; compare (=2): %llu tokens due with their label's submission, %llu earlier (the label in a later recording: the "
                      "token's submitted between them), %llu later, %llu with no label after them",
                      static_cast<ull>(g_cmp_same.load()), static_cast<ull>(g_cmp_earlier.load()), static_cast<ull>(g_cmp_later.load()),
                      static_cast<ull>(g_cmp_no_label.load()));
        out += b;
    }
    const std::uint64_t refused_all = g_refused[kPoolRelease].load() + g_refused[kArenaRetire].load();
    if (const std::uint64_t checked = g_strict_checked.load()) {
        std::snprintf(b, sizeof(b),
                      "; strict: %llu tokens checked against the submission of the command processor's work before them, %llu due earlier "
                      "(must be 0), %llu completions refused - their node or marker no longer at 2 (must be 0: %llu releases, %llu "
                      "retirements)",
                      static_cast<ull>(checked), static_cast<ull>(g_strict_earlier.load()), static_cast<ull>(refused_all),
                      static_cast<ull>(g_refused[kPoolRelease].load()), static_cast<ull>(g_refused[kArenaRetire].load()));
        out += b;
    } else if (refused_all) {
        std::snprintf(b, sizeof(b), "; %llu completions refused - their node or marker no longer at 2 (must be 0: %llu releases, %llu retirements)",
                      static_cast<ull>(refused_all), static_cast<ull>(g_refused[kPoolRelease].load()), static_cast<ull>(g_refused[kArenaRetire].load()));
        out += b;
    }
    return out;
}

void test_reset() {
    std::lock_guard<std::mutex> lk(g_st.mu);
    g_st.ring.clear();
    g_st.last_due = 0;
    g_applied.store(0);
    g_queued.store(0);
    g_most.store(0);
    for (int k = 0; k < kKinds; ++k) {
        g_added[k].store(0);
        g_stored[k].store(0);
        g_at_once[k].store(0);
    }
    g_applies.store(0);
    g_applies_storing.store(0);
    g_out_of_order.store(0);
    g_cmp_same.store(0);
    g_cmp_earlier.store(0);
    g_cmp_later.store(0);
    g_cmp_no_label.store(0);
    g_strict_checked.store(0);
    g_strict_earlier.store(0);
    for (int k = 0; k < kKinds; ++k) g_refused[k].store(0);
    t_pending = {};
}

}  // namespace host_completions
