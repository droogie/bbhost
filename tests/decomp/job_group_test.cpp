// The work pools' job groups (decomp/sync/job_group.cpp) with the game's own
// code (tests/decomp/eboot_kit.h): its group maker (0x2432f40), its event's
// set, wait and poll and its group's destructor run on the host's mutexes and
// condition variables, the pthread imports they call bound to them. The jobs
// are the test's: they count down and set as the game's ProcessOne does
// (decomp/sync/ez_work.cpp).
//
//   - The fault, in the game's own code: a job queued, run and counted down
//     before the next is queued leaves the event set, and the game's wait then
//     returns with jobs left; ours returns only once they are done.
//   - The count reaches zero before the last job sets the event, a job's set
//     comes late (after the next was queued), the last job ends between the
//     wait and the reset (by a hook in the event's own lock), nobody waits,
//     two threads wait, a waiter comes after the wait: each as it must be.
//   - A limit of the caller's own, the bound for jobs that never end, the
//     switch off (the game's wait, counted), the poll.
//   - A pool of threads and thousands of groups, jobs queued one at a time
//     while the threads are awake, with and without the guard count: with the
//     game's wait jobs are still running at the end of some waits (or the test
//     shows nothing), with ours at the end of none.
//   - The table is the class's but for the two slots, the destructor puts the
//     class's back, a holder whose allocation failed stays empty.
//
// Four deliberate mistakes must be caught, and the entry holds the
// instructions written against. Skips without the 1.09 eboot.
#define DECOMP_JOB_GROUP_MUTANTS
int g_group_mutant = 0;
#include "decomp/sync/job_group.cpp"

#include "eboot_kit.h"

#include <pthread.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <functional>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <utility>
#include <vector>

// The word about a bound that ran out goes through a thunk in the game; here
// it is counted.
void* thunk_wrap(void* fn) { return fn; }

namespace {

const char* const kTest = "job_group_test";
int g_failed = 0;
bool g_quiet = false;

constexpr u64 kAllocatorSlot = 0x5940420;  // the engine's general allocator, a pointer to it
constexpr u64 kGroupRefs = 0x8, kGroupLeft = 0x30;
constexpr u32 kSceTimedOut = 0x8002003c;

void fail(const char* what) {
    ++g_failed;
    if (!g_quiet) std::printf("FAIL: %s\n", what);
}
void check(bool ok, const char* what) {
    if (!ok) fail(what);
}

// ---- The pthread imports, over host objects --------------------------------
// The game passes the address of its handle slot; the slot holds the host's object.
pthread_mutex_t* mutex_of(u64 slot) { return reinterpret_cast<pthread_mutex_t*>(static_cast<std::uintptr_t>(load<u64>(slot))); }
pthread_cond_t* cond_of(u64 slot) { return reinterpret_cast<pthread_cond_t*>(static_cast<std::uintptr_t>(load<u64>(slot))); }
GUEST_ABI u64 fake_attr(u64, u64) { return 0; }
GUEST_ABI u64 fake_mutex_init(u64 slot, u64, u64) {
    auto* m = new pthread_mutex_t;
    pthread_mutexattr_t a;
    pthread_mutexattr_init(&a);
    pthread_mutexattr_settype(&a, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(m, &a);
    store<u64>(slot, reinterpret_cast<u64>(m));
    return 0;
}
GUEST_ABI u64 fake_mutex_destroy(u64 slot) {
    if (!load<u64>(slot)) return 0;
    pthread_mutex_destroy(mutex_of(slot));
    delete mutex_of(slot);
    store<u64>(slot, 0);
    return 0;
}
GUEST_ABI u64 fake_cond_init(u64 slot, u64) {
    auto* c = new pthread_cond_t;
    pthread_cond_init(c, nullptr);
    store<u64>(slot, reinterpret_cast<u64>(c));
    return 0;
}
GUEST_ABI u64 fake_cond_destroy(u64 slot) {
    if (!load<u64>(slot)) return 0;
    pthread_cond_destroy(cond_of(slot));
    delete cond_of(slot);
    store<u64>(slot, 0);
    return 0;
}
// Runs once, as this thread's `at`-th take of an event's lock from now begins:
// what another thread did just before it.
thread_local int t_locks_until = 0;
thread_local std::function<void()>* t_at_lock = nullptr;
thread_local int t_locks = 0;  // this thread's takes of an event's lock
GUEST_ABI u64 fake_lock(u64 slot) {
    ++t_locks;
    if (t_at_lock && --t_locks_until == 0) {
        std::function<void()>* const f = t_at_lock;
        t_at_lock = nullptr;
        (*f)();
    }
    return static_cast<u64>(pthread_mutex_lock(mutex_of(slot)));
}
GUEST_ABI u64 fake_unlock(u64 slot) { return static_cast<u64>(pthread_mutex_unlock(mutex_of(slot))); }
GUEST_ABI u64 fake_broadcast(u64 slot) { return static_cast<u64>(pthread_cond_broadcast(cond_of(slot))); }
std::atomic<int> g_sleeps{0};  // waits on an event's condition variable begun
GUEST_ABI u64 fake_cond_wait(u64 cond, u64 mutex) {
    ++g_sleeps;
    return static_cast<u64>(pthread_cond_wait(cond_of(cond), mutex_of(mutex)));
}
std::atomic<int> g_steps_ran_out{0};
GUEST_ABI u64 fake_cond_timedwait(u64 cond, u64 mutex, u64 usec) {
    timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    const std::uint64_t ns = static_cast<std::uint64_t>(ts.tv_nsec) + (usec & 0xffffffffu) * 1000ull;
    ts.tv_sec += static_cast<time_t>(ns / 1000000000ull);
    ts.tv_nsec = static_cast<long>(ns % 1000000000ull);
    ++g_sleeps;
    const int r = pthread_cond_timedwait(cond_of(cond), mutex_of(mutex), &ts);
    if (r == ETIMEDOUT) ++g_steps_ran_out;
    return r == ETIMEDOUT ? kSceTimedOut : static_cast<u64>(r);
}

// ---- The engine's allocator, for the groups -----------------------------------
bool g_no_memory = false;
std::atomic<int> g_allocs{0}, g_frees{0};
GUEST_ABI u64 fake_alloc(u64, u64 size, u64) {
    if (g_no_memory) return 0;
    ++g_allocs;
    return reinterpret_cast<u64>(std::calloc(1, size));
}
u64 g_alloc_vtable[28];
u64 g_alloc_object[2];

// ---- The game's group and event, by hand -------------------------------------
u64 at(const void* p) { return reinterpret_cast<u64>(p); }
s32 left_of(u64 group) { return jobs_left(group + kGroupEvent); }
void count_up(u64 group) { reinterpret_cast<std::atomic<s32>*>(static_cast<std::uintptr_t>(group + kGroupLeft))->fetch_add(1); }
s32 count_down(u64 group) { return reinterpret_cast<std::atomic<s32>*>(static_cast<std::uintptr_t>(group + kGroupLeft))->fetch_sub(1); }
void set_event(u64 group, u32 on) { eboot_kit::fn<SetFn>(kEventSet)(group + kGroupEvent, on); }
bool is_set(u64 group) { return (load<u32>(group + kGroupEvent + 0x18) & 2) != 0; }
// A job done, as ProcessOne settles it.
void job_done(u64 group) {
    if (count_down(group) <= 1) set_event(group, 1);
}
// The game's callers' own: the wait through the event's vtable.
u32 wait_for(u64 group, u32 us = kForever) {
    const u64 event = group + kGroupEvent;
    return reinterpret_cast<WaitFn>(static_cast<std::uintptr_t>(load<u64>(load<u64>(event) + 0x18)))(event, us);
}
u32 poll(u64 group) {
    const u64 event = group + kGroupEvent;
    return reinterpret_cast<PollFn>(static_cast<std::uintptr_t>(load<u64>(load<u64>(event) + 0x20)))(event);
}
// The last reference let go, as the game's waiters do it: the group's destructor
// (its slot 1), which is what the slot 0 of its vtable runs first; the memory is ours.
void let_go(u64 group) {
    eboot_kit::fn<GUEST_ABI u64 (*)(u64)>(0x24339b0)(group);
    ++g_frees;
}

struct Group {
    u64 holder = 0;
    explicit Group(bool ours) {
        if (ours) {
            make_group(at(&holder));
        } else {
            eboot_kit::fn<MakeFn>(kMakeGroup)(at(&holder));
        }
    }
    ~Group() {
        if (!holder) return;
        let_go(holder);
        std::free(reinterpret_cast<void*>(static_cast<std::uintptr_t>(holder)));
    }
    Group(const Group&) = delete;
    Group& operator=(const Group&) = delete;
    operator u64() const { return holder; }
};

using Ms = std::chrono::duration<double, std::milli>;
double since(std::chrono::steady_clock::time_point t0) { return Ms(std::chrono::steady_clock::now() - t0).count(); }
void pause_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
// What the other thread of a case waits for before it goes on: the wait under test asleep once more (`sleeps`: how often
// by then), or over. So no case is decided by how fast a busy machine runs its threads. (Not for ever: mutant 1's wait
// never sleeps, and is over only once the job is.)
void until_asleep_or_over(int sleeps, const std::atomic<bool>& over) {
    const int most = g_group_mutant ? 100 : 20000;
    for (int ms = 0; ms < most && g_sleeps.load() < sleeps && !over.load(); ++ms) pause_ms(1);
    pause_ms(10);
}

u64 g_said_left = 0;
GUEST_ABI void heard(u64, u64 left) { g_said_left = left; }

// ---- One group at a time -------------------------------------------------------
void one_by_one(bool ours) {
    const u64 class_table = kEventVtable;
    {
        Group g(ours);
        check(g != 0 && load<s32>(g + kGroupRefs) == 1 && left_of(g) == 0 && !is_set(g), "a new group: one reference, no jobs, not set");
        if (ours) {
            const u64 vt = load<u64>(g + kGroupEvent);
            bool same = vt != class_table;
            for (int i = -kSlotsBefore; i < kSlots; ++i) {
                const u64 mine = load<u64>(vt + 8 * static_cast<u64>(static_cast<s64>(i)));
                const u64 theirs = load<u64>(class_table + 8 * static_cast<u64>(static_cast<s64>(i)));
                same = same && ((i == kWaitSlot || i == kPollSlot) ? mine != theirs : mine == theirs);
            }
            check(same, "the event's table: the class's but for the wait and the poll");
        } else {
            check(load<u64>(g + kGroupEvent) == class_table, "the game's group has the class's table");
        }
        // Jobs queued, then done by another thread once the wait is asleep: the wait ends with the last.
        count_up(g), count_up(g);
        check(poll(g) != 0, "the poll: not yet");
        std::atomic<bool> over{false}, last{false};
        std::thread pool([&, sleeps = g_sleeps.load()] {
            until_asleep_or_over(sleeps + 1, over);
            job_done(g);
            pause_ms(20);
            last = true;
            job_done(g);
        });
        const u32 r = wait_for(g);
        check(r == 0 && left_of(g) == 0 && last, "two jobs queued first: the wait ends with the last");
        over = true;
        pool.join();
        check(poll(g) == 0 && is_set(g), "afterwards: set, and the poll says so");
        const int sleeps = g_sleeps.load();
        check(wait_for(g) == 0 && g_sleeps.load() == sleeps, "a second wait: at once");
    }
}

// The fault: the first job is done before the second is queued.
bool ends_early(bool ours, u32 us = kForever) {
    Group g(ours);
    count_up(g);
    job_done(g);
    count_up(g);
    std::atomic<bool> done{false}, over{false};
    std::thread pool([&, sleeps = g_sleeps.load()] {
        until_asleep_or_over(sleeps + 1, over);
        done = true;
        job_done(g);
    });
    const int locks = t_locks, steps = g_steps_ran_out;
    const u32 r = wait_for(g, us);
    const bool early = !done;
    over = true;
    pool.join();
    check(r == 0 || us != kForever, "a wait without a limit says 0");
    check(t_locks - locks < 20 + 4 * (g_steps_ran_out - steps), "the wait sleeps while the job runs");
    return early;
}

void ours_only() {
    g_wait_for_all = true;
    g_gave_up = &heard;

    check(!ends_early(true), "the event set early: ours waits for the second job");

    {  // a job's count reaches zero, the next is queued, and only then does the first set the event
        Group g(true);
        count_up(g);
        const s32 old = count_down(g);
        count_up(g);
        std::atomic<bool> done{false}, over{false};
        std::thread pool([&, sleeps = g_sleeps.load()] {
            until_asleep_or_over(sleeps + 1, over);
            const int before = g_sleeps.load();
            if (old <= 1) set_event(g, 1);
            until_asleep_or_over(before + 1, over);
            done = true;
            job_done(g);
        });
        check(wait_for(g) == 0 && done, "a set that comes late: the wait goes on to the job queued since");
        over = true;
        pool.join();
    }
    // The last job ends just as the event is taken back: before the reset has the lock, so the reset takes a set that
    // will not come again. The count says so. Locks of the waiter: its wait's (the first), the reset's (the second).
    for (const int before_lock : {2, 3}) {
        Group g(true);
        count_up(g);
        job_done(g);
        count_up(g);
        std::function<void()> last = [&] { job_done(g); };
        t_locks_until = before_lock;
        t_at_lock = &last;
        const int steps = g_steps_ran_out;
        const u32 r = wait_for(g);
        t_at_lock = nullptr;
        check(r == 0 && left_of(g) == 0 && g_steps_ran_out == steps,
              before_lock == 2 ? "the last job ends between the wait and the reset: done at once"
                               : "the last job ends between the count and the next wait: done at once");
        check(is_set(g), "the event is left set");
        // Whoever waits next finds it so.
        const int sleeps = g_sleeps.load();
        check(wait_for(g, 200000) == 0 && g_sleeps.load() == sleeps, "a waiter after it: at once");
    }
    {  // two threads wait for one group, the event set early
        Group g(true);
        count_up(g);
        job_done(g);
        count_up(g);
        std::atomic<bool> done{false};
        std::atomic<int> good{0};
        std::thread a([&] { good += wait_for(g) == 0 && done; });
        std::thread b([&] { good += wait_for(g) == 0 && done; });
        pause_ms(60);
        done = true;
        job_done(g);
        a.join(), b.join();
        check(good == 2 && is_set(g), "two waiters: both to the end");
    }
    // Without its reset (mutant 1) the wait would spin for ever in the next two cases, whose jobs end only after it.
    if (g_group_mutant != 1) {  // a limit of the caller's
        Group g(true);
        count_up(g);
        job_done(g);
        count_up(g);
        const auto t0 = std::chrono::steady_clock::now();
        const u32 r = wait_for(g, 40000);
        const double ms = since(t0);
        check(r != 0 && ms >= 35 && ms < 20000 && left_of(g) == 1, "the caller's own limit ends the wait, with its word for it");
        std::thread pool([&] { pause_ms(30), job_done(g); });
        check(wait_for(g) == 0 && left_of(g) == 0, "and the next wait has the rest");
        pool.join();
    }
    {  // the poll
        Group g(true);
        count_up(g);
        job_done(g);
        count_up(g);
        const std::uint64_t before = g_polls_early.load();
        check(poll(g) == kNotSet && g_polls_early.load() == before + 1, "the poll with the event set early: not yet, counted");
        job_done(g);
        check(poll(g) == 0, "the poll once they are done");
    }
    if (g_group_mutant != 1) {  // jobs that never end: the bound
        const u32 most = std::exchange(g_most_steps, 3);
        g_said_left = 0;
        Group g(true);
        count_up(g);
        job_done(g);
        count_up(g), count_up(g);
        const std::uint64_t before = g_gave_up_times.load();
        const auto t0 = std::chrono::steady_clock::now();
        const u32 r = wait_for(g);
        const double ms = since(t0);
        check(r == 0 && ms >= 290 && ms < 20000 && g_gave_up_times.load() == before + 1 && g_said_left == 2,
              "jobs that never end: on after the bound, counted and said");
        job_done(g), job_done(g);
        g_most_steps = most;
    }
    {  // the switch off: the game's wait, counted
        g_wait_for_all = false;
        std::uint64_t early = 0, early_after = 0;
        for (const Place& p : g_places) early += p.early.load();
        check(ends_early(true), "BBHOST_JOB_GROUP_WAIT=0: the game's wait ends early");
        for (const Place& p : g_places) early_after += p.early.load();
        check(early_after == early + 1, "and is counted");
        Group g(true);
        count_up(g);
        job_done(g);
        count_up(g);
        check(poll(g) == 0, "and its poll says done");
        job_done(g);
        g_wait_for_all = true;
    }
    {  // no memory for a group
        g_no_memory = true;
        Group g(true);
        check(g == 0, "no memory: the holder stays empty");
        g_no_memory = false;
    }
    {  // the destructor writes its own classes' tables over ours, as over the class's
        u64 holder = 0, theirs = 0;
        make_group(at(&holder));
        eboot_kit::fn<MakeFn>(kMakeGroup)(at(&theirs));
        const u64 event = holder + kGroupEvent, ours = load<u64>(event);
        check(ours != kEventVtable && ours != 0, "ours while it lives");
        let_go(holder), let_go(theirs);
        check(load<u64>(event) == load<u64>(theirs + kGroupEvent) && load<u64>(event) != ours, "once destroyed: as the game's");
        std::free(reinterpret_cast<void*>(static_cast<std::uintptr_t>(theirs)));
        std::free(reinterpret_cast<void*>(static_cast<std::uintptr_t>(holder)));
    }
}

// ---- A pool of threads ----------------------------------------------------------
struct Pool {
    struct Job {
        u64 group;
        std::atomic<int>* running;
        int spin;
    };
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Job> jobs;
    std::uint64_t pushed = 0;
    std::atomic<std::uint64_t> settled{0};  // jobs that touch their group no more
    bool stop = false;
    std::vector<std::thread> threads;
    explicit Pool(int n) {
        for (int i = 0; i < n; ++i)
            threads.emplace_back([this] {
                for (;;) {
                    Job j;
                    {
                        std::unique_lock<std::mutex> l(mu);
                        cv.wait(l, [&] { return stop || !jobs.empty(); });
                        if (jobs.empty()) return;
                        j = jobs.front();
                        jobs.pop_front();
                    }
                    for (volatile int k = 0; k < j.spin; k = k + 1) {
                    }
                    j.running->fetch_sub(1);
                    job_done(j.group);
                    settled.fetch_add(1);
                }
            });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> l(mu);
            stop = true;
        }
        cv.notify_all();
        for (std::thread& t : threads) t.join();
    }
    void push(const Job& j) {
        {
            std::lock_guard<std::mutex> l(mu);
            jobs.push_back(j);
        }
        cv.notify_one();
        ++pushed;
    }
    // (By the thread that pushes.)
    void run_dry() const {
        while (settled.load() != pushed) std::this_thread::yield();
    }
};

// How many of `rounds` groups had a job not done when the wait for them ended.
int pool_rounds(bool ours, int rounds, bool guarded) {
    int early = 0;
    eboot_kit::Rng rng(0x2432f40);
    Pool pool(4);
    std::vector<std::unique_ptr<Group>> kept;
    for (int t = 0; t < rounds; ++t) {
        // Kept a while after the wait, as the jobs' own references keep a group: a job sets the event after it has counted.
        kept.push_back(std::make_unique<Group>(ours));
        const u64 g = *kept.back();
        std::atomic<int> running{0};
        const int n = rng.range(2, 7);
        for (int k = 0; k < n; ++k) {
            if (guarded) count_up(g);
            count_up(g);
            running.fetch_add(1);
            pool.push({g, &running, rng.chance(0.3) ? rng.range(2000, 30000) : rng.range(0, 60)});
            if (guarded) job_done(g);
            for (volatile int w = rng.range(0, 400); w > 0; w = w - 1) {
            }
        }
        wait_for(g);
        early += running.load() != 0;
        while (running.load() != 0) _mm_pause();
        if (kept.size() > 256) {
            pool.run_dry();
            kept.clear();
        }
    }
    pool.run_dry();
    return early;
}

bool caught(int mutant) {
    const int before = g_failed;
    g_group_mutant = mutant;
    g_quiet = true;
    ours_only();
    g_quiet = false;
    g_group_mutant = 0;
    const bool found = g_failed > before;
    g_failed = before;
    return found;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    eboot_kit::load(kTest);
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 6000;
    bool bound = true;
    const struct {
        const char* name;
        const void* fn;
    } imports[] = {
        {"scePthreadMutexattrInit", reinterpret_cast<const void*>(&fake_attr)},
        {"scePthreadMutexattrSettype", reinterpret_cast<const void*>(&fake_attr)},
        {"scePthreadMutexattrDestroy", reinterpret_cast<const void*>(&fake_attr)},
        {"scePthreadMutexInit", reinterpret_cast<const void*>(&fake_mutex_init)},
        {"scePthreadMutexDestroy", reinterpret_cast<const void*>(&fake_mutex_destroy)},
        {"scePthreadMutexLock", reinterpret_cast<const void*>(&fake_lock)},
        {"scePthreadMutexUnlock", reinterpret_cast<const void*>(&fake_unlock)},
        {"scePthreadCondWait", reinterpret_cast<const void*>(&fake_cond_wait)},
        {"scePthreadCondTimedwait", reinterpret_cast<const void*>(&fake_cond_timedwait)},
        {"pthread_cond_init", reinterpret_cast<const void*>(&fake_cond_init)},
        {"pthread_cond_destroy", reinterpret_cast<const void*>(&fake_cond_destroy)},
        {"pthread_cond_broadcast", reinterpret_cast<const void*>(&fake_broadcast)},
    };
    for (const auto& i : imports) {
        if (eboot_kit::bind(i.name, i.fn)) continue;
        std::printf("FAIL: %s not bound\n", i.name);
        bound = false;
    }
    if (!bound) return 1;
    g_alloc_vtable[0x58 / 8] = reinterpret_cast<u64>(&fake_alloc);
    g_alloc_object[0] = at(g_alloc_vtable);
    const u64 allocator = at(g_alloc_object);
    std::memcpy(eboot_kit::at(kAllocatorSlot), &allocator, 8);
    g_make = eboot_kit::at(kMakeGroup);
    const u8* entry = eboot_kit::file_at(kTest, kMakeGroup);
    if (!entry || std::memcmp(entry, kEntry, sizeof kEntry) != 0) fail("the entry's instructions");

    one_by_one(false);
    check(ends_early(false), "the game's own wait ends with a job left (or this test shows nothing)");
    one_by_one(true);
    ours_only();
    for (const int mutant : {1, 2, 3, 4}) {
        if (!caught(mutant)) {
            ++g_failed;
            std::printf("FAIL: mutant %d not caught\n", mutant);
        }
    }
    // On a crowded machine the pool's threads are seldom awake when a job comes: more of the game's, until one was early.
    int game = 0, game_guarded = 0, times = 0;
    while (times < 1 || (game + game_guarded == 0 && times < 20)) {
        game += pool_rounds(false, rounds, false);
        game_guarded += pool_rounds(false, rounds, true);
        ++times;
    }
    const int mine = pool_rounds(true, rounds, false), mine_guarded = pool_rounds(true, rounds, true);
    std::printf("%s: %d groups each: the game's wait left jobs running %d times (%d with a count held for each)%s, ours %d (%d)\n", kTest,
                rounds, game, game_guarded, times > 1 ? " in more than one go" : "", mine, mine_guarded);
    check(game + game_guarded > 0, "the pool: the game's wait never ended early (or this test shows nothing)");
    check(mine == 0 && mine_guarded == 0, "the pool: ours ends with every job done");
    report();
    if (g_failed) {
        std::printf("%s: %d failures\n", kTest, g_failed);
        return 1;
    }
    std::printf("%s: ok - 4 mutants caught\n", kTest);
    return 0;
}
