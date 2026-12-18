// core/thread_plan.h: which cores the frame's threads get, on the CPUs the
// rule was written for.
#include "core/thread_plan.h"

#include <cstdio>
#include <cstdlib>
#include <set>

using thread_plan::Core;
using thread_plan::Plan;
using thread_plan::Set;

namespace {

int g_failed = 0;
#define CHECK(x)                                                         \
    do {                                                                 \
        if (!(x)) {                                                      \
            std::printf("FAILED line %d: %s\n", __LINE__, #x);           \
            ++g_failed;                                                  \
        }                                                                \
    } while (0)

// `n` cores of `threads` logical processors each, ids counting on from `first_id`.
std::vector<Core> cores(int n, int threads, std::uint32_t cache, std::uint32_t speed, std::uint32_t first_id) {
    std::vector<Core> out;
    for (int i = 0; i < n; ++i) {
        Core c;
        c.cache = cache;
        c.speed = speed;
        for (int t = 0; t < threads; ++t) c.cpus.push_back(first_id + static_cast<std::uint32_t>(i * threads + t));
        c.first = c.cpus.front() == 0;
        out.push_back(c);
    }
    return out;
}
std::vector<Core> join(std::vector<Core> a, const std::vector<Core>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

// No logical processor in two of the plan's own-core sets or in one of them and the shared pool; none is logical
// processor 0; every one of the machine's is somewhere.
void check_whole(const Plan& p, const std::vector<Core>& all) {
    std::set<std::uint32_t> seen;
    const auto own = [&](const Set& s) {
        for (std::uint32_t id : s) {
            CHECK(id != 0);
            CHECK(seen.insert(id).second);
        }
    };
    own(p.cp);
    own(p.record);
    own(p.main);
    own(p.render);
    for (const Set& r : p.run) own(r);
    for (std::uint32_t id : p.shared) CHECK(seen.insert(id).second);
    std::size_t total = 0;
    for (const Core& c : all) total += c.cpus.size();
    CHECK(seen.size() == total);
    for (std::uint32_t id : p.feed_pool) CHECK(std::find(p.shared.begin(), p.shared.end(), id) != p.shared.end());
    for (std::uint32_t id : p.game_pool) CHECK(std::find(p.shared.begin(), p.shared.end(), id) != p.shared.end());
}

}  // namespace

int main() {
    {  // a Steam Deck: 4 cores, 8 threads
        const Plan p = thread_plan::make(cores(4, 2, 0, 0, 0));
        CHECK(!p.on);
        CHECK(p.cp.empty() && p.shared.empty());
    }
    {  // a six-core desktop
        const Plan p = thread_plan::make(cores(6, 2, 0, 0, 0));
        CHECK(!p.on);
    }
    {  // eight cores, one cache: the command processor and the main loop only, at opposite ends, off core 0
        const auto all = cores(8, 2, 0, 0, 0);
        const Plan p = thread_plan::make(all);
        CHECK(p.on && !p.two_caches);
        CHECK((p.cp == Set{2, 3}));
        CHECK((p.main == Set{14, 15}));
        CHECK(p.record.empty() && p.render.empty() && p.run[0].empty());
        CHECK(p.feed_pool.empty() && p.game_pool.empty());
        CHECK(p.shared.size() == 12);
        check_whole(p, all);
    }
    {  // a Ryzen AI Max+ 395: 16 cores, two caches of 8
        const auto all = join(cores(8, 2, 0, 0, 0), cores(8, 2, 1, 0, 16));
        const Plan p = thread_plan::make(all);
        CHECK(p.on && p.two_caches);
        CHECK((p.cp == Set{2, 3}));
        CHECK((p.record == Set{4, 5}));
        CHECK((p.run[0] == Set{6, 7}) && (p.run[1] == Set{8, 9}) && (p.run[2] == Set{10, 11}));
        CHECK((p.main == Set{16, 17}));
        CHECK((p.render == Set{18, 19}));
        CHECK((p.feed_pool == Set{0, 1, 12, 13, 14, 15}));
        CHECK(p.game_pool.size() == 12 && p.game_pool.front() == 20);
        CHECK(p.shared.size() == 18);
        check_whole(p, all);
    }
    {  // the same machine where no run is ever forked (GX's upload heap bound in place): the run workers' cores go to
       // the feed side's pool, every other core as before
        const auto all = join(cores(8, 2, 0, 0, 0), cores(8, 2, 1, 0, 16));
        const Plan with = thread_plan::make(all);
        const Plan p = thread_plan::make(all, false);
        CHECK(p.on && p.two_caches);
        CHECK(p.cp == with.cp && p.record == with.record && p.main == with.main && p.render == with.render);
        CHECK(p.run[0].empty() && p.run[1].empty() && p.run[2].empty());
        CHECK((p.feed_pool == Set{0, 1, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}));
        CHECK(p.game_pool == with.game_pool);
        CHECK(p.shared.size() == 24);
        check_whole(p, all);
    }
    {  // twelve cores, two caches of 6, without the run workers: the feed side has a pool again (the first core and
       // the three the workers had)
        const auto all = join(cores(6, 2, 0, 0, 0), cores(6, 2, 1, 0, 12));
        const Plan p = thread_plan::make(all, false);
        CHECK(p.on && p.feed_pool.size() == 8);
        check_whole(p, all);
    }
    {  // twelve cores, two caches of 6 (a Ryzen 9 5900X): every role, the feed side's pool one core - no pool
        const auto all = join(cores(6, 2, 0, 0, 0), cores(6, 2, 1, 0, 12));
        const Plan p = thread_plan::make(all);
        CHECK(p.on && p.two_caches);
        CHECK(!p.cp.empty() && !p.record.empty() && !p.run[2].empty() && !p.main.empty() && !p.render.empty());
        CHECK(p.feed_pool.empty());
        CHECK(p.game_pool.size() == 8);
        check_whole(p, all);
    }
    {  // a hybrid: 8 fast cores of two threads, 16 slower of one - only the fast ones are given
        const auto all = join(cores(8, 2, 0, 1, 0), cores(16, 1, 0, 0, 16));
        const Plan p = thread_plan::make(all);
        CHECK(p.on && p.fast_cores == 8);
        CHECK((p.cp == Set{2, 3}));
        CHECK((p.main == Set{14, 15}));
        CHECK(p.shared.size() == 12 + 16);
        check_whole(p, all);
    }
    {  // a hybrid with 6 fast cores: nothing
        const Plan p = thread_plan::make(join(cores(6, 2, 0, 1, 0), cores(8, 1, 0, 0, 12)));
        CHECK(!p.on);
    }
    {  // sixteen cores without a second hardware thread, one cache
        const auto all = cores(16, 1, 0, 0, 0);
        const Plan p = thread_plan::make(all);
        CHECK(p.on && !p.two_caches);
        CHECK((p.cp == Set{1}) && (p.record == Set{2}) && (p.main == Set{15}) && (p.render == Set{14}));
        CHECK(p.shared.size() == 16 - 7);
        check_whole(p, all);
    }
    {  // the same machine with an affinity of all but logical processor 0 (Process Lasso's rule on it): the first core
       // is still the first core - its second hardware thread is not the command processor's - and the plan is the
       // one without the affinity
        auto all = join(cores(8, 2, 0, 0, 0), cores(8, 2, 1, 0, 16));
        all[0].cpus = {1};
        all[0].first = true;
        all[0].partial = true;
        const Plan p = thread_plan::make(all);
        CHECK(p.on && p.two_caches);
        CHECK((p.cp == Set{2, 3}));
        CHECK((p.record == Set{4, 5}));
        CHECK((p.main == Set{16, 17}));
        CHECK((p.feed_pool == Set{1, 12, 13, 14, 15}));
        check_whole(p, all);
    }
    {  // an affinity that leaves half of some cores: those are not given, the whole ones are
        auto all = cores(12, 2, 0, 0, 0);
        for (int i : {1, 2, 11}) {
            all[static_cast<std::size_t>(i)].cpus.pop_back();
            all[static_cast<std::size_t>(i)].partial = true;
        }
        const Plan p = thread_plan::make(all);
        CHECK(p.on);
        CHECK((p.cp == Set{6, 7}));
        CHECK((p.main == Set{20, 21}));
        check_whole(p, all);
    }
    {  // no cores read
        CHECK(!thread_plan::make({}).on);
    }
    if (g_failed) {
        std::printf("thread_plan_test: %d check(s) failed\n", g_failed);
        return 1;
    }
    std::printf("thread_plan_test: ok\n");
    return 0;
}
