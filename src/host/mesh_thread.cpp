// The thread that makes what the draws ask for once (mesh_thread.h).
#include "host/mesh_thread.h"

#include "core/portable.h"

#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace mesh_thread {

namespace {

struct Work {
    void (*work)(void*);
    void* with;
};

struct Thread {
    std::mutex mu;
    std::condition_variable some, none;
    std::deque<Work> asked;  // under mu
    bool busy = false;       // under mu

    void run() {
        host_thread_set_name("bb-meshes");
        host_thread_below_normal();
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            if (asked.empty()) {
                busy = false;
                none.notify_all();
                some.wait(lk, [this] { return !asked.empty(); });
            }
            busy = true;
            const Work w = asked.front();
            asked.pop_front();
            lk.unlock();
            w.work(w.with);
            lk.lock();
        }
    }
};

Thread& thread() {
    static Thread* const t = [] {
        auto* const made = new Thread;  // never destroyed: it runs until the program's end
        std::thread([made] { made->run(); }).detach();
        return made;
    }();
    return *t;
}

}  // namespace

void later(void (*work)(void*), void* with) {
    Thread& t = thread();
    {
        std::lock_guard<std::mutex> lk(t.mu);
        t.asked.push_back({work, with});
    }
    t.some.notify_one();
}

void settle() {
    Thread& t = thread();
    std::unique_lock<std::mutex> lk(t.mu);
    t.none.wait(lk, [&t] { return t.asked.empty() && !t.busy; });
}

}  // namespace mesh_thread
