// The callbacks plugins register by name (host/task_hooks.cpp: the main
// loop's points; host/script_hooks.cpp: the scripts' own instructions;
// host/chr_hooks.cpp: a character's own time), and the rules all of them
// follow (host/draw_hooks.cpp's have lists of their own):
//   - one of a plugin that is off is not called; a plugin that goes takes
//     its own along;
//   - what remove() has taken away is not running once it returns and is not
//     called again: it waits for a call on another thread. From inside a
//     callback it waits for none - that would be waiting for itself;
//   - one that throws a C++ exception is caught, and not called again until
//     it is registered again.
// Any thread. A call runs without the lock, so a callback may register others
// and take away others or itself.
#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace plugin_calls {

// The call this thread is in: the plugin and what it was called as ("on_task
// callback"); null outside one. For a crash report, and for a removal, which
// from inside any callback waits for none: on another thread one may be
// waiting for this one.
struct In {
    const char* plugin = nullptr;
    const char* what = nullptr;
};
inline thread_local In t_in;
// In it from here to the end of the scope.
class Inside {
public:
    Inside(const char* plugin, const char* what) : outer_(t_in) { t_in = {plugin, what}; }
    ~Inside() { t_in = outer_; }
    Inside(const Inside&) = delete;
    Inside& operator=(const Inside&) = delete;

private:
    const In outer_;
};

struct Entry {
    std::string name;  // the plugin's
    void* user = nullptr;
    bool gone = false;    // taken away: a call that has found it does not make it
    bool thrown = false;  // it threw
    int running = 0;      // calls of it now
};

// Entries of one kind: E is an Entry with what it is called for. Everything
// but the constructor under lock().
template <class E>
class List {
public:
    using Ref = std::shared_ptr<E>;
    using Lock = std::unique_lock<std::mutex>;

    Lock lock() { return Lock(mu_); }
    Lock try_lock() { return Lock(mu_, std::try_to_lock); }  // from where waiting for it might never end
    const std::vector<Ref>& entries() const { return entries_; }
    void add(Ref e) { entries_.push_back(std::move(e)); }

    template <class Which>
    Ref find(Which which) const {
        const auto it = std::find_if(entries_.begin(), entries_.end(), [&](const Ref& e) { return which(*e); });
        return it != entries_.end() ? *it : nullptr;
    }

    // Whether it is called: neither gone, thrown nor its plugin off.
    bool called(const E& e) const { return !e.gone && !e.thrown && !off(e.name); }
    bool off(const std::string& name) const { return std::find(off_.begin(), off_.end(), name) != off_.end(); }

    // call(e), outside the lock. False when it threw: it is marked, and the
    // caller says so in the log.
    template <class Call>
    bool make(Lock& lk, const Ref& e, const char* what, Call call) {
        ++e->running;
        lk.unlock();
        bool threw = false;
        {
            const Inside in(e->name.c_str(), what);
            try {
                call(*e);
            } catch (...) {
                threw = true;
            }
        }
        lk.lock();
        --e->running;
        returned_.notify_all();
        if (threw) e->thrown = true;
        return !threw;
    }

    // Those `which` says go. `then` runs once they are out of the list, before
    // the wait. How many they were.
    template <class Which, class Then>
    std::size_t remove(Lock& lk, Which which, Then then) {
        std::vector<Ref> gone;
        std::copy_if(entries_.begin(), entries_.end(), std::back_inserter(gone), [&](const Ref& e) { return which(*e); });
        if (gone.empty()) return 0;
        for (const Ref& e : gone) e->gone = true;
        entries_.erase(std::remove_if(entries_.begin(), entries_.end(), [](const Ref& e) { return e->gone; }), entries_.end());
        then();
        if (!t_in.plugin) returned_.wait(lk, [&] { return std::none_of(gone.begin(), gone.end(), [](const Ref& e) { return e->running > 0; }); });
        return gone.size();
    }

    void plugin_on(const std::string& name, bool on) {
        if (on) off_.erase(std::remove(off_.begin(), off_.end(), name), off_.end());
        else if (!off(name)) off_.push_back(name);
    }

private:
    std::mutex mu_;
    std::vector<Ref> entries_;      // in the order they were registered
    std::vector<std::string> off_;  // the plugins that are off
    std::condition_variable returned_;
};

}  // namespace plugin_calls
