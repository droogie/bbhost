// The movie player's events and its close (hle/avplayer.cpp), without a movie:
//
//   - the events come one by one, in order, on a thread of the player's own;
//   - closed from another thread, the player waits for the callback that is
//     running, and is freed once;
//   - closed from inside its own callback - as a game may answer the end of a
//     movie - the player lives until that callback has returned, its buffers
//     go back at once, nothing more is delivered, and its thread ends. (Until
//     v0.2.41 the player was freed under its thread; build this with
//     -fsanitize=address to see it.)
#include "hle/avplayer.cpp"

#include <cstdio>
#include <functional>
#include <map>

namespace {

int g_failed = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failed;
    std::printf("avplayer_events_test: FAILED: %s\n", what);
}

std::atomic<int> g_threads{0};  // delivery threads under way
std::atomic<int> g_given_back{0};
std::function<void(std::int32_t)> g_on_event;

GUEST_ABI void on_event(void*, std::int32_t event, std::int32_t, void*) { g_on_event(event); }
GUEST_ABI void give_back(void*, void*) { ++g_given_back; }

std::uintptr_t make_player(Player** out) {
    InitData init{};
    init.event_callback = reinterpret_cast<void*>(&on_event);
    init.deallocate = init.deallocate_texture = reinterpret_cast<void*>(&give_back);
    const std::uintptr_t h = hle_av_init(&init);
    std::lock_guard<std::mutex> lk(g_mu);
    *out = get(h);
    static int buffers[2];
    (*out)->video_buffers = {&buffers[0]};
    (*out)->audio_buffers = {&buffers[1]};
    return h;
}

bool wait_for(const std::function<bool()>& what) {
    for (int ms = 0; ms < 20000; ++ms) {
        if (what()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
}

void closed_from_outside() {
    Player* p = nullptr;
    const std::uintptr_t h = make_player(&p);
    std::vector<std::int32_t> seen;
    std::atomic<bool> in{false}, go{false};
    std::atomic<int> done{0};
    g_on_event = [&](std::int32_t e) {
        seen.push_back(e);
        in = true;
        while (!go) std::this_thread::yield();
        ++done;
    };
    g_given_back = 0;
    send_event(*p, kStatePlay);
    send_event(*p, kStateStop);
    check(wait_for([&] { return in.load(); }), "the first event is delivered");
    std::thread closer([&] { hle_av_close(h); });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    check(g_given_back == 0, "the close waits for the callback");
    go = true;
    closer.join();
    check(done == 2 && seen == std::vector<std::int32_t>({kStatePlay, kStateStop}), "both events, in order");
    check(g_given_back == 2 && g_threads == 0, "the buffers given back, the thread gone");
    check(hle_av_close(h) != 0, "closed once");
}

void closed_from_inside() {
    Player* p = nullptr;
    const std::uintptr_t h = make_player(&p);
    std::atomic<int> calls{0}, closed{-1};
    g_on_event = [&](std::int32_t e) {
        ++calls;
        if (e != kStateStop) return;
        send_event(*p, kStatePlay);  // what must not come any more
        closed = hle_av_close(h);
        check(g_given_back == 2, "the buffers go back within the close");
        check(p->init.event_callback != nullptr, "the player is there until the callback has returned");
    };
    g_given_back = 0;
    send_event(*p, kStatePlay);
    send_event(*p, kStateStop);
    check(wait_for([&] { return closed.load() == 0; }), "closed from its own callback");
    check(wait_for([] { return g_threads.load() == 0; }), "its thread ends");
    check(calls == 2, "nothing is delivered after the close");
    check(hle_av_close(h) != 0, "closed once");
}

}  // namespace

// What the player asks of the rest of bbhost.
void* hle_thread_enter_guest() {
    ++g_threads;
    return &g_threads;
}
void hle_thread_leave_guest(void*) { --g_threads; }
GUEST_ABI void hle_fs_host() {}
GUEST_ABI std::int64_t hle_call_guest6(void* fn, std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3, std::int64_t a4,
                                       std::int64_t a5) {
    return reinterpret_cast<std::int64_t(GUEST_ABI*)(std::int64_t, std::int64_t, std::int64_t, std::int64_t, std::int64_t, std::int64_t)>(fn)(
        a0, a1, a2, a3, a4, a5);
}
std::uint64_t hle_threads_made() { return 1; }
int hle_threads_starting() { return 0; }
std::string hle_fs_map_path(const char* path) { return path; }
void register_hle_fn(const char*, void*) {}

int main() {
    for (int round = 0; round < 50 && !g_failed; ++round) {
        closed_from_outside();
        closed_from_inside();
    }
    if (g_failed) return 1;
    std::printf("avplayer_events_test: ok\n");
    return 0;
}
