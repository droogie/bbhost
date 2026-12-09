// Discord Rich Presence through the Discord app's local IPC (discord_presence.h).
//
// The protocol: frames of a little-endian u32 opcode, a u32 length and that
// many bytes of JSON. Opcode 0 is the handshake ({"v":1,"client_id":...},
// answered by a READY dispatch), 1 a command (SET_ACTIVITY), 2 close, 3 ping
// (answered with 4, pong). Windows: \\?\pipe\discord-ipc-0..9. Elsewhere: a
// Unix socket discord-ipc-0..9 in $XDG_RUNTIME_DIR, $TMPDIR, $TMP, $TEMP or
// /tmp, or the same under Flatpak's app/com.discordapp.Discord/ and Snap's
// snap.discord/ there.
//
// The application id and its art (large images by area, the hunters_dream
// artwork otherwise) are the ones the community's discord_rpc plugin
// registered, so profiles look the same as with it.
#include "host/discord_presence.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <fcntl.h>
#include <cerrno>
#endif

#include "../include/bbhost_plugin.h"
#include "engine/player_data.h"
#include "engine/world_chr.h"
#include "log.h"

int host_chr_list(BbChr* out, std::size_t max, std::size_t* count);  // host/plugins.cpp
int host_param_get(const char* table, std::uint32_t id, const char* field, char* out, std::size_t n);

namespace {

constexpr const char* kClientId = "1575710532592345128";

// --- the pipe -----------------------------------------------------------------

struct Pipe {
#if defined(_WIN32)
    HANDLE h = INVALID_HANDLE_VALUE;
    bool open() const { return h != INVALID_HANDLE_VALUE; }
    void close() {
        if (open()) CloseHandle(h);
        h = INVALID_HANDLE_VALUE;
    }
    bool connect(int i) {
        char name[64];
        std::snprintf(name, sizeof name, "\\\\?\\pipe\\discord-ipc-%d", i);
        h = CreateFileA(name, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
        return open();
    }
    bool write(const void* p, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(p);
        while (n) {
            DWORD w = 0;
            if (!WriteFile(h, b, static_cast<DWORD>(n), &w, nullptr) || !w) return false;
            b += w;
            n -= w;
        }
        return true;
    }
    // How many bytes wait to be read; -1 when the pipe broke.
    long pending() {
        DWORD avail = 0;
        if (!PeekNamedPipe(h, nullptr, 0, nullptr, &avail, nullptr)) return -1;
        return static_cast<long>(avail);
    }
    bool read(void* p, std::size_t n) {
        auto* b = static_cast<std::uint8_t*>(p);
        while (n) {
            DWORD r = 0;
            if (!ReadFile(h, b, static_cast<DWORD>(n), &r, nullptr) || !r) return false;
            b += r;
            n -= r;
        }
        return true;
    }
#else
    int fd = -1;
    bool open() const { return fd >= 0; }
    void close() {
        if (fd >= 0) ::close(fd);
        fd = -1;
    }
    static std::vector<std::string> dirs() {
        std::vector<std::string> base;
        for (const char* v : {"XDG_RUNTIME_DIR", "TMPDIR", "TMP", "TEMP"}) {
            if (const char* e = std::getenv(v); e && e[0]) base.emplace_back(e);
        }
        base.emplace_back("/tmp");
        std::vector<std::string> out;
        for (const std::string& b : base) {
            for (const char* sub : {"", "/app/com.discordapp.Discord", "/snap.discord", "/app/com.discordapp.DiscordCanary",
                                    "/.flatpak/dev.vencord.Vesktop/xdg-run"}) {
                std::string d = b + sub;
                if (std::find(out.begin(), out.end(), d) == out.end()) out.push_back(std::move(d));
            }
        }
        return out;
    }
    bool connect(int i) {
        for (const std::string& d : dirs()) {
            sockaddr_un a{};
            a.sun_family = AF_UNIX;
            const int n = std::snprintf(a.sun_path, sizeof a.sun_path, "%s/discord-ipc-%d", d.c_str(), i);
            if (n <= 0 || static_cast<std::size_t>(n) >= sizeof a.sun_path) continue;
            fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
            if (fd < 0) return false;
#if defined(SO_NOSIGPIPE)
            int one = 1;
            setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
            if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0) return true;
            close();
        }
        return false;
    }
    bool write(const void* p, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(p);
        while (n) {
#if defined(MSG_NOSIGNAL)
            const ssize_t w = ::send(fd, b, n, MSG_NOSIGNAL);
#else
            const ssize_t w = ::send(fd, b, n, 0);
#endif
            if (w <= 0) {
                if (w < 0 && errno == EINTR) continue;
                return false;
            }
            b += w;
            n -= static_cast<std::size_t>(w);
        }
        return true;
    }
    long pending() {
        std::uint8_t c;
        const ssize_t r = ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
        if (r > 0) return 1;
        if (r == 0) return -1;  // closed
        return (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) ? 0 : -1;
    }
    bool read(void* p, std::size_t n) {
        auto* b = static_cast<std::uint8_t*>(p);
        while (n) {
            const ssize_t r = ::recv(fd, b, n, 0);
            if (r <= 0) {
                if (r < 0 && errno == EINTR) continue;
                return false;
            }
            b += r;
            n -= static_cast<std::size_t>(r);
        }
        return true;
    }
#endif
};

bool send_frame(Pipe& p, std::uint32_t op, const std::string& json) {
    std::uint8_t head[8];
    const auto len = static_cast<std::uint32_t>(json.size());
    for (int i = 0; i < 4; ++i) {
        head[i] = static_cast<std::uint8_t>(op >> (8 * i));
        head[4 + i] = static_cast<std::uint8_t>(len >> (8 * i));
    }
    return p.write(head, 8) && p.write(json.data(), json.size());
}

bool read_frame(Pipe& p, std::uint32_t* op, std::string* json) {
    std::uint8_t head[8];
    if (!p.read(head, 8)) return false;
    std::uint32_t o = 0, len = 0;
    for (int i = 0; i < 4; ++i) {
        o |= std::uint32_t(head[i]) << (8 * i);
        len |= std::uint32_t(head[4 + i]) << (8 * i);
    }
    if (len > (1u << 20)) return false;
    json->resize(len);
    if (len && !p.read(json->data(), len)) return false;
    *op = o;
    return true;
}

std::string escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (const unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", c);
                    o += b;
                } else {
                    o += static_cast<char>(c);
                }
        }
    }
    return o;
}

// --- what the hunter is doing --------------------------------------------------

struct Area {
    std::uint8_t area, block;  // block 0xff: any
    const char* name;
    const char* image;
};
constexpr Area kAreas[] = {
    {21, 0, "Hunter's Dream", "hunters_dream"},
    {21, 1, "Abandoned Old Workshop", "abandoned_old_workshop"},
    {22, 0xff, "Hemwick Charnel Lane", "hemwick_charnel_lane"},
    {23, 0xff, "Old Yharnam", "old_yharnam"},
    {24, 0, "Cathedral Ward", "cathedral_ward"},
    {24, 1, "Central Yharnam", "central_yharnam"},
    {24, 2, "Upper Cathedral Ward", "upper_cathedral_ward"},
    {25, 0xff, "Cainhurst Castle", "cainhurst_castle"},
    {26, 0xff, "Nightmare of Mensis", "nightmare_of_mensis"},
    {27, 0xff, "Forbidden Woods", "forbidden_woods"},
    {28, 0xff, "Yahar'gul, Unseen Village", "yahargul"},
    {29, 0xff, "Chalice Dungeon", "chalice_dungeon"},
    {32, 0xff, "Byrgenwerth", "byrgenwerth"},
    {33, 0xff, "Nightmare Frontier", "nightmare_frontier"},
    {34, 0xff, "Hunter's Nightmare", "hunters_nightmare"},
    {35, 0xff, "Research Hall", "research_hall"},
    {36, 0xff, "Fishing Hamlet", "fishing_hamlet"},
};

const Area* area_of(std::uint32_t block) {
    const auto a = static_cast<std::uint8_t>(block >> 24), b = static_cast<std::uint8_t>(block >> 16);
    for (const Area& x : kAreas) {
        if (x.area == a && (x.block == 0xff || x.block == b)) return &x;
    }
    return nullptr;
}

// The bosses by their health bar's NpcName id - the nameId their NpcParam rows
// carry (plugins/boss_rush's kBosses).
struct Boss {
    std::int32_t name_id;
    const char* name;
};
constexpr Boss kBosses[] = {
    {500000, "Cleric Beast"},
    {271000, "Father Gascoigne"},
    {272000, "Father Gascoigne"},
    {209000, "Blood-starved Beast"},
    {502000, "Vicar Amelia"},
    {210000, "The Witch of Hemwick"},
    {508000, "Darkbeast Paarl"},
    {212010, "Shadow of Yharnam"},
    {510000, "Rom, the Vacuous Spider"},
    {507000, "The One Reborn"},
    {232000, "Martyr Logarius"},
    {512000, "Amygdala"},
    {257000, "Celestial Emissary"},
    {251000, "Ebrietas, Daughter of the Cosmos"},
    {551000, "Mergo's Wet Nurse"},
    {451000, "Ludwig, the Holy Blade"},
    {403000, "Living Failures"},
    {452000, "Lady Maria of the Astral Clocktower"},
    {450000, "Laurence, the First Vicar"},
    {453000, "Orphan of Kos"},
    {313000, "Undead Giant"},
    {304000, "Merciless Watchers"},
    {501000, "Watchdog of the Old Lords"},
    {75000, "Beast-possessed Soul"},
    {216000, "Keeper of the Old Lords"},
    {305000, "Pthumerian Elder / Descendant"},
    {509000, "Bloodletting Beast"},
    {504000, "Abhorrent Beast"},
    {306000, "Yharnam, Pthumerian Queen"},
};

struct State {
    bool in_world = false;
    std::string details, state, image, image_text;
    bool operator==(const State& o) const {
        return in_world == o.in_world && details == o.details && state == o.state && image == o.image &&
               image_text == o.image_text;
    }
};

// A boss within 60 m of the player, alive and its fight begun (hurt, or its
// bar's NpcParam among the known): the nearest one's name.
const char* boss_near(const std::vector<BbChr>& chrs) {
    const BbChr* me = nullptr;
    for (const BbChr& c : chrs) {
        if (c.is_player) me = &c;
    }
    if (!me) return nullptr;
    const char* best = nullptr;
    float best_d = 60.0f * 60.0f;
    for (const BbChr& c : chrs) {
        if (c.is_player || c.npc_param < 0 || c.hp <= 0 || c.max_hp <= 0) continue;
        char v[32] = {};
        if (host_param_get("NpcParam", static_cast<std::uint32_t>(c.npc_param), "nameId", v, sizeof v) != 0) continue;
        const long id = std::strtol(v, nullptr, 10);
        const Boss* b = nullptr;
        for (const Boss& x : kBosses) {
            if (x.name_id == id) b = &x;
        }
        if (!b) continue;
        const float dx = c.pos[0] - me->pos[0], dy = c.pos[1] - me->pos[1], dz = c.pos[2] - me->pos[2];
        const float d = dx * dx + dy * dy + dz * dz;
        if (d < best_d) {
            best_d = d;
            best = b->name;
        }
    }
    return best;
}

State read_state(const DiscordShare& share) {
    State s;
    std::uint32_t block = 0;
    std::int64_t level = 0;
    const bool placed = world_player_block(&block);
    const bool loaded = player_stat_get("level", &level) && level > 0;
    if (!placed && !loaded) {
        s.details = "In the main menu";
        s.image = "hunters_dream";
        s.image_text = "Bloodborne on PC, through bbhost";
        return s;
    }
    s.in_world = true;
    const Area* area = placed ? area_of(block) : nullptr;
    std::vector<BbChr> chrs(256);
    std::size_t n = 0;
    if (placed && host_chr_list(chrs.data(), chrs.size(), &n) == 0) chrs.resize(std::min(n, chrs.size()));
    else chrs.clear();

    const char* boss = share.boss && !chrs.empty() ? boss_near(chrs) : nullptr;
    char line[160];
    if (boss) {
        std::snprintf(line, sizeof line, "Fighting %s", boss);
    } else if (!share.area || !area) {
        std::snprintf(line, sizeof line, "%s", area && area->area == 21 && area->block == 0 && share.area
                                                     ? "Resting in the Hunter's Dream"
                                                     : "Out on the hunt");
    } else if (area->area == 21 && area->block == 0) {
        std::snprintf(line, sizeof line, "Resting in the Hunter's Dream");
    } else if (area->area == 29) {
        std::snprintf(line, sizeof line, "Delving a Chalice Dungeon");
    } else {
        std::snprintf(line, sizeof line, "Exploring %s", area->name);
    }
    s.details = line;

    std::string st;
    if (share.stats && loaded) {
        std::int64_t deaths = 0, ng = 0;
        player_stat_get("deaths", &deaths);
        player_stat_get("ng_cycle", &ng);
        char b[96];
        if (ng > 0) std::snprintf(b, sizeof b, "Level %lld, NG+%lld", static_cast<long long>(level), static_cast<long long>(ng));
        else std::snprintf(b, sizeof b, "Level %lld", static_cast<long long>(level));
        st = b;
        std::snprintf(b, sizeof b, " - %lld death%s", static_cast<long long>(deaths), deaths == 1 ? "" : "s");
        st += b;
    }
    if (share.online && !chrs.empty()) {
        unsigned others = 0;
        for (const BbChr& c : chrs) {
            if (!c.is_player && c.npc_param < 0) ++others;
        }
        if (others) {
            char b[64];
            std::snprintf(b, sizeof b, "%s%u other hunter%s", st.empty() ? "" : " - ", others, others == 1 ? "" : "s");
            st += b;
        }
    }
    s.state = st;
    s.image = share.area && area ? area->image : "hunters_dream";
    s.image_text = share.area && area ? area->name : "Bloodborne";
    return s;
}

std::string activity_json(const State& s, std::int64_t start) {
    std::string a = "{";
    a += "\"details\":\"" + escape(s.details) + "\"";
    if (!s.state.empty()) a += ",\"state\":\"" + escape(s.state) + "\"";
    a += ",\"timestamps\":{\"start\":" + std::to_string(start) + "}";
    a += ",\"assets\":{\"large_image\":\"" + escape(s.image) + "\",\"large_text\":\"" + escape(s.image_text) +
         "\",\"small_image\":\"bbhost\",\"small_text\":\"bbhost\"}";
    a += ",\"buttons\":[{\"label\":\"The Hunter's Dream\",\"url\":\"https://thehuntersdream.com/\"},"
         "{\"label\":\"bbhost on GitHub\",\"url\":\"https://github.com/droogie/bbhost\"}]";
    a += ",\"instance\":false}";
    return a;
}

unsigned long current_pid() {
#if defined(_WIN32)
    return GetCurrentProcessId();
#else
    return static_cast<unsigned long>(getpid());
#endif
}

// --- the thread ------------------------------------------------------------------

std::mutex g_mu;
std::condition_variable g_cv;
std::thread g_thread;
bool g_quit = false;        // under g_mu
bool g_enabled = false;     // under g_mu
bool g_changed = false;     // under g_mu: enable or share changed
DiscordShare g_share;       // under g_mu
std::atomic<const char*> g_status{"Off"};

void run() {
    Pipe pipe;
    unsigned nonce = 0;
    const std::int64_t start = static_cast<std::int64_t>(std::time(nullptr));
    State sent;
    bool have_sent = false;
    auto last_send = std::chrono::steady_clock::now() - std::chrono::seconds(60);
    auto next_try = std::chrono::steady_clock::now();
    bool reported_absent = false;

    for (;;) {
        bool enabled;
        DiscordShare share;
        bool changed;
        {
            std::unique_lock lk(g_mu);
            g_cv.wait_for(lk, std::chrono::seconds(2), [] { return g_quit || g_changed; });
            if (g_quit) break;
            enabled = g_enabled;
            share = g_share;
            changed = g_changed;
            g_changed = false;
        }
        if (!enabled) {
            if (pipe.open()) {
                // An activity of null clears it.
                send_frame(pipe, 1,
                           "{\"cmd\":\"SET_ACTIVITY\",\"args\":{\"pid\":" + std::to_string(current_pid()) +
                               ",\"activity\":null},\"nonce\":\"" + std::to_string(++nonce) + "\"}");
                pipe.close();
                host_log("discord: off");
            }
            have_sent = false;
            g_status.store("Off");
            continue;
        }
        const auto now = std::chrono::steady_clock::now();
        if (!pipe.open()) {
            if (now < next_try) continue;
            next_try = now + std::chrono::seconds(10);
            bool ok = false;
            for (int i = 0; i < 10 && !ok; ++i) {
                if (!pipe.connect(i)) continue;
                std::uint32_t op = 0;
                std::string reply;
                if (send_frame(pipe, 0, std::string("{\"v\":1,\"client_id\":\"") + kClientId + "\"}") &&
                    read_frame(pipe, &op, &reply) && op == 1 && reply.find("READY") != std::string::npos) {
                    host_log("discord: connected (ipc %d)", i);
                    ok = true;
                } else {
                    host_log("discord: ipc %d refused the handshake: %.150s", i, reply.c_str());
                    pipe.close();
                }
            }
            if (!ok) {
                if (!reported_absent) host_log("discord: not running (looking every 10 s)");
                reported_absent = true;
                g_status.store("Discord is not running");
                continue;
            }
            reported_absent = false;
            have_sent = false;
            g_status.store("Connected");
        }
        // What Discord sent meanwhile: answers to our commands, a ping, or a close.
        bool broken = false;
        for (long avail; !broken && (avail = pipe.pending()) != 0;) {
            std::uint32_t op = 0;
            std::string body;
            if (avail < 0 || !read_frame(pipe, &op, &body)) {
                broken = true;
                break;
            }
            if (op == 2) {
                host_log("discord: closed the connection: %.150s", body.c_str());
                broken = true;
            } else if (op == 3) {
                send_frame(pipe, 4, body);
            } else if (body.find("\"ERROR\"") != std::string::npos) {
                host_log("discord: %.160s", body.c_str());
            }
        }
        if (broken) {
            pipe.close();
            g_status.store("Discord is not running");
            next_try = now + std::chrono::seconds(3);
            continue;
        }
        const State s = read_state(share);
        if (have_sent && s == sent && !changed) continue;
        if (have_sent && now - last_send < std::chrono::seconds(15)) continue;  // Discord's rate: kept for next time
        const std::string cmd = "{\"cmd\":\"SET_ACTIVITY\",\"args\":{\"pid\":" + std::to_string(current_pid()) +
                                ",\"activity\":" + activity_json(s, start) + "},\"nonce\":\"" +
                                std::to_string(++nonce) + "\"}";
        if (!send_frame(pipe, 1, cmd)) {
            pipe.close();
            g_status.store("Discord is not running");
            continue;
        }
        sent = s;
        have_sent = true;
        last_send = now;
    }
    pipe.close();
}

}  // namespace

void discord_presence_start() {
    std::lock_guard lk(g_mu);
    if (const char* e = std::getenv("BBHOST_DISCORD"); e && (e[0] == '0' || e[0] == '1')) g_enabled = e[0] == '1';
    if (g_thread.joinable()) return;
    g_quit = false;
    g_thread = std::thread(run);
}

void discord_presence_set(bool on) {
    {
        std::lock_guard lk(g_mu);
        if (const char* e = std::getenv("BBHOST_DISCORD"); e && (e[0] == '0' || e[0] == '1')) on = e[0] == '1';
        if (g_enabled == on) return;
        g_enabled = on;
        g_changed = true;
    }
    g_cv.notify_all();
}

bool discord_presence_on() {
    std::lock_guard lk(g_mu);
    return g_enabled;
}

void discord_presence_share(const DiscordShare& s) {
    {
        std::lock_guard lk(g_mu);
        g_share = s;
        g_changed = true;
    }
    g_cv.notify_all();
}

const char* discord_presence_status() { return g_status.load(); }

void discord_presence_stop() {
    {
        std::lock_guard lk(g_mu);
        g_quit = true;
    }
    g_cv.notify_all();
    if (g_thread.joinable()) g_thread.join();
}
