// A second activation of a live NpSignaling connection is answered like the
// first: the same connection, ESTABLISHED again (and MUTUAL_ACTIVATED when the
// peer activated too), nothing sent. The game can hold two connection objects
// for one player for a moment (its own connect and the one the peer's hello
// makes); the later one waits for ESTABLISHED with no timeout, so a connection
// that reported it once and never again left that player unreachable.
// Real signaling and peer-table code; UDP and guest callbacks are boundary
// stubs. No live server or game is needed.
#include "hle/np_signaling.cpp"
#include "core/config.h"
#include "core/portable.h"
#include "engine/summon_invite.h"
#include "net/http.h"
#include "np_signaling_fixture.h"
#include <array>
#include <cstdio>
#include <cstdlib>

namespace {
int failures = 0;
int checks = 0;
#define CHECK(c) do { ++checks; if (!(c)) { ++failures; std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); } } while (0)
struct Packet { std::uint32_t addr; std::uint16_t port; std::vector<std::uint8_t> bytes; };
std::vector<Packet> packets;
std::vector<std::array<std::int64_t, 6>> callbacks;  // ctx, conn, event, error, arg, -
HostConfig test_config;
int callback_marker;

std::uint16_t be16(std::uint16_t n) { return static_cast<std::uint16_t>((n << 8) | (n >> 8)); }
net::Peer peer(const char* name, unsigned member, unsigned addr, unsigned port) {
    net::Peer p;
    p.online_id = name;
    p.member_id = static_cast<std::uint16_t>(member);
    p.addr = addr;
    p.port = static_cast<std::uint16_t>(port);
    return p;
}

void receive(const net::Peer& p, Kind kind, Reason reason = kDeactivate) {
    std::uint8_t data[kPacketLen] = {};
    std::memcpy(data, kSignalMagic, sizeof(kSignalMagic));
    data[4] = kind;
    data[5] = reason;
    std::memcpy(data + kFromAt, p.online_id.data(), std::min(p.online_id.size(), kIdLen));
    std::memcpy(data + kToAt, "Local", 5);
    hle_np_signaling_control(data, sizeof(data), p.addr, be16(p.port));
}

int events(unsigned conn, std::uint16_t event) {
    int n = 0;
    for (const auto& c : callbacks) n += c[1] == conn && c[2] == event;
    return n;
}
}

const HostConfig& config() { return test_config; }
void host_thread_set_name(const char*) {}
void* hle_thread_enter_guest() { return nullptr; }
void hle_thread_leave_guest(void*) {}
extern "C" GUEST_ABI void hle_fs_host() {}
extern "C" GUEST_ABI std::int64_t hle_call_guest6(void*, std::int64_t a, std::int64_t b, std::int64_t c,
                                                   std::int64_t d, std::int64_t e, std::int64_t f) {
    callbacks.push_back({a, b, c, d, e, f});
    return 0;
}
void plugins_enter_world(const std::string&) {}
std::string plugins_ruleset() { return {}; }
void register_hle_fn(const char*, void*) {}
bool summon_invite_deliver(const SummonInvite&) { std::abort(); }
void summon_invite_host_extra(json::Value&) { std::abort(); }
void summon_invite_set_signaling_gate() { std::abort(); }
bool hle_net_p2p_stun(const char*, std::uint16_t, int, std::uint32_t*, std::uint16_t*, net::stun::Relay*) {
    std::abort();
}
void hle_net_p2p_punch(const char*, std::uint32_t, std::uint16_t, std::uint32_t, std::uint16_t) {}
void hle_net_p2p_signal(std::uint32_t addr, std::uint16_t port, const void* data, std::size_t n) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    packets.push_back({addr, port, {p, p + n}});
}
namespace net {
std::string account_name() { return {}; }
bool account_refused() { return false; }
bool account_logged_in() { return true; }
std::string np_server_base() { std::abort(); }
bool np_get(const std::string&, json::Value&, std::string&, int) { std::abort(); }
bool np_post(const std::string&, const json::Value&, json::Value&, std::string&, const HttpCall&, long*) {
    std::abort();
}
bool np_post(const std::string&, const json::Value&, json::Value&, std::string&, int) { std::abort(); }
std::string str_of(const json::Value& v, const char* key, const std::string& dflt) {
    const auto* p = v.find(key);
    return p && p->type == json::Value::Type::String ? p->string : dflt;
}
long long int_of(const json::Value& v, const char* key, long long dflt) {
    const auto* p = v.find(key);
    return p && p->type == json::Value::Type::Number ? static_cast<long long>(p->number) : dflt;
}
}

int main() {
    test_config.online_id = "Local";
    g_host_log_state = kHostLogOff;
    sig_term();
    signaling_test::reset_dispatch();
    net::peers_clear();
    unsigned ctx = 0;
    CHECK(sig_create_ctx(nullptr, &callback_marker, nullptr, &ctx) == 0);

    // We have just left the room (no peer table): the host's game activates
    // first, and its handshake reaches us before our game activates.
    const auto host = peer("Host", 1, 0x0100007f, 9307);
    receive(host, kActivationRequest);
    receive(host, kOffer);
    receive(host, kCheck);
    receive(host, kEstablishedMsg);
    CHECK(callbacks.empty());

    // Our game's own connect activates: the connection the host's request made,
    // up once the handshake check is answered.
    unsigned first = 0;
    CHECK(sig_activate(ctx, host.online_id.c_str(), &first) == 0);
    CHECK(first != 0);
    signaling_test::dispatch_ready();
    receive(host, kActivationAck);
    receive(host, kCheckAck);
    signaling_test::dispatch_ready();
    CHECK(events(first, kEvEstablished) == 1);
    CHECK(events(first, kEvMutualActivated) == 1);
    CHECK(events(first, kEvPeerActivated) == 0 && events(first, kEvDead) == 0);
    int status = 0;
    std::uint32_t addr = 0;
    std::uint16_t port = 0;
    CHECK(sig_status(ctx, first, &status, &addr, &port) == 0 && status == 2);
    CHECK(addr == host.addr && port == be16(host.port));

    // The object the host's hello made activates the same player: the same
    // connection, told ESTABLISHED and MUTUAL_ACTIVATED again, nothing sent.
    callbacks.clear();
    packets.clear();
    unsigned second = 0;
    CHECK(sig_activate(ctx, host.online_id.c_str(), &second) == 0);
    signaling_test::dispatch_ready();
    CHECK(second == first);
    CHECK(events(second, kEvEstablished) == 1);
    CHECK(events(second, kEvMutualActivated) == 1);
    CHECK(events(second, kEvPeerActivated) == 0 && events(second, kEvDead) == 0);
    CHECK(callbacks.size() == 2);
    CHECK(packets.empty());
    CHECK(sig_status(ctx, second, &status, &addr, &port) == 0 && status == 2);
    CHECK(addr == host.addr && port == be16(host.port));

    // And again for a third: each activation of a live connection is answered.
    callbacks.clear();
    unsigned third = 0;
    CHECK(sig_activate(ctx, host.online_id.c_str(), &third) == 0);
    signaling_test::dispatch_ready();
    CHECK(third == first && events(third, kEvEstablished) == 1 && events(third, kEvMutualActivated) == 1);
    CHECK(packets.empty());

    // A second activation while the handshake is still running gets nothing
    // early, and both share the one ESTABLISHED when the transport is up.
    const auto member = peer("Member", 2, 0x0200007f, 9308);
    net::peers_upsert(member);
    callbacks.clear();
    packets.clear();
    unsigned a = 0;
    unsigned b = 0;
    CHECK(sig_activate(ctx, member.online_id.c_str(), &a) == 0);
    signaling_test::dispatch_ready();
    CHECK(!packets.empty() && packets.front().bytes[4] == kActivationRequest);
    CHECK(sig_activate(ctx, member.online_id.c_str(), &b) == 0);
    signaling_test::dispatch_ready();
    CHECK(a == b && a != first);
    CHECK(callbacks.empty());
    receive(member, kAccept);
    receive(member, kCheckAck);
    signaling_test::dispatch_ready();
    CHECK(events(a, kEvEstablished) == 1);
    CHECK(events(a, kEvMutualActivated) == 0);
    CHECK(callbacks.size() == 1);

    // Closing it still works on the one connection both objects hold.
    callbacks.clear();
    CHECK(sig_deactivate(ctx, a) == 0);
    signaling_test::dispatch_ready();
    CHECK(events(a, kEvDead) == 1);
    CHECK(sig_deactivate(ctx, a) == kErrConnNotFound);

    std::printf("np_signaling_reactivate_test: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
