#pragma once

// The online servers the setup window (host/launcher.cpp) and the F9 menu
// (host/options.cpp) offer; anything else is "Custom". Both take only https
// and signed-in players; the playtest server as the playtest kit's
// bbhost-playtest.toml has it.
struct OnlineServer {
    const char* label;
    const char* host;
    const char* scheme;
    bool verify_tls, require_account;
    const char* auth_server;  // where /auth/* goes ("": the NP server's origin)
};
constexpr OnlineServer kOnlineServers[] = {
    {"Live server (thehuntersdream.com)", "thehuntersdream.com", "https", true, true, "https://thehuntersdream.com"},
    {"Playtest server (dev.thehuntersdream.com)", "dev.thehuntersdream.com", "https", true, true, "https://dev.thehuntersdream.com"},
};
constexpr int kOnlineServerCount = static_cast<int>(sizeof(kOnlineServers) / sizeof(kOnlineServers[0]));
