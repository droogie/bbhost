#pragma once

// Discord Rich Presence, built in: what the hunter is doing on their Discord
// profile - the area, the boss being fought, level and deaths, other hunters
// in the world - through the Discord desktop app's local IPC (a named pipe on
// Windows, a Unix socket on Linux; Flatpak and Snap Discord included). No
// DLL and no network of our own: nothing leaves the PC but what the Discord
// app itself sends.
//
// One thread of its own: it looks for the Discord app every 10 s until one
// answers, reads the game's state every 2 s (host_read_safe reads only) and
// sends an activity when it changes, at most once in 15 s (Discord's rate).
// The connection is dropped and looked for again when Discord closes.
//
// [online] discord_presence = true (the Online page's Discord Rich Presence),
// BBHOST_DISCORD=0|1 for a run. discord_presence_set() turns it on or off
// while the game runs: off clears the activity and closes the pipe.

void discord_presence_start();
void discord_presence_set(bool on);
bool discord_presence_on();
// What to share (the Online page's rows), live.
struct DiscordShare {
    bool area = true;    // "Exploring Central Yharnam", else "Out on the hunt"
    bool boss = true;    // "Fighting Vicar Amelia" while a boss is near
    bool stats = true;   // "Level 120 - 37 deaths"
    bool online = true;  // "2 other hunters"
};
void discord_presence_share(const DiscordShare& s);
// The connection as the Online page shows it ("Connected", "Discord is not
// running", "Off").
const char* discord_presence_status();
void discord_presence_stop();
