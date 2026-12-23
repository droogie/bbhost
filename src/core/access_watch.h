#pragma once

// A census of the CPU's accesses to memory the host wrote early
// (BBHOST_COPYBACK_WATCH=1, Linux; a check, never for play) - or read early
// (BBHOST_KNOWN_WATCH=1, below).
//
// With vertex data copied as recorded (host/vertex_recorded.h) the command
// processor makes a dynamic buffer's copy-back itself, as it walks the copy's
// token, where the GPU would have made it later, as it ran the copy. The game
// must not see the difference: nothing of the CPU may read or write those
// bytes between the command processor's write and the moment the GPU's copy
// would have landed - the copy's submission done, just before its labels land
// (a label is how GX learns the GPU is done, and only then hands the CPU that
// memory: a Map that waits).
//
// So each such range is watched over that window: every 4 KiB page of it, in
// every guest view of its bytes, is made inaccessible; a CPU access faults, is
// counted (in the range or beside it on the page, read or write, the thread)
// and is let through by opening the page for that one instruction (a single
// step) and closing it again; the window's end opens the pages. The host's
// own reads and writes go through the direct memory's mirror mapping, which
// is never protected. A buffer the CPU reached in a window is named: the
// renderer makes its later copy-backs the old way (vertex_recorded's
// kCbTouched).
//
// BBHOST_KNOWN_WATCH=1 watches the other way round: a middleware's vertex
// record copied as known memory (host/mw_native.h) - its library's bytes, final
// at the draw's call and kept until the draw has run, its library's promise -
// from the copy until the draw's submission has run. An access in the range
// then is the library touching bytes it promised to keep.
//
// The fault and trap handlers take no lock and no thread-local: they run on
// guest threads, whose FS is the guest's.

#include <cstdint>
#include <string>

// BBHOST_COPYBACK_WATCH=1 or BBHOST_KNOWN_WATCH=1 on a platform that has it (Linux).
bool access_watch_on();
// Which: the command processor's early copy-backs, the middleware's known copies.
bool access_watch_copybacks_on();
bool access_watch_known_on();
// Watches the `n` guest views `views` (each the address of the same `len`
// bytes) until access_watch_close(token); `key` names what the bytes are (a
// buffer's memory: access_watch_touched). Returns the window's token, 0 when it
// could not be watched (counted: no room, a page the write watch holds, ...).
std::uint64_t access_watch_open(const std::uint64_t* views, int n, std::uint64_t len, std::uint64_t key);
void access_watch_close(std::uint64_t token);
// The guest changed the mapping or protection of [va, va+len): windows over it
// stop watching it (counted) and leave its protection alone.
void access_watch_forget(std::uint64_t va, std::uint64_t len);
// The SIGSEGV handler asks first: true when the fault was on a watched page
// (counted, let through: retry the instruction).
bool access_watch_on_fault(std::uint64_t addr, bool is_write, void* ucontext);
// The SIGTRAP handler asks first: true when it was a watched page's single step.
bool access_watch_on_trap(void* ucontext);
// Whether the CPU reached [key's bytes] in an earlier window.
bool access_watch_touched(std::uint64_t key);
// The host's own thread whose accesses are counted apart (the command processor).
void access_watch_host_thread();
// A Map handed out [va, va+bytes) of a buffer's own memory: counted when a
// window over it is still open (the Map did not wait for the copy).
void access_watch_map_own(std::uint64_t va, std::uint64_t bytes);
std::string access_watch_report();
