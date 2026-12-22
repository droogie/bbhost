#include "host/draw_hooks.h"

#include "decomp/gx/draw_tags.h"
#include "engine/gx_state.h"
#include "log.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace draw_hooks {

std::atomic<bool> g_on{false};

struct Note {
    std::string name;
    std::atomic<bool> logged[kRefusedKinds];  // the first refusal of each kind logged
    Note() {
        for (auto& l : logged) l.store(false, std::memory_order_relaxed);
    }
};
const char* note_name(const Note* n) { return n ? n->name.c_str() : nullptr; }

namespace {

// The notes by plugin name: never freed.
std::mutex g_notes_mu;
std::unordered_map<std::string, Note*>* const g_notes = new std::unordered_map<std::string, Note*>;
Note* note_of(const std::string& name) {
    std::lock_guard<std::mutex> lk(g_notes_mu);
    Note*& n = (*g_notes)[name];
    if (!n) {
        n = new Note;
        n->name = name;
    }
    return n;
}

// A plugin's hook. Read only inside a call's section (call()); freed by a
// removal once no section that could see it is open.
struct Entry {
    std::string name;
    Note* note = nullptr;
    BbDrawFn fn = nullptr;
    void* user = nullptr;
    int owner = 0;
    std::atomic<bool> thrown{false};  // it threw: not called until registered again
};
// What the calls read: the hooks of the plugins that are on, in their order.
struct List {
    std::vector<Entry*> hooks;
};

std::mutex g_mu;                                // registration
std::vector<std::unique_ptr<Entry>> g_entries;  // under g_mu, in their order
std::vector<std::string> g_off;                 // plugins that are off, under g_mu
std::atomic<const List*> g_list{nullptr};
bool g_ever = false;  // a hook was registered (the report), under g_mu

// Whether the game's draws are offered: 0 not said yet, 1 offered, 2 not.
std::atomic<int> g_offered{0};
std::string g_not_offered;  // why not (set before g_offered's 2)

// A recording thread's: its sequence (odd while inside a call) and its
// counts, which only it writes (stores, not locked adds); the report sums
// them. Threads past the table are not offered draws.
struct alignas(64) Reader {
    std::atomic<std::uint64_t> seq{0};
    std::atomic<std::uint64_t> offered[kSources][2] = {};
    std::atomic<std::uint64_t> dropped[kSources] = {}, restyled[kSources] = {}, state[kSources] = {}, variant[kSources] = {},
                               swapped[kSources] = {};
    std::atomic<std::uint64_t> refused[kRefusedKinds] = {};
};
constexpr unsigned kReaders = 256;
Reader g_readers[kReaders];
std::atomic<unsigned> g_n_readers{0};
std::atomic<std::uint64_t> g_unread{0};  // draws on threads past the table
thread_local Reader* t_reader = nullptr;
thread_local bool t_past = false;
thread_local const char* t_in = nullptr;

Reader* reader() {
    if (t_reader) return t_reader;
    if (t_past) return nullptr;
    const unsigned i = g_n_readers.fetch_add(1, std::memory_order_acq_rel);
    if (i >= kReaders) {
        t_past = true;
        return nullptr;
    }
    t_reader = &g_readers[i];
    return t_reader;
}
inline void bump(std::atomic<std::uint64_t>& c) { c.store(c.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed); }

bool inside() { return t_reader && (t_reader->seq.load(std::memory_order_relaxed) & 1); }

// The calls that could have read a list before the one just published have
// all returned: every reader's odd sequence (but this thread's own) moved on.
void wait_readers() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const unsigned n = std::min(g_n_readers.load(std::memory_order_acquire), kReaders);
    for (unsigned i = 0; i < n; ++i) {
        Reader& r = g_readers[i];
        if (&r == t_reader) continue;
        const std::uint64_t v = r.seq.load(std::memory_order_acquire);
        if (!(v & 1)) continue;
        for (unsigned spins = 0; r.seq.load(std::memory_order_acquire) == v; ++spins) {
            if (spins < 64) std::this_thread::yield();
            else std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
}

bool plugin_on_locked(const std::string& name) { return std::find(g_off.begin(), g_off.end(), name) == g_off.end(); }

// The list from the entries (under g_mu), published; the old one freed once
// no call can still be reading it. `gone`: entries to free with it.
void publish_locked(std::vector<std::unique_ptr<Entry>> gone = {}) {
    auto* l = new List;
    for (const auto& e : g_entries)
        if (plugin_on_locked(e->name)) l->hooks.push_back(e.get());
    const bool any = !l->hooks.empty();
    const List* old = g_list.exchange(l, std::memory_order_seq_cst);
    g_on.store(any, std::memory_order_relaxed);
    gx_tags::g_on.store(any, std::memory_order_relaxed);
    wait_readers();
    delete old;
    gone.clear();
}

void refuse(const Note* n, Refused why) {
    if (Reader* r = reader()) bump(r->refused[why]);
    if (!n || const_cast<Note*>(n)->logged[why].exchange(true, std::memory_order_relaxed)) return;
    static const char* const kWhy[kRefusedKinds] = {
        "a style a game draw cannot take (BB_DRAW_GBUFFER, or bits no style has): the draw keeps its own",
        "a state id of another kind, or one no description has: the draw keeps its own",
        "a state id for a kind another plugin's hook gave first: the first one's kept",
        "a style or state for a draw whose state has no description ids: the draw keeps its own",
        "a shader variant for a draw another plugin's hook gave one first: the first one's kept",
        "a shader variant past 65535: none",
        "a shader variant for a draw that is not GX's (YEBIS's, Scaleform's, the wrapper's): none, this version",
        "a texture swap past BB_DRAW_SWAPS (or the draw's room for them): the slot keeps its own",
        "a texture swap for a slot another plugin's hook swapped first: the first one's kept",
        "a texture swap for a draw that is not GX's: none, this version",
        "a texture swap for a slot no view is bound in: none",
        "a texture swap to a view that is gone (no longer its id's): the slot keeps its own",
        "a texture swap to another kind of texture than the slot's (cube, array, 3D): the slot keeps its own",
    };
    host_log("plugin: %s: on_draw asked for %s (logged once)", n->name.c_str(), kWhy[why]);
}

// The program names (program_name): GX's shader object id -> interned name.
struct NameSlot {
    std::atomic<std::uint32_t> id{0};
    std::atomic<const char*> name{nullptr};
};
constexpr unsigned kNames = 1u << 13, kNameProbe = 64;
NameSlot g_names[kNames];
std::atomic<std::uint64_t> g_names_full{0};
std::atomic<NameFn> g_namer{nullptr};
std::mutex g_pool_mu;
std::unordered_set<std::string>* const g_pool = new std::unordered_set<std::string>;  // never destroyed

}  // namespace

void set_offered(bool offered, const char* why) {
    if (!offered) g_not_offered = why ? why : "";
    g_offered.store(offered ? 1 : 2, std::memory_order_release);
}

void settle_offered(const char* why) {
    if (g_offered.load(std::memory_order_acquire) == 0) set_offered(false, why);
}

int add(const char* name, int owner, BbDrawFn fn, void* user) {
    if (!name || !name[0]) return 1;
    if (inside()) {
        host_log("plugin: %s: on_draw called from inside an on_draw hook - refused", name);
        return 1;
    }
    const int offered = g_offered.load(std::memory_order_acquire);
    if (fn && offered == 0) {
        host_log("plugin: %s: on_draw before the image phase - refused (from bb_plugin_image on)", name);
        return 1;
    }
    if (fn && offered == 2) {
        host_log("plugin: %s: on_draw refused: %s", name, g_not_offered.c_str());
        return 2;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = std::find_if(g_entries.begin(), g_entries.end(), [&](const std::unique_ptr<Entry>& e) {
        return e->name == name && (fn ? e->fn == fn && e->user == user : e->user == user);
    });
    if (!fn) {
        if (it == g_entries.end()) return 0;
        std::vector<std::unique_ptr<Entry>> gone;
        gone.push_back(std::move(*it));
        g_entries.erase(it);
        host_log("plugin: %s: its draw hook taken away", name);
        publish_locked(std::move(gone));
        return 0;
    }
    if (it != g_entries.end()) {  // the same fn and user again: called again if it had thrown, its refusals logged again
        if ((*it)->thrown.exchange(false)) host_log("plugin: %s: its draw hook (on_draw) registered again after it threw", name);
        for (auto& l : (*it)->note->logged) l.store(false, std::memory_order_relaxed);
        return 0;
    }
    auto e = std::make_unique<Entry>();
    e->name = name;
    e->note = note_of(name);
    e->fn = fn;
    e->user = user;
    e->owner = owner;
    g_entries.push_back(std::move(e));
    g_ever = true;
    host_log("plugin: %s: a draw hook (on_draw): the game's draws handed to it as they are recorded", name);
    publish_locked();
    return 0;
}

void plugin_on(const std::string& name, bool on) {
    std::lock_guard<std::mutex> lk(g_mu);
    const auto it = std::find(g_off.begin(), g_off.end(), name);
    if (on && it != g_off.end()) g_off.erase(it);
    else if (!on && it == g_off.end()) g_off.push_back(name);
    else return;
    publish_locked();
}

void drop_plugin(const std::string& name) {
    std::lock_guard<std::mutex> lk(g_mu);
    std::vector<std::unique_ptr<Entry>> gone;
    for (auto it = g_entries.begin(); it != g_entries.end();) {
        if ((*it)->name == name) {
            gone.push_back(std::move(*it));
            it = g_entries.erase(it);
        } else {
            ++it;
        }
    }
    g_off.erase(std::remove(g_off.begin(), g_off.end(), name), g_off.end());
    if (gone.empty()) return;
    host_log("plugin: %s: its draw hooks go with it", name.c_str());
    publish_locked(std::move(gone));
}

bool call(const BbDraw& d, Edits* out) {
    Reader* r = reader();
    if (!r) {
        g_unread.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const std::uint64_t s = r->seq.load(std::memory_order_relaxed);
    r->seq.store(s + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const List* l = g_list.load(std::memory_order_acquire);
    bool ran = false;
    if (l) {
        for (Entry* e : l->hooks) {
            if (e->thrown.load(std::memory_order_relaxed)) continue;
            BbDrawEdit edit{};
            edit.size = sizeof(edit);
            t_in = e->name.c_str();
            try {
                e->fn(&d, &edit, e->user);
            } catch (...) {
                if (!e->thrown.exchange(true)) host_log("plugin: %s: its on_draw hook threw: taken away, the game goes on", e->name.c_str());
                t_in = nullptr;
                continue;
            }
            t_in = nullptr;
            ran = true;
            if (edit.drop) out->drop = true;
            if (edit.style) {
                if (edit.style & ~kStyles) refuse(e->note, kRefusedStyle);
                out->style |= static_cast<int>(edit.style) & kStyles;
            }
            if (edit.variant) {
                if (edit.variant > 0xffff || e->owner <= 0 || e->owner > 0xffff) {
                    refuse(e->note, kRefusedVariantRange);
                } else if (out->variant) {
                    refuse(e->note, kRefusedVariantTaken);
                } else {
                    out->variant = static_cast<std::uint32_t>(e->owner) << 16 | edit.variant;
                    out->variant_by = e->note;
                }
            }
            const std::uint32_t n_swaps = edit.n_swaps > BB_DRAW_SWAPS ? BB_DRAW_SWAPS : edit.n_swaps;
            if (edit.n_swaps > BB_DRAW_SWAPS) refuse(e->note, kRefusedSwapMany);
            for (std::uint32_t k = 0; k < n_swaps; ++k) {
                const BbDrawSwap& w = edit.swap[k];
                bool taken = false;
                for (int j = 0; j < out->n_swaps; ++j) taken |= out->swaps[j].stage == w.stage && out->swaps[j].slot == w.slot;
                if (taken) {
                    refuse(e->note, kRefusedSwapTaken);
                } else if (out->n_swaps == Edits::kMaxSwaps) {
                    refuse(e->note, kRefusedSwapMany);
                } else {
                    out->swap_by[out->n_swaps] = e->note;
                    out->swaps[out->n_swaps++] = w;
                }
            }
            const std::uint32_t ids[3] = {edit.blend, edit.depth_stencil, edit.raster};
            std::uint32_t* const into[3] = {&out->blend, &out->depth_stencil, &out->raster};
            for (int k = 0; k < 3; ++k) {
                if (!ids[k]) continue;
                if (gx_state_kind(ids[k]) != k + 1) {
                    refuse(e->note, kRefusedStateKind);
                } else if (*into[k]) {
                    refuse(e->note, kRefusedStateTaken);
                } else {
                    *into[k] = ids[k];
                    out->state_by = e->note;
                }
            }
        }
    }
    r->seq.store(s + 2, std::memory_order_release);
    return ran;
}

void count_offered(Source s, bool tagged) {
    if (Reader* r = reader()) bump(r->offered[s][tagged ? 1 : 0]);
}
void count_dropped(Source s) {
    if (Reader* r = reader()) bump(r->dropped[s]);
}
void count_restyled(Source s) {
    if (Reader* r = reader()) bump(r->restyled[s]);
}
void count_state(Source s) {
    if (Reader* r = reader()) bump(r->state[s]);
}
// The edited draws' way through the pool and the command processor, by kEdited* bit: tokens the command processor
// reached, of them stored while the pool rested and spliced; draws the pool read, committed, and why not.
struct PoolCensus {
    std::atomic<std::uint64_t> tokens{0}, unfed{0}, spliced{0}, read{0}, committed{0}, why[kPoolWhys] = {};
};
constexpr int kEditBits = 4;
PoolCensus g_census[kEditBits];
void pool_answer(std::uint8_t edited, int why) {
    for (int b = 0; b < kEditBits; ++b) {
        if (!(edited >> b & 1)) continue;
        PoolCensus& c = g_census[b];
        c.read.fetch_add(1, std::memory_order_relaxed);
        if (why < 0)
            c.committed.fetch_add(1, std::memory_order_relaxed);
        else
            c.why[std::min(why, kPoolWhys - 1)].fetch_add(1, std::memory_order_relaxed);
    }
}
void cp_token(std::uint8_t edited, bool unfed, bool spliced) {
    for (int b = 0; b < kEditBits; ++b) {
        if (!(edited >> b & 1)) continue;
        PoolCensus& c = g_census[b];
        c.tokens.fetch_add(1, std::memory_order_relaxed);
        if (unfed) c.unfed.fetch_add(1, std::memory_order_relaxed);
        if (spliced) c.spliced.fetch_add(1, std::memory_order_relaxed);
    }
}
void count_variant(Source s) {
    if (Reader* r = reader()) bump(r->variant[s]);
}
void count_swapped(Source s) {
    if (Reader* r = reader()) bump(r->swapped[s]);
}
void count_refused(const Note* plugin, Refused why) { refuse(plugin, why); }

const char* in_call() { return t_in; }

void set_namer(NameFn fn) { g_namer.store(fn, std::memory_order_release); }

const char* program_name(std::uint32_t id, std::uint64_t code, const char* stage) {
    if (!id || !code || !stage) return nullptr;
    unsigned i = static_cast<unsigned>((static_cast<std::uint64_t>(id) * 0x9e3779b97f4a7c15ull) >> 51) & (kNames - 1);
    NameSlot* slot = nullptr;
    for (unsigned n = 0; n < kNameProbe; ++n, i = (i + 1) & (kNames - 1)) {
        std::uint32_t held = g_names[i].id.load(std::memory_order_acquire);
        if (held == id) return g_names[i].name.load(std::memory_order_acquire);  // null while another thread names it
        if (!held) {
            if (g_names[i].id.compare_exchange_strong(held, id, std::memory_order_acq_rel)) {
                slot = &g_names[i];
                break;
            }
            if (held == id) return g_names[i].name.load(std::memory_order_acquire);
        }
    }
    if (!slot) {
        g_names_full.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    const NameFn namer = g_namer.load(std::memory_order_acquire);
    const std::string stable = namer ? namer(code) : std::string();
    const char* name = nullptr;
    if (!stable.empty()) {
        std::lock_guard<std::mutex> lk(g_pool_mu);
        name = g_pool->insert(stable + "." + stage).first->c_str();
    }
    slot->name.store(name, std::memory_order_release);
    return name;
}

std::string report(WhyNameFn pool_why) {
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (!g_ever) return {};
    }
    std::uint64_t offered[kSources][2] = {}, dropped[kSources] = {}, restyled[kSources] = {}, state[kSources] = {}, variant[kSources] = {},
                  swapped[kSources] = {};
    std::uint64_t refused[kRefusedKinds] = {};
    const unsigned n = std::min(g_n_readers.load(std::memory_order_acquire), kReaders);
    for (unsigned i = 0; i < n; ++i) {
        const Reader& r = g_readers[i];
        for (int s = 0; s < kSources; ++s) {
            offered[s][0] += r.offered[s][0].load(std::memory_order_relaxed);
            offered[s][1] += r.offered[s][1].load(std::memory_order_relaxed);
            dropped[s] += r.dropped[s].load(std::memory_order_relaxed);
            restyled[s] += r.restyled[s].load(std::memory_order_relaxed);
            state[s] += r.state[s].load(std::memory_order_relaxed);
            variant[s] += r.variant[s].load(std::memory_order_relaxed);
            swapped[s] += r.swapped[s].load(std::memory_order_relaxed);
        }
        for (int k = 0; k < kRefusedKinds; ++k) refused[k] += r.refused[k].load(std::memory_order_relaxed);
    }
    static const char* const kSource[kSources] = {"GX", "YEBIS", "Scaleform", "the wrapper"};
    char buf[1024];
    int len = std::snprintf(buf, sizeof buf, "plugin draws: offered to the draw hooks - GX %llu (%llu of them tagged from a render queue item, "
                            "%llu not)",
                            static_cast<unsigned long long>(offered[kGx][0] + offered[kGx][1]),
                            static_cast<unsigned long long>(offered[kGx][1]), static_cast<unsigned long long>(offered[kGx][0]));
    for (int s = kYebis; s < kSources; ++s)
        len += std::snprintf(buf + len, sizeof buf - static_cast<std::size_t>(len), ", %s %llu", kSource[s],
                             static_cast<unsigned long long>(offered[s][0] + offered[s][1]));
    std::uint64_t d = 0, st = 0, sa = 0, va = 0, sw = 0;
    for (int s = 0; s < kSources; ++s) {
        d += dropped[s];
        st += restyled[s];
        sa += state[s];
        va += variant[s];
        sw += swapped[s];
    }
    len += std::snprintf(buf + len, sizeof buf - static_cast<std::size_t>(len),
                         "; dropped %llu, restyled %llu, other state %llu, a shader variant %llu, texture slots swapped %llu; refused: style %llu, "
                         "state's kind %llu, state taken %llu, no ids %llu, variant taken %llu, variant past 65535 %llu, variant not GX's "
                         "%llu, swaps too many %llu, taken %llu, not GX's %llu, empty slot %llu, gone %llu, another kind %llu; on threads past "
                         "the table %llu",
                         static_cast<unsigned long long>(d), static_cast<unsigned long long>(st), static_cast<unsigned long long>(sa),
                         static_cast<unsigned long long>(va), static_cast<unsigned long long>(sw), static_cast<unsigned long long>(refused[kRefusedStyle]),
                         static_cast<unsigned long long>(refused[kRefusedStateKind]), static_cast<unsigned long long>(refused[kRefusedStateTaken]),
                         static_cast<unsigned long long>(refused[kRefusedNoIds]), static_cast<unsigned long long>(refused[kRefusedVariantTaken]),
                         static_cast<unsigned long long>(refused[kRefusedVariantRange]),
                         static_cast<unsigned long long>(refused[kRefusedVariantDraw]),
                         static_cast<unsigned long long>(refused[kRefusedSwapMany]), static_cast<unsigned long long>(refused[kRefusedSwapTaken]),
                         static_cast<unsigned long long>(refused[kRefusedSwapDraw]), static_cast<unsigned long long>(refused[kRefusedSwapEmpty]),
                         static_cast<unsigned long long>(refused[kRefusedSwapGone]), static_cast<unsigned long long>(refused[kRefusedSwapType]),
                         static_cast<unsigned long long>(g_unread.load(std::memory_order_relaxed)));
    std::string out = buf;
    // The census by edit: a line each for the kinds met (a draw with two kinds is in both).
    static const char* const kEditName[kEditBits] = {"restyled", "other state", "a shader variant", "textures swapped"};
    for (int b = 0; b < kEditBits; ++b) {
        const PoolCensus& c = g_census[b];
        const std::uint64_t tokens = c.tokens.load(std::memory_order_relaxed), read = c.read.load(std::memory_order_relaxed);
        if (!tokens && !read) continue;
        const std::uint64_t committed = c.committed.load(std::memory_order_relaxed);
        len = std::snprintf(buf, sizeof buf,
                            "plugin draws: %s, through the draw pool: tokens at the command processor %llu (stored while the pool rested "
                            "%llu, spliced %llu); read by the pool %llu, committed %llu (%.1f%%); not, by why:",
                            kEditName[b], static_cast<unsigned long long>(tokens),
                            static_cast<unsigned long long>(c.unfed.load(std::memory_order_relaxed)),
                            static_cast<unsigned long long>(c.spliced.load(std::memory_order_relaxed)), static_cast<unsigned long long>(read),
                            static_cast<unsigned long long>(committed), read ? 100.0 * static_cast<double>(committed) / static_cast<double>(read) : 0.0);
        for (int w = 0; w < kPoolWhys && len > 0 && len < static_cast<int>(sizeof buf) - 48; ++w) {
            const std::uint64_t v = c.why[w].load(std::memory_order_relaxed);
            if (!v) continue;
            const char* name = pool_why ? pool_why(w) : nullptr;
            len += name ? std::snprintf(buf + len, sizeof buf - static_cast<std::size_t>(len), " %s %llu;", name, static_cast<unsigned long long>(v))
                        : std::snprintf(buf + len, sizeof buf - static_cast<std::size_t>(len), " %d %llu;", w, static_cast<unsigned long long>(v));
        }
        out += "\n";
        out += buf;
    }
    std::snprintf(buf, sizeof buf,
                  "plugin draws: the render queue's GX contexts met %u (a table of %u; chunks without a slot %llu); GX's shader objects "
                  "met %llu, named %llu, past the table %llu",
                  gx_tags::g_contexts.load(std::memory_order_relaxed), gx_tags::kSlots,
                  static_cast<unsigned long long>(gx_tags::g_full.load(std::memory_order_relaxed)),
                  [] {
                      unsigned long long k = 0;
                      for (const NameSlot& s : g_names) k += s.id.load(std::memory_order_relaxed) != 0;
                      return k;
                  }(),
                  [] {
                      unsigned long long k = 0;
                      for (const NameSlot& s : g_names) k += s.name.load(std::memory_order_relaxed) != nullptr;
                      return k;
                  }(),
                  static_cast<unsigned long long>(g_names_full.load(std::memory_order_relaxed)));
    out += "\n";
    out += buf;
    return out;
}

}  // namespace draw_hooks
