/* draw_probe: an example and a test of plugin API 31's on_draw (docs/plugins.md,
 * "Draws"). It sees each of the game's draws as it is recorded and, as its
 * settings say:
 *   - lists one frame's draws by the render queue's pass they come from (a
 *     category and sub-category of the scene's sort key), with their shaders'
 *     names, their textures' names, their targets and their state;
 *   - hides the draws of some passes (drops them);
 *   - draws the draws of some passes as lines (BB_DRAW_LINES);
 *   - gives the draws of some passes a rasterizer state of its own (their
 *     own with no face culled, or filled as a wireframe, made once a state
 *     with draw_state_make) - a wireframe that writes the depth, which a
 *     G-buffer pass needs: the lighting reads the depth, so BB_DRAW_LINES's
 *     lines (the depth not written) vanish there;
 *   - gives one pixel shader an edited source - its own, its first output
 *     tinted red - for the draws of some passes alone (a shader variant: the
 *     source named "<shader>#1", the draws given variant 1);
 *   - binds another of the game's textures in place of a named one, wherever
 *     a draw binds that one (a texture swap).
 * An example and a test of the host, not a mod: built beside the tests (CMake
 * target draw_probe, draw_probe.so / .dll), never into plugins/ and never
 * packaged, and opt-in should it be put there.
 *
 *   [plugins] draw_probe = true
 *   [draw_probe]
 *   list_frame = 120     # the frame after the 120th with scene draws (ones from a render queue item): its
 *                        # draws listed; 0: none
 *   list_min = 200       # a frame counts toward list_frame with this many scene draws or more (1: any)
 *   hide = "3e/05"       # passes whose draws are dropped: category/sub-category in hex, comma-separated
 *   lines = "3e/0c"      # passes drawn as lines
 *   no_cull = "3e/06"    # passes drawn with no face culled (a state of the plugin's own)
 *   wire = "3e/04"       # passes drawn as a wireframe that writes the depth (a state of the plugin's own)
 *   churn_ms = 0         # a thread of its own takes the hook away and back every this many ms, and checks
 *                        # that no call runs once a removal returned (a test of the host's removal)
 *   edit = "3e/0c"       # passes whose draws take the edited pixel shader below (variant 1)
 *   edit_shader = "GXFlver_Gbuf.ppo@1a2b3c4d.ps"   # the pixel shader, as the list names it
 *   swap_from = "m24_00_wall"   # a texture's name (its "pack/entry" contains it) ...
 *   swap_to = "m24_00_floor"    # ... and the one bound in its place, once a draw has bound it ("auto": the
 *                               # first texture from a pack a draw binds)
 *   swap_all = "3e/05"          # passes whose draws have their first four textures swapped for swap_to's
 *
 * The hook runs on the game's recording threads, several at once: what it
 * keeps between draws is atomics and a list filled through one atomic
 * index; the names and the log are made on the main thread (on_frame). */
#include "bbhost_plugin.h"

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#include <time.h>
#endif

static const BbHostApi* g_api;

BB_PLUGIN_EXPORT const BbPluginInfo bb_plugin_info = {
    BB_PLUGIN_API_VERSION, BB_PLUGIN_OPT_IN, "draw_probe", "Draw probe (test)", "1.0.0", "bbhost",
    "A test of the host's per-draw hook (plugin API 31): one frame's draws listed by pass, some passes hidden or drawn as lines."};

/* A set of passes, (category << 6) | sub, one bit each. */
typedef struct Passes {
    uint64_t bits[64];
} Passes;
static Passes g_hide, g_lines, g_edit, g_no_cull, g_wire;
static atomic_ulong g_stated;
static char g_edit_shader[256];
static char* g_edit_text;      /* the edited source, once made ("" when it could not be) */
static atomic_int g_edit_on;   /* 1 once the override is given */
static atomic_ulong g_edited, g_swapped;
static char g_swap_from[128], g_swap_to[128];
static Passes g_swap_all;
static int g_swap_auto, g_swapping;
static atomic_int g_auto_taken;
/* Draws by pass so far (4096: not from a render queue item), logged every 600 frames. */
static atomic_ulong g_pass_draws[4097];

static int in_passes(const Passes* p, const BbDraw* d) {
    if (!d->tagged) return 0;
    const unsigned pass = ((unsigned)d->category << 6) | d->sub;
    return (int)((p->bits[pass >> 6] >> (pass & 63)) & 1);
}

/* "3e/05,3e0c": each a category and a sub-category in hex. */
static void parse_passes(const char* text, Passes* out, const char* what) {
    const char* p = text;
    while (p && *p) {
        unsigned cat = 0, sub = 0;
        char* end = NULL;
        cat = (unsigned)strtoul(p, &end, 16);
        if (end && *end == '/') {
            sub = (unsigned)strtoul(end + 1, &end, 16);
        } else if (end && end - p == 4) {
            sub = cat & 0xff;
            cat >>= 8;
        }
        if (end == p || cat > 0x3f || sub > 0x3f) {
            g_api->log("draw_probe: %s: \"%s\" is not a pass (category/sub-category in hex)", what, text);
            return;
        }
        out->bits[cat] |= 1ull << sub;
        g_api->log("draw_probe: %s pass %02x/%02x", what, cat, sub);
        p = end && *end == ',' ? end + 1 : NULL;
    }
}

/* The list: one frame's draws, as the hook saw them. */
typedef struct Rec {
    uint8_t tagged, category, sub, from, kind;
    uint32_t item, count, instances;
    uint32_t blend, depth_stencil, raster;
    const char* shader[5];
    uint32_t n_views;
    uint64_t view[4];
    uint32_t view_id[4];
    uint8_t view_stage[4], view_slot[4];
    uint32_t n_targets, target_id[2], target_w, target_h, depth_id;
} Rec;
enum { kRecs = 1 << 16 };
static Rec* g_recs;
static atomic_uint g_n;
static atomic_uint g_scene_frame;   /* the last frame a scene draw came in on */
static atomic_uint g_scene_frames;  /* frames with list_min scene draws or more so far */
static atomic_uint g_scene_draws;   /* the scene draws of g_scene_frame so far */
static unsigned g_list_min = 1;
static atomic_uint g_want;          /* the frame listed + 1 (0: not chosen yet) */
static atomic_uint g_listed;        /* 1 once the list's frame is over, 2 once logged */
static unsigned g_list_frame;
static atomic_ulong g_seen, g_dropped, g_lined;

/* The texture swap's views by id: what each one's name made it (0 not seen, 1 being named, 2 neither, 3 the
 * one to replace, 4 the one to bind), named once (draw_texture_name may take a lock). */
enum { kViews = 1 << 16 };
static atomic_uint g_view_id[kViews];
static atomic_uchar g_view_kind[kViews];
static atomic_ullong g_to_view;  /* the view to bind, as a BbDrawView carried it */
static atomic_uint g_to_id;

static int view_kind(const BbDrawView* v) {
    unsigned i = (v->id * 2654435761u) >> 16, n;
    for (n = 0; n < 64; ++n, i = (i + 1) & (kViews - 1)) {
        unsigned held = atomic_load_explicit(&g_view_id[i], memory_order_acquire);
        if (held == v->id) return atomic_load_explicit(&g_view_kind[i], memory_order_acquire);
        if (!held) {
            if (!atomic_compare_exchange_strong(&g_view_id[i], &held, v->id)) {
                if (held == v->id) return atomic_load_explicit(&g_view_kind[i], memory_order_acquire);
                continue;
            }
            atomic_store(&g_view_kind[i], 1);
            char name[256];
            int kind = 2;
            if (g_api->draw_texture_name(v->view, v->id, name, sizeof name) == 0) {
                if (g_swap_auto ? !atomic_exchange(&g_auto_taken, 1) : g_swap_to[0] && strstr(name, g_swap_to) != NULL) kind = 4;
                else if (g_swap_from[0] && strstr(name, g_swap_from)) kind = 3;
                if (kind != 2) g_api->log("draw_probe: swap: %s is the %s (view %08x)", name, kind == 4 ? "one to bind" : "one to replace", v->id);
            }
            atomic_store_explicit(&g_view_kind[i], (unsigned char)kind, memory_order_release);
            return kind;
        }
    }
    return 2;
}

/* no_cull: a draw's rasterizer description with no face culled, made once a description (draw_state_make may
 * take a lock): by the game's id, the plugin's (0 while being made: that draw keeps its own). */
enum { kStates = 256 };
static atomic_uint g_state_from[kStates], g_state_to[kStates];

/* The plugin's rasterizer description for the game's `raster`: with no face culled (wire 0), or a wireframe with no
 * face culled (wire 1). The key: the id's index (its low bits; the kind is bits 30-31, every one a rasterizer's here)
 * with bit 29 for the wireframe and bit 28 for the other, so it is never 0. */
static uint32_t restate(uint32_t raster, int wire) {
    const uint32_t key = (raster & 0x0fffffffu) | (wire ? 0x20000000u : 0x10000000u);
    unsigned i = (key * 2654435761u) >> 24, n;
    for (n = 0; n < 32; ++n, i = (i + 1) & (kStates - 1)) {
        unsigned held = atomic_load_explicit(&g_state_from[i], memory_order_acquire);
        if (held == key) return atomic_load_explicit(&g_state_to[i], memory_order_acquire);
        if (!held) {
            if (!atomic_compare_exchange_strong(&g_state_from[i], &held, key)) {
                if (held == key) return atomic_load_explicit(&g_state_to[i], memory_order_acquire);
                continue;
            }
            BbRasterState rs;
            uint32_t made = 0;
            if (g_api->draw_state(raster, &rs, sizeof rs) == BB_STATE_RASTER) {
                rs.cull = 0;
                if (wire) rs.fill = 1;
                made = g_api->draw_state_make(BB_STATE_RASTER, &rs, sizeof rs);
            }
            atomic_store_explicit(&g_state_to[i], made, memory_order_release);
            return made;
        }
    }
    return 0;
}

/* churn_ms: calls inside the hook now, and calls that began after a removal returned. */
static unsigned g_churn_ms;
static atomic_int g_inside;
static atomic_int g_removed;
static atomic_ulong g_after_removal, g_churns;

static void on_draw(const BbDraw* d, BbDrawEdit* e, void* user) {
    (void)user;
    atomic_fetch_add_explicit(&g_inside, 1, memory_order_acq_rel);
    if (atomic_load_explicit(&g_removed, memory_order_acquire)) atomic_fetch_add_explicit(&g_after_removal, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_seen, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pass_draws[d->tagged ? ((unsigned)d->category << 6) | d->sub : 4096], 1, memory_order_relaxed);
    if (g_list_frame) {
        unsigned want = atomic_load_explicit(&g_want, memory_order_acquire);
        if (!want && d->tagged) {
            /* A new frame with scene draws: counted once (the thread that moves the mark counts it); the
             * frame after the list_frame-th is the one listed, whole. */
            unsigned last = atomic_load_explicit(&g_scene_frame, memory_order_relaxed);
            if (d->frame != last && atomic_compare_exchange_strong(&g_scene_frame, &last, d->frame)) {
                /* The frame before had this many: counted when they were list_min or more (a draw of it still
                 * coming in after this one counts toward this frame - close enough for a count). */
                const unsigned had = atomic_exchange(&g_scene_draws, 0);
                if (had >= g_list_min && atomic_fetch_add(&g_scene_frames, 1) + 1 == g_list_frame) {
                    unsigned zero = 0;
                    atomic_compare_exchange_strong(&g_want, &zero, d->frame + 2);
                }
            }
            atomic_fetch_add_explicit(&g_scene_draws, 1, memory_order_relaxed);
            want = atomic_load_explicit(&g_want, memory_order_acquire);
        }
        if (want && d->frame == want - 1) {
            const unsigned i = atomic_fetch_add_explicit(&g_n, 1, memory_order_relaxed);
            if (i < kRecs) {
                Rec* r = &g_recs[i];
                unsigned k;
                r->tagged = (uint8_t)d->tagged;
                r->category = d->category;
                r->sub = d->sub;
                r->from = (uint8_t)d->from;
                r->kind = d->kind;
                r->item = d->item;
                r->count = d->count;
                r->instances = d->instances;
                r->blend = d->blend;
                r->depth_stencil = d->depth_stencil;
                r->raster = d->raster;
                memcpy(r->shader, d->shader, sizeof(r->shader));
                r->n_views = d->n_views;
                for (k = 0; k < 4 && k < d->n_views; ++k) {
                    r->view[k] = d->view[k].view;
                    r->view_id[k] = d->view[k].id;
                    r->view_stage[k] = d->view[k].stage;
                    r->view_slot[k] = d->view[k].slot;
                }
                r->n_targets = d->n_targets;
                r->target_id[0] = d->n_targets > 0 ? d->target[0].id : 0;
                r->target_id[1] = d->n_targets > 1 ? d->target[1].id : 0;
                r->target_w = d->n_targets ? d->target[0].width : 0;
                r->target_h = d->n_targets ? d->target[0].height : 0;
                r->depth_id = d->depth.id;
            }
        } else if (want && d->frame > want - 1) {
            unsigned zero = 0;
            atomic_compare_exchange_strong(&g_listed, &zero, 1);
        }
    }
    if (in_passes(&g_hide, d)) {
        e->drop = 1;
        atomic_fetch_add_explicit(&g_dropped, 1, memory_order_relaxed);
    } else if (in_passes(&g_lines, d)) {
        e->style = BB_DRAW_LINES;
        atomic_fetch_add_explicit(&g_lined, 1, memory_order_relaxed);
    } else if ((in_passes(&g_no_cull, d) || in_passes(&g_wire, d)) && d->raster) {
        if ((e->raster = restate(d->raster, in_passes(&g_wire, d))) != 0) atomic_fetch_add_explicit(&g_stated, 1, memory_order_relaxed);
    }
    if (atomic_load_explicit(&g_edit_on, memory_order_relaxed) && in_passes(&g_edit, d) && d->shader[BB_STAGE_PS] &&
        strcmp(d->shader[BB_STAGE_PS], g_edit_shader) == 0) {
        e->variant = 1;
        atomic_fetch_add_explicit(&g_edited, 1, memory_order_relaxed);
    }
    if (g_swapping && d->from == BB_DRAW_FROM_GX) {
        const int all = in_passes(&g_swap_all, d);
        unsigned k;
        for (k = 0; k < d->n_views; ++k) {
            const int kind = view_kind(&d->view[k]);
            if (kind == 4) {
                atomic_store(&g_to_id, d->view[k].id);
                atomic_store(&g_to_view, d->view[k].view);
            } else if ((kind == 3 || all) && atomic_load(&g_to_id) && d->view[k].id != atomic_load(&g_to_id) && e->n_swaps < BB_DRAW_SWAPS) {
                BbDrawSwap* w = &e->swap[e->n_swaps++];
                w->stage = d->view[k].stage;
                w->slot = d->view[k].slot;
                w->id = atomic_load(&g_to_id);
                w->view = atomic_load(&g_to_view);
                atomic_fetch_add_explicit(&g_swapped, 1, memory_order_relaxed);
            }
        }
    }
    atomic_fetch_sub_explicit(&g_inside, 1, memory_order_acq_rel);
}

static void sleep_ms(unsigned ms) {
#if defined(_WIN32)
    Sleep(ms);
#else
    struct timespec t = {(time_t)(ms / 1000), (long)(ms % 1000) * 1000000L};
    nanosleep(&t, NULL);
#endif
}

/* The churn: the hook taken away and back, from a thread that is not the
 * game's, while the game draws. Once on_draw(name, NULL, ...) returns, no call
 * of the hook may still be running, and none may begin. */
#if defined(_WIN32)
static DWORD WINAPI churn(LPVOID arg)
#else
static void* churn(void* arg)
#endif
{
    (void)arg;
    for (;;) {
        sleep_ms(g_churn_ms);
        g_api->on_draw("draw_probe", NULL, NULL);
        if (atomic_load(&g_inside) != 0) {
            g_api->log("draw_probe: FAIL: the hook still running after its removal returned (%d inside)", atomic_load(&g_inside));
        }
        atomic_store(&g_removed, 1);
        sleep_ms(g_churn_ms / 2 + 1);
        atomic_store(&g_removed, 0);
        if (g_api->on_draw("draw_probe", on_draw, NULL) != 0) {
            g_api->log("draw_probe: FAIL: the hook not taken back");
            break;
        }
        atomic_fetch_add(&g_churns, 1);
    }
#if defined(_WIN32)
    return 0;
#else
    return NULL;
#endif
}

static const char* const kFrom[] = {"GX", "YEBIS", "Scaleform", "wrapper"};
static const char* const kStage[] = {"vs", "hs", "ds", "gs", "ps"};

static void state_text(const Rec* r, char* out, size_t n) {
    BbBlendState b;
    BbDepthStencilState ds;
    BbRasterState rs;
    int len = 0;
    out[0] = 0;
    if (g_api->draw_state(r->blend, &b, sizeof b) == BB_STATE_BLEND)
        len += snprintf(out + len, n - (size_t)len, "blend %s mask %x", b.target[0].enable ? "on" : "off", b.target[0].mask);
    if (g_api->draw_state(r->depth_stencil, &ds, sizeof ds) == BB_STATE_DEPTH_STENCIL && (size_t)len < n)
        len += snprintf(out + len, n - (size_t)len, ", depth %s%s func %u%s", ds.depth_enable ? "test" : "off", ds.depth_write ? "+write" : "",
                        ds.depth_func, ds.stencil_enable ? ", stencil" : "");
    if (g_api->draw_state(r->raster, &rs, sizeof rs) == BB_STATE_RASTER && (size_t)len < n)
        snprintf(out + len, n - (size_t)len, ", cull %u fill %u", rs.cull, rs.fill);
}

/* The list's frame, logged by pass: its draws' count, then each draw. */
static void log_list(void) {
    const unsigned n = atomic_load(&g_n) < kRecs ? atomic_load(&g_n) : kRecs;
    unsigned pass, i, k;
    g_api->log("draw_probe: frame %u's draws (after the %u frames with scene draws before it): %u (%u past the list)", atomic_load(&g_want) - 1,
               g_list_frame, n, atomic_load(&g_n) > kRecs ? atomic_load(&g_n) - kRecs : 0);
    if (g_list_min > 1) g_api->log("draw_probe: (frames counted with %u scene draws or more)", g_list_min);
    for (pass = 0; pass <= 4096; ++pass) {  /* 4096: the untagged */
        unsigned count = 0;
        for (i = 0; i < n; ++i) {
            const Rec* r = &g_recs[i];
            if (pass == 4096 ? !r->tagged : r->tagged && (((unsigned)r->category << 6) | r->sub) == pass) ++count;
        }
        if (!count) continue;
        if (pass < 4096) g_api->log("draw_probe: pass %02x/%02x: %u draws", pass >> 6, pass & 63, count);
        else g_api->log("draw_probe: not from a render queue item: %u draws", count);
        for (i = 0; i < n; ++i) {
            const Rec* r = &g_recs[i];
            char views[640], st[160];
            int len = 0;
            if (!(pass == 4096 ? !r->tagged : r->tagged && (((unsigned)r->category << 6) | r->sub) == pass)) continue;
            views[0] = 0;
            for (k = 0; k < 4 && k < r->n_views; ++k) {
                char name[200];
                const int got = g_api->draw_texture_name(r->view[k], r->view_id[k], name, sizeof name);
                len += snprintf(views + len, sizeof views - (size_t)len, "%s%s t%u %s", k ? "," : "", kStage[r->view_stage[k] % 5],
                                r->view_slot[k], got == 0 ? name : got == 1 ? "(not from a pack)" : "(gone)");
                if ((size_t)len >= sizeof views) break;
            }
            state_text(r, st, sizeof st);
            g_api->log("draw_probe:   %s item %u kind %u count %u x%u; vs %s ps %s; textures %u:%s; targets %u (%08x %ux%u), depth %08x; %s",
                       kFrom[r->from & 3], r->item, r->kind, r->count, r->instances, r->shader[BB_STAGE_VS] ? r->shader[BB_STAGE_VS] : "-",
                       r->shader[BB_STAGE_PS] ? r->shader[BB_STAGE_PS] : "-", r->n_views, views, r->n_targets, r->target_id[0], r->target_w,
                       r->target_h, r->depth_id, st);
        }
    }
}

/* The edited source: the shader's own with its first output tinted red after main's call of lifted_main. */
static char* tinted(const char* src) {
    static const char kCall[] = "    lifted_main();\n";
    static const char kTint[] = "    mrt0.rgb = mrt0.rgb * float3(1.0f, 0.3f, 0.3f);\n";
    const char* at = NULL;
    const char* p;
    size_t n, head;
    char* out;
    if (!strstr(src, "static float4 mrt0;")) return NULL;
    for (p = strstr(src, kCall); p; p = strstr(p + 1, kCall)) at = p;
    if (!at) return NULL;
    n = strlen(src);
    head = (size_t)(at - src) + sizeof(kCall) - 1;
    out = (char*)malloc(n + sizeof(kTint));
    if (!out) return NULL;
    memcpy(out, src, head);
    memcpy(out + head, kTint, sizeof(kTint) - 1);
    memcpy(out + head + sizeof(kTint) - 1, src + head, n - head + 1);
    return out;
}

static unsigned g_frames;
static void on_frame(void* user) {
    (void)user;
    ++g_frames;
    if (g_edit_shader[0] && !g_edit_text) {
        const char* src = NULL;
        size_t n = 0;
        const int r = g_api->shader_source(g_edit_shader, &src, &n);
        if (r == 2) {
            g_api->log("draw_probe: shader overrides do not apply here: no edit");
            g_edit_text = (char*)calloc(1, 1);
        } else if (r == 0) {
            char name[300];
            g_edit_text = tinted(src);
            if (!g_edit_text) {
                g_api->log("draw_probe: %s has no float4 output mrt0 after a call of lifted_main: no edit", g_edit_shader);
                g_edit_text = (char*)calloc(1, 1);
            } else {
                snprintf(name, sizeof name, "%s#1", g_edit_shader);
                const int set = g_api->shader_override("draw_probe", name, g_edit_text);
                g_api->log("draw_probe: %s given (%d): %s's draws in the edit passes take it (frame %u)", name, set, g_edit_shader, g_frames);
                atomic_store(&g_edit_on, set == 0);
            }
        }
    }
    if (g_edit_text && g_edit_text[0] && g_frames % 300 == 0) {
        char why[256], name[300];
        snprintf(name, sizeof name, "%s#1", g_edit_shader);
        static const char* const names[] = {"none", "waiting", "taken", "refused", "shadowed", "off"};
        const int st = g_api->shader_state("draw_probe", name, why, sizeof why);
        g_api->log("draw_probe: %s %s%s%s; %lu draws given it so far", name, st >= 0 && st <= 5 ? names[st] : "?", why[0] ? ": " : "", why,
                   (unsigned long)atomic_load(&g_edited));
    }
    if (atomic_load(&g_listed) == 1) {
        atomic_store(&g_listed, 2);
        log_list();
    }
    if (g_frames % 600 == 0) {
        g_api->log("draw_probe: %lu draws seen, %lu dropped, %lu drawn as lines, %lu with a rasterizer state of its own, %lu given the edited shader, "
                   "%lu textures swapped (frame %u)",
                   (unsigned long)atomic_load(&g_seen), (unsigned long)atomic_load(&g_dropped), (unsigned long)atomic_load(&g_lined),
                   (unsigned long)atomic_load(&g_stated), (unsigned long)atomic_load(&g_edited), (unsigned long)atomic_load(&g_swapped), g_frames);
        if (g_churn_ms)
            g_api->log("draw_probe: churn: the hook taken away and back %lu times; calls begun after a removal returned: %lu",
                       (unsigned long)atomic_load(&g_churns), (unsigned long)atomic_load(&g_after_removal));
        {
            /* The passes with the most draws so far, the ten first. */
            unsigned top[10] = {0}, k, j, n = 0;
            char line[400];
            int len = 0;
            for (k = 0; k <= 4096; ++k) {
                const unsigned long c = atomic_load_explicit(&g_pass_draws[k], memory_order_relaxed);
                if (!c) continue;
                if (n < 10) ++n;
                else if (atomic_load(&g_pass_draws[top[9]]) >= c) continue;
                for (j = n - 1; j > 0 && atomic_load(&g_pass_draws[top[j - 1]]) < c; --j) top[j] = top[j - 1];
                top[j] = k;
            }
            line[0] = 0;
            for (k = 0; k < n && (size_t)len < sizeof line; ++k) {
                if (top[k] == 4096) len += snprintf(line + len, sizeof line - (size_t)len, "%s untagged %lu", k ? "," : "",
                                                    (unsigned long)atomic_load(&g_pass_draws[4096]));
                else len += snprintf(line + len, sizeof line - (size_t)len, "%s %02x/%02x %lu", k ? "," : "", top[k] >> 6, top[k] & 63,
                                     (unsigned long)atomic_load(&g_pass_draws[top[k]]));
            }
            g_api->log("draw_probe: draws by pass so far:%s", line);
        }
    }
}

BB_PLUGIN_EXPORT int bb_plugin_image(const BbHostApi* api) {
    const char* v;
    int r;
    if (api->version < 31 || api->size < offsetof(BbHostApi, draw_state_make) + sizeof(api->draw_state_make)) {
        api->log("draw_probe: needs plugin API 31 (this host has %u)", api->version);
        return 1;
    }
    g_api = api;
    if ((v = api->config("draw_probe.list_frame")) && v[0]) g_list_frame = (unsigned)atoi(v);
    if ((v = api->config("draw_probe.list_min")) && v[0]) g_list_min = (unsigned)atoi(v);
    if ((v = api->config("draw_probe.hide")) && v[0]) parse_passes(v, &g_hide, "hide");
    if ((v = api->config("draw_probe.lines")) && v[0]) parse_passes(v, &g_lines, "lines");
    if ((v = api->config("draw_probe.no_cull")) && v[0]) parse_passes(v, &g_no_cull, "no_cull");
    if ((v = api->config("draw_probe.wire")) && v[0]) parse_passes(v, &g_wire, "wire");
    if ((v = api->config("draw_probe.churn_ms")) && v[0]) g_churn_ms = (unsigned)atoi(v);
    if ((v = api->config("draw_probe.edit")) && v[0]) parse_passes(v, &g_edit, "edit");
    if ((v = api->config("draw_probe.edit_shader")) && v[0]) snprintf(g_edit_shader, sizeof g_edit_shader, "%s", v);
    if ((v = api->config("draw_probe.swap_from")) && v[0]) snprintf(g_swap_from, sizeof g_swap_from, "%s", v);
    if ((v = api->config("draw_probe.swap_to")) && v[0]) snprintf(g_swap_to, sizeof g_swap_to, "%s", v);
    if ((v = api->config("draw_probe.swap_all")) && v[0]) parse_passes(v, &g_swap_all, "swap_all");
    g_swap_auto = strcmp(g_swap_to, "auto") == 0;
    if (g_swap_from[0] && !g_swap_to[0]) g_swap_from[0] = 0;
    {
        unsigned k;
        int any_all = 0;
        for (k = 0; k < 64; ++k) any_all |= g_swap_all.bits[k] != 0;
        g_swapping = g_swap_to[0] && (g_swap_from[0] || any_all);
    }
    if (g_list_frame) {
        g_recs = (Rec*)calloc(kRecs, sizeof(Rec));
        if (!g_recs) g_list_frame = 0;
    }
    r = api->on_draw("draw_probe", on_draw, NULL);
    if (r != 0) {
        api->log("draw_probe: on_draw refused (%d): nothing to probe", r);
        return 1;
    }
    api->log("draw_probe: on, %s", g_list_frame ? "listing a frame's draws" : "not listing");
    if (g_churn_ms) {
#if defined(_WIN32)
        CloseHandle(CreateThread(NULL, 0, churn, NULL, 0, NULL));
#else
        pthread_t t;
        if (pthread_create(&t, NULL, churn, NULL) == 0) pthread_detach(t);
#endif
        api->log("draw_probe: the hook taken away and back every %u ms from a thread of its own", g_churn_ms);
    }
    return api->on_frame(on_frame, NULL);
}
