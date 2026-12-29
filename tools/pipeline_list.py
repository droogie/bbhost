#!/usr/bin/env python3
"""Pipeline manifests and lists: what bbhost recorded, and a list made from them.

bbhost records every graphics pipeline a draw creates in
<data>/bbhost/pipeline-manifest.bin (render.cpp, PipelineRecipe) and builds
them all again at the next start, so no pipeline is compiled on first sight in
an area an earlier run has seen. A list is the same records made from one or
more players' or harness runs' manifests - for instance a tour of every area -
which bbhost reads beside its executable (pipeline-list.bin) or from
BBHOST_PIPELINE_LIST, so a first start has them too.

A manifest holds the programs' words (the game's shader code, from the
player's own files). A list holds none: each program is named as the game's
files name it (its footer's hash), with its word count and hash, and bbhost
takes the words from the player's own files at the start - the bundles, or
the eboot for the eboot's own programs (YEBIS's, Scaleform's), with --eboot -
dropping a record whose hash does not match.
A game hull draw's record that is not on its native hull pipeline (the LS
pass's form, which bbhost no longer builds) is left out by merge and list, and
check counts it as a failure.
A fetch shader's words are made by the engine at run time and are in no file:
a list carries them as the manifest does (the owner accepted that on
2026-10-17, so tessellated pipelines are listed too); --no-fetch-words leaves
those records out instead. A tessellated record may also carry the host
tessellator's LS passes (version 3): each LS is named like the other programs.
Version 4 adds compute records: a dispatch's compute pipeline (its program,
named the same way in a list, its resource registers, thread counts and the
images and samplers its key was made from), which a start builds before the
dispatch - the title's own compute shaders among them. Version 5 adds
geometry-shader pipelines (the GPU particles: their ES and their GS's copy
shader beside the GS, which is the record's vertex program); a list names the
ES like the others, and the copy shader by its GS's container, which holds it
after its first footer.

The lit scene has one of two formats, by the setting Colour precision, and a
pipeline is made for its targets' formats. `scene` makes one list for both from
a list recorded at Full and one at Reduced: a pipeline that follows the scene's
format is in it twice, each marked for its own setting, and a start builds
those of the setting it has.

  pipeline_list.py stats <file>...
  pipeline_list.py merge --out <manifest> <manifest>...
  pipeline_list.py list --app0 <game folder> [--eboot <eboot>] [--no-fetch-words] [--last-starts N] --out <list> <manifest>...
  pipeline_list.py scene --out <list> <list at Full> <list at Reduced>
  pipeline_list.py check --app0 <game folder> [--eboot <eboot>] <list>

Whether a list is shipped with releases is the owner's decision; this tool
only makes one.
"""
import argparse
import os
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shaderbnd  # noqa: E402

MAGIC = 0x4D504242  # "BBPM"
VERSION = 6  # 2: tessellated pipelines (their LS and hull programs, the LS's fetch shader); 3: the host tessellator's LS passes;
#             4: compute records (ComputeRecipe); 5: geometry-shader pipelines (their ES and copy shader);
#             6: a plugin's look (the PS1's snap, the Isometric's cutaway: flag 8192)
READS = (2, 3, 4, 5, 6)
# A record's flags (src/host/recipe_flags.h): a compute record, the programs a list names, and a storage lean variant
# (its constant buffers all storage buffers), which keeps its flag in a list.
COMPUTE_RECORD = 1 << 30
VS_REF, PS_REF, LS_REF, HS_REF = 256, 512, 1024, 2048
STORAGE_LEAN = 1 << 12
# A list's marks: a record for one of the lit scene's formats alone (Colour precision), and that format (VkFormat:
# R16G16B16A16_SFLOAT, B10G11R11_UFLOAT_PACK32).
SCENE_FULL, SCENE_REDUCED = 1 << 13, 1 << 14
SCENE_MARKS = SCENE_FULL | SCENE_REDUCED
SCENE_FORMAT = {SCENE_FULL: 97, SCENE_REDUCED: 122}
TESS_HAS_LS, TESS_HAS_HS, TESS_HAS_FETCH, TESS_LS_PASSES, TESS_GS, TESS_LOOK = 64, 128, 256, 1024, 4096, 8192
TESS_HULL, TESS_NATIVE = 4, 32  # the game's hull as the control stage, and that on its native hull pipeline


def ls_pass_hull(rc):
    """A game hull draw's record of the LS pass's form (no native flag): bbhost no longer builds it (render.cpp
    recipe_file::read leaves it unread)."""
    return not rc.compute and bool(rc.tess_flags & TESS_HULL) and not rc.tess_flags & TESS_NATIVE
LOOK_CELLS, LOOK_PIXEL_CUT = 6 * 4, 16 * 4  # render.cpp DrawState::snap_cells, host/pixel_cutaway.h PixelCut
GS_ES_REF, GS_COPY_REF = 1, 2  # a geometry-shader section's own flags
HAS_VERTEX_INPUT, RELINK = 4, 8
GX_BLEND, GX_DEPTH, GX_RASTER = 66, 16, 20  # sizeof GxBlendDesc, GxDepthStencilDesc, GxRasterDesc
USE_BYTES = 24  # a record's flags, key, uses, last run and order: its state comes behind them
GX_IDS_AT = 16 * 4  # in a record's state: the game's own numbers of its blend, depth and rasterizer state, a run's
FIRST_FORMAT_AT = 19 * 4 + 8 + (8 + 8 + 32) * 4  # and its first colour target's format
BUNDLES = ("gxshader.shaderbnd.dcx", "gxrenderershader.shaderbnd.dcx", "gxposteffect.shaderbnd.dcx", "gxgui.shaderbnd.dcx",
           "gxffxshader.shaderbnd.dcx", "gxdecal.shaderbnd.dcx", "gxflvershader.shaderbnd.dcx", "gxflvershader.shaderbnddebug.dcx")


def fnv1a(data, h=1469598103934665603):
    """bbhost's fnv1a (host/gpu.cpp): eight bytes at a time, with a fold."""
    m = (1 << 64) - 1
    n8 = len(data) // 8 * 8
    for (v,) in struct.iter_unpack("<Q", data[:n8]):
        h = ((h ^ v) * 1099511628211) & m
        h ^= h >> 32
    for b in data[n8:]:
        h = ((h ^ b) * 1099511628211) & m
    return h


class Reader:
    def __init__(self, data, at=0, end=None):
        self.d, self.p, self.end = data, at, len(data) if end is None else end

    def take(self, n):
        if self.p + n > self.end:
            raise ValueError("short record")
        b = self.d[self.p:self.p + n]
        self.p += n
        return b

    def u8(self):
        return self.take(1)[0]

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def words(self):
        n = self.u32()
        return self.take(4 * n)

    def str(self):
        return self.take(self.u32()).decode("latin-1")


def w32(v):
    return struct.pack("<I", v)


def wstr(s):
    b = s.encode("latin-1")
    return w32(len(b)) + b


def program(r, by_ref):
    """A program's words (bytes), or None and its (count, hash) when named."""
    if by_ref:
        return None, (r.u32(), r.u64())
    return r.words(), None


def program_bytes(words, ref):
    if words is None:
        return w32(ref[0]) + struct.pack("<Q", ref[1])
    return w32(len(words) // 4) + words


class ComputeRecipe:
    """A compute record (version 4, render.cpp ComputeRecipe): flags, key and
    use as a pipeline's record has them, the program (named in a list: flag
    256), its name, resource registers and thread counts, and the images and
    samplers its key was made from - kept as bytes."""
    compute = True

    def parse(self, body):
        r = Reader(body)
        self.flags = r.u32()
        self.key = r.u64()
        self.uses = r.u32()
        self.last_run = r.u32()
        self.order = r.u32()
        self.prog, self.ref = program(r, self.flags & VS_REF)
        self.name = r.str()
        self.regs = r.take(5 * 4)  # rsrc1, rsrc2, threads x y z
        self.dims = r.take(5 * r.u32())  # (dim, arrayed) each
        self.modes = r.take(r.u32())
        if r.p != r.end:
            raise ValueError("a compute record longer than its fields")
        return self

    def body(self):
        return b"".join([w32(self.flags), struct.pack("<Q", self.key), w32(self.uses), w32(self.last_run), w32(self.order),
                         program_bytes(self.prog, self.ref), wstr(self.name), self.regs, w32(len(self.dims) // 5), self.dims,
                         w32(len(self.modes)), self.modes])


def parse_record(body):
    """A record of either kind, by its flags."""
    flags = struct.unpack_from("<I", body, 0)[0] if len(body) >= 4 else 0
    return (ComputeRecipe() if flags & COMPUTE_RECORD else Recipe()).parse(body)


class Recipe:
    """One record, kept as the bytes around its programs so it is written back as it was."""
    compute = False

    def parse(self, body):
        r = Reader(body)
        self.flags = r.u32()
        self.key = r.u64()
        self.uses = r.u32()
        self.last_run = r.u32()
        self.order = r.u32()
        state_at = r.p
        r.take(19 * 4 + 8 + (8 + 8 + 32 + 8 + 1) * 4 + GX_BLEND + GX_DEPTH + GX_RASTER)
        self.state = body[state_at:r.p]
        self.vs, self.vs_ref = program(r, self.flags & VS_REF)
        self.fetch = r.words()
        self.ps, self.ps_ref = program(r, self.flags & PS_REF)
        self.vs_name = r.str()
        self.ps_name = r.str()
        mid_at = r.p
        # dims and modes of both stages, the vertex input, the relink's specialization
        for size in (5, 5, 1, 1, 16, 12, 16):
            r.take(size * r.u32())
        r.take(8 + 128 + 128 + 4)
        self.mid = body[mid_at:r.p]
        tess_at = r.p
        self.tess_flags = r.u32()
        r.take(9 * 4 + 16 + 8 + 48 + 8)  # its registers, factors, constants and constant buffers
        self.tess = body[tess_at:r.p]
        self.ls = self.ls_ref = self.hs = self.hs_ref = None
        self.ls_name = self.hs_name = ""
        self.ls_sgpr = self.hs_sgpr = 0
        if self.tess_flags & TESS_HAS_LS:
            self.ls, self.ls_ref = program(r, self.flags & LS_REF)
            self.ls_name, self.ls_sgpr = r.str(), r.u32()
        if self.tess_flags & TESS_HAS_HS:
            self.hs, self.hs_ref = program(r, self.flags & HS_REF)
            self.hs_name, self.hs_sgpr = r.str(), r.u32()
        self.ls_fetch = r.words() if self.tess_flags & TESS_HAS_FETCH else None
        # The host tessellator's LS passes (version 3, flag 1024): a count,
        # then each one's registers, its LS (named in a list), its fetch
        # shader's words.
        self.lsps = []
        if self.tess_flags & TESS_LS_PASSES:
            for _ in range(r.u32()):
                ref = r.u32() & 1
                regs = r.take(5 * 4)
                prog, pref = program(r, ref)
                name, sgpr = r.str(), r.u32()
                fetch = r.words() if r.u32() else None
                self.lsps.append({"regs": regs, "prog": prog, "ref": pref, "name": name, "sgpr": sgpr, "fetch": fetch})
        # A geometry-shader pipeline (version 5, flag 4096): its own flags, the
        # ES's registers and the rings' shapes (6 words), the programs'
        # addresses (2 x 8 bytes), then the ES and the copy shader.
        self.gs = None
        if self.tess_flags & TESS_GS:
            gflags = r.u32()
            regs = r.take(6 * 4 + 16)
            es, es_ref = program(r, gflags & GS_ES_REF)
            es_name = r.str()
            copy, copy_ref = program(r, gflags & GS_COPY_REF)
            copy_name = r.str()
            self.gs = {"regs": regs, "es": es, "es_ref": es_ref, "es_name": es_name, "copy": copy, "copy_ref": copy_ref, "copy_name": copy_name}
        # A plugin's look (version 6, flag 8192): the snap and cutaway's
        # numbers, then the cutaway per pixel's when it is on - kept as bytes.
        self.look = None
        if self.tess_flags & TESS_LOOK:
            look_at = r.p
            r.take(LOOK_CELLS)
            if r.u32():
                r.take(LOOK_PIXEL_CUT)
            self.look = body[look_at:r.p]
        if r.p != r.end:
            raise ValueError("a record longer than its fields")
        return self

    def body(self):
        out = [w32(self.flags), struct.pack("<Q", self.key), w32(self.uses), w32(self.last_run), w32(self.order), self.state,
               program_bytes(self.vs, self.vs_ref), w32(len(self.fetch) // 4) + self.fetch, program_bytes(self.ps, self.ps_ref),
               wstr(self.vs_name), wstr(self.ps_name), self.mid, self.tess]
        if self.tess_flags & TESS_HAS_LS:
            out += [program_bytes(self.ls, self.ls_ref), wstr(self.ls_name), w32(self.ls_sgpr)]
        if self.tess_flags & TESS_HAS_HS:
            out += [program_bytes(self.hs, self.hs_ref), wstr(self.hs_name), w32(self.hs_sgpr)]
        if self.tess_flags & TESS_HAS_FETCH:
            out.append(w32(len(self.ls_fetch) // 4) + self.ls_fetch)
        if self.tess_flags & TESS_LS_PASSES:
            out.append(w32(len(self.lsps)))
            for e in self.lsps:
                out += [w32(1 if e["prog"] is None else 0), e["regs"], program_bytes(e["prog"], e["ref"]), wstr(e["name"]), w32(e["sgpr"])]
                out.append(w32(1) + w32(len(e["fetch"]) // 4) + e["fetch"] if e["fetch"] is not None else w32(0))
        if self.tess_flags & TESS_GS:
            g = self.gs
            gflags = (GS_ES_REF if g["es"] is None else 0) | (GS_COPY_REF if g["copy"] is None else 0)
            out += [w32(gflags), g["regs"], program_bytes(g["es"], g["es_ref"]), wstr(g["es_name"]), program_bytes(g["copy"], g["copy_ref"]),
                    wstr(g["copy_name"])]
        if self.tess_flags & TESS_LOOK:
            out.append(self.look)
        return b"".join(out)


def read_file(path):
    d = Path(path).read_bytes()
    r = Reader(d)
    if r.u32() != MAGIC or r.u32() not in READS:
        raise ValueError("%s: not a pipeline manifest this tool reads (versions %s)" % (path, READS))
    run = r.u32()
    origin = {"translator": r.str(), "vendor": r.u32(), "device": r.u32(), "driver": r.u32(), "uuid": r.take(16).hex(),
              "libraries": bool(r.u8())}
    recipes = []
    for _ in range(r.u32()):
        n = r.u32()
        recipes.append(parse_record(r.take(n)))
    return run, origin, recipes


def write_file(path, run, origin, recipes):
    head = [w32(MAGIC), w32(VERSION), w32(run), wstr(origin["translator"]), w32(origin["vendor"]), w32(origin["device"]),
            w32(origin["driver"]), bytes.fromhex(origin["uuid"]), bytes([1 if origin["libraries"] else 0]), w32(len(recipes))]
    body = b"".join(w32(len(b)) + b for b in (rc.body() for rc in recipes))
    tmp = str(path) + ".tmp"
    Path(tmp).write_bytes(b"".join(head) + body)
    os.replace(tmp, path)


def bundle_programs(app0):
    """name -> code words (bytes) of every shader in the game's bundles, as bbhost's index names them."""
    out = {}
    for b in BUNDLES:
        path = Path(app0) / "dvdroot_ps4" / "shader" / b
        if not path.is_file():
            continue
        plain = shaderbnd.dcx_decompress(path.read_bytes())
        for name, size, off, ident, flags in shaderbnd.bnd4_entries(plain):
            c = plain[off:off + size]
            foot = c.rfind(b"OrbShdr")
            if foot < 0 or foot + 20 > len(c):
                continue
            h0 = struct.unpack_from("<I", c, foot + 16)[0]
            key = "%08x" % h0
            if key in out:
                continue
            # The code: the container's ShaderFileHeader gives the code's offset
            # (gcn::shader_code): 'Shdr' at s, header size in dwords at s + 9,
            # the code right after it; its length in the footer's word at +8.
            s = c.find(b"Shdr")
            first = c.find(b"OrbShdr", s) if s >= 0 else -1
            if s < 0 or s + 16 > len(c) or first < 0 or first + 12 > len(c):
                continue
            length = struct.unpack_from("<I", c, first + 8)[0] >> 8
            code_at = s + 16 + c[s + 9] * 4
            if code_at + length > first or length == 0 or length % 4:
                continue
            out[key] = c[code_at:code_at + length]
    return out


def copy_programs(app0):
    """name -> code words of each geometry shader's copy shader in the game's
    bundles (render.cpp copy_program_from_game): the program after the
    container's first footer, as long as its own (second) footer says."""
    out = {}
    for b in BUNDLES:
        path = Path(app0) / "dvdroot_ps4" / "shader" / b
        if not path.is_file():
            continue
        plain = shaderbnd.dcx_decompress(path.read_bytes())
        for name, size, off, ident, flags in shaderbnd.bnd4_entries(plain):
            c = plain[off:off + size]
            s = c.find(b"Shdr")
            first = c.find(b"OrbShdr", s) if s >= 0 else -1
            if first < 0:
                continue
            second = c.find(b"OrbShdr", first + 0x1C)
            if second < 0 or second + 20 > len(c):
                continue
            key = "%08x" % struct.unpack_from("<I", c, first + 16)[0]
            length = struct.unpack_from("<I", c, second + 8)[0] >> 8
            at = first + 0x1C
            if key in out or length == 0 or length % 4 or at + length > second:
                continue
            out[key] = c[at:at + length]
    return out


def eboot_programs(eboot):
    """name -> code words of the shader containers the eboot carries itself
    (host/shader_bundles.cpp eboot_shaders: a 'Shdr' header of a vertex, pixel
    or compute shader, the first 'OrbShdr' footer after it)."""
    out = {}
    if not eboot or not Path(eboot).is_file():
        return out
    d = Path(eboot).read_bytes()
    at = 0
    while True:
        s = d.find(b"Shdr", at)
        if s < 0:
            break
        at = s + 1
        if s >= 3 and d[s - 3:s] == b"Orb":
            continue
        if s + 0x60 > len(d) or (d[s + 8] & 0xF) not in (1, 2, 4):
            continue
        foot = d.find(b"OrbShdr", s + 16, s + (1 << 20))
        if foot < 0 or foot + 28 > len(d):
            continue
        name = "%08x" % struct.unpack_from("<I", d, foot + 16)[0]
        if name in out:
            continue
        length = struct.unpack_from("<I", d, foot + 8)[0] >> 8
        code_at = s + 16 + d[s + 9] * 4
        if code_at + length > foot or length == 0 or length % 4:
            continue
        out[name] = d[code_at:code_at + length]
    return out


def describe(path, run, origin, records):
    recipes = [rc for rc in records if not rc.compute]
    computes = [c for c in records if c.compute]
    names = Counter()
    for rc in recipes:
        names[rc.vs_name] += 1
        names[rc.ps_name] += 1
    for c in computes:
        names[c.name] += 1
    words = sum(len(rc.vs or b"") + len(rc.ps or b"") + len(rc.fetch) + len(rc.ls or b"") + len(rc.hs or b"") + len(rc.ls_fetch or b"") +
                (len(rc.gs["es"] or b"") + len(rc.gs["copy"] or b"") if rc.gs is not None else 0)
                for rc in recipes) + sum(len(c.prog or b"") for c in computes)
    print("%s: run %d, %d pipelines (%d with an optimized relink's specialization, %d on vertex input, %d tessellated, %d with LS passes, "
          "%d with a geometry shader) "
          "and %d compute pipelines, %d programs by name; "
          "%.1f KiB of program words; made by translator %s on device %04x:%04x driver %08x%s" % (
              path, run, len(recipes), sum(1 for rc in recipes if rc.flags & RELINK),
              sum(1 for rc in recipes if rc.flags & HAS_VERTEX_INPUT), sum(1 for rc in recipes if rc.tess_flags & 1 or rc.tess_flags & 32),
              sum(1 for rc in recipes if rc.lsps), sum(1 for rc in recipes if rc.gs is not None), len(computes),
              len(names), words / 1024.0, origin["translator"][:12],
              origin["vendor"], origin["device"], origin["driver"], ", with pipeline libraries" if origin["libraries"] else ", whole pipelines"))
    used = Counter(rc.uses for rc in records)
    print("  starts that used each: %s" % ", ".join("%d: %d" % (k, used[k]) for k in sorted(used)))
    marks = Counter(rc.flags & SCENE_MARKS for rc in recipes)
    if marks[SCENE_FULL] or marks[SCENE_REDUCED]:
        print("  the lit scene's format: %d for both, %d at Full precision alone, %d at Reduced alone" % (
            marks[0], marks[SCENE_FULL], marks[SCENE_REDUCED]))


def make_list(recipes, progs, eboot_given=True, fetch_words=True, copies=None):
    """The list records: each program named by its footer hash, count and hash
    instead of its words; a geometry-shader record's copy shader by its GS's
    container (`copies`, copy_programs). (out, left Counter, plain, patched)."""
    copies = copies or {}
    out, left = [], Counter()
    plain = patched = 0
    for rc in recipes:
        if rc.compute:
            if rc.prog is not None and rc.name not in progs:
                left["a compute program neither the bundles nor the eboot hold" if eboot_given else
                     "a compute program the bundles do not hold (the eboot's own: give --eboot)"] += 1
                continue
            if rc.prog is not None:
                if progs[rc.name] == rc.prog:
                    plain += 1
                else:
                    patched += 1
                rc.flags |= VS_REF
                rc.ref, rc.prog = (len(rc.prog) // 4, fnv1a(rc.prog)), None
            rc.uses = rc.last_run = 0
            out.append(rc)
            continue
        if rc.vs_name not in progs or (rc.ps is not None and rc.ps and rc.ps_name not in progs):
            left["a program neither the bundles nor the eboot hold" if eboot_given else
                 "a program the bundles do not hold (the eboot's own: give --eboot)"] += 1
            continue
        if not fetch_words and ((rc.fetch and not rc.flags & HAS_VERTEX_INPUT) or rc.ls_fetch is not None or
                                any(e["fetch"] is not None for e in rc.lsps)):
            left["a fetch shader's words (made at run time; --no-fetch-words)"] += 1
            continue
        if (rc.ls is not None and rc.ls_name not in progs) or (rc.hs is not None and rc.hs_name not in progs) or \
                any(e["prog"] is not None and e["name"] not in progs for e in rc.lsps):
            left["a tessellation program neither the bundles nor the eboot hold"] += 1
            continue
        if rc.gs is not None and ((rc.gs["es"] is not None and rc.gs["es_name"] not in progs) or
                                  (rc.gs["copy"] is not None and rc.gs["copy_name"] not in copies)):
            left["a geometry shader's ES or copy shader the bundles do not hold"] += 1
            continue
        for prog, name in ((rc.vs, rc.vs_name), (rc.ps, rc.ps_name)):
            if prog:
                if progs[name] == prog:
                    plain += 1
                else:
                    patched += 1  # a bbhost before v0.2.41 patched it (Motion blur Off): a start drops the record
        rc.flags |= VS_REF
        rc.vs_ref = (len(rc.vs) // 4, fnv1a(rc.vs))
        rc.vs = None
        if rc.ps:
            rc.flags |= PS_REF
            rc.ps_ref = (len(rc.ps) // 4, fnv1a(rc.ps))
            rc.ps = None
        if rc.flags & HAS_VERTEX_INPUT:
            rc.fetch = b""  # unused on vertex input (vs_translate_options)
        if rc.ls is not None:
            rc.flags |= LS_REF
            rc.ls_ref, rc.ls = (len(rc.ls) // 4, fnv1a(rc.ls)), None
        if rc.hs is not None:
            rc.flags |= HS_REF
            rc.hs_ref, rc.hs = (len(rc.hs) // 4, fnv1a(rc.hs)), None
        for e in rc.lsps:
            if e["prog"] is not None:
                e["ref"], e["prog"] = (len(e["prog"]) // 4, fnv1a(e["prog"])), None
        if rc.gs is not None:
            for k in ("es", "copy"):
                if rc.gs[k] is not None:
                    rc.gs[k + "_ref"], rc.gs[k] = (len(rc.gs[k]) // 4, fnv1a(rc.gs[k])), None
        rc.uses = rc.last_run = 0
        out.append(rc)
    return out, left, plain, patched


def first_format(rc):
    return 0 if rc.compute else struct.unpack_from("<I", rc.state, FIRST_FORMAT_AT)[0]


def inputs(rc):
    """What a listed record's pipeline is made from: all of it but its key and use, a list's marks and the numbers the game
    gave its state in that run. Two devices' records of one pipeline are alike in it."""
    b = rc.body()[USE_BYTES:]
    if not rc.compute:
        b = b[:GX_IDS_AT] + bytes(12) + b[GX_IDS_AT + 12:]
    return rc.flags & ~SCENE_MARKS, b


def scene_twin(rc, mark):
    """The pipeline `rc` is with the lit scene in the format of `mark`, for that setting alone. Its key only has to be its
    own: a start that builds a record under another key than it holds keeps it under that (render.cpp replay_recipe)."""
    t = parse_record(rc.body())
    t.state = rc.state[:FIRST_FORMAT_AT] + w32(SCENE_FORMAT[mark]) + rc.state[FIRST_FORMAT_AT + 4:]
    t.flags = rc.flags & ~SCENE_MARKS | mark
    t.key = fnv1a(struct.pack("<QI", rc.key, SCENE_FORMAT[mark]))
    t.made = True
    return t


def scene_list(full, reduced):
    """One list's records from those recorded at Full and at Reduced. A
    pipeline whose first target had the lit scene's format of its recording
    may draw into the scene, and then the other setting wants another
    pipeline of the same draw; or its target always has that format (the
    velocity map at Full's, the lights at Reduced's). Its pixel program tells,
    by the formats it was met with at the other setting:
      - the other one: it follows the scene. Listed for its own setting, and
        its twin for the other;
      - the same one: it does not. Listed for both;
      - none, met at one setting alone: listed for both, and its twin for the
        other setting. One of the two may be a pipeline no draw wants.
    In the order of the first list, each twin behind its record, and what only
    the second one has at the end. (records, Counter)"""
    kinds = ((SCENE_FULL, full), (SCENE_REDUCED, reduced))
    met = {SCENE_FULL: defaultdict(set), SCENE_REDUCED: defaultdict(set)}
    for mark, records in kinds:
        for rc in records:
            met[mark][rc.name if rc.compute else rc.ps_name].add(first_format(rc))
    out, have, keys, count = [], {}, {}, Counter()

    def put(rc, mark):
        # Listed already: from the same inputs, or under the same key - one
        # pipeline still, its records unlike only in what each draw sets
        # (its culling, say), and a start takes one record of a key.
        k = inputs(rc)
        was = have.get(k) or keys.get((rc.compute, rc.key))
        if was is not None:
            if not mark:
                was.flags &= ~SCENE_MARKS  # wanted with either
            if getattr(was, "made", False) and not getattr(rc, "made", False):
                was.key, was.made = rc.key, False  # the key a draw will ask with
                keys[(rc.compute, rc.key)] = was
            return
        rc.flags = rc.flags & ~SCENE_MARKS | mark
        have[k] = keys[(rc.compute, rc.key)] = rc
        out.append(rc)

    for mark, records in kinds:
        other = SCENE_MARKS ^ mark
        for rc in records:
            if rc.compute or first_format(rc) != SCENE_FORMAT[mark]:
                put(rc, 0)
                continue
            there = met[other].get(rc.ps_name, ())
            if SCENE_FORMAT[mark] in there:
                put(rc, 0)
            elif SCENE_FORMAT[other] in there:
                put(rc, mark)
                put(scene_twin(rc, other), other)
            else:
                count["met at one setting alone"] += 1
                put(rc, 0)
                put(scene_twin(rc, other), other)
    for k, rc in enumerate(out):
        rc.order = k
        count[{0: "for both", SCENE_FULL: "at Full", SCENE_REDUCED: "at Reduced"}[rc.flags & SCENE_MARKS]] += 1
    return out, count


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stats")
    p.add_argument("files", nargs="+")
    p = sub.add_parser("merge")
    p.add_argument("--out", required=True)
    p.add_argument("files", nargs="+")
    p = sub.add_parser("list")
    p.add_argument("--app0", required=True)
    p.add_argument("--eboot", help="the 1.09 eboot: its own programs are named too (else left out)")
    p.add_argument("--no-fetch-words", action="store_true", help="leave out the records that need a fetch shader's words")
    p.add_argument("--last-starts", type=int, default=0, metavar="N",
                   help="only what each manifest's last N starts drew: it holds a pipeline for 16 starts, whatever setting it was drawn at")
    p.add_argument("--out", required=True)
    p.add_argument("files", nargs="+")
    p = sub.add_parser("scene")
    p.add_argument("--out", required=True)
    p.add_argument("full", help="a list recorded with Colour precision at Full")
    p.add_argument("reduced", help="a list recorded with it at Reduced")
    p = sub.add_parser("check")
    p.add_argument("--app0", required=True)
    p.add_argument("--eboot")
    p.add_argument("file")
    args = ap.parse_args()

    if args.cmd == "stats":
        for f in args.files:
            describe(f, *read_file(f))
        return 0

    if args.cmd in ("merge", "list"):
        merged, origin, run, stale = {}, None, 0, 0
        for f in args.files:
            r, o, recipes = read_file(f)
            origin = origin or o
            run = max(run, r)
            since = r - args.last_starts if args.cmd == "list" and args.last_starts > 0 else -1
            for rc in recipes:
                if rc.last_run <= since:
                    continue
                if ls_pass_hull(rc):
                    stale += 1
                    continue
                have = merged.get((rc.compute, rc.key))
                if have is None or rc.last_run > have.last_run:
                    merged[(rc.compute, rc.key)] = rc
        recipes = list(merged.values())
        stale_why = "a game hull draw's record of the LS pass's form (no longer built)"
        if args.cmd == "merge":
            write_file(args.out, run, origin, recipes)
            describe(args.out, *read_file(args.out))
            if stale:
                print("  left out: %d with %s" % (stale, stale_why))
            return 0
        progs = bundle_programs(args.app0)
        if not progs:
            print("pipeline_list: no shader bundles under %s" % args.app0, file=sys.stderr)
            return 2
        for name, code in eboot_programs(args.eboot).items():
            progs.setdefault(name, code)
        out, left, plain, patched = make_list(recipes, progs, bool(args.eboot), not args.no_fetch_words, copy_programs(args.app0))
        if stale:
            left[stale_why] += stale
        write_file(args.out, 0, origin, out)
        size = Path(args.out).stat().st_size
        print("%s: %d of %d pipelines (%.1f KiB, no program words: %d programs as the game's files have them, %d as an older bbhost "
              "patched them, whose records a start drops)" % (
            args.out, len(out), len(recipes), size / 1024.0, plain, patched))
        for why, n in left.most_common():
            print("  left out: %d with %s" % (n, why))
        return 0

    if args.cmd == "scene":
        _, origin, full = read_file(args.full)
        _, _, reduced = read_file(args.reduced)
        for f, records in ((args.full, full), (args.reduced, reduced)):
            if any((rc.prog if rc.compute else rc.vs) is not None for rc in records):
                print("pipeline_list: %s holds its programs' words: make a list of it first (list)" % f, file=sys.stderr)
                return 2
        out, count = scene_list(full, reduced)
        write_file(args.out, 0, origin, out)
        print("%s: %d records: %d for both of the lit scene's formats, %d at Full alone, %d at Reduced alone (%d pipelines with the scene's "
              "format were met at one setting alone: for both, and a twin made for the other)" % (
            args.out, len(out), count["for both"], count["at Full"], count["at Reduced"], count["met at one setting alone"]))
        return 0

    run, origin, recipes = read_file(args.file)
    progs = bundle_programs(args.app0)
    copies = copy_programs(args.app0)
    for name, code in eboot_programs(args.eboot).items():
        progs.setdefault(name, code)
    ok = bad = patched = 0
    stale = sum(1 for rc in recipes if ls_pass_hull(rc))
    for rc in recipes:
        if rc.compute:
            refs = [(rc.prog is None, rc.ref, rc.name)]
        else:
            refs = [(rc.flags & flag, ref, name) for flag, ref, name in
                    ((VS_REF, rc.vs_ref, rc.vs_name), (PS_REF, rc.ps_ref, rc.ps_name), (LS_REF, rc.ls_ref, rc.ls_name),
                     (HS_REF, rc.hs_ref, rc.hs_name))]
            refs += [(e["prog"] is None, e["ref"], e["name"]) for e in rc.lsps]
            if rc.gs is not None:
                refs += [(rc.gs["es"] is None, rc.gs["es_ref"], rc.gs["es_name"]), (rc.gs["copy"] is None, rc.gs["copy_ref"], "copy:" + rc.gs["copy_name"])]
        for named, ref, name in refs:
            if not named:
                continue
            code = copies.get(name[5:]) if name.startswith("copy:") else progs.get(name)
            if code is None:
                bad += 1
            elif len(code) // 4 == ref[0] and fnv1a(code) == ref[1]:
                ok += 1
            else:
                patched += 1
    print("%s: %d pipelines and %d compute pipelines; program references: %d match the game's files, %d differ (patched by an older "
          "bbhost; a start drops their records), %d not in these files; game hull draws' records of the LS pass's form, which no start "
          "builds: %d" % (args.file, sum(1 for rc in recipes if not rc.compute), sum(1 for rc in recipes if rc.compute), ok, patched, bad,
                          stale))
    return 1 if bad or stale else 0


if __name__ == "__main__":
    sys.exit(main())
