"""tools/pipeline_list.py on synthetic records: bbhost's hash, a manifest read
and written back byte for byte, merge keeping the newest of a key, and a list
naming its programs instead of holding them."""

import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import pipeline_list as pl  # noqa: E402

ORIGIN = {"translator": "f" * 32, "vendor": 0x10DE, "device": 0x2786, "driver": 1, "uuid": "00" * 16, "libraries": True}


def recipe(key, last_run, vs, ps, vs_name="0000aaaa", ps_name="0000bbbb", vertex_input=True):
    """One record laid out as render.cpp's recipe_file::write lays it out."""
    flags = (pl.HAS_VERTEX_INPUT if vertex_input else 0) | pl.RELINK
    state = bytes(19 * 4 + 8 + 57 * 4 + pl.GX_BLEND + pl.GX_DEPTH + pl.GX_RASTER)
    tail = struct.pack("<I", 0) * 4 + struct.pack("<I", 1) + struct.pack("<4I", 0, 1, 4, 0x8C) + struct.pack("<I", 0) * 2 + \
        struct.pack("<Q", 0x1234) + bytes(128 + 128 + 4)
    tail += struct.pack("<I", 0) + bytes(9 * 4 + 16 + 8 + 48 + 8)  # no tessellation
    body = b"".join([struct.pack("<IQIII", flags, key, 1, last_run, key), state, struct.pack("<I", len(vs) // 4), vs,
                     struct.pack("<I", 0), struct.pack("<I", len(ps) // 4), ps, pl.wstr(vs_name), pl.wstr(ps_name), tail])
    return pl.Recipe().parse(body)


class PipelineListTest(unittest.TestCase):
    def test_hash_is_bbhosts(self):
        # Values from host/gpu.cpp's fnv1a over the same words.
        w = struct.pack("<5I", 0xBEEFCAFE, 1, 2, 3, 0xFFFFFFFF)
        self.assertEqual(pl.fnv1a(w[:0]), 1469598103934665603)
        self.assertEqual(pl.fnv1a(w[:8]), 1910414784848688967)
        self.assertEqual(pl.fnv1a(w), 5040822000519442178)

    def test_round_trip_and_merge(self):
        vs, ps = struct.pack("<3I", 1, 2, 3), struct.pack("<2I", 7, 8)
        with tempfile.TemporaryDirectory() as d:
            a, b, out = Path(d) / "a.bin", Path(d) / "b.bin", Path(d) / "m.bin"
            pl.write_file(a, 3, ORIGIN, [recipe(1, 3, vs, ps), recipe(2, 1, vs, ps)])
            run, origin, recs = pl.read_file(a)
            self.assertEqual((run, origin["device"], [r.key for r in recs]), (3, 0x2786, [1, 2]))
            pl.write_file(b, 0, origin, recs)
            self.assertEqual(a.read_bytes()[12:], b.read_bytes()[12:])  # all but the run, as it was
            pl.write_file(b, 5, ORIGIN, [recipe(2, 5, vs, struct.pack("<I", 9)), recipe(3, 5, vs, ps)])
            sys.argv = ["pipeline_list.py", "merge", "--out", str(out), str(a), str(b)]
            self.assertEqual(pl.main(), 0)
            run, _, recs = pl.read_file(out)
            by = {r.key: r for r in recs}
            self.assertEqual((run, sorted(by)), (5, [1, 2, 3]))
            self.assertEqual(by[2].ps, struct.pack("<I", 9))  # the newer start's record of key 2

    def test_list_names_programs(self):
        vs, ps = struct.pack("<3I", 1, 2, 3), struct.pack("<2I", 7, 8)
        rc = recipe(1, 1, vs, ps)
        rc.flags |= pl.VS_REF | pl.PS_REF
        rc.vs_ref, rc.ps_ref = (3, pl.fnv1a(vs)), (2, pl.fnv1a(ps))
        rc.vs = rc.ps = None
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "list.bin"
            pl.write_file(path, 0, ORIGIN, [rc])
            _, _, recs = pl.read_file(path)
            self.assertEqual((recs[0].vs, recs[0].ps), (None, None))
            self.assertEqual(recs[0].vs_ref, (3, pl.fnv1a(vs)))
            self.assertEqual((recs[0].vs_name, recs[0].ps_name), ("0000aaaa", "0000bbbb"))


    def test_tessellated_record(self):
        vs, ps, ls, hs = (struct.pack("<2I", 1, 2), struct.pack("<I", 3), struct.pack("<3I", 4, 5, 6), struct.pack("<I", 7))
        rc = recipe(9, 1, vs, ps)
        # A tessellated one: the LS and the hull after the tessellation state.
        tess = struct.pack("<I", 1 | pl.TESS_HAS_LS | pl.TESS_HAS_HS) + bytes(9 * 4 + 16 + 8 + 48 + 8)
        body = rc.body()[:-len(rc.tess)] + tess + struct.pack("<I", 3) + ls + pl.wstr("0000cccc") + struct.pack("<I", 2) + \
            struct.pack("<I", 1) + hs + pl.wstr("0000dddd") + struct.pack("<I", 0xFFFFFFFF)
        rc = pl.Recipe().parse(body)
        self.assertEqual((rc.ls, rc.hs, rc.ls_name, rc.hs_name, rc.ls_sgpr), (ls, hs, "0000cccc", "0000dddd", 2))
        self.assertEqual(rc.body(), body)
        rc.flags |= pl.LS_REF
        rc.ls_ref, rc.ls = (3, pl.fnv1a(ls)), None
        again = pl.Recipe().parse(rc.body())
        self.assertEqual((again.ls, again.ls_ref, again.hs), (None, (3, pl.fnv1a(ls)), hs))

    def test_ls_pass_record(self):
        """Version 3: a tessellated record with the host tessellator's LS passes
        (each its registers, its LS, its fetch shader) reads and writes back as
        it was, and a list names each LS and keeps the fetch shaders' words."""
        vs, ps, lsp, fetch = (struct.pack("<2I", 1, 2), struct.pack("<I", 3), struct.pack("<3I", 4, 5, 6), struct.pack("<2I", 8, 9))
        rc = recipe(10, 1, vs, ps)
        tess = struct.pack("<I", 1 | pl.TESS_LS_PASSES) + bytes(9 * 4 + 16 + 8 + 48 + 8)
        entry = lambda name, words: struct.pack("<I", 0) + struct.pack("<5I", 0x11, 0x22, 1, 64, 3) + struct.pack("<I", len(words) // 4) + words + \
            pl.wstr(name) + struct.pack("<I", 2) + struct.pack("<I", 1) + struct.pack("<I", 2) + fetch
        body = rc.body()[:-len(rc.tess)] + tess + struct.pack("<I", 2) + entry("0000eeee", lsp) + entry("0000ffff", lsp + lsp)
        rc = pl.Recipe().parse(body)
        self.assertEqual([(e["prog"], e["name"], e["sgpr"], e["fetch"]) for e in rc.lsps],
                         [(lsp, "0000eeee", 2, fetch), (lsp + lsp, "0000ffff", 2, fetch)])
        self.assertEqual(rc.body(), body)
        progs = {"0000aaaa": vs, "0000bbbb": ps, "0000eeee": lsp, "0000ffff": lsp + lsp}
        out, left, _plain, _patched = pl.make_list([rc], progs)
        self.assertEqual((len(out), sum(left.values())), (1, 0))
        listed = pl.Recipe().parse(out[0].body())
        self.assertEqual([(e["prog"], e["ref"], e["fetch"]) for e in listed.lsps],
                         [(None, (3, pl.fnv1a(lsp)), fetch), (None, (6, pl.fnv1a(lsp + lsp)), fetch)])
        out, left, _plain, _patched = pl.make_list([pl.Recipe().parse(body)], progs, fetch_words=False)
        self.assertEqual((len(out), sum(left.values())), (0, 1))  # --no-fetch-words leaves it out

    def test_ls_pass_hull_left_out(self):
        """A game hull draw's record without the native flag (the LS pass's form, which bbhost no longer builds): merge
        and list leave it out, check counts it and fails; one on its native hull pipeline stays."""
        vs, ps = struct.pack("<2I", 1, 2), struct.pack("<I", 3)
        def hull(key, native):
            rc = recipe(key, 1, vs, ps)
            tess = struct.pack("<I", 1 | pl.TESS_HULL | (pl.TESS_NATIVE if native else 0)) + bytes(9 * 4 + 16 + 8 + 48 + 8)
            return pl.Recipe().parse(rc.body()[:-len(rc.tess)] + tess)
        self.assertTrue(pl.ls_pass_hull(hull(1, False)))
        self.assertFalse(pl.ls_pass_hull(hull(2, True)))
        self.assertFalse(pl.ls_pass_hull(recipe(3, 1, vs, ps)))
        with tempfile.TemporaryDirectory() as d:
            a, out = Path(d) / "a.bin", Path(d) / "m.bin"
            pl.write_file(a, 2, ORIGIN, [hull(1, False), hull(2, True), recipe(3, 1, vs, ps)])
            sys.argv = ["pipeline_list.py", "merge", "--out", str(out), str(a)]
            self.assertEqual(pl.main(), 0)
            self.assertEqual(sorted(r.key for r in pl.read_file(out)[2]), [2, 3])
            sys.argv = ["pipeline_list.py", "check", "--app0", str(Path(d) / "none"), str(a)]
            self.assertEqual(pl.main(), 1)
            sys.argv = ["pipeline_list.py", "check", "--app0", str(Path(d) / "none"), str(out)]
            self.assertEqual(pl.main(), 0)

    def test_compute_record(self):
        """Version 4: a compute record (its program, registers, threads, images
        and samplers) reads and writes back as it was, sits beside pipelines in
        one file, and a list names its program like the others."""
        cs = struct.pack("<4I", 11, 12, 13, 14)
        body = struct.pack("<IQIII", pl.COMPUTE_RECORD, 0xC0FFEE, 2, 7, 3) + struct.pack("<I", len(cs) // 4) + cs + pl.wstr("0000cccc") + \
            struct.pack("<5I", 0x2C0041, 0x90, 64, 1, 1) + struct.pack("<I", 2) + struct.pack("<IB", 1, 0) + struct.pack("<IB", 2, 1) + \
            struct.pack("<I", 1) + bytes([1])
        c = pl.parse_record(body)
        self.assertTrue(c.compute)
        self.assertEqual((c.key, c.name, c.prog, len(c.dims), len(c.modes)), (0xC0FFEE, "0000cccc", cs, 10, 1))
        self.assertEqual(c.body(), body)
        vs, ps = struct.pack("<3I", 1, 2, 3), struct.pack("<2I", 7, 8)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.bin"
            pl.write_file(path, 4, ORIGIN, [recipe(1, 4, vs, ps), pl.parse_record(body)])
            _, _, recs = pl.read_file(path)
            self.assertEqual([r.compute for r in recs], [False, True])
            progs = {"0000aaaa": vs, "0000bbbb": ps, "0000cccc": cs}
            out, left, plain, _patched = pl.make_list(recs, progs)
            self.assertEqual((len(out), sum(left.values()), plain), (2, 0, 3))
            listed = pl.parse_record(out[1].body())
            self.assertEqual((listed.prog, listed.ref, listed.flags & pl.VS_REF), (None, (4, pl.fnv1a(cs)), pl.VS_REF))
            out, left, _p, _q = pl.make_list([pl.parse_record(body)], {"0000aaaa": vs})
            self.assertEqual((len(out), sum(left.values())), (0, 1))  # a program no file holds

    def test_gs_record(self):
        """Version 5: a geometry-shader record (its ES and copy shader after the
        tessellation state) reads and writes back as it was, and a list names
        the ES like the other programs and the copy shader by its GS's
        container."""
        vs, ps, es, copy = (struct.pack("<2I", 1, 2), struct.pack("<I", 3), struct.pack("<3I", 4, 5, 6), struct.pack("<2I", 7, 8))
        rc = recipe(11, 1, vs, ps)
        tess = struct.pack("<I", pl.TESS_GS) + bytes(9 * 4 + 16 + 8 + 48 + 8)
        section = struct.pack("<I", 0) + struct.pack("<6I", 0xc0044, 0x18, 2, 28, 8, 28) + struct.pack("<2Q", 0x2192d6900, 0x2192da000) + \
            struct.pack("<I", 3) + es + pl.wstr("0000eeee") + struct.pack("<I", 2) + copy + pl.wstr("0000aaaa")
        body = rc.body()[:-len(rc.tess)] + tess + section
        rc = pl.Recipe().parse(body)
        self.assertEqual((rc.gs["es"], rc.gs["es_name"], rc.gs["copy"], rc.gs["copy_name"]), (es, "0000eeee", copy, "0000aaaa"))
        self.assertEqual(rc.body(), body)
        progs = {"0000aaaa": vs, "0000bbbb": ps, "0000eeee": es}
        out, left, _plain, _patched = pl.make_list([rc], progs, copies={"0000aaaa": copy})
        self.assertEqual((len(out), sum(left.values())), (1, 0))
        listed = pl.Recipe().parse(out[0].body())
        self.assertEqual((listed.gs["es"], listed.gs["es_ref"], listed.gs["copy"], listed.gs["copy_ref"]),
                         (None, (3, pl.fnv1a(es)), None, (2, pl.fnv1a(copy))))
        out, left, _plain, _patched = pl.make_list([pl.Recipe().parse(body)], progs)
        self.assertEqual((len(out), sum(left.values())), (0, 1))  # a copy shader no container holds

    def test_flags_are_bbhosts(self):
        """Each flag of a record is a bit of its own, and the tool's are
        bbhost's (src/host/recipe_flags.h)."""
        src = (ROOT / "src" / "host" / "recipe_flags.h").read_text()
        flags = {n: 1 << int(bit) for n, bit in re.findall(r"constexpr std::uint32_t (k\w+) = 1u << (\d+);", src)}
        self.assertEqual(len(flags), src.count("constexpr"))
        self.assertEqual(len(set(flags.values())), len(flags))
        tool = {"kVertexInput": pl.HAS_VERTEX_INPUT, "kRelink": pl.RELINK, "kVsNamed": pl.VS_REF, "kPsNamed": pl.PS_REF, "kLsNamed": pl.LS_REF,
                "kHsNamed": pl.HS_REF, "kStorageLean": pl.STORAGE_LEAN, "kCompute": pl.COMPUTE_RECORD}
        self.assertEqual({n: flags[n] for n in tool}, tool)

    def test_storage_lean_record(self):
        """A storage lean variant's record holds its words in a manifest and
        names them in a list, its flag beside theirs in both."""
        vs, ps = struct.pack("<3I", 1, 2, 3), struct.pack("<2I", 7, 8)
        rc = recipe(12, 1, vs, ps)
        rc.flags |= pl.STORAGE_LEAN
        rc = pl.Recipe().parse(rc.body())
        self.assertEqual((rc.vs, rc.ps, rc.vs_ref), (vs, ps, None))
        out, left, _plain, _patched = pl.make_list([rc, recipe(13, 1, vs, ps)], {"0000aaaa": vs, "0000bbbb": ps})
        self.assertEqual((len(out), sum(left.values())), (2, 0))
        listed = [pl.Recipe().parse(o.body()) for o in out]
        self.assertEqual([(r.vs, bool(r.flags & pl.VS_REF), bool(r.flags & pl.STORAGE_LEAN)) for r in listed],
                         [(None, True, True), (None, True, False)])

    def test_versions_agree(self):
        """The record format pipeline_list.py writes is the one bbhost writes
        (render.cpp recipe_file::kVersion); the pinned list's is one both read."""
        src = (ROOT / "src" / "host" / "render.cpp").read_text()
        at = src.index("namespace recipe_file {")
        version = int(src[at:at + 400].split("kVersion = ")[1].split(";")[0])
        self.assertEqual(version, pl.VERSION)
        fetch = (ROOT / "tools" / "fetch_pipeline_list.sh").read_text()
        pinned = int(fetch.split("\nLIST_FORMAT=")[1].split("\n")[0])
        self.assertIn(pinned, pl.READS)


if __name__ == "__main__":
    unittest.main()
