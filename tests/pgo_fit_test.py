#!/usr/bin/env python3
"""Tests for tools/pgo_fit.py on a profile in LLVM's text form and on the
warnings Clang writes for functions a profile no longer fits."""
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import pgo_fit  # noqa: E402


def record(name, values, fingerprint=1):
    return "%s\n# Func Hash:\n%d\n# Num Counters:\n%d\n# Counter Values:\n%s\n" % (
        name, fingerprint, len(values), "\n".join(str(v) for v in values))


# A value profile's lines follow the counters in the same record.
VALUES = "# Num Value Kinds:\n1\n# ValueKind = IPVK_IndirectCallTarget:\n0\n# NumValueSites:\n1\n1\n_Z4hot1v:77777\n"
PROFILE = "# IR level Instrumentation Flag\n:ir\n" + "\n".join([
    record("_Z4hot1v", [500, 100]) + VALUES,
    record("@SRC@/src/host/a.cpp;_ZL5localv", [300]),
    record("@SRC@/src/host/b.cpp;_ZL5localv", [90]),
    record("_Z5twicev", [4], 11),  # the same function as two recordings had it
    record("_Z5twicev", [6], 12),
    record("_Z5neverv", [0]),
]) + "\n"


def warning(source, name):
    return ("warning: %s: function control flow change detected (hash mismatch) %s Hash = 12 up to 34 count discarded "
            "[-Wbackend-plugin]\n" % (source, name))


def run(log, *args, github=False):
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "build.log").write_text("[1/2] Building\n" + log)
        (Path(d) / "bbhost.proftext").write_text(PROFILE)
        out = io.StringIO()
        argv, there = sys.argv, os.environ.pop("GITHUB_ACTIONS", None)
        sys.argv = ["pgo_fit.py", str(Path(d) / "build.log"), str(Path(d) / "bbhost.proftext"), *args]
        if github:
            os.environ["GITHUB_ACTIONS"] = "true"
        try:
            with redirect_stdout(out):
                rc = pgo_fit.main()
        finally:
            sys.argv = argv
            os.environ.pop("GITHUB_ACTIONS", None)
            if there is not None:
                os.environ["GITHUB_ACTIONS"] = there
        return rc, out.getvalue()


class PgoFitTest(unittest.TestCase):
    def test_counters_only(self):
        self.assertEqual(pgo_fit.counts(PROFILE), {
            "_Z4hot1v": 600, "src/host/a.cpp;_ZL5localv": 300, "src/host/b.cpp;_ZL5localv": 90, "_Z5twicev": 10, "_Z5neverv": 0})

    def test_nothing_dropped(self):
        rc, out = run("")
        self.assertEqual(rc, 0)
        self.assertIn("0 of the profile's 5 functions", out)
        self.assertNotIn("record the profile again", out)

    def test_a_function_is_counted_once(self):
        # An inline function's warning comes from every source that has it.
        rc, out = run(warning("/w/src/host/a.cpp", "_Z4hot1v") + warning("/w/src/host/b.cpp", "_Z4hot1v"))
        self.assertEqual(rc, 0)
        self.assertIn("1 of the profile's 5 functions", out)
        self.assertIn("60.0% of what it counted", out)
        self.assertIn("hot1()", out.replace("_Z4hot1v", "hot1()"))
        self.assertIn("pgo_fit: 60.0% of the PGO profile bbhost.proftext no longer fits the code", out)

    def test_a_local_function_by_its_file(self):
        _, out = run(warning("/w/src/host/b.cpp", "_ZL5localv"))
        self.assertIn("1 of the profile's 5 functions", out)
        self.assertIn("9.0% of what it counted", out)
        _, out = run(warning("D:\\w\\src\\host\\a.cpp", "_ZL5localv"))
        self.assertIn("30.0% of what it counted", out)

    def test_the_tests_and_the_tools_are_left_out(self):
        def built(target, source, *names):
            return "[7/9] Building CXX object CMakeFiles/%s.dir/%s.o\n" % (target, source) + "".join(
                warning("/w/" + source, name) for name in names)
        # A stand-in in the test's own source, and the source it shares with bbhost built before that.
        _, out = run(built("a_test", "src/host/a.cpp", "_Z5twicev") + built("a_test", "tests/a_test.cpp", "_Z4hot1v") +
                     built("a_tool", "tools/a_tool.cpp", "_Z4hot1v") + built("bbhost", "src/host/b.cpp", "_ZL5localv"))
        self.assertIn("1 of the profile's 5 functions", out)
        self.assertIn("9.0% of what it counted", out)
        # A link after a test's object is not the test's.
        _, out = run(built("a_test", "tests/a_test.cpp") + "[8/9] Linking CXX executable bbhost\n" + warning("/w/src/host/a.cpp", "_Z4hot1v"))
        self.assertIn("60.0% of what it counted", out)

    def test_the_share_that_warns(self):
        log = warning("/w/src/host/a.cpp", "_Z5twicev") + warning("/w/src/host/a.cpp", "_Z5neverv")
        _, out = run(log)
        self.assertIn("2 of the profile's 5 functions", out)
        self.assertIn("1.0% of what it counted", out)
        self.assertNotIn("record the profile again", out)
        self.assertNotIn("0.0%  ", out)  # one that never ran is not named
        _, out = run(log, "--warn", "1", github=True)
        self.assertIn("::warning::1.0% of the PGO profile", out)

    def test_functions_the_profile_does_not_hold(self):
        _, out = run(warning("/w/src/host/a.cpp", "_Z3newv"))
        self.assertIn("0 of the profile's 5 functions", out)


if __name__ == "__main__":
    unittest.main()
