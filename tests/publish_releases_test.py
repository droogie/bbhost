#!/usr/bin/env python3
"""tools/publish_releases.py and tools/announce_release.py on a pretend GitHub: several drafts go out in order, only the
last as the latest release and only that one announced, and nothing goes out while one of them is not ready."""
import copy
import hashlib
import importlib.util
import io
import json
import os
import re
import sys
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(TOOLS, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


publish_releases, announce_release = load("publish_releases"), load("announce_release")


class GitHub:
    """The five calls the tool makes, on releases held here. A release that is published carries the flag GitHub keeps."""

    def __init__(self, drafts):
        self.tags = {"v0.2.41"} | set(drafts)
        self.releases = [{"id": 1, "tag_name": "v0.2.41", "draft": False, "prerelease": False, "body": "old", "assets": []}]
        self.latest = "v0.2.41"
        self.sums, self.patches, self.refuse = {}, [], None
        for n, tag in enumerate(drafts):
            v = tag
            names = [f"bbhost-win-{v}.zip", f"bbhost-linux-{v}.tar.gz", f"bbhost-steamdeck-{v}.tar.gz", "bbhost.exe", "bbhost",
                     "bbhost-plugin-quake-linux.so"]
            digest = {name: hashlib.sha256((tag + name).encode()).hexdigest() for name in names}
            assets = [{"id": 1000 * (n + 1) + k, "name": name, "state": "uploaded", "size": 10, "digest": "sha256:" + digest[name]}
                      for k, name in enumerate(names)]
            assets += [{"id": 1000 * (n + 1) + 90, "name": "SHA256SUMS", "state": "uploaded", "size": 9, "digest": None},
                       {"id": 1000 * (n + 1) + 91, "name": "SHA256SUMS.sig", "state": "uploaded", "size": 64, "digest": None}]
            self.sums[1000 * (n + 1) + 90] = "".join(f"{digest[name]}  {name}\n" for name in names)
            self.releases.insert(0, {"id": 10 + n, "tag_name": tag, "draft": True, "prerelease": False, "body": f"notes of {tag}",
                                     "assets": assets})

    def find(self, tag):
        return next(r for r in self.releases if r["tag_name"] == tag)

    def __call__(self, method, path, data=None, accept=""):
        path = path.removeprefix("/repos/o/r")
        if method == "GET" and path == "/releases/latest":
            return json.dumps(self.find(self.latest)).encode()
        if method == "GET" and path == "/releases?per_page=100":
            return json.dumps(self.releases).encode()
        if method == "GET" and (m := re.fullmatch(r"/git/ref/tags/(.*)", path)):
            if m[1] not in self.tags:
                raise urllib.error.HTTPError(path, 404, "Not Found", None, None)
            return b"{}"
        if method == "GET" and (m := re.fullmatch(r"/releases/assets/(\d+)", path)) and accept == "application/octet-stream":
            return self.sums[int(m[1])].encode()
        if method == "PATCH" and (m := re.fullmatch(r"/releases/(\d+)", path)):
            rel = next(r for r in self.releases if r["id"] == int(m[1]))
            if rel["tag_name"] == self.refuse:
                return json.dumps(rel).encode()
            self.patches.append((rel["tag_name"], data))
            rel["draft"] = data["draft"]
            if data["make_latest"] == "true":
                self.latest = rel["tag_name"]
            return json.dumps(rel).encode()
        raise AssertionError((method, path, data))


THREE = ["v0.2.42", "v0.3.0", "v0.3.1"]


def run(hub, tags, really):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = publish_releases.publish("o/r", list(tags), really, hub)
    return rc, out.getvalue(), err.getvalue()


class Publish(unittest.TestCase):
    def test_three_go_out_and_the_last_is_the_latest(self):
        hub = GitHub(THREE)
        rc, out, err = run(hub, THREE, True)
        self.assertEqual((rc, err), (0, ""))
        self.assertEqual(hub.patches, [("v0.2.42", {"draft": False, "make_latest": "false"}), ("v0.3.0", {"draft": False, "make_latest": "false"}),
                                       ("v0.3.1", {"draft": False, "make_latest": "true"})])
        self.assertEqual(hub.latest, "v0.3.1")
        self.assertIn("v0.3.1 is the latest release now", out)

    def test_without_yes_nothing_changes(self):
        hub = GitHub(THREE)
        before = copy.deepcopy(hub.releases)
        rc, out, _ = run(hub, THREE, False)
        self.assertEqual((rc, hub.patches, hub.releases, hub.latest), (0, [], before, "v0.2.41"))
        self.assertEqual(out.count(": ready: 8 files"), 3)
        self.assertEqual(out.count("is announced"), 1)

    def test_one_that_is_not_ready_holds_all(self):
        def broken(change):
            hub = GitHub(THREE)
            change(hub, hub.find("v0.3.0"))
            rc, _, err = run(hub, THREE, True)
            self.assertEqual((rc, hub.patches), (1, []), err)
            self.assertIn("v0.3.0: NOT ready", err)
            return err

        def drop(name):
            return lambda hub, rel: rel["assets"].remove(next(a for a in rel["assets"] if re.fullmatch(name, a["name"])))

        for name in publish_releases.NEEDED:
            self.assertIn("no file " + name, broken(drop(name)))
        self.assertIn("which is not there", broken(drop("bbhost-plugin-quake-linux.so")))
        self.assertIn("no draft", broken(lambda hub, rel: rel.update(draft=False)))
        self.assertIn("pre-release", broken(lambda hub, rel: rel.update(prerelease=True)))
        self.assertIn("no notes", broken(lambda hub, rel: rel.update(body=" \n")))
        self.assertIn("[[", broken(lambda hub, rel: rel.update(body="faster ([[#PR]])")))
        self.assertIn("tag is not on GitHub", broken(lambda hub, rel: hub.tags.remove("v0.3.0")))
        self.assertIn("not arrived whole", broken(lambda hub, rel: rel["assets"][0].update(state="starter")))
        self.assertIn("is not the file SHA256SUMS lists", broken(lambda hub, rel: rel["assets"][3].update(digest="sha256:0")))
        self.assertIn("does not list extra", broken(lambda hub, rel: rel["assets"].append(dict(rel["assets"][3], name="extra"))))
        self.assertIn("2 releases", broken(lambda hub, rel: hub.releases.append(dict(rel, id=77))))

    def test_order_and_age(self):
        for tags in (["v0.3.0", "v0.2.42"], ["v0.3.0", "v0.3.0"], []):
            hub = GitHub(THREE)
            self.assertEqual((run(hub, tags, True)[0], hub.patches), (2, []))
        hub = GitHub(["v0.2.40"])
        self.assertEqual((run(hub, ["v0.2.40"], True)[0], hub.patches), (1, []))
        hub = GitHub(["v0.2.9", "v0.2.10"])
        hub.latest = "v0.2.8"
        hub.releases.append(dict(hub.find("v0.2.41"), tag_name="v0.2.8"))
        self.assertEqual(run(hub, ["v0.2.9", "v0.2.10"], True)[0], 0)

    def test_a_refusal_stops_there(self):
        hub = GitHub(THREE)
        hub.refuse = "v0.3.0"
        rc, _, err = run(hub, THREE, True)
        self.assertEqual((rc, [t for t, _ in hub.patches], hub.latest), (1, ["v0.2.42"], "v0.2.41"))
        self.assertIn("stopped here", err)


class Announce(unittest.TestCase):
    def post(self, hub, tag, **env):
        def github(path):
            path = path.removeprefix("/repos/o/r")
            tag_of = path.removeprefix("/releases/tags/")
            rel = hub.find(hub.latest) if path == "/releases/latest" else hub.find(tag_of)
            return dict(rel, html_url="https://github.com/o/r/releases/tag/" + rel["tag_name"],
                        assets=[dict(a, browser_download_url="https://github.com/o/r/" + a["name"]) for a in rel["assets"]])

        was, argv, github_was = dict(os.environ), sys.argv, announce_release.github
        out = io.StringIO()
        try:
            os.environ.update({"GITHUB_REPOSITORY": "o/r", "DRY_RUN": "1", "DISCORD_ROLE_ID": "7", **env})
            sys.argv, announce_release.github = ["announce_release.py", tag], github
            with redirect_stdout(out):
                self.assertEqual(announce_release.main(), 0)
        finally:
            os.environ.clear()
            os.environ.update(was)
            sys.argv, announce_release.github = argv, github_was
        return out.getvalue()

    def test_only_the_latest_of_several(self):
        hub = GitHub(THREE)
        self.assertEqual(run(hub, THREE, True)[0], 0)
        for tag in THREE[:2]:
            self.assertIn("v0.3.1 is the latest release, this one is not announced", self.post(hub, tag, ONLY_LATEST="1"))
        self.assertIn("bbhost v0.3.1 is out", self.post(hub, "v0.3.1", ONLY_LATEST="1"))
        self.assertIn("bbhost v0.3.0 is out", self.post(hub, "v0.3.0", ONLY_LATEST=""))  # by hand: whichever is named


if __name__ == "__main__":
    unittest.main()
