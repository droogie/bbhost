#!/usr/bin/env python3
"""Publish releases that were left as drafts, together.

A tag made with tools/tag_release.sh --staged is built, signed and uploaded like
any other (.github/workflows/release.yml), but its release stays a draft, which
only the repository's own people see. Several can be made ready that way and
then go out within seconds:

    tools/publish_releases.py v0.2.42 v0.3.0 v0.3.1          looks them over, changes nothing
    tools/publish_releases.py --yes v0.2.42 v0.3.0 v0.3.1    publishes them, in this order

Only the last one becomes the repository's latest release, the one bbhost's
update notice and its download of the official plugins go by, and only that one
is announced in Discord (.github/workflows/announce-release.yml). The ones
before it are there to go back to.

Before the first is published every one is looked over: it is a draft, there is
one of it, its tag is on GitHub, its notes are there with no open place left in
them, and its files are all there and whole (SHA256SUMS against the digests
GitHub took of what it received).

Environment:
    GITHUB_REPOSITORY      owner/name (default droogie/bbhost)
    GH_TOKEN               a token of somebody who may write the repository's
                           releases. Not a workflow's own: what that publishes
                           starts no other workflow, so nothing is announced.
"""
import json
import os
import re
import sys
import urllib.error
import urllib.request

API = "https://api.github.com"
NEEDED = [r"bbhost-win-.*\.zip", r"bbhost-linux-.*\.tar\.gz", r"bbhost-steamdeck-.*\.tar\.gz",
          r"bbhost\.exe", r"bbhost", r"SHA256SUMS", r"SHA256SUMS\.sig"]


def call(method: str, path: str, data: dict | None = None, accept: str = "application/vnd.github+json") -> bytes:
    headers = {"Accept": accept, "User-Agent": "bbhost-publish", "X-GitHub-Api-Version": "2022-11-28",
               "Authorization": "Bearer " + os.environ.get("GH_TOKEN", "")}
    body = json.dumps(data).encode() if data is not None else None
    with urllib.request.urlopen(urllib.request.Request(API + path, data=body, headers=headers, method=method), timeout=60) as r:
        return r.read()


def version(tag: str) -> tuple[int, ...]:
    m = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", tag)
    if not m:
        raise ValueError(f"{tag} is not vX.Y.Z")
    return tuple(int(x) for x in m.groups())


def wrong_with(repo: str, rel: dict, get=call) -> list[str]:
    """What keeps this draft from being published; nothing when it is ready."""
    out = []
    if not rel.get("draft"):
        out.append("it is no draft: published already")
    if rel.get("prerelease"):
        out.append("it is marked as a pre-release")
    notes = rel.get("body") or ""
    if not notes.strip():
        out.append("it has no notes")
    for mark in ("[[", "DRAFT", "#NNN"):
        if mark in notes:
            out.append(f"its notes still hold {mark}")
    try:
        get("GET", f"/repos/{repo}/git/ref/tags/{rel['tag_name']}")
    except urllib.error.HTTPError as e:
        out.append(f"its tag is not on GitHub (HTTP {e.code})")
    assets = {a["name"]: a for a in rel.get("assets", [])}
    for pattern in NEEDED:
        if not any(re.fullmatch(pattern, name) for name in assets):
            out.append(f"no file {pattern}")
    out += [f"{name} has not arrived whole" for name, a in assets.items() if a.get("state") != "uploaded" or not a.get("size")]
    if "SHA256SUMS" in assets and not out:
        sums = {}
        text = get("GET", f"/repos/{repo}/releases/assets/{assets['SHA256SUMS']['id']}", accept="application/octet-stream").decode()
        for line in text.splitlines():
            digest, _, name = line.partition("  ")
            sums[name] = digest
        out += [f"SHA256SUMS lists {name}, which is not there" for name in sums if name not in assets]
        for name, a in assets.items():
            if name in ("SHA256SUMS", "SHA256SUMS.sig"):
                continue
            if name not in sums:
                out.append(f"SHA256SUMS does not list {name}")
            elif a.get("digest") and a["digest"] != "sha256:" + sums[name]:
                out.append(f"{name} is not the file SHA256SUMS lists")
    return out


def publish(repo: str, tags: list[str], really: bool, get=call) -> int:
    if not tags or sorted(set(tags), key=version) != tags:
        print("name each release once, the oldest first", file=sys.stderr)
        return 2
    latest = json.loads(get("GET", f"/repos/{repo}/releases/latest"))["tag_name"]
    if version(tags[0]) <= version(latest):
        print(f"{tags[0]} is not newer than {latest}, the latest release", file=sys.stderr)
        return 1
    every = json.loads(get("GET", f"/repos/{repo}/releases?per_page=100"))
    ready, bad = [], False
    for tag in tags:
        found = [r for r in every if r["tag_name"] == tag]
        wrong = [f"{len(found)} releases have this tag"] if len(found) != 1 else wrong_with(repo, found[0], get)
        if wrong:
            bad = True
            print(f"{tag}: NOT ready: " + "; ".join(wrong), file=sys.stderr)
        else:
            files = found[0]["assets"]
            print(f"{tag}: ready: {len(files)} files, {sum(a['size'] for a in files) / 1e6:.0f} MB, {len(found[0]['body'].split())} words of notes"
                  + (", becomes the latest release and is announced" if tag == tags[-1] else ", not announced"))
            ready.append(found[0])
    if bad:
        print("nothing published", file=sys.stderr)
        return 1
    if not really:
        print("nothing published: --yes does it")
        return 0
    for rel in ready:
        last = rel is ready[-1]
        got = json.loads(get("PATCH", f"/repos/{repo}/releases/{rel['id']}", {"draft": False, "make_latest": "true" if last else "false"}))
        if got.get("draft") is not False:
            print(f"{rel['tag_name']}: GitHub still calls it a draft: stopped here", file=sys.stderr)
            return 1
        print(f"{rel['tag_name']}: published {got.get('published_at', '')} {got.get('html_url', '')}")
    latest = json.loads(get("GET", f"/repos/{repo}/releases/latest"))["tag_name"]
    if latest != tags[-1]:
        print(f"WARNING: the latest release is {latest}, not {tags[-1]}", file=sys.stderr)
        return 1
    print(f"{latest} is the latest release now")
    return 0


def main() -> int:
    args = sys.argv[1:]
    really = "--yes" in args
    tags = [a for a in args if a != "--yes"]
    if not tags or any(not re.fullmatch(r"v\d+\.\d+\.\d+", t) for t in tags):
        print("usage: tools/publish_releases.py [--yes] vX.Y.Z ...", file=sys.stderr)
        return 2
    if not os.environ.get("GH_TOKEN"):
        print("GH_TOKEN is needed: drafts are shown to nobody else", file=sys.stderr)
        return 2
    return publish(os.environ.get("GITHUB_REPOSITORY", "droogie/bbhost"), tags, really)


if __name__ == "__main__":
    sys.exit(main())
