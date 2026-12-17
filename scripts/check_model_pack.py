#!/usr/bin/env python3
# Copyright 2026, The DisplayXR Project
# SPDX-License-Identifier: BSL-1.0
"""Validate a DisplayXR model-pack manifest (schema 2, discovery spec §5).

    check_model_pack.py [--allow-research] [--verify-store DIR] [--verify-blobs DIR] PACK...

Checks the schema, that every blob is identified by sha256 + size, that the
licence flags are an AND over each model and its dependencies, that the pack's
own `commercial` flag equals the AND over its models, that `defaults` name
existing models of the right task, and that no blob marked `prefetch` is
non-commercial (a signed installer must never pre-fetch one).

A model with a `local_build` block is built on the user's machine by a script in
this repository (a licence that forbids redistributing derivatives): it must name
the script and its version, pin the upstream parent by provenance.parent_sha256 +
parent_size, carry no url / auth and never be pre-fetched. A pack whose every
model is local_build may omit blobBaseUrl.

Without --allow-research a pack must be commercial-clean as a whole (the
default pack is). --verify-store checks a model store (blobs/<sha256> plus its
.ok stamp, size and hash); --verify-blobs checks a flat directory of
<sha256>.<format> files (what scripts/fetch_models.py writes).

Exit code 0 = valid, 1 = a check failed, 2 = usage.
"""

import argparse
import hashlib
import json
import os
import re
import sys

TASKS = {
    "depth-mono",
    "depth-video",
    "disparity-stereo",
    "views-mono",
    "views-from-depth",
    "splats-mono",
    "splats-stereo",
}
DEPTH_KINDS = {"metric", "metric-inverse", "affine-inverse", "affine-disparity", "affine", "stereo-disparity-px"}
# Licences that never permit commercial use: a model or dependency carrying one
# cannot be flagged commercial.
NON_COMMERCIAL = re.compile(r"(^|[-.])NC($|[-.])|NonCommercial|research", re.IGNORECASE)
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class Report:
    def __init__(self):
        self.errors = 0

    def fail(self, where, msg):
        self.errors += 1
        print(f"ERROR {where}: {msg}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def check_local_build(m, mw, pack_dir, rep):
    """A model the user builds locally from an upstream file (e.g. a research-only licence that
    forbids redistributing derivatives): no download source, a script in this repository, and
    the parent file pinned by hash."""
    lb = m["local_build"]
    if not isinstance(lb, dict):
        rep.fail(mw, "local_build must be an object")
        return
    script = lb.get("script")
    if not isinstance(script, str) or not script:
        rep.fail(mw, "local_build.script missing")
    elif not os.path.isfile(os.path.join(pack_dir, "..", script)):
        rep.fail(mw, f"local_build.script '{script}' is not a file in this repository")
    if not isinstance(lb.get("script_version"), str) or not lb["script_version"]:
        rep.fail(mw, "local_build.script_version missing")
    if not isinstance(lb.get("deterministic"), bool):
        rep.fail(mw, "local_build.deterministic must be true or false")
    if "url" in m or "auth" in m:
        rep.fail(mw, "a local_build model has no url or auth: it is never downloaded")
    if m.get("prefetch") is True:
        rep.fail(mw, "a local_build model cannot be pre-fetched")
    prov = m.get("provenance", {})
    if not SHA256.match(prov.get("parent_sha256") or ""):
        rep.fail(mw, "local_build needs provenance.parent_sha256 (the pinned upstream file)")
    if not isinstance(prov.get("parent_size"), int) or prov["parent_size"] <= 0:
        rep.fail(mw, "local_build needs provenance.parent_size")
    if not isinstance(prov.get("converter"), str) or not prov["converter"]:
        rep.fail(mw, "local_build needs provenance.converter (the script and its version)")
    if "tool" in lb:
        check_buildable(lb, mw, pack_dir, rep)


ID = re.compile(r"^[A-Za-z0-9._-]+$")


def check_buildable(lb, mw, pack_dir, rep):
    """A model the runtime builds itself with the signed model builder (the runtime's
    conversion-provider-discovery spec section 5.6.1; the runtime refuses the whole pack on any of these)."""
    if lb.get("deterministic") is not True:
        rep.fail(mw, "a buildable model needs local_build.deterministic true")
    for k in ("recipe", "variant"):
        if not ID.match(str(lb.get(k) or "")):
            rep.fail(mw, f"local_build.{k} missing or not [A-Za-z0-9._-]")
    tool = lb.get("tool")
    if not isinstance(tool, dict):
        rep.fail(mw, "local_build.tool must be an object")
        tool = {}
    if not ID.match(str(tool.get("id") or "")):
        rep.fail(mw, "local_build.tool.id missing or not [A-Za-z0-9._-]")
    if not isinstance(tool.get("catalog_id"), str) or not tool["catalog_id"]:
        rep.fail(mw, "local_build.tool.catalog_id missing")
    if not re.match(r"^\d+\.\d+\.\d+$", str(tool.get("min_version") or "")):
        rep.fail(mw, "local_build.tool.min_version must be X.Y.Z")
    if tool.get("signer") != "first-party":
        rep.fail(mw, "local_build.tool.signer must be first-party")
    sources = lb.get("sources")
    if not isinstance(sources, list) or not 1 <= len(sources) <= 2:
        rep.fail(mw, "local_build.sources must list 1 or 2 sources")
        sources = []
    for i, src in enumerate(sources):
        w = f"{mw} source[{i}]"
        if not ID.match(str(src.get("role") or "")):
            rep.fail(w, "role missing or not [A-Za-z0-9._-]")
        if not str(src.get("url") or "").startswith(("https://", "http://", "file://")):
            rep.fail(w, "url must be https / http / file")
        if src.get("auth") is not None and not str(src.get("url")).startswith("https://"):
            rep.fail(w, "auth needs an https url")
        if not SHA256.match(src.get("sha256") or ""):
            rep.fail(w, "sha256 missing")
        if not isinstance(src.get("size"), int) or src["size"] <= 0:
            rep.fail(w, "size missing")
        lic = src.get("license") or {}
        if not ID.match(str(lic.get("id") or "")):
            rep.fail(w, "license.id missing or not [A-Za-z0-9._-]")
        text = lic.get("text")
        if not isinstance(text, str) or not text or os.path.basename(text) != text or text in (".", ".."):
            rep.fail(w, "license.text must be a bare file name beside the pack")
        elif not SHA256.match(lic.get("text_sha256") or ""):
            rep.fail(w, "license.text_sha256 missing")
        else:
            try:
                with open(os.path.join(pack_dir, text), "rb") as f:
                    got = hashlib.sha256(f.read()).hexdigest()
            except OSError as e:
                rep.fail(w, f"license.text {text}: {e}")
            else:
                if got != lic["text_sha256"]:
                    rep.fail(w, f"license.text {text} hashes to {got}, not license.text_sha256")
    needs = lb.get("needs")
    if needs is not None and not (isinstance(needs, dict) and all(
            isinstance(needs.get(k), int) and needs[k] > 0 for k in ("ram_mb", "disk_mb"))):
        rep.fail(mw, "local_build.needs must carry ram_mb and disk_mb (positive integers)")


def check_pack(path, args, rep):
    try:
        with open(path, encoding="utf-8") as f:
            pack = json.load(f)
    except (OSError, ValueError) as e:
        rep.fail(path, f"cannot read: {e}")
        return []
    where = os.path.basename(path)
    if pack.get("schema") != 2:
        rep.fail(where, "schema must be 2")
    pid = pack.get("pack")
    if not isinstance(pid, str) or not pid or "/" in pid:
        rep.fail(where, "pack id missing or contains '/'")
    base = pack.get("blobBaseUrl")
    local_only = isinstance(pack.get("models"), list) and all(
        isinstance(m, dict) and "local_build" in m for m in pack["models"]
    )
    if base is None and local_only:
        pass  # every blob is built on the user's machine; nothing is ever downloaded
    elif not (isinstance(base, str) and (base.startswith("https://") or base.startswith("file://"))):
        rep.fail(where, "blobBaseUrl must be https:// (or file:// for tests); only a pack whose every model "
                 "is local_build may omit it")
    if "compat" in pack or "schema1" in pack:
        rep.fail(where, "schema 2 carries no schema-1 compatibility block")

    models = pack.get("models")
    if not isinstance(models, list) or not models:
        rep.fail(where, "models must be a non-empty list")
        return []
    names = {}
    blobs = []
    all_commercial = True
    prefetch_bytes = 0
    for m in models:
        name = m.get("name")
        mw = f"{where}:{name}"
        if not isinstance(name, str) or not name:
            rep.fail(where, "a model has no name")
            continue
        if name in names:
            rep.fail(mw, "duplicate model name")
        names[name] = m
        if not isinstance(m.get("version"), str) or not m["version"]:
            rep.fail(mw, "version missing")
        task = m.get("task", "")
        if task not in TASKS and not (isinstance(task, str) and task.startswith("aux:")):
            rep.fail(mw, f"unknown task '{task}'")
        io = m.get("io", {})
        if not isinstance(io.get("input"), dict) or not isinstance(io.get("output"), dict):
            rep.fail(mw, "io.input and io.output are required")
        else:
            res = io["input"].get("resolution", "")
            if not (re.match(r"^fixed-\d+x\d+$", res) or re.match(r"^dynamic-multiple-of-\d+$", res)):
                rep.fail(mw, f"io.input.resolution '{res}' is neither fixed-WxH nor dynamic-multiple-of-N")
            if task.startswith("depth") and io["output"].get("depth_kind") not in DEPTH_KINDS:
                rep.fail(mw, f"io.output.depth_kind '{io['output'].get('depth_kind')}' unknown")
        lic = m.get("license", {})
        spdx = lic.get("spdx")
        if not isinstance(spdx, str) or not spdx:
            rep.fail(mw, "license.spdx missing")
            spdx = ""
        commercial = lic.get("commercial")
        if not isinstance(commercial, bool):
            rep.fail(mw, "license.commercial must be true or false")
            commercial = False
        if commercial and NON_COMMERCIAL.search(spdx):
            rep.fail(mw, f"license.commercial is true but the licence is {spdx}")
        effective = commercial
        for dep in lic.get("dependencies", []):
            dc = dep.get("commercial")
            if not isinstance(dc, bool):
                rep.fail(mw, f"dependency '{dep.get('name')}' has no commercial flag")
                dc = False
            if dc and NON_COMMERCIAL.search(dep.get("spdx", "")):
                rep.fail(mw, f"dependency '{dep.get('name')}' is flagged commercial under {dep.get('spdx')}")
            effective = effective and dc
        all_commercial = all_commercial and effective
        prov = m.get("provenance", {})
        if not isinstance(prov.get("source_url"), str) or not prov["source_url"].startswith("https://"):
            rep.fail(mw, "provenance.source_url (https) is required")
        prefetch = m.get("prefetch") is True
        if "local_build" in m:
            check_local_build(m, mw, os.path.dirname(os.path.abspath(path)), rep)
        if prefetch and not effective:
            rep.fail(mw, "prefetch is set on a non-commercial model: a signed installer must never pre-fetch it")
        variants = m.get("variants")
        if not isinstance(variants, list) or not variants:
            rep.fail(mw, "no variants")
            continue
        vids = set()
        for v in variants:
            vid = v.get("id")
            if not isinstance(vid, str) or not vid or vid in vids:
                rep.fail(mw, f"variant id '{vid}' missing or duplicate")
            vids.add(vid)
            if not isinstance(v.get("ep"), list) or not v["ep"]:
                rep.fail(mw, f"variant {vid}: ep list missing")
            files = v.get("files", [])
            roles = [f.get("role") for f in files]
            if roles.count("model") != 1:
                rep.fail(mw, f"variant {vid}: exactly one file with role 'model' is required")
            for f in files:
                sha, size = f.get("sha256", ""), f.get("size")
                if not SHA256.match(sha or ""):
                    rep.fail(mw, f"variant {vid}: sha256 must be 64 lower-case hex characters")
                if not isinstance(size, int) or size <= 0:
                    rep.fail(mw, f"variant {vid}: size must be a positive integer")
                    size = 0
                fmt = f.get("format", "")
                if not re.match(r"^[a-z0-9]+$", fmt or ""):
                    rep.fail(mw, f"variant {vid}: format '{fmt}' invalid")
                blobs.append((sha, size, fmt, name, prefetch))
                if prefetch:
                    prefetch_bytes += size
    pc = pack.get("commercial")
    if not isinstance(pc, bool):
        rep.fail(where, "pack 'commercial' flag missing")
    elif pc != all_commercial:
        rep.fail(where, f"pack 'commercial' is {pc} but the AND over its models is {all_commercial}")
    if not args.allow_research and not all_commercial:
        rep.fail(where, "pack is not commercial-clean (pass --allow-research for a research pack)")

    defaults = pack.get("defaults")
    if not isinstance(defaults, dict) or not defaults:
        rep.fail(where, "defaults missing")
    else:
        for task, levels in defaults.items():
            # "<task>" or "<task>@<ep>": the default on one execution provider only.
            base, _, ep = task.partition("@")
            for q in ("low", "medium", "high"):
                ref = levels.get(q) if isinstance(levels, dict) else None
                if ref not in names:
                    rep.fail(where, f"defaults[{task}][{q}] = '{ref}' names no model")
                elif names[ref].get("task") != base:
                    rep.fail(where, f"defaults[{task}][{q}] = '{ref}' is a {names[ref].get('task')} model")
                elif ep and not any(ep in (v.get("ep") or []) for v in names[ref].get("variants") or []):
                    rep.fail(where, f"defaults[{task}][{q}] = '{ref}' has no {ep} variant")
    seen = {}
    for sha, size, fmt, name, _ in blobs:
        if sha in seen and seen[sha] != size:
            rep.fail(where, f"blob {sha} listed with two sizes")
        seen[sha] = size
    print(
        f"{where}: {len(models)} models, {len(seen)} blobs, commercial={all_commercial}, "
        f"prefetch {prefetch_bytes / 1e6:.1f} MB"
    )
    return blobs


def verify_blobs(blobs, directory, store, rep):
    for sha, size, fmt, name, _ in {b[0]: b for b in blobs}.values():
        if store:
            path = os.path.join(directory, "blobs", sha)
            if not os.path.isfile(path + ".ok"):
                rep.fail(name, f"{sha}: no .ok stamp in the store")
                continue
        else:
            path = os.path.join(directory, f"{sha}.{fmt}")
        if not os.path.isfile(path):
            rep.fail(name, f"{sha}: missing ({path})")
            continue
        if os.path.getsize(path) != size:
            rep.fail(name, f"{sha}: size {os.path.getsize(path)} != {size}")
            continue
        got = sha256_file(path)
        if got != sha:
            rep.fail(name, f"{sha}: content hashes to {got} (tampered or corrupt)")
        else:
            print(f"ok {name}: {sha} ({size} bytes)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("packs", nargs="+")
    ap.add_argument("--allow-research", action="store_true")
    ap.add_argument("--verify-store", metavar="DIR")
    ap.add_argument("--verify-blobs", metavar="DIR")
    args = ap.parse_args()
    rep = Report()
    for p in args.packs:
        blobs = check_pack(p, args, rep)
        if args.verify_store:
            verify_blobs(blobs, args.verify_store, True, rep)
        if args.verify_blobs:
            verify_blobs(blobs, args.verify_blobs, False, rep)
    print("OK" if rep.errors == 0 else f"FAILED: {rep.errors} error(s)")
    return 0 if rep.errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
