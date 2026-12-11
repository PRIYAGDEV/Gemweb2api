#!/usr/bin/env python3
"""Tests for tools/build_release.py (offline, scratch folders only).

Windows:      python test_release.py
Linux/macOS:  python3 test_release.py

Builds fake project trees in a temp folder -- including a config.json,
data/ with cookies, caches, logs and a planted long cookie value --
and checks that none of it can reach a release zip, that the zip is
deterministic and single-rooted, and that the real project tree both
passes the secret scan and ships its required files. Fake secret
values are assembled at runtime so this file itself never contains a
string the scanner would flag.
"""
import importlib.util
import os
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "build_release", os.path.join(ROOT, "tools", "build_release.py"))
br = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(br)

PASS = []


def check(name, ok, detail=""):
    PASS.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name
          + ((" -- " + str(detail)) if detail and not ok else ""))
    return ok


def write(root, rel, content=b"x\n"):
    path = os.path.join(root, *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if isinstance(content, str):
        content = content.encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(content)
    return path


def fake_tree(root):
    write(root, "gemini_web2api_extended.py",
          '__version__ = "9.9.9"\nprint("hi")\n')
    write(root, "README.md", "# Fake\nCookie looks like SID=...; SAPISID=...\n"
          "Default key sk-gemini, Authorization: Bearer sk-gemini\n")
    write(root, "config.example.json", '{"port": 8081}\n')
    write(root, "run.bat", "@echo off\r\npython gemini_web2api_extended.py\r\n")
    write(root, "run.sh", "#!/bin/sh\nexec python3 gemini_web2api_extended.py\n")
    write(root, "test_smoke.py", 'FAKE = "SID=a; SAPISID=secretone"\n')
    write(root, "extension/manifest.json", '{"name": "x"}\n')
    write(root, "extension/popup.js", "console.log(1);\n")
    write(root, "extension/icons/icon16.png", b"\x89PNG\r\n\x1a\nfake")
    write(root, "skills/web-fetch/SKILL.md", "---\nname: web-fetch\n---\n")
    write(root, "examples/curl.md", "curl localhost:8081\n")
    write(root, "scripts/helper.py", "x = 1\n")
    write(root, "tools/build_release.py", "x = 1\n")
    write(root, ".github/workflows/ci.yml", "name: CI\n")
    write(root, ".env.example", "GEMINI_WEB2API_API_KEYS=\n")
    # Everything below must never ship.
    write(root, "config.json", '{"admin_key": "local"}\n')
    write(root, "data/accounts.json", '{"cookies": "local"}\n')
    write(root, "data/admin_key", "local\n")
    write(root, "data/requests.db", b"SQLite format 3\x00")
    write(root, "cookie.txt", "local\n")
    write(root, ".env", "SECRET=local\n")
    write(root, ".env.local", "SECRET=local\n")
    write(root, "__pycache__/x.pyc", b"\x00\x01")
    write(root, "server.log", "local\n")
    write(root, "Gemweb2api-1.0.0.zip", b"PK\x03\x04")
    write(root, "mystery.bin", b"\x00\x01\x02")
    write(root, "notes-private.txt", "stray root txt must not ship\n")
    write(root, "settings.json", "{}\n")
    write(root, "doctor.bat", "@echo off\r\n")
    write(root, "extension/icons/evil.exe", b"MZ")
    write(root, "examples/config.json", '{"admin_key": "local"}\n')
    write(root, "examples/data/keys.json", "{}\n")
    write(root, "skills/x/__pycache__/y.pyc", b"\x00")
    return root


def main():
    tmp = tempfile.mkdtemp(prefix="gw2a-release-")
    root = fake_tree(os.path.join(tmp, "proj"))
    os.makedirs(root, exist_ok=True)

    check("version detected from server", br.detect_version(root) == "9.9.9")
    check("v prefix stripped", br.normalise_version("v2.0.0") == "2.0.0")
    for bad in ("../evil", "2.0.0/x", "", "a b"):
        try:
            br.normalise_version(bad)
            check("unsafe version %r rejected" % bad, False)
        except ValueError:
            check("unsafe version %r rejected" % bad, True)

    included, skipped = br.collect_files(root)
    for wanted in ("gemini_web2api_extended.py", "README.md",
                   "config.example.json", "run.bat", "run.sh",
                   "extension/icons/icon16.png", "extension/popup.js",
                   "skills/web-fetch/SKILL.md", "examples/curl.md",
                   "scripts/helper.py", ".github/workflows/ci.yml", "doctor.bat",
                   ".env.example"):
        check("ships %s" % wanted, wanted in included, included)
    forbidden = ("config.json", "data/", "cookie.txt", ".env\n", ".pyc",
                 ".log", ".zip", ".bin", ".exe", "admin_key", "keys.json",
                 "notes-private.txt", "settings.json", ".db")
    leaked = [r for r in included
              if any(f.strip() in r for f in forbidden)
              and r != ".env.example"]
    check("no local state / caches / binaries ship", not leaked, leaked)
    check("skipped files are reported, not silent",
          any("config.json" in s for s in skipped), skipped)

    zip1, files1, _s, sha1 = br.build(root, "9.9.9", os.path.join(tmp, "a"))
    zip2, _f, _s, sha2 = br.build(root, "9.9.9", os.path.join(tmp, "b"))
    check("zip named Gemweb2api-<version>.zip",
          os.path.basename(zip1) == "Gemweb2api-9.9.9.zip", zip1)
    check("rebuild is byte-identical", sha1 == sha2, (sha1, sha2))
    with zipfile.ZipFile(zip1) as zf:
        names = zf.namelist()
        check("single Gemweb2api/ top folder",
              all(n.startswith("Gemweb2api/") for n in names), names)
        check("entries sorted", names == sorted(names))
        check("run.bat bytes untouched (CRLF kept)",
              b"\r\n" in zf.read("Gemweb2api/run.bat"))
        check("icon shipped as binary",
              zf.read("Gemweb2api/extension/icons/icon16.png")
              .startswith(b"\x89PNG"))
        modes = {i.filename: (i.external_attr >> 16) & 0o777
                 for i in zf.infolist()}
        check("run.sh executable, rest 0644",
              modes["Gemweb2api/run.sh"] == 0o755
              and modes["Gemweb2api/README.md"] == 0o644, modes)
    explicit, _f, _s, _h = br.build(
        root, "9.9.9", os.path.join(tmp, "custom-name.zip"))
    check("--output file path honoured",
          os.path.basename(explicit) == "custom-name.zip")

    # Secret scan: real-looking values abort, fakes/placeholders pass.
    check("fakes and placeholders pass the scan",
          br.scan_for_secrets(root, included) == [])
    planted = {
        "google-cookie-value": "SAPISID=" + "Ab3dEf6h" * 5,
        "gw2a-generated-key": "gw2a-admin-" + "xY9_-aB3" * 4,
        "github-token": "ghp_" + "A1b2C3d4" * 5,
        "google-api-key": "AIza" + "A1b2C3d4_-" * 4,
        "private-key": "-----BEGIN " + "PRIVATE KEY-----",
    }
    for pattern_name, value in planted.items():
        write(root, "examples/leak.md", "oops " + value + "\n")
        hits = br.scan_for_secrets(root, ["examples/leak.md"])
        check("scan catches %s" % pattern_name,
              any(h[2] == pattern_name for h in hits), hits)
        check("scan never returns the %s value" % pattern_name,
              value not in repr(hits))
    try:
        br.build(root, "9.9.9", os.path.join(tmp, "c"))
        check("build aborts on a planted secret", False)
    except SystemExit:
        check("build aborts on a planted secret", True)
    os.unlink(os.path.join(root, "examples", "leak.md"))

    missing = os.path.join(tmp, "empty")
    os.makedirs(missing)
    try:
        br.build(missing, "1.0.0", os.path.join(tmp, "d"))
        check("build aborts when required files are missing", False)
    except SystemExit:
        check("build aborts when required files are missing", True)

    # The real tree: required files ship, local state does not, and the
    # scan is clean (this is what CI / the release workflow rely on).
    real, _skipped = br.collect_files(ROOT)
    check("real tree ships required files",
          all(f in real for f in br.REQUIRED_FILES), real)
    check("real tree ships no data/ or config.json",
          not any(r.startswith("data/") or r.endswith("config.json")
                  and r != "config.example.json" for r in real), real)
    check("real tree passes the secret scan",
          br.scan_for_secrets(ROOT, real) == [],
          br.scan_for_secrets(ROOT, real))
    binaries = [r for r in real
                if os.path.splitext(r)[1].lower() not in br.TEXT_EXTENSIONS
                and os.path.basename(r) not in
                ("Dockerfile", "LICENSE", "NOTICE", ".gitignore",
                 ".dockerignore", ".env.example")]
    check("only binaries in the real zip are extension icons",
          all(r.startswith("extension/icons/") and r.endswith(".png")
              for r in binaries), binaries)

    print("\n%d/%d release checks passed" % (sum(PASS), len(PASS)))
    return 0 if all(PASS) else 1


if __name__ == "__main__":
    sys.exit(main())
