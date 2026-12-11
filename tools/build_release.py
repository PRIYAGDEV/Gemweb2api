#!/usr/bin/env python3
"""Build a clean, safe release zip for Gemweb2api. Stdlib only.

Windows first:
    python tools\\build_release.py
    python tools\\build_release.py --version 2.0.0 --output dist
    python tools\\build_release.py --version v2.0.0 --output C:\\tmp\\Gemweb2api-2.0.0.zip

Linux / macOS:
    python3 tools/build_release.py --list-only

Safety model (allowlist first, denylist always wins):
  * Only known project files at the root (code, launchers, docs and
    named project files -- a stray .json/.txt/.ini never ships) and
    known project folders
    (.github, clients, docs, examples, extension, scripts, skills,
    tools) are considered, and inside those folders only known text
    extensions -- plus extension/icons/*.png, the one intentional
    binary. Anything unrecognised is left out and reported, never
    silently shipped.
  * config.json, data/, cookie/account/key files, .env files,
    databases, logs, caches, .git and old zips are excluded wherever
    they appear.
  * Every included text file is scanned for obvious real secrets
    (long Google cookie values, generated gw2a keys, GitHub/AWS/
    Google/OpenAI-style tokens, private keys). A hit aborts the
    build; only the file, line and pattern name are printed, never
    the matched value. Short fakes in tests and placeholders such
    as "SID=..." or the documented default "sk-gemini" do not match.
  * Symlinks are never followed into the zip.

The zip is deterministic-ish: entries are sorted, timestamps come
from SOURCE_DATE_EPOCH if set (otherwise a fixed 1980-01-01), and
permissions are normalised (.sh executable, everything else 0644),
so rebuilding the same tree gives the same SHA-256. File bytes are
copied as-is (no line-ending rewriting, so run.bat stays intact).
Everything sits under a single top-level Gemweb2api/ folder, and a
<zip>.sha256 checksum file is written next to the zip.

Note: the GitHub snapshot push used for this project is text-only,
so extension icons may be absent from the repo. This builder
includes them when present and does not fail when they are not.
"""

import argparse
import hashlib
import os
import re
import sys
import time
import zipfile

TOP_FOLDER = "Gemweb2api"

# Root files that may ship. Anything else at the root is left out.
ROOT_FILES = {
    "gemini_web2api_extended.py",
    "capture_cookies.py",
    "test_smoke.py",
    "test_tools.py",
    "test_release.py",
    "README.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "LICENSE",
    "LICENSE.md",
    "LICENSE.txt",
    "NOTICE",
    "config.example.json",
    ".env.example",
    ".gitignore",
    ".dockerignore",
    ".gitattributes",
    ".editorconfig",
    "Dockerfile",
    "docker-compose.yml",
    "docker-compose.yaml",
    "run.bat",
    "run.sh",
    "run.ps1",
    "setup.bat",
    "setup.sh",
    "setup.ps1",
    "install.bat",
    "install.sh",
    "start.bat",
    "start.sh",
    "requirements.txt",
    "pyproject.toml",
}

# Root files also ship by extension, so new launchers (doctor.bat,
# update.bat, ...), modules, tests and docs need no edit here. .json,
# .txt, .ini and .cfg are deliberately NOT in this set: config.example.json
# and requirements.txt ship by name above, anything else that shape at
# the root is far more likely to be local state than project code.
ROOT_EXTENSIONS = {".py", ".bat", ".cmd", ".sh", ".ps1", ".md",
                   ".toml", ".yml", ".yaml"}

REQUIRED_FILES = ("gemini_web2api_extended.py", "README.md",
                  "config.example.json")

# Folders that may ship (walked recursively, subject to the rules below).
INCLUDE_DIRS = (".github", "clients", "docs", "examples", "extension",
                "scripts", "skills", "tools")

TEXT_EXTENSIONS = {
    ".py", ".md", ".txt", ".json", ".js", ".mjs", ".ts", ".html",
    ".htm", ".css", ".svg", ".yml", ".yaml", ".toml", ".cfg", ".ini",
    ".bat", ".cmd", ".sh", ".ps1", ".example", ".gitignore",
    ".dockerignore",
}

# Directory names excluded at any depth.
EXCLUDE_DIRS = {
    ".git", "data", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".tox", ".venv", "venv", "node_modules", "dist",
    "build", ".idea", ".vscode", "logs", "tmp", ".tmp",
}

# File names excluded at any depth (local state and credentials).
EXCLUDE_NAMES = {
    "config.json", "accounts.json", "keys.json", "admin_key",
    "admin_key.txt", "cookie.txt", "cookies.txt", "cookie.json",
    "cookies.json", "requests.db", "secrets.json", "secrets.txt",
    "credentials.json", "id_rsa", "id_ed25519", ".netrc", ".env",
    "Thumbs.db", ".DS_Store", "desktop.ini",
}

EXCLUDE_EXTENSIONS = {
    ".pyc", ".pyo", ".db", ".sqlite", ".sqlite3", ".log", ".zip",
    ".tar", ".gz", ".7z", ".pem", ".key", ".p12", ".pfx", ".exe",
    ".dll", ".so", ".dylib", ".bak", ".orig", ".swp", ".tmp",
    ".sha256",
}

# Obvious-secret patterns: (name, regex). Thresholds are set so the
# short fake cookies in the tests ("SAPISID=secretone"), doc
# placeholders ("SID=...") and the documented default key
# "sk-gemini" never match, while real values (Google cookies and
# generated gw2a keys are far longer) always do.
SECRET_PATTERNS = (
    ("google-cookie-value", re.compile(
        r"\b(?:SID|HSID|SSID|APISID|SAPISID|NID|SIDCC|"
        r"__Secure-1PSID|__Secure-3PSID|__Secure-1PAPISID|"
        r"__Secure-3PAPISID|__Secure-1PSIDCC|__Secure-3PSIDCC|"
        r"__Secure-1PSIDTS|__Secure-3PSIDTS)"
        r"=[A-Za-z0-9_./+=-]{20,}")),
    ("gw2a-generated-key", re.compile(r"\bgw2a-(?:admin-)?[A-Za-z0-9_-]{24,}")),
    ("github-token", re.compile(
        r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}"
        r"|\bgithub_pat_[A-Za-z0-9_]{30,}")),
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}")),
    ("openai-style-key", re.compile(
        r"\bsk-(?:proj|ant|live)-[A-Za-z0-9_-]{20,}"
        r"|\bsk-[A-Za-z0-9]{32,}")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("private-key", re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----")),
    ("long-bearer-token", re.compile(
        r"\bBearer\s+[A-Za-z0-9_=-]{40,}")),
)

VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")


def _is_excluded_name(name):
    lower = name.lower()
    if name in EXCLUDE_NAMES or lower in EXCLUDE_NAMES:
        return True
    if lower.startswith(".env.") and lower != ".env.example":
        return True
    if lower.startswith("admin_key") or lower.startswith("secrets."):
        return True
    if os.path.splitext(lower)[1] in EXCLUDE_EXTENSIONS:
        return True
    return False


def _allowed_in_dir(rel_posix, name):
    """True if a file inside an included folder may ship."""
    if _is_excluded_name(name):
        return False
    lower = name.lower()
    # The one intentional binary: browser-extension icons.
    if rel_posix.startswith("extension/icons/") and lower.endswith(".png"):
        return True
    if name in (".env.example", ".gitignore", ".dockerignore",
                "Dockerfile", "LICENSE", "NOTICE", "Makefile"):
        return True
    return os.path.splitext(lower)[1] in TEXT_EXTENSIONS


def collect_files(root):
    """Return (included, skipped) as sorted posix relative paths."""
    included, skipped = [], []
    for name in sorted(os.listdir(root)):
        full = os.path.join(root, name)
        if os.path.islink(full):
            skipped.append(name + " (symlink)")
        elif os.path.isfile(full):
            if (name in ROOT_FILES
                    or os.path.splitext(name.lower())[1] in ROOT_EXTENSIONS) \
                    and not _is_excluded_name(name):
                included.append(name)
            else:
                skipped.append(name)
    for folder in INCLUDE_DIRS:
        base = os.path.join(root, folder)
        if not os.path.isdir(base) or os.path.islink(base):
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in EXCLUDE_DIRS
                and not os.path.islink(os.path.join(dirpath, d)))
            for name in sorted(filenames):
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, root).replace(os.sep, "/")
                if os.path.islink(full):
                    skipped.append(rel + " (symlink)")
                elif _allowed_in_dir(rel, name):
                    included.append(rel)
                else:
                    skipped.append(rel)
    return sorted(set(included)), sorted(set(skipped))


def scan_for_secrets(root, rel_paths):
    """Return [(rel, line_number, pattern_name)] -- never the values."""
    hits = []
    for rel in rel_paths:
        if rel.lower().endswith(".png"):
            continue
        with open(os.path.join(root, *rel.split("/")), "rb") as fh:
            text = fh.read().decode("utf-8", "replace")
        for number, line in enumerate(text.splitlines(), 1):
            for pattern_name, pattern in SECRET_PATTERNS:
                if pattern.search(line):
                    hits.append((rel, number, pattern_name))
    return hits


def detect_version(root):
    path = os.path.join(root, "gemini_web2api_extended.py")
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            match = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']',
                              fh.read(), re.MULTILINE)
    except OSError:
        match = None
    return match.group(1) if match else "0.0.0"


def normalise_version(version):
    version = (version or "").strip()
    if version[:1] in ("v", "V") and len(version) > 1 and version[1].isdigit():
        version = version[1:]
    if not VERSION_RE.match(version) or ".." in version:
        raise ValueError("unsafe version string: %r" % version)
    return version


def _zip_timestamp():
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch:
        try:
            stamp = time.gmtime(int(epoch))
            if stamp.tm_year >= 1980:
                return stamp[:6]
        except (ValueError, OverflowError, OSError):
            pass
    return (1980, 1, 1, 0, 0, 0)


def build(root, version, output):
    """Build the zip. Returns (zip_path, included, skipped, sha256)."""
    included, skipped = collect_files(root)
    missing = [f for f in REQUIRED_FILES if f not in included]
    if missing:
        raise SystemExit("ERROR: required file(s) missing from %s: %s"
                         % (root, ", ".join(missing)))
    hits = scan_for_secrets(root, included)
    if hits:
        for rel, number, pattern_name in hits:
            print("ERROR: possible secret (%s) in %s line %d "
                  "(value not shown)" % (pattern_name, rel, number),
                  file=sys.stderr)
        raise SystemExit("ERROR: release aborted -- remove the secret(s) "
                         "above (rotate them if they were real) and retry.")

    filename = "%s-%s.zip" % (TOP_FOLDER, version)
    if output and output.lower().endswith(".zip"):
        zip_path = output
    else:
        zip_path = os.path.join(output or os.path.join(root, "dist"), filename)
    zip_path = os.path.abspath(zip_path)
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)

    stamp = _zip_timestamp()
    tmp_path = zip_path + ".part"
    with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED,
                         compresslevel=9) as zf:
        for rel in included:
            info = zipfile.ZipInfo(TOP_FOLDER + "/" + rel, date_time=stamp)
            info.compress_type = zipfile.ZIP_DEFLATED
            mode = 0o755 if rel.lower().endswith(".sh") else 0o644
            info.external_attr = mode << 16
            info.create_system = 3  # unix attrs, harmless on Windows
            with open(os.path.join(root, *rel.split("/")), "rb") as fh:
                zf.writestr(info, fh.read())
    os.replace(tmp_path, zip_path)

    digest = hashlib.sha256()
    with open(zip_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return zip_path, included, skipped, digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build a clean Gemweb2api release zip (stdlib only).")
    parser.add_argument("--version", default=None,
                        help="e.g. 2.0.0 or v2.0.0 (default: __version__ "
                             "from gemini_web2api_extended.py)")
    parser.add_argument("--output", default=None,
                        help="zip file path, or a folder to put "
                             "Gemweb2api-<version>.zip in (default: dist/)")
    parser.add_argument("--root", default=None,
                        help="project root (default: the folder above tools/)")
    parser.add_argument("--list-only", action="store_true",
                        help="print what would ship / be skipped, build nothing")
    parser.add_argument("--print-version", action="store_true",
                        help="print the detected version and exit")
    parser.add_argument("--no-checksum", action="store_true",
                        help="do not write the .sha256 file")
    args = parser.parse_args(argv)

    root = os.path.abspath(args.root) if args.root else os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))
    try:
        version = normalise_version(args.version or detect_version(root))
    except ValueError as exc:
        raise SystemExit("ERROR: %s" % exc)
    if args.print_version:
        print(version)
        return 0

    if args.list_only:
        included, skipped = collect_files(root)
        hits = scan_for_secrets(root, included)
        zip_path = sha = None
    else:
        zip_path, included, skipped, sha = build(root, version, args.output)
        hits = []

    print("Gemweb2api %s -- %d file(s) %s:"
          % (version, len(included),
             "would ship" if args.list_only else "in the zip"))
    for rel in included:
        print("  %s/%s" % (TOP_FOLDER, rel))
    if skipped:
        print("Left out (%d, not on the allowlist or excluded):" % len(skipped))
        for rel in skipped:
            print("  %s" % rel)
    if hits:
        for rel, number, pattern_name in hits:
            print("ERROR: possible secret (%s) in %s line %d "
                  "(value not shown)" % (pattern_name, rel, number),
                  file=sys.stderr)
        return 1
    if zip_path:
        print("Zip:    %s (%d bytes)" % (zip_path, os.path.getsize(zip_path)))
        print("SHA256: %s" % sha)
        if not args.no_checksum:
            with open(zip_path + ".sha256", "w", encoding="utf-8",
                      newline="\n") as fh:
                fh.write("%s  %s\n" % (sha, os.path.basename(zip_path)))
            print("Checksum file: %s.sha256" % zip_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
