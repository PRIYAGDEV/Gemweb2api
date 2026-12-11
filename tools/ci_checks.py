#!/usr/bin/env python3
"""Cross-platform static checks for CI (and for a quick local sanity run).

Windows:      python tools\\ci_checks.py
Linux/macOS:  python3 tools/ci_checks.py

Stdlib only, no network, no Gemini account needed. One script instead
of shell one-liners so the exact same checks run on windows-latest,
ubuntu-latest and macos-latest (PowerShell and bash disagree on
quoting, globs and `find`).

Checks:
  * every .py file in the project compiles (py_compile, bytecode to a
    temp folder so the tree stays clean);
  * every .json file parses (config.example.json, extension manifest,
    client/example configs, ...);
  * every .js file passes `node --check` when node is on PATH
    (GitHub runners have it; locally it is skipped with a note);
  * workflow YAML has no tab indentation (the classic YAML break;
    a full YAML parse needs a third-party parser, so it is not done
    here -- GitHub itself validates the workflow when it runs).

Local state is never inspected: .git, data/, caches, dist/ and
config.json are skipped, so this is safe to run in a working folder
that holds real accounts.

With --optional-tests it also runs test_tools.py and test_release.py
when they exist (each with this same Python), so CI covers them the
moment they land without a workflow edit. test_smoke.py is run as its
own CI step for a clearer log.
"""

import argparse
import json
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile

SKIP_DIRS = {".git", "data", "__pycache__", ".pytest_cache",
             ".mypy_cache", ".ruff_cache", ".tox", ".venv", "venv",
             "node_modules", "dist", "build", "logs"}
SKIP_FILES = {"config.json", "accounts.json", "keys.json", "cookies.json"}
OPTIONAL_TESTS = ("test_tools.py", "test_release.py")


def project_files(root):
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            if name in SKIP_FILES:
                continue
            full = os.path.join(dirpath, name)
            found.append((os.path.relpath(full, root).replace(os.sep, "/"),
                          full))
    return sorted(found)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Static CI checks: compile Python, parse JSON, "
                    "syntax-check JS. Stdlib only, no network.")
    parser.add_argument("--root", default=None,
                        help="project root (default: the folder above tools/)")
    parser.add_argument("--optional-tests", action="store_true",
                        help="also run test_tools.py / test_release.py "
                             "if present")
    args = parser.parse_args(argv)
    root = os.path.abspath(args.root) if args.root else os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))
    files = project_files(root)
    failures = []

    python_files = [(r, f) for r, f in files if r.lower().endswith(".py")]
    with tempfile.TemporaryDirectory(prefix="gw2a-ci-") as tmp:
        for index, (rel, full) in enumerate(python_files):
            try:
                py_compile.compile(
                    full, cfile=os.path.join(tmp, "%d.pyc" % index),
                    doraise=True)
            except py_compile.PyCompileError as exc:
                failures.append("py_compile %s: %s" % (rel, exc.msg.strip()))
    print("Python: %d file(s) compiled" % len(python_files))

    json_files = [(r, f) for r, f in files if r.lower().endswith(".json")]
    for rel, full in json_files:
        try:
            with open(full, "r", encoding="utf-8") as fh:
                json.load(fh)
        except (ValueError, UnicodeDecodeError) as exc:
            failures.append("JSON %s: %s" % (rel, exc))
    print("JSON: %d file(s) parsed" % len(json_files))

    js_files = [(r, f) for r, f in files
                if r.lower().endswith((".js", ".mjs"))]
    node = shutil.which("node")
    if js_files and node:
        for rel, full in js_files:
            proc = subprocess.run([node, "--check", full],
                                  capture_output=True, text=True)
            if proc.returncode != 0:
                failures.append("node --check %s: %s"
                                % (rel, (proc.stderr or proc.stdout).strip()))
        print("JavaScript: %d file(s) checked with node" % len(js_files))
    elif js_files:
        print("JavaScript: %d file(s) skipped (node not on PATH)"
              % len(js_files))

    yaml_files = [(r, f) for r, f in files
                  if r.lower().endswith((".yml", ".yaml"))]
    for rel, full in yaml_files:
        with open(full, "r", encoding="utf-8", errors="replace") as fh:
            for number, line in enumerate(fh, 1):
                if line[:len(line) - len(line.lstrip())].count("\t"):
                    failures.append("YAML %s line %d: tab indentation"
                                    % (rel, number))
    print("YAML: %d file(s) checked for tab indentation" % len(yaml_files))

    if args.optional_tests:
        for name in OPTIONAL_TESTS:
            path = os.path.join(root, name)
            if not os.path.isfile(path):
                print("Optional test %s: not present, skipped" % name)
                continue
            print("Optional test %s: running" % name, flush=True)
            proc = subprocess.run([sys.executable, path], cwd=root)
            if proc.returncode != 0:
                failures.append("%s exited %d" % (name, proc.returncode))

    if failures:
        print("\n%d check(s) FAILED:" % len(failures))
        for failure in failures:
            print("  FAIL %s" % failure)
        return 1
    print("All static checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
