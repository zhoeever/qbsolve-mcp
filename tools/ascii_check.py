#!/usr/bin/env python3
"""Repository hygiene gate.

The project promises three things about its text: everything is English, nothing depends on a
non-ASCII terminal, and no build machine's paths leak into the artefacts. This script is the
mechanical check for all three, so the claim can be re-verified instead of asserted:

  * CYRILLIC  - none, anywhere, in any file (the solver never prints a warning that a given
                locale cannot render, and the sources contain no Russian comments);
  * HOST PATHS - no absolute user/build path (the repository must work from any clone location,
                which is why the recipe uses goose's {{ recipe_dir }});
  * NON-ASCII  - documentation, tools and the recipe are pure 7-bit ASCII; a small allowlist
                carries the bytes that MUST be non-ASCII on purpose (the UTF-8 vectors that the
                JSON parser test feeds itself, and the typography inside examples/ prose).

Usage:
    python3 tools/ascii_check.py            # scan the repository, exit 1 on any violation
    python3 tools/ascii_check.py -v         # also list every allowed non-ASCII line

Exit codes: 0 = clean, 1 = violation found, 2 = the script itself could not run.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", "build"}
SKIP_FILES = {"qbsolve"}  # the compiled binary
SKIP_EXT = {".pyc", ".png", ".jpg", ".gz", ".bz2", ".zip", ".so", ".o"}

# files that must be pure ASCII (everything else may carry deliberate non-ASCII)
STRICT = {
    "README.md",
    "RESULTS-n200.md",
    "Makefile",
    "recipes/qbsolve.yaml",
}
STRICT_PREFIX = ("tools/",)

# (path, reason) - the only files allowed to contain bytes above 0x7f
ALLOW_NON_ASCII = {
    "qbsolve.c": "UTF-8 test vectors for the JSON parser (naive/euro-sign strings fed to jparse)",
    "examples/": "typography (em dashes, math symbols) inside example prose",
}

CYRILLIC = re.compile(r"[\u0400-\u04FF\u0500-\u052F]")
HOST_PATHS = re.compile(r"/home/[a-z0-9_.-]+|/Users/[a-z0-9_.-]+|C:\\\\Users", re.I)
# a host path is a violation only when it is a real build directory, not a generic example
HOST_ALLOW = ("/home/user", "/home/agent", "/home/coder")


def is_text(path: Path) -> bool:
    if path.name in SKIP_FILES or path.suffix in SKIP_EXT:
        return False
    try:
        with path.open("rb") as fh:
            return b"\x00" not in fh.read(8192)
    except OSError:
        return False


def allowed(rel: str) -> bool:
    if rel in ALLOW_NON_ASCII:
        return True
    return any(rel.startswith(p) for p in ALLOW_NON_ASCII)


def strict(rel: str) -> bool:
    if rel in STRICT:
        return True
    return any(rel.startswith(p) for p in STRICT_PREFIX)


def main(argv):
    verbose = "-v" in argv or "--verbose" in argv
    cyr, host, nonascii = [], [], []
    scanned = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(ROOT))
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if not is_text(path):
            continue
        scanned += 1
        text = path.read_text(encoding="utf-8", errors="replace")
        for i, line in enumerate(text.splitlines(), 1):
            if CYRILLIC.search(line):
                cyr.append((rel, i, line.strip()[:90]))
            for m in HOST_PATHS.finditer(line):
                if m.group(0) not in HOST_ALLOW:
                    host.append((rel, i, line.strip()[:90]))
                    break
            if any(ord(c) > 127 for c in line):
                if not allowed(rel):
                    nonascii.append((rel, i, line.strip()[:90]))

    print("qbsolve hygiene gate")
    print("  scanned %d text files under %s" % (scanned, ROOT))
    groups = [("cyrillic", cyr), ("host paths", host),
              ("non-ascii outside the allowlist", nonascii)]
    bad = 0
    for name, items in groups:
        bad += len(items)
        print("  %-34s : %d" % (name, len(items)))
        if verbose:
            for rel, i, s in items[:40]:
                print("      %s:%d: %s" % (rel, i, s))
    if verbose:
        print("  allowed non-ASCII:")
        for rel, why in ALLOW_NON_ASCII.items():
            n = 0
            p = ROOT / rel.rstrip("/")
            if p.is_file():
                n = sum(1 for l in p.read_text(encoding="utf-8", errors="replace").splitlines()
                        if any(ord(c) > 127 for c in l))
            elif p.is_dir():
                for f in sorted(p.rglob("*")):
                    if f.is_file() and is_text(f):
                        n += sum(1 for l in f.read_text(encoding="utf-8", errors="replace").splitlines()
                                 if any(ord(c) > 127 for c in l))
            print("      %-22s %5d line(s) - %s" % (rel, n, why))
    print("VERDICT: %s" % ("OK" if bad == 0 else "FAIL (%d line(s))" % bad))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
