#!/usr/bin/env python3
"""Replace typographic / mathematical non-ASCII with ASCII in the prose files.

Not a general transliterator: it is written for this repository's docs and comments. Superscript
runs become ^{...} so that 10^7 stays 10^7 rather than 107. Cyrillic is not touched here because
there is none (tools/... or grep -P '[\\x{0400}-\\x{04FF}]' is the Cyrillic gate).
"""
import re
import sys
from pathlib import Path

SUP = {"\u2070": "0", "\u00b9": "1", "\u00b2": "2", "\u00b3": "3", "\u2074": "4", "\u2075": "5",
       "\u2076": "6", "\u2077": "7", "\u2078": "8", "\u2079": "9"}
PLAIN = {
    "\u2014": "-", "\u2013": "-", "\u2212": "-", "\u2010": "-",
    "\u03a3": "sum", "\u2208": "in", "\u00b1": "+/-", "\u2248": "~", "\u2264": "<=",
    "\u2265": ">=", "\u00d7": "x", "\u00b7": "*", "\u2192": "->", "\u21d2": "=>",
    "\u27fa": "<=>", "\u2026": "...", "\u2273": ">~", "\u2030": "per mille",
    "\u0394": "D", "\u00ef": "i", "\u00e9": "e", "\u2713": "[ok]",
}


def sup_run(m):
    return "^{" + "".join(SUP[c] for c in m.group(0)) + "}"


def fix(text):
    text = re.sub("[" + "".join(SUP) + "]{1,3}", sup_run, text)
    return "".join(PLAIN.get(c, c) for c in text)


changed = []
for arg in sys.argv[1:]:
    p = Path(arg)
    s = p.read_text(encoding="utf-8")
    d = fix(s)
    if d != s:
        p.write_text(d, encoding="utf-8")
        changed.append(arg)
    left = sorted({c for c in d if ord(c) > 127})
    print("%s: %s, %d non-ascii chars left %s" % (arg, "rewritten" if d != s else "unchanged",
                                                  len(left), "".join(left) if left else ""))
print("changed:", changed)
