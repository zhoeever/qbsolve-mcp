"""Probe: for a given package it prints every RDEPEND/PDEPEND branch with its USE conditions (ACTIVE/not),
so one can see by hand who holds an atom and how ||-alternatives resolve."""
import json, sys, collections

I = json.load(open("/tmp/qbuse/idx.json")); P = I["pkgs"]
ns = {}
exec(open("/tmp/qbuse/model.py").read().split("def main(")[0], ns)
parse, pn_of = ns["parse"], ns["pn_of"]
BY = collections.defaultdict(list)
for pf, v in P.items():
    BY[v["key"]].append(pf)

def walk(nodes, chain, out, use):
    for n in nodes:
        if n[0] == "atom":
            a = pn_of(n[1])
            if a:
                out.append((a, tuple(chain)))
        elif n[0] == "group":
            walk(n[2], chain + [n[1] and n[1] + "(" ], out, use)
        elif n[0] == "cond":
            walk(n[3], chain + [("-" if n[2] else "+") + n[1]], out, use)

def show(key, atoms, extra_off=()):
    for pf in BY.get(key, []):
        rec = P[pf]; use = set(rec["use"]) - set(extra_off)
        raw = rec["raw"] or {}
        dep = " ".join(x for x in (raw.get("RDEPEND", ""), raw.get("PDEPEND", "")) if x)
        out = []
        walk(parse(dep), [], out, use)
        print(f"\n== {pf}  (USE flags: {len(use)})  off={list(extra_off)}")
        for a, ch in out:
            if atoms and not any(a == x or a.startswith(x) for x in atoms):
                continue
            act = all((c[0] != '-') == (c[1:] in use) for c in ch)
            print(f"   {'ACTIVE' if act else 'inactive':>10}  {a:34s} {' & '.join(ch) or '(unconditional)'}")

if __name__ == "__main__":
    show("app-emulation/qemu", ["sys-firmware", "app-crypt", "dev-libs/gmp", "net-libs", "sys-libs/pam"])
    show("media-libs/harfbuzz", ["dev-libs/icu", "media-libs"])
    show("dev-libs/libxml2", ["dev-libs/icu"])
    show("net-libs/nodejs", ["dev-libs/icu"])
    show("media-video/ffmpeg", ["media-libs/dav1d", "media-libs/libaom"])
    show("gnome-base/librsvg", ["media-libs/dav1d"])
    show("dev-qt/qtbase", ["dev-libs/icu", "media-libs/libjpeg", "media-libs/libpng", "x11-libs/libICE"])
    # what is left if only qemu_softmmu_targets_x86_64 is turned off
    show("app-emulation/qemu", ["sys-firmware"], extra_off=("pin-upstream-blobs",))
