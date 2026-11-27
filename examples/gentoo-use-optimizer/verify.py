"""Stage 6: independent check of "will these packages really fall off".

The QUBO model was built from the DIRECT dependencies of the @world roots. Here we check the reverse
dependencies over the whole /var/db/pkg tree (701 packages): for every freed package
we look for who else requires it, and under which USE condition. If a requirer stays,
the release is spurious.
"""
import json, sys, collections, importlib.util

spec = importlib.util.spec_from_file_location("model", "/tmp/qbuse/model.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["model"] = mod
spec.loader.exec_module.__self__  # noop
import re

IDX = json.load(open("/tmp/qbuse/idx.json"))
PKGS = IDX["pkgs"]
BY_KEY = collections.defaultdict(list)
for pf, v in PKGS.items():
    BY_KEY[v["key"]].append(pf)
SYSTEM = set(IDX["system"])
WORLD = IDX["world"]
ex = json.load(open(f"/tmp/qbuse/exact_{sys.argv[1] if len(sys.argv)>1 else 'p5'}.json"))
FREED = [a for a, b in ex["freed"]]
FLAGS = {v: True for v in ex["flags"]}   # True = the flag we switch off

# reuse the parser from model.py
src = open("/tmp/qbuse/model.py").read()
ns = {}
exec(src.split("def main(")[0], ns)
parse, collect, pn_of = ns["parse"], ns["collect"], ns["pn_of"]

def required_atoms(key, extra_off=frozenset()):
    """atoms required by pkg key, with active USE (minus extra_off)."""
    out = collections.defaultdict(set)     # atom -> {conds}
    for pf in BY_KEY.get(key, []):
        rec = PKGS[pf]
        use = set(rec["use"]) - set(extra_off)
        raw = rec["raw"] or {}
        dep = " ".join(x for x in (raw.get("RDEPEND", ""), raw.get("PDEPEND", "")) if x)
        paths, forb, off = {}, {}, {}
        collect(parse(dep), frozenset(), use, paths, forb, off, 0)
        for a, ps in paths.items():
            out[a] |= {c for c in ps if not (c - use)}     # only fully active branches
    return out

rev = collections.defaultdict(list)
keys = sorted({v["key"] for v in PKGS.values()})
for k in keys:
    for a, conds in required_atoms(k).items():
        rev[a].append((k, sorted(conds)))

world_keys = {pn_of(a) for a in WORLD}
print(f"reverse index built over {len(keys)} installed packages; "
      f"root atoms in @world: {len(world_keys)}\n")
fake = []
for a in sorted(FREED, key=lambda a: -dict(ex["freed"])[a]):
    keepers = []
    for k, conds in rev.get(a, []):
        if k in FREED:
            continue                                   # it goes away as well
        off = [v.split("|")[1] for v, f in FLAGS.items() if f and v.split("|")[0] == k]
        # if the requirer is an @world root whose flag we switch off: the condition may have vanished
        live = [c for c in conds if c and not set(c) <= set(off)]
        uncond = [c for c in conds if not c]
        if uncond or live:
            keepers.append((k, "world" if k in world_keys else ("system" if k in SYSTEM else "other"),
                            uncond and "UNCONDITIONAL" or live))
    status = "CLEAN" if not keepers else "SPURIOUS RELEASE"
    if keepers:
        fake.append(a)
    print(f"{a:38s} {dict(ex['freed'])[a]/2**20:8.2f} MiB  {status}")
    for k, w, c in keepers:
        print(f"      held by: {k:34s} [{w}]  {c}")
print(f"\nof {len(FREED)} freed packages, ones with unconfirmed removal: {len(fake)} {fake}")
json.dump(dict(rev_check=dict((a, [list(map(str, k)) for k in []]) for a in FREED), fake=fake),
          open("/tmp/qbuse/verify.json", "w"), indent=1)
