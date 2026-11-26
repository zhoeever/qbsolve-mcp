"""Stage 7: независимая симуляция depclean (замыкание keep-множества) для заданного
набора выключенных USE-флагов. Полностью отделено от QUBO-модели: берёт RDEPEND/PDEPEND
всех установленных пакетов и считает, что реально отвалятся.

rem(p) <=> ни один остающийся пакет его не требует. Учитываем транзитивность:
если r держит p, а r сам остаётся -> p остаётся.
С ||-группами консервативно: считаем, что r требует КАЖДОГО альтернативного атома
(то есть оценка снизу — реальный выигрыш может быть чуть больше).
"""
import json, sys, collections

S_ARG = sys.argv[1:]                       # ["pkg|flag", ...]
I = json.load(open("/tmp/qbuse/idx.json")); P = I["pkgs"]
ns = {}
exec(open("/tmp/qbuse/model.py").read().split("def main(")[0], ns)
parse, collect, pn_of = ns["parse"], ns["collect"], ns["pn_of"]

BY = collections.defaultdict(list)
for pf, v in P.items():
    BY[v["key"]].append(pf)
KEYS = sorted(BY)
SYSTEM = set(I["system"])
WORLD = {pn_of(a) for a in I["world"]}
OFF = collections.defaultdict(set)
for spec in S_ARG:
    k, f = spec.split("|")
    OFF[k].add(f)

def use_of(key):
    pf = BY[key][0]
    return set(P[pf]["use"]) - OFF.get(key, set())

def requires_map(key):
    """{d: [conds]} - какие атомы требует key при своём (изменённом) USE."""
    out = collections.defaultdict(list)
    for pf in BY[key]:
        rec = P[pf]
        use = set(rec["use"]) - OFF.get(key, set())
        raw = rec["raw"] or {}
        dep = " ".join(x for x in (raw.get("RDEPEND", ""), raw.get("PDEPEND", "")) if x)
        paths, forb, off = {}, {}, {}
        collect(parse(dep), frozenset(), use, paths, forb, off, 0)
        for a, ps in paths.items():
            for c in ps:
                if all((f in use) for f in c):          # ветка активна
                    out[a].append(c)
    return out

REQ = {k: requires_map(k) for k in KEYS}

keep = set(SYSTEM) | set(WORLD)
changed = True
while changed:
    changed = False
    for r in list(keep):
        for d in REQ.get(r, {}):
            if d in BY and d not in keep:
                keep.add(d); changed = True
removable = [k for k in KEYS if k not in keep]
b = lambda k: max((P[pf]["bytes"] for pf in BY[k]), default=0)
tot = sum(b(k) for k in removable)
print(f"выключено флагов: {len(S_ARG)} | keep={len(keep)} | отвалятся: {len(removable)} пакетов "
      f"= {tot/2**20:.2f} MiB")
for k in sorted(removable, key=lambda k: -b(k))[:25]:
    print(f"   - {k:40s} {b(k)/2**20:8.2f} MiB")
json.dump(dict(flags=S_ARG, n_removable=len(removable), bytes=tot,
               removable=sorted(removable, key=lambda k: -b(k))),
          open("/tmp/qbuse/sim_out.json", "w"), indent=1)
