"""Stage 6: независимая проверка «а правда ли эти пакеты отвалятся».

Модель QUBO строилась по ПРЯМЫМ зависимостям корней @world. Проверяем обратные
зависимости по всему дереву /var/db/pkg (701 пакет): для каждого освобождённого пакета
ищем, кто его ещё требует, и при каком USE-условии. Если требующий остаётся —
освобождение ложное.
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
FLAGS = {v: True for v in ex["flags"]}   # True = флаг гасим

# переиспользуем парсер из model.py
src = open("/tmp/qbuse/model.py").read()
ns = {}
exec(src.split("def main(")[0], ns)
parse, collect, pn_of = ns["parse"], ns["collect"], ns["pn_of"]

def required_atoms(key, extra_off=frozenset()):
    """атомы, которые требует pkg key, с активными USE (минус extra_off)."""
    out = collections.defaultdict(set)     # atom -> {conds}
    for pf in BY_KEY.get(key, []):
        rec = PKGS[pf]
        use = set(rec["use"]) - set(extra_off)
        raw = rec["raw"] or {}
        dep = " ".join(x for x in (raw.get("RDEPEND", ""), raw.get("PDEPEND", "")) if x)
        paths, forb, off = {}, {}, {}
        collect(parse(dep), frozenset(), use, paths, forb, off, 0)
        for a, ps in paths.items():
            out[a] |= {c for c in ps if not (c - use)}     # только полностью активные ветки
    return out

rev = collections.defaultdict(list)
keys = sorted({v["key"] for v in PKGS.values()})
for k in keys:
    for a, conds in required_atoms(k).items():
        rev[a].append((k, sorted(conds)))

world_keys = {pn_of(a) for a in WORLD}
print(f"обратный индекс построен по {len(keys)} установленным пакетам; "
      f"root-атомов в @world: {len(world_keys)}\n")
fake = []
for a in sorted(FREED, key=lambda a: -dict(ex["freed"])[a]):
    keepers = []
    for k, conds in rev.get(a, []):
        if k in FREED:
            continue                                   # сам тоже уходит
        off = [v.split("|")[1] for v, f in FLAGS.items() if f and v.split("|")[0] == k]
        # если требующий — корень @world, у которого мы гасим флаг: условие могло исчезнуть
        live = [c for c in conds if c and not set(c) <= set(off)]
        uncond = [c for c in conds if not c]
        if uncond or live:
            keepers.append((k, "world" if k in world_keys else ("system" if k in SYSTEM else "other"),
                            uncond and "БЕЗУСЛОВНО" or live))
    status = "ЧИСТО" if not keepers else "ЛОЖНОЕ ОСВОБОЖДЕНИЕ"
    if keepers:
        fake.append(a)
    print(f"{a:38s} {dict(ex['freed'])[a]/2**20:8.2f} MiB  {status}")
    for k, w, c in keepers:
        print(f"      держит: {k:34s} [{w}]  {c}")
print(f"\nиз {len(FREED)} освобождённых пакеты с неподтверждённым удалением: {len(fake)} {fake}")
json.dump(dict(rev_check=dict((a, [list(map(str, k)) for k in []]) for a in FREED), fake=fake),
          open("/tmp/qbuse/verify.json", "w"), indent=1)
