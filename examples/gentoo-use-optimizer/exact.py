"""Stage 5: ТОЧНОЕ решение модели перебором по связным компонентам графа факторов.

Модель распадается на независимые подзадачи: флаг участвует только в тех кандидатах,
где он указан держателем/forbid. Для каждой компоненты из k флагов полный перебор 2^k.
Это доказательство оптимальности (в пределах модели), а не эвристика.
"""
import json, itertools, collections, sys

tag = sys.argv[1] if len(sys.argv) > 1 else "p5"
m = json.load(open(f"/tmp/qbuse/model_{tag}.json"))
cand, price, units = m["cand"], m["price"], m["units"]
FLAGS = [v for v in m["vars"] if not v.startswith("Y:")]
W = {a: round(c["bytes"] / units) for a, c in cand.items()}
KEEP = {v: price + m["add_cost"].get(v, 0) for v in FLAGS}

parent = {v: v for v in FLAGS}
def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]; a = parent[a]
    return a
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb: parent[ra] = rb

holders = collections.defaultdict(list)
for a, c in cand.items():
    vs = c["holders"] + c["forbid"]
    for v in vs[1:]:
        union(vs[0], v)
    holders[find(vs[0]) if vs else None].append(a)

comps = collections.defaultdict(list)
for v in FLAGS:
    comps[find(v)].append(v)

best_total = 0
choices = {}
detail = []
for root, flags in comps.items():
    cs = holders.get(root, [])
    local = [a for a in cs if set(cand[a]["holders"]) | set(cand[a]["forbid"]) <= set(flags)]
    assert len(local) == len(cs), "фактор вышел за компоненту"
    if not local:
        continue
    best = (0, ())
    for k in range(len(flags) + 1):
        for off in itertools.combinations(flags, k):
            s = set(off)
            g = sum(W[a] for a in local
                    if set(cand[a]["holders"]) <= s and not (set(cand[a]["forbid"]) - s)) \
                - sum(KEEP[v] for v in off)
            if g > best[0] or (g == best[0] and len(off) < len(best[1])):
                best = (g, off)
    best_total += best[0]
    choices.update({v: False for v in best[1]})
    detail.append((sorted(best[1]), best[0], len(flags)))

freed = [a for a, c in cand.items()
         if all(choices.get(v, True) is False for v in c["holders"])
         and all(choices.get(v, True) is True for v in c["forbid"])]
print(f"компонент с факторами: {len(detail)} | всего флагов в них: {sum(d[2] for d in detail)}")
for off, g, k in sorted(detail, key=lambda d: -d[1]):
    print(f"  k={k:2d} -> выключить {off}: +{g} KiB-экв ({g*units/2**20:+.2f} MiB)")
print(f"\nТОЧНЫЙ максимум модели (перебором) G = {best_total} KiB-экв = {best_total*units/2**20:.2f} MiB-экв net")
print(f"  флаги ввыкл: {sorted(choices)}")
print(f"  освобождено: {len(freed)} пакетов = {sum(cand[a]['bytes'] for a in freed)/2**20:.2f} MiB")
json.dump(dict(G=best_total, flags=sorted(choices), freed=[[a, cand[a]["bytes"]] for a in freed]),
          open(f"/tmp/qbuse/exact_{tag}.json", "w"), indent=1)
