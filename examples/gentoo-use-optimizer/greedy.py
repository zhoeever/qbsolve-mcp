"""Stage 9: собственный жадный спуск (single-flip) по той же модели - чтобы объяснить,
почему отжиг обгоняет greedy: двухдержательные пакеты требуют ПАРАЛЛЕЛЬНЫХ выключений."""
import json, collections, sys

tag = sys.argv[1] if len(sys.argv) > 1 else "v2"
m = json.load(open(f"/tmp/qbuse/model_{tag}.json"))
cand, price, units, add = m["cand"], m["price"], m["units"], m["add_cost"]
FLAGS = [v for v in m["vars"] if not v.startswith("Y:")]
W = {a: round(c["bytes"] / units) for a, c in cand.items()}
KEEP = {v: price + add.get(v, 0) for v in FLAGS}

def G(off):
    s = set(off)
    return sum(W[a] for a, c in cand.items()
               if set(c["holders"]) <= s and not (set(c["forbid"]) - s)) - sum(KEEP[v] for v in s)

def greedy():
    off, cur = set(), 0
    trace = []
    while True:
        best = None
        for v in FLAGS:
            if v in off:
                continue
            g = G(off | {v})
            if best is None or g > best[0]:
                best = (g, v)
        if best is None or best[0] <= cur:
            break
        cur, v = best
        off.add(v)
        trace.append((v, cur))
    return off, cur, trace

off, g, trace = greedy()
freed = [a for a, c in cand.items() if set(c["holders"]) <= off and not (set(c["forbid"]) - off)]
print(f"жадный single-flip: {len(off)} флагов, G = {g} KiB-экв = {g*units/2**20:.2f} MiB-экв, "
      f"освобождено {len(freed)} pkg = {sum(cand[a]['bytes'] for a in freed)/2**20:.2f} MiB")
for v, cur in trace:
    print(f"   + {v:44s} G={cur} ({cur*units/2**20:.2f} MiB-экв)")
print("   флаги:", sorted(off))
ex = json.load(open(f"/tmp/qbuse/exact_{tag}.json"))
print(f"\nТОЧНЫЙ оптимум: G = {ex['G']} ({ex['G']*units/2**20:.2f} MiB-экв), флагов {len(ex['flags'])}")
print(f"   отжиг/перебор выигрывает у greedy {ex['G']-g} KiB-экв = {(ex['G']-g)*units/2**20:.2f} MiB-экв "
      f"({100*(ex['G']-g)/g:.1f}%)")
missed = set(ex["flags"]) - off
print(f"   чего не взял greedy: {sorted(missed)}")
for v in sorted(missed):
    gain_alone = G({v}) - 0
    partners = [a for a, c in cand.items() if v in c["holders"] and len(c["holders"]) > 1]
    print(f"      {v}: в одиночку +{gain_alone} KiB-экв; участвует в многодержательных: {partners}")
