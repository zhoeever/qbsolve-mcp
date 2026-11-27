"""Stage 9: our own greedy descent (single-flip) over the same model - to explain
why annealing beats greedy: two-holder packages require PARALLEL switch-offs."""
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
print(f"greedy single-flip: {len(off)} flags, G = {g} KiB-equiv = {g*units/2**20:.2f} MiB-equiv, "
      f"freed {len(freed)} pkg = {sum(cand[a]['bytes'] for a in freed)/2**20:.2f} MiB")
for v, cur in trace:
    print(f"   + {v:44s} G={cur} ({cur*units/2**20:.2f} MiB-equiv)")
print("   flags:", sorted(off))
ex = json.load(open(f"/tmp/qbuse/exact_{tag}.json"))
print(f"\nEXACT optimum: G = {ex['G']} ({ex['G']*units/2**20:.2f} MiB-equiv), flags {len(ex['flags'])}")
print(f"   annealing/enumeration beats greedy by {ex['G']-g} KiB-equiv = {(ex['G']-g)*units/2**20:.2f} MiB-equiv "
      f"({100*(ex['G']-g)/g:.1f}%)")
missed = set(ex["flags"]) - off
print(f"   what greedy did not take: {sorted(missed)}")
for v in sorted(missed):
    gain_alone = G({v}) - 0
    partners = [a for a, c in cand.items() if v in c["holders"] and len(c["holders"]) > 1]
    print(f"      {v}: on its own +{gain_alone} KiB-equiv; takes part in multi-holder ones: {partners}")
