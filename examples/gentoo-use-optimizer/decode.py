"""Stage 4: independent decoding and re-verification of the qb_solve solution.

  E(s)      is recomputed directly from h/edges,
  G_model = const_G - (E + C),
  G_true    is a direct enumeration of candidates by the RULE (all holders off AND forbid on),
            without aux linearization, with integer weights w = round(bytes/1024).
"""
import json, sys, random, collections

tag = sys.argv[1] if len(sys.argv) > 1 else "p5"
m = json.load(open(f"/tmp/qbuse/model_{tag}.json"))
inp = json.load(open(f"/tmp/qbuse/qb_in_{tag}.json"))
vars_, idx, aux = m["vars"], m["idx"], m["aux"]
cand, price, units = m["cand"], m["price"], m["units"]
const_G, C = m["const_G"], m["C"]
h, edges, n = inp["h"], inp["edges"], inp["n"]
FLAGS = [v for v in vars_ if not v.startswith("Y:")]
W = {a: round(c["bytes"] / units) for a, c in cand.items()}          # same rounding as in the model
B = {a: c["bytes"] for a, c in cand.items()}
KEEP = {v: price + m["add_cost"].get(v, 0) for v in FLAGS}           # penalty for turning a flag off

def energy(s):
    return sum(h[i] * s[i] for i in range(n)) + sum(w * s[i] * s[j] for i, j, w in edges)

def detached(x):
    return [a for a, c in cand.items()
            if all(x.get(v, 1) == 0 for v in c["holders"]) and all(x.get(v, 0) == 1 for v in c["forbid"])]

def g_true(x):
    off = [v for v in FLAGS if x[v] == 0]
    return sum(W[a] for a in detached(x)) - sum(KEEP[v] for v in off), off

def report(name, s, full=True):
    x = {v: (1 - b) // 2 for v, b in zip(vars_, s)}
    e = energy(s)
    g_model = const_G - (e + C)
    g_t, off = g_true(x)
    ybad = [a for a, j in aux.items() if x[f"Y:{a}"] != (1 if a in detached(x) else 0)]
    ok = abs(g_model - g_t) < 1e-9 and not ybad
    if full:
        print(f"\n### {name}")
        print(f"  E(s) recomputed by python = {e:.2f}   (did the solver report the same slot?)")
        print(f"  G_model = const_G-(E+C)    = {g_model:.2f} KiB units = {g_model*units/2**20:.2f} MiB-equiv net")
        print(f"  G_true  (by the rule)      = {g_t:.2f}   | discrepancy {abs(g_model-g_t):.2e}; aux y correct: {not ybad}")
        print(f"  flags turned off ({len(off)}): {', '.join(off)}")
        d = detached(x)
        print(f"  packages freed: {len(d)} = {sum(B[a] for a in d)/2**20:.2f} MiB of real bytes")
        for a in sorted(d, key=lambda a: -B[a]):
            print(f"     + {a:40s} {B[a]/2**20:8.2f} MiB  holders={cand[a]['holders']}")
    return dict(name=name, E=e, G_model=g_model, G_true=g_t, ok=ok, flags=off,
                freed=sorted(d, key=lambda a: -B[a]), freed_mib=sum(B[a] for a in d) / 2**20)

if len(sys.argv) > 2:
    sol = json.load(open(sys.argv[2]))
    out = {"best": report("qb_solve best (rank 1)", sol["best_solution"])}
    for i, alt in enumerate(sol.get("solutions", [])[1:5], start=2):
        out[f"rank{i}"] = report(f"qb_solve rank {i} (delta={alt['delta_vs_best']}, H={alt['distance_to_best']})",
                                 alt["solution"])
    ge = sol["greedy_energy"]
    print(f"\n### solver's greedy baseline: E={ge:.2f} -> net {(const_G-(ge+C))*units/2**20:.2f} MiB-equiv "
          f"(loss vs annealing {(sol['best_energy']-ge):.0f} units = {(ge-sol['best_energy'])*units/2**20:.2f} MiB-equiv)")
    json.dump(out, open(f"/tmp/qbuse/decoded_{tag}.json", "w"), indent=1, default=str)
else:
    random.seed(11)
    worst = 0.0
    for _ in range(20000):
        x = {v: random.randint(0, 1) for v in FLAGS}
        s = [1 - 2 * x[v] for v in FLAGS] + [1 - 2 * (1 if a in detached(x) else 0) for a in
                                             [k for k in aux]]
        worst = max(worst, abs((const_G - (energy(s) + C)) - g_true(x)[0]))
    print(f"QUBO <-> rule identity, 20000 random x (aux = AND values): max |diff| = {worst:.9f}")
