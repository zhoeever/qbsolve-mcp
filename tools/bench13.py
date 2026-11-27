#!/usr/bin/env python3
"""Comparative benchmark of the four qbsolve 1.3 engines on provable `gen` instances.

Every number in RESULTS-n200.md comes from this script. It calls the solver binary
(rebuilt by `make` in the repository root) through --json, so it measures exactly what an
agent measures.

Why two tables. A "round" is not the same amount of work for the four engines:

  * pt / sa  : one round = one sweep = n attempted single-spin flips per replica;
  * tabu     : one round = one full-neighbourhood scan (n deltaE evaluations) + one move;
  * sb       : one round = one complete continuous trajectory, i.e. ~4000 integration
               steps, each touching every spin and every coupling.

On K200 that is a factor of about 1000 between a PT sweep and an SB trajectory, so an
"equal rounds" table would compare a marathon against a sprint. Instead:

  A. equal wall-clock  (budget_ms, rounds = 0): what a user actually experiences;
  B. equal work        (rounds > 0, fixed seed): bit-reproducible, used to prove
     determinism and to compare engines at a matched number of *spin updates*.

The work column (spin_updates) is the honest normaliser and is reported for both modes.

Usage:  python3 tools/bench13.py [--quick]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "qbsolve"

ALGOS = ["pt", "sa", "sb", "tabu"]

# n = 200, K200 in both cases (dense: 19900 couplings; sparse: 398 edges)
INSTANCES = [
    {
        "key": "partition",
        "req": {"n": 200, "gen": {"kind": "partition", "maxval": 2890, "minval": 26}},
        "metric": "residual_delta",
        "unit": "|sum a_i s_i|",
    },
    {
        "key": "bipartite",
        "req": {"n": 200, "gen": {"kind": "bipartite", "m": 398, "wmin": 1, "wmax": 9}},
        "metric": "uncut_weight_abs",
        "unit": "sum of uncut |w|",
    },
]

SEEDS = [2024, 7, 12345]
BUDGETS = [250, 1000, 3000]
# rounds for the determinism / equal-work table, chosen per engine so that the number of
# spin updates is of the same order (see the spin_updates normaliser below)
DET_ROUNDS = {"partition": {"pt": 2000, "sa": 2000, "tabu": 2000, "sb": 2},
              "bipartite": {"pt": 2000, "sa": 2000, "tabu": 2000, "sb": 500}}
REPLICAS = 8


def spin_updates(o, algo, n):
    """Engine-independent work counter: how many spins the engine touched."""
    if algo == "sb":
        # every integration step advances all n spins
        return (o.get("sb") or {}).get("steps", 0) * n
    return o.get("flips_total") or 0


def run(req, timeout=600.0):
    p = subprocess.run(
        [str(BIN), "--json"],
        input=json.dumps(req),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if p.returncode != 0:
        raise SystemExit("solver rc=%d for %s\n%s\n%s" % (p.returncode, req, p.stdout, p.stderr))
    return json.loads(p.stdout)


def row(o, req, inst, mode):
    c = o.get("certificate", {})
    n = req["n"]
    algo = req["algo"]
    su = spin_updates(o, algo, n)
    ms = o.get("runtime_ms") or 0.0
    return {
        "mode": mode,
        "inst": inst["key"],
        "algo": algo,
        "seed": req.get("seed"),
        "rounds": req.get("rounds", 0),
        "energy": o["best_energy"],
        "optimum": c.get("provable_optimum"),
        "gap": c.get("gap_to_optimum"),
        "attained": c.get("attained"),
        "metric": c.get(inst["metric"]),
        "rounds_done": o.get("rounds_done"),
        "spin_updates": su,
        "ms": ms,
        "sup": su / (ms / 1000.0) if ms else 0.0,
        "swap_eff": o.get("swap_acceptance_overall_effective"),
        "ties": o.get("swap_ties_overall"),
        "tmin": (o.get("temperatures") or {}).get("t_min"),
        "tmax": (o.get("temperatures") or {}).get("t_max"),
        "calib": ((o.get("temperatures") or {}).get("calibration") or {}).get("converged"),
        "tie_dom": ((o.get("temperatures") or {}).get("calibration") or {}).get("tie_dominated"),
        "uniq": (o.get("graph_stats") or {}).get("solutions_unique"),
        "greedy": o.get("greedy_energy"),
        "warn": o.get("warnings", []),
    }


def fmt(v, nd=0):
    if v is None:
        return "-"
    if isinstance(v, float):
        if abs(v) >= 1e6:
            return "%.3g" % v
        return ("%%.%df" % nd) % v
    return str(v)


def table(rows, cols):
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r.get(c)) for c in cols) + " |")


def cell(r, c, nd=0):
    key, ndg = (c.split(":") + ["0"])[:2]
    return fmt(r.get(key), int(ndg))


COLS_A = ["inst", "algo", "budget_ms", "attained", "energy", "gap", "metric", "spin_updates",
          "ms", "sup", "swap_eff", "ties", "uniq"]
COLS_B = ["inst", "algo", "rounds", "seed", "energy", "gap", "attained", "metric", "spin_updates",
          "ms", "det", "tmin", "tmax", "calib", "tie_dom", "uniq"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="one seed, budgets 1000 only")
    args = ap.parse_args()
    seeds = SEEDS[:1] if args.quick else SEEDS
    budgets = BUDGETS[1:2] if args.quick else BUDGETS
    if not BIN.exists():
        raise SystemExit("no %s - run `make` first" % BIN)

    out = {"A": [], "B": [], "optima": {}, "determinism": []}

    # ---------------------------------------------------------------- A: equal wall-clock
    for inst in INSTANCES:
        for b in budgets:
            for algo in ALGOS:
                for seed in seeds:
                    req = dict(inst["req"])
                    req.update({"algo": algo, "seed": seed, "budget_ms": b, "top_k": 5})
                    o = run(req)
                    r = row(o, req, inst, "budget=%dms" % b)
                    r["budget_ms"] = b
                    r["seed"] = seed
                    out["A"].append(r)
                    out["optima"][inst["key"]] = r["optimum"]
        print("A: %s done (optimum %s)" % (inst["key"], out["optima"][inst["key"]]),
              file=sys.stderr)

    # ---------------------------------------------------------------- B: equal work, deterministic
    for inst in INSTANCES:
        for algo in ALGOS:
            rounds = DET_ROUNDS[inst["key"]][algo]
            base = None
            for seed in seeds:
                req = dict(inst["req"])
                req.update({"algo": algo, "seed": seed, "rounds": rounds, "top_k": 5,
                            "budget_ms": 120000})
                o = run(req)
                o2 = run(req)  # the identical request must give the identical answer
                det = o2["best_energy"] == o["best_energy"] and (
                    o2["best_solution"] == o["best_solution"])
                r = row(o, req, inst, "rounds=%d" % rounds)
                r["det"] = "yes" if det else "BROKEN"
                r["rounds"] = rounds
                out["B"].append(r)
                out["determinism"].append({
                    "inst": inst["key"], "algo": algo, "seed": seed, "rounds": rounds,
                    "bit_identical": det,
                    "energy": o["best_energy"],
                    "solution_sha": None,
                })
                if base is None:
                    base = r
        print("B: %s done" % inst["key"], file=sys.stderr)

    # ------------------------------------------------- QUBO: external brute-force cross-check
    # Independent of the C code: enumerate every x in {0,1}^n here and compare the optimum,
    # the reported shift C and the returned assignment. Deliberately includes u==v terms
    # (linear monomials) and a repeated pair (coefficients must be summed).
    Q = [[0, 1, -3], [1, 2, -3], [2, 3, -3], [3, 4, -3], [4, 5, -3],
         [5, 6, -3], [6, 7, -3], [7, 8, -3], [8, 9, -3], [0, 9, -2],
         [2, 2, -1], [7, 7, 2], [1, 4, 1.5], [4, 4, -0.25], [3, 8, 2]]
    nq = 10

    def qe(x):
        return sum(w * x[u] * x[v] for u, v, w in Q)

    best = min(range(1 << nq), key=lambda m: qe([(m >> i) & 1 for i in range(nq)]))
    xb = [(best >> i) & 1 for i in range(nq)]
    brute = qe(xb)
    C = sum(w * (0.5 if u == v else 0.25) for u, v, w in Q)

    # The mapping itself, checked over the WHOLE enumeration rather than only at the optimum:
    # translate the QUBO into Ising here in Python with x_i = (1 - s_i)/2, then compare
    # E_ising(s(x)) + C against E_qubo(x) for every x in {0,1}^nq. A wrong sign, a missing
    # self-pair or a mis-summed duplicate coefficient breaks this for most x even when the
    # optimum still happens to agree.
    h = [0.0] * nq
    J = {}
    for u, v, w in Q:
        if u == v:
            h[u] -= w / 2.0
        else:
            a, b = min(u, v), max(u, v)
            J[(a, b)] = J.get((a, b), 0.0) + w / 4.0
            h[a] -= w / 4.0
            h[b] -= w / 4.0

    def e_ising(x):
        s = [1 - 2 * xi for xi in x]  # x_i = (1 - s_i)/2
        e = sum(h[i] * s[i] for i in range(nq))
        for (a, b), w in J.items():
            e += w * s[a] * s[b]
        return e + C

    worst_map = max(abs(e_ising([(m >> i) & 1 for i in range(nq)]) -
                        qe([(m >> i) & 1 for i in range(nq)])) for m in range(1 << nq))
    print("QUBO mapping identity over 2^%d assignments: max |E_ising+C - E_qubo| = %g"
          % (nq, worst_map), file=sys.stderr)

    per_algo = {}
    for algo in ALGOS:
        oq = run({"n": nq, "qubo": Q, "seed": 5, "rounds": 800, "algo": algo, "top_k": 4})
        ok_energy = abs(oq["qubo_energy"] - brute) < 1e-9
        ok_shift = abs(oq["qubo"]["constant_shift_c"] - C) < 1e-9
        ok_identity = abs(oq["qubo_energy"] - (oq["best_energy"] + C)) < 1e-6
        ok_x = oq["best_x"] == xb or qe(oq["best_x"]) == brute
        ok_sols = all(abs(s["qubo_energy"] - (s["energy"] + oq["qubo"]["constant_shift_c"])) < 1e-6
                      for s in oq["solutions"])
        ok_count = (oq["qubo"]["terms"] == len(Q) and
                    oq["qubo"]["linear_terms"] == sum(1 for u, v, w in Q if u == v))
        print("QUBO cross-check [%s] vs 2^%d enumeration: E=%s (brute %s) C=%s (%s) identity=%s "
              "x_optimal=%s per_solution=%s metadata=%s"
              % (algo, nq, oq["qubo_energy"], brute, oq["qubo"]["constant_shift_c"], C,
                 ok_identity, ok_x, ok_sols, ok_count), file=sys.stderr)
        per_algo[algo] = {"qubo_energy": oq["qubo_energy"], "best_energy": oq["best_energy"],
                          "constant_shift_c": oq["qubo"]["constant_shift_c"],
                          "energy_matches_brute_force": ok_energy, "shift_matches": ok_shift,
                          "identity_holds": ok_identity, "best_x_is_optimal": ok_x,
                          "per_solution_consistent": ok_sols, "metadata_counts": ok_count,
                          "best_x": oq["best_x"]}
        if algo == "pt":
            oq_first = oq
    ok_energy = all(v["energy_matches_brute_force"] for v in per_algo.values())
    ok_shift = all(v["shift_matches"] for v in per_algo.values())
    ok_identity = all(v["identity_holds"] for v in per_algo.values())
    ok_x = all(v["best_x_is_optimal"] for v in per_algo.values())
    ok_sols = all(v["per_solution_consistent"] for v in per_algo.values())
    ok_meta = all(v["metadata_counts"] for v in per_algo.values())
    out["qubo"] = {"terms": len(Q), "brute_force_energy": brute, "expected_shift": C,
                   "max_mapping_identity_error": worst_map, "per_algo": per_algo,
                   "solver_qubo_energy": oq_first["qubo_energy"],
                   "constant_shift_c": oq_first["qubo"]["constant_shift_c"],
                   "energy_matches_brute_force": ok_energy, "shift_matches": ok_shift,
                   "identity_holds": ok_identity, "best_x_is_optimal": ok_x,
                   "per_solution_consistent": ok_sols, "metadata_counts": ok_meta,
                   "best_x": oq_first["best_x"]}
    for k, v in (("brute-force optimum", ok_energy), ("constant shift C", ok_shift),
                 ("qubo_energy = best_energy + C", ok_identity), ("best_x optimal", ok_x),
                 ("per-solution qubo_energy", ok_sols), ("qubo metadata counts", ok_meta),
                 ("mapping identity over full enumeration", worst_map < 1e-9)):
        if not v:
            print("QUBO CHECK FAILED: %s" % k, file=sys.stderr)

    json.dump(out, open(ROOT / "tools" / "bench13.json", "w"), indent=1)

    # ---------------------------------------------------------------- printed report
    print("\n== A. equal wall-clock (top_k=5, seed varied) ==\n")
    for r in out["A"]:
        for k in ("energy", "gap", "metric", "spin_updates"):
            r[k] = fmt(r[k])
        for k in ("ms", "sup", "swap_eff"):
            r[k] = fmt(r[k], 4 if k == "swap_eff" else 1) if r[k] is not None else "-"
        r["attained"] = "-" if r["attained"] is None else ("yes" if r["attained"] else "no")
        r["seed"] = str(r["seed"])
    table(out["A"], COLS_A)
    print("\n== B. equal work, deterministic (rounds fixed per engine) ==\n")
    for r in out["B"]:
        for k in ("energy", "gap", "metric", "spin_updates", "ms"):
            r[k] = fmt(r[k], 1 if k == "ms" else 0)
        for k in ("seed", "det", "calib", "tie_dom", "tmin", "tmax", "swap_eff", "ties",
                  "attained"):
            if k in ("tmin", "tmax"):
                r[k] = "%.4g" % r[k] if isinstance(r[k], float) else "-"
            elif k in ("calib", "tie_dom", "det", "attained"):
                r[k] = "-" if r[k] is None else ("yes" if r[k] else "no")
            elif k == "ties":
                r[k] = fmt(r[k])
            elif k == "swap_eff":
                r[k] = fmt(r[k], 4)
            else:
                r[k] = str(r[k])
    table(out["B"], COLS_B)

    bad = [d for d in out["determinism"] if not d["bit_identical"]]
    print("\ndeterminism: %d/%d repeated requests bit-identical"
          % (len(out["determinism"]) - len(bad), len(out["determinism"])), file=sys.stderr)
    warns = [(r["algo"], r["mode"], r["inst"], w) for r in out["A"] + out["B"] for w in r["warn"]
             if "corridor" in w or "ladder" in w or "calibration" in w]
    print("ladder warnings: %d" % len(warns), file=sys.stderr)
    for w in warns:
        print("  %s" % (w,), file=sys.stderr)


if __name__ == "__main__":
    main()
