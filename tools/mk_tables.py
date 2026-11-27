#!/usr/bin/env python3
"""Render the markdown tables of RESULTS-n200.md from tools/bench13.json.

Generated rather than typed so that the documented numbers cannot drift from the recorded run.
Reads the JSON produced by tools/bench13.py (same directory) and prints the three tables.

Usage: python3 tools/mk_tables.py > /tmp/tables.md
"""

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
d = json.load(open(ROOT / "bench13.json"))


def g(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return "%.4g" % v if abs(v) >= 1e5 else ("%%.%df" % nd) % v
    return str(v)


print("### A. equal wall-clock budget (aggregated over 3 seeds)\n")
print("| instance | budget | engine | proven optimum reached | mean gap | median spin updates "
      "| spin updates / s | rounds done | effective swap acceptance | tie share |")
print("|" + "---|" * 10)
buckets = defaultdict(list)
for r in d["A"]:
    buckets[(r["inst"], r["budget_ms"], r["algo"])].append(r)
for (inst, budget, algo), rows in buckets.items():
    n = len(rows)
    ex = sum(1 for r in rows if r["attained"])
    gap = statistics.fmean(abs(r["gap"]) for r in rows)
    su = statistics.median(r["spin_updates"] for r in rows)
    sup = statistics.fmean(r["sup"] for r in rows)
    rd = statistics.median(r["rounds_done"] or 0 for r in rows)
    se = [r["swap_eff"] for r in rows if r["swap_eff"]]
    ti = [r["ties"] for r in rows if r["ties"] is not None]
    print("| %s | %d ms | %s | %d/%d | %s | %s | %s | %s | %s | %s |" % (
        inst, budget, algo, ex, n, g(gap), g(su, 0), g(sup, 3), g(rd, 0),
        g(statistics.fmean(se), 4) if se else "n/a",
        g(statistics.fmean(ti), 4) if ti else "0"))

print("\n### B. equal work, bit-reproducible (fixed rounds per engine)\n")
print("| instance | engine | rounds | exact (3 seeds) | spin updates | wall ms | identical "
      "repeat | ladder t_min | t_max | calibrated | tie-dominated |")
print("|" + "---|" * 11)
b2 = defaultdict(list)
for r in d["B"]:
    b2[(r["inst"], r["algo"])].append(r)
for (inst, algo), rows in b2.items():
    ex = sum(1 for r in rows if r["attained"])
    det = all(r["det"] == "yes" for r in rows)
    print("| %s | %s | %d | %d/%d | %s | %s | %s | %s | %s | %s | %s |" % (
        inst, algo, rows[0]["rounds"], ex, len(rows), g(rows[0]["spin_updates"], 0),
        g(statistics.fmean(r["ms"] for r in rows), 1), "yes" if det else "**NO**",
        g(rows[0]["tmin"]), g(rows[0]["tmax"]),
        "-" if rows[0]["calib"] is None else ("yes" if rows[0]["calib"] else "no"),
        "-" if rows[0]["tie_dom"] is None else ("yes" if rows[0]["tie_dom"] else "no")))

print("\n### QUBO input, cross-checked against an independent 2^10 enumeration\n")
print("| engine | qubo_energy | brute force | constant shift C | expected C | identity "
      "E_q = E_I + C | best_x optimal | per-solution | metadata |")
print("|" + "---|" * 9)
for algo, v in d["qubo"]["per_algo"].items():
    print("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
        algo, g(v["qubo_energy"]), g(d["qubo"]["brute_force_energy"]), g(v["constant_shift_c"]),
        g(d["qubo"]["expected_shift"]), "yes" if v["identity_holds"] else "NO",
        "yes" if v["best_x_is_optimal"] else "NO", "yes" if v["per_solution_consistent"] else "NO",
        "yes" if v["metadata_counts"] else "NO"))
print("\nFull-enumeration check of the documented map (x_i = (1 - s_i)/2): max over all 1024 "
      "assignments of |E_ising(s(x)) + C - E_qubo(x)| = %g (computed independently in Python)."
      % d["qubo"]["max_mapping_identity_error"])
print("\nDeterminism: %d/%d repeated identical requests bit-identical; ladder corridor warnings "
      "across the whole grid: %d." % (sum(1 for r in d["determinism"] if r["bit_identical"]),
                                      len(d["determinism"]),
                                      sum(1 for r in d["A"] + d["B"]
                                          for w in r["warn"] if "corridor" in w)))
