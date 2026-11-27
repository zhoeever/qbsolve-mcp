#!/usr/bin/env python3
"""Paired A/B of the v1.3 feedback ladder against the plain auto estimate it starts from.

One variable changes: the temperature ladder. Arm F (feedback) sends no t_min/t_max and lets
the solver calibrate; arm A (auto) sends exactly the ladder the feedback loop started from,
which the solver reports as temperatures.calibration.from. Everything else - instance, seed,
replicas, rounds, top_k - is identical, and the two arms are run interleaved in the same
order and in reverse order, so a drift of the machine cannot masquerade as an effect.

Usage: python3 tools/ladder_ab.py [rounds] [reps]
"""

import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "qbsolve"

ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
SEEDS = [2024, 7, 12345, 555, 99]
INSTANCES = [
    ("partition", {"n": 200, "gen": {"kind": "partition", "maxval": 2890, "minval": 26}}),
    ("bipartite", {"n": 200, "gen": {"kind": "bipartite", "m": 398, "wmin": 1, "wmax": 9}}),
]


def run(req):
    p = subprocess.run([str(BIN), "--json"], input=json.dumps(req), capture_output=True,
                       text=True, timeout=600)
    if p.returncode != 0:
        raise SystemExit("rc=%d %s" % (p.returncode, p.stdout[:400]))
    return json.loads(p.stdout)


def base(inst_req, algo, seed, rounds):
    r = dict(inst_req)
    r.update({"algo": algo, "seed": seed, "rounds": rounds, "top_k": 5, "budget_ms": 120000})
    return r


for algo in ("pt",):
    for name, req in INSTANCES:
        # discover the auto estimate once per (instance, seed): it is exactly the ladder the
        # feedback loop starts from, and the solver reports it as temperatures.calibration.from.
        # A rounds=1 probe would not do: the calibration phase is skipped when the budget is too
        # short to measure a swap acceptance, so such a run has no calibration block at all.
        refs = {}
        for seed in SEEDS:
            o = run(base(req, "pt", seed, ROUNDS))
            cal = (o.get("temperatures") or {}).get("calibration") or {}
            frm = cal.get("from") or {}
            if not frm:
                raise SystemExit("no calibration block: rounds=%d too short for feedback" % ROUNDS)
            refs[seed] = (frm.get("t_min"), frm.get("t_max"))
        dF, dA, resF, resA = [], [], [], []
        print("\n== %s / %s, rounds=%d ==" % (name, algo, ROUNDS))
        for rep in range(REPS):
            order = SEEDS if rep % 2 == 0 else list(reversed(SEEDS))
            for seed in order:
                f = run(base(req, algo, seed, ROUNDS))
                tmin, tmax = refs[seed]
                a = run(dict(base(req, algo, seed, ROUNDS), t_min=tmin, t_max=tmax))
                cf = (f.get("temperatures") or {}).get("calibration") or {}
                gapF = f["certificate"]["gap_to_optimum"]
                gapA = a["certificate"]["gap_to_optimum"]
                dF.append(gapF)
                dA.append(gapA)
                resF.append(f["certificate"].get("residual_delta", gapF))
                resA.append(a["certificate"].get("residual_delta", gapA))
                if rep == 0:
                    print("  seed %-6d auto-estimate t=[%.4g, %.4g] -> feedback t=[%.4g, %.4g] "
                          "eff=%.4f (arm A gap %s, arm F gap %s)"
                          % (seed, tmin, tmax, f["temperatures"]["t_min"],
                             f["temperatures"]["t_max"],
                             f.get("swap_acceptance_overall_effective") or 0, gapA, gapF))
                if abs(gapA - gapF) > 1e-9:
                    print("  DIVERGE rep=%d seed=%d: A gap %s vs F gap %s" % (rep, seed, gapA,
                                                                              gapF))
        exactF = sum(1 for g in dF if g == 0)
        exactA = sum(1 for g in dA if g == 0)
        print("  reached the proven optimum:  feedback %d/%d   pinned-auto %d/%d"
              % (exactF, len(dF), exactA, len(dA)))
        print("  mean |gap|:                feedback %.3f        pinned-auto %.3f"
              % (statistics.fmean(dF), statistics.fmean(dA)))
        print("  median |gap|:              feedback %.3f        pinned-auto %.3f"
              % (statistics.median(dF), statistics.median(dA)))
        # paired per-request statistics: the seed is the blocking factor, so only the sign of
        # the difference within a pair carries information about the ladder
        win = sum(1 for x, y in zip(dF, dA) if x < y)
        loss = sum(1 for x, y in zip(dF, dA) if x > y)
        tie = sum(1 for x, y in zip(dF, dA) if x == y)
        print("  paired pairs: feedback better %d, pinned-auto better %d, equal %d"
              % (win, loss, tie))
        if win + loss:
            # exact two-sided sign test on the discordant pairs
            from math import comb
            k, nn = min(win, loss), win + loss
            pv = sum(comb(nn, i) for i in range(k + 1)) * 2 / (2 ** nn)
            print("  sign-test p = %.4f (n=%d discordant)" % (min(pv, 1.0), nn))
        if resF and isinstance(resF[0], (int, float)):
            print("  mean |sum a_i s_i|:        feedback %.3f        pinned-auto %.3f"
                  % (statistics.fmean(resF), statistics.fmean(resA)))
