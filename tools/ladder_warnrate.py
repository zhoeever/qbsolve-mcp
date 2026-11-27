#!/usr/bin/env python3
"""How often does the v1.3 feedback ladder end up outside the healthy corridor?

The corridor warning is the user-visible symptom of a calibration that did not land, so its
rate over a grid of round budgets is the honest way to state what the feedback loop achieves
(and where it still needs t_min/t_max by hand). Runs the solver binary through --json.

Usage: python3 tools/ladder_warnrate.py
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "qbsolve"
SEEDS = [2024, 7, 12345, 555, 99]
ROUNDS = [40, 80, 160, 320, 640, 1280]
INSTANCES = [
    ("partition", {"n": 200, "gen": {"kind": "partition", "maxval": 2890, "minval": 26}}),
    ("bipartite", {"n": 200, "gen": {"kind": "bipartite", "m": 398, "wmin": 1, "wmax": 9}}),
]


def run(req):
    p = subprocess.run([str(BIN), "--json"], input=json.dumps(req), capture_output=True,
                       text=True, timeout=600)
    if p.returncode != 0:
        raise SystemExit("rc=%d %s" % (p.returncode, p.stdout[:300]))
    return json.loads(p.stdout)


print("| inst | rounds | runs | corridor warnings | tie-dominated | in-corridor | mean eff | "
      "min eff | max eff | exact |")
print("|" + "---|" * 11)
for name,  ireq in INSTANCES:
    for rounds in ROUNDS:
        effs, warn, tied, exact = [], 0, 0, 0
        for seed in SEEDS:
            req = dict(ireq)
            req.update({"algo": "pt", "seed": seed, "rounds": rounds, "top_k": 3,
                        "budget_ms": 120000})
            o = run(req)
            e = o.get("swap_acceptance_overall_effective")
            if e is not None:
                effs.append(e)
            cal = ((o.get("temperatures") or {}).get("calibration") or {})
            if cal.get("tie_dominated"):
                tied += 1
            if any("healthy corridor" in w for w in o.get("warnings", [])):
                warn += 1
            if o["certificate"]["attained"]:
                exact += 1
        ins = sum(1 for e in effs if 0.25 <= e <= 0.65)
        mean = sum(effs) / len(effs) if effs else 0.0
        print("| %s | %d | %d | %d | %d | %d | %.4f | %.4f | %.4f | %d |"
              % (name, rounds, len(SEEDS), warn, tied, ins, mean,
                 min(effs) if effs else -1, max(effs) if effs else -1, exact))
print("\ncorridor = 0.25..0.65 on swap_acceptance_overall_effective (exact energy ties excluded);"
      " 'tie-dominated' runs suppress the warning by design.", file=sys.stderr)
