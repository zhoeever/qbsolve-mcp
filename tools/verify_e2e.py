#!/usr/bin/env python3
"""Verify the final Goose-agent answer (n=200, gen=partition) against the solver.

Paths are not hardcoded: everything is derived from the repository root (this script lives in
tools/), with the option to override via command-line arguments or environment variables.

  python3 tools/verify_e2e.py [--log FILE] [--qb BINARY]
  E2E_LOG=... QB=... python3 tools/verify_e2e.py

--log is the goose session log (the agent's structured output); it defaults to
logs-e2e-n200.log in the repository root. It is not kept in git - capture it, for example, with:
  goose run --recipe recipes/qbsolve.yaml ... 2>&1 | tee logs-e2e-n200.log
--qb is the solver binary; it defaults to ./qbsolve in the repository root (built by `make`).
"""
import argparse, json, os, re, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log", default=os.environ.get("E2E_LOG", str(REPO / "logs-e2e-n200.log")),
                    help="goose session log containing the agent's structured output")
    ap.add_argument("--qb", default=os.environ.get("QB", str(REPO / "qbsolve")),
                    help="path to the qbsolve binary")
    return ap.parse_args()


def load_answer(path):
    p = Path(path)
    if not p.is_file():
        sys.exit(
            f"log not found: {p}\n"
            "it is not stored in the repository - capture it by running the recipe, e.g.:\n"
            f"  goose run --recipe {REPO / 'recipes' / 'qbsolve.yaml'} 2>&1 | tee {p}\n"
            "or point --log / the E2E_LOG environment variable at an existing file")
    return p.read_text(encoding="utf-8", errors="replace")


def qb_bin(path):
    p = Path(path).expanduser()
    if not p.is_file():
        sys.exit(f"solver binary not found: {p}\nbuild it with: cd {REPO} && make")
    return str(p.resolve())


def main():
    args = parse_args()
    qb = qb_bin(args.qb)
    log = load_answer(args.log)
    m = re.search(r'Final output successfully collected\.(\{.*)', log, re.S)
    if not m:
        print("structured output not found"); sys.exit(1)
    ans = json.loads(m.group(1).strip())
    print("agent structured output: valid JSON, key count", len(ans))

    REQ = ["best_energy", "best_solution", "objective_value", "greedy_gap_pct",
           "swap_acceptance_overall", "independent_check", "interpretation"]
    miss = [k for k in REQ if k not in ans]
    print("required schema fields:", "all present" if not miss else f"MISSING {miss}")

    # --- recompute the agent's solution with OUR OWN arithmetic, trusting nothing in the solver
    sol = ans["best_solution"]
    n = len(sol)
    assert all(x in (-1, 1) for x in sol), "non +/-1 value in the agent's solution"

    # take the instance from the solver with the same seed (the generator is deterministic)
    inp = json.dumps({"n": 200, "gen": {"kind": "partition", "minval": 1, "maxval": 2896},
                      "budget_ms": 50, "seed": 2024, "replicas": 10, "top_k": 5})
    run = subprocess.run([qb, "--json"], input=inp, capture_output=True, text=True)
    if run.returncode != 0:
        sys.exit(f"solver {qb} exited {run.returncode}: {run.stderr.strip()[:200]}")
    d = json.loads(run.stdout)
    a = d["certificate"]["weights_a"]
    print(f"\nbinary: {qb}")
    print(f"instance: n={len(a)} edges={d['edges_used']} (expected 19900) "
          f"weights [{min(a)}..{max(a)}] sum={sum(a)}")
    assert d["edges_used"] == 19900, "generator did not reproduce the instance"

    A = [int(round(x)) for x in a]                     # weights are integral -> compute EXACTLY in integers
    assert all(abs(x-y) < 1e-9 for x, y in zip(a, A)), "weights_a are not integral"
    sum_a2 = sum(x*x for x in A)                      # exact integer sum
    delta = sum(A[i]*sol[i] for i in range(n))        # exact group difference
    E_direct = sum(2*A[i]*A[j]*sol[i]*sol[j] for i in range(n) for j in range(i+1, n))
    E_ident = delta*delta - sum_a2
    print(f"exact integer cross-check: E_convolution={E_direct}  E_identity={E_ident}  -sum a^2={-sum_a2}")
    assert E_direct == E_ident, "identity does not hold in exact arithmetic"

    print(f"agent best_energy      = {ans['best_energy']}")
    print(f"agent provable_optimum = {ans['provable_optimum']}   (-sum a^2 = {-sum_a2})")
    print(f"external E (19900-edge convolution, exact integers) = {E_direct}")
    print(f"external E (identity, exact integers)               = {E_ident}")
    print(f"external residual |sum a s|       = {abs(delta)}  (agent objective_value = {ans['objective_value']})")
    ok = True
    if E_direct != ans["best_energy"]: ok = False; print(f"FAIL: agent energy {ans['best_energy']} != exact {E_direct}")
    if -sum_a2 != ans["provable_optimum"]: ok = False; print(f"FAIL: agent bound {ans['provable_optimum']} != exact {-sum_a2}")
    if abs(delta) != abs(ans["objective_value"]): ok = False; print("FAIL: objective_value != |sum a s|")
    if ans["gap_to_optimum"] != 0 or ans["optimum_attained"] is not True: ok = False; print("FAIL: gap/attained")
    # does the agent's solution equal the solver's solution on the same seed?
    # the solver returns '+/-' strings once n > 256, so compare mapped vectors: zipping an int
    # array against a string would count every position as different and print Hamming = n.
    def vec(v):
        return [1 if c == '+' else -1 for c in v] if isinstance(v, str) else [int(x) for x in v]
    same = sum(1 for x, y in zip(vec(sol), vec(d["best_solution"])) if x != y)
    print(f"Hamming(agent vs solver, seed 2024) = {same}")
    gp = int(round(d["greedy_energy"]))
    print(f"greedy (same instance): {gp}  gap to the optimum = {gp + sum_a2}")
    print(f"agent reported greedy_energy = {ans['greedy_energy']} (solver at seed 2024: {d['greedy_energy']})")
    bal = sum(1 for x in sol if x == 1)
    s1 = sum(A[i] for i in range(n) if sol[i] == 1); s2 = sum(A) - s1
    print(f"group balance: {bal} vs {n-bal} vertices; sums {s1} / {s2}  (difference {abs(s1-s2)})")
    print(f"agent numbers from the log: rounds17893/55108, flips {d['flips_per_sec']:.3g}/s")
    print("\nVERDICT:", "all agent numbers confirmed independently" if ok else "DISCREPANCIES FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    main()
