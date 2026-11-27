#!/usr/bin/env python3
"""Context packing for RAG (MMR under a token limit) as a QUBO/Ising problem, solved by qbsolve.

Task. 40 chunks, each with a relevance R_i, a length L_i (tokens) and a topic. Pick a
sub-context with sum L_i <= B that maximizes "coverage utility": relevance minus a penalty
for duplicated topics (MMR redundancy). A naive relevance-ranked Top-K fills the budget with
variations of the same topic - that shows up numerically here.

Model (sign convention - we maximize score, the solver minimizes E):

    score(x) = Σ_i R_i x_i − λ Σ_{i<j} S_ij x_i x_j − p · Σ_i L_i x_i        x ∈ {0,1}
    g(x) = −score(x) = xᵀ Q x ,  Q_ii = p·L_i − R_i ,  Q_ij = λ·S_ij (i<j)
    x_i = (1 − s_i)/2  ⇒  J_ij = Q_ij/4 ,  h_i = −Q_ii/2 − ¼ Σ_{j≠i} Q_ij
    f(x) = E(s) + C ,  C = Σ_i Q_ii/2 + Σ_{i<j} Q_ij/4   ⇒  score = −(E + C)

Units are "permille of relevance" (‰): R_i ∈ 260..9400, λ·S ∈ {700, 400, 2000}, token price
p ∈ ℤ ‰ ⇒ every Q entry is an integer, while J = Q/4 and h sit on a 0.25 grid, i.e. exact
float32 inside the solver, no drift when recomputing.

The L_i constraint is hard, but the solver does not know about it (a QUBO only accepts
penalties), so we use Lagrangian relaxation: p is the dual variable, picked by a scan
(--prices), any solution is repaired with repair+fill until feasible, and all methods are
compared on ONE objective under the hard limit. The alternative - a quadratic penalty
μ(B−ΣLx)² - produces terms of order 1e4 ‰ and drowns in the scale (see the README
discussion of why not a quadratic penalty).

Running:
    python3 pack_context.py                 # full run (dual scan + baselines + enum)
    python3 pack_context.py --emit 23       # JSON task for qb_solve (MCP) only
    python3 pack_context.py --selftest      # QUBO<->Ising identity, no solver
Standard library only, numpy is not used. Solver: `../../qbsolve --json` (same contract
as the qb_solve MCP tool).
"""

import argparse
import json
import random
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
QB_BIN = HERE.parent.parent / "qbsolve"          # examples/<x>/ -> repo root/qbsolve
RESULTS = HERE / "results"

# ----------------------------------------------------------------------------- data
BUDGET = 2400          # tokens of context
PRICE_DEFAULT = 23     # ‰ of relevance per token (the dual variable)
PRICES = [21, 22, 23, 24, 25, 26]
SAME_TOPIC_PEN = 2000  # λ·S at S=1.0 (an exact topic duplicate)
SEED = 20261127
BUDGET_MS = 500.0
REPLICAS = 8
TOP_K = 8

TOPICS = [
    "qbsolve-api", "qbsolve-ising", "rag-mmr", "rag-chunking", "rag-embeddings",
    "rag-rerank", "gentoo-emerge", "gentoo-use", "bench-partition", "bench-maxcut",
]
# relatedness between DIFFERENT topics: (t1,t2) -> λ·S (‰ per pair in context)
RELATED = {
    (0, 1): 700,   # api / ising
    (2, 5): 700,   # mmr / rerank
    (3, 4): 700,   # chunking / embeddings
    (6, 7): 700,   # emerge / use
    (8, 9): 700,   # partition / maxcut
    (4, 5): 500,   # embeddings / rerank
    (1, 8): 400,   # ising / partition
    (2, 3): 400,   # mmr / chunking
}

# (topic, R_i in ‰, L_i tokens, title) - 4 chunks per topic, 10 topics = 40
CHUNKS = [
    (0, 9200, 460, "qbsolve: JSON CLI contract (--json)"),
    (0, 6100, 240, "qbsolve: MCP stdio server, tools qb_solve/qb_schema"),
    (0, 4800, 300, "qbsolve: Goose recipe wiring"),
    (0, 3600, 190, "qbsolve: C source layout, float32 CSR"),
    (1, 8900, 480, "Ising: convention E=ΣJ s s+Σh s, min-sign"),
    (1, 5600, 260, "Ising: QUBO→Ising map x=(1-s)/2"),
    (1, 4200, 210, "Ising: constant offset C in the map"),
    (1, 3100, 170, "Ising: sign of J — ferro vs antiferro"),
    (2, 9400, 380, "MMR: max marginal relevance (Carbonell 1998)"),
    (2, 9100, 410, "MMR: λ trade-off relevance/diversity"),
    (2, 8800, 350, "MMR: redundancy term — max-sim vs sum-sim"),
    (2, 8500, 430, "MMR: greedy loop and stopping rule"),
    (3, 7500, 340, "Chunking: fixed 400-token window"),
    (3, 6800, 180, "Chunking: recursive separator splitter"),
    (3, 5400, 260, "Chunking: overlap and section headers"),
    (3, 4100, 220, "Chunking: sentence-aware boundaries"),
    (4, 7800, 420, "Embeddings: cosine geometry, anisotropy"),
    (4, 6300, 200, "Embeddings: bge-m3 vs miniLM on RU tech text"),
    (4, 5000, 280, "Embeddings: pooling and normalization"),
    (4, 3800, 240, "Embeddings: fp16/int8 quantization drift"),
    (5, 8600, 300, "Rerank: cross-encoder vs bi-encoder gain"),
    (5, 5200, 220, "Rerank: top-k size after rerank"),
    (5, 4400, 260, "Rerank: latency budget per query"),
    (5, 3300, 180, "Rerank: listwise LLM reranker"),
    (6, 7200, 300, "emerge: --ask vs --pretend vs --nodeps"),
    (6, 4900, 210, "emerge: depgraph and backtracking"),
    (6, 3900, 250, "emerge: @world and set files"),
    (6, 2800, 160, "emerge: --depclean safety"),
    (7, 6900, 330, "USE: per-package env and package.env"),
    (7, 5100, 230, "USE: masks / package.use syntax"),
    (7, 4000, 270, "USE: profile-inherited defaults"),
    (7, 2600, 190, "USE: IUSE validation and warnings"),
    (8, 8400, 390, "Partition: number partitioning benchmark gen"),
    (8, 5900, 250, "Partition: planted exact balance"),
    (8, 4600, 310, "Partition: proof E ≥ −Σa²"),
    (8, 3400, 200, "Partition: certificate fields in output"),
    (9, 8200, 360, "MaxCut: bipartite weighted gen"),
    (9, 5400, 240, "MaxCut: optimum −Σ|w| by side split"),
    (9, 4500, 290, "MaxCut: uncut-edge re-verification"),
    (9, 3200, 180, "MaxCut: swap_acceptance diagnostics"),
]

N = len(CHUNKS)
TOPIC = [c[0] for c in CHUNKS]
R = [c[1] for c in CHUNKS]           # ‰
L = [c[2] for c in CHUNKS]           # tokens
TITLE = [c[3] for c in CHUNKS]
LABEL = [f"{TOPICS[TOPIC[i]]}#{i:02d}" for i in range(N)]


def pair_pen(i, j):
    """λ·S_ij in ‰: an exact topic duplicate, or cross-topic relatedness."""
    if i == j:
        return 0
    a, b = sorted((TOPIC[i], TOPIC[j]))
    if a == b:
        return SAME_TOPIC_PEN
    return RELATED.get((a, b), 0)


PAIRS = [(i, j, pair_pen(i, j)) for i, j in combinations(range(N), 2) if pair_pen(i, j)]
PARTNER = [[] for _ in range(N)]
for i, j, w in PAIRS:
    PARTNER[i].append((j, w))
    PARTNER[j].append((i, w))


# ----------------------------------------------------------------------- QUBO->Ising model
def build(price):
    """Q_ii = price*L_i − R_i, Q_ij = λS_ij; then J=Q/4, h=−Q_ii/2−¼ΣQ_ij, score=−(E+C)."""
    qd = [price * L[i] - R[i] for i in range(N)]           # ‰ (integers)
    rowsum = [0] * N
    for i, j, w in PAIRS:
        rowsum[i] += w
        rowsum[j] += w
    h = [-qd[i] / 2.0 - rowsum[i] / 4.0 for i in range(N)]
    edges = [[i, j, w / 4.0] for i, j, w in PAIRS]
    C = sum(qd) / 2.0 + sum(w for _, _, w in PAIRS) / 4.0
    return {"price": price, "qdiag": qd, "rowsum": rowsum, "h": h, "edges": edges, "C": C}


def task_json(model, name):
    return {
        "n": N,
        "h": [round(v, 6) for v in model["h"]],
        "edges": [[int(u), int(v), round(w, 6)] for u, v, w in model["edges"]],
        "budget_ms": BUDGET_MS,
        "seed": SEED,
        "replicas": REPLICAS,
        "top_k": TOP_K,
        "name": name,
    }


# ------------------------------------------------------------------- hard objective
def eval_sel(sel):
    """Hard-problem score in ‰: ΣR − λΣS over the selected set (no token price)."""
    rel = sum(R[i] for i in sel)
    pen = sum(w for i, j, w in PAIRS if i in sel and j in sel)
    tok = sum(L[i] for i in sel)
    topics = {TOPIC[i] for i in sel}
    dups = sum(1 for i, j, w in PAIRS if i in sel and j in sel and TOPIC[i] == TOPIC[j])
    return {
        "sel": set(sel), "rel": rel, "pen": pen, "score": rel - pen, "tokens": tok,
        "n_chunks": len(sel), "n_topics": len(topics), "dup_pairs": dups,
        "fits": tok <= BUDGET,
    }


def marginal(i, sel):
    """Hard-score gain from adding i to sel (redundancy against everything already taken)."""
    return R[i] - sum(w for j, w in PARTNER[i] if j in sel)


def repair(sel):
    """Bring the set back to ΣL ≤ B: drop the chunk with the lowest "removal cost" per freed token."""
    sel = set(sel)
    while sum(L[i] for i in sel) > BUDGET and sel:
        tok = sum(L[i] for i in sel)
        worst, best_ratio = None, None
        for i in sel:
            loss = marginal(i, sel - {i})          # what we lose by dropping i
            ratio = loss / L[i]
            if best_ratio is None or ratio < best_ratio:
                worst, best_ratio = i, ratio
        sel.discard(worst)
    return sel


def fill(sel):
    """Spend the remaining budget: greedy by max gain, tie-break by min tokens - only if gain>0."""
    sel = set(sel)
    while True:
        tok = sum(L[i] for i in sel)
        cands = [(marginal(i, sel), -L[i], i) for i in range(N)
                 if i not in sel and tok + L[i] <= BUDGET and marginal(i, sel) > 0]
        if not cands:
            return sel
        cands.sort(reverse=True)
        sel.add(cands[0][2])


# ----------------------------------------------------------------------- baselines
def greedy_topk():
    """naive RAG Top-K: relevance descending, take chunks while they fit in the limit."""
    sel, used = set(), 0
    for i in sorted(range(N), key=lambda k: -R[k]):
        if used + L[i] <= BUDGET:
            sel.add(i)
            used += L[i]
    return sel


def greedy_mmr(rho=0.5):
    """Classic MMR (max-sim), rho·rel − (1−rho)·max_sim, accounting for the remaining budget."""
    sel, used = set(), 0
    while True:
        best = None
        for i in range(N):
            if i in sel or used + L[i] > BUDGET:
                continue
            sims = [pair_pen(i, j) / SAME_TOPIC_PEN for j in sel]
            v = rho * (R[i] / 1000.0) - (1 - rho) * SAME_TOPIC_PEN / 1000.0 * (max(sims) if sims else 0.0)
            if best is None or v > best[0]:
                best = (v, i)
        if best is None:
            return sel
        sel.add(best[1])
        used += L[best[1]]


def local_opt_check(sel):
    """1-opt/2-opt on the HARD objective (feasibility preserved) - evidence of local optimality."""
    sel = set(sel)
    base = eval_sel(sel)
    if not base["fits"]:
        return "infeasible", 0
    cur, improved = base, 0
    while True:
        best = None
        for i in sorted(cur["sel"]):
            cand = repair(cur["sel"] - {i})
            e = eval_sel(cand)
            if best is None or e["score"] > best[0]:
                best = (e["score"], cand, "1opt")
        for i, j in combinations(sorted(cur["sel"]), 2):
            rest = repair(cur["sel"] - {i, j})
            for k in range(N):
                if k in cur["sel"] or k in (i, j):
                    continue
                cand = fill(rest | {k})
                e = eval_sel(cand)
                if e["fits"] and (best is None or e["score"] > best[0]):
                    best = (e["score"], cand, "2opt")
        if best is None or best[0] <= cur["score"]:
            return ("local-opt" if improved == 0 else f"local-opt(+{improved})"), cur["score"]
        improved += 1
        cur = eval_sel(best[1])


def enum_exact(pool_max=18):
    """Exact brute force over a reduced candidate pool (top by R and by density)."""
    by_r = sorted(range(N), key=lambda k: -R[k])[:pool_max]
    by_d = sorted(range(N), key=lambda k: -(R[k] / L[k]))[: max(0, pool_max - len(by_r))]
    pool = sorted(set(by_r) | set(by_d))
    m = len(pool)
    pos = {c: b for b, c in enumerate(pool)}
    rel = [R[c] for c in pool]
    tok = [L[c] for c in pool]
    part = [[(pos[j], w) for j, w in PARTNER[c] if j in pos] for c in pool]
    sc = [0] * (1 << m)
    tk = [0] * (1 << m)
    best = (0, 0)
    for mask in range(1, 1 << m):
        lsb = mask & -mask
        b = lsb.bit_length() - 1
        prev = mask ^ lsb
        gain = rel[b] - sum(w for j, w in part[b] if (prev >> j) & 1)
        t = tk[prev] + tok[b]
        s = sc[prev] + gain
        sc[mask], tk[mask] = s, t
        if t <= BUDGET and s > best[0]:
            best = (s, mask)
    sel = {pool[b] for b in range(m) if (best[1] >> b) & 1}
    return sel, pool


# --------------------------------------------------------------------------- solver
def run_qbsolve(task, timeout=60):
    if not QB_BIN.exists():
        raise SystemExit(f"solver not found: {QB_BIN}")
    p = subprocess.run([str(QB_BIN), "--json"], input=json.dumps(task),
                       capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise SystemExit(f"qbsolve rc={p.returncode}: {p.stderr.strip()[:400]}")
    return json.loads(p.stdout)


def ising_energy(model, s):
    """Independent recomputation of E(s) = Σ J s s + Σ h s (float64, from the model edge list)."""
    e = sum(model["h"][i] * s[i] for i in range(N))
    e += sum(w * s[i] * s[j] for i, j, w in model["edges"])
    return e


def decode(s):
    return {i for i in range(N) if s[i] == -1}          # x_i = (1 − s_i)/2


def verify_identity(model, trials=2000, rng=None):
    """QUBO<->Ising identity: score(x) == −(E(s)+C) on random x."""
    rng = rng or random.Random(1)
    worst = 0.0
    for _ in range(trials):
        sel = {i for i in range(N) if rng.random() < 0.3}
        s = [-1 if i in sel else 1 for i in range(N)]
        xscore = sum(R[i] for i in sel) - sum(w for i, j, w in PAIRS if i in sel and j in sel) \
            - model["price"] * sum(L[i] for i in sel)
        worst = max(worst, abs(xscore + (ising_energy(model, s) + model["C"])))
    return worst


def solve_price(price, verbose=True):
    model = build(price)
    task = task_json(model, f"rag-pack p={price}")
    out = run_qbsolve(task)
    if not out.get("ok"):
        raise SystemExit(f"solver returned ok=false: {out}")
    s = out["best_solution"]
    if isinstance(s, str):
        s = [1 if c == "+" else -1 for c in s]
    raw = decode(s)
    e_own = ising_energy(model, s)
    feas = fill(repair(raw))
    return {
        "price": price, "model": model, "task": task, "out": out,
        "raw": raw, "feas": feas, "energy_own": e_own,
        "energy_solver": out["best_energy"],
        "energy_err": abs(e_own - out["best_energy"]),
        "score_from_energy": -(e_own + model["C"]),
        "ev": eval_sel(feas),
    }


# --------------------------------------------------------------------------- output
def fmt_row(name, ev):
    return (f"| {name:24s} | {ev['n_chunks']:2d} | {ev['tokens']:5d}/{BUDGET} | "
            f"{ev['n_topics']:2d} | {ev['dup_pairs']:2d} | {ev['rel']/1000:7.2f} | "
            f"{ev['pen']/1000:6.2f} | {ev['score']/1000:8.3f} | {'ok' if ev['fits'] else 'VIOLATED'} |")


def main():
    global BUDGET_MS, REPLICAS, SEED
    ap = argparse.ArgumentParser(description="RAG context packing (MMR) -> QUBO/Ising -> qbsolve")
    ap.add_argument("--emit", type=int, metavar="PRICE", help="print the JSON task for qb_solve")
    ap.add_argument("--selftest", action="store_true", help="QUBO<->Ising identity + energy check")
    ap.add_argument("--prices", type=str, default=None, help="comma-separated list of token prices")
    ap.add_argument("--budget-ms", type=float, default=BUDGET_MS)
    ap.add_argument("--replicas", type=int, default=REPLICAS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--enum-pool", type=int, default=18, help="0 - disable brute force")
    ap.add_argument("--no-md", action="store_true", help="do not write results/report.md")
    a = ap.parse_args()
    BUDGET_MS, REPLICAS, SEED = a.budget_ms, a.replicas, a.seed

    # --emit is the machine-readable mode (its output is meant to be piped straight into
    # `qbsolve --json`), so the banner stays out of it; the human modes keep their header.
    if not a.emit:
        print(f"# RAG context packing: N={N} chunks, ΣL={sum(L)} tokens, limit B={BUDGET}, "
              f"topics={len(TOPICS)}, QUBO edges={len(PAIRS)}")

    if a.emit:
        print(json.dumps(task_json(build(a.emit), f"rag-pack p={a.emit}"),
                         separators=(",", ":"), sort_keys=True))
        return

    if a.selftest:
        m = build(PRICE_DEFAULT)
        d = verify_identity(m)
        print(f"identity score=−(E+C) on 2000 random x: max|diff| = {d:.12f}")
        print(f"edges_used_expected={len(m['edges'])}, C={m['C']:.4f}, "
              f"max|J|={max(abs(w) for _,_,w in m['edges']):.2f}, "
              f"max|h|={max(abs(v) for v in m['h']):.2f}")
        return

    prices = [int(x) for x in a.prices.split(",")] if a.prices else PRICES
    RESULTS.mkdir(exist_ok=True)

    # 1) baselines measured on the ONE hard objective
    topk = eval_sel(greedy_topk())
    mmr = eval_sel(greedy_mmr(0.5))

    # 2) dual scan: the token price p is the only way to express the limit linearly in a QUBO
    print(f"\n## dual scan p ∈ {prices} (budget_ms={BUDGET_MS}, replicas={REPLICAS}, seed={SEED})")
    runs, rows = [], []
    for p in prices:
        r = solve_price(p)
        status, _ = local_opt_check(r["feas"])
        r["local_opt"] = status
        r["gap_vs_greedy_pct"] = 100.0 * (r["energy_solver"] - r["out"]["greedy_energy"]) / abs(r["out"]["greedy_energy"])
        runs.append(r)
        o = r["out"]
        print(f"  p={p:2d}: E={o['best_energy']:12.2f} | greedy={o['greedy_energy']:12.2f} "
              f"| our E={r['energy_own']:12.2f} (err {r['energy_err']:.1e}) "
              f"| raw tok={sum(L[i] for i in r['raw']):5d} {'≤B' if sum(L[i] for i in r['raw']) <= BUDGET else '>B!'} "
              f"→ after repair/fill: {r['ev']['n_chunks']:2d} chunks, {r['ev']['n_topics']:2d} topics, "
              f"score={r['ev']['score']/1000:7.3f} | swap_acc={o['swap_acceptance_overall']:.3f} "
              f"| {status}")
        (RESULTS / f"qb_in_p{p}.json").write_text(json.dumps(r["task"], indent=1))
        (RESULTS / f"solver_p{p}.json").write_text(json.dumps(o, indent=1))

    best = max(runs, key=lambda r: (r["ev"]["score"], -r["ev"]["tokens"]))

    # 3) exact reference: brute force over a reduced pool + 1/2-opt on the solver solution
    enum_sel, pool = (None, None)
    ev_enum = None
    if a.enum_pool:
        t0 = time.time()
        enum_sel, pool = enum_exact(a.enum_pool)
        ev_enum = eval_sel(enum_sel)
        print(f"\n## brute force over a pool of {len(pool)} candidates: {2**len(pool)/1e6:.2f}M subsets, "
              f"{time.time()-t0:.1f} s")
        print(f"   exact optimum within the pool: score={ev_enum['score']/1000:.3f} "
              f"({ev_enum['n_chunks']} chunks, {ev_enum['n_topics']} topics, {ev_enum['tokens']} tokens)")

    # 4) method comparison
    print("\n## Comparison (one objective: ΣR − λΣS subject to ΣL ≤ {})".format(BUDGET))
    hdr = ("| method | chunks | tokens | unique topics | dup pairs | ΣR | penalty | score | limit |")
    sep = ("|---|---|---|---|---|---|---|---|---|")
    rows = [
        fmt_row("Top-K (naive RAG)", topk),
        fmt_row("MMR greedy (ρ=0.5)", mmr),
        fmt_row(f"QUBO+PT p={best['price']} (raw)", eval_sel(best["raw"])),
        fmt_row(f"QUBO+PT p={best['price']} (repair)", best["ev"]),
    ]
    if ev_enum:
        rows.append(fmt_row(f"brute force (pool {len(pool)})", ev_enum))
    print("\n".join([hdr, sep] + rows))

    if ev_enum:
        gap = ev_enum["score"] - best["ev"]["score"]
        print(f"\ngap to the exact optimum within the pool: {gap/1000:+.3f} ‰ relevance "
              f"({'pool optimum taken' if gap <= 0 else 'pool has a better set'})")
    print(f"unique-topic coverage: Top-K {topk['n_topics']} → MMR {mmr['n_topics']} → "
          f"QUBO {best['ev']['n_topics']} (of {len(TOPICS)}); "
          f"score gain over Top-K: {(best['ev']['score']-topk['score'])/1000:+.3f} "
          f"(+{100*(best['ev']['score']-topk['score'])/abs(topk['score']):.1f}%)")

    print(f"\n## packed context (p={best['price']}, score={best['ev']['score']/1000:.3f})")
    for i in sorted(best["ev"]["sel"], key=lambda k: -R[k]):
        print(f"   {i:2d}  {L[i]:4d} tok  R={R[i]/1000:4.1f}  {TITLE[i]}")
    over = [i for i in range(N) if R[i] >= 8500 and i not in best["ev"]["sel"]]
    print("   rejected as topic duplicates: " + ", ".join(f"#{i} {TITLE[i]}" for i in over))

    o = best["out"]
    print(f"\n## solver diagnostics (p={best['price']})")
    print(f"   best_energy={o['best_energy']:.2f}  greedy_energy={o['greedy_energy']:.2f} "
          f"greedy_gap_pct={o['greedy_gap_pct']}")
    print(f"   swap_acceptance_overall={o['swap_acceptance_overall']}, ladder="
          f"{[round(t,2) for t in o['temperatures']['ladder']]} (source={o['temperatures']['source']})")
    print(f"   flips_per_sec={o['flips_per_sec']:.3g} rounds_done={o['rounds_done']} "
          f"runtime_ms={o['runtime_ms']:.2f} time_budget_met={o['time_budget_met']} "
          f"warnings={o['warnings']}")
    print(f"   independent E recomputation: {best['energy_own']:.6f} vs solver {best['energy_solver']:.6f} "
          f"→ |diff|={best['energy_err']:.2e}")
    ident = verify_identity(best["model"])
    print(f"   identity score=−(E+C) (2000 random x): max|diff|={ident:.12f}")

    if not a.no_md:
        rep = {
            "n": N, "budget": BUDGET, "pairs": len(PAIRS), "seed": SEED,
            "budget_ms": BUDGET_MS, "replicas": REPLICAS,
            "best_price": best["price"],
            "best_energy": o["best_energy"], "energy_own": best["energy_own"],
            "energy_abs_diff": best["energy_err"], "identity_max_abs_diff": ident,
            "greedy_energy": o["greedy_energy"], "greedy_gap_pct": o["greedy_gap_pct"],
            "swap_acceptance_overall": o["swap_acceptance_overall"],
            "temperatures": o["temperatures"], "flips_per_sec": o["flips_per_sec"],
            "rounds_done": o["rounds_done"], "runtime_ms": o["runtime_ms"],
            "time_budget_met": o["time_budget_met"], "warnings": o["warnings"],
            "scan": [{k: (v if not isinstance(v, dict) else None)
                      for k, v in r.items() if k in
                      ("price", "energy_solver", "energy_own", "energy_err",
                       "gap_vs_greedy_pct", "local_opt")}
                     | {"tokens_raw": sum(L[i] for i in r["raw"]),
                        "score_feas_permille": r["ev"]["score"],
                        "n_chunks": r["ev"]["n_chunks"], "n_topics": r["ev"]["n_topics"]}
                     for r in runs],
            "methods": {k: {kk: vv for kk, vv in v.items() if kk != "sel"} | {
                "sel": sorted(v["sel"])} for k, v in
                [("topk", topk), ("mmr", mmr), ("qubo_raw", eval_sel(best["raw"])),
                 ("qubo_feas", best["ev"])] + ([("enum", ev_enum)] if ev_enum else [])},
            "enum_pool": pool, "dual_gap_permille": (ev_enum["score"] - best["ev"]["score"]) if ev_enum else None,
        }
        (RESULTS / "report.json").write_text(json.dumps(rep, indent=1))
        lines = ["# run results (generated by pack_context.py)", "",
                 "```", "\n".join([hdr, sep] + rows), "```", ""]
        for r in runs:
            lines.append(f"- p={r['price']}: E={r['energy_solver']:.2f}, our recomputation "
                         f"{r['energy_own']:.2f} (diff {r['energy_err']:.1e}), raw tokens "
                         f"{sum(L[i] for i in r['raw'])}, score after repair/fill "
                         f"{r['ev']['score']/1000:.3f}, {r['ev']['n_topics']} topics, {r['local_opt']}")
        (RESULTS / "report.md").write_text("\n".join(lines) + "\n")
        print(f"\nwrote: {RESULTS}/ (qb_in_p*.json, solver_p*.json, report.json, report.md)")


if __name__ == "__main__":
    main()
