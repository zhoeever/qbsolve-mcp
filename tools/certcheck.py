#!/usr/bin/env python3
"""Independent (external) verification of qbsolve's certificate mode.
Trusts nothing in the solver's out-fields except best_solution: it recomputes the energy and the
bound with its own arithmetic from the certificate data (weights_a / edges+sides)."""
import json, sys, itertools

def E_ising(n, h, edges, s):
    E = sum(h[i]*s[i] for i in range(n))
    for u, v, w in edges:
        E += w*s[u]*s[v]
    return E

def vec(v):
    """qbsolve returns '+/-' strings once n>256 (arrays up to 256; `want_solutions:true` forces
    arrays always) -- both shapes are legal. Unknown characters raise rather than being silently
    mapped to -1, which would fabricate a plausible-looking energy."""
    if isinstance(v, str):
        return [{'+': 1, '-': -1}[c] for c in v]
    return [int(x) for x in v]

def check(path):
    try:
        raw = open(path, encoding='utf-8').read()
    except OSError as e:
        print(f"--- {path}: cannot read: {e}")
        return False
    d = json.loads(raw)                      # strict: fails on malformed JSON
    ok = True
    def bad(msg):
        # batch mode prints several files: a FAIL without its path is unactionable
        nonlocal ok; ok = False; print(f"  FAIL [{path}]: {msg}")
    if d.get('ok') is False:
        bad(f"solver refused the task: {d.get('error', 'no error field')}")
        return False
    if 'certificate' not in d or 'n' not in d or 'best_solution' not in d:
        # a plain task (no gen) is a legitimate qbsolve output; it just has nothing to certify
        bad("no 'certificate'/'n'/'best_solution' - certcheck verifies gen-mode benchmarks only; "
            "for a plain task recompute E from h/edges yourself "
            "(see examples/rag-context-packing/README.md)")
        return False
    n = d['n']; c = d['certificate']; kind = c['kind']
    sol = d['best_solution']
    try:
        s = vec(sol)
    except (KeyError, ValueError) as e:
        bad(f"best_solution is not a +-1 array or a '+/-' string: {e}")
        return False
    if len(s) != n: bad(f"solution of length {len(s)} != n={n}")
    if any(x not in (-1, 1) for x in s): bad("solution contains a value other than +/-1")

    opt = c['provable_optimum']; be = d['best_energy']
    print(f"--- {path}: kind={kind} n={n} edges_used={d.get('edges_used')} "
          f"runtime={d['runtime_ms']:.0f}ms budget_met={d['time_budget_met']}")
    print(f"    best_energy      = {be:.10g}")
    print(f"    provable_optimum = {opt:.10g}   ({c['optimum_expr']})")
    print(f"    gap_to_optimum   = {c['gap_to_optimum']:.6g}  gap_rel={c['gap_rel']:.3g}  attained={c['attained']}")

    if kind == 'partition':
        a = c['weights_a']
        if len(a) != n: bad(f"weights_a of length {len(a)} != n")
        E = E_ising(n, [0.0]*n,
                    [(i, j, 2.0*a[i]*a[j]) for i, j in itertools.combinations(range(n), 2)], s)
        sum_a2 = float(sum(x*x for x in a))
        lower = -sum_a2
        delta = abs(sum(a[i]*s[i] for i in range(n)))
        if abs(E-be) > 1e-6*max(1.0, abs(be)): bad(f"external recomputed E={E:.10g} != best_energy={be:.10g}")
        if abs(lower-opt) > 1e-6*max(1.0, abs(opt)): bad(f"bound -sum a^2={lower:.10g} != provable_optimum={opt:.10g}")
        if abs(delta-c['residual_delta']) > 1e-9: bad(f"residual_delta disagrees: {delta} vs {c['residual_delta']}")
        if abs(sum_a2-c['sum_a2']) > 1e-6: bad("sum_a2 disagrees")
        print(f"    sum a_i^2        = {sum_a2:.10g}   (certificate says {c['sum_a2']:.10g})")
        print(f"    |sum a_i s_i|    = {delta:.6g}   (0 == perfect balance; {100*delta/c['sum_a']:.4f}% of the total)")
        print(f"    values a_i       = [{min(a)}..{max(a)}], total {c['sum_a']:.0f}")
        if be < opt - 1e-6*max(1.0, abs(opt)): bad("ENERGY BELOW the proven bound - certificate is invalid!")

    else:  # bipartite
        es = c['edges']; sides = c['sides']
        if len(es) != d['edges_used']: bad(f"echo of {len(es)} edges != edges_used {d['edges_used']}")
        if len(sides) != n: bad("sides not of length n")
        h = d.get('h') or [0.0]*n
        E = E_ising(n, h, es, s)
        sum_abs = float(sum(abs(w) for _, _, w in es))
        uncut = sum(abs(w) for u, v, w in es if s[u] == s[v])
        uncut_e = sum(1 for u, v, w in es if s[u] == s[v])
        lower = -sum_abs
        if any(sides[u] == sides[v] for u, v, _ in es): bad("an edge lies inside a side -> graph is not bipartite")
        if any(w <= 0 for _, _, w in es): bad("a non-positive J exists -> the MaxCut identity does not apply")
        if abs(E-be) > 1e-6*max(1.0, abs(be)): bad(f"external recomputed E={E:.10g} != best_energy={be:.10g}")
        if abs(lower-opt) > 1e-6*max(1.0, abs(opt)): bad(f"-sum|w|={lower:.10g} != provable_optimum={opt:.10g}")
        if abs(-sum_abs+2*uncut-be) > 1e-6*max(1.0, abs(be)): bad("identity E = -sum|w|+2*uncut does not hold")
        if abs(uncut-c['uncut_weight_abs']) > 1e-9: bad(f"uncut {uncut} != {c['uncut_weight_abs']}")
        if uncut_e != c['uncut_edges']: bad("uncut_edges disagrees")
        print(f"    sum|w|           = {sum_abs:.10g}   (certificate says {c['edges_total_abs_w']:.10g})")
        print(f"    cut edges        = {len(es)-uncut_e}/{len(es)}   uncut {uncut_e} (weight {uncut:.6g})")
        # triviality guard: "all +1" must NOT come out better
        trivial = E_ising(n, h, es, [1]*n)
        print(f"    E(all +1)        = {trivial:.10g}  (trivial configuration, must be WORSE: {trivial > be})")
        if trivial <= be: bad("the trivial configuration is no worse - the task is degenerate")
        if be < lower - 1e-6*max(1.0, abs(lower)): bad("ENERGY BELOW the proven bound - certificate is invalid!")

    for key in ('greedy_energy', 'greedy_gap_pct', 'flips_per_sec', 'swap_acceptance_overall'):
        if key not in d: bad(f"missing {key}")
    sa = d['swap_acceptance']
    # only 'pt' has a ladder; for sa/sb/tabu the field is present but null
    if sa is None:
        if d.get('algo', 'pt') == 'pt': bad("pt run without a swap_acceptance vector")
    elif len(sa) != d['replicas']-1: bad(f"swap_acceptance of length {len(sa)} != replicas-1")
    sq = d['solutions']
    es_set = [x['energy'] for x in sq]
    # these carry the same two shapes as best_solution, so map them too (this is what used to die
    # on any n>256 run with top_k>1: a str reaches E_ising and h[i]*s[i] multiplies a float by a char)
    try:
        sv = [vec(x['solution']) for x in sq]
    except (KeyError, ValueError, TypeError) as e:
        bad(f"solutions[].solution is unparsable: {e}")
        sv = None
    cfgs = [tuple(x) for x in sv] if sv else [tuple(x['solution']) for x in sq]
    if len(set(cfgs)) != len(cfgs): bad("top_k contains duplicate CONFIGURATIONS (uniqueness is over spins!)")
    # identical energies are legitimate: partition has many exact splits
    if es_set != sorted(es_set): bad("top_k is not sorted by energy")
    if abs(es_set[0]-be) > 1e-9: bad("solutions[0] != best_energy")
    if sv and any(abs(x['energy']-E_ising(n, d.get('h') or [0.0]*n,
                                   c.get('edges', []) if kind != 'partition' else [], v)) > 1e-6*max(1, abs(x['energy']))
                  for x, v in zip(sq, sv)) and kind != 'partition':
        bad("one of the top_k energies does not match the external recomputation")
    print(f"    greedy_energy    = {d['greedy_energy']:.10g} (gap {d['greedy_gap_pct']:.4f}%) "
          f"| swaps {d['swap_acceptance_overall']:.4f} | flips/s {d['flips_per_sec']:.4g} "
          f"| rounds {d['rounds_done']} | top_k energies {[round(x,4) for x in es_set]}")
    print("    VERDICT:", "OK" if ok else "PROBLEMS")
    return ok

paths = sys.argv[1:]
if not paths:
    print("usage: python3 tools/certcheck.py <solver-output.json> [...]\n"
          "the files must come from a gen-mode run (qbsolve --json with {\"gen\": {...}}):\n"
          "that is the only case with a provable bound to check. Exit 0 = all certificates hold.",
          file=sys.stderr)
    sys.exit(2)
# not all(): it short-circuits, so a batch run would report the first bad file and never look at
# the rest -- exactly what you do not want from a release gate
allok = all([check(p) for p in paths])
print("\n=== ALL FILES:", "OK" if allok else "PROBLEMS FOUND", "===")
sys.exit(0 if allok else 1)
