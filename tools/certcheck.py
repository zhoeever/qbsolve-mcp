#!/usr/bin/env python3
"""Независимая (внешняя) верификация certificate-режима qbsolve.
Ничего не доверяет out-полям решателя, кроме best_solution: энергию и границу
пересчитывает по данным сертификата (weights_a / edges+sides) своей арифметикой."""
import json, sys, itertools

def E_ising(n, h, edges, s):
    E = sum(h[i]*s[i] for i in range(n))
    for u, v, w in edges:
        E += w*s[u]*s[v]
    return E

def check(path):
    raw = open(path, encoding='utf-8').read()
    d = json.loads(raw)                      # strict: упадёт на битом JSON
    ok = True
    def bad(msg):
        nonlocal ok; ok = False; print("  FAIL:", msg)
    n = d['n']; c = d['certificate']; kind = c['kind']
    sol = d['best_solution']
    s = sol if isinstance(sol, list) else [int(x) for x in sol]
    if len(s) != n: bad(f"решение длины {len(s)} != n={n}")
    if any(x not in (-1, 1) for x in s): bad("в решении есть не ±1")

    opt = c['provable_optimum']; be = d['best_energy']
    print(f"--- {path}: kind={kind} n={n} edges_used={d.get('edges_used')} "
          f"runtime={d['runtime_ms']:.0f}ms budget_met={d['time_budget_met']}")
    print(f"    best_energy      = {be:.10g}")
    print(f"    provable_optimum = {opt:.10g}   ({c['optimum_expr']})")
    print(f"    gap_to_optimum   = {c['gap_to_optimum']:.6g}  gap_rel={c['gap_rel']:.3g}  attained={c['attained']}")

    if kind == 'partition':
        a = c['weights_a']
        if len(a) != n: bad(f"weights_a длины {len(a)} != n")
        E = E_ising(n, [0.0]*n,
                    [(i, j, 2.0*a[i]*a[j]) for i, j in itertools.combinations(range(n), 2)], s)
        sum_a2 = float(sum(x*x for x in a))
        lower = -sum_a2
        delta = abs(sum(a[i]*s[i] for i in range(n)))
        if abs(E-be) > 1e-6*max(1.0, abs(be)): bad(f"внешний пересчёт E={E:.10g} != best_energy={be:.10g}")
        if abs(lower-opt) > 1e-6*max(1.0, abs(opt)): bad(f"граница -sum a^2={lower:.10g} != provable_optimum={opt:.10g}")
        if abs(delta-c['residual_delta']) > 1e-9: bad(f"residual_delta расходится: {delta} vs {c['residual_delta']}")
        if abs(sum_a2-c['sum_a2']) > 1e-6: bad("sum_a2 расходится")
        print(f"    sum a_i^2        = {sum_a2:.10g}   (в сертификате {c['sum_a2']:.10g})")
        print(f"    |sum a_i s_i|    = {delta:.6g}   (0 == идеальный балансировка; {100*delta/c['sum_a']:.4f}% от суммы)")
        print(f"    числа a_i        = [{min(a)}..{max(a)}], сумма {c['sum_a']:.0f}")
        if be < opt - 1e-6*max(1.0, abs(opt)): bad("ENERGY НИЖЕ доказанной границы — сертификат неверен!")

    else:  # bipartite
        es = c['edges']; sides = c['sides']
        if len(es) != d['edges_used']: bad(f"эхо {len(es)} рёбер != edges_used {d['edges_used']}")
        if len(sides) != n: bad("sides не длины n")
        h = d.get('h') or [0.0]*n
        E = E_ising(n, h, es, s)
        sum_abs = float(sum(abs(w) for _, _, w in es))
        uncut = sum(abs(w) for u, v, w in es if s[u] == s[v])
        uncut_e = sum(1 for u, v, w in es if s[u] == s[v])
        lower = -sum_abs
        if any(sides[u] == sides[v] for u, v, _ in es): bad("есть ребро внутри доли -> граф не двудольный")
        if any(w <= 0 for _, _, w in es): bad("есть неположительный J -> тождество MaxCut не работает")
        if abs(E-be) > 1e-6*max(1.0, abs(be)): bad(f"внешний пересчёт E={E:.10g} != best_energy={be:.10g}")
        if abs(lower-opt) > 1e-6*max(1.0, abs(opt)): bad(f"-sum|w|={lower:.10g} != provable_optimum={opt:.10g}")
        if abs(-sum_abs+2*uncut-be) > 1e-6*max(1.0, abs(be)): bad("тождество E = -sum|w|+2*uncut не выполняется")
        if abs(uncut-c['uncut_weight_abs']) > 1e-9: bad(f"uncut {uncut} != {c['uncut_weight_abs']}")
        if uncut_e != c['uncut_edges']: bad("uncut_edges расходится")
        print(f"    sum|w|           = {sum_abs:.10g}   (в сертификате {c['edges_total_abs_w']:.10g})")
        print(f"    разрезано рёбер  = {len(es)-uncut_e}/{len(es)}   неразрезано {uncut_e} (вес {uncut:.6g})")
        # тривиальность проверки: "все +1" НЕ должно быть лучше
        trivial = E_ising(n, h, es, [1]*n)
        print(f"    E(все +1)        = {trivial:.10g}  (тривиальная конфигурация, должна быть ХУЖЕ: {trivial > be})")
        if trivial <= be: bad("тривиальная конфигурация не хуже — задача вырождена")
        if be < lower - 1e-6*max(1.0, abs(lower)): bad("ENERGY НИЖЕ доказанной границы — сертификат неверен!")

    for key in ('greedy_energy', 'greedy_gap_pct', 'flips_per_sec', 'swap_acceptance_overall'):
        if key not in d: bad(f"нет {key}")
    sa = d['swap_acceptance']
    if len(sa) != d['replicas']-1: bad(f"swap_acceptance длиной {len(sa)} != replicas-1")
    sq = d['solutions']
    es_set = [x['energy'] for x in sq]
    cfgs = [tuple(x['solution']) for x in sq]
    if len(set(cfgs)) != len(cfgs): bad("top_k содержит дубли КОНФИГУРАЦИЙ (уникальность по спинам!)")
    # одинаковые энергии допустимы: у partition много точных разбиений
    if es_set != sorted(es_set): bad("top_k не отсортирован по энергии")
    if abs(es_set[0]-be) > 1e-9: bad("solutions[0] != best_energy")
    if any(abs(x['energy']-E_ising(n, d.get('h') or [0.0]*n,
                                   c.get('edges', []) if kind != 'partition' else [], x['solution'])) > 1e-6*max(1, abs(x['energy']))
           for x in sq) and kind != 'partition':
        bad("энергия одного из top_k не совпадает с внешним пересчётом")
    print(f"    greedy_energy    = {d['greedy_energy']:.10g} (gap {d['greedy_gap_pct']:.4f}%) "
          f"| swaps {d['swap_acceptance_overall']:.4f} | flips/s {d['flips_per_sec']:.4g} "
          f"| rounds {d['rounds_done']} | top_k energies {[round(x,4) for x in es_set]}")
    print("    ИТОГ:", "OK" if ok else "ПРОБЛЕМЫ")
    return ok

allok = all(check(p) for p in sys.argv[1:])
print("\n=== ВСЕ ФАЙЛЫ:", "OK" if allok else "ЕСТЬ ПРОБЛЕМЫ", "===")
sys.exit(0 if allok else 1)
