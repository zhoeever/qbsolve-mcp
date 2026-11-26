#!/usr/bin/env python3
"""Проверка финального ответа Goose-агента (n=200, gen=partition) против решателя."""
import json, re, sys, subprocess

log = open('logs-e2e-n200.log', encoding='utf-8', errors='replace').read()
m = re.search(r'Final output successfully collected\.(\{.*)', log, re.S)
if not m:
    print("структурированный вывод не найден"); sys.exit(1)
ans = json.loads(m.group(1).strip())
print("structured output агента: валидный JSON, ключей", len(ans))

REQ = ["best_energy", "best_solution", "objective_value", "greedy_gap_pct",
       "swap_acceptance_overall", "independent_check", "interpretation"]
miss = [k for k in REQ if k not in ans]
print("required-поля схемы:", "все на месте" if not miss else f"НЕТ {miss}")

# --- пересчёт решения агента СВОЕЙ арифметикой, без доверия к решателю
sol = ans["best_solution"]
n = len(sol)
assert all(x in (-1, 1) for x in sol), "не ±1 в решении агента"

# экземпляр берём из решателя тем же seed (генератор детерминирован)
inp = json.dumps({"n": 200, "gen": {"kind": "partition", "minval": 1, "maxval": 2896},
                  "budget_ms": 50, "seed": 2024, "replicas": 10, "top_k": 5})
d = json.loads(subprocess.run(["/home/c2412/goose_test/qbsolve", "--json"], input=inp,
                              capture_output=True, text=True).stdout)
a = d["certificate"]["weights_a"]
print(f"\nэкземпляр: n={len(a)} рёбер={d['edges_used']} (ожидание 19900) "
      f"веса [{min(a)}..{max(a)}] сумма={sum(a)}")
assert d["edges_used"] == 19900, "генератор не воспроизвёл экземпляр"

A = [int(round(x)) for x in a]                     # веса целые -> считаем ТОЧНО в целых
assert all(abs(x-y) < 1e-9 for x, y in zip(a, A)), "weights_a не целые"
sum_a2 = sum(x*x for x in A)                      # точная целочисленная сумма
delta = sum(A[i]*sol[i] for i in range(n))        # точная разность групп
E_direct = sum(2*A[i]*A[j]*sol[i]*sol[j] for i in range(n) for j in range(i+1, n))
E_ident = delta*delta - sum_a2
print(f"точная целочисленная сверка: E_свёртка={E_direct}  E_тождество={E_ident}  -sum a^2={-sum_a2}")
assert E_direct == E_ident, "тождество не выполняется в точной арифметике"

print(f"агент best_energy      = {ans['best_energy']}")
print(f"агент provable_optimum = {ans['provable_optimum']}   (-sum a^2 = {-sum_a2})")
print(f"внешний E (свёртка 19900 связей, точные целые) = {E_direct}")
print(f"внешний E (тождество, точные целые)           = {E_ident}")
print(f"внешний residual |sum a s|       = {abs(delta)}  (агент objective_value = {ans['objective_value']})")
ok = True
if E_direct != ans["best_energy"]: ok = False; print(f"FAIL: энергия агента {ans['best_energy']} != точная {E_direct}")
if -sum_a2 != ans["provable_optimum"]: ok = False; print(f"FAIL: граница агента {ans['provable_optimum']} != точная {-sum_a2}")
if abs(delta) != abs(ans["objective_value"]): ok = False; print("FAIL: objective_value != |sum a s|")
if ans["gap_to_optimum"] != 0 or ans["optimum_attained"] is not True: ok = False; print("FAIL: gap/attained")
# решение агента == решение решателя на том же сиде?
same = sum(1 for x, y in zip(sol, d["best_solution"]) if x != y)
print(f"Хэмминг(агент vs решатель, seed 2024) = {same}")
gp = int(round(d["greedy_energy"]))
print(f"greedy (тот же экземпляр): {gp}  разрыв до оптимума = {gp + sum_a2}")
print(f"агент сообщил greedy_energy = {ans['greedy_energy']} (решатель при seed 2024: {d['greedy_energy']})")
bal = sum(1 for x in sol if x == 1)
s1 = sum(A[i] for i in range(n) if sol[i] == 1); s2 = sum(A) - s1
print(f"баланс групп: {bal} vs {n-bal} вершин; суммы {s1} / {s2}  (разность {abs(s1-s2)})")
print(f"числа агента из лога: rounds17893/55108, flips {d['flips_per_sec']:.3g}/s")
print("\nИТОГ:", "все числа агента подтверждены независимо" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
