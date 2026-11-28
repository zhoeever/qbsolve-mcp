# qbsolve-mcp

[![build + verify](https://github.com/zhoeever/qbsolve-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/zhoeever/qbsolve-mcp/actions/workflows/ci.yml)
[![release](https://img.shields.io/github/v/release/zhoeever/qbsolve-mcp)](https://github.com/zhoeever/qbsolve-mcp/releases)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Zero-dependency combinatorial optimisation solver for **Ising** and **native QUBO** models, written
in pure C + OpenMP, with a JSON-RPC **MCP (Model Context Protocol)** server built into the binary.
Version **1.3**.

It exists so that an AI agent (Goose, Claude Code, Codex CLI) - or a plain shell script - can get a
deterministic, near-optimal answer to `argmin E(x)` in one JSON call, without a Python/C++ runtime,
a package manager, or a GPU.

## Highlights

- **Single file, zero external dependencies.** `qbsolve.c` only; built-in JSON parser/serializer and
  MCP `stdio` server. Links against `libc`, `libm`, `libomp` and nothing else.
- **Warning-free strict build.** `clang -O2 -march=native -fopenmp -Wall -Wextra -Werror` compiles
  clean; the same command is the whole `Makefile`.
- **Four engines behind one field** (`algo`): `pt` parallel tempering (default), `sa` annealing,
  `sb` discrete simulated bifurcation (Toshiba/Ueda symplectic dynamics), `tabu` tabu search.
- **Native QUBO input** (`"qubo": [[u,v,w],...]` over `x_i in {0,1}`), converted to Ising *exactly*,
  with the answer returned in the caller's own currency (`qubo_energy`, `best_x`).
- **Self-calibrating temperature ladder** (Feedback-Optimized PT): the ladder is tuned inside the
  first 10% of the budget (15% of the rounds when `rounds > 0`) against the tie-free swap
  acceptance, target corridor 0.25..0.65.
- **Throughput** (8 threads, `i3-1215U`), measured spin updates per second on the dense `K200`
  partition instance: `tabu` ~2.5e7, `sb` ~2.9e7, `pt` ~2.0e7, `sa` ~7.6e6. On the sparse bipartite
  instance: `sb` ~9.4e8, `tabu` ~5.3e8, `pt` ~5.5e7, `sa` ~4.8e7.
- **Verified.** Proven ground state attained on `n=200` number partitioning (`K200`, 19,900
  couplings) and on bipartite MaxCut (`n=200`, 398 edges); 96 benchmark runs (4 engines x 3 budgets x
  3 seeds x 2 instances) with the certificates re-checked by an independent verifier - see
  [RESULTS-n200.md](RESULTS-n200.md).
- **Measured against other people's instances.** On DIMACS Gset MaxCut, `pt` is within 0.10% of the
  published best-known cuts at a 10 s budget and exact on G1 (11,624, 3/3 seeds at 60 s) and G11
  (564); where it loses, the loss is written down too - `sb` is 4.61% off on G11, and 6x more time on
  G14 bought one edge. See *Third-party instances* below.

## Quick start

```bash
make
make test          # selftest + jsonselftest (the C suites)
make check         # + the text-hygiene gate and the end-to-end MCP probe
```

Everything is one JSON object on stdin, one JSON object on stdout:

```bash
echo '{"n": 4, "h": [-1, -1, 1, 1], "edges": [[0, 1, 2], [2, 3, 2]], "budget_ms": 100}' | ./qbsolve --json
```

Other modes of the binary: `./qbsolve --mcp` (MCP server on stdio), `./qbsolve jsonschema` (the full
input/output contract as JSON), `./qbsolve selftest` / `./qbsolve jsonselftest` (regression suites),
`./qbsolve bench` (internal energy-kernel benchmark).

## Inputs: exactly one task source

| source | domain | fields |
|---|---|---|
| Ising | `s_i in {-1,+1}` | `n`, `h[]`, `edges[[u,v,w]]` |
| **QUBO** | `x_i in {0,1}` | **`qubo[[u,v,w]]`** (1.3) |
| benchmark | either | `gen {kind, maxval, minval, m, wmin, wmax}` |

The three are mutually exclusive; mixing them is a clean `ok:false` answer, not a silent choice.
`gen` builds a hard instance *inside* the solver and ships a provable optimum in `certificate`.

### QUBO (new in 1.3)

`"qubo"` is a list of monomials `[u, v, w]` meaning `w * x_u * x_v` with binary `x`. `[u, u, w]` is
the linear term `w * x_u`. The conversion is exact, not a relaxation - with `x_i = (1 - s_i) / 2`:

```
w * x_u * x_v  =  (w/4) s_u s_v - (w/4) s_u - (w/4) s_v + w/4      (u != v)
w * x_u        =  -(w/2) s_u + w/2
```

so `E_qubo(x) = E_ising(s) + C` for **every** assignment, with `C = sum_{u<v} w/4 + sum_u w/2`
reported as `qubo.constant_shift_c`. `n` may be omitted (it is then inferred from the largest index,
and the answer warns you that it was).

```bash
./qbsolve --json <<'EOF'
{"qubo": [[0,1,-3],[1,2,-3],[2,3,-3],[3,4,-3],[4,5,-3],[5,6,-3],[6,7,-3],[7,8,-3],[8,9,-3],
          [0,9,-2],[2,2,-1],[7,7,2],[1,4,1.5],[4,4,-0.25],[3,8,2]],
 "algo": "pt", "rounds": 200, "seed": 2024}
EOF
```

```json
{
  "ok": true, "n": 10, "engine": "qbsolve 1.3", "algo": "pt",
  "best_energy": -18.75,
  "qubo_energy": -24.75,
  "best_x": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
  "qubo": {"used": true, "terms": 15, "linear_terms": 3, "constant_shift_c": -6,
           "best_x_format": "array",
           "mapping": "x_i=(1-s_i)/2 => E_qubo(x) = E_ising(s) + C, C = sum_{u<v} w/4 + sum_u w_u/2"}
}
```

`best_x` is an array of `n` `0`/`1` ints while `n <= 256`, and a compact `"0101..."` string above it
(`qubo.best_x_format` says which). `best_energy` stays in the Ising basis; `qubo_energy` is the
objective you asked about, and every entry of `solutions[]` carries its own `qubo_energy` too.

Both the mapping identity and the optimum are cross-checked against a brute-force enumeration in
`jsonselftest`, and independently in Python over the full `2^10` cube (`tools/bench13.py`).

### Two solution shapes, both legal

`best_solution` / `solutions[]` come back as an array of `n` ints while `n <= 256` and as a compact
`"+"/"-"` string of length `n` above it (`solution_format: array|string`; the switch is
`as_array = want_solutions || n <= 256`). Pass `"want_solutions": true` to force arrays. A consumer
must map `'+' -> +1`, `'-' -> -1` rather than feed characters to `int()`.

## Algorithms

| `algo` | what it is | use it when |
|---|---|---|
| `pt` | parallel tempering, `replicas` chains, geometric ladder, nearest-neighbour swaps | default; strongest general purpose, and the only one with the ladder diagnostics |
| `sa` | one chain, log cooling `t_max -> t_min` | cheapest per flip, baseline comparisons; `replicas: 1` is the same thing |
| `sb` | discrete simulated bifurcation (Toshiba, Ueda et al. 2020): `dx/dt = y`, `dy/dt = (a - c(t)H)x - c(t)(grad E)/F`, `c(t) = 1 - t/T`, semi-implicit (symplectic) Euler with an adaptive step, sign readout, greedy quench | very large sparse graphs, and as an independent second opinion - its search is continuous, so it errs differently |
| `tabu` | tabu search over the full `n`-flip neighbourhood, dynamic tenure around `max(7, n/10)`, aspiration criterion, restart kicks | dense instances where a deterministic local search plus memory is enough; fastest to the first good answer |

All four honour `top_k` (unique near-optimal configurations, sorted), `seed`, `rounds`,
`budget_ms`, `init`, `warm_greedy`, and all four accept a `qubo` task. `pt`'s ladder calibration
runs only for `algo: "pt"`.

`sb` and `tabu` are single-walk searches, so on an easy or strongly degenerate instance every chain
lands on the same configuration and the pool would otherwise come back half empty. The remaining
slots are then completed by a **top_k harvest**: all single flips of the best configuration in
ascending energy order, then pairs of the most promising flips (the pair energy is exact,
`dE(i,j) = dE(i) + dE(j) + 4 J_ij s_i s_j`), each one re-evaluated with the full energy function and
entered through the same duplicate filter. The harvest cannot move `best_energy`, uses no random
numbers, is capped by the graph size, and stops as soon as the next candidate can no longer beat the
tail of the pool. It is reported as `graph_stats.solutions_harvested` plus a line in `notes`. On a
field-dominated `n=6` instance the harvested pool equals the exhaustively enumerated 5 best
configurations - `jsonselftest` checks exactly that, and cross-checks every emitted energy against an
independent recomputation.

Per-engine diagnostics appear only for that engine: `sb: {model, a, t_total, dt_adaptive, dt_first,
dt_last, fscale, hnorm, steps, trajectories, renormalisations, velocity_clamps, quench,
quench_improved, quench_gain_mean}` and `tabu: {tenure_target, tenure_start, tenure_end, iterations,
aspirations, tabu_blocked_moves, restarts, mean_tabu_window}`.

The SB integration constants (`a = 1`, `T = 200`, `dt <= 0.05`, 40000 steps/trajectory, quench on)
are compile-time `#define`s in 1.3, not request parameters; the numbers above are the published
discrete-SB recipe.

```bash
# tabu search, 10 best distinct configurations, reproducible
echo '{"n":200,"gen":{"kind":"partition","maxval":2890,"minval":26},"algo":"tabu","rounds":2000,"seed":2024,"top_k":10}' | ./qbsolve --json

# simulated bifurcation under a wall-clock budget
echo '{"n":200,"gen":{"kind":"bipartite","m":398,"wmin":1,"wmax":9},"algo":"sb","budget_ms":250,"seed":2024}' | ./qbsolve --json
```

## Temperature ladder: feedback calibration

If neither `t_min` nor `t_max` is given, the ladder starts from the graph-statistics estimate
(`t_max = mean|local field| / 3`, `t_min = 0.02 * mean|local field|`) and is then **closed-loop
calibrated**: a slice of the budget is spent probing, the *effective* swap acceptance is measured
(exact energy ties excluded - on dense instances ties would otherwise saturate the metric and make
a fine ladder look healthy, or a bad one look fine), and the centre/span of the ladder are moved
towards target 0.45 with `widen / narrow / Lmin / Lmax` corrections. The budget is 10% of
`budget_ms`, or 15% of `rounds` when `rounds > 0` (so that a deterministic run stays deterministic).
The probe counters are reset afterwards, so the reported acceptance describes the calibrated ladder.

`temperatures.source` tells you what happened: `auto` (estimate used as-is, e.g. too little budget
to probe), `auto-feedback` (calibrated), `input` (both ends given - no calibration, no advice),
`mixed` (one end pinned, the other calibrated). `temperatures.calibration` carries the whole trace:
`from`, `corridor`, `target`, `budget`, `steps`, `history[]` with
`{t_min, t_max, acceptance, effective, ties, cold_half, hot_half, action}`, `converged`,
`tie_dominated` and, when the last probe overshot and an earlier measured ladder was restored
instead, `ladder_restored_from_step`.

Warnings are deliberately asymmetric: the corridor is *not* a hard invariant of a long run, because
acceptance legitimately decays as replicas freeze into ground states. A run whose acceptance stays
inside 0.25..0.65 says the ladder is healthy; a run whose acceptance collapses to ~0 or saturates
to ~1 over a large sample says it is not, and only then does the solver suggest passing
`t_min`/`t_max`. Measured over a grid of 60 runs (2 instances x 6 round budgets x 5 seeds,
`tools/ladder_warnrate.py`, table in `RESULTS-n200.md` section 9): **0 corridor warnings**, full-run
tie-free acceptance inside the corridor in 38/60 (15 of the 22 misses are at `rounds <= 80`, where the
whole-run average is dominated by the hot end of an anneal that never reaches the cold end), and the
proven optimum reached in 48/60. Neither these runs nor the 24 `pt` runs of the main benchmark
produced a single corridor warning. The calibrated ladder also strictly beat the pinned estimate on the hard
instance - 45/75 paired runs exact vs 15/75, paired sign test p < 1e-4 (`tools/ladder_ab.py`).

## Determinism

- `rounds > 0` + `seed` => bit-identical output for identical input, on the same machine, for all
  four engines (verified: 24/24 repeated requests in `tools/bench13.py`, plus explicit A/B repeat
  checks in `jsonselftest`). The wall-clock budget does not then affect the answer.
- `budget_ms` mode (`rounds: 0`) is **anytime**: it always returns a valid answer within the budget,
  and `deterministic: false` says the result depends on machine speed. `seed` still fixes the RNG.
- `swap_acceptance`, `runtime_ms`, `flips_per_sec` are diagnostics; under `rounds > 0` the search
  itself is reproducible, and the diagnostics are too (they are counters, not timers).

## MCP

```bash
./qbsolve --mcp
```

`initialize` reports `serverInfo.version = "1.3"`. Two tools: `qb_solve` (solve a task) and
`qb_schema` (return the contract as a resource). `tools/list` publishes `qb_solve.inputSchema`
- which is validated against the parser by `jsonselftest` and exercised end-to-end by
`tools/mcp_probe.py` (68 checks: framing, `initialize`, both tools, QUBO over MCP for all four
engines, pinned-vs-feedback ladder, `qubo` + `h` rejection, out-of-range index rejection).

The recipe `recipes/qbsolve.yaml` is at `1.3.0`: it exposes `algo` as a parameter, tells the agent to
pass a QUBO natively instead of converting it by hand, and describes the calibration block and the
`sb` / `tabu` diagnostics among the fields to read.

Goose recipe (resolved relative to the recipe file, so any clone location works):

```bash
GOOSE_MODE=auto goose run --recipe recipes/qbsolve.yaml \
  --params task='Solve a balanced number partitioning problem via qb_solve' \
  --params budget_ms=500
```

## Benchmarks and verification

- [RESULTS-n200.md](RESULTS-n200.md) - the full acceptance record: `n=200` number partitioning
  (`K200`, 19,900 couplings) and bipartite MaxCut, `pt` / `sa` / `sb` / `tabu` compared at equal
  wall-clock **and** equal work, QUBO cross-checked against an independent enumeration, ladder
  calibration A/B, and what was broken and fixed along the way.
- `tools/bench13.py` regenerates `tools/bench13.json` (the numbers the tables are built from).
- `tools/mk_tables.py` renders those numbers into the markdown tables in `RESULTS-n200.md`.
- `tools/ladder_ab.py` - paired A/B of feedback calibration vs the pinned estimate.
- `tools/ladder_warnrate.py` - corridor-warning rate and acceptance over a rounds grid.
- `tools/certcheck.py` - external validator of the `certificate` block (recomputes the bound).
- `tools/verify_e2e.py` - exact-integer recomputation of a run's energy, independent of the solver.
- `tools/mcp_probe.py` - drives the real MCP stdio server (68 checks) and exits non-zero on any
  contract break.
- `tools/ascii_check.py` - the hygiene gate: refuses Cyrillic anywhere, refuses absolute host paths,
  and requires the documentation, the recipe and `tools/*.py` to be 7-bit ASCII (only the UTF-8
  vectors that the JSON-parser test feeds itself in `qbsolve.c`, and the typography inside
  `examples/`, are allowed to be non-ASCII). Run it with `-v` for the per-file detail.
- `./qbsolve jsonselftest` now runs 918 checks, 107 of them in the `[8]` output-purity section
  described in RESULTS section 11.1.

## Third-party instances: Gset MaxCut against published best-known values

Everything above this line is measured on instances the solver generates itself. That is the only
honest way to get a *provable* optimum, and also the easiest way to look strong, because nobody else
has to agree the instance is hard. So this section uses someone else's collection and someone else's
numbers.

Instances: the Gset MaxCut collection (Johnson & Trick), read from the public mirror
`0816keisuke/max-cut-problem-benchmark`, whose README publishes the best-known-solution (BKS) table
reproduced below. Ising mapping: `J_uv = +w` (antiferromagnetic), so
`MaxCut = (sum(w) - E) / 2`; this was checked on a unit-weight triangle (must give cut 2) and on a
signed two-edge path `(+5, -3)` (must give 5, i.e. the negative edge is deliberately left uncut).
All four instances have weights `+-1`, so the float32 CSR storage is exact here and is not part of
the result. Every cut below was recomputed from `best_solution` by the harness; the solver's own
`best_energy` field was not trusted. Budgets are wall-clock (`budget_ms`, `rounds: 0`, anytime),
one process at a time: 7 seeds at 1 s, 5 seeds at 10 s, 3 seeds at 60 s.

| Instance | n | edges | BKS | pt 1 s | pt 10 s | pt 60 s | tabu 1 s | tabu 10 s | sb 1 s | sb 10 s |
|---|---|---|---|---|---|---|---|---|---|---|
| G1 | 800 | 19,176 | 11,624 | 0.03% | 0.03% | **0.00%** (3/3) | 0.32% | 0.29% | 0.80% | 0.70% |
| G11 | 800 | 1,600 | 564 | 0.35% | **0.00%** (2/5) | - | 0.35% | 0.35% | 5.32% | 4.61% |
| G14 | 800 | 4,694 | 3,064 | 0.10% | 0.10% | 0.07% (0/3) | 0.46% | 0.46% | 3.20% | 2.97% |
| G22 | 2,000 | 19,990 | 13,359 | 0.06% | 0.03% | - | 1.58% | 0.68% | 1.43% | 1.37% |

What the numbers say, including the parts that do not flatter us:

- `pt` lands within 0.10% of the published best on all four graphs at a 10 s budget, hits the exact
  BKS on G1 (11,624) on all three 60 s seeds, and on G11 (564) on 2 of 5 10 s seeds. `pt` is the
  only engine that earns the word "default".
- The 60 s control on G14 is the interesting negative result: best 3,062 vs BKS 3,064 (0.07%), and
  the median stayed at 3,060 - exactly the 10 s median. Six times the budget bought one extra edge.
  That is the plateau of a single Markov chain, not a budget problem; more time is the wrong lever.
- `tabu` is 2-20x behind `pt` at equal wall-clock (G22: 0.68% vs 0.03%), and `sb` is worse still: on
  the `+-1` toroidal lattice G11 it is 4.61% off, which is not a competitive answer at any budget.
  The claim that `sb` and `tabu` are secondary engines now has third-party evidence behind it.
- A 0.03% gap on G1 is about six edges out of 19,176. The specialised MaxCut heuristics that produced
  these BKS values (GRASP / ILS with cluster moves, two decades of tuning on this single problem) live
  in exactly that range. We are near them on solution quality at a commodity budget; we are not near
  them on the worst instances, and we have no way to know how far from optimal 3,062 is.
- **No competing solver actually ran in this table.** MQLib was cloned and failed to build (missing
  `<iterator>` include under libc++); we did not patch a vendored dependency to make a competitor
  appear, so the comparator is the published BKS, not a reproduced run. Read the table as "distance
  to a known good solution", not as "beats solver X".

## Number partitioning against an exact MIP solver

The same honesty test applied to the instance family this repository is built around: `n = 200`
numbers in `[26, 2890]`, three generator seeds, whose optima are theorems via
`E(s) = (sum a_i s_i)^2 - sum a_i^2`. Comparator: HiGHS 1.16 through `highspy`, MILP
`min t` s.t. `t >= |sum a_i (2 x_i - 1)|`, `t` integer, `x` binary; `E* = t*^2 - sum a_i^2`.

| Instance (gen seed) | proven optimum | qbsolve pt 1 s | qbsolve pt 10 s | HiGHS |
|---|---|---|---|---|
| 2024 | -601,708,610 | 0.0000% | 0.0000% | exact, proved, 0.02 s |
| 7 | -525,221,576 | 0.0000% | 0.0000% | exact, proved, < 0.1 s |
| 12345 | -572,462,224 | 0.0000% | 0.0000% | exact, proved, < 0.1 s |

This is the sharpest criticism of our own benchmark set, so it belongs in the README rather than in a
private note: an off-the-shelf exact solver closes these instances at the root, because the LP bound
on `t` is 0 and any integral perfect partition is therefore certified instantly. `n = 200` partitioning
is not hard. It is an excellent *certificate* fixture - the optimum is checkable without trusting any
solver - and a poor difficulty demo. Anyone advertising a breakthrough on these numbers is selling you
the test fixture. On Gset MaxCut the situation inverts: at these sizes nobody has a lower bound, so a
"0.00% gap to BKS" is a claim about heuristics only, and `certificate` can report the externally
recomputable cut value but cannot claim optimality.

## Limitations, stated plainly

- The solver minimises; constraints must be encoded as penalties in the objective. `gen` instances
  have a provable optimum, so `gap_to_optimum` there is a real number, not an estimate.
- `sb` is not reliable on the dense `K200` partition instance: 0/3 seeds exact at 250 ms (gaps 100,
  36, 100), 1/3 at 1000 ms, 2/3 at 3000 ms (gaps 4, 0, 0), while `pt`, `sa` and `tabu` were exact in
  3/3 at every budget including 250 ms. On the sparse bipartite instance all four engines are exact at
  250 ms. Use `pt` as the default and `sb` as a second opinion, or where its throughput pays.
- The QUBO -> Ising map is exact, so the hardness of the QUBO is unchanged; penalty terms that are
  too large relative to the objective also stretch the temperature scale - pass `t_min`/`t_max`, or
  give the solver rounds, if you tune by hand.
- Weights are stored as float32 CSR: above `maxval ~ 4096` integer energies start rounding, and the
  solver warns when it can see the risk.
- `replicas > threads` is allowed (chains are laid out over the pool) and warned about.
- `gen.kind = partition` needs `3 <= n <= 2000`, `maxval in [2, 2896]`; bipartite needs
  `4 <= n <= 5000`. All violations are clean `ok:false` messages.
- On third-party instances there is nothing to certify. `certificate` reports `attained` and
  `gap_to_optimum` only where a bound exists by construction (`gen` partition / bipartite). On Gset
  MaxCut the best it can do is hand over the data an external verifier needs to recompute the cut
  (`tools/certcheck.py`), which is a claim about the solution, not about its optimality.
- The Gset comparison has no reproduced competitor run in it: we measure distance to published BKS
  values, not head-to-head speed against a tuned MaxCut heuristic (MQLib did not build; see above).

## Repository layout

```
qbsolve.c          the solver, parser, CLI and MCP server (single translation unit)
Makefile           strict build; make test runs both selftests
recipes/qbsolve.yaml   Goose recipe wired to ./qbsolve --mcp
tools/             benchmarks, A/B harnesses, independent verifiers, MCP probe, hygiene gate
examples/          worked agent tasks
```
