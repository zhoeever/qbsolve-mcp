# qbsolve-mcp

[![build + verify](https://github.com/zhoeever/qbsolve-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/zhoeever/qbsolve-mcp/actions/workflows/ci.yml)
[![release](https://img.shields.io/github/v/tag/zhoeever/qbsolve-mcp?label=release)](https://github.com/zhoeever/qbsolve-mcp/releases) [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24743675-blue)](https://doi.org/10.5281/zenodo.24743675)
[![license: MIT](https://shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![ORCID](https://shields.io/badge/ORCID-0009--0002--2146--8895-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0002-2146-8895)

Zero-dependency combinatorial optimisation solver for **Ising** and **native QUBO** models, written
in pure C + OpenMP, with a JSON-RPC **MCP (Model Context Protocol)** server built into the binary.
Version **1.4**. See *What is new in 1.4* below.

It exists so that an AI agent (Goose, Claude Code, Codex CLI) - or a plain shell script - can get a
deterministic, near-optimal answer to `argmin E(x)` in one JSON call, without a Python/C++ runtime,
a package manager, or a GPU.

## Highlights

- **Single file, zero external dependencies.** `qbsolve.c` only; built-in JSON parser/serializer and
  MCP `stdio` server. The published binary links against `libc` and `libm` and nothing else - the
  OpenMP runtime is linked statically, so there is no `libomp` to install.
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
- **Measured against other people's instances, and other people's solvers.** On DIMACS Gset MaxCut
  `pt` is within 0.10% of the published best at a 10 s budget, exact on G11 (564, and CP-SAT proved
  564 is the true optimum) and on G1 (11,624 at 60 s), and it beats two MQLib heuristics at equal
  wall-clock on G11, G14 and G22 - while losing to BURER2002 on G1, which is in the same table.

## What is new in 1.4

No algorithmic change: the four engines, the ladder calibration, the parser and the MCP contract run
the same search they did in 1.3. What changed is that the claims now have outside evidence, and the
repo has gates that make the claims hard to fake.

- **Third-party benchmarks** (sections below): DIMACS Gset MaxCut against published best-known
  values, a head-to-head against the MQLib heuristic library (built and run, not cited), and Google
  OR-Tools CP-SAT at equal wall-clock.
- **An exact comparator pointed at our own fixture**: HiGHS 1.16 and CP-SAT both *prove* the
  `n=200` partition optima in well under a second. That is written up as a criticism of this
  project's benchmark set, not buried.
- **CI**: strict warning-free clang build, both selftests, the MCP contract probe, the certificate
  gate with its negative control, a bit-determinism A/A check and a portable build. `gcc` is not a
  merge gate; it runs as an advisory nightly probe that files an issue when it breaks.
- **Release artifacts**: the tagged release workflow builds without `-march=native`, so the published
  binary is not an x86-64-v4-only build of a laptop CPU, and it links the OpenMP runtime
  statically. No distro ships a static `libomp.a`, so `tools/omp-static.sh` builds it from the
  pinned, checksummed upstream tarball; a CI step then asserts with `readelf -d` that the artifact
  needs only `libc.so.6` and `libm.so.6`. The previous release binary carried a `libomp.so.5`
  dependency and would not start on a machine whose OpenMP runtime has a different soname - which
  includes the machine this project is developed on.
- **One portability fix**: a ternary changed signedness and failed `gcc -Werror=sign-compare`
  (clang never flagged it).

## Quick start

```bash
make
make test          # selftest + jsonselftest (the C suites)
make check         # + the text-hygiene gate and the end-to-end MCP probe
```

Or skip the build: the release asset is a single x86-64 Linux binary with OpenMP linked in,
requiring nothing but glibc.

```bash
curl -sL -o qbsolve https://github.com/zhoeever/qbsolve-mcp/releases/download/v1.4.0/qbsolve
chmod +x qbsolve && ./qbsolve selftest
```

To build that same self-contained artifact yourself:

```bash
eval "$(tools/omp-static.sh)"   # fetches + verifies + builds a static libomp.a
make CFLAGS="-O2 -Wall -Wextra -Werror ${QB_STATIC_OMP_CFLAGS}"
readelf -d qbsolve | grep NEEDED   # libc.so.6, libm.so.6 - and no libomp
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
  "ok": true, "n": 10, "engine": "qbsolve 1.4", "algo": "pt",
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

`initialize` reports `serverInfo.version = "1.4"`. Two tools: `qb_solve` (solve a task) and
`qb_schema` (return the contract as a resource). `tools/list` publishes `qb_solve.inputSchema`
- which is validated against the parser by `jsonselftest` and exercised end-to-end by
`tools/mcp_probe.py` (68 checks: framing, `initialize`, both tools, QUBO over MCP for all four
engines, pinned-vs-feedback ladder, `qubo` + `h` rejection, out-of-range index rejection).

The recipe `recipes/qbsolve.yaml` is at `1.4.0`: it exposes `algo` as a parameter, tells the agent to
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
| G22 | 2,000 | 19,990 | 13,359 | 0.06% | 0.03% | 0.03% (0/3) | 1.58% | 0.68% | 1.43% | 1.37% |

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
  in exactly that range. The head-to-head below confirms it: on G1 a specialised heuristic reaches
  the optimum on 5/5 seeds at 10 s while `pt` needs 60 s. On G14 we have no way to know how far from
  optimal 3,062 is - and unlike G11, no exact solver closed that gap inside 10 s either.
- **The competitor column is now a real run.** MQLib (Pardalos & Nesterov heuristic collection) was
  built here with `CXXFLAGS="-O3 -std=c++14 -include iterator"` - a compiler flag, no source edits,
  no vendored patches; `-std=c++17` fails because the library uses `std::random_shuffle`, removed in
  C++17. Two of its MaxCut heuristics were then run on the same files. See the next section.

### Head-to-head: qbsolve `pt` vs MQLib heuristics vs CP-SAT, equal wall-clock

Same `.txt` files, same `-r` / `budget_ms` wall-clock budgets, 5 seeds per cell. Best over seeds is
shown, gap to BKS in parentheses. MQLib heuristics are **single-threaded**; `pt` runs its replica
chain pool on 8 OpenMP threads, and CP-SAT was left at its default 8 workers. Equal wall-clock is not
equal core-seconds, and that is stated rather than glossed.

| Instance | budget | qbsolve `pt` | MQLib BURER2002 | MQLib MERZ2004 | OR-Tools CP-SAT |
|---|---|---|---|---|---|
| G1 | 1 s | 11,620 (0.03%) | **11,624 (0.00%)** 1/5 | 11,605 (0.16%) | - |
| G1 | 10 s | 11,621 (0.03%) | **11,624 (0.00%) 5/5** | **11,624 (0.00%)** 3/5 | - |
| G1 | 60 s | **11,624 (0.00%)** 3/3 | not run | not run | - |
| G11 | 1 s | **562 (0.35%)** | 560 (0.71%) | 560 (0.71%) | 434 (23.05%), bound 662 |
| G11 | 10 s | **564 (0.00%)** 2/5 | 560 (0.71%) | **564 (0.00%)** 3/5 | **564, proven optimal**, 2.4 s |
| G14 | 1 s | **3,061 (0.10%)** | 3,054 (0.33%) | 3,043 (0.69%) | 2,768 (9.66%), bound 4,526 |
| G14 | 10 s | **3,061 (0.10%)** | 3,060 (0.13%) | 3,061 (0.10%) | 2,944 (3.92%), bound 3,969 |
| G14 | 60 s | 3,062 (0.07%) | not run | not run | - |
| G22 | 1 s | **13,351 (0.06%)** | 13,346 (0.10%) | 13,226 (1.00%) | - |
| G22 | 10 s | **13,355 (0.03%)** | 13,351 (0.06%) | 13,312 (0.35%) | - |
| G22 | 60 s | 13,355 (0.03%) | not run | not run | - |

The honest reading:

- **We lose G1, clearly.** BURER2002 hits the exact 11,624 on 5/5 seeds in *10 seconds*; `pt` needs a
  60-second budget to get there once per seed. A specialised MaxCut local search with greedy +
  tabu/ILS refinement closes this graph and we do not. This is the row a reviewer should look at.
- **We win the other three at equal budget**: G11 by 2x at 1 s (and exact 564 at 10 s), G22 at both
  budgets (0.03% vs 0.06%, 0.06% vs 0.10%), G14 at 1 s. On G14 at 10 s MERZ2004 ties `pt` exactly.
  No cell here is cherry-picked: all 5 seeds of every run are in `RESULTS-n200.md` section 16.5.
- **Consistency is a separate axis.** On G11 at 10 s, MERZ2004 hit the optimum 3/5 times and `pt`
  2/5; on G1 at 10 s, `pt` hit it 0/5 while BURER2002 hit 5/5. Best-over-seeds flatters everyone; the
  per-seed vectors below the table do not.
- **CP-SAT is a different animal, and both of its behaviours are worth saying.** On the `+-1`
  toroidal lattice G11 it *proved* 564 optimal in 2.4 s, which retroactively confirms qbsolve's own
  exact hit was the true optimum, not a lucky tie. On planar G14 it fell apart as an exact solver:
  after 10 s the incumbent was 3.92% below BKS and the bound was 29.5% above it, i.e. 11% of the
  objective away from proof in each direction. A heuristic that reports 0.10% is a better answer
  there; a proof that it is optimal is available from nobody.
- **The thread caveat cuts both ways.** `pt` uses 8 threads to beat a 1-thread local search, so its
  win per core-second is much smaller than the table suggests; but CP-SAT also used 8 workers and
  still lost on G14, and BURER2002 beat `pt` on G1 with a single core.

## Number partitioning against an exact MIP solver

The same honesty test applied to the instance family this repository is built around: `n = 200`
numbers in `[26, 2890]`, three generator seeds, whose optima are theorems via
`E(s) = (sum a_i s_i)^2 - sum a_i^2`. Comparator: HiGHS 1.16 through `highspy`, MILP
`min t` s.t. `t >= |sum a_i (2 x_i - 1)|`, `t` integer, `x` binary; `E* = t*^2 - sum a_i^2`.

| Instance (gen seed) | proven optimum | qbsolve pt 1 s | qbsolve pt 10 s | HiGHS 1.16 (1 thread) | CP-SAT (8 workers) |
|---|---|---|---|---|---|
| 2024 | -601,708,610 | 0.0000% | 0.0000% | exact, proved, 0.02 s | exact, proved, < 0.1 s |
| 7 | -525,221,576 | 0.0000% | 0.0000% | exact, proved, < 0.1 s | exact, proved, < 0.1 s |
| 12345 | -572,462,224 | 0.0000% | 0.0000% | exact, proved, < 0.1 s | exact, proved, < 0.1 s |

This is the sharpest criticism of our own benchmark set, so it belongs in the README rather than in a
private note: two off-the-shelf exact solvers - HiGHS 1.16 on one thread and Google OR-Tools CP-SAT on
eight workers - close these instances at the root, because the LP bound on `t` is 0 and any integral
perfect partition is therefore certified instantly. `n = 200` partitioning is not hard. It is an
excellent *certificate* fixture - the optimum is checkable without trusting any solver - and a poor
difficulty demo. Anyone advertising a breakthrough on these numbers is selling you the test fixture.
On Gset MaxCut the picture splits: CP-SAT did prove 564 optimal on the small lattice G11 in 2.4 s, so
that `0.00%` is a theorem; on G14 and G22, at these sizes, nobody has a bound, so those gaps are
claims about heuristics and `certificate` can only hand over the data needed to recompute the cut.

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
- The external comparison covers two MQLib heuristics (BURER2002, MERZ2004) out of a catalog of
  dozens, single-threaded, against an 8-thread `pt`; and MQLib needed `-std=c++14` to build under
  libc++ (`std::random_shuffle` is gone in C++17). The MQLib hyper-heuristic and the tuned GRASP/ILS
  entries that actually set many Gset records were not run, so "distance to BKS" remains the stronger
  claim and "beats solver X" the weaker one.

## Repository layout

```
qbsolve.c          the solver, parser, CLI and MCP server (single translation unit)
Makefile           strict build; make test runs both selftests
recipes/qbsolve.yaml   Goose recipe wired to ./qbsolve --mcp
tools/             benchmarks, A/B harnesses, independent verifiers, MCP probe, hygiene gate
examples/          worked agent tasks
```
