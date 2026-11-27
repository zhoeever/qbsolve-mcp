# qbsolve — final acceptance: benchmark run n = 200 (`known_optimum`)

Date: 2026-11-26. Machine: GCC-free Gentoo, clang/libc++/lld, 8 threads, 7.5 GiB RAM.
Binary: `./qbsolve` in the repository root (built by `make`; pure C, self-contained: libc/libm/libomp only).
Build: `clang -O2 -march=native -fopenmp qbsolve.c -o qbsolve -lm`

## 1. What was checked

The full path "agent → tool → certificate → independent cross-check", with no hand-set
temperatures and no brute force: `gen` mode builds the benchmark instance **inside** the solver,
and the proven optimum arrives in `certificate`.

Instance: number partitioning, n = 200, a_i ∈ [26, 2890], Σa_i = 272,464,
complete graph K200 → **19,900 couplings** J_ij = 2 a_i a_j, h_i = 0.
Identity: `E(s) = (Σ a_i s_i)² − Σ a_i²` ⇒ proven bound `E* = −Σ a_i²`,
attainable ⟺ the difference of the two group sums is 0.

## 2. Goose agent result (recipe `qbsolve.yaml`, GOOSE_MODE=auto)

The agent made **two** `qb_solve` calls (budget 2000 ms and 3× = 6000 ms), one `qb_schema`,
and recomputed everything itself via `shell` + python3.

| metric | budget 2000 ms | budget 6000 ms |
|---|---|---|
| best_energy | **−525,760,280** | −525,760,280 (Δ = 0) |
| certificate.provable_optimum | **−525,760,280** | −525,760,280 |
| gap_to_optimum / gap_rel | **0 / 0** | 0 / 0 |
| certificate.attained | **true** | true |
| residual_delta = \|Σ a_i s_i\| | **0** (groups of 103 / 97 vertices, sums 136,232 / 136,232) | 0 |
| greedy_energy (baseline) | −525,759,124 → **missed the optimum**, gap 1156 = 34² | −525,759,124 |
| greedy_gap_pct | 0.00022 % | 0.00022 % |
| rounds_done | 17,893 | 55,108 |
| flips_total | 35.8 M | 110.2 M |
| flips_per_sec | ≈ 1.79 · 10⁷ | ≈ 1.83 · 10⁷ |
| swap_acceptance_overall | 0.90846 | 0.90846 |
| time_budget_met | true (runtime 2004 ms) | true |
| temperatures.source | `auto` (t_max = S/3, t_min = 0.02·S, S = 199.63) | `auto` |
| Hamming distance of best_solution across calls | **0** (same seed 2024) | — |
| best_solution | full ±1 configuration of length 200 in the structured output | — |
| top_k | 5 unique configurations, **all** with energy exactly E*, Hamming 95–101 | — |

Takeaway for the documentation: at n = 200 (19,900 couplings) parallel tempering reaches a
**provably exact** optimum in 2 s; a 3× budget does not improve the result because there is
nothing to improve (the bound follows from an identity), but it does show search convergence —
the top_k set is unchanged after 3× the work. Greedy descent does **not** solve the same instance
(residual 34 on the group-sum difference, ΔE = 1156) — a measurable value of PT over a local descent.

## 3. Independent verification (we do not trust the solver)

`tools/verify_e2e.py` — **exact integer** arithmetic (weights are integers, J = 2 a_i a_j is integer):

```
exact integer cross-check: E_convolution(19900 edges) = -525760280
                           E_identity (delta^2 - sum a^2) = -525760280
                           -sum a^2 = -525760280
Hamming(agent vs solver, seed 2024) = 0
VERDICT: all agent numbers confirmed independently
```

The mere fact that the convolution over all 19,900 couplings and the identity yield the same
number separately confirms that the float32 CSR in the solver did not distort the energy
(max |J| = 16,640,620 < 2²⁴ = 16,777,216 — every weight is exactly representable in float32).

`tools/certcheck.py` — external certificate validator, n = 200, budget 3000 ms:

| gen.kind | edges_used | best_energy | provable_optimum | attained | uncut / residual | greedy_gap | flips/s |
|---|---|---|---|---|---|---|---|
| bipartite (m=3000, w∈[1,15]) | 3000 | −24,089 | −24,089 | true | 0 uncut edges out of 3000 | 0.0000 % | 2.4 · 10⁷ |
| partition (maxval=2896) | 19,900 | −553,536,458 | −553,536,458 | true | residual 0 | 0.0000 % | 1.8 · 10⁷ |

Non-triviality control (bipartite MaxCut): the "all +1" configuration gives E = **+24,089**, i.e.
48,178 worse than the optimum — the solver found an actual cut, not a trivial state.

## 4. What was fixed along the way (important for the honesty of the numbers)

1. **Sign in the bipartite generator.** It used to be `J_ij = −|w|` (ferromagnetic): the optimum
   was "all spins equal" and the certificate proved nothing. Now `J_ij = +|w|` (ANTIsferromagnetic):
   the identity `E = −Σ|w| + 2·Σ|w| of uncut edges ≥ −Σ|w|` holds for **any** configuration, and
   bipartiteness guarantees attainability. `cut_edges`, `identity_E_from_edges` and
   `identity_abs_err` were added to the output.
2. **Malformed JSON in `certificate.edges`.** When echoing the edge list an element bracket was not
   closed (`[[69,112,-2,[62,189,...`) → the output did not parse. Fixed.
3. **LCG with weak low bits in the generator (a real defect, found at n=200).**
   `NXT()` returned the LCG's MMIX state while the code took `st % L` / the bits of `st` directly;
   in an LCG bit k has period 2^(k+1), so `st % 100` produced **only even** remainders, neighbouring
   values were correlated, and the generator was physically unable to emit more than
   (L/2)·(R/2) = 2500 pairs out of 10,000 (100 edges instead of 3000 at its worst).
   Now `NXT()` returns a splitmix64 finalizer of the state. Added regression test
   `gen bipartite m=3000: exactly 3000 edges, 100/100 vertices of each side covered`
   (it fails on the old version — verified).
4. **Determinism test** compared `best_solution` as a string although for n ≤ 256 the solution
   arrives as an array. Comparison is now type-aware (string / elementwise array).
5. **(2026-11-27) Dangling pointer in the parser error text (real UB).** `jparse` handed the caller
   `j.err` — an array from its own stack frame — so `run_json`/`emit_fail` printed garbage instead of
   a hint (`{"ok": false, "error": "\x1e\x7f", ...}`, mojibake in stderr). The return code,
   `error_offset` and `ok:false` were correct — it was exactly the message that broke, i.e. the one
   branch where an LLM agent needs a hint. Fixed by copying into
   `static _Thread_local char g_jerr[192]`. Added regression check `[1b]` to `jsonselftest`: a strict
   UTF-8 validator (self-tested against 7 valid / 10 invalid vectors), a check that `error` is a
   non-empty valid UTF-8 string carrying the offset, and that the message does not get corrupted after
   a series of subsequent `jparse` calls. This test fails on the previous version of the code (checked
   A/B: the same test on a build with the old string gives 2 failures and corrupted bytes in the
   output; sanitizers are unavailable on this machine — compiler-rt/valgrind are not installed, so the
   check is behavioural).
6. **Path portability.** In `recipes/qbsolve.yaml` the binary is referenced through goose's built-in
   parameter (`{{ recipe_dir }}/../qbsolve`), and `tools/verify_e2e.py` derives the repository root
   from `__file__` and accepts `--qb/--log` (or the `QB`/`E2E_LOG` environment variables) instead
   of a hard-coded absolute path to a particular machine's home directory.

## 5. Regression

```
$ ./qbsolve selftest
selftest deltaE: OK (0 mismatches)

$ ./qbsolve jsonselftest          # 6.5 s
jsonselftest: OK (667 checks, 0 failures)

$ goose recipe validate recipes/qbsolve.yaml      # from the repository root
✓ recipe file is valid
```

MCP contract from the same binary: `./qbsolve --mcp` — `initialize`, `tools/list`,
`tools/call qb_solve` with `gen` → the same result (best = optimum = −525,760,280,
attained true, residual 0, `temperatures.source = auto`), 0 malformed frames.

## 6. Known limitations (not hidden)

* `weight_storage: float32 CSR` — at maxval ≳ 4096 the integer energy would start rounding;
  the solver warns about this in `warnings`, and the certificate is still recomputed exactly
  from the CSR before being emitted.
* `swap_acceptance_overall ≈ 0.91` sits outside the "healthy" 0.2–0.8 range: the ladder is too
  cramped for this task class (swaps are accepted almost always). It does not affect accuracy
  (the ground state was reached), but it means fewer replicas would get there faster.
* `replicas=10 > 8 threads` → a warning; replicas are laid out over the pool.
* `rounds=0` ⇒ anytime mode driven by wall-clock: `deterministic = false`. A bit-for-bit A/B
  requires an explicit `rounds > 0`.
* The partition benchmark is degenerate: there are many perfect partitions, so top_k ties in
  energy at Hamming 95–101. That is a property of the task, not of the uniqueness filter
  (duplicate configurations are rejected: `solutions_dup_rejected`).
