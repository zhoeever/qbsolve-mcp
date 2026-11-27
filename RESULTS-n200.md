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
   of a hard-coded absolute path to a particular machine's home directory. `{{ recipe_dir }}` is not
   only cosmetic: `goose run --recipe recipes/qbsolve.yaml --render-recipe` shows the template being
   resolved inside `extensions[].cmd` (and it resolves when the recipe is started from a different
   working directory), so the recipe no longer depends on where the clone lives.
7. **`CC ?= clang` in the Makefile never took effect.** GNU make predefines `CC=cc` with
   origin `default`, and `?=` only assigns to *undefined* variables, so every plain `make` used
   `cc` regardless of the line — correct on this machine only because `cc` is clang here, and
   silently gcc elsewhere. Replaced by an origin check: clang when it exists, otherwise `cc`,
   and an explicit `make CC=x` / `CC=x make` still wins (all three cases verified with
   `$(origin CC)` probes). `CFLAGS`/`LDFLAGS` were never affected — their origin is `file`, so
   their `?=` works.
8. **`examples/rag-context-packing/digest_from_session.py` could not run at all on a fresh
   checkout.** `--list-sessions` selected `messages.created_at`, a column that does not exist in
   the goose session store (the real one is `timestamp`), so it aborted with
   `sqlite3.OperationalError` before printing a single row; and the database-existence gate sat
   *before* the `--coverage-only` branch, which never opens the store — the audit therefore died
   with "… is missing — … or use --coverage-only", refusing the very mode it recommended. The gate
   moved after that branch, a missing or foreign-format `digest.md` now produces a plain message
   and a non-zero exit instead of a traceback (`heads[None]` on an artifact without chunk blocks),
   and the rendered digest artifacts are git-ignored, so the example ships its scripts and the
   synthetic `results/` but never a machine's conversation text.
9. **The helper scripts only understood one of the two legal output shapes.** `qbsolve` returns
   `best_solution` as an int array up to `n=256` and as a compact `"+"/"-"` string above it
   (`as_array = want_solutions || n <= 256`; the schema calls it `array|string`). Every consumer
   assumed the array: `tools/certcheck.py` died with `ValueError: invalid literal for int(): '+'`,
   so the release gate crashed on the recipe's own recommended big test (m=3000 edges is `n=1000`),
   and it crashed *again* one line later on `solutions[]`, which carries the same strings when
   `top_k > 1`. `tools/verify_e2e.py` was worse than crashing — zipping an int array against a
   string counts every position as different, so it would have printed `Hamming = n` as a verdict.
   All three now map `'+' → +1 / '-' → -1` through one helper that raises on any other character
   instead of silently reading it as `-1`; verified at `n=256`, `n=257`, `n=1000` (both kinds), with
   `want_solutions:true`, and by tampering: a corrupted `x` character fails cleanly, and flipping one
   spin against the claimed energy is caught by the external recomputation.
10. **`certcheck.py` was unrunnable as a batch gate**: `all(check(p) for p in paths)` short-circuited,
    so one bad file hid the rest, and the failure line for a refused task (`ok:false`) printed no
    path at all — in a multi-file run you could not tell which file had failed. It now visits every
    file and prefixes each FAIL with its path.
11. **Generator limits, hit while testing and worth stating**: `gen.kind=partition` requires
    `3 ≤ n ≤ 2000` (dense graph) and `maxval ∈ [2, 2896]`; `gen.kind=bipartite` requires `4 ≤ n ≤ 5000`;
    `n` is always required at the top level even in gen mode, and it is the *total* vertex count —
    `m` in the bipartite generator is the **edge** count, not a side size. All of these are clean
    `ok:false` messages, not crashes.

## 5. Regression

```
$ ./qbsolve selftest
selftest deltaE: OK (0 mismatches)

$ ./qbsolve jsonselftest          # 6.5 s
jsonselftest: OK (667 checks, 0 failures)

$ goose recipe validate recipes/qbsolve.yaml      # from the repository root
✓ recipe file is valid
```

Clean-tree build (the repository is not trusted to be free of untracked leftovers, so the build is
done from the committed object store, not from the working directory):

```
$ T=$(mktemp -d) && git archive HEAD | tar -x -C "$T" && cd "$T" && make test
clang -O2 -march=native -fopenmp -Wall -Wextra -Werror qbsolve.c -o qbsolve -lm
selftest deltaE: OK (0 mismatches)
jsonselftest: OK (667 checks, 0 failures)

$ find "$T" -type f | wc -l                # 53 == git ls-files (54 after make: ./qbsolve itself)
$ grep -rn "c24[0-9]2" "$T" | wc -l        # 0  — build-machine account name (class = not self-matching)
$ grep -rn "/[hH]ome/" "$T" | wc -l        # 0  — no absolute user home in any source or recipe
$ grep -rlIP '[\x{0400}-\x{04ff}]' "$T" | wc -l   # 0 — no Cyrillic in any text file
$ grep -rho '\\u04[0-9a-f][0-9a-f]' "$T" --include='*.py' | wc -l   # 440 — escaped form, one file; see below
$ python3 -m py_compile "$T"/tools/*.py "$T"/examples/*/*.py && bash -n "$T"/examples/*/run.sh
$ goose recipe validate recipes/qbsolve.yaml && goose run --recipe recipes/qbsolve.yaml --render-recipe
```

The counts above were taken before the build (53 files = `git ls-files | wc -l`, nothing untracked in
the archive) and the scans re-run after it; the 54th file is the freshly compiled `qbsolve` binary.
Take the file count *before* `py_compile`: running it in the extracted tree adds one `__pycache__`
per package and the same command then reports 67 instead of 53 — an artefact of the check, not of
the release.
A byte-level Cyrillic scan without `-I` reports that binary: ELF data sections contain byte pairs that
happen to decode as Cyrillic, which is noise, not text — the `-I` (binary-excluded) scan is empty, and
so is the one over every tracked file in the repository.

`make test` in the extracted tree is warning-free (`-Wall -Wextra -Werror`): `selftest deltaE: OK
(0 mismatches)`, `jsonselftest: OK (667 checks, 0 failures)`. All Python in `tools/` and `examples/`
compiles, `run.sh` passes `bash -n`, the recipe validates, and its rendered form resolves
`extensions[].cmd` to the archive's own `qbsolve` (`/tmp/…/recipes/../qbsolve`) — i.e. the published
recipe works from any clone location, which is the point of the `recipe_dir` change.

The tree is not *pure* ASCII and does not pretend to be: `grep -rlP '[^\x00-\x7f]'` matches the
sources because of typographic and mathematical characters (`→`, `Σ`, `∈`, `≈`, `±`, `—`, `‰`) and the
parser's deliberate UTF-8 test vectors (`naïve`, `é`, `€` in `qbsolve.c`). None of them is Cyrillic.
The Russian coverage patterns of the rag example, which must match a Russian-language goose session,
are spelled as Unicode escapes (backslash, `u`, four hex digits) — 440 of them, all inside
`examples/rag-context-packing/digest_from_session.py`, nowhere else in the tree. The pattern data is
inert ASCII in git and only becomes Cyrillic at run time, in the audit output. This is the one place
where "no Cyrillic" holds for the byte form and is deliberately *not* enforced on the escape form:
zeroing the escapes means either base64-style obfuscation of the markers or moving them into a
gitignored data file with ASCII-only defaults, and both make the published example audit *less* than
the session it documents. Flagged rather than silently decided.

`tools/certcheck.py` was run against freshly generated certificates across both solution shapes —
partition n=200 and n=257 (maxval ≤ 2896), bipartite n=1000 with `m=3000` **edges**, and the same
bipartite task with `want_solutions:true` to force the array form: every one `VERDICT: OK`, with
`gap_to_optimum = 0`, external `sum a_i^2` / `sum|w|` equal to `provable_optimum`, `swap_acceptance`
length = replicas-1, top_k unique and sorted, `E(all +1)` strictly worse than the found minimum.
Negative controls: an out-of-range `maxval` is reported as the solver's own refusal with the file name
attached, a character other than `+`/`-` in a compact solution fails cleanly, and a configuration tampered by
one spin is caught by the external energy recomputation.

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
