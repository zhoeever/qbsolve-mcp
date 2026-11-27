# Example: Gentoo USE-optimizer (a real task, not a synthetic one)

An honest test of the `qb_solve` skill on a live Portage tree: **which USE flags
to turn off so that the system detaches the maximum number of real packages/megabytes**.
Formulation — QUBO, solution — parallel annealing (`qbsolve 1.2`, PT, 8 replicas,
budget 10 000 ms, seed 20261127); optimality is confirmed by **full enumeration**,
and the package release — by an **independent** reverse check plus a depclean simulation.

Machine: GCC-free Gentoo (clang/libc++/lld), i3-1215U, 8 threads, 7.5 GiB RAM.
Run: **2026-11-27**. The system was **not modified** — the scripts only read
`/var/db/pkg`, `/var/db/repos/*/metadata/md5-cache`, `/var/lib/portage/world`
and the profile chain.

## Run results

| metric | value |
|---|---|
| variables / edges (Ising) | **n = 52** (42 USE flags + 10 aux-AND), 22 edges |
| `best_energy` | **−131 748.25** |
| `greedy_energy` (built-in greedy baseline) | −117 848.25 → `greedy_gap_pct` **11.79 %** |
| our own single-flip greedy | G = 53 049 vs 66 949 → **−26.2 %** (13.57 MiB-equiv less) |
| model identity (20 000 random x) | max &#124;diff&#124; = **0.000000000** |
| recomputed `E(s)` in Python | **−131 748.25**, discrepancy vs the solver **0** |
| exact enumeration over connected components | G\* = **66 949** KiB units ⇒ `gap_to_optimum = 0` |
| `swap_acceptance_overall` | 0.789 (across the boundaries 0.99 → 0.50, the ladder is not degenerate) |
| temperatures | `source = auto`, 61.90 → 1031.70 (never set manually) |
| throughput / budget | 19.8M flip/s, 476 452 rounds, runtime 10 000.03 ms, `time_budget_met = true`, `warnings = []` |
| **actually detached** | **7 packages / 100.86 MiB** (105 761 314 B), net model gain 65.38 MiB-equiv |

### What to switch off → what detaches

| USE flag (switched off) | freed package | bytes | MiB |
|---|---|---|---|
| `www-client/firefox -system-icu` | `dev-libs/icu` | 46 344 444 | **44.20** |
| `app-emulation/qemu -pin-upstream-blobs` **+** `-qemu_softmmu_targets_x86_64` | `sys-firmware/edk2-bin` | 19 411 412 | **18.51** |
| | `sys-firmware/ipxe` | 597 109 | 0.57 |
| | `sys-firmware/seabios-bin` | 497 664 | 0.47 |
| `dev-qt/qtbase -nls` | `dev-qt/qttranslations` | 16 427 216 | **15.67** |
| `sys-boot/grub -branding` **+** `-themes` | `sys-boot/grub-themes-gentoo` | 15 204 298 | **14.50** |
| `www-client/firefox -system-av1` | `media-libs/libaom` | 7 279 171 | **6.94** |
| **7 flags total** | **7 packages** | 105 761 314 | **100.86** |

The exclusions are honoured and were checked separately: in the candidates and in the final list
**0 `@system` packages** (52 in the baseline), **0 `virtual/*`**, **0 `acct-*`**; only the optional
dependencies actually held by the enabled USE flags of the packages
from `@world` were considered.

## Formulation

Variables: `x_i = 1` — the flag `pkg|USE` stays enabled, `0` — we switch it off.
For candidate packages with several holders (or with a `!`-forbid) we introduce
`y_d` = AND over the holders: "package d is no longer required by anyone".

```
G(x) = Σ_d  w_d · y_d  −  Σ_i price_i · (1 − x_i)      → maximize
Q = −G,   x = (1 − s)/2,   J_ij = Q_ij/4,   h_i = −Q_ii/2 − ¼ Σ_{j≠i} Q_ij
E(s) = Σ_{i<j} J_ij s_i s_j + Σ_i h_i s_i  = f(x) − C
```

`w_d` — size taken from Portage's `SIZE`, **in KiB units** (`units=1024`): with
byte weights (≈1e8) the solver's float32-CSR rounds them, with KiB — not.
`price = 5120` KiB units (≈5 MiB) per disabled flag + `add_cost` for the functionally
sensitive ones. `const_G = −126611`, `C = −61811.75`.

## Pipeline (files)

| stage | script | what it does |
|---|---|---|
| 0 | — | `emerge --pretend --emptytree @system` → `/tmp/system.txt` (portage.sets does not import) |
| 1 | `index.py` | index of 701 PFs: USE/IUSE/SIZE/raw dependencies, md5-cache (exact PF + nearest same-named one), profile chain, forced USE → `idx.json` |
| 2 | `model.py` | AST of USE conditions (`? ( )`, `&#124;&#124;`, `&&`, `!`), expansion of `virtual/*` into providers, hard/optional split, candidates/holders/forbid → QUBO → Ising (`qb_in_*.json`, `model_*.json`) + identity check |
| 3 | `model2.py` | **V2**: drops the fake candidates found at stages 6/7 → `qb_in_v2.json`, `model_v2.json` |
| 4 | `qbsolve --json` | annealing (or the MCP call `qb_solve`) |
| 5 | `decode.py` | independent recomputation of `E(s)`, `G_model` vs `G_true` by the original rule, `y_d` audit, flag decoding |
| 6 | `exact.py` | **exact** enumeration over connected components (33 components, 2^k each) — a proof of optimality within the model |
| 7 | `verify.py` | reverse index over all 680 packages: who else requires a "freed" atom and under which USE condition |
| 8 | `sim.py` | depclean closure of the keep set from `@system ∪ @world` with the applied USE — how many really fall off |
| — | `probe.py` | probe: prints all RDEPEND/PDEPEND branches with USE conditions (debugging `&#124;&#124;` alternatives) |
| — | `greedy.py` | our own greedy descent over the same model (for an honest comparison) |

## Chronology: V1 → refinement → V2 (why a "refining call" was needed)

* V1 (`n = 53`, `best_energy = −133 188.75`, greedy `−119 288.75`, gap 11.65 %) gave
  **8 flags / 11 packages / 108.67 MiB**, and `exact.py` confirmed optimality *within the model* (G = 69 830).
* But `verify.py` + `sim.py` exposed **3 fake detaches**: `dev-libs/gmp` (held by mpfr, mpc, swtpm, gnutls, gawk),
  `dev-libs/nettle` (gnutls), `media-libs/dav1d` (ffmpeg) — they are required by installed packages **outside `@world`**,
  which model V1 did not see; plus `sys-firmware/seabios` — a zero-size variant in the `||`-branch of qemu.
* `model2.py` dropped them from the candidates → V2 (`n = 52`), re-solved in the same budget, again an exact match
  with full enumeration and **0** unconfirmed removals.

**Conclusion:** the solver ran correctly, but the "model optimum" ≠ "system truth". Without an independent
verification loop the report would have been a lie by 7.8 MiB and 4 packages.

## Comparison with greedy and sensitivity to `price`

| model | `price` | exact G | flags | packages | gross MiB |
|---|---|---|---|---|---|
| p05 | 0.5 MiB | 133 536 (130.41) | 30 | 36 | 146.37 |
| **V2 (final)** | **5 MiB** | **66 949 (65.38)** | **7** | **7** | **100.86** |
| V1 | 5 MiB | 69 830 (68.19) | 8 | 11 | 108.67 *(3 fake)* |
| p20 | 20 MiB | 24 778 (24.20) | 1 | 1 | 44.20 |

The "ceiling" of all V2 candidates (switching everything off blindly) — 141.42 MiB; annealing with a flag price of 5 MiB
takes 71 % of it without inflating the list. The greedy descent consistently loses by ~26 %, because
`edk2-bin/ipxe/seabios-bin` and `grub-themes-gentoo` require a **parallel** switch-off of two flags:
on its own each flip is a loss.

## Running

```bash
./run.sh              # full pipeline: index -> model -> solve -> decode/exact/greedy/verify/sim
./run.sh solve        # solver + self-checks over the saved artifacts (stages 8-9 are skipped without idx.json)

# solver only, from the repository:
python3 -c "import json;d=json.load(open('results/qb_in_v2.json'));\
d.update(budget_ms=10000,replicas=8,seed=20261127,top_k=8);print(json.dumps(d))" \
  | ../../qbsolve --json
```

Reproducibility: with the same `seed` and budget the CLI binary gives the same
`best_energy = −131 748.25` and `greedy = −117 848.25` (rounds=0 ⇒ anytime on wall-clock,
so `rounds_done`/`swap_acceptance` drift within ~0.5 %; set `rounds` for a bit-exact A/B).
Verified on a reduced budget of 2 000 ms as well — the optimum was reached there too.
Paths in the scripts are hardcoded as `/tmp/qbuse/...`; `QBUSE_WORK=/tmp/somewhere ./run.sh` rebases them via `sed`.

## Caveats (not "just wipe 100 MiB")

* `app-emulation/qemu -qemu_softmmu_targets_x86_64` removes the **x86_64 emulation target** — the largest
  functional loss on the list (the flag came from `USE_EXPAND QEMU_SOFTMMU_TARGETS=x86_64`, not from `IUSE +`).
* `-system-icu` / `-system-av1` = rebuild firefox with **bundled** ICU/AV1 (ICU security patches
  will have to wait for a firefox release). Both tokens are marked `package.use.mask` / `package.use.stable.mask`.
* `dev-qt/qtbase -nls` must be done per-package: `nls` sits in the global profile `USE`.
* `-branding`/`-themes` change the bootloader theme.
* None of the 7 flags is forced in the active profile chain — verified by walking `parent`.
* Sizes — the installed payload per `SIZE`; the rebuild (time, temporarily doubled disk space) is not accounted for.
* This is **classical** parallel annealing, not quantum.

## Artifacts in `results/`

`qb_in_v2.json` (solver input, n=52), `qb_out_v2.json` / `qb_out_final.json` (answers),
`model_v2.json` (variables, candidates, Q, constants), `exact_v2.json` (exact optimum),
`decoded_v2.json` (recomputation and decoding), `verify.json` (reverse check),
`sim_base.json` / `sim_out.json` / `sim_delta.json` (depclean simulation),
`flags_v2.txt` (final list of flags), `exact_p5|p05|p20.json`, `qb_in_p5.json`, `exact_p5.json`
(V1/sensitivity), `system-atoms.txt` (@system of this run).
`idx.json` (1.6 MB, a snapshot of one specific tree) is not committed to the repo — regenerated by `index.py`.
