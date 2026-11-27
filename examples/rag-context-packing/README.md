# RAG context packing as a QUBO

Same solver, different problem class: pick which chunks of a corpus to put into a prompt so that the
prompt stays inside a token budget while covering the topics that matter. This is the standard RAG
"context stuffing" step, written as a quadratic objective and handed to `qbsolve`.

Two scripts, two levels of reproducibility:

| script | corpus | committed artifacts |
|---|---|---|
| `pack_context.py` | synthetic, 40 chunks generated in the source | `results/` - fully reproducible |
| `digest_from_session.py` | a **live goose session** read out of `sessions.db` | none - the output is that machine's conversation text |

## pack_context.py (synthetic, reproducible)

`score(x) = sum R_i x_i - lambda * sum S_ij x_i x_j - p * sum L_i x_i` under `sum L_i x_i <= B`,
converted to Ising with `x_i = (1 - s_i)/2` and solved at several token prices `p`. Units are
permille of relevance, so a chunk of R=9400 reads as "9.4 tokens of top-tier relevance".

```bash
make -C ../..                                   # builds ../../qbsolve, which the script calls
python3 pack_context.py --selftest               # QUBO<->Ising identity + independent energy
python3 pack_context.py --prices 21,22,23,24,25,26
```

`results/report.md` is the table that run produced: naive Top-K buys 4 topics and three duplicate
pairs inside the budget, MMR gets 6 topics, the QUBO selection with the repair pass gets 8 distinct
topics and beats both, and brute force over an 18-chunk pool is only ~3 percent better than the
annealer while costing a full enumeration. `results/qb_in_p*.json` / `solver_p*.json` are the exact
task and the exact solver reply per price, so any number in the table can be recomputed - the energy
of the winner, independently of the solver:

```bash
python3 - <<'PY'
import json
t = json.load(open("results/qb_in_p24.json")); o = json.load(open("results/solver_p24.json"))
bs = o["best_solution"]
# two legal shapes: array of +/-1 up to n=256, compact "+/-" string above it (want_solutions:true forces the array)
s = [1 if c == '+' else -1 for c in bs] if isinstance(bs, str) else [int(x) for x in bs]
E = sum(t["h"][i] * s[i] for i in range(t["n"])) + sum(w * s[u] * s[v] for u, v, w in t["edges"])
print(E, o["best_energy"], abs(E - o["best_energy"]) < 1e-6)     # -72150.0 -72150 True
PY
python3 pack_context.py --emit 24 | ../../qbsolve --json    # the same task, solved live again
```

`--emit` prints nothing but the task JSON (no banner), so it pipes straight into the solver; on the
committed seed it returns the same `best_energy = -72150` as `results/solver_p24.json`.

(`tools/certcheck.py` is for `gen`-mode benchmarks with a proven bound: a plain task has no
`certificate` block, and the script now says so instead of raising.)

The value of the example is not "the annealer won", it is that **the objective was written down**:
relevance, redundancy and token cost as one quadratic form. Everything else is the solver's job.

## digest_from_session.py (live session, machine-specific)

Applies the same model to a real session log: the `content_json` blocks of the `messages` table are
turned into units - user text, assistant text, tool results (`toolRequest`/`toolResponse` pairs), and
reasoning blocks, which are dropped unless `--with-thinking` - then split into chunks of at most
`MAX_CHUNK_TOKENS`. Relevance comes from weighted term overlap with the task's mandatory points (with
an idf over the corpus and a per-kind prior), and the run additionally carries a **coverage gate**:
four topics that the finished artifact must evidence, each with its own pattern set and thresholds.

```bash
python3 digest_from_session.py --list-sessions
python3 digest_from_session.py --session <id> --prices 12,18,26
python3 digest_from_session.py --session <id> --coverage-only   # audit results/digest.md, no solver
```

`--coverage-only` deliberately does not touch the database: it re-reads the rendered `digest.md`,
splits it back into chunk bodies and scores the coverage patterns against the artifact itself, so the
verdict never depends on the report the packer wrote about itself.

The generated files (`results/digest.md`, `results/digest_report.json`, `results/qb_in_digest_p*.json`,
`results/solver_digest_p*.json`) are **git-ignored**: they contain a verbatim slice of somebody's
session. Regenerate them locally if you need them.

Two honest caveats before you run it against your own session:

* `REQUIRE`, `QUERY_W`, `MIN_STRENGTH`, `UNION_MIN` and the self-tech markers are tuned to the session
  this example was written against (a Russian-language debugging session, hence the Cyrillic pattern
  data written as unicode escapes). Against a different session the run will usually stop with
  `not a single PRIMARY chunk matches any requirement` - that is the corpus not matching the gate, not
  a solver failure. Edit `REQUIRE` to your own mandatory points; the model and the solver do not care.
* There is no tokenizer here: chunk lengths are estimated (`chars / 2.2` for Cyrillic, `/ 3.5` for
  Latin and code, which is an upper bound), the budget is then re-solved against the measured artifact
  and `--reserve` holds back slack. A real tokenizer would tighten the estimate, not change the model.
