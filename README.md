# qbsolve-mcp

Zero-dependency Parallel Tempering (Ising / QUBO) solver written in pure C + OpenMP with a native JSON-RPC **MCP (Model Context Protocol)** server built directly into the binary.

Designed to give AI agents (Goose, Claude Code, Codex CLI) a fast, deterministic combinatorial optimization tool without Python/C++ runtime overhead.

## Highlights
- **Single-file, zero external dependencies:** Built-in JSON DOM parser/serializer and MCP `stdio` server (`libc`, `libm`, `libomp` only).
- **High throughput:** ~1.8e7 – 1.8e8 spin flips/sec on an 8-thread CPU (`i3-1215U`).
- **LLM-safe defaults:** Automatic temperature ladder scaling (`t_min`, `t_max`) from graph local-field statistics, deterministic `splitmix64` seeding, greedy descent baseline comparison, and per-replica `swap_acceptance` diagnostics.
- **Verified:** Proven exact ground state attainment on `n=200` (`K200`, 19,900 edges) number partitioning & bipartite MaxCut benchmarks (see [RESULTS-n200.md](RESULTS-n200.md)).

## Quick Start

```bash
make
make test
```

### Run via CLI (`--json`)
```bash
echo '{"n": 4, "h": [-1, -1, 1, 1], "edges": [[0, 1, 2], [2, 3, 2]], "budget_ms": 100}' | ./qbsolve --json
```
`best_solution` comes back in two legal shapes: an array of `n` ints while `n <= 256`, and a compact
`"+"/"-"` string of length `n` above it (`./qbsolve jsonschema` states `array<±1> or string '+/-'`,
with `solution_format: array|string`; the switch is `as_array = want_solutions || n <= 256`). Pass
`"want_solutions": true` to always get arrays. Any script consuming a large run must map
`'+' → +1`, `'-' → -1` rather than feed characters to `int()`.

### Connect to Goose / Claude Code (MCP)
Start the MCP server over `stdio`:
```bash
./qbsolve --mcp
```
Or run the included Goose recipe:
```bash
GOOSE_MODE=auto goose run --recipe recipes/qbsolve.yaml \
  --params task='Solve a balanced number partitioning problem via qb_solve' \
  --params budget_ms=500
```
