#!/usr/bin/env bash
# "Gentoo USE-optimizer" pipeline: READ-ONLY access to the system. No emerge --deselect,
# no edits under /etc/portage, no package removals. All working files live in $WORK.
#
#   ./run.sh            # indexing + model + qbsolve run + independent self-checks
#   ./run.sh solve      # solver only, plus self-checks over the saved artifacts
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${QBUSE_WORK:-/tmp/qbuse}"
QB="${QB_BIN:-$HERE/../../qbsolve}"     # qbsolve binary from the repository root
BUDGET_MS="${BUDGET_MS:-10000}"
REPLICAS="${REPLICAS:-8}"
SEED="${SEED:-20261127}"

mkdir -p "$WORK"
cp "$HERE"/*.py "$WORK"/
# the working-file paths in the scripts are hardcoded as /tmp/qbuse/... - rebase them to $WORK
[[ "$WORK" == /tmp/qbuse ]] || sed -i "s#/tmp/qbuse#$WORK#g" "$WORK"/*.py
cp "$HERE/results/qb_in_v2.json" "$HERE/results/model_v2.json" "$WORK"/

# ---------------------------------------------------------------- stage 0
# @system: the portage.sets python module does not import in this build, so the list
# comes from emerge --pretend --emptytree @system (read-only, nothing gets installed).
if [[ ! -s /tmp/system.txt ]]; then
  echo "[0] @system -> /tmp/system.txt"
  emerge --pretend --nodeps --emptytree @system 2>/dev/null \
    | grep -oE '[a-z0-9][a-z0-9+-]*/[a-zA-Z0-9._+-]+-[0-9][^ ]*' | sort -u > /tmp/system.txt
fi

if [[ "${1:-all}" != "solve" ]]; then
  echo "[1] index of /var/db/pkg + md5-cache + profile chain -> $WORK/idx.json"
  python3 "$WORK/index.py"

  echo "[2] QUBO V1 (USE-conditional dependencies of the @world roots), price = 5 MiB per flag"
  python3 "$WORK/model.py" p5           # -> qb_in_p5.json / model_p5.json

  echo "[3] QUBO V2 (after dropping the fake candidates found by verify.py/sim.py)"
  python3 "$WORK/model2.py" p5          # -> qb_in_v2.json / model_v2.json
fi

# ------------------------------------------------------------------ solve
echo "[4] qb_solve: budget=${BUDGET_MS} ms, replicas=${REPLICAS}, seed=${SEED}, temperatures AUTO"
python3 - "$WORK/qb_in_v2.json" "$BUDGET_MS" "$REPLICAS" "$SEED" > "$WORK/task.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
d.update(budget_ms=int(sys.argv[2]), replicas=int(sys.argv[3]),
         seed=int(sys.argv[4]), top_k=8, name="gentoo-use-unbind-v2")
print(json.dumps(d))
EOF
"$QB" --json < "$WORK/task.json" > "$WORK/qb_out_v2.json"
python3 - "$WORK/qb_out_v2.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print("   best_energy =", d["best_energy"], "| greedy =", d["greedy_energy"],
      "| gap =", d["greedy_gap_pct"], "% | swap_acc =", d["swap_acceptance_overall"],
      "|", d["flips_per_sec"], "flip/s | t =", d["temperatures"]["source"],
      round(d["temperatures"]["t_min"], 1), "-", round(d["temperatures"]["t_max"], 1))
EOF

# ------------------------------------------- self-checks (independent)
echo "[5] decode.py - E(s) and G recomputed from scratch by the detach rule"
python3 "$WORK/decode.py" v2 "$WORK/qb_out_v2.json" | sed -n '1,8p'
echo
echo "[6] exact.py - full enumeration over connected components (optimum PROVEN)"
python3 "$WORK/exact.py" v2 | tail -4
echo
echo "[7] greedy.py - our own single-flip greedy descent over the same model"
python3 "$WORK/greedy.py" v2 | sed -n '1,2p'
echo
echo "[8] verify.py - reverse dependencies over the whole /var/db/pkg tree"
echo "[9] sim.py - depclean closure of the keep set (baseline vs after the flags)"
if [[ ! -f "$WORK/idx.json" ]]; then
  echo "   skipped: $WORK/idx.json is missing - run './run.sh' (full pipeline) once"
  exit 0
fi
python3 "$WORK/verify.py" v2 | tail -11
echo
python3 "$WORK/sim.py" | head -1
cp "$WORK/sim_out.json" "$WORK/sim_base.json"
python3 "$WORK/sim.py" $(cat "$HERE/results/flags_v2.txt") | head -1
python3 - "$WORK/sim_base.json" "$WORK/sim_out.json" <<'EOF'
import json, sys
b, a = (json.load(open(p)) for p in sys.argv[1:3])
B, A = set(b["removable"]), set(a["removable"])
print(f"   TOTAL removable: {len(B)} pkg / {b['bytes']/2**20:.2f} MiB  ->  "
      f"{len(A)} pkg / {a['bytes']/2**20:.2f} MiB")
print(f"   detached additionally ({len(A-B)}): {sorted(A-B)}")
print(f"   came back into keep: {sorted(B-A)}")
EOF
echo "done; artifacts in $WORK"
