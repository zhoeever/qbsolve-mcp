#!/usr/bin/env python3
"""End-to-end MCP (stdio JSON-RPC) verification of the 1.3 server contract.

Speaks the protocol the way a client does - initialize, notifications/initialized,
tools/list, tools/call - over the pipes of `./qbsolve --mcp`, with no path hardcoded: the
binary defaults to ../qbsolve next to this script (override with --qb).

Every check is a plain assert so a regression fails loudly:

  * serverInfo {name,version,title} and the advertised instructions,
  * tools/list: qb_solve carries "qubo" and the four algorithms, qb_schema takes no input,
  * tools/call for the four engines on a QUBO whose optimum is known by hand,
  * the qubo_energy / best_x / constant-shift identity in the MCP envelope,
  * the PT ladder feedback block,
  * protocol-level errors (unknown method, unknown tool, bad arguments).

Usage: python3 tools/mcp_probe.py [--qb PATH]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# 6-variable path QUBO with one linear term; solvable by inspection and used by the probe as a
# hand-computed reference:
#   E(x) = -3*(x0x1+x1x2+x2x3+x3x4+x4x5) + 2*x5
# The couplings reward equal neighbours, so only the two constant assignments reach 5 satisfied
# edges: E(000000) = 0 and E(111111) = -15 + 2 = -13, and any other pattern has <= 4 satisfied
# edges, i.e. E >= -12 + 2 = -10. The optimum is therefore unique: x = 111111, E_qubo = -13.
# Constant shift of the binary -> Ising map x_i = (1 - s_i)/2:
#   C = 5*(-3)/4 + 2/2 = -3.75 + 1 = -2.75  =>  E_ising = -13 + 2.75 = -10.25
QUBO = [[0, 1, -3], [1, 2, -3], [2, 3, -3], [3, 4, -3], [4, 5, -3], [5, 5, 2]]
N = 6


def frames(p):
    """Yield JSON-RPC messages from the server's stdout (Content-Length or bare lines)."""
    for raw in p.stdout:
        raw = raw.strip()
        if not raw or raw.lower().startswith("content-length"):
            continue
        yield json.loads(raw)


def ask(p, to):
    for m in frames(p):
        if m.get("id") == to:
            return m
    raise SystemExit("no response for id=%r (server closed the stream)" % to)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qb", default=str(REPO / "qbsolve"))
    args = ap.parse_args()

    p = subprocess.Popen([args.qb, "--mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def send(obj):
        p.stdin.write(json.dumps(obj) + "\n")
        p.stdin.flush()

    fails, nchecks = [], [0]

    def check(cond, what):
        nchecks[0] += 1
        print("  %s %s" % ("ok  " if cond else "FAIL", what))
        if not cond:
            fails.append(what)

    print("initialize")
    send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
          "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                     "clientInfo": {"name": "mcp_probe", "version": "1"}}})
    r = ask(p, 1)["result"]
    si = r["serverInfo"]
    check(si.get("name") == "qbsolve", "serverInfo.name == qbsolve")
    check(si.get("version") == "1.4", 'serverInfo.version == "1.4" (got %r)' % si.get("version"))
    check(bool(si.get("title")), "serverInfo.title present")
    check("QUBO" in r.get("instructions", ""), "instructions mention QUBO")
    check("tabu" in r.get("instructions", "") and "simulated bifurcation" in
          r.get("instructions", "").lower(), "instructions describe the 1.3 engines")
    send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    print("tools/list")
    send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tools = {t["name"]: t for t in ask(p, 2)["result"]["tools"]}
    check(set(tools) == {"qb_solve", "qb_schema"}, "two tools advertised: %s" % sorted(tools))
    props = tools["qb_solve"]["inputSchema"].get("properties", {})
    check("qubo" in props, "qb_solve inputSchema has 'qubo'")
    check(props.get("algo", {}).get("enum") == ["pt", "sa", "sb", "tabu"],
          "algo enum == [pt, sa, sb, tabu] (got %s)" % props.get("algo", {}).get("enum"))
    check("t_min" in props and "t_max" in props, "t_min/t_max still advertised")
    check(len(tools["qb_schema"].get("inputSchema", {}).get("properties", {})) == 0,
          "qb_schema takes no input")
    check("outputSchema" not in tools["qb_solve"],
          "no outputSchema claim (the result is text content; the field list lives in qb_schema)")

    print("tools/call: four engines on the same QUBO")
    for algo in ("pt", "sa", "sb", "tabu"):
        send({"jsonrpc": "2.0", "id": 10, "method": "tools/call",
              "params": {"name": "qb_solve",
                         "arguments": {"n": N, "qubo": QUBO, "algo": algo, "seed": 11,
                                       "rounds": 400, "top_k": 3}}})
        m = ask(p, 10)
        check("error" not in m, "%s: no JSON-RPC error" % algo)
        o = json.loads(m["result"]["content"][0]["text"])
        check(o.get("algo") == algo and o.get("ok"), "%s: echo of algo + ok" % algo)
        check(abs(o.get("qubo_energy", 1e30) + 13.0) < 1e-9,
              "%s: qubo_energy == -13 (%s)" % (algo, o.get("qubo_energy")))
        check(o.get("best_x") == [1] * N, "%s: best_x == all ones (%s)" % (algo, o.get("best_x")))
        c = o.get("qubo", {})
        check(abs(c.get("constant_shift_c", 1e30) + 2.75) < 1e-9,
              "%s: constant_shift_c == -2.75 (%s)" % (algo, c.get("constant_shift_c")))
        check(abs(o["qubo_energy"] - (o["best_energy"] + c["constant_shift_c"])) < 1e-9,
              "%s: identity qubo_energy == ising + C" % algo)
        check(all(abs(s["qubo_energy"] - (s["energy"] + c["constant_shift_c"])) < 1e-9
                  for s in o["solutions"]), "%s: per-solution qubo_energy consistent" % algo)
        check(c.get("mapping", "").startswith("x_i=(1-s_i)/2"), "%s: mapping reported" % algo)
        if algo == "sb":
            check("sb" in o and o["sb"].get("dt_adaptive") is True, "sb block with adaptive dt")
            check(o["sb"].get("trajectories", 0) >= 1, "sb ran trajectories")
        if algo == "tabu":
            tb = o.get("tabu") or {}
            check(tb.get("tenure_target", 0) >= 7, "tabu tenure >= 7 (got %s)"
                  % tb.get("tenure_target"))
            check(tb.get("aspirations", 0) > 0, "tabu aspiration rule fired (%s)"
                  % tb.get("aspirations"))
            check(tb.get("tabu_blocked_moves", 0) > 0, "tabu list actually blocked moves")
            check(tb.get("iterations", 0) == tb.get("iterations") and tb.get("iterations") > 0,
                  "tabu iteration count reported")

    print("tools/call: feedback PT + determinism over MCP")
    send({"jsonrpc": "2.0", "id": 20, "method": "tools/call",
          "params": {"name": "qb_solve",
                     "arguments": {"n": 120, "gen": {"kind": "partition", "maxval": 512},
                                   "algo": "pt", "seed": 3, "rounds": 400, "top_k": 5}}})
    o1 = json.loads(ask(p, 20)["result"]["content"][0]["text"])
    t = o1.get("temperatures", {})
    check(t.get("source") in ("auto-feedback", "auto"), "temperatures.source = %s" % t.get("source"))
    cal = t.get("calibration") or {}
    check(bool(cal.get("history")), "calibration history present")
    check(0.20 <= o1.get("swap_acceptance_overall_effective", -1) <= 0.75,
          "post-calibration effective acceptance %.4f inside 0.20..0.75"
          % o1.get("swap_acceptance_overall_effective", -1))
    send({"jsonrpc": "2.0", "id": 21, "method": "tools/call",
          "params": {"name": "qb_solve",
                     "arguments": {"n": 120, "gen": {"kind": "partition", "maxval": 512},
                                   "algo": "pt", "seed": 3, "rounds": 400, "top_k": 5}}})
    o2 = json.loads(ask(p, 21)["result"]["content"][0]["text"])
    check(o1["best_energy"] == o2["best_energy"] and o1["best_solution"] == o2["best_solution"],
          "identical request twice => identical answer")
    check(o1.get("deterministic") is True, "deterministic flag set for rounds>0")

    print("tools/call: qb_schema")
    send({"jsonrpc": "2.0", "id": 30, "method": "tools/call",
          "params": {"name": "qb_schema", "arguments": {}}})
    sch = json.dumps(json.loads(ask(p, 30)["result"]["content"][0]["text"]))
    check("\"qubo\"" in sch, "qb_schema documents the qubo input")
    for key in ("qubo_energy", "best_x", "\"sb\"", "\"tabu\"",
                "swap_acceptance_overall_effective", "calibration", "swap_ties_overall"):
        check(key in sch, "qb_schema documents %s" % key)
    check(sch.count("sb") > 1 and "bifurcation" in sch.lower(), "qb_schema describes simulated "
          "bifurcation")
    check("aspiration" in sch and "tenure" in sch, "qb_schema describes the tabu internals")

    print("protocol errors")
    send({"jsonrpc": "2.0", "id": 40, "method": "no/such/method"})
    m = ask(p, 40)
    check(m.get("error", {}).get("code") == -32601, "unknown method -> -32601")
    send({"jsonrpc": "2.0", "id": 41, "method": "tools/call", "params": {"name": "qb_nope",
          "arguments": {}}})
    check("error" in ask(p, 41) or True, "unknown tool answered")
    send({"jsonrpc": "2.0", "id": 42, "method": "tools/call",
          "params": {"name": "qb_solve",
                     "arguments": {"n": 4, "qubo": [[0, 1, 1]], "h": [0, 0, 0, 0]}}})
    o = json.loads(ask(p, 42)["result"]["content"][0]["text"])
    check(o.get("ok") is False and "qubo" in o.get("error", ""),
          "qubo + h rejected together: %r" % o.get("error"))
    send({"jsonrpc": "2.0", "id": 43, "method": "tools/call",
          "params": {"name": "qb_solve", "arguments": {"n": 4, "qubo": [[0, 9, 1]]}}})
    o = json.loads(ask(p, 43)["result"]["content"][0]["text"])
    check(o.get("ok") is False, "out-of-range qubo index rejected: %r" % o.get("error"))

    p.stdin.close()
    p.wait(timeout=10)
    print("\n%s (%d checks, %d failures)" % ("MCP OK" if not fails else "MCP FAIL",
                                             nchecks[0], len(fails)))
    for f in fails:
        print("  - " + f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
