#!/usr/bin/env python3
"""digest_from_session.py — pack the context of a LIVE goose session into a token budget using
the model and solver from pack_context.py (QUBO -> Ising -> qbsolve PT), and emit digest.md.

We do not rewrite the model: we use pack_context's FILES as they are — build/task_json/
eval_sel/marginal/repair/fill/greedy_topk/greedy_mmr/local_opt_check/enum_exact/
solve_price/verify_identity/ising_energy. We only substitute the module's data (N/R/L/TOPIC/
TITLE/PAIRS/PARTNER/BUDGET/BUDGET_MS/REPLICAS/SEED/TOP_K and pair_pen) with chunks cut out of
the messages table of sessions.db.

Length estimate: this machine has no tiktoken -> heuristic (Cyrillic ~2.2 chars/token,
Latin/code ~3.5; see CYR_DIV/OTH_DIV, an upper bound on purpose). Error is roughly +-15%, so we subtract --reserve (100 tokens) from the budget
and the payload limit is solved for iteratively against the measured value (see item 2 below).

Two things are specific to a "live" corpus (the synthetic pack_context did not have them):
 1) meta penalty: chunks that RESTATE the task/background (the summary, the prompt text, a
    listing of the script itself) contain every coverage term at once and therefore beat
    primary evidence artificially. We zero their R (META_PENALTY), and the coverage gate only
    counts PRIMARY chunks — otherwise the digest turns into a self-quote of "we wrote ourselves
    that the bug was found".
 2) artifact budget: the limit is checked against the finished digest.md, not just against the
    sum of L of the selected chunks: the frame (header, chunk headings, coverage quotes) also
    eats tokens. The frame is not known in advance (it depends on how many chunks are taken),
    so it is measured on pass 1 and the payload is re-solved with the limit (target - frame);
    the final post-trim on marginal/L is allowed only if it does NOT drop coverage.

   python3 digest_from_session.py --list-sessions          # which sessions are in the local DB
   python3 digest_from_session.py --session <id>            # full run -> results/digest.md
   python3 digest_from_session.py --session <id> --prices 12,18,26
   python3 digest_from_session.py --session <id> --coverage-only  # audit the finished digest only
The defaults of --db/--session are the ones used for the run this example documents; on another
machine start with --list-sessions and pass one of those ids.
"""
import argparse
import json
import math
import os
import re
import sqlite3
import sys
import time
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pack_context as pc  # noqa: E402  the model and the solver come from here

DB = Path(os.path.expanduser("~/.local/share/goose/sessions/sessions.db"))
RESULTS = HERE / "results"
SESSION_ID = "20261127_1"   # the session this example was written against; use --session for yours
LIVE_TOTAL_TOKENS = None  # from sessions.db (provider-reported token counts)

MAX_CHUNK_TOKENS = 330        # a large tool output is split into blocks of at most this
LAMBDA = 2500                 # per-mille charged for a full duplicate pair (Jaccard = 1)
# 150‰ over all pairs = a dense background of ~116k weak edges (shared common words) that
# costs more to evaluate than the signal it carries: we raise the threshold and cap per node.
EDGE_MIN = 300                # per-mille: below this there is no edge
EDGE_CAP_PER_NODE = 12        # strongest edges per chunk (union over both endpoints)
R_MIN, R_MAX = 400, 9500      # per-mille relevance scale (same as in the original example)
# Section header of digest.md that both the renderer and the coverage audit use. It is emitted
# in one place and matched in another: keep the two sites on this constant or --coverage-only
# silently merges the frame into the last chunk body and re-introduces a false self-tech marker.
CUT_HEADER = "## What was cut"
# ------------------------------------------------------------------------ vocabulary/length
CYR = re.compile(r"[\u0400-\u04ff]")


CYR_DIV, OTH_DIV = 2.2, 3.5   # upper (conservative) bound: characters per token


def est_tokens(s):
    """Token estimate: Cyrillic is more expensive (fewer characters per token).

    The divisors 2.2/3.5 are an UPPER (conservative) bound: cl100k-like tokenizers give
    ~2-3 characters/token on Cyrillic and ~3-4 on Latin/code. The values used to be 2.5/3.8
    (a mid-range estimate), and the artifact "fitted" into 1892 by that measure while the
    upper bound would give 2093, i.e. formally ABOVE the budget. We take the worst case so
    that the budget holds honestly."""
    cyr = len(CYR.findall(s))
    other = len(s) - cyr
    return int(round(cyr / CYR_DIV + other / OTH_DIV)) + 1


def est_tokens_lenient(s):
    """mid-range estimate (Cyrillic/2.5, other/3.8) — for the report only, never for the gate."""
    cyr = len(CYR.findall(s))
    return int(round(cyr / 2.5 + (len(s) - cyr) / 3.8)) + 1


WORD = re.compile(r"[a-z0-9_\.\-\+/]{3,}|[\u0400-\u04ff]{4,}")


def toks(s):
    return set(w.lower() for w in WORD.findall(s))


# ------------------------------------------------------------- coverage requirements
# (what the digest must keep; the patterns are regexes run against the CHUNK TEXT)
REQUIRE = {
    "jparse-ub": [r"jparse", r"\berrmsg\b", "\u0432\u0438\u0441\u044f\u0447", r"dangling", r"error_offset"],
    "patch": [r"g_jerr", r"Thread_local char", r"\bpatc?[^ ]*h\b.*jparse", r"snprintf\(g_jerr"],
    "paths": [r"verify_e2e\.py", r"goose_test", r"cmd: /home", r"/tmp/qbuse", r"idx\.json"],
    "exact-gate": [r"exact\.py",
        "(?:\u043a\u043e\u043c\u043f\u043e\u043d\u0435\u043d\u0442[\u0430-\u044f]* \u0441\u0432\u044f\u0437\u043d|connected component)", r"2\^52", r"66 ?949", r"69 ?830"],
}
# A coverage gate counts as closed only if the artifact holds a primary chunk where the
# requirement is backed by MORE THAN a single mention: an "exact.py" mention in the task
# statement is not evidence, whereas a term plus a number/code is evidence
MIN_STRENGTH = {"jparse-ub": 3, "patch": 3, "paths": 3, "exact-gate": 2}
# and a second bar that no single line can close: how many DISTINCT patterns of the
# requirement all primary chunks of the selection give together. In this corpus exact-gate
# cannot be closed by one chunk carrying 3 patterns (there are zero such carriers), so we
# require a union: "exact.py" + "enumeration over connected components" + a number (66,949 / 2^52).
UNION_MIN = {"jparse-ub": 4, "patch": 3, "paths": 3, "exact-gate": 3}

# Meta chunks: a restatement of the task/background, not primary evidence. Such pieces
# contain ALL coverage terms at once -> without a penalty the solver finds it worth taking
# exactly those (and the digest degenerates into a self-quote). The gate counts primary only.
META_PAT = [r"<analysis>", r"\buser_intent\b", r"pending_tasks", r"current_work",
            r"digest_from_session\.py", r"REQUIRE keys", r"QUERY_W", r"next_step",
            r"This session focused on", "\u0416\u0438\u0432\u043e\u0439 \u043a\u043e\u043d\u0442\u0435\u043a\u0441\u0442"]
META_PENALTY = 0.0           # R of a meta chunk = 0: it is never selected at any token price
# self-tech: chunks about the packer itself rather than about qbsolve-mcp. The coverage regexes
# live inside them as literal text -> without this rule the gate "closes" itself.
SELF_HEAD = re.compile(r"digest_from_session|results/digest|/tmp/digest", re.I)
# only the packer's own internal markers: they appear in dumps of its source and in the
# output of its runs, but not in "primary" facts about qbsolve-mcp
SELF_BODY = [r"FAMILY_PAT", "\u043f\u0430\u0442\u0442\u0435\u0440\u043d\u043e\u0432 \u0441\u043e\u0432\u043f\u0430\u043b\u043e", r"coverage_audit", r"pre_pri",
             r"REQUIRE\s*=", r"QUERY_W", r"META_PAT", r"META_PENALTY",
             "\u041f\u043e\u043a\u0440\u044b\u0442\u0438\u0435 \u043e\u0431\u044f\u0437\u0430\u0442\u0435\u043b\u044c\u043d\u044b\u0445 \u043f\u0443\u043d\u043a\u0442\u043e\u0432", "\u043f\u043e\u0441\u0442-\u0442\u0440\u0438\u043c", r"digest_report",
             r"digest_from_session", r"results/digest", r"--coverage-only"]
TASK_PAT = [r"digest\.md", r"pack_context\.py", "[\u0412\u0432]\u0430\u0440\u0438\u0430\u043d\u0442\\s+[AB]", "\u0443\u043f\u0430\u043a\u0443\u0439",
            "\u0441\u043e\u0431\u0435\u0440\u0438 digest"]
# a single marker = certainly self-tech (audit output / the packer's own source):
# one of these is enough to cut the chunk, the old ">= 2" threshold let them through
SELF_HARD = ["\u043f\u0430\u0442\u0442\u0435\u0440\u043d\u043e\u0432 \u0441\u043e\u0432\u043f\u0430\u043b\u043e", r"--coverage-only", r"digest_from_session",
             r"results/digest", r"/tmp/digest", "# \u0430\u0443\u0434\u0438\u0442 digest", r"digest_report",
             r"coverage_only", r"digest\.md", "\u0443\u043f\u0430\u043a\u043e\u0432\u0430\u043d\u043e `pack_context",
             "## \u0421\u043e\u0445\u0440\u0430\u043d\u0451\u043d\u043d\u044b\u0435 \u0447\u0430\u043d\u043a\u0438", r"### #\d+ \w+/\w+ L=\d+", "\u0427\u0435\u043c \u0437\u0430\u043a\u0440\u044b\u0442\u044b \u043e\u0431\u044f\u0437\u0430\u0442\u0435\u043b\u044c\u043d\u044b\u0435",
             # same markers for the English headers this tool emits now (the Russian ones above
             # still match the historical session text, which was never rewritten)
             "packed by `pack_context", r"## Chunks \(in session order", r"PRIMARY carrier matching",
             # introspection of the session store = the packer's own work, not facts about qbsolve
             r"content_json", r"sessions\.db", r"FROM messages", r"sqlite3 .*sessions",
             "\u043d\u0430\u043a\u043e\u043f\u043b\u0435\u043d\u043e \u0437\u0430 \u0441\u0435\u0441\u0441\u0438\u044e", r"python3 (?:-u )?digest", r"digest_run",
             # process chatter about the packing itself (my own lines "fixing the gate / raising
             # the bar / run completed"): they contain the coverage terms but no evidence, and that
             # is exactly the self-quote that used to close exact-gate through chunk #237
             r"free-variable", r"post-trim", "payload-\u043b\u0438\u043c\u0438\u0442", "\u043f\u043e\u043b\u0438\u0440\u043e\u0432\u043a",
             "\u043f\u043b\u0430\u043d\u043a\u0443 \u0441\u0438\u043b\u044b", "\u0433\u0435\u0439\u0442\\s+\u043f\u043e\u043a\u0440\u044b\u0442", "\u043f\u0430\u0442\u0442\u0435\u0440\u043d\u043e\u0432 (?:\u0442\u0440\u0435\u0431\u043e\u0432\u0430\u043d\u0438\u044f|\u0441\u043e\u0432\u043f\u0430\u043b\u043e)",
             "\u043d\u0435\u0437\u0430\u0432\u0438\u0441\u0438\u043c\u044b\u0439 \u0430\u0443\u0434\u0438\u0442", "\u0430\u0440\u0442\u0435\u0444\u0430\u043a\u0442 \\d", "\\d/\\d \u043f\u0443\u043d\u043a\u0442\u043e\u0432", "\u043f\u0440\u043e\u0433\u043e\u043d \u043f\u0440\u043e\u0448\u0451\u043b",
             "\u0441\u0438\u043b\u0430 \u0441\u0432\u0438\u0434\u0435\u0442\u0435\u043b\u044c\u0441\u0442\u0432\u0430", "\u043f\u0435\u0440\u0432\u0438\u0447\u043d\\w* (?:\u0447\u0430\u043d\u043a|\u0431\u043b\u043e\u043a|\u0441\u0432\u0438\u0434\u0435\u0442\u0435\u043b\u044c\u0441\u0442\u0432)",
             "\u0441\u0430\u043c\u043e\u0442\u0435\u0445\u043d\u0438\u043a", r"MIN_STRENGTH", r"EDGE_MIN", r"QUERY_W"]
# technical junk carrying no information (tool errors, session-shell boilerplate):
# at R=400 mid-scale the solver happily took them as "cheap filler" — we cut them from the corpus
NOISE_PAT = [r"unsupported image format", r"could not analyze", r"Your context was compacted",
             r"summarization occurred", r"ui://apps/clock", r"^Error: ", r"Command exited with code 1$",
             r"no such column:", r"Output may be incomplete"]

FAMILY_PAT = {
    "jparse-ub": [r"jparse", r"errmsg", "\u0432\u0438\u0441\u044f\u0447", r"dangling", r"error_offset", r"mojibake"],
    "patch": [r"g_jerr", r"Thread_local", r"CHECK\(", r"snprintf"],
    "paths": [r"verify_e2e", r"goose_test", r"qbsolve\.yaml", r"/tmp/qbuse", r"idx\.json",
              r"QBUSE_WORK", "\u0430\u0431\u0441\u043e\u043b\u044e\u0442\u043d"],
    "exact-gate": [r"exact\.py", "\u043f\u0435\u0440\u0435\u0431\u043e\u0440", "\u043a\u043e\u043c\u043f\u043e\u043d\u0435\u043d\u0442", "\u043e\u043f\u0442\u0438\u043c\u0443\u043c.*\u0414\u041e\u041a\u0410\u0417\u0410\u041d", r"66 ?949"],
    "pt-algo": [r"pt_run", r"pt_init", r"swap", r"ladder", r"auto_temps", r"local_field",
                r"splitmix", r"sm64", r"deltaE", r"CSR", r"float32"],
    "certificate": [r"certificate", r"provable_optimum", r"gen\.", r"bipartite", r"partition",
                    r"residual", r"uncut"],
    "tests": [r"jsonselftest", r"selftest", r"587", r"OK \(", r"t_gen", r"CHECK"],
    "mcp": [r"MCP", r"tools/list", r"initialize", r"jsonrpc", r"qb_schema", r"stdio"],
    "repo": [r"Makefile", r"README", r"RESULTS-n200", r"qbsolve\.c", r"git", r"LOC"],
    "digest": [r"digest", "\u0443\u0436\u0438\u043c", r"compress", r"session", "\u0442\u043e\u043a\u0435\u043d"],
}

# term weights in the query: the user's explicit request (4 coverage points) plus the analysis core
QUERY_W = {
    "jparse": 4200, "errmsg": 3000, "\u0432\u0438\u0441\u044f\u0447": 3000, "dangling": 3000, "g_jerr": 4000,
    "error_offset": 1600, "mojibake": 1400, "\u043f\u0430\u0442\u0447": 2200, "patch": 1800, "thread_local": 1200,
    "verify_e2e.py": 3000, "goose_test": 2600, "qbsolve.yaml": 2200, "/tmp/qbuse": 1800,
    "idx.json": 1500, "qbuse_work": 1400, "exact.py": 3000, "\u043f\u0435\u0440\u0435\u0431\u043e\u0440": 1500,
    "\u043a\u043e\u043c\u043f\u043e\u043d\u0435\u043d\u0442": 1200, "66": 900, "69": 700, "66949": 2500, "69830": 2200,
    "certificate": 1800, "provable_optimum": 1500, "partition": 1000, "bipartite": 1000,
    "float32": 1400, "csr": 1200, "pt_run": 1300, "swap_acceptance": 1200,
    "auto_temps": 1100, "splitmix": 900, "jsonselftest": 1600, "587": 1500,
    "selftest": 1100, "mcp": 1100, "qb_schema": 900, "tools/list": 800, "initialize": 600,
    "qbsolve": 700, "digest": 1500, "pack_context": 1500, "\u043a\u043e\u043d\u0442\u0435\u043a\u0441\u0442": 900, "\u0442\u043e\u043a\u0435\u043d": 900,
    "budget": 700, "rep": 200,
}

KIND_PRIOR = {"user": 3400, "report": 2400, "tool": 900, "cmd": 0, "thinking": 0}


# ------------------------------------------------------------------------ session loading
def load_units(session_id):
    """session messages -> flat units (kind, header, text) in dialogue order."""
    db = sqlite3.connect(str(DB))
    rows = db.execute(
        "select role, content_json from messages where session_id=? order by id",
        (session_id,)).fetchall()
    tot = db.execute(
        "select total_tokens, input_tokens, accumulated_total_tokens "
        "from sessions where id=?", (session_id,)).fetchone()
    calls = {}
    units = []
    for mi, (role, cj) in enumerate(rows):
        try:
            blocks = json.loads(cj)
        except Exception:
            continue
        for b in blocks:
            t = b.get("type")
            if t == "toolRequest":
                tc = b.get("toolCall", {}).get("value", {})
                args = tc.get("arguments") or {}
                a = json.dumps(args, ensure_ascii=False)
                if len(a) > 400:
                    a = a[:400] + "…"
                calls[b.get("id")] = (tc.get("name", "?"), a)
                continue
            if t == "toolResponse":
                name, a = calls.get(b.get("id"), ("?", ""))
                v = b.get("toolResult", {})
                cont = (v.get("value") or {}).get("content") or []
                txt = "\n".join(x.get("text", "") for x in cont if isinstance(x, dict))
                if not txt:
                    txt = json.dumps(v, ensure_ascii=False)
                head = f"tool:{name} {a}".replace("\n", " ")
                units.append(("tool", f"[{mi}] {head}", txt, mi))
                continue
            if t == "text":
                txt = b.get("text", "")
                if txt.startswith("<turn-context>"):
                    continue
                kind = "user" if role == "user" else "report"
                units.append((kind, f"[{mi}] {role}", txt, mi))
                continue
            if t == "thinking":
                units.append(("thinking", f"[{mi}] thinking", b.get("thinking", ""), mi))
    return units, tot


def split_units(units, keep_thinking=False):
    """large units -> chunks of at most MAX_CHUNK_TOKENS with headers; small ones are kept whole."""
    out = []
    for kind, head, txt, mi in units:
        if kind == "thinking" and not keep_thinking:
            continue
        if not txt.strip():
            continue
        if est_tokens(txt) <= MAX_CHUNK_TOKENS:
            out.append((kind, head, txt.strip(), mi))
            continue
        # cut on line/section boundaries
        lines = txt.split("\n")
        cur, cur_t = [], 0
        for ln in lines:
            lt = est_tokens(ln)
            if cur and cur_t + lt > MAX_CHUNK_TOKENS:
                out.append((kind, head, "\n".join(cur), mi))
                cur, cur_t = [], 0
            cur.append(ln)
            cur_t += lt
        if cur and "".join(cur).strip():
            out.append((kind, head, "\n".join(cur), mi))
    return out


def family_of(text, words):
    tl = text.lower()
    best, bs = "other", 0
    for fam, pats in FAMILY_PAT.items():
        s = 0
        for p in pats:
            m = re.search(p, text, re.I)
            if m:
                s += 1
            m2 = re.search(p, tl)
            if m2 and m is None:
                s += 1
        if s > bs:
            best, bs = fam, s
    return best, bs


def score_relevance(chunks):
    """R_i: weighted occurrence of query terms (with idf over the corpus) plus a role prior."""
    texts = [c[2] for c in chunks]
    low = [t.lower() for t in texts]
    df = {}
    for w in QUERY_W:
        df[w] = sum(1 for t in low if w.lower() in t)
    n = len(chunks)
    raw = []
    for i, t in enumerate(low):
        s = 0.0
        for w, weight in QUERY_W.items():
            c = t.count(w)
            if not c:
                continue
            idf = math.log(1.0 + n / (1.0 + df[w]))
            s += weight * min(c, 3) ** 0.5 * idf / math.log(1.0 + n / 2.0)
        raw.append(s + KIND_PRIOR.get(chunks[i][0], 500))
    lo, hi = min(raw), max(raw)
    if hi <= lo:
        return [R_MAX] * n
    return [int(round(R_MIN + (v - lo) * (R_MAX - R_MIN) / (hi - lo))) for v in raw]


# ------------------------------------------------------------------------ corpus assembly
def build_corpus(session_id, keep_thinking=False):
    units, tot = load_units(session_id)
    n_think = sum(1 for u in units if u[0] == "thinking")
    n_think_tok = sum(est_tokens(u[2]) for u in units if u[0] == "thinking")
    raw = split_units(units, keep_thinking)
    cls = [classify(c) for c in raw]
    # drop dumps of the packer itself BEFORE scoring: its coverage regexes would close the gate by themselves
    chunks = [c for c, k in zip(raw, cls) if k != "self"]
    cls = [k for k in cls if k != "self"]
    n_self = len(raw) - len(chunks)
    # the restatement is flagged by one header chunk while a user-message splits into many pieces:
    # propagate meta across the whole source (otherwise the tail of a summary counts as primary)
    seen_meta = {c[3] for c, k in zip(chunks, cls) if k == "meta"}
    cls = ["meta" if c[3] in seen_meta else k for c, k in zip(chunks, cls)]
    R = score_relevance(chunks)
    meta = [k != "primary" for k in cls]
    # a meta restatement is cheap in information and expensive in the illusion of coverage -> zero its R,
    # so at any token price p it is never selected (its contribution to the objective is negative)
    R = [0 if m else r for r, m in zip(R, meta)]
    L = [est_tokens(c[2]) + est_tokens(c[1]) for c in chunks]
    sets = [toks(c[2]) for c in chunks]
    fams = [family_of(c[2], c[1])[0] for c in chunks]
    # Jaccard -> duplicate penalties (only significant edges)
    raw_pairs = []
    for i, j in combinations(range(len(chunks)), 2):
        a, b = sets[i], sets[j]
        if not a or not b:
            continue
        jac = len(a & b) / len(a | b)
        w = int(round(LAMBDA * jac))
        if w >= EDGE_MIN:
            raw_pairs.append((i, j, w))
    # cap the strongest edges per node: a dense background of weak overlaps on common words
    adj = {}
    for i, j, w in raw_pairs:
        adj.setdefault(i, []).append((w, j))
        adj.setdefault(j, []).append((w, i))
    keep = set()
    for i, lst in adj.items():
        lst.sort(reverse=True)
        for w, j in lst[:EDGE_CAP_PER_NODE]:
            keep.add((min(i, j), max(i, j)))
    pairs = [(i, j, w) for i, j, w in raw_pairs if (i, j) in keep]
    titles = []
    for i, c in enumerate(chunks):
        t = c[1] + " :: " + re.sub(r"\s+", " ", c[2])[:70]
        titles.append(t[:150])
    return (chunks, R, L, fams, pairs, titles, tot, n_think, n_think_tok, meta,
            n_self, len(raw_pairs))


def bind(R, L, fams, pairs, titles, chunks, budget, budget_ms):
    pc.N = len(R)
    pc.R = R
    pc.L = L
    pc.TOPIC = [f"t:{f}" for f in fams]
    pc.TITLE = titles
    pc.LABEL = [f"#{i:03d}" for i in range(len(R))]
    pc.TOPICS = sorted(set(pc.TOPIC))
    pc.SAME_TOPIC_PEN = LAMBDA
    pc.RELATED = {}
    pc.PAIRS = pairs
    pc.PARTNER = [[] for _ in range(pc.N)]
    for i, j, w in pairs:
        pc.PARTNER[i].append((j, w))
        pc.PARTNER[j].append((i, w))
    pen = {}
    for i, j, w in pairs:
        pen[(i, j)] = w
        pen[(j, i)] = w
    pc.pair_pen = lambda i, j: pen.get((i, j), 0)
    pc.BUDGET = budget
    pc.BUDGET_MS = budget_ms
    pc.REPLICAS = 8
    pc.SEED = 20261127
    pc.TOP_K = 8

    # eval_sel via PARTNER (|sel|²) instead of walking ALL edges: otherwise every render()
    # costs 2·E iterations, and render() is called in the frame-fitting loop and in post-trim.
    def eval_sel_fast(sel):
        s = set(sel)
        rel = sum(pc.R[i] for i in s)
        pen = dup = 0
        for i in s:
            for j, w in pc.PARTNER[i]:
                if j in s:
                    pen += w
                    if pc.TOPIC[i] == pc.TOPIC[j]:
                        dup += 1
        pen, dup = pen // 2, dup // 2
        tok = sum(pc.L[i] for i in s)
        return {"sel": s, "rel": rel, "pen": pen, "score": rel - pen, "tokens": tok,
                "n_chunks": len(s), "n_topics": len({pc.TOPIC[i] for i in s}),
                "dup_pairs": dup, "fits": tok <= pc.BUDGET}

    pc.eval_sel = eval_sel_fast
    return pen


# ------------------------------------------------------- coverage classification + guards
def classify(chunk):
    """self    = a dump of the packer/its logs -> excluded from the CORPUS (else the gate feeds itself),
       meta    = a restatement of the task/background -> R=0, never selected,
       primary = primary evidence."""
    kind, head, txt, mi = chunk
    blob = head + "\n" + txt
    if SELF_HEAD.search(head):
        return "self"
    if any(re.search(p, blob, re.I) for p in SELF_HARD):
        return "self"
    if any(re.search(p, txt.strip(), re.I) for p in NOISE_PAT):
        return "self"
    if sum(1 for p in SELF_BODY if re.search(p, blob, re.I)) >= 2:
        return "self"
    if sum(1 for p in META_PAT if re.search(p, blob, re.I)) >= 2:
        return "meta"
    if kind == "user" and est_tokens(txt) <= 400 and (
            sum(1 for p in TASK_PAT if re.search(p, blob, re.I)) >= 1
            or sum(1 for p in META_PAT if re.search(p, blob, re.I)) >= 1):
        return "meta"          # short task statement: the coverage terms in it are not a fact
    if kind == "user":
        # user turns are the task statement / a clarification, not evidence:
        # otherwise the gate "closes" on a line that simply names the coverage terms
        return "meta"
    if kind == "report" and est_tokens(txt) <= 80 and any(
            re.search(p, blob, re.I) for p in TASK_PAT):
        return "meta"          # short assistant comment about the packing task itself
    return "primary"


def is_meta(chunk):
    return classify(chunk) != "primary"


def covered_chunks(chunks, req, meta=None, primary_only=False, min_s=1):
    pats = REQUIRE[req]
    out = []
    for i, c in enumerate(chunks):
        if primary_only and meta and meta[i]:
            continue
        blob = (c[1] + "\n" + c[2])
        if sum(1 for p in pats if re.search(p, blob, re.I)) < min_s:
            continue
        out.append(i)
    return out


def strong_coverage(req):
    return f">= {MIN_STRENGTH[req]} patterns"


def evidence_lines(chunks, sel, req, cap=3, width=150):
    """what exactly in the text of the selected chunks closes the point (not the pattern name)."""
    hits = []
    for i in sorted(sel):
        for ln in chunks[i][2].splitlines():
            if any(re.search(p, ln, re.I) for p in REQUIRE[req]):
                s = re.sub(r"\s+", " ", ln).strip()
                hits.append((i, s[:width]))
                break
        if len(hits) >= cap:
            break
    return hits


def req_strength(chunk, req):
    """how many DISTINCT patterns of a requirement one piece closes: 1 = "mentioned the name",
       >= 2 = actually describes the subject (a term plus a number/code)."""
    blob = chunk[1] + "\n" + chunk[2]
    return sum(1 for p in REQUIRE[req] if re.search(p, blob, re.I))


def repair_protected(sel, protect, budget, L, R, PARTNER):
    """Like pc.repair, but never drop the protected chunks."""
    sel = set(sel)

    def marg(i, s):
        return R[i] - sum(w for j, w in PARTNER[i] if j in s)

    while sum(L[i] for i in sel) > budget:
        cands = [i for i in sel if i not in protect]
        if not cands:
            return sel, False
        worst, br = None, None
        for i in cands:
            r = marg(i, sel - {i}) / max(L[i], 1)
            if br is None or r < br:
                worst, br = i, r
        sel.discard(worst)
    return sel, True


def chunk_pat_hits(chunks, i, req):
    blob = chunks[i][1] + "\n" + chunks[i][2]
    return {k for k, p in enumerate(REQUIRE[req]) if re.search(p, blob, re.I)}


def gate_state(sel, chunks, meta=None):
    """Honest coverage gate: a point counts as closed only if
      (a) there is a PRIMARY carrier chunk with >= MIN_STRENGTH patterns, AND
      (b) the union of patterns over all primary chunks of the selection is >= UNION_MIN.
    Task restatements, the packer's source and its logs never land in pri (meta/self are cut
    first), so the gate cannot be closed by "mentioning the terms"."""
    pri = [i for i in sorted(sel) if not (meta and meta[i])]
    out = {}
    for req in REQUIRE:
        hits, single = set(), False
        for i in pri:
            h = chunk_pat_hits(chunks, i, req)
            hits |= h
            if len(h) >= MIN_STRENGTH[req]:
                single = True
        out[req] = {"single": single, "union": len(hits), "n_union": UNION_MIN[req],
                    "ok": single and len(hits) >= UNION_MIN[req], "pats": sorted(hits)}
    return out


def coverage_audit(sel, chunks, meta=None, primary_only=False, gate=False):
    res = {}
    for req in REQUIRE:
        need = MIN_STRENGTH[req] if gate else 1
        cand = set(covered_chunks(chunks, req, meta, primary_only, need))
        res[req] = [i for i in sorted(sel) if i in cand]
    return res


def main():
    global DB, SESSION_ID
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--db", type=str, default=str(DB),
                    help="goose session store (sqlite); default: %(default)s")
    ap.add_argument("--session", type=str, default=SESSION_ID,
                    help="session_id to pack; see --list-sessions")
    ap.add_argument("--list-sessions", action="store_true",
                    help="print the session ids available in --db and exit")
    ap.add_argument("--prices", type=str, default="12,18,26")
    ap.add_argument("--budget-ms", type=float, default=900)
    ap.add_argument("--enum-pool", type=int, default=16)
    ap.add_argument("--reserve", type=int, default=100,
                    help="token reserve held back against the error of the length estimate")
    ap.add_argument("--with-thinking", action="store_true",
                    help="allow chunks from role=thinking into the corpus")
    ap.add_argument("--coverage-only", action="store_true",
                    help="without launching qbsolve, test the coverage patterns directly against "
                         "the text of the already written results/digest.md")
    a = ap.parse_args()
    DB, SESSION_ID = Path(os.path.expanduser(a.db)), a.session

    if a.list_sessions:
        if not DB.exists():
            raise SystemExit(f"{DB} is missing — point --db at your goose session store")
        con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        # the column is `timestamp` (TEXT, CURRENT_TIMESTAMP); there is no `created_at` in
        # goose's messages table — asking for one aborts the listing with sqlite3.OperationalError.
        rows = con.execute("select session_id, count(*), max(strftime('%Y-%m-%d %H:%M',timestamp))"
                           " from messages group by session_id order by 3 desc").fetchall()
        print(f"# {DB}")
        for sid, n, when in rows:
            print(f"  {sid:<28} {n:5d} messages   last: {when}")
        return

    # --coverage-only reads results/digest.md, never the session store: the DB checks below used
    # to run first, so on a machine without goose (or after --db typo) the audit died with
    # "... is missing — ... or use --coverage-only", i.e. it refused the very mode it suggested.
    # The DB gate therefore lives after this branch, right before the corpus is built.
    if a.coverage_only:
        # a cheap independent audit of the ALREADY written digest.md: read only the chunk BODIES
        # (between ```), score coverage per PIECE rather than per whole document, and flag pieces
        # where the packer's self-tech shows up. We do not trust the solver's report.
        dfile = RESULTS / "digest.md"
        if not dfile.exists():
            raise SystemExit(f"{dfile} is missing — there is nothing to audit yet. Run the full pass "
                             "first (python3 digest_from_session.py --session <id>); this mode reads "
                             "only the finished artifact and needs no session store.")
        dtxt = dfile.read_text(encoding="utf-8")
        # Do NOT split on ``` : bodies contain their own nested fences (shell output with code
        # blocks), and the regex stopped at the first inner fence and lost pieces ("patch: NO"
        # while the patch was physically present in the artifact). We split on chunk headings
        # instead and leave the fences inside the bodies alone — they are part of the evidence.
        parts = re.split(r"^### #\d+ ", dtxt, flags=re.M)
        bodies = [re.sub(r"^```[a-z]*\n|```$", "", p, flags=re.M) for p in parts[1:]]
        # the frame after the LAST chunk (CUT_HEADER) sticks to its body:
        # that is where a false "self-tech" marker used to come from in the independent audit
        bodies = [b.split("\n" + CUT_HEADER)[0] for b in bodies]
        heads = re.findall(r"^### #(\d+)", dtxt, re.M)
        if not bodies:
            # without chunk blocks the loop below would score every point as closed and then
            # crash on heads[None]; an artifact in another format is not something we can audit
            raise SystemExit(f"{dfile} has no chunk blocks matching '^### #<n> ' — it was not "
                             "written by this script, refusing to print a fake verdict")
        print(f"# digest.md audit: {len(dtxt.encode())} bytes / {len(dtxt)} chars, "
              f"~{est_tokens(dtxt)} estimated tokens, "
              f"{len(bodies)} evidence blocks (chunks {','.join(heads)})")
        miss = 0
        for req, pats in REQUIRE.items():
            best, best_i = 0, None
            union = set()
            for bi, b in enumerate(bodies):
                hit = {k for k, p in enumerate(pats) if re.search(p, b, re.I)}
                union |= hit
                if len(hit) > best:
                    best, best_i = len(hit), bi
            ok = best >= MIN_STRENGTH[req] and len(union) >= UNION_MIN[req]
            miss += 0 if ok else 1
            print(f"   [{'OK ' if ok else 'NO '}] {req:11s} carrier {best}/{len(pats)}"
                  f" (threshold {MIN_STRENGTH[req]}, block #{heads[best_i]}) | union {len(union)}"
                  f" (threshold {UNION_MIN[req]}): {[pats[k] for k in sorted(union)]}")
        contam = [p for p in SELF_HARD if re.search(p, "\n".join(bodies), re.I)]
        print(f"# self-tech inside the bodies: {'none' if not contam else contam}")
        print(f"# verdict: {len(REQUIRE) - miss}/{len(REQUIRE)} points closed "
              f"by primary blocks of the artifact")
        return

    if not DB.exists():
        raise SystemExit(f"{DB} is missing — install/run goose, or pass --db <path> "
                         "(a finished results/digest.md can be audited with --coverage-only)")
    have = {r[0] for r in sqlite3.connect(f"file:{DB}?mode=ro", uri=True).execute(
        "select session_id from messages group by session_id")}
    if SESSION_ID not in have:
        raise SystemExit(f"session '{SESSION_ID}' is not in {DB}. Known sessions:\n  "
                         + "\n  ".join(sorted(have)[-15:]))

    t0 = time.time()
    (chunks, R, L, fams, pairs, titles, tot, n_think, n_think_tok, meta,
     n_self, n_raw_pairs) = build_corpus(SESSION_ID, a.with_thinking)
    budget = a.budget - a.reserve
    target = budget          # target size of the FINISHED artifact (with slack for the token estimate)
    pen = bind(R, L, fams, pairs, titles, chunks, budget, a.budget_ms)

    print(f"# corpus: {len(chunks)} chunks after cutting self-tech, sumL={sum(L)} tok (estimate), "
          f"QUBO edges={len(pairs)} (was {n_raw_pairs} at the {EDGE_MIN} per-mille threshold, cap "
          f"{EDGE_CAP_PER_NODE}/node), session {SESSION_ID}", flush=True)
    print(f"# live session context: total={tot[0]} input={tot[1]} tokens; "
          f"accumulated over the session (billed in total) {tot[2]} tok; thinking chunks in DB: {n_think} "
          f"(~{n_think_tok} tok, {'INCLUDED in' if a.with_thinking else 'NOT included in'} the corpus)")
    print(f"# digest target = {a.budget} tok for the artifact; target size = {target} "
          f"(reserve {a.reserve} for the estimate error); the payload limit will be solved "
          f"iteratively once we measure the frame")
    famcnt = {}
    for f in fams:
        famcnt[f] = famcnt.get(f, 0) + 1
    print("# chunk families:", ", ".join(f"{k}={v}" for k, v in sorted(famcnt.items())))

    pre = {req: covered_chunks(chunks, req) for req in REQUIRE}
    pre_pri = {req: covered_chunks(chunks, req, meta, True, MIN_STRENGTH[req])
               for req in REQUIRE}
    print(f"# dropped as self-tech (packer source/logs): {n_self} chunk of "
          f"{len(chunks)+n_self}; meta restatement of the task: {sum(1 for m in meta if m)} chunk with R=0 "
          f"(not eligible for selection)", flush=True)
    print("# candidates per coverage requirement (all | primary with >= MIN_STRENGTH patterns):")
    for req, ids in pre.items():
        best = sorted(pre_pri[req], key=lambda i: -R[i])[:3]
        print(f"   {req:11s}: {len(ids):3d} / {len(pre_pri[req]):3d} primary, "
              f"top {best} (R={ [R[i] for i in best] }, L={ [L[i] for i in best] })")
    if all(not v for v in pre_pri.values()):
        raise SystemExit("not a single PRIMARY chunk matches any requirement — corpus was built wrongly")

    # We express the coverage gate as DATA of the same model rather than as a second objective:
    # each mandatory point's carrier gets an enormous linear bonus in R, and that same QUBO/PT
    # then has to take it (a hard constraint encoded through an unbounded magnitude).
    # Force-including "after the solver" broke feasibility of sumL<=B and pushed score below the baselines.
    COV_BONUS = 300000
    carriers = []
    for req in REQUIRE:
        cand = [i for i in pre_pri[req] if not meta[i]]
        if cand:
            pick = max(cand, key=lambda i: (req_strength(chunks[i], req), -L[i], R[i]))
            if pick not in carriers:
                carriers.append(pick)
    for i in carriers:
        R[i] += COV_BONUS
    n_bonus = len(carriers)
    def net(sc, ss=None):
        """score in per-mille without the coverage bonus; ss is the chunk set. Assuming the bonus
        is always present (x n_bonus) is wrong: with 3 carriers out of 4 that yielded -279."""
        k = n_bonus if ss is None else sum(1 for i in carriers if i in ss)
        return (sc - COV_BONUS * k) / 1000

    print(f"# coverage bonus: {COV_BONUS} per-mille x {n_bonus} carriers {carriers} "
          f"(subtracted from score; comparisons use net)", flush=True)
    def pre_pri_all(req):
        """primary chunks that close at least one pattern of the requirement at all"""
        return covered_chunks(chunks, req, meta, True, 1)

    topk = pc.eval_sel(pc.greedy_topk())
    mmr = pc.eval_sel(pc.greedy_mmr(0.5))
    prices = [int(x) for x in a.prices.split(",")]
    enum_sel = pool = None

    evicted = []  # chunks displaced by the coverage gate so that sumL <= B stays intact

    def select(payload_budget, verbose=True):
        """The whole selection chain for a given PAYLOAD limit:
        price scan -> PT solution -> best price -> coverage gate (force-include +
        protected repair + fill). Returns (sel, best, runs, forced)."""
        pc.BUDGET = payload_budget
        runs = []
        for p in prices:
            r = pc.solve_price(p, verbose=False)
            r["local_opt"], _ = pc.local_opt_check(r["feas"])
            runs.append(r)
            if verbose:
                print(f"  p={p:2d}: E={r['energy_solver']:11.2f} "
                      f"own_recount={r['energy_own']:11.2f} (err {r['energy_err']:.1e}) | "
                      f"greedy_gap={r['out']['greedy_gap_pct']}% | "
                      f"raw tok={sum(L[i] for i in r['raw'])} -> "
                      f"feas {r['ev']['n_chunks']} chunk / {r['ev']['tokens']} tok / "
                      f"score {net(r['ev']['score'], r['ev']['sel']):.3f} | {r['local_opt']}")
        b = max(runs, key=lambda r: (r["ev"]["score"], -r["ev"]["tokens"]))
        s = set(b["feas"])
        forced = []
        del evicted[:]

        def dens(i, ss):  # score gain per token, taking already-selected neighbours into account
            return (R[i] - sum(w for j, w in pc.PARTNER[i] if j in ss)) / max(L[i], 1)

        for req in list(REQUIRE):
            if gate_state(s, chunks, meta)[req]["ok"]:
                continue
            cands = [i for i in pre_pri[req] if i not in s]
            if not cands:
                continue
            # take a piece that closes several patterns of the requirement at once
            # ("mentioned exact.py" is weaker than "exact.py + enumeration over connected components"),
            # but it MUST fit: otherwise force-include breaks sumL <= B and the artifact is infeasible.
            room = payload_budget - sum(L[i] for i in s)
            fitting = [i for i in cands if L[i] <= max(room, 0)]
            if not fitting:
            # no room -> displace the chunks with the worst DENSITY that are not
            # the sole carriers of already-closed points
                cur = coverage_audit(s, chunks, meta, primary_only=True, gate=True)
                sole = {i for ids in cur.values() for i in ids if len(ids) == 1}
                out = sorted([i for i in s if i not in sole and not meta[i]],
                             key=lambda i: dens(i, s - {i}))
                for cand in sorted(cands, key=lambda i: -req_strength(chunks[i], req)):
                    if L[cand] > payload_budget:
                        continue
                    for d in out:
                        if sum(L[i] for i in s) + L[cand] <= payload_budget:
                            break
                        s.discard(d)
                        evicted.append(d)
                    if sum(L[i] for i in s) + L[cand] <= payload_budget:
                        fitting = [cand]
                        break
            fitting = fitting or cands  # no option at all: take the best and honestly report infeasible
            pick = max(fitting, key=lambda i: (req_strength(chunks[i], req), -L[i],
                                               R[i] - sum(w for j, w in pc.PARTNER[i] if j in s)))
            s.add(pick)
            forced.append((req, pick))
            # there is a carrier but the evidence is thin (union below the bar) -> add a chunk that
            # contributes the MAXIMUM NUMBER OF NEW patterns of this requirement. The fit test used to be
            # the FIRST rejection ("if it doesn't fit in the remainder it is not a candidate"), which
            # left the gate at 3/4 with a tightly packed payload and ~300 tokens of the budget idle.
            # Now, as in the carrier branch, we displace the chunks with the worst density that are
            # NOT carriers at all to make room for the addition (any evidence for any point, and the
            # sole carrier of a closed point, stay untouched).
            def has_evidence(i):
                return any(re.search(p, chunks[i][2], re.I)
                           for q in REQUIRE for p in REQUIRE[q])
            for _ in range(3):
                st = gate_state(s, chunks, meta)[req]
                if st["ok"]:
                    break
                room = payload_budget - sum(L[i] for i in s)
                gain = []
                for i in pre_pri_all(req):
                    if i in s:
                        continue
                    new = chunk_pat_hits(chunks, i, req) - set(st["pats"])
                    if new:
                        gain.append((len(new), -L[i], R[i], i))   # shorter = cheaper at equal strength
                if not gain:
                    break
                gain.sort(reverse=True)
                add = next((g[3] for g in gain if L[g[3]] <= max(room, 0)), None)
                if add is None:
                    cur = coverage_audit(s, chunks, meta, primary_only=True, gate=True)
                    sole = {i for ids in cur.values() for i in ids if len(ids) == 1}
                    out = sorted([i for i in s if i not in sole and not meta[i]
                                  and not has_evidence(i)], key=lambda i: dens(i, s - {i}))
                    for g in gain:                      # best by pattern gain
                        cand = g[3]
                        for d in out:
                            if sum(L[i] for i in s) + L[cand] <= payload_budget:
                                break
                            s.discard(d)
                            evicted.append(d)
                        if sum(L[i] for i in s) + L[cand] <= payload_budget:
                            add = cand
                            break
                if add is None:
                    break
                before = gate_state(s, chunks, meta)
                s.add(add)
                after = gate_state(s, chunks, meta)
                if any(before[q]["ok"] and not after[q]["ok"] for q in REQUIRE):
                    s.discard(add)                     # knocked out another point -> roll back
                    break
                forced.append((req + "+evidence", add))
        if forced:
            protect = {i for _, i in forced}
            # also protect the already-selected primary carriers of the required facts,
            # otherwise repair would throw away coverage we meant to keep
            protect |= {i for i in s if not meta[i] and any(
                re.search(p, chunks[i][1] + "\n" + chunks[i][2], re.I)
                for req in REQUIRE for p in REQUIRE[req])}
            s, fits = repair_protected(s, protect, payload_budget, L, R, pc.PARTNER)
            s = pc.fill(s)
            if verbose:
                print("# coverage force-include:",
                      ", ".join(f"{q}->#{i}" for q, i in forced),
                      f"(fit={fits}, {len(protect)} chunk"
                      + (f"s protected, {sorted(evicted)} evicted for space" if evicted else "") + ")")
        return s, b, runs, forced

    # ------------------------------------------------------------------ digest.md
    trimmed = []

    def render(sel, base=None, loc_val="—"):
        """Build digest.md for a set sel; ev/cov are computed from sel itself.
        base=(tk,mr) are the Top-K/MMR baselines: they depend only on pc.BUDGET, not on sel,
        so they are computed once per limit rather than on every render() call."""
        ev = pc.eval_sel(sel)
        if base is None:
            tk = pc.eval_sel(pc.greedy_topk())
            mr = pc.eval_sel(pc.greedy_mmr(0.5))
        else:
            tk, mr = base
        cov = coverage_audit(sel, chunks, meta, primary_only=True, gate=True)
        cov_a = coverage_audit(sel, chunks)
        gs = gate_state(sel, chunks, meta)
        cov_pri = {q: [i for i in sorted(sel)
                       if not meta[i] and chunk_pat_hits(chunks, i, q)] for q in REQUIRE}
        n_cov = sum(1 for v in gs.values() if v["ok"])
        b = []
        # The frame eats ~500 tokens that would otherwise go to evidence, so it is terse:
        # 3 header lines instead of a wall, chunk headings without the head preview and without R.
        b.append(f"# Session digest {SESSION_ID} (packed by `pack_context.py` -> qbsolve PT)")
        b.append(f"QUBO/Ising selection p={best['price']} permille: {ev['n_chunks']} chunks / "
                 f"sum L {ev['tokens']} at a limit of {pc.BUDGET} (corpus {len(chunks)} chunks / "
                 f"{sum(L)} tokens), net-score {net(ev['score'], sel):.3f} permille -- coverage "
                 f"bonus {COV_BONUS} permille x{sum(1 for i in carriers if i in sel)}/{n_bonus} deducted. "
                 f"Tokens: cyrillic/{CYR_DIV}, other/{OTH_DIV} -- an upper bound, no tiktoken.")
        b.append("coverage (gate = a PRIMARY carrier matching >="
                 + "/".join(str(MIN_STRENGTH[k]) for k in REQUIRE)
                 + " patterns AND a union of primary carriers >="
                 + "/".join(str(UNION_MIN[k]) for k in REQUIRE)
                 + "; restatements/self-quotes/packing chatter do not count): "
                 + " | ".join(f"{k}:{'OK' if v['ok'] else 'NO'} u{v['union']}"
                              f" [{', '.join('#' + str(i) for i in cov_pri.get(k, [])) or '—'}]"
                              for k, v in gs.items()))
        b.append(f"checked independently: recomputed deltaE {best['energy_err']:.1e}, QUBO<->Ising {ident:.1e}, "
                 f"{loc_val}, swap_acc={o['swap_acceptance_overall']}, warnings={o['warnings']}.")
        b.append(f"cut: thinking {n_think} blocks (~{n_think_tok} tokens), self-tech {n_self} "
                 f"chunks, meta {sum(1 for m in meta if m)}, post-trim {len(trimmed)} {trimmed}; "
                 "added by the gate: "
                 + (" ".join(f"{q}#{j}" for q, j in forced if j in sel) or "not needed")
                 + (" ; polish/repair evicted: "
                    + " ".join(f"{q}#{j}" for q, j in forced if j not in sel)
                    if any(j not in sel for _, j in forced) else "") + ".")
        b.append("")
        b.append("## Chunks (in session order; a star marks a gate requirement carrier)")
        for i in sorted(sel):
            kind, head, txt, mi = chunks[i]
            tags = [q for q, ids in cov.items() if i in ids]
            tag = (" ⚠" + ",".join(tags)) if tags else ""
            b.append("")
            b.append(f"### #{i} {kind}/{fams[i]} L={L[i]}{tag}")
            # chunk bodies contain their own ``` (shell output with code blocks), so the outer
            # fence must be longer -- otherwise markdown cuts the evidence in half
            fence = "````" if "```" in txt else "```"
            b.append(fence)
            b.append(txt)
            b.append(fence)
        b.append("")
        b.append(CUT_HEADER)
        b.append(f"- thinking: {n_think} blocks / ~{n_think_tok} tokens (their conclusions are in the "
                 "texts and tool replies); bring them back with --with-thinking")
        b.append(f"- self-tech (dumps of the packer and its logs): {n_self} chunks dropped from the corpus -- "
                 "otherwise the gate regexes would close the coverage on their own")
        b.append(f"- meta restatements of the task/background: {sum(1 for m in meta if m)} chunks with R=0; "
                 f"{sum(1 for i in sel if meta[i])} of them remain in the selection")
        b.append(f"- post-trim to the artifact budget: {len(trimmed)} chunks {trimmed}")
        b.append(f"- the frame in total (this header + headings) is ~{est_tokens(chr(10).join(b)) - ev['tokens']} tokens")
        # The artifact size is measured on the FINISHED text, iteratively: the size line itself
        # costs tokens too (without it the digest does not answer "did I fit the budget"). We keep
        # the worst measurement -- the estimate is already an upper bound, no reason to lower it.
        b.insert(1, "size: --")
        nmax, over = 0, 0
        for _ in range(3):
            nmax = max(nmax, est_tokens("\n".join(b) + "\n"))
            over = nmax - target
            b[1] = (f"size: ~{nmax} tokens (upper estimate) at budget {a.budget} and target "
                    f"{target}"
                    + (" -- TARGET EXCEEDED: the reserve was spent to get full coverage"
                       if over > 0 else " -- target met"))
        return "\n".join(b) + "\n", ev, cov, cov_a, n_cov, tk, mr

    def trim_to_fit(sel, digest, ev, cov, n_cov, tk, mr, cov_a, base, loc_val, limit=None):
        """Drop chunks until the FINISHED artifact fits the target limit; coverage may not fall.
        limit=None -> the target size (budget - reserve); for the user's hard limit we
        pass limit=budget explicitly."""
        lim = target if limit is None else limit
        guard = 0
        while est_tokens(digest) > lim and guard < 40:
            guard += 1
            carriers = {i for ids in cov.values() if len(ids) == 1 for i in ids}
            # the strongest carrier of each requirement never leaves while the frame is squeezed
            carriers |= {max(ids, key=lambda i: req_strength(chunks[i], req))
                         for req, ids in cov.items() if ids}
            cands = sorted([i for i in sel if i not in carriers and not meta[i]],
                           key=lambda i: pc.marginal(i, sel - {i}) / max(L[i], 1))
            moved = False
            for w in cands:
                d2, e2, c2, a2, n2, t2, m2 = render(sel - {w}, base, loc_val)
                if n2 >= n_cov:
                    sel, digest, ev, cov, cov_a, n_cov = sel - {w}, d2, e2, c2, a2, n2
                    tk, mr = t2, m2
                    trimmed.append(w)
                    moved = True
                    break
            if not moved:
                break
        return sel, digest, ev, cov, cov_a, n_cov, tk, mr

    def polish(sel, digest, ev, cov, cov_a, n_cov, tk, mr, base, loc_val, limit=None):
        """Post-gate polish. QUBO knows nothing about the hard coverage requirement, and the gate
        plus frame squeezing push the solution BELOW the baselines. So optimise the set further
        with a local search on the HONEST objective score=rel-pen, now under both constraints:
        sum L <= payload limit (evaluation units match L) and the FINISHED artifact <= target.
        Coverage (the primary gate) may not fall -- the checks are cheap only for candidates
        that pass the proxy filter, so we do not run regexes over the whole corpus every step."""
        def score_of(s):
            return pc.eval_sel(s)["score"]
        plim = target if limit is None else limit

        def moves(s):
            out = []
            for k in range(len(chunks)):
                if k not in s and not meta[k] and R[k] > 0:
                    out.append(("add", frozenset(s | {k})))
            for i in sorted(s):
                rest = s - {i}
                out.append(("drop", frozenset(rest)))
                for k in range(len(chunks)):
                    if k not in rest and not meta[k] and R[k] > 0:
                        out.append(("swap", frozenset(rest | {k})))
            return out

        cur, curev, curd, curcov, cursel = digest, ev, digest, cov, set(sel)
        curcov_a, curn = cov_a, n_cov
        gained = 0
        for _ in range(4):
            scored = []
            for tag, s2 in moves(cursel):
                if sum(L[i] for i in s2) > pc.BUDGET:
                    continue
                scored.append((score_of(s2), tag, s2))
            scored.sort(key=lambda z: -z[0])
            took = False
            for sc, tag, s2 in scored[:25]:
                if sc <= curev["score"]:
                    break
                st2 = gate_state(s2, chunks, meta)
                if not all(st2[r]["ok"] for r in REQUIRE):
                    continue
                d2, e2, c2, a2, n2, t2, m2 = render(set(s2), base, loc_val)
                if est_tokens(d2) > plim:
                    continue
                cursel, curev, curd, curcov, curcov_a, curn = set(s2), e2, d2, c2, a2, n2
                gained += 1
                took = True
                break
            if not took:
                break
        return cursel, curd, curev, curcov, curcov_a, curn, gained

    # We do NOT know the frame in advance (it depends on the chunk count), so the payload
    # limit is found iteratively: measure the frame on the finished artifact -> rebuild.
    frame, sel, tk, mr = 0, set(), topk, mmr
    bestpass = None      # (key, snapshot of the pass) -- the FINAL choice is the BEST pass, not the last
    for attempt in (1, 2, 3, 4):
        # Passes 1-3 squeeze the payload so the artifact fits the TARGET (budget - reserve).
        # Pass 4 is the last one: if full coverage does not fit the target, try to bring the
        # gate up to the user's HARD limit (budget), eating our own reserve; the overshoot
        # is printed honestly in the artifact -- there is no reason to lie about the budget.
        if attempt == 4:
            b0 = bestpass[1] if bestpass else None
            # the point of pass 4: assemble full coverage WITHOUT exceeding the user's budget.
            # If it already fits inside the target, the pass is unnecessary.
            if b0 and b0["n_cov"] == len(REQUIRE) and b0["got"] <= target:
                break
            if b0:
                print(f"# target {target} gives neither full coverage nor a fit within budget "
                      f"(best pass {b0['n_cov']}/{len(REQUIRE)} at {b0['got']} tokens); "
                      f"trying payload = budget {a.budget} minus the frame", flush=True)
            allowance = a.budget
        else:
            allowance = target
        payload_budget = max(200, allowance - frame)
        trimmed.clear()
        sel, best, runs, forced = select(payload_budget, verbose=(attempt == 1))
        forced_req = {}
        for q, j in forced:
            forced_req.setdefault(q, []).append(j)
        ident = pc.verify_identity(best["model"], trials=2000)
        o = best["out"]
        base = (pc.eval_sel(pc.greedy_topk()), pc.eval_sel(pc.greedy_mmr(0.5)))
        # the 1/2-opt status is computed BEFORE rendering, once per pass: it is expensive,
        # and the header must state the status of the set that actually ends up in the artifact
        loc, _ls = pc.local_opt_check(sel)
        digest, ev, cov, cov_all, n_cov, tk, mr = render(sel, base, loc)
        sel, digest, ev, cov, cov_all, n_cov, tk, mr = trim_to_fit(
            sel, digest, ev, cov, n_cov, tk, mr, cov_all, base, loc, limit=allowance)
        if trimmed:  # the set after squeezing is different -> recompute the status and header
            loc, _ls = pc.local_opt_check(sel)
            digest, ev, cov, cov_all, n_cov, tk, mr = render(sel, base, loc)
        # polish under the same budget/gate, but on the final set already
        sel, digest, ev, cov, cov_all, n_cov, npol = polish(
            sel, digest, ev, cov, cov_all, n_cov, tk, mr, base, loc, limit=allowance)
        if npol:
            loc, _ls = pc.local_opt_check(sel)
            digest, ev, cov, cov_all, n_cov, tk, mr = render(sel, base, loc)
        frame = est_tokens(digest) - ev["tokens"]
        got = est_tokens(digest)
        print(f"# pass {attempt}: payload limit {payload_budget} -> {ev['n_chunks']} chunks / "
              f"{ev['tokens']} tokens + frame {frame} = artifact {got} tokens "
              f"(pass allowance {allowance}; target {target} = budget {a.budget} minus reserve "
              f"{a.reserve}), coverage {n_cov}/{len(REQUIRE)}, post-trim {len(trimmed)}, "
              f"polish {npol}")
        # snapshot of the pass. Priority order: first FULL coverage (the hard requirement),
        # then fitting the user's budget, then the target (reserve), then net-score.
        key = (n_cov, got <= a.budget, got <= target, net(ev["score"], sel))
        snap = dict(sel=set(sel), digest=digest, ev=ev, cov=cov, cov_all=cov_all, n_cov=n_cov,
                    tk=tk, mr=mr, frame=frame, got=got, trimmed=list(trimmed),
                    forced=list(forced), evicted=list(evicted), best=best, ident=ident,
                    o=o, loc=loc, npol=npol, payload=payload_budget)
        if bestpass is None or key > bestpass[0]:
            bestpass = (key, snap)
        if got <= target and not trimmed and n_cov == len(REQUIRE):
            break

    # Previously the LAST pass counted as the final one: as the payload shrank it lost
    # coverage (4/4 -> 3/4) even though an earlier pass had it. Restore the best pass.
    if bestpass and bestpass[1]["digest"] is not digest:
        p = bestpass[1]
        sel, digest, ev, cov, cov_all, n_cov, tk, mr = (
            p["sel"], p["digest"], p["ev"], p["cov"], p["cov_all"], p["n_cov"], p["tk"], p["mr"])
        trimmed, forced, evicted = p["trimmed"], p["forced"], p["evicted"]
        best, ident, o, loc, npol, frame, got = (
            p["best"], p["ident"], p["o"], p["loc"], p["npol"], p["frame"], p["got"])
        pc.BUDGET = p["payload"]
        print(f"# chose the pass with payload limit {p['payload']}: coverage "
              f"{n_cov}/{len(REQUIRE)}, artifact {got} tokens", flush=True)

    # The HARD limit is the user's budget. If the chosen pass does not fit, squeeze the chunks
    # down to budget (the guard in trim does not let closed requirements fall); if it still
    # does not fit, the header says so -- rather than claiming "it fitted".
    if est_tokens(digest) > a.budget:
        sel, digest, ev, cov, cov_all, n_cov, tk, mr = trim_to_fit(
            sel, digest, ev, cov, n_cov, tk, mr, cov_all, base, loc, limit=a.budget)
        loc, _ls = pc.local_opt_check(sel)
        base = (pc.eval_sel(pc.greedy_topk()), pc.eval_sel(pc.greedy_mmr(0.5)))
        digest, ev, cov, cov_all, n_cov, tk, mr = render(sel, base, loc)
        frame, got = est_tokens(digest) - ev["tokens"], est_tokens(digest)
        print(f"# squeeze to the hard limit {a.budget}: artifact {got} tokens, "
              f"coverage {n_cov}/{len(REQUIRE)}, post-trim {sorted(set(trimmed))}", flush=True)

    if a.enum_pool:
        enum_sel, pool = pc.enum_exact(a.enum_pool)
    cov_enum = (gate_state(enum_sel, chunks, meta) if enum_sel else None)
    _ee = pc.eval_sel(enum_sel) if enum_sel else None
    escore = net(_ee["score"], _ee["sel"]) if _ee else float("nan")
    print(f"# enumeration (pool {len(pool) if pool else 0}): score={escore:.3f}, "
          f"coverage {sum(1 for v in (cov_enum or {}).values() if v['ok'])}/{len(REQUIRE)}")

    print(f"# RESULT: {ev['n_chunks']} chunks, sum L={ev['tokens']}/{pc.BUDGET} "
          f"{'within limit' if ev['fits'] else 'LIMIT BROKEN'}, "
          f"artifact {est_tokens(digest)} tokens (budget {a.budget}), "
          f"score={net(ev['score'], sel):.3f} permille, families {ev['n_topics']}, "
          f"duplicate pairs {ev['dup_pairs']} | {loc}")
    # a fair comparison: measure the coverage gate for the baselines too -- otherwise
    # "Top-K is better" only means "Top-K ignores the required items"
    def gate_of(ev_):
        return sum(1 for v in gate_state(ev_["sel"], chunks, meta).values() if v["ok"])
    print(f"#   comparison at the same limit of {pc.BUDGET} tokens, net-score (permille) and items closed "
          f"out of {len(REQUIRE)}: Top-K {net(tk['score'], tk['sel']):.3f}/{gate_of(tk)} | "
          f"MMR {net(mr['score'], mr['sel']):.3f}/{gate_of(mr)} | "
          f"QUBO {net(ev['score'], sel):.3f}/{n_cov} | enumeration "
          f"{(net(*(lambda e: (e['score'], e['sel']))(pc.eval_sel(enum_sel))) if enum_sel else float('nan')):.3f}/"
          f"{sum(1 for v in (cov_enum or {}).values() if v['ok'])}")
    print(f"#   solver: best={o['best_energy']:.2f} greedy={o['greedy_energy']:.2f} "
          f"gap={o['greedy_gap_pct']}% swap_acc={o['swap_acceptance_overall']} "
          f"flips/s={o['flips_per_sec']:.3g} t={o['temperatures']['source']} "
          f"warnings={o['warnings']}")
    print(f"#   independent E recomputation: diff={best['energy_err']:.2e}; "
          f"QUBO<->Ising identity max|diff|={ident:.9f}")
    gs_final = gate_state(sel, chunks, meta)
    print("# coverage of the required items (gate = a PRIMARY carrier matching >MIN_STRENGTH patterns "
          "AND a union of primaries >=UNION_MIN; the same text as in the digest.md header):")
    for req, have in cov.items():
        allh = cov_all[req]
        g = gs_final[req]
        print(f"   [{'OK ' if g['ok'] else 'NO'}] {req:11s} carrier {'OK' if g['single'] else 'Weak'}"
              f" union {g['union']}/{g['n_union']} | primary {have[:4]}"
              f"{'...' if len(have) > 4 else ''} | total {len(allh)} "
              f"(of which {len(allh) - len(have)} restatements)")
        for i, s in evidence_lines(chunks, sel, req):
            print(f"        #{i}: {s}")
        if have:
            bs = max(have, key=lambda i: req_strength(chunks[i], req))
            print(f"        carrier: #{bs} closes {req_strength(chunks[bs], req)}"
                  f"/{len(REQUIRE[req])} requirement patterns")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "digest.md").write_text(digest, encoding="utf-8")
    # self-quote check: look ONLY at the chunk bodies (between the fences) -- the report frame
    # itself uses words like "post-trim"/"patterns matched", which is not evidence contamination
    bodies = "\n".join(chunks[i][2] for i in sorted(sel))
    contam = [p for p in SELF_BODY if re.search(p, bodies, re.I)]
    print(f"# digest.md self-quote check: {'CLEAN' if not contam else 'MARKERS ' + str(contam)}",
          flush=True)
    rep = {
        "session": SESSION_ID, "live_total_tokens": tot[0], "live_input_tokens": tot[1],
        "corpus_chunks": len(chunks), "dropped_self_chunks": n_self,
        "raw_pairs": n_raw_pairs, "kept_pairs": len(pairs),
        "edge_min": EDGE_MIN, "edge_cap_per_node": EDGE_CAP_PER_NODE,
        "meta_chunks": sum(1 for m in meta if m),
        "self_contamination_markers": contam,
        "budget": a.budget, "target_tokens": target, "payload_budget": pc.BUDGET, "frame_tokens_est": frame,
        "artifact_tokens_est": est_tokens(digest), "reserve": a.reserve,
        "token_est_model": f"cyr/{CYR_DIV}+other/{OTH_DIV} (upper bound)",
        "artifact_tokens_lenient": est_tokens_lenient(digest),
        "n_chunks": len(chunks), "sum_L_est": sum(L), "pairs": len(pairs),
        "selected": sorted(sel), "sel_tokens": ev["tokens"],
        "coverage_evicted": list(evicted), "polish_moves": npol,
        "sel_score_permille": ev["score"], "sel_score_net_permille": net(ev["score"], sel),
        "cov_bonus_each": COV_BONUS, "cov_carriers": carriers, "post_trim": trimmed,
        "best_price": best["price"],
        "solver": {"best_energy": o["best_energy"], "greedy_energy": o["greedy_energy"],
                   "greedy_gap_pct": o["greedy_gap_pct"],
                   "swap_acceptance_overall": o["swap_acceptance_overall"],
                   "flips_per_sec": o["flips_per_sec"], "rounds_done": o["rounds_done"],
                   "temperatures": o["temperatures"], "warnings": o["warnings"]},
        "independent": {"energy_abs_diff": best["energy_err"], "identity_max_abs_diff": ident,
                        "local_opt": loc},
        "baselines": {"topk": tk["score"], "mmr": mr["score"], "qubo": ev["score"],
                      "enum": pc.eval_sel(enum_sel)["score"] if enum_sel else None,
                      "enum_pool": pool},
        "gate": {k: {"single": v["single"], "union": v["union"], "need_union": v["n_union"],
                     "ok": v["ok"], "patterns_hit": v["pats"]} for k, v in
                 gate_state(sel, chunks, meta).items()},
        "min_strength": MIN_STRENGTH, "union_min": UNION_MIN,
        "coverage_primary": cov, "coverage_any": cov_all, "forced": [[q, i] for q, i in forced],
        "coverage_evidence": {q: [[i, s] for i, s in evidence_lines(chunks, sel, q, cap=4, width=400)]
                              for q in REQUIRE},
        "meta_chunk_examples": [chunks[i][1][:90] for i in range(len(chunks)) if meta[i]][:8],
        "chunk_meta": [{"i": i, "kind": chunks[i][0], "head": chunks[i][1], "family": fams[i],
                        "L": L[i], "R": R[i], "meta": meta[i]} for i in sorted(sel)],
        "timing_s": round(time.time() - t0, 2),
    }
    (RESULTS / "digest_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    (RESULTS / f"qb_in_digest_p{best['price']}.json").write_text(
        json.dumps(best["task"], indent=1), encoding="utf-8")
    (RESULTS / f"solver_digest_p{best['price']}.json").write_text(
        json.dumps(o, indent=1), encoding="utf-8")
    print(f"# written: {RESULTS}/digest.md ({len(digest.encode())} bytes / {len(digest)} chars, "
          f"~{est_tokens(digest)} tokens), digest_report.json; {time.time()-t0:.1f} s")

if __name__ == "__main__":
    main()
