"""Stage 2: AST USE-зависимостей -> переменные QUBO -> Ising (h, J) -> /tmp/qbuse/qb_in.json

Модель (максимизируем выгоду G, решателю отдаём f = -G -> E(s)):
  x_(p,f) = 1  флаг f пакета p из @world остаётся ВКЛЮЧЕННЫМ, 0 = выключаем.
  y_d     = 1  пакет d отвяжется (его больше не требует ни один корень @world/@system).
  G = sum_d w_d y_d - sum_i price_i (1-x_i)
  семантика y_d = "все держатели выключены И все forbid-флаги включены" линеаризуется точно:
     +w_d y_d  -(w_d+1) y_d x_h  -(w_d+1) y_d (1-x_f)
"""
import os, re, json, sys, collections

IDX = json.load(open("/tmp/qbuse/idx.json"))
PKGS = IDX["pkgs"]
BY_KEY = {}
for pf, v in PKGS.items():
    BY_KEY.setdefault(v["key"], []).append(pf)

SYSTEM = set(IDX["system"])
WORLD_ATOMS = IDX["world"]
FORCED = set(IDX["forced"])

USE_EXPAND_PREFIX = ("abi_", "cpu_flags_", "elibc_", "kernel_", "python_", "ruby_",
                     "l10n_", "input_devices_", "audio_devices_", "video_cards_",
                     "llvm_slot_", "ffmpeg_", "gstreamer_", "php_", "luajit_", "tcl_")
USE_EXPAND_EXACT = {"amd64", "x86", "multilib", "kernel_FreeBSD"}

TOKEN_RE = re.compile(r"\|\|\s*\(|&&\s*\(|[()]|!?[\w.+-]*\?|[^\s()]+")

def pn_of(atom):
    a = atom.strip()
    while a and a[0] in "=~<>!":
        a = a[1:]
    if a.startswith("*"):
        a = a[1:]
    a = re.sub(r"\[.*\]$", "", a)
    a = re.sub(r":.*$", "", a)
    a = a.rstrip("=")
    mm = re.match(r"^(.*?)-(\d[^:]*)$", a)
    if mm:
        a = mm.group(1)
    if "/" not in a or not re.match(r"^[\w.-]+/[\w+@.-]+$", a):
        return None
    return a

def parse(s):
    """dep-string -> узлы ('atom',a) | ('group',op,[...]) | ('cond',flag,neg,[...]) | ('block',a)"""
    toks = TOKEN_RE.findall(s or "")
    pos = [0]
    def group(stop):
        nodes = []
        while pos[0] < len(toks):
            t = toks[pos[0]]
            if t == stop:
                pos[0] += 1
                return nodes
            pos[0] += 1
            if t in ("||(", "&&(") or (t in ("||", "&&") and pos[0] < len(toks)):
                if t in ("||", "&&"):
                    t = t + "("
                    # '|| (' мог разбиться на два токена
                    if pos[0] < len(toks) and toks[pos[0]] == "(":
                        pos[0] += 1
                nodes.append(("group", t[:-1], group(")")))
            elif t == "(":
                nodes.append(("group", "", group(")")))
            elif t.endswith("?") and re.match(r"^!?[\w.+-]+\?$", t):
                neg = t[0] == "!"
                flag = t[1:-1] if neg else t[:-1]
                if pos[0] < len(toks) and toks[pos[0]] == "(":
                    pos[0] += 1
                    nodes.append(("cond", flag, neg, group(")")))
            elif t.startswith("!"):
                nodes.append(("block", t.lstrip("!")))
            elif t.startswith("$"):
                pass
            else:
                nodes.append(("atom", t))
        return nodes
    return group(None)

def expand(a, cond, use, paths, forb, off, depth):
    """virtual/* разворачиваем в установленные провайдеры, иначе pin/holders будут ложными."""
    paths.setdefault(a, set()).add(frozenset(cond))
    if not a.startswith("virtual/") or depth > 2 or a.startswith("acct-"):
        return
    for pf in BY_KEY.get(a, []):
        rec = PKGS[pf]
        raw = (rec["raw"] or {})
        depstr = raw.get("RDEPEND") or rec["vdb_rdepend"]
        collect(parse(depstr), cond, set(rec["use"]), paths, forb, off, depth + 1)

def collect(nodes, cond, use, paths, forb, off, depth=0):
    """paths[a] : DNF (набор конъюнкций-флагов) условий присутствия a
       forb[a]  : флаги, которые нельзя выключать (иначе !f? ветка принесёт a)
       off[a]   : флаги, при включении которых a появится (сегодня ветка не активна)"""
    for n in nodes:
        if n[0] == "atom":
            a = pn_of(n[1])
            if a:
                expand(a, cond, use, paths, forb, off, depth)
        elif n[0] == "group":
            collect(n[2], cond, use, paths, forb, off, depth)
        elif n[0] == "cond":
            flag, neg, sub = n[1], n[2], n[3]
            on = flag in use
            if not neg:
                if on:
                    collect(sub, cond | {flag}, use, paths, forb, off, depth)
                else:
                    tp, tf, to = {}, {}, {}
                    collect(sub, cond, use, tp, tf, to, depth)
                    for a in tp:
                        off.setdefault(a, set()).update(cond)
            else:
                if not on:
                    collect(sub, cond, use, paths, forb, off, depth)
                else:
                    tp, tf, to = {}, {}, {}
                    collect(sub, cond, use, tp, tf, to, depth)
                    for a in tp:
                        forb.setdefault(a, set()).add(flag)
                    for a in tf:
                        forb.setdefault(a, set()).update(tf[a])

def world_roots():
    roots = []
    for atom in WORLD_ATOMS:
        pkey = pn_of(atom)
        m = re.search(r":(\d\S*)", atom)
        slot = m.group(1).rstrip("=") if m else None
        cands = BY_KEY.get(pkey, [])
        if not cands:
            print(f"!! world-атом не установлен: {atom}", file=sys.stderr)
            continue
        if slot and len(cands) > 1:
            cands = [c for c in cands if PKGS[c]["slot"].split("/")[0] == slot] or cands
        roots.append((pkey, cands[0]))
    return roots

def main():
    roots = world_roots()
    hard, held, forbid, newdep = (collections.defaultdict(set),
                                  collections.defaultdict(dict),
                                  collections.defaultdict(set),
                                  collections.defaultdict(set))
    gated, mismatch = {}, {}
    for pkey, pf in roots:
        rec = PKGS[pf]
        use = set(rec["use"])
        raw = rec["raw"] or {}
        depstr = " ".join(x for x in (raw.get("RDEPEND", ""), raw.get("PDEPEND", "")) if x)
        paths, forb, off = {}, {}, {}
        collect(parse(depstr), frozenset(), use, paths, forb, off, 0)
        flags = {f for c in set().union(*paths.values()) for f in c}
        flags |= {f for s in forb.values() for f in s}
        flags = {f for f in flags if f in use and f not in FORCED
                 and not f.startswith(USE_EXPAND_PREFIX) and f not in USE_EXPAND_EXACT}
        gated[pkey] = dict(pf=pf, flags=sorted(flags), src=raw.get("_src", "?"),
                           n_atoms=len(paths), all_use=sorted(use),
                           defaults=sorted({t[:-3] for t in rec["iuse"] if t.endswith("(+)")}),
                           pkguse=rec["pkguse"].split())
        # контроль качества: наша оценка против того, что portage записал при мердже
        vdb_atoms = set()
        for t in (rec["vdb_rdepend"] + " " + rec["vdb_pdepend"]).split():
            if t.startswith("!") or t in ("||", "&&", "(", ")") or t.endswith("?"):
                continue                      # блокеры/операторы/условия - не требования
            a = pn_of(t)
            if a:
                vdb_atoms.add(a)
        mine = set(paths)
        mismatch[pkey] = dict(missing=sorted(mine - vdb_atoms), extra=sorted(vdb_atoms - mine),
                              src=raw.get("_src", "?"))
        #Safety-net: атом реально требуется корнем (vdb merged), но нашим AST не объясняется
        #флагом -> считаем его безусловно закреплённым (консервативно, ложных отвязок не даёт).
        for a in vdb_atoms - mine:
            hard[a].add(pkey)
        for a, ps in paths.items():
            if any(len(c) == 0 for c in ps):
                hard[a].add(pkey)
            for c in ps:
                for f in c:
                    if f in flags:
                        held[a].setdefault(f"{pkey}|{f}", 0)
        for a, fs in forb.items():
            for f in fs:
                if f in flags:
                    forbid[a].add(f"{pkey}|{f}")

    def size(key):
        c = BY_KEY.get(key, [])
        return max((PKGS[x]["bytes"] for x in c), default=0)

    rootkeys = {p for p, _ in roots}
    cand = {}
    for a, hs in held.items():
        if a in SYSTEM or a.startswith(("virtual/", "acct-")) or a in rootkeys or a in hard:
            continue
        fr = {v for v in forbid.get(a, ()) if v not in hs}
        cand[a] = dict(bytes=size(a), holders=sorted(hs), forbid=sorted(fr))
    # цена за "появится новый пакет", если флаг выключить (ветка !f? с нерасположенным атомом)
    sizes = sorted(c["bytes"] for c in cand.values())
    med = sizes[len(sizes) // 2] if sizes else 1 << 20
    UNITS = float(os.environ.get("UNITS", 1024.0))   # байт на единицу энергии (1024 = КиБ)
    add_cost = collections.defaultdict(int)
    for a, fs in forbid.items():
        if size(a) == 0 and a not in SYSTEM:
            for v in fs:
                if v in {x for c in cand.values() for x in c["holders"]}:
                    add_cost[v] += med
    tot = sum(c["bytes"] for c in cand.values())
    print(f"roots: {len(roots)} | кандидатов-зависимостей: {len(cand)} "
          f"| суммарно {tot/2**20:.1f} MiB | медианный размер {med/2**20:.2f} MiB")
    multi = sum(1 for c in cand.values() if len(c["holders"]) >= 2)
    print(f"  holders=1: {len(cand)-multi}, holders>=2: {multi}, "
          f"с forbid: {sum(1 for c in cand.values() if c['forbid'])}, "
          f"пакетов-новичков при выключении: {len(add_cost)}")
    print(f"  всего гейтящих USE-флагов у world: {sum(len(g['flags']) for g in gated.values())}, "
          f"из них полезны (что-то держат): {len({v for c in cand.values() for v in c['holders']})}")
    print("  топ-12 кандидатов по размеру:")
    for a, c in sorted(cand.items(), key=lambda kv: -kv[1]["bytes"])[:12]:
        print(f"    {a:38s} {c['bytes']/2**20:8.1f} MiB  holders={c['holders']}")
    yield_ = collections.defaultdict(int)
    for a, c in cand.items():
        if len(c["holders"]) == 1:
            yield_[c["holders"][0]] += c["bytes"]
    print("  топ-12 флагов (одиночные держатели, сумма MiB):")
    for v, b in sorted(yield_.items(), key=lambda kv: -kv[1])[:12]:
        print(f"    {v:42s} {b/2**20:7.2f} MiB")
    md = sum(1 for k, v in mismatch.items() if v["extra"] or v["missing"])
    print(f"  srcs: " + ", ".join(f"{k}:{v['src']}" for k, v in sorted(mismatch.items()) if v["src"] != "md5-exact"))
    bad = {k: v for k, v in mismatch.items() if v["missing"] or v["extra"]}
    print(f"  расхождений AST-развёртки с merged vdb RDEPEND у {len(bad)}/{len(roots)} корней")
    ex = collections.Counter(x for b in bad.values() for x in b["extra"])
    mi = collections.Counter(x for b in bad.values() for x in b["missing"])
    print(f"    чаще всего extra (у portage есть, у нас нет): {ex.most_common(6)}")
    print(f"    чаще всего missing (только у нас, ||/virtual): {mi.most_common(6)}")

    vars_ = sorted({v for c in cand.values() for v in c["holders"]})
    idx = {v: i for i, v in enumerate(vars_)}
    aux, ax = {}, sorted(a for a, c in cand.items() if len(c["holders"]) >= 2 or c["forbid"])
    for a in ax:
        aux[a] = len(vars_); vars_.append(f"Y:{a}"); idx[f"Y:{a}"] = len(vars_) - 1
    n = len(vars_)
    UNITS = float(os.environ.get("UNITS", 1024.0))   # байт на единицу энергии (1024 = КиБ)
    price = round(float(os.environ.get("PRICE_BYTES", med)) / UNITS)
    add_cost = {k: round(v / UNITS) for k, v in add_cost.items()}
    Q = collections.defaultdict(float)      # конвенция G (максимизируем)
    const_G = 0.0
    for v in vars_:
        if not v.startswith("Y:"):
            i = idx[v]
            Q[(i, i)] += price + add_cost.get(v, 0)
            const_G -= price + add_cost.get(v, 0)
    for a, c in cand.items():
        w = round(c["bytes"] / UNITS); P = w + 1.0
        if a in aux:
            j = aux[a]
            Q[(j, j)] += w
            for v in c["holders"]:
                i = idx[v]
                Q[(min(i, j), max(i, j))] -= P
            for v in c["forbid"]:
                i = idx[v]
                Q[(j, j)] -= P
                Q[(min(i, j), max(i, j))] += P
        else:
            (v,) = c["holders"]
            i = idx[v]
            Q[(i, i)] -= w
            const_G += w
    Qf = collections.defaultdict(float)     # f = -G (минимизируем)
    for (i, j), v in Q.items():
        Qf[(i, j)] = -v
    h = [0.0] * n
    for i in range(n):
        h[i] = -Qf[(i, i)] / 2.0
    for (i, j), v in Qf.items():
        if i != j:
            h[i] -= v / 4.0; h[j] -= v / 4.0
    edges = [[i, j, v / 4.0] for (i, j), v in sorted(Qf.items()) if i < j and abs(v) > 1e-12]
    C = sum(Qf[(i, i)] / 2.0 for i in range(n)) + \
        sum(v / 4.0 for (i, j), v in Qf.items() if i < j)
    # E(s) = f(x) - C ; G(x) = const_G - f(x) = const_G - C - E(s)
    tag = os.environ.get("TAG", f"{int(price//2**20)}KiB")
    json.dump(dict(n=n, h=h, edges=edges), open(f"/tmp/qbuse/qb_in_{tag}.json", "w"))
    json.dump(dict(vars=vars_, idx=idx, aux=aux, cand=cand, gated=gated, hard=sorted(hard),
                   price=price, units=UNITS, add_cost=dict(add_cost), const_G=const_G, C=C, mismatch=mismatch,
                   Q_G={f"{i},{j}": v for (i, j), v in Q.items()}),
              open(f"/tmp/qbuse/model_{tag}.json", "w"))
    print(f"QUBO: n={n} = флагов {len(vars_)-len(aux)} + aux {len(aux)}, рёбер {len(edges)}, "
          f"const_G={const_G:.0f} C={C:.0f} price={price:.0f} units (1 unit = {UNITS:.0f} B)")
    # самопроверка тождеств на случайном x
    import random
    def f_of(x):
        return sum(Qf[(i, i)] * x[i] for i in range(n)) + \
               sum(v * x[i] * x[j] for (i, j), v in Qf.items() if i < j)
    def G_of(x):
        return const_G - f_of(x)
    def E_of(x):
        s = [1 - 2 * b for b in x]
        return sum(h[i] * s[i] for i in range(n)) + sum(w * s[i] * s[j] for i, j, w in edges)
    for _ in range(3):
        x = [random.randint(0, 1) for _ in range(n)]
        print("  тождество f=E+C:", round(f_of(x), 3), round(E_of(x) + C, 3),
              "| G=const-f:", round(G_of(x), 1), round(const_G - f_of(x), 1))

if __name__ == "__main__":
    main()
