"""Stage 8: V2 model, corrected against the independent verification.

The independent closure simulation (sim.py) + reverse index (verify.py) showed that
3 candidates CANNOT fall off (they are held by installed packages outside @world), and one more
has zero size:
   dev-libs/gmp     <- dev-libs/mpfr, dev-libs/mpc, app-crypt/swtpm, net-libs/gnutls
   dev-libs/nettle  <- net-libs/gnutls
   media-libs/dav1d <- media-video/ffmpeg (USE=dav1d, cannot be enabled: not a world flag)
   sys-firmware/seabios <- 0 bytes (virtual || alternative, not actually installed as a freeing)
We drop them from the candidate set and rebuild the QUBO.
"""
import json, os, collections

tag_in = "p5"
m = json.load(open(f"/tmp/qbuse/model_{tag_in}.json"))
PHANTOM = {"dev-libs/gmp", "dev-libs/nettle", "media-libs/dav1d", "sys-firmware/seabios"}
cand = {a: c for a, c in m["cand"].items() if a not in PHANTOM}
price, units, add_cost = m["price"], m["units"], m["add_cost"]

vars_ = sorted({v for c in cand.values() for v in c["holders"]})
idx = {v: i for i, v in enumerate(vars_)}
aux, ax = {}, sorted(a for a, c in cand.items() if len(c["holders"]) >= 2 or c["forbid"])
for a in ax:
    aux[a] = len(vars_); vars_.append(f"Y:{a}"); idx[f"Y:{a}"] = len(vars_) - 1
n = len(vars_)
Q = collections.defaultdict(float); const_G = 0.0
for v in vars_:
    if not v.startswith("Y:"):
        i = idx[v]
        Q[(i, i)] += price + add_cost.get(v, 0)
        const_G -= price + add_cost.get(v, 0)
for a, c in cand.items():
    w = round(c["bytes"] / units); P = w + 1.0
    if a in aux:
        j = aux[a]
        Q[(j, j)] += w
        for v in c["holders"]:
            Q[(min(idx[v], j), max(idx[v], j))] -= P
        for v in c["forbid"]:
            Q[(j, j)] -= P; Q[(min(idx[v], j), max(idx[v], j))] += P
    else:
        (v,) = c["holders"]
        Q[(idx[v], idx[v])] -= w
        const_G += w
Qf = {k: -v for k, v in Q.items()}
h = [-Qf[(i, i)] / 2.0 for i in range(n)]
for (i, j), v in Qf.items():
    if i != j:
        h[i] -= v / 4.0; h[j] -= v / 4.0
edges = [[i, j, v / 4.0] for (i, j), v in sorted(Qf.items()) if i < j and abs(v) > 1e-12]
C = sum(Qf[(i, i)] / 2.0 for i in range(n)) + sum(v / 4.0 for (i, j), v in Qf.items() if i < j)
json.dump(dict(n=n, h=h, edges=edges), open("/tmp/qbuse/qb_in_v2.json", "w"))
json.dump(dict(vars=vars_, idx=idx, aux=aux, cand=cand, gated=m["gated"], hard=m["hard"],
               price=price, units=units, add_cost=add_cost, const_G=const_G, C=C,
               mismatch=m["mismatch"], Q_G={f"{i},{j}": v for (i, j), v in Q.items()}),
          open("/tmp/qbuse/model_v2.json", "w"))
print(f"V2: candidates {len(cand)}, flag variables {n-len(aux)}, aux {len(aux)}, n={n}, edges {len(edges)}")
print(f"    const_G={const_G:.0f} C={C:.0f}")
tot = sum(c["bytes"] for c in cand.values())
print(f"    ceiling (all candidates): {tot/2**20:.2f} MiB")
