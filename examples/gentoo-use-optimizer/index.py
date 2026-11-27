"""Stage 1: index of installed packages from /var/db/pkg + raw dependencies.

Nothing is changed: read-only access to /var/db/pkg, /var/db/repos/*/metadata/md5-cache,
/var/lib/portage/world, and the profile files.
"""
import os, re, glob, json, sys

VDB = "/var/db/pkg"
REPOS = {r: f"/var/db/repos/{r}/metadata/md5-cache"
         for r in os.listdir("/var/db/repos")
         if os.path.isdir(f"/var/db/repos/{r}/metadata/md5-cache")}
PROFILE = os.path.realpath("/etc/portage/make.profile")

def read(p, default=""):
    try:
        with open(p) as f:
            return f.read().strip()
    except OSError:
        return default

def contents_bytes(d):
    """real bytes: portage SIZE (bytes); plus an extra stat() walk over CONTENTS."""
    size = int(read(os.path.join(d, "SIZE"), "0") or 0)
    stat = 0
    for line in read(os.path.join(d, "CONTENTS")).splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "obj":
            try:
                stat += os.stat(parts[1]).st_size
            except OSError:
                pass
    return size or stat, stat

def pn_of(atom):
    """cat/pn of a dependency atom (without versions/slots/use-deps)."""
    a = atom.strip()
    while a and a[0] in "=~<>!":
        a = a[1:]
    if a.startswith("*"):
        a = a[1:]
    a = re.sub(r"\[.*\]$", "", a)          # use-deps
    a = re.sub(r":.*$", "", a)             # slot/repo
    a = a.rstrip("=")
    if "/" not in a or not re.match(r"^[\w-]+/[\w+@.-]+$", a):
        return None
    return a

# ---------- profile: @system ----------
def load_system():
    out = set()
    f = "/tmp/system.txt"
    for line in read(f).splitlines():
        p = pn_of(line)
        if p:
            out.add(p)
    return out

# ---------- profile force/mask ----------
def profile_chain():
    """all profile ancestors (parent may be a list), in traversal order."""
    chain, queue, seen = [], [PROFILE], set()
    while queue:
        p = queue.pop(0)
        if not p or p in seen or not os.path.isdir(p):
            continue
        seen.add(p); chain.append(p)
        for l in read(os.path.join(p, "parent")).splitlines():
            l = l.strip()
            if l:
                queue.append(os.path.realpath(os.path.join(p, l)))
    return chain

def load_forced():
    """flags forced by the profile (they cannot be turned off by normal means)."""
    forced = set()
    for d in profile_chain():
        for name in ("use.force", "package.use.force", "use.stable.force"):
            f = os.path.join(d, name)
            if not os.path.isfile(f):
                continue
            for line in open(f):
                line = line.split("#")[0].strip()
                if not line:
                    continue
                toks = line.split()
                if name.startswith("package"):
                    # "atom flag1 flag2"
                    if len(toks) >= 2 and pn_of(toks[0]):
                        forced.update(t for t in toks[1:] if not t.startswith("-"))
                else:
                    forced.update(t for t in toks if not t.startswith("-"))
    return forced

# ---------- md5-cache ----------
def _parse_cache(path):
    rec = {}
    for line in open(path):
        line = line.rstrip("\n")
        if re.match(r"^[A-Z_0-9]+=", line):
            k, v = line.split("=", 1)
            rec[k] = v
    return rec

def md5_entry(cat, pv_pf, repo):
    base = os.path.join(REPOS.get(repo, "/nonexistent"), cat)
    if os.path.isfile(os.path.join(base, pv_pf)):
        rec = _parse_cache(os.path.join(base, pv_pf))
        rec["_src"] = "md5-exact"
        return rec
    m = re.match(r"^(.+?)-(\d.*)$", pv_pf)
    if not m or not os.path.isdir(base):
        return None
    pn, want = m.group(1), m.group(2)
    pat = re.compile(rf"^{re.escape(pn)}-(\d.*)$")     # SAME pn, otherwise the catch-all picks wrong
    cands = [(pat.match(f).group(1), f) for f in sorted(os.listdir(base)) if pat.match(f)]
    if not cands:
        return None
    ge = sorted(c for c in cands if c[0] >= want)
    pick = ge[0][1] if ge else sorted(cands)[-1][1]
    rec = _parse_cache(os.path.join(base, pick))
    rec["_src"] = f"md5-nearest:{pick} (installed is {pv_pf})"
    return rec

def main():
    system = load_system()
    forced = load_forced()
    pkgs = {}
    for d in sorted(glob.glob(os.path.join(VDB, "*", "*"))):
        if not os.path.isdir(d):
            continue
        cat = os.path.basename(os.path.dirname(d))
        pf = os.path.basename(d)
        m = re.match(r"^(.+?)-(\d.*)$", pf)
        pn = m.group(1)
        key = f"{cat}/{pn}"
        use = set(read(os.path.join(d, "USE")).split())
        rec = md5_entry(cat, pf, read(os.path.join(d, "repository"), "gentoo"))
        nbytes, nstat = contents_bytes(d)
        pkgs[f"{cat}/{pf}"] = dict(
            cat=cat, pn=pn, pv=pf, key=key, pf=pf,
            slot=read(os.path.join(d, "SLOT")),
            use=sorted(use),
            pkguse=read(os.path.join(d, "PKGUSE")),
            iuse=read(os.path.join(d, "IUSE")).split(),
            bytes=nbytes, stat_bytes=nstat,
            repo=read(os.path.join(d, "repository"), "gentoo"),
            raw=rec,
            vdb_rdepend=read(os.path.join(d, "RDEPEND")),
            vdb_pdepend=read(os.path.join(d, "PDEPEND")),
        )
    world_atoms = [l.strip() for l in read("/var/lib/portage/world").splitlines() if l.strip()]
    out = dict(pkgs=pkgs, system=sorted(system), world=world_atoms,
               forced=sorted(forced), profile_chain=profile_chain())
    with open("/tmp/qbuse/idx.json", "w") as f:
        json.dump(out, f)
    n_raw = sum(1 for v in pkgs.values() if v["raw"])
    tot = sum(v["bytes"] for v in pkgs.values())
    tot_sf = sum(v["stat_bytes"] for v in pkgs.values())
    diff = sum(1 for v in pkgs.values() if v["bytes"] == 0)
    print(f"installed PFs : {len(pkgs)}   md5-cache raw deps: {n_raw}")
    print(f"bytes(SIZE)={tot/2**20:.1f} MiB  bytes(stat over CONTENTS)={tot_sf/2**20:.1f} MiB  "
          f"PFs without SIZE: {diff}")
    print(f"@system pn    : {len(system)}   forced USE tokens: {len(out['forced'])}")
    print("profile chain :", *profile_chain(), sep="\n   ")

if __name__ == "__main__":
    main()
