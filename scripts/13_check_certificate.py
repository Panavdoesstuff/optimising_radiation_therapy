"""Independent check of a pruned-enumeration certificate on the 18-degree grid (imports nothing from src/).

1. Coverage: every K-subset of the 20 angles must be solved, or lie inside a set that was pruned (lower bound above the
   optimum) or proven infeasible. A set's LP value bounds all of its subsets, because removing beams cannot help.
2. Spot check: for the records with the smallest bounds and a random sample, solve the LP again from the raw data and
   recompute a lower bound by hand from the multipliers (weak duality); it must exceed the optimum.
    usage: scripts/13_check_certificate.py K [n_tightest] [n_random]
"""
import importlib.util, itertools, json, random, sys, time
from pathlib import Path
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
ROOT = Path(__file__).resolve().parents[1]
sp_ = importlib.util.spec_from_file_location("chk", ROOT / "scripts/10_independent_check.py")
chk = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(chk)
K = int(sys.argv[1]); nt = int(sys.argv[2]) if len(sys.argv) > 2 else 6; nr = int(sys.argv[3]) if len(sys.argv) > 3 else 6
D = ROOT / "results/improve/cert18b"
recs = [json.loads(l) for l in open(D / f"K{K}.jsonl")]
solved = {tuple(sorted(r["angles"])): r["objective"] for r in recs if r["outcome"] == "solved" and r["verified"]}
opt = min(solved.values()); aopt = min(solved, key=solved.get)
cover = {}
for r in recs:
    a = sorted(r["angles"])
    if r["outcome"] == "infeasible" or (r["outcome"] == "pruned" and r["lb"] > opt):
        for s in itertools.combinations(a, K): cover.setdefault(s, r["outcome"])
for s in solved: cover[s] = "solved"
allK = list(itertools.combinations(range(0, 360, 18), K))
missing = [s for s in allK if s not in cover]
count = {o: sum(cover[s] == o for s in allK if s in cover) for o in ("solved", "pruned", "infeasible")}
print(f"K={K}: {len(allK)} subsets, {count}, unresolved {len(missing)}; optimum {opt:.6f} at {aopt}", flush=True)

pr = sorted((r for r in recs if r["outcome"] == "pruned"), key=lambda r: r["lb"])
print(f"{len(pr)} pruned sets, smallest bound {pr[0]['lb']:.6f}", flush=True)
pick = pr[:nt] + random.Random(1).sample(pr[nt:], nr)
need = sorted({a for r in pick for a in r["angles"]})
mats = {}; S = None
for a in need:
    M = chk.load_beam(a)
    if S is None:
        S = chk.get_sets(M.shape[0]); rows = np.unique(np.concatenate(list(S.values())))
        pos = {k: np.searchsorted(rows, v) for k, v in S.items()}
    mats[a] = M.tocsr()[rows].tocsc()
lo_i = np.r_[pos["PTV_68"], pos["PTV_56"]]
lo_r = np.r_[np.full(len(pos["PTV_68"]), chk.RX68), np.full(len(pos["PTV_56"]), chk.RX56)]
rng = np.random.default_rng(0); worst = np.inf; bad = 0
for r in pick:
    t = time.time(); A = sp.hstack([mats[a] for a in sorted(r["angles"])], format="csr")
    c = sum(chk.W[k] * np.asarray(A[pos[k]].mean(axis=0)).ravel() for k in chk.W)
    lo = np.zeros(len(lo_i), bool); lo[rng.choice(len(lo_i), 2500, replace=False)] = True
    hi = np.zeros(A.shape[0], bool); hi[rng.choice(len(hi), 3000, replace=False)] = True
    bound = -np.inf
    for rnd in range(20):
        L, H = np.where(lo)[0], np.where(hi)[0]
        G = sp.vstack([-A[lo_i[L]], A[H]], format="csr"); h = np.r_[-lo_r[L], np.full(len(H), chk.CAP)]
        q = linprog(c, A_ub=G, b_ub=h, bounds=(0, chk.XMAX), method="highs-ipm")
        assert q.status == 0, q.message
        lam = np.clip(-q.ineqlin.marginals, 0, None)
        bound = -(lam @ h) + chk.XMAX * np.minimum(c + G.T @ lam, 0).sum()
        if bound > opt: break
        d = A @ q.x; v1 = lo_r - d[lo_i] > 1e-6; v2 = d - chk.CAP > 1e-6
        if not v1.any() and not v2.any(): break
        lo |= v1; hi |= v2
    ok = bound > opt; bad += not ok; worst = min(worst, bound)
    print(f"  {'OK ' if ok else 'BAD'} {r['angles']} recorded bound {r['lb']:.4f}, mine {bound:.4f} > {opt:.4f} ({rnd + 1} rounds, {time.time() - t:.0f}s)", flush=True)
good = not missing and not bad
json.dump(dict(K=K, best=opt, angles=list(aopt), counts=dict(**count, unresolved=len(missing)), pruned_sets=len(pr),
               smallest_bound=pr[0]["lb"], rechecked=len(pick), recheck_failures=bad, certified=good),
          open(D / f"K{K}_summary.json", "w"), indent=1)
print("CERTIFIED" if good else "NOT CERTIFIED")
