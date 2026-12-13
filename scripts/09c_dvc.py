"""Rectal V50 limit on a given beam set: min-V50 search, ranking-guided free sets, price per alpha, verified plans.
usage: 09c_dvc.py --angles 90,126,172,190,240 --alphas 13.5,13,12.75,12.5,12,11 --minutes 150 [--tag B] [--out DIR]
       09c_dvc.py --angles ... --floor        (proven floors for this beam set, see src/dvc3.Lean; IPM, ~3 min per LP)
Plans: <out>/plan_<tag>_a<alpha*1000>.npz with keys x, angles, alpha. Table: <out>/table_<tag>.json (+ phase A / floor json).
Every plan is verified on the full grid by src/verify.py; V50 and bladder V30 are recomputed from d = D x.
Heuristic results are upper bounds (best found); the lower bounds are labelled separately."""
import argparse, json, sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src import config, problem, easy_lp, dvc3, verify
warnings.simplefilter("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--angles", default="90,126,172,190,240")
ap.add_argument("--alphas", default="13.5,13,12.75,12.5,12.25,12,11,10")
ap.add_argument("--minutes", type=float, default=150)
ap.add_argument("--tag", default="B")
ap.add_argument("--out", default=str(config.RESULTS_DIR / "improve" / "dvc3"))
ap.add_argument("--floor", action="store_true")
ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--no-phaseA", action="store_true")
ap.add_argument("--starts", default="prev,U")
a = ap.parse_args()
angles = [int(x) for x in a.angles.split(",")]
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
tag = a.tag
t0 = time.time()
logf = open(OUT / f"dvc_{tag}{'_floor' if a.floor else ''}.log", "a")
def log(*s):
    m = f"[{time.time()-t0:6.0f}s] " + " ".join(map(str, s)); print(m, flush=True); logf.write(m + "\n"); logf.flush()
budget = a.minutes * 60
P = problem.build("prostate", angles)
sets = P.sets("disjoint"); spec = easy_lp.Spec(); R = sets["Rectum"]; B = sets["Bladder"]; nR = len(R)
HOT = 50.0 * (1 + 1e-6)
cnt = lambda d: int((d[R] > HOT).sum())
v30 = lambda d: float((d[B] > 30.0).mean())

if a.floor:
    L = dvc3.Lean(P, spec, sets); nx = L.nx
    for k, v in (("solver", "ipm"), ("run_crossover", "off")): L.h.setOptionValue(k, v)
    r = L.solve(np.zeros(nx), np.ones(nR))
    lb = L.certified(np.zeros(nx), np.ones(nR))
    emax = spec.d_cap - 50.0
    out = dict(angles=angles, min_sum_excess_lp=r["obj"], min_sum_excess_certified=lb, e_max=emax,
               count_floor_real=lb / emax, count_floor=int(np.ceil(lb / emax - 1e-6)),
               V50_floor=int(np.ceil(lb / emax - 1e-6)) / nR, n_rectum=nR,
               valid_for="every plan on exactly this beam set (coverage, caps on targets/rectum/bladder; body cap omitted = relaxation)",
               argument="each voxel above 50 Gy has e_i = d_i-50 <= 74.8-50, so #hot >= sum_i e_i / 24.8 >= LP minimum / 24.8")
    json.dump(out, open(OUT / f"floor_{tag}.json", "w"), indent=1); log("FLOOR", out)
    sys.exit(0)

rows_f = OUT / f"rows_{tag}.npy"
rows0 = np.load(rows_f) if rows_f.exists() else np.zeros(0, np.int64)
M = dvc3.Dvc(P, spec, sets, rows0)
cx = M.cx
M.h.setOptionValue("time_limit", 900.0)   # each LP; a timeout counts as a failed solve
unc = M.solve(free=np.ones(nR, bool), mu=1.0)
easy = unc["cost"]
np.save(rows_f, np.array(sorted(M.in_rows)))
log(f"unconstrained cost {easy:.4f} V50 {cnt(unc['d'])} ({cnt(unc['d'])/nR:.4%}) bladder V30 {v30(unc['d']):.3f}")
table_f = OUT / f"table_{tag}.json"
table = json.load(open(table_f)) if table_f.exists() else []

def record(alpha, x, method, tt, save=True):
    v = verify.verify(P, sets, spec, x, dvcs=[("Rectum", 50.0, alpha)])
    d = P.dose(x); n = cnt(d); allowed = int(np.floor(alpha * nR + 1e-9))
    ok = bool(v["all_ok"]) and n <= allowed
    rec = dict(alpha=alpha, objective=v["objective_recomputed"], price_pct=100 * (v["objective_recomputed"] / easy - 1),
               n_over=n, V50=n / nR, allowed=allowed, bladder_V30=v30(d), verified_ok=ok, method=method, time_s=tt,
               failed_checks=[k for k, c in v["checks"].items() if not c["ok"]])
    if ok and save:
        fn = f"plan_{tag}_a{int(round(alpha*10000)):04d}.npz"
        np.savez(OUT / fn, x=x, angles=np.array(angles), alpha=alpha); rec["file"] = fn
    return rec

def best_for(alpha):
    c = [r for r in table if abs(r["alpha"] - alpha) < 1e-9 and r["verified_ok"]]
    return min(c, key=lambda r: r["objective"]) if c else None

def save_table(): json.dump(table, open(table_f, "w"), indent=1)

# ---------------- Phase A: smallest reachable V50 (objective nearly dropped), concave-capped penalty by DCA
phaseA_f = OUT / f"phaseA_{tag}.json"
U = None
if not a.no_phaseA:
    F = unc["d"][R] > HOT
    best = dict(n=cnt(unc["d"]), F=F.copy(), x=unc["x"]); hist = []
    for delta in [8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.1]:
        for rep in range(2):
            if time.time() - t0 > budget * 0.3: break
            w = np.where(F, 0.0, 100.0 / delta)
            r = M.solve(free=F, w=w, mu=1.0)
            if not r["success"]: log("phaseA LP failed", r.get("message")); break
            e = r["e"]; n = cnt(r["d"])
            Fn = e >= delta
            log(f"phaseA delta {delta} rep {rep}: hot {n} ({n/nR:.4%}) |F| {int(F.sum())}->{int(Fn.sum())} sum e {e.sum():.1f} plan cost {r['cost']:.3f}")
            hist.append(dict(delta=delta, rep=rep, hot=n, F=int(Fn.sum()), sum_e=float(e.sum()), cost=r["cost"]))
            if n < best["n"]: best = dict(n=n, F=r["d"][R] > HOT, x=r["x"])
            if (Fn == F).all(): break
            F = Fn
    U = best["F"]; n_min = int(U.sum())
    # plan at the smallest V50 found: free U, hard elsewhere, objective restored
    r = M.solve(hard=~U, mu=1.0)
    rec = dict(n_min=n_min, V50_min=n_min / nR, history=hist)
    if r["success"]:
        al = (n_min + 0.5) / nR if False else n_min / nR
        rr = record(n_min / nR + 1e-9, r["x"], "phase A min-V50 set, objective restored", time.time() - t0)
        rec.update(plan_objective=rr["objective"], plan_verified=rr["verified_ok"], plan_V50=rr["V50"], plan_bladder_V30=rr["bladder_V30"])
        table.append(rr); save_table()
        log(f"phase A: smallest V50 {n_min} voxels ({n_min/nR:.4%}); plan objective {rr['objective']:.4f} verified {rr['verified_ok']}")
    json.dump(rec, open(phaseA_f, "w"), indent=1)

# ---------------- attempts at a given alpha from a given free set
def attempt(alpha, F0, lam, maxit=8):
    K = int(np.floor(alpha * nR + 1e-9))
    F = F0.copy()
    if F.sum() > K: raise ValueError("F0 too large")
    hot = None
    for it in range(maxit):
        if time.time() - t0 > budget: return None
        w = np.where(F, 0.0, lam)
        r = M.solve(free=F, w=w, mu=1.0)
        if not r["success"]: log("elastic failed", r.get("message")); return None
        e = np.where(F, 0.0, r["e"]); viol = np.flatnonzero(e > 1e-6); dd = r["d"][R]
        log(f" a={alpha:.4f} K={K} it{it}: cost {r['cost']:.4f} viol {len(viol)} hot {cnt(r['d'])}")
        if len(viol) == 0: hot = r; break
        inF = np.flatnonzero(F)
        spare = K - int(F.sum())
        add = viol[np.argsort(-e[viol])]
        nfree = min(spare, len(add)); F = F.copy(); F[add[:nfree]] = True
        rest = add[nfree:]
        if len(rest):
            out = inF[np.argsort(dd[inF])[:len(rest)]]; F[out] = False; F[rest] = True
    if hot is None: return None
    d = hot["d"][R]; F = d > HOT
    extra = K - int(F.sum())
    if extra > 0:
        cand = np.flatnonzero(~F); F[cand[np.argsort(-d[cand])[:extra]]] = True
    best = None
    for sw in range(5):
        if time.time() - t0 > budget and best is not None: break
        pr = M.solve(hard=~F, mu=1.0)
        if not pr["success"]: break
        log(f"   polish {sw}: cost {pr['cost']:.4f} hot {cnt(pr['d'])} |F| {int(F.sum())}")
        if best is None or pr["cost"] < best["cost"] - 1e-9: best = pr
        else: break
        rc = pr["rc_e"]; hard_idx = np.flatnonzero(~F)
        m = max(1, int(0.04 * K))
        if sw >= 2: m = max(1, m // 3)
        gain = hard_idx[np.argsort(rc[hard_idx])[:m]]            # most negative reduced cost = most valuable to release
        inF = np.flatnonzero(F); dd = pr["d"][R]
        drop = inF[np.argsort(dd[inF])[:m]]                      # coolest free voxels: cheapest to cap
        Fn = F.copy(); Fn[drop] = False; Fn[gain] = True
        if (Fn == F).all(): break
        F = Fn
    return best


def dca_free_set(alpha, sched=(12, 6, 3, 1.5, 0.75, 0.4, 0.2)):
    """Linearised capped-count DCA with the plan objective kept. Concave count g(e) = sum_i min(e_i/delta, 1) <= K is
    replaced by its tangent at the current e (a convex restriction): sum_{i not in F} e_i <= delta (K - |F|), F = {e_i >= delta}.
    The first LP (delta = 24.8, F empty) is the big-M relaxation. Returns the free set after the last LP."""
    K = int(np.floor(alpha * nR + 1e-9)); e = unc["e"] if "e" in unc else None
    e = np.maximum(unc["d"][R] - 50.0, 0.0); F = np.zeros(nR, bool)
    for delta in sched:
        if time.time() - t0 > budget: break
        Fn = e >= delta
        if Fn.sum() > K: Fn = np.zeros(nR, bool); Fn[np.argsort(-e)[:K]] = True
        if Fn.sum() >= K:
            F = Fn; break
        M.set_budget((~Fn).astype(float), delta * (K - int(Fn.sum())))
        r = M.solve(free=Fn, mu=1.0)
        M.set_budget(None, None)
        if not r["success"]:
            log(f"  dca delta {delta}: LP failed ({r.get('message')}); keep F"); F = Fn; break
        e = np.where(Fn, r["d"][R] - 50.0, r["e"]); e = np.maximum(e, 0.0); F = Fn
        log(f"  dca a={alpha:.4f} delta {delta}: |F| {int(Fn.sum())} cost {r['cost']:.4f} hot {cnt(r['d'])} sum e(non-F) {r['e'][~Fn].sum():.1f}")
    if F.sum() < K:                      # fill with the hottest of the last solution
        cand = np.flatnonzero(~F); F = F.copy(); F[cand[np.argsort(-e[cand])[:K - int(F.sum())]]] = True
    return F

lam = a.lam
alphas = [float(x) / 100 for x in a.alphas.split(",")]
prev_F = unc["d"][R] > HOT; prev_d = unc["d"][R]
for alpha in alphas:
    if time.time() - t0 > budget: log("time budget reached"); break
    K = int(np.floor(alpha * nR + 1e-9)); tA = time.time()
    starts = []
    # (1) the K hottest voxels of the best plan found so far (continuation from above)
    prevbest = [r for r in table if r["verified_ok"] and r["alpha"] > alpha - 1e-12 and "file" in r]
    if prevbest:
        pb = min(prevbest, key=lambda r: (r["alpha"], r["objective"]))
        xs = np.load(OUT / pb["file"])["x"]; ds = P.dose(xs)[R]
    else:
        ds = unc["d"][R]
    F1 = np.zeros(nR, bool); F1[np.argsort(-ds)[:K]] = True; starts.append(("hottest-K of previous plan", F1))
    # (2) from the low-alpha side: smallest-V50 set U, filled up with the hottest voxels of the unconstrained plan
    if U is not None and int(U.sum()) <= K:
        F2 = U.copy(); cand = np.flatnonzero(~F2); F2[cand[np.argsort(-unc["d"][R][cand])[:K - int(U.sum())]]] = True
        if not (F2 == F1).all(): starts.append(("min-V50 set U + hottest of unconstrained", F2))
    if "dca" in a.starts.split(","):
        starts = [st for st in starts if st[0].startswith("hottest")] if "prev" in a.starts.split(",") else []
        starts.append(("budget-DCA ranking (tangent of capped count)", dca_free_set(alpha)))
    if "U" not in a.starts.split(","): starts = [st for st in starts if not st[0].startswith("min-V50")]
    results = []
    for name, F0 in starts:
        if time.time() - t0 > budget: break
        r = attempt(alpha, F0, lam)
        if r is None: log(f"alpha {alpha:.4f} start '{name}': no plan"); continue
        rec = record(alpha, r["x"], f"{name}; elastic swap + polish", time.time() - tA, save=False); rec["_x"] = r["x"]
        log(f"alpha {alpha:.4f} start '{name}': obj {rec['objective']:.4f} price {rec['price_pct']:+.2f}% V50 {rec['n_over']} verified {rec['verified_ok']}")
        results.append(rec)
    if not results:
        table.append(dict(alpha=alpha, verified_ok=False, result="no plan found (heuristic failure, not a proof of infeasibility)", time_s=time.time() - tA))
        save_table(); log(f"alpha {alpha:.4f}: FAIL"); continue
    good = [r for r in results if r["verified_ok"]]
    for r in results:
        if r["verified_ok"] and r is not min(good, key=lambda q: q["objective"]):
            r["method"] += " (not the best start at this alpha; plan not saved)"
    if good:
        bestr = min(good, key=lambda r: r["objective"])
        fn = f"plan_{tag}_a{int(round(alpha*10000)):04d}.npz"
        np.savez(OUT / fn, x=bestr["_x"], angles=np.array(angles), alpha=alpha); bestr["file"] = fn
    for r in results: r.pop("_x", None)
    table.extend(results); save_table()
log("finished")
