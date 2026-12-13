"""Can the brief's bladder goal (V30 <= 30%) be met on the WHOLE bladder, and at what price?

1,888 of the 11,596 bladder voxels lie inside the targets and always get at least 56 Gy, so the goal allows only
floor(0.30 * 11596) - 1888 = 1590 hot voxels (above 30 Gy) among the 9,708 outside. For a fixed beam set:
  floor  the least total excess over 30 Gy is an LP; one voxel exceeds by at most 74.8 - 30 = 44.8 Gy, so
         hot voxels >= excess / 44.8. The LP value is replaced by a bound computed by hand from the multipliers.
  plan   elastic swap: exempt the n hottest voxels, charge lam per Gy of excess on the others, solve, choose the exempt
         set again from the new doses, repeat. When few voxels are left over, cap all non-exempt voxels at 30 Gy and
         solve the exact LP. Any plan found is feasible, so its objective is an upper bound on the true optimum.
    usage: .venv/bin/python scripts/16_whole_bladder_goal.py [--limits 0.36,0.33,0.30] 84 112 130 172 190 238
    -> results/improve/robust/bladder_goal_K<K>.json and one plan file per limit that was reached
"""
import json, sys, time
from pathlib import Path
import numpy as np, scipy.sparse as sp, highspy
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src import bao_search, config, easy_lp, hard_bao, problem
OUT = ROOT / "results/improve/robust"; OUT.mkdir(exist_ok=True, parents=True)
T, TOL = 30.0, 1e-6
args = sys.argv[1:]; limits = [0.36, 0.33, 0.30]
if args[0] == "--limits": limits = [float(v) for v in args[1].split(",")]; args = args[2:]
angles = sorted(int(a) for a in args); K = len(angles)
sets = problem.build("prostate", config.PROSTATE_5).sets("disjoint"); spec = easy_lp.Spec()
WHOLE = 11596; nB = len(sets["Bladder"]); FORCED = WHOLE - nB
red = hard_bao.build_reduced(angles, sets, use_cache=False); red.beam_cache = {}
hard_bao.add_rows(red, bao_search.load_pool())
B = red.loc["B"]; nx = red.n_beamlets; c = hard_bao._cost(red, spec); T68, T56 = red.loc["T68"], red.loc["T56"]
T0 = time.time(); log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
ACT = dict(lo68=set(T68[::10]), lo56=set(T56[::10]), cap=set(range(0, len(red.rows), 10)))      # generated rows, kept between solves


def solve(cx, lam, free, hard=False, exact=False, bound=False):
    """min cx.x + lam * (excess over 30 Gy on non-exempt bladder voxels); hard=True forbids that excess instead.
    exact=False: interior point without crossover (search steps). exact=True: simplex-quality vertex, checked on the full grid."""
    pen = np.flatnonzero(~free); act = set(pen[::4].tolist())
    for it in range(40):
        bl = np.array(sorted(act), np.int64); ne = 0 if hard else len(bl); idx = {k: np.array(sorted(v), np.int64) for k, v in ACT.items()}
        A = sp.vstack([-red.D[idx["lo68"]], -red.D[idx["lo56"]], red.D[idx["cap"]], red.D[B[bl]]], format="csr")
        b = np.r_[np.full(len(idx["lo68"]), -spec.rx68), np.full(len(idx["lo56"]), -spec.rx56), np.full(len(idx["cap"]), spec.d_cap), np.full(len(bl), T)]
        if ne:
            m0 = A.shape[0] - ne
            A = sp.hstack([A, sp.csr_matrix((-np.ones(ne), (m0 + np.arange(ne), np.arange(ne))), shape=(A.shape[0], ne))], format="csr")
        h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 4)
        h.setOptionValue("solver", "ipm"); h.setOptionValue("run_crossover", "on" if exact else "off")
        n = nx + ne; h.addVars(n, np.zeros(n), np.r_[np.full(nx, spec.x_max), np.full(ne, highspy.kHighsInf)])
        h.changeColsCost(n, np.arange(n, dtype=np.int32), np.r_[cx, np.full(ne, float(lam))])
        h.addRows(A.shape[0], np.full(A.shape[0], -highspy.kHighsInf), b, A.nnz, A.indptr[:-1].astype(np.int32), A.indices.astype(np.int32), A.data)
        h.run(); st = h.getModelStatus()
        if st != highspy.HighsModelStatus.kOptimal: return None, h.modelStatusToString(st)
        x = np.clip(np.array(h.getSolution().col_value)[:nx], 0, spec.x_max); d = red.D @ x; new = 0; tol = TOL if exact else 1e-4
        for key, pos, bad, near in (("lo68", T68, d[T68] < spec.rx68 * (1 - tol), d[T68] < spec.rx68 + .3),
                                    ("lo56", T56, d[T56] < spec.rx56 * (1 - tol), d[T56] < spec.rx56 + .3),
                                    ("cap", np.arange(len(d)), d > spec.d_cap * (1 + tol), d > spec.d_cap - .3)):
            if bad.any(): k0 = len(ACT[key]); ACT[key] |= set(pos[near].tolist()); new += len(ACT[key]) - k0
        missing = np.setdiff1d(pen[d[B[pen]] > T * (1 + tol)], bl)
        if len(missing): act |= set(pen[d[B[pen]] > T - .5].tolist()) | set(missing.tolist()); new += len(missing)
        if new: continue
        out = dict(x=x, dB=d[B], cost=float(cx @ x), fun=h.getInfo().objective_function_value)
        if exact:
            full = hard_bao.full_dose(red, x); N = sets["BODY"]; over = N[full[N] > spec.d_cap * (1 + TOL)]
            if len(over):
                k0 = len(red.rows); hard_bao.add_rows(red, N[full[N] > spec.d_cap - .5])
                ACT["cap"] |= set(range(k0, len(red.rows))) | set(np.flatnonzero(np.isin(red.rows, over)).tolist()); continue
        if bound:                                             # weak duality by hand; excess variables have cost lam
            l = np.clip(-np.array(h.getSolution().row_dual), 0, None); l[A.shape[0] - ne:] = np.minimum(l[A.shape[0] - ne:], lam)
            out["bound"] = float(-(l @ b) + spec.x_max * np.minimum(cx + A[:, :nx].T @ l, 0).sum())
        return out, "ok"
    return None, "row generation did not converge"


hottest = lambda dB, n: np.isin(np.arange(nB), np.argsort(-dB, kind="stable")[:n])
hot = lambda dB: int((dB > T * (1 + TOL)).sum())
none, all_ = np.zeros(nB, bool), np.ones(nB, bool)
base, s = solve(c, 0, all_, exact=True); log(angles, "no limit:", base["fun"], "hot", hot(base["dB"]), s)
q, s = solve(np.zeros(nx), 1.0, none, bound=True); floor = int(np.ceil(q["bound"] / (spec.d_cap - T) - 1e-6))
res = dict(angles=angles, forced=FORCED, whole=WHOLE, free_objective=base["fun"], free_hot=hot(base["dB"]), free_V30_whole=(hot(base["dB"]) + FORCED) / WHOLE,
           least_excess_bound=q["bound"], floor_hot=floor, floor_V30_whole=(floor + FORCED) / WHOLE, limits={})
log("least excess", q["fun"], "proven floor", floor, "hot voxels, V30 whole >=", res["floor_V30_whole"])
save = lambda: (OUT / f"bladder_goal_K{K}.json").write_text(json.dumps(res, indent=1))
start = base["dB"]
for lim in limits:
    n = int(lim * WHOLE + 1e-9) - FORCED; best = None; hist = []
    for lam in (5e-2, 5e-1):
        dB = start; last = None
        for k in range(25):
            p, s = solve(c, lam, hottest(dB, n))
            if p is None: log("search step failed:", s); break
            dB = p["dB"]; left = float(np.maximum(np.sort(dB)[::-1][n:] - T, 0).sum()); nh = int((dB > T * 1.0001).sum()); hist.append([lam, k, nh, left, p["cost"]])
            log(f"limit {lim} ({n} allowed) lam {lam:g} step {k}: hot {nh}, excess left {left:.2f} Gy, cost {p['cost']:.3f}")
            if left < 0.5 or (last is not None and last - left < 0.002 * last): break
            last = left
        if p is None: continue
        f, s = solve(c, 0, hottest(dB, n), hard=True, exact=True); log("   exact LP:", f["fun"] if f else s)
        while f:
            if best is None or f["fun"] < best["fun"] - 1e-7: best = f
            g, s = solve(c, 0, hottest(f["dB"], n), hard=True, exact=True)
            if g is None or g["fun"] > f["fun"] - 1e-4: break
            f = g; log("   re-ranked:", f["fun"])
        if best: break
    r = dict(allowed=n, reached=best is not None, history=hist)
    if best:
        r.update(objective=best["fun"], price_pct=100 * (best["fun"] / base["fun"] - 1), hot=hot(best["dB"]), V30_whole=(hot(best["dB"]) + FORCED) / WHOLE, V30_outside=hot(best["dB"]) / nB)
        r["file"] = f"bladder_goal_K{K}_{round(lim * 1000)}.npz"; np.savez_compressed(OUT / r["file"], x=best["x"], angles=angles); start = best["dB"]
    res["limits"][str(lim)] = r; save(); log("RESULT", lim, {k: v for k, v in r.items() if k != "history"})
    if not best: break
