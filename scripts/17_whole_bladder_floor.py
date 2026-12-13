"""Proven floor on the bladder V30 for a fixed beam set (how far the brief's 30% goal is out of reach on the whole organ).

1. For every bladder voxel that could be forced, minimise its dose over a relaxation of the plan constraints (coverage
   and caps only on voxels near it: 24 mm, then 36 mm when the first bound is close to 30 Gy). If the lower bound is above 30 Gy the voxel is hot in EVERY feasible plan.
   A voxel that some feasible plan keeps at or below 30 Gy cannot be forced and is skipped.
2. For the voxels that are not forced, minimise the total excess over 30 Gy. A voxel exceeds by at most 44.8 Gy, so at least
   excess / 44.8 further voxels are hot.  floor = forced + ceil(excess / 44.8).
Every LP value is replaced by a bound computed by hand from its multipliers (weak duality), so the solver is not trusted.
    usage: .venv/bin/python scripts/17_whole_bladder_floor.py WORKERS 84 112 130 172 190 238
    -> results/improve/robust/bladder_floor_K<K>.json / .npz
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, scipy.sparse as sp, highspy
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src import bao_search, config, easy_lp, hard_bao, problem
OUT = ROOT / "results/improve/robust"; T, WHOLE = 30.0, 11596
nw = int(sys.argv[1]); angles = sorted(int(a) for a in sys.argv[2:]); K = len(angles); spec = easy_lp.Spec()
_G = {}


def init(D, capd, B, tp, rhs, xyz):
    from scipy.spatial import cKDTree
    _G.update(D=D, B=B, tp=tp, rhs=rhs, xyz=xyz, tree=cKDTree(xyz[tp]), capall=cKDTree(xyz), far=capd)


def local(i, R):
    """Lower bound on the dose of bladder voxel i, using coverage and caps within R voxels of it."""
    D, p, tp = _G["D"], _G["B"][i], _G["tp"]; loc = np.array(_G["tree"].query_ball_point(_G["xyz"][p], R), np.int64)
    if not len(loc): return 0.0
    cap = np.union1d(np.sort(_G["capall"].query_ball_point(_G["xyz"][p], R))[::6], _G["far"]).astype(np.int64)
    A = sp.vstack([-D[tp[loc]], D[cap]], format="csr"); b = np.r_[-_G["rhs"][loc], np.full(len(cap), spec.d_cap)]
    c = np.asarray(D[p].todense()).ravel(); n = len(c)
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 1)
    h.addVars(n, np.zeros(n), np.full(n, spec.x_max)); h.changeColsCost(n, np.arange(n, dtype=np.int32), c)
    h.addRows(A.shape[0], np.full(A.shape[0], -highspy.kHighsInf), b, A.nnz, A.indptr[:-1].astype(np.int32), A.indices.astype(np.int32), A.data); h.run()
    l = np.clip(-np.array(h.getSolution().row_dual), 0, None)
    return float(-(l @ b) + spec.x_max * np.minimum(c + A.T @ l, 0).sum())


def voxel(i):
    v = local(i, 8)
    return i, (max(v, local(i, 12)) if 22 < v <= T * 1.0001 else v)


if __name__ == "__main__":
    T0 = time.time(); log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
    sets = problem.build("prostate", config.PROSTATE_5).sets("disjoint"); nB = len(sets["Bladder"]); inside = WHOLE - nB
    red = hard_bao.build_reduced(angles, sets, use_cache=False); red.beam_cache = {}; hard_bao.add_rows(red, bao_search.load_pool())
    nx = red.n_beamlets; B, T68, T56 = red.loc["B"], red.loc["T68"], red.loc["T56"]; DB = red.D[B]
    # candidates: voxels above 30 Gy in every saved feasible plan for these beams
    plans = [ROOT / f"results/improve/global/best_K{K}.npz"] + sorted(OUT.glob(f"bladder_goal_K{K}_*.npz"))
    cand = np.ones(nB, bool); doses = []
    for p in plans:
        z = np.load(p); assert sorted(z["angles"].tolist()) == angles; d = red.D @ z["x"]; doses.append(d); cand &= d[B] > T
        log(p.name, "hot voxels", int((d[B] > T).sum()))
    # relaxation rows: near-binding target rows and caps of those plans, plus a regular sample
    near = lambda pos, v, s: np.union1d(pos[::s], pos[np.min([np.abs(d[pos] - v) for d in doses], axis=0) < .4])
    r68, r56, rc = near(T68, spec.rx68, 6), near(T56, spec.rx56, 6), near(np.arange(len(red.rows)), spec.d_cap, 40)
    A = sp.vstack([-red.D[r68], -red.D[r56], red.D[rc]], format="csr"); b = np.r_[np.full(len(r68), -spec.rx68), np.full(len(r56), -spec.rx56), np.full(len(rc), spec.d_cap)]
    log("relaxation rows", A.shape[0], "candidates", int(cand.sum()))
    order = np.flatnonzero(cand); low = np.full(nB, np.nan)
    xyz = np.array(np.unravel_index(red.rows, (184, 184, 90), order="F")).T.astype(float); tp = np.r_[T68, T56]
    rhs = np.r_[np.full(len(T68), spec.rx68), np.full(len(T56), spec.rx56)]; far = np.flatnonzero(doses[0] > spec.d_cap - .4)[::4]
    with ProcessPoolExecutor(nw, initializer=init, initargs=(red.D, far, B, tp, rhs, xyz)) as ex:
        for k, (i, v) in enumerate(ex.map(voxel, order.tolist(), chunksize=8)):
            low[i] = v
            if (k + 1) % 200 == 0: log(k + 1, "voxels done, forced so far", int((low > T).sum()))
    forced = np.nan_to_num(low, nan=0) > T * (1 + 1e-6); nf = int(forced.sum()); log("forced", nf)
    # least excess on the voxels that are not forced (rows for those hot in the first plan; the rest are left out: a relaxation)
    rest = np.flatnonzero(~forced & (doses[0][B] > T - 4)); ne = len(rest)
    A2 = sp.bmat([[A, None], [DB[rest], -sp.identity(ne)]], format="csr"); b2 = np.r_[b, np.full(ne, T)]
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("solver", "ipm"); h.setOptionValue("run_crossover", "off")
    h.addVars(nx + ne, np.zeros(nx + ne), np.r_[np.full(nx, spec.x_max), np.full(ne, highspy.kHighsInf)])
    h.changeColsCost(nx + ne, np.arange(nx + ne, dtype=np.int32), np.r_[np.zeros(nx), np.ones(ne)])
    h.addRows(A2.shape[0], np.full(A2.shape[0], -highspy.kHighsInf), b2, A2.nnz, A2.indptr[:-1].astype(np.int32), A2.indices.astype(np.int32), A2.data); h.run()
    l = np.clip(-np.array(h.getSolution().row_dual), 0, None); l[-ne:] = np.minimum(l[-ne:], 1.0)
    exc = max(0.0, float(-(l @ b2) + spec.x_max * np.minimum(A2[:, :nx].T @ l, 0).sum())); extra = int(np.ceil(exc / (spec.d_cap - T) - 1e-6))
    floor = nf + extra; goal = int(.30 * WHOLE) - inside
    res = dict(angles=angles, inside_targets=inside, forced=nf, excess_bound=exc, extra=extra, floor_hot=floor, floor_V30_outside=floor / nB,
               floor_V30_whole=(floor + inside) / WHOLE, allowed_by_goal=goal, goal_impossible=bool(floor > goal), lps=int(len(order)))
    (OUT / f"bladder_floor_K{K}.json").write_text(json.dumps(res, indent=1)); np.savez_compressed(OUT / f"bladder_floor_K{K}.npz", low=low, forced=forced); log(res)
