"""Lower bound for the free-angle problem (all 180 beams, 25,404 beamlets) by column + row generation.
usage: 09c_global_bound.py [--minutes 120] [--stride 3] [--out results/improve/dvc3] [--verify-only]
Every master LP is a row-relaxation over a subset of columns; the reported bound is the Lagrangian bound computed
from the master duals over ALL columns (valid for any duals >= 0), then recomputed independently from the raw data
(src/globalbound.certificate). Resumable: state in <out>/global_state.npz; duals in <out>/global_duals.npz."""
import argparse, json, sys, time, warnings, resource
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import scipy.sparse as sp
import highspy
from src import config, easy_lp, globalbound as gb

warnings.simplefilter("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=120)
ap.add_argument("--stride", type=int, default=3)
ap.add_argument("--out", default=str(config.RESULTS_DIR / "improve" / "dvc3"))
ap.add_argument("--add-cols", type=int, default=600)
ap.add_argument("--add-rows", type=int, default=3000)
ap.add_argument("--gap", type=float, default=2e-3)
ap.add_argument("--verify-only", action="store_true")
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
spec = easy_lp.Spec()
t0 = time.time()
logf = open(OUT / "global_bound.log", "a")
def log(*s):
    m = f"[{time.time()-t0:6.0f}s rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f}G] " + " ".join(map(str, s))
    print(m, flush=True); logf.write(m + "\n"); logf.flush()

if a.verify_only:
    lb = gb.certificate(OUT / "global_duals.npz", spec, log=log)
    sys.exit(0)

sets, cap = gb.load_sets()
T68, T56, R, B, N = (sets[k] for k in ("PTV_68", "PTV_56", "Rectum", "Bladder", "BODY"))
rx = {int(v): spec.rx68 for v in T68}; rx.update({int(v): spec.rx56 for v in T56})
tgt = np.concatenate([T68, T56]); tgt_rx = np.concatenate([np.full(len(T68), spec.rx68), np.full(len(T56), spec.rx56)])
rx_full = dict(zip(tgt.tolist(), tgt_rx.tolist()))
angles = gb.ALL_ANGLES
cost_f = OUT / "global_costs.npz"
if cost_f.exists():
    z = np.load(cost_f); c, colmax, off = z["c"], z["colmax"], z["off"]
else:
    c, colmax, off = gb.stream_costs(spec, sets, cap, angles); np.savez(cost_f, c=c, colmax=colmax, off=off)
u = gb.upper_u(colmax, spec); nC = len(c)
log("costs ready", nC, "beamlets; u range", float(u.min()), float(u.max()), "c range", float(c.min()), float(c.max()))

st_f = OUT / "global_state.npz"
if st_f.exists():
    z = np.load(st_f); vox0 = z["vox"]; cols0 = z["cols"]; log("resume: rows", len(vox0), "cols", len(cols0))
else:
    vox0 = np.concatenate([T68[::a.stride], T56[::a.stride], R[::4], B[::8]])
    best5 = [90, 126, 172, 190, 240, 0, 72, 144, 216, 288]
    cols0 = np.concatenate([np.arange(off[angles.index(g)], off[angles.index(g) + 1]) for g in best5])
vox0 = np.unique(vox0)

class Master:
    def __init__(s):
        s.h = highspy.Highs(); s.h.setOptionValue("output_flag", False); s.h.setOptionValue("threads", 1)
        s.cols = np.zeros(0, np.int64); s.chunks = []; s.nrow = 0
        s.rvox, s.rsign, s.rrhs = [], [], []
    def _chunk_rows(s, vox):
        is_t = np.isin(vox, tgt)
        return is_t
    def add_cols(s, new):
        new = np.asarray(new, np.int64)
        if len(s.chunks):
            parts = []
            for vox, blk, lo in s.chunks:
                cb = blk[:, new].tocsr()
                parts += [cb, -cb[lo]] if lo.size else [cb]
            A = sp.vstack(parts, format="csc")
        else:
            A = sp.csc_matrix((0, len(new)))
        s.h.addCols(len(new), c[new], np.zeros(len(new)), u[new], A.nnz, A.indptr[:-1].astype(np.int32),
                    A.indices.astype(np.int32), A.data)
        s.cols = np.concatenate([s.cols, new])
    def add_rows(s, vox, blk):
        is_t = np.isin(vox, tgt); lo = np.flatnonzero(is_t)
        sub = blk[:, s.cols].tocsr() if len(s.cols) else sp.csr_matrix((len(vox), 0))
        parts = [sub] + ([-sub[lo]] if len(lo) else [])
        A = sp.vstack(parts, format="csr")
        rhs = np.concatenate([np.full(len(vox), spec.d_cap), -np.array([rx_full[int(v)] for v in vox[lo]])])
        s.h.addRows(A.shape[0], np.full(A.shape[0], -highspy.kHighsInf), rhs, A.nnz, A.indptr[:-1].astype(np.int32),
                    A.indices.astype(np.int32), A.data)
        s.rvox += [vox, vox[lo]]; s.rsign += [np.ones(len(vox)), -np.ones(len(lo))]; s.rrhs.append(rhs)
        s.chunks.append((vox, blk, lo)); s.nrow += A.shape[0]
    def solve(s):
        s.h.run()
        stt = s.h.getModelStatus()
        assert stt == highspy.HighsModelStatus.kOptimal, str(stt)
        sol = s.h.getSolution()
        x = np.zeros(nC); x[s.cols] = np.array(sol.col_value)
        lam = np.maximum(0.0, -np.array(sol.row_dual))
        return x, lam, float(s.h.getInfo().objective_function_value)
    def grad(s, lam):
        g = np.zeros(nC); r0 = 0
        for vox, blk, lo in s.chunks:
            n = len(vox); coef = lam[r0:r0 + n].copy(); r0 += n
            if lo.size:
                coef[lo] -= lam[r0:r0 + lo.size]; r0 += lo.size
            g += blk.T @ coef
        return g
    def rhs_all(s):
        return np.concatenate([np.concatenate(s.rrhs[i:i + 1]) for i in range(len(s.rrhs))])
    def dump(s, lam, path):
        # row order in the LP: per chunk [hi rows (all), lo rows]
        vox = np.concatenate([np.concatenate([v for v in (ch[0], ch[0][ch[2]])]) for ch in s.chunks])
        sign = np.concatenate([np.concatenate([np.ones(len(ch[0])), -np.ones(len(ch[2]))]) for ch in s.chunks])
        rhs = s.rhs_all()
        np.savez(path, vox=vox, sign=sign, lam=lam, rhs=rhs)

M = Master()
log("streaming initial rows", len(vox0))
blk = gb.stream_rows(vox0, angles); log("rows streamed, nnz", blk.nnz)
M.add_rows(vox0, blk)
M.add_cols(cols0)
V = set(vox0.tolist())
hist = []; best = dict(lb=-np.inf)
outer = 0
t_end = t0 + a.minutes * 60
done = False
while not done:
    outer += 1
    # ---- column generation to convergence on the current rows
    inner = 0
    while True:
        inner += 1
        ts = time.time()
        x, lam, obj = M.solve()
        g = M.grad(lam)
        lam_b = float((lam * M.rhs_all()).sum())
        lb, rc = gb.lagrangian(c, u, g, lam_b)
        inm = np.zeros(nC, bool); inm[M.cols] = True
        pot = np.where(inm, 0.0, np.minimum(0.0, rc * u))
        n_neg = int((pot < -1e-6).sum())
        log(f"outer {outer} inner {inner}: master obj {obj:.6f}  Lagrangian LB {lb:.6f}  gap {obj-lb:.2e}  rows {M.nrow} "
            f"cols {len(M.cols)}  neg-rc cols {n_neg}  solve {time.time()-ts:.0f}s")
        if lb > best["lb"]:
            best = dict(lb=lb, obj=obj, rows=M.nrow, cols=len(M.cols), outer=outer, inner=inner)
            M.dump(lam, OUT / "global_duals.npz")
        hist.append(dict(outer=outer, inner=inner, master_obj=obj, lagrangian_lb=lb, rows=M.nrow, cols=int(len(M.cols)),
                         neg_rc=n_neg, t=time.time() - t0))
        np.savez(st_f, vox=np.array(sorted(V)), cols=M.cols)
        json.dump(dict(history=hist, best=best), open(OUT / "global_progress.json", "w"), indent=1)
        if obj - lb < a.gap or n_neg == 0 or time.time() > t_end:
            break
        top = np.argsort(pot)[:a.add_cols]; top = top[pot[top] < -1e-6]
        M.add_cols(top)
    if time.time() > t_end:
        log("time budget reached"); break
    # ---- row generation on the full grid
    d = gb.stream_dose(x, off, angles)
    hi = np.maximum(d[cap] - spec.d_cap, 0) / spec.d_cap
    lo = np.zeros(len(cap))
    mt = np.searchsorted(cap, tgt); lo[mt] = np.maximum(tgt_rx - d[tgt], 0) / tgt_rx
    viol = np.maximum(hi, lo)
    cand = np.flatnonzero(viol > 1e-6)
    inV = np.fromiter((v in V for v in cap[cand]), bool, len(cand)) if len(cand) else np.zeros(0, bool)
    newc = cand[~inV]
    log(f"full-grid check: {len(cand)} violated voxels (max rel {viol.max():.2e}), {len(newc)} not yet in rows")
    if len(newc) == 0:
        log("no violated rows outside the model: master is the exact all-angle LP (up to tolerance)"); done = True; break
    pick = newc[np.argsort(-viol[newc])[:a.add_rows]]
    nv = np.unique(cap[pick]); blk = gb.stream_rows(nv, angles)
    M.add_rows(nv, blk); V |= set(nv.tolist()); log("added rows", len(nv), "-> total", M.nrow)

log("best Lagrangian bound in-process:", best)
lbc = gb.certificate(OUT / "global_duals.npz", spec, log=log)
res = dict(bound_independent=lbc, best_inprocess=best, converged_exact=bool(done), minutes=(time.time() - t0) / 60,
           rows=best.get("rows"), cols=best.get("cols"), n_columns_total=int(nC), stride=a.stride,
           note="valid lower bound on the objective of every plan, with any number of beams from the 180 angles, "
                "satisfying coverage, 74.8 Gy caps and x<=x_max; computed on a row subset (a relaxation)")
json.dump(res, open(OUT / "global_bound.json", "w"), indent=1)
log("DONE", res)
