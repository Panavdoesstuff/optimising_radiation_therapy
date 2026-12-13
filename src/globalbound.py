"""Lower bound for the free-angle problem: LP over ALL 180 beams (25,404 beamlets) on a subset of
constraint rows, by column generation + row generation, plus a rigorous Lagrangian certificate.

Problem:  min c'x  s.t.  D_v x >= rx (v in targets), D_v x <= d_cap (v in T68,T56,R,B,BODY),  0 <= x <= x_max.
Any subset of rows is a relaxation, so its LP value is a valid lower bound for every plan (any number
of beams, any of the 180 angles) that satisfies the full constraints.

Lagrangian certificate: for ANY multipliers lam >= 0 on the rows (written A x <= b),
   c'x >= -lam'b + sum_j min(0, (c + A'lam)_j * u_j)          for every feasible x,
where u_j >= x_j for every feasible x:  u_j = min(x_max, d_cap / max_{i in capped voxels} D_ij)
(valid because all doses are nonnegative). `certificate` recomputes this from the raw .mat files,
never using the solver's objective.
"""
import time
import numpy as np
import scipy.sparse as sp
from . import config, io_cort, problem

ALL_ANGLES = config.PROSTATE_ALL


def load_sets():
    sets = problem._make_sets("prostate", "disjoint")
    T68, T56, R, B, N = (sets[k] for k in ("PTV_68", "PTV_56", "Rectum", "Bladder", "BODY"))
    cap = np.unique(np.concatenate([T68, T56, R, B, N]))
    return sets, cap


def beam_offsets(angles=ALL_ANGLES):
    n = []
    for g in angles:
        n.append(io_cort.load_beaminfo("prostate", g)["num_beamlets"])
    off = np.concatenate([[0], np.cumsum(n)])
    return off


def stream_costs(spec, sets, cap, angles=ALL_ANGLES):
    """One pass: cost vector c (weighted mean doses over the full organs), column max over capped voxels,
    and the beam offsets. Asserts D >= 0."""
    R, B, N = sets["Rectum"], sets["Bladder"], sets["BODY"]
    cs, cm, off = [], [], [0]
    for g in angles:
        Db = io_cort.load_D("prostate", g)
        assert Db.data.min() >= 0
        c = (spec.w_R * np.asarray(Db[R].mean(axis=0)).ravel() + spec.w_B * np.asarray(Db[B].mean(axis=0)).ravel()
             + spec.w_N * np.asarray(Db[N].mean(axis=0)).ravel())
        m = np.asarray(Db[cap].max(axis=0).todense()).ravel()
        cs.append(c); cm.append(m); off.append(off[-1] + Db.shape[1])
    return np.concatenate(cs), np.concatenate(cm), np.array(off)


def stream_rows(vox, angles=ALL_ANGLES):
    """CSC block (len(vox) x n_beamlets_total) of the given voxel rows, beams loaded one at a time."""
    vox = np.asarray(vox, np.int64)
    parts = []
    for g in angles:
        Db = io_cort.load_D("prostate", g)
        parts.append(Db[vox].tocsc())
    return sp.hstack(parts, format="csc")


def stream_dose(x, off, angles=ALL_ANGLES):
    """d = D x on the full grid, only for beams with nonzero intensity."""
    d = None
    for b, g in enumerate(angles):
        xb = x[off[b]:off[b + 1]]
        if not np.any(xb > 0):
            continue
        db = io_cort.load_D("prostate", g) @ xb
        d = db if d is None else d + db
    return d


def upper_u(colmax, spec):
    with np.errstate(divide="ignore"):
        u = np.where(colmax > 0, spec.d_cap / colmax, np.inf)
    return np.minimum(spec.x_max, u)


def lagrangian(c, u, grad, lam_b):
    """grad = A'lam (length n); lam_b = lam'b. Bound = -lam_b + sum_j min(0, (c+grad)_j u_j)."""
    rc = c + grad
    return float(-lam_b + np.minimum(0.0, rc * u).sum()), rc


def certificate(duals_npz, spec, angles=ALL_ANGLES, log=print):
    """Independent recomputation from raw data + the saved multipliers (voxel ids, signs, lam, rhs).
    Does not use the solver objective, nor any cached matrix."""
    z = np.load(duals_npz)
    vox, sign, lam, rhs = z["vox"], z["sign"], z["lam"], z["rhs"]
    assert (lam >= 0).all()
    sets, cap = load_sets()
    uv, inv = np.unique(vox, return_inverse=True)
    coef_v = np.zeros(len(uv))
    np.add.at(coef_v, inv, sign * lam)           # A'lam = D_uv' coef_v   (row = sign * D_v)
    lam_b = float((lam * rhs).sum())
    grad, c_all, u_all = [], [], []
    R, B, N = sets["Rectum"], sets["Bladder"], sets["BODY"]
    for g in angles:
        Db = io_cort.load_D("prostate", g)
        assert Db.data.min() >= 0
        c = (spec.w_R * np.asarray(Db[R].mean(axis=0)).ravel() + spec.w_B * np.asarray(Db[B].mean(axis=0)).ravel()
             + spec.w_N * np.asarray(Db[N].mean(axis=0)).ravel())
        cm = np.asarray(Db[cap].max(axis=0).todense()).ravel()
        grad.append(Db[uv].T @ coef_v); c_all.append(c); u_all.append(upper_u(cm, spec))
    grad, c, u = map(np.concatenate, (grad, c_all, u_all))
    lb, rc = lagrangian(c, u, grad, lam_b)
    log(f"certificate: -lam'b = {-lam_b:.6f}, sum min(0,rc*u) = {lb + lam_b:.6f}, bound = {lb:.6f}; "
        f"rows {len(lam)}, beamlets with rc<0: {(rc < 0).sum()}, n beamlets {len(c)}")
    return lb
