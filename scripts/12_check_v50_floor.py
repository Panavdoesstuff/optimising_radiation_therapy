"""Independent proof of a floor on rectal V50 for a fixed beam set (imports nothing from src/).

Every rectal voxel above 50 Gy exceeds it by at most 74.8 - 50 = 24.8 Gy, so
    number of hot voxels >= (minimum total excess over 50 Gy) / 24.8.
The minimum total excess is an LP:  min sum e_i,  D_i x - e_i <= 50 (rectum),  coverage, caps on the targets, rectum and
bladder, 0 <= x <= 13600, 0 <= e <= 24.8.  Leaving out the cap on the rest of the body makes this a relaxation, so the
floor holds for the full problem. The bound is recomputed by hand from the LP multipliers (weak duality), so the solver
does not have to be trusted.
    usage: scripts/12_check_v50_floor.py 90 126 172 190 240
"""
import importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
ROOT = Path(__file__).resolve().parents[1]
sp_ = importlib.util.spec_from_file_location("chk", ROOT / "scripts/10_independent_check.py")
chk = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(chk)
angles = sorted(int(a) for a in sys.argv[1:])
mats = {k: [] for k in ("PTV_68", "PTV_56", "Rectum", "Bladder")}
for a in angles:
    D = chk.load_beam(a); S = chk.get_sets(D.shape[0]); D = D.tocsr()
    for k in mats: mats[k].append(D[S[k]])
A = {k: sp.hstack(v, format="csr") for k, v in mats.items()}
n, m, EMAX = A["Rectum"].shape[1], A["Rectum"].shape[0], chk.CAP - 50.0
cov = sp.vstack([A["PTV_68"], A["PTV_56"]], format="csr")
rx = np.r_[np.full(A["PTV_68"].shape[0], chk.RX68), np.full(A["PTV_56"].shape[0], chk.RX56)]
cap = sp.vstack([cov, A["Bladder"]], format="csr")             # rectal cap is e <= 24.8
rng = np.random.default_rng(0)
lo = np.zeros(cov.shape[0], bool); lo[rng.choice(len(lo), 2500, replace=False)] = True
hi = np.zeros(cap.shape[0], bool); hi[rng.choice(len(hi), 2000, replace=False)] = True
c = np.r_[np.zeros(n), np.ones(m)]
for rnd in range(30):
    t = time.time(); L, H = np.where(lo)[0], np.where(hi)[0]
    G = sp.vstack([A["Rectum"], -cov[L], cap[H]], format="csr")
    h = np.r_[np.full(m, 50.0), -rx[L], np.full(len(H), chk.CAP)]
    E = sp.vstack([-sp.identity(m), sp.csr_matrix((len(L) + len(H), m))])
    r = linprog(c, A_ub=sp.hstack([G, E], format="csr"), b_ub=h,
                bounds=[(0, chk.XMAX)] * n + [(0, EMAX)] * m, method="highs-ipm")
    assert r.status == 0, r.message
    lam = np.clip(-r.ineqlin.marginals, 0, None)
    bound = -(lam @ h) + chk.XMAX * np.minimum(G.T @ lam, 0).sum() + EMAX * np.minimum(1 - lam[:m], 0).sum()
    x = r.x[:n]; v1 = rx - cov @ x > 1e-6; v2 = cap @ x - chk.CAP > 1e-6
    print(f"round {rnd + 1}: LP {r.fun:.6f}, certified total excess >= {bound:.6f}, hot voxels >= {math.ceil(bound / EMAX - 1e-9)} of {m}"
          f" (V50 >= {100 * math.ceil(bound / EMAX - 1e-9) / m:.2f}%), new violated rows {v1.sum()} + {v2.sum()}, {time.time() - t:.0f}s", flush=True)
    if not v1.any() and not v2.any(): break
    lo |= v1; hi |= v2
