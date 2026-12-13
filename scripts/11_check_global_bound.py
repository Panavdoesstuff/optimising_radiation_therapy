"""Independent check of the all-angle lower bound (imports nothing from src/).

Reads the multipliers saved by 09c_global_bound.py and recomputes, from the raw CORT files, the bound
    c.x >= -lam.b + sum_j u_j min(0, (c + A'lam)_j)      for any lam >= 0 and every feasible x,
with u_j = min(13600, 74.8 / max_i D_ij). Every row is rebuilt here from its voxel and sign: the right-hand
side is NOT taken from the file, and the row must belong to the problem (a >= row only on a target voxel,
a <= row only on a capped voxel). Any lam >= 0 gives a valid bound, so no solver has to be trusted.
"""
import importlib.util, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sp_ = importlib.util.spec_from_file_location("chk", ROOT / "scripts/10_independent_check.py")
chk = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(chk)

z = np.load(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results/improve/dvc3/global_duals.npz")
vox, sign, lam = z["vox"], z["sign"], z["lam"]
assert (lam >= 0).all() and set(np.unique(sign)) <= {-1.0, 1.0}
c, g, u = [], [], []
S = None
for a in range(0, 360, 2):
    D = chk.load_beam(a)
    assert D.data.min() >= 0
    if S is None:
        nv = D.shape[0]; S = chk.get_sets(nv)
        cap = np.unique(np.concatenate(list(S.values())))
        lo = np.full(nv, np.nan); lo[S["PTV_68"]] = chk.RX68; lo[S["PTV_56"]] = chk.RX56
        low = sign < 0
        assert not np.isnan(lo[vox[low]]).any(), "coverage row on a voxel outside the targets"
        assert np.isin(vox[~low], cap).all(), "cap row on an uncapped voxel"
        rhs = np.where(low, -lo[vox], chk.CAP)                 # sign * D_v x <= rhs
        print("largest difference from the saved right-hand side:", np.abs(rhs - z["rhs"]).max())
        w = np.zeros(nv); cw = np.zeros(nv)
        np.add.at(w, vox, sign * lam)
        for k in chk.W: np.add.at(cw, S[k], chk.W[k] / len(S[k]))
        incap = np.zeros(nv, bool); incap[cap] = True
    c.append(D.T @ cw); g.append(D.T @ w)
    D.data[~incap[D.indices]] = 0.0
    m = D.max(axis=0).toarray().ravel()
    u.append(np.minimum(chk.XMAX, chk.CAP / np.maximum(m, 1e-300)))
c, g, u = map(np.concatenate, (c, g, u))
rc = c + g
print(f"beamlets {len(c)}, rows {len(lam)}, capped voxels {len(cap)}")
print(f"all-angle lower bound = {-(lam @ rhs) + (u * np.minimum(rc, 0)).sum():.9f}")
